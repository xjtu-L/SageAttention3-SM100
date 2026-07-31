/*
 * Copyright (c) 2025 by SageAttention team.
 * 
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Include these 2 headers instead of torch/extension.h since we don't need all of the torch headers.
#include <torch/python.h>
#include <torch/nn/functional.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cutlass/numeric_types.h>

#include "params.h"
#include "launch.h"
#include "static_switch.h"
#include "quantization/fp4_quantization_4d.cuh"
#include "gather_kv.cuh"

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")


void set_params_fprop(Flash_fwd_params &params,
                      // sizes
                      const size_t b,
                      const size_t seqlen_q,
                      const size_t seqlen_k,
                      const size_t unpadded_seqlen_k,
                      const size_t seqlen_q_rounded,
                      const size_t seqlen_k_rounded,
                      const size_t h,
                      const size_t h_k,
                      const size_t d,
                      const size_t d_rounded,
                      // device pointers
                      const at::Tensor q,
                      const at::Tensor k,
                      const at::Tensor v,
                      const at::Tensor delta_s,
                      at::Tensor out,
                      const at::Tensor sfq,
                      const at::Tensor sfk,
                      const at::Tensor sfv,
                      void *cu_seqlens_q_d,
                      void *cu_seqlens_k_d,
                      void *seqused_k,
                      void *p_d,
                      void *softmax_lse_d,
                      float p_dropout,
                      float softmax_scale,
                      int window_size_left,
                      int window_size_right,
                      bool per_block_mean,
                      bool is_bf16,
                      bool seqlenq_ngroups_swapped=false) {

    // Reset the parameters
    params = {};
    // Set the pointers and strides.
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.delta_s_ptr = delta_s.data_ptr();
    params.sfq_ptr = sfq.data_ptr();
    params.sfk_ptr = sfk.data_ptr();
    params.sfv_ptr = sfv.data_ptr();
    
    // All stride are in elements, not bytes.
    params.q_row_stride = q.stride(-2) * 2;
    params.k_row_stride = k.stride(-2) * 2;
    params.v_row_stride = v.stride(-2) * 2;;
    params.q_head_stride = q.stride(-3) * 2;
    params.k_head_stride = k.stride(-3) * 2;
    params.v_head_stride = v.stride(-3) * 2; // for packed q k v

    params.ds_row_stride = delta_s.stride(-2);
    params.ds_head_stride = delta_s.stride(-3);
    
    params.sfq_row_stride = sfq.stride(-2);
    params.sfk_row_stride = sfk.stride(-2);
    params.sfv_row_stride = sfv.stride(-2);
    params.sfq_head_stride = sfq.stride(-3);
    params.sfk_head_stride = sfk.stride(-3);
    params.sfv_head_stride = sfv.stride(-3);
    params.o_ptr = out.data_ptr();
    params.o_row_stride = out.stride(-2);
    params.o_head_stride = out.stride(-3);

    if (cu_seqlens_q_d == nullptr) {
        params.q_batch_stride = q.stride(0) * 2;
        params.k_batch_stride = k.stride(0) * 2;
        params.v_batch_stride = v.stride(0) * 2;
        params.ds_batch_stride = delta_s.stride(0);
        params.sfq_batch_stride = sfq.stride(0);
        params.sfk_batch_stride = sfk.stride(0);
        params.sfv_batch_stride = sfv.stride(0);
        params.o_batch_stride = out.stride(0);
        if (seqlenq_ngroups_swapped) {
             params.q_batch_stride *= seqlen_q;
             params.o_batch_stride *= seqlen_q;
        }
    }

    params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q_d);
    params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k_d);
    params.seqused_k = static_cast<int *>(seqused_k);

    // P = softmax(QK^T)
    params.p_ptr = p_d;

    // Softmax sum
    params.softmax_lse_ptr = softmax_lse_d;

    // Set the dimensions.
    params.b = b;
    params.h = h;
    params.h_k = h_k;
    params.h_h_k_ratio = h / h_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.unpadded_seqlen_k = unpadded_seqlen_k;
    params.seqlen_q_rounded = seqlen_q_rounded;
    params.seqlen_k_rounded = seqlen_k_rounded;
    params.d = d;
    params.d_rounded = d_rounded;

    params.head_divmod = cutlass::FastDivmod(int(h));

    // Set the different scale values.
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = softmax_scale * M_LOG2E;
    __half scale_softmax_log2_half = __float2half(params.scale_softmax_log2);
    __half2 scale_softmax_log2_half2 = __half2(scale_softmax_log2_half, scale_softmax_log2_half);
    params.scale_softmax_log2_half2 = reinterpret_cast<uint32_t&>(scale_softmax_log2_half2);

    // Set this to probability of keeping an element to simplify things.
    params.p_dropout = 1.f - p_dropout;
    // Convert p from float to int so we don't have to convert the random uint to float to compare.
    // [Minor] We want to round down since when we do the comparison we use <= instead of <
    // params.p_dropout_in_uint = uint32_t(std::floor(params.p_dropout * 4294967295.0));
    // params.p_dropout_in_uint16_t = uint16_t(std::floor(params.p_dropout * 65535.0));
    params.p_dropout_in_uint8_t = uint8_t(std::floor(params.p_dropout * 255.0));
    params.rp_dropout = 1.f / params.p_dropout;
    params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;
    TORCH_CHECK(p_dropout < 1.f);
    #ifdef FLASHATTENTION_DISABLE_DROPOUT
        TORCH_CHECK(p_dropout == 0.0f, "This flash attention build does not support dropout.");
    #endif

    // Causal is the special case where window_size_right == 0 and window_size_left < 0.
    // Local is the more general case where window_size_right >= 0 or window_size_left >= 0.
    params.is_causal = window_size_left < 0 && window_size_right == 0;
    params.per_block_mean = per_block_mean;
    if (per_block_mean) {
        params.seqlen_s = seqlen_q;
    } else {
        params.seqlen_s = 128; // size of BLOCK_M
    }
    if (window_size_left < 0 && window_size_right >= 0) { window_size_left = seqlen_k; }
    if (window_size_left >= 0 && window_size_right < 0) { window_size_right = seqlen_k; }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;

    #ifdef FLASHATTENTION_DISABLE_LOCAL
        TORCH_CHECK(params.is_causal || (window_size_left < 0 && window_size_right < 0),
            "This flash attention build does not support local attention.");
    #endif

    params.is_seqlens_k_cumulative = true;
    params.is_bf16 = is_bf16;
    #ifdef FLASHATTENTION_DISABLE_UNEVEN_K
        TORCH_CHECK(d == d_rounded, "This flash attention build does not support headdim not being a multiple of 32.");
    #endif
}

template<bool IsBF16>
void run_mha_fwd_dispatch_dtype(Flash_fwd_params &params, cudaStream_t stream) {
    using OType = std::conditional_t<IsBF16, cutlass::bfloat16_t, cutlass::half_t>;
    using QuantType = cutlass::nv_float4_t<cutlass::float_e2m1_t>;

    auto dprops = at::cuda::getCurrentDeviceProperties();
    int const sm_major = dprops->major;

    if (sm_major == 10) {
        // SM100 (B200, sm_100): PATH B — hand-written UMMA (tcgen05) NVFP4
        // mainloop. The SM120 synchronous mma.sync.kind::mxf4nvf4 instruction
        // does NOT exist on B200, so the SM120 kernel cannot run here; B200
        // requires the async tcgen05 UMMA + TMEM path implemented under
        // blackwell/sm100/. Dispatch to run_mha_fwd_sm100.
        if (params.d == 64) {
            run_mha_fwd_sm100<QuantType, 64, OType>(params, stream);
        } else if (params.d == 128) {
            run_mha_fwd_sm100<QuantType, 128, OType>(params, stream);
        } else if (params.d == 512) {
            run_mha_fwd_sm100<QuantType, 512, OType>(params, stream);
        }
    }
#if SAGE_SM_TARGET != 100
    else if (sm_major == 12) {
        // SM120 / SM121 (consumer Blackwell, e.g. RTX 5090): existing path.
        if (params.d == 64) {
            run_mha_fwd_<QuantType, 64, OType>(params, stream);
        } else if (params.d == 128) {
            run_mha_fwd_<QuantType, 128, OType>(params, stream);
        }
    }
#endif
}

void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream, bool force_split_kernel = false) {
    BOOL_SWITCH(params.is_bf16, IsBF16, ([&] {
        run_mha_fwd_dispatch_dtype<IsBF16>(params, stream);
    }));
}

std::vector<at::Tensor>
mha_fwd(at::Tensor &q,         // batch_size x seqlen_q x num_heads x (head_size // 2)
        const at::Tensor &k,         // batch_size x seqlen_k x num_heads_k x (head_size // 2)
        const at::Tensor &v,         // batch_size x seqlen_k x num_heads_k x (head_size // 2)
        const at::Tensor &sfq,
        const at::Tensor &sfk,
        const at::Tensor &sfv,
        const at::Tensor &delta_s,
        int unpadded_k,
        c10::optional<at::Tensor> &out_,             // batch_size x seqlen_q x num_heads x head_size
        const float softmax_scale,
        bool is_causal,
        bool per_block_mean,
        bool is_bf16,
        c10::optional<at::Tensor> attn_sink_ = c10::nullopt,
        c10::optional<at::Tensor> topk_mask_ = c10::nullopt
    ) {

    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm100 = dprops->major == 10 && dprops->minor == 0;
    bool is_sm120 = dprops->major == 12 && dprops->minor == 0;
    bool is_sm121 = dprops->major == 12 && dprops->minor == 1;
    TORCH_CHECK(is_sm100 || is_sm120 || is_sm121, "only supports Blackwell GPUs or newer.");

    auto q_dtype = q.dtype();
    auto sfq_dtype = sfq.dtype();
    TORCH_CHECK(q_dtype == torch::kUInt8, "q dtype must be uint8");
    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");
    CHECK_DEVICE(q); CHECK_DEVICE(k); CHECK_DEVICE(v);

    TORCH_CHECK(sfq_dtype == torch::kFloat8_e4m3fn, "q dtype must be uint8");
    TORCH_CHECK(sfk.dtype() == sfq_dtype, "query and key must have the same dtype");
    TORCH_CHECK(sfv.dtype() == sfq_dtype, "query and value must have the same dtype");
    CHECK_DEVICE(sfq); CHECK_DEVICE(sfk); CHECK_DEVICE(sfv);
    
    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(delta_s.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    TORCH_CHECK(q.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(k.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(v.is_contiguous(), "Input tensor must be contiguous");

    const auto sizes = q.sizes();
    auto opts = q.options();
    const int batch_size = sizes[0];
    int seqlen_q = sizes[2];
    int num_heads = sizes[1];
    const int head_size_og = sizes[3];
    const int unpacked_head_size = head_size_og * 2;
    const int seqlen_k = k.size(2);
    const int num_heads_k = k.size(1);
    
    TORCH_CHECK(batch_size > 0, "batch size must be postive");
    TORCH_CHECK(unpacked_head_size <= 512, "FlashAttention forward only supports head dimension at most 512");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    TORCH_CHECK(unpacked_head_size == 64 || unpacked_head_size == 128 || unpacked_head_size == 256 || unpacked_head_size == 512, "Only support head size 64, 128, 256, and 512 for now");

    CHECK_SHAPE(q, batch_size, num_heads, seqlen_q, head_size_og);
    CHECK_SHAPE(k, batch_size, num_heads_k, seqlen_k, head_size_og);
    CHECK_SHAPE(v, batch_size, num_heads_k, unpacked_head_size, seqlen_k/2);
    // CHECK_SHAPE(delta_s, batch_size, num_heads, seqlen_q / 128, seqlen_k);
    // CHECK_SHAPE(sfq, batch_size, seqlen_q, num_heads, unpacked_head_size);
    // CHECK_SHAPE(sfk, batch_size, seqlen_k, num_heads_k, unpacked_head_size);
    // CHECK_SHAPE(sfv, batch_size, unpacked_head_size, num_heads_k, seqlen_k);
    TORCH_CHECK(unpacked_head_size % 8 == 0, "head_size must be a multiple of 8");
    
    auto dtype = is_bf16 ? at::ScalarType::BFloat16 : at::ScalarType::Half;
    at::Tensor out = torch::empty({batch_size, num_heads, seqlen_q, unpacked_head_size}, opts.dtype(dtype));

    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    // const int head_size = round_multiple(head_size_og, 8);
    // const int head_size_rounded = round_multiple(head_size, 32);
    const int seqlen_q_rounded = round_multiple(seqlen_q, 128);
    const int seqlen_k_rounded = round_multiple(seqlen_k, 128);

    // Otherwise the kernel will be launched from cuda:0 device
    // Cast to char to avoid compiler warning about narrowing
    at::cuda::CUDAGuard device_guard{(char)q.get_device()};

    

    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
    at::Tensor p;

    Flash_fwd_params params;
    set_params_fprop(params,
                     batch_size,
                     seqlen_q, seqlen_k, unpadded_k,
                     seqlen_q_rounded, seqlen_k_rounded,
                     num_heads, num_heads_k,
                     unpacked_head_size, unpacked_head_size,
                     q, k, v, delta_s, out, 
                     sfq, sfk, sfv,
                     /*cu_seqlens_q_d=*/nullptr,
                     /*cu_seqlens_k_d=*/nullptr,
                     /*seqused_k=*/nullptr,
                     nullptr,
                     softmax_lse.data_ptr(),
                     /*p_dropout=*/0.f,
                     softmax_scale,
                     /*window_size_left=*/-1,
                     /*window_size_right=*/is_causal ? 0 : -1,
                     per_block_mean,
                     is_bf16
                    );
    // Attention sink: per-Q-head float bias [H_q] (scaled-score domain). When
    // present, the kernel folds a virtual sink key (score=attn_sink, V=0) into
    // the softmax denominator (see kernel_sm100.h). Must be set AFTER
    // set_params_fprop (which value-initializes params).
    if (attn_sink_.has_value()) {
        auto &attn_sink = attn_sink_.value();
        TORCH_CHECK(attn_sink.dtype() == at::kFloat, "attn_sink must be float32");
        TORCH_CHECK(attn_sink.is_contiguous(), "attn_sink must be contiguous");
        TORCH_CHECK(attn_sink.numel() == num_heads,
                    "attn_sink numel must equal num_heads (Q heads)");
        params.attn_sink_ptr = attn_sink.data_ptr<float>();
        params.has_sink = true;
    } else {
        params.attn_sink_ptr = nullptr;
        params.has_sink = false;
    }
    // Sparse gather mask: optional int8 bool [B, seqlen_k] (1 = valid, 0 = ignore).
    // Passed through to the d=512 single-softmax path to mark invalid (-1) gather
    // positions as -inf before softmax.
    if (topk_mask_.has_value()) {
        auto &topk_mask = topk_mask_.value();
        TORCH_CHECK(topk_mask.dtype() == at::kChar, "topk_mask must be int8");
        TORCH_CHECK(topk_mask.is_contiguous(), "topk_mask must be contiguous");
        TORCH_CHECK(topk_mask.dim() == 2, "topk_mask must be 2D [B, seqlen_k]");
        TORCH_CHECK(topk_mask.size(0) == batch_size && topk_mask.size(1) == seqlen_k,
                    "topk_mask shape must be [B, seqlen_k]");
        CHECK_DEVICE(topk_mask);
        params.topk_mask_ptr = topk_mask.data_ptr<int8_t>();
        params.topk_mask_row_stride = topk_mask.stride(0);
    } else {
        params.topk_mask_ptr = nullptr;
        params.topk_mask_row_stride = 0;
    }
    // TODO: 132 sm count?
    auto tile_count_semaphore = is_causal ? torch::full({1}, 132, opts.dtype(torch::kInt32)) : torch::empty({1}, opts.dtype(torch::kInt32));
    params.tile_count_semaphore = tile_count_semaphore.data_ptr<int>();

    if (seqlen_k > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        run_mha_fwd(params, stream);
    } else {
        // If seqlen_k == 0, then we have an empty tensor. We need to set the output to 0.
        out.zero_();
        softmax_lse.fill_(std::numeric_limits<float>::infinity());
    }

    // at::Tensor out_padded = out;
    // if (head_size_og % 8 != 0) {
    //     out = out.index({"...", torch::indexing::Slice(torch::indexing::None, head_size_og)});
    //     if (out_.has_value()) { out_.value().copy_(out); }
    // }

    // return {out, q_padded, k_padded, v_padded, out_padded, softmax_lse, p};
    // cudaDeviceSynchronize();
    // auto err = cudaGetLastError();
    // printf("%s\n", cudaGetErrorString(err));
    return {out, softmax_lse};
}



std::vector<at::Tensor>
mha_fwd_fixed_mean(at::Tensor &q,
                   const at::Tensor &k,
                   const at::Tensor &v,
                   const at::Tensor &q_mean,
                   const at::Tensor &k_mean,
                   bool is_causal,
                   bool is_bf16,
                   c10::optional<at::Tensor> attn_sink = c10::nullopt,
                   double softmax_scale_override = -1.0,
                   c10::optional<at::Tensor> topk_mask = c10::nullopt
                  ) {
    // Validate inputs.
    CHECK_DEVICE(q); CHECK_DEVICE(k); CHECK_DEVICE(v);
    CHECK_DEVICE(q_mean); CHECK_DEVICE(k_mean);
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(),
                "q/k/v must have the same dtype");
    TORCH_CHECK(q_mean.dtype() == q.dtype() && k_mean.dtype() == q.dtype(),
                "q_mean/k_mean must match q/k/v dtype");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "q/k/v must be 4D [B,H,L,D]");
    TORCH_CHECK(q_mean.dim() == 2 && k_mean.dim() == 2,
                "q_mean/k_mean must be 2D [H,D]");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q/k/v must be contiguous");
    TORCH_CHECK(q_mean.is_contiguous() && k_mean.is_contiguous(),
                "q_mean/k_mean must be contiguous");

    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t Lq = q.size(2);
    const int64_t D = q.size(3);
    const int64_t Lk = k.size(2);

    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "batch mismatch");
    const int64_t H_kv = k.size(1);
    TORCH_CHECK(v.size(1) == H_kv, "k/v head count mismatch");
    TORCH_CHECK(H % H_kv == 0, "H_q must be divisible by H_kv (GQA requirement)");
    const int64_t group_size = H / H_kv;
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "head_dim mismatch");
    TORCH_CHECK(q_mean.size(0) == H && q_mean.size(1) == D,
                "q_mean shape must be [H_q,D]");
    TORCH_CHECK(k_mean.size(0) == H_kv && k_mean.size(1) == D,
                "k_mean shape must be [H_kv,D]");
    TORCH_CHECK(D == 64 || D == 128 || D == 512, "Only head_dim 64/128/512 supported");

    // Validate optional attention sink: per-Q-head float32 [H_q], scaled-score
    // (natural-e) domain. nullptr/None disables.
    if (attn_sink.has_value()) {
        auto &sink = attn_sink.value();
        TORCH_CHECK(sink.dtype() == at::kFloat, "attn_sink must be float32");
        TORCH_CHECK(sink.is_contiguous(), "attn_sink must be contiguous");
        TORCH_CHECK(sink.numel() == H, "attn_sink numel must equal H_q");
        CHECK_DEVICE(sink);
    }
    // Validate optional sparse gather mask: int8 bool [B, Lk] (1=valid, 0=ignore).
    if (topk_mask.has_value()) {
        auto &mask = topk_mask.value();
        TORCH_CHECK(mask.dtype() == at::kChar, "topk_mask must be int8");
        TORCH_CHECK(mask.is_contiguous(), "topk_mask must be contiguous");
        TORCH_CHECK(mask.dim() == 2, "topk_mask must be 2D [B, seqlen_k]");
        TORCH_CHECK(mask.size(0) == B && mask.size(1) == Lk,
                    "topk_mask shape must be [B, seqlen_k]");
        CHECK_DEVICE(mask);
    }

    auto opts = q.options();

    // Pad sequence length to a multiple of 128.
    auto pad_128 = [](const at::Tensor &x) -> at::Tensor {
        int64_t L = x.size(2);
        int64_t pad_len = (128 - L % 128) % 128;
        if (pad_len == 0) { return x.contiguous(); }
        return at::constant_pad_nd(x, {0, 0, 0, static_cast<int>(pad_len)}, 0).contiguous();
    };

    // Broadcast subtract the fixed calibration means.
    auto qm = q_mean.to(q.dtype()).view({1, H, 1, D});
    auto km = k_mean.to(k.dtype()).view({1, H_kv, 1, D});
    auto q_padded = pad_128(q - qm);
    auto k_padded = pad_128(k - km);
    auto v_padded = pad_128(v);

    const int64_t Nq = q_padded.size(2);
    const int64_t Nk = k_padded.size(2);

    // delta_s = q_mean[h_q] @ K'[b, h_kv(h_q)]^T, organized PER Q HEAD as
    // [B, H_q, 128, Nk]: every Q head has its own q_mean, so it needs its own
    // delta_s row (the kernel indexes delta_s with bidh = Q-head index).
    // GQA: Q heads share KV heads in contiguous groups of `group_size`, and all
    // Q heads in a group read the SAME K' tile, so batch the matmul over
    // (B, H_kv): qm [B,H_kv,group,D] @ k'[b,kv]^T [B,H_kv,D,Nk] -> [B,H_kv,group,Nk].
    auto q_mean_f = q_mean.to(at::kFloat).view({H_kv, group_size, D})
                                .unsqueeze(0).expand({B, H_kv, group_size, D});
    auto k_padded_f = k_padded.to(at::kFloat).transpose(-2, -1);   // [B,H_kv,D,Nk]
    auto ds_grouped = at::matmul(q_mean_f, k_padded_f);            // [B,H_kv,group,Nk]
    // delta_s: [B, H, 1, Nk] — kept as a single row per head.
    // The kernel's SmemLayoutAtomDS has Stride<_0, _1> (M-mode broadcast),
    // and gDS always indexes M-tile 0 when !BlockMean, so no physical
    // multi-row buffer is needed. This avoids the 128× blowup (5.37GB→42MB).
    auto delta_s = ds_grouped.reshape({B, H, 1, Nk}).contiguous();

    // Allocate FP4 packed buffers and per-16-element scale factors.
    at::Tensor q_fp4 = torch::empty({B, H, Nq, D / 2}, opts.dtype(at::ScalarType::Byte));
    at::Tensor q_sf  = torch::empty({B, H, Nq, D / 16}, opts.dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor k_fp4 = torch::empty({B, H_kv, Nk, D / 2}, opts.dtype(at::ScalarType::Byte));
    at::Tensor k_sf  = torch::empty({B, H_kv, Nk, D / 16}, opts.dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor v_fp4 = torch::empty({B, H_kv, D, Nk / 2}, opts.dtype(at::ScalarType::Byte));
    at::Tensor v_sf  = torch::empty({B, H_kv, D, Nk / 16}, opts.dtype(at::ScalarType::Float8_e4m3fn));

    // Quantize. We use the plain (non-permuted) K quantizer because the SM100
    // kernel does not yet restore the K-token permutation on the consumer side.
    scaled_fp4_quant(q_padded, q_fp4, q_sf, 1);
    scaled_fp4_quant(k_padded, k_fp4, k_sf, 1);
    scaled_fp4_quant_trans(v_padded, v_fp4, v_sf, 1);

    // Repack scale factors from the SM120 producer layout to the SM100 consumer layout.
    // The consumer layout may pad the minor dimension to 128, so the returned buffer
    // can be larger than the logical element count. We reshape it with the padded
    // extent so strides seen by the kernel match the physical layout.
    auto q_sf_r_raw = repack_sf_alloc(q_sf.view(-1).contiguous(), Nq, D, H, B);
    auto k_sf_r_raw = repack_sf_alloc(k_sf.view(-1).contiguous(), Nk, D, H_kv, B);
    auto v_sf_r_raw = repack_sf_alloc(v_sf.view(-1).contiguous(), D, Nk, H_kv, B);

    const int64_t d_sf_groups_padded = q_sf_r_raw.numel() / (B * H * Nq); // >= D/16
    const int64_t d_sf_rows_padded   = v_sf_r_raw.numel() / (B * H_kv * (Nk / 16)); // >= D

    auto q_sf_r = q_sf_r_raw.view({B, H, Nq, d_sf_groups_padded});
    auto k_sf_r = k_sf_r_raw.view({B, H_kv, Nk, d_sf_groups_padded});
    auto v_sf_r = v_sf_r_raw.view({B, H_kv, d_sf_rows_padded, Nk / 16});

    // softmax_scale: default 1/sqrt(D) (faithful for a true D-dim head). For
    // the D=512 split path the caller passes softmax_scale_override = 512^-0.5
    // so each 128-dim sub-head's scores are scaled as if they were a full
    // 512-dim head (the 4×128 independent-softmax approximation).
    const float softmax_scale = (softmax_scale_override > 0.0)
        ? static_cast<float>(softmax_scale_override)
        : 1.0f / std::sqrt(static_cast<float>(D));

    c10::optional<at::Tensor> out_opt = c10::nullopt;
    auto outputs = mha_fwd(q_fp4, k_fp4, v_fp4,
                           q_sf_r, k_sf_r, v_sf_r,
                           delta_s,
                           /*unpadded_k=*/static_cast<int>(Lk),
                           out_opt,
                           softmax_scale,
                           is_causal,
                           /*per_block_mean=*/false,
                           is_bf16,
                           attn_sink,
                           topk_mask);
    at::Tensor out = outputs[0];
    out = out.narrow(2, 0, Lq).contiguous();
    return {out, outputs[1]};
}

// Per-query top-k gather of MLA KV into a compact [B*S, Hkv, T, D] workspace.
// Used by sageattn3_blackwell_fixed_mean_d512_csa to avoid the Python
// torch.gather(expand...) temporaries that fragmented the allocator under
// long prefill. Writes the preallocated k_out/v_out in place (MLA v==k).
std::vector<at::Tensor> gather_kv(const at::Tensor &kv,     // [B, Hkv, N, D]
                                  const at::Tensor &topk,   // [B, S, T] int32
                                  at::Tensor &k_out,        // [B*S, Hkv, T, D]
                                  at::Tensor &v_out) {      // [B*S, Hkv, T, D]
    CHECK_DEVICE(kv); CHECK_DEVICE(topk); CHECK_DEVICE(k_out); CHECK_DEVICE(v_out);
    TORCH_CHECK(kv.dim() == 4, "kv must be 4D [B, Hkv, N, D]");
    TORCH_CHECK(topk.dim() == 3, "topk must be 3D [B, S, T]");
    TORCH_CHECK(topk.scalar_type() == at::kInt, "topk must be int32");
    TORCH_CHECK(k_out.dim() == 4 && v_out.dim() == 4, "k_out/v_out must be 4D");
    TORCH_CHECK(kv.is_contiguous() && k_out.is_contiguous() && v_out.is_contiguous(),
                "kv/k_out/v_out must be contiguous");
    TORCH_CHECK(kv.scalar_type() == k_out.scalar_type()
                && kv.scalar_type() == v_out.scalar_type(),
                "kv/k_out/v_out dtype mismatch");

    int B = kv.size(0), Hkv = kv.size(1), N = kv.size(2), D = kv.size(3);
    int S = topk.size(1), T = topk.size(2);
    TORCH_CHECK(topk.size(0) == B, "topk batch mismatch");
    CHECK_SHAPE(k_out, (int64_t)B * S, Hkv, T, D);
    TORCH_CHECK(v_out.sizes() == k_out.sizes(), "v_out shape mismatch");

    auto stream = at::cuda::getCurrentCUDAStream();
    long nblocks = (long)B * S * T;
    int threads = 128;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
        kv.scalar_type(), "gather_kv", [&] {
            gather_kv_kernel<scalar_t><<<nblocks, threads, 0, stream>>>(
                kv.data_ptr<scalar_t>(), topk.data_ptr<int>(),
                k_out.data_ptr<scalar_t>(), v_out.data_ptr<scalar_t>(),
                B, S, T, N, Hkv, D);
        });
    return {k_out, v_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "FlashAttention";
    m.def("fwd", &mha_fwd, "Forward pass");
    m.def("fwd_fixed_mean", &mha_fwd_fixed_mean, "Fixed-mean forward pass for B200/SM100");
    m.def("gather_kv", &gather_kv, "Per-query topk gather of MLA KV into compact workspace");
}
