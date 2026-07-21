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

#pragma once

#include <ATen/cuda/CUDAContext.h>

#include "cute/tensor.hpp"

#include "cutlass/cluster_launch.hpp"

#include "static_switch.h"
#include "params.h"
#include "tile_scheduler.h"
#include "kernel_ws.h"
#include "kernel_traits.h"

// SM100 (B200) traits — included here so any compile error in the traits
// surfaces during the normal build. Phase 1 dispatch stub still throws at
// runtime; this is purely a compile-time probe for Phase 2.
#include "sm100/kernel_traits_sm100.h"
#include "sm100/kernel_sm100.h"


template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd(Flash_fwd_params &params, cudaStream_t stream) {
    using Element = typename Kernel_traits::Element;
    using ElementSF = typename Kernel_traits::ElementSF;
    using ElementOut = typename Kernel_traits::ElementOut;
    using TileShape_MNK = typename Kernel_traits::TileShape_MNK;
    using ClusterShape = typename Kernel_traits::ClusterShape_MNK;
    using CollectiveMainloop = flash::CollectiveMainloopFwd<Kernel_traits, Is_causal>;
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<Kernel_traits>;
    // using Scheduler = flash::SingleTileScheduler;
    using Scheduler = flash::StaticPersistentTileScheduler;
    typename CollectiveMainloop::Params mainloop_params =
        CollectiveMainloop::to_underlying_arguments({
            static_cast<Element const*>(params.q_ptr),
            {params.seqlen_q, params.d, params.h, params.b},  // shape_Q
            {params.q_row_stride, _1{}, params.q_head_stride, params.q_batch_stride},  // stride_Q
            static_cast<Element const*>(params.k_ptr),
            {params.seqlen_k, params.d, params.h_k, params.b},  // shape_K
            {params.k_row_stride, _1{}, params.k_head_stride, params.k_batch_stride},  // stride_K
            {params.unpadded_seqlen_k, params.d, params.h_k, params.b},  // shape_K
            static_cast<Element const*>(params.v_ptr),
            {params.d, params.seqlen_k, params.h_k, params.b},  // shape_Vt
            {params.v_row_stride, _1{}, params.v_head_stride, params.v_batch_stride},  // stride_Vt
            static_cast<ElementSF const*>(params.sfq_ptr),
            {params.seqlen_q, params.d, params.h, params.b},  // shape_SFQ
            static_cast<ElementSF const*>(params.sfk_ptr),
            {params.seqlen_k, params.d, params.h_k, params.b},  // shape_SFK
            static_cast<ElementSF const*>(params.sfv_ptr),
            {params.d, params.seqlen_k, params.h_k, params.b},  // shape_SFVt
            static_cast<float const*>(params.delta_s_ptr),
            {params.seqlen_s, params.seqlen_k, params.h_k, params.b},
            {params.ds_row_stride, _1{}, params.ds_head_stride, params.ds_batch_stride},
            params.scale_softmax_log2
        });
    typename CollectiveEpilogue::Params epilogue_params =
        CollectiveEpilogue::to_underlying_arguments({
            static_cast<ElementOut*>(params.o_ptr),
            {params.seqlen_q, params.d, params.h, params.b},  // shape_O
            {params.o_row_stride, _1{}, params.o_head_stride, params.o_batch_stride},  // stride_O
            static_cast<float*>(params.softmax_lse_ptr),
            {_1{}, params.seqlen_q, params.h * params.seqlen_q},  // stride_LSE
        });
        
    int num_blocks_m = cutlass::ceil_div(params.seqlen_q, Kernel_traits::kBlockM);
    num_blocks_m = cutlass::ceil_div(num_blocks_m, size<0>(ClusterShape{})) * size<0>(ClusterShape{});
    typename Scheduler::Arguments scheduler_args = {num_blocks_m, params.h, params.b};
    typename Scheduler::Params scheduler_params = Scheduler::to_underlying_arguments(scheduler_args);
    // Get the ptr to kernel function.
    void *kernel;
    kernel = (void *)flash::compute_attn_ws<Kernel_traits, Is_causal, Scheduler>;
    int smem_size = sizeof(typename Kernel_traits::SharedStorage);
    if (smem_size >= 48 * 1024) {
       C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    static constexpr int ctaSize = Kernel_traits::kNWarps * 32;
    params.m_block_divmod = cutlass::FastDivmod(num_blocks_m);
    params.total_blocks = num_blocks_m * params.h * params.b;
    dim3 grid_dims = Scheduler::get_grid_dim(scheduler_args, 170);
    dim3 block_dims(ctaSize);
    dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
    cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
    cutlass::launch_kernel_on_cluster(launch_params, kernel, params, mainloop_params, epilogue_params, scheduler_params);
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


template<typename T, int Headdim, typename O = cutlass::bfloat16_t>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream) {
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        BOOL_SWITCH(params.per_block_mean, per_block, [&] {
            if constexpr (Headdim == 64 || Headdim == 128) {
                run_flash_fwd<
                    Flash_fwd_kernel_traits<Headdim, 128, 128, 3, 1, per_block, T, O>,
                    Is_causal
                >(params, stream);
            } else {
                static_assert(Headdim == 64 || Headdim == 128, "Unsupported Headdim");
            }
        });
    });
}

// ----------------------------------------------------------------------------
// SM100 (B200, sm_100) entry point.
//
// The full UMMA-based NVFP4 attention kernel lives under blackwell/sm100/.
// run_mha_fwd_sm100 is the host-side dispatcher that selects the right
// kernel-traits instantiation (head_dim / output dtype / causal) and launches
// compute_attn_sm100. It is kept in this header so that api.cu only needs a
// single include.
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// SM100 (B200, sm_100) entry point.
//
// run_flash_fwd_sm100 mirrors run_flash_fwd but uses the SM100 UMMA traits
// + CollectiveMainloopFwdSm100 / CollectiveEpilogueFwdSm100 and launches
// flash::compute_attn_sm100. Structure borrowed from run_flash_fwd above.
//
// NOTE: the SM100 NVFP4 path is still missing the novel softmax+quant+P→SMEM
// block (see mainloop_sm100.h TODO(sm100-novel)). The kernel will compile
// but is NOT yet functionally correct. api.py keeps the sdpa fallback for
// correctness on B200 until that block lands.
// ----------------------------------------------------------------------------

template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_sm100(Flash_fwd_params &params, cudaStream_t stream) {
    using Element = typename Kernel_traits::Element;
    using ElementSF = typename Kernel_traits::ElementSF;
    using ElementOut = typename Kernel_traits::ElementOut;
    using TileShape_MNK = typename Kernel_traits::TileShape_MNK;
    using ClusterShape = typename Kernel_traits::ClusterShape_MNK;
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm100<Kernel_traits, Is_causal>;
    using CollectiveEpilogue = flash::CollectiveEpilogueFwdSm100<Kernel_traits>;
    using Scheduler = flash::StaticPersistentTileScheduler;
    typename CollectiveMainloop::Params mainloop_params =
        CollectiveMainloop::to_underlying_arguments({
            static_cast<Element const*>(params.q_ptr),
            {params.seqlen_q, params.d, params.h, params.b},
            {params.q_row_stride, _1{}, params.q_head_stride, params.q_batch_stride},
            static_cast<Element const*>(params.k_ptr),
            {params.seqlen_k, params.d, params.h_k, params.b},
            {params.k_row_stride, _1{}, params.k_head_stride, params.k_batch_stride},
            {params.unpadded_seqlen_k, params.d, params.h_k, params.b},
            static_cast<Element const*>(params.v_ptr),
            {params.d, params.seqlen_k, params.h_k, params.b},
            {params.v_row_stride, _1{}, params.v_head_stride, params.v_batch_stride},
            static_cast<ElementSF const*>(params.sfq_ptr),
            {params.seqlen_q, params.d, params.h * params.b},
            static_cast<ElementSF const*>(params.sfk_ptr),
            {params.seqlen_k, params.d, params.h_k * params.b},
            static_cast<ElementSF const*>(params.sfv_ptr),
            {params.d, params.seqlen_k, params.h_k * params.b},
            static_cast<float const*>(params.delta_s_ptr),
            {params.seqlen_s, params.seqlen_k, params.h, params.b},
            {params.ds_row_stride, _1{}, params.ds_head_stride, params.ds_batch_stride},
            params.scale_softmax_log2,
            params.h_h_k_ratio
        });
    typename CollectiveEpilogue::Params epilogue_params =
        CollectiveEpilogue::to_underlying_arguments({
            static_cast<ElementOut*>(params.o_ptr),
            {params.seqlen_q, params.d, params.h, params.b},
            {params.o_row_stride, _1{}, params.o_head_stride, params.o_batch_stride},
            static_cast<float*>(params.softmax_lse_ptr),
            {_1{}, params.seqlen_q, params.h * params.seqlen_q},
        });

    int num_blocks_m = cutlass::ceil_div(params.seqlen_q, Kernel_traits::kBlockM);
    num_blocks_m = cutlass::ceil_div(num_blocks_m, size<0>(ClusterShape{})) * size<0>(ClusterShape{});
    typename Scheduler::Arguments scheduler_args = {num_blocks_m, params.h, params.b};
    typename Scheduler::Params scheduler_params = Scheduler::to_underlying_arguments(scheduler_args);
    void *kernel = (void *)flash::compute_attn_sm100<Kernel_traits, Is_causal, Scheduler>;
    int smem_size = sizeof(typename Kernel_traits::SharedStorage);
    if (smem_size >= 48 * 1024) {
       C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    static constexpr int ctaSize = Kernel_traits::kNWarps * 32;
    params.m_block_divmod = cutlass::FastDivmod(num_blocks_m);
    params.total_blocks = num_blocks_m * params.h * params.b;
    // SM count: use the device's actual multiProcessorCount (B200 = 148).
    // Previously hardcoded to 170 (RTX 5090) — fixed.
    auto dprops = at::cuda::getCurrentDeviceProperties();
    dim3 grid_dims = Scheduler::get_grid_dim(scheduler_args, dprops->multiProcessorCount);
    dim3 block_dims(ctaSize);
    dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
    cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
    // DUCC debug trace buffer (hang diagnosis). Lazily alloc once; clear each launch.
    static int* s_dbg = nullptr;
    static int h_init[256];
    static bool h_init_done = false;
    if (!h_init_done) {
        for (int i = 0; i < 256; ++i) h_init[i] = 0;
        h_init[201] = -1;   // atomicMin floor for ordered-min slot
        h_init_done = true;
    }
    if (s_dbg == nullptr) {
        C10_CUDA_CHECK(cudaMalloc(&s_dbg, 256 * sizeof(int)));
    }
    C10_CUDA_CHECK(cudaMemcpyAsync(s_dbg, h_init, 256 * sizeof(int), cudaMemcpyHostToDevice, stream));
    mainloop_params.dbg_ptr = s_dbg;
    cutlass::launch_kernel_on_cluster(launch_params, kernel, params, mainloop_params, epilogue_params, scheduler_params);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<typename T, int Headdim, typename O = cutlass::bfloat16_t>
void run_mha_fwd_sm100(Flash_fwd_params &params, cudaStream_t stream) {
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        BOOL_SWITCH(params.per_block_mean, per_block, [&] {
            // kBlockM=128 (SM100 MXF4 atom requirement), kBlockN=128, kStages=3,
            // kClusterM=1. Borrowed from SM120 run_mha_fwd_ instantiation
            // pattern (launch.h:108-112).
            if constexpr (Headdim == 64 || Headdim == 128) {
                run_flash_fwd_sm100<
                    Flash_fwd_kernel_traits_sm100<Headdim, 128, 128, 3, 1, per_block, T, O>,
                    Is_causal
                >(params, stream);
            } else {
                static_assert(Headdim == 64 || Headdim == 128, "Unsupported Headdim");
            }
        });
    });
}

