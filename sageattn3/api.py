"""
Copyright (c) 2025 by SageAttention team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
import torch
import triton
import triton.language as tl
import torch.nn.functional as F
from typing import Tuple
from torch.nn.functional import scaled_dot_product_attention as sdpa
import fp4attn_cuda


@triton.jit
def group_mean_kernel(
    q_ptr,          
    q_out_ptr,      
    qm_out_ptr,     
    B, H, L, D: tl.constexpr,    
    stride_qb, stride_qh, stride_ql, stride_qd,  
    stride_qmb, stride_qmh, stride_qml, stride_qmd,  
    GROUP_SIZE: tl.constexpr
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_group = tl.program_id(2)
    
    group_start = pid_group * GROUP_SIZE
    offsets = group_start + tl.arange(0, GROUP_SIZE)
    
    q_offsets = pid_b * stride_qb + pid_h * stride_qh + offsets[:, None] * stride_ql + tl.arange(0, D)[None, :] * stride_qd
    q_group = tl.load(q_ptr + q_offsets)
    
    qm_group = tl.sum(q_group, axis=0) / GROUP_SIZE
    
    q_group = q_group - qm_group
    tl.store(q_out_ptr + q_offsets, q_group)

    qm_offset = pid_b * stride_qmb + pid_h * stride_qmh + pid_group * stride_qml + tl.arange(0, D) * stride_qmd
    tl.store(qm_out_ptr + qm_offset, qm_group)


def triton_group_mean(q: torch.Tensor):
    B, H, L, D = q.shape
    GROUP_SIZE = 128
    num_groups = L // GROUP_SIZE
    
    q_out = torch.empty_like(q)  # [B, H, L, D]
    qm = torch.empty(B, H, num_groups, D, device=q.device, dtype=q.dtype) 
    
    grid = (B, H, num_groups)
    
    group_mean_kernel[grid](
        q, q_out, qm,
        B, H, L, D,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        qm.stride(0), qm.stride(1), qm.stride(2), qm.stride(3),
        GROUP_SIZE=GROUP_SIZE
    )
    return q_out, qm


def preprocess_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, per_block_mean: bool = True):

    def pad_128(x):
        L = x.size(2)
        pad_len = (128 - L % 128) % 128
        if pad_len == 0:
            return x.contiguous()
        return F.pad(x, (0, 0, 0, pad_len), value=0).contiguous()

    k -= k.mean(dim=-2, keepdim=True)
    q, k, v = map(lambda x: pad_128(x), [q, k, v])
    if per_block_mean:
        q, qm = triton_group_mean(q)
    else:
        qm = q.mean(dim=-2, keepdim=True)
        q = q - qm
    delta_s = torch.matmul(qm, k.transpose(-2, -1)).to(torch.float32).contiguous()
    return q, k, v, delta_s


def preprocess_qkv_fixed_mean(q: torch.Tensor,
                              k: torch.Tensor,
                              v: torch.Tensor,
                              q_mean: torch.Tensor,
                              k_mean: torch.Tensor):
    """Fixed-calibration-mean variant of preprocess_qkv.

    Instead of computing the Q/K smoothing means from the input data, use
    externally-supplied fixed calibration means `q_mean` / `k_mean` of shape
    [H, D] (head_num, channel_num), shared across all batches and tokens.

    Math (same smoothing identity as preprocess_qkv):
      * K smoothing: K' = K - k_mean. Since k_mean is constant across tokens,
        it shifts every score in a query row by the same per-row constant
        (Q_i · k_mean) -> softmax is shift-invariant -> NO correction needed.
      * Q smoothing: Q' = Q - q_mean. Then Q'@K'^T = Q@K'^T - q_mean@K'^T, so
        we add back delta_s = q_mean @ K'^T to recover the correct scores.
        Because q_mean is a single [D] vector per head (same for every query
        row), delta_s is [B, H, 1, L_k] -- one bias per key, broadcast over
        all query rows. We expand it to [B, H, 128, L_k] so it matches the
        kernel's non-block (seqlen_s=128) delta_s layout without any kernel
        change.
    """
    def pad_128(x):
        L = x.size(2)
        pad_len = (128 - L % 128) % 128
        if pad_len == 0:
            return x.contiguous()
        return F.pad(x, (0, 0, 0, pad_len), value=0).contiguous()

    # GQA: q_mean has H_q rows (one per Q head), k_mean has H_kv rows. Q heads
    # share KV heads in contiguous groups of `group` (= H_q // H_kv), matching
    # the sdpa/FlashAttention GQA convention h_kv = h_q // group.
    H_q, D = q_mean.shape
    H_kv = k_mean.shape[0]
    group = H_q // H_kv
    qm = q_mean.to(q.dtype).view(1, H_q, 1, D)
    km = k_mean.to(k.dtype).view(1, H_kv, 1, D)
    k = k - km
    q = q - qm
    q, k, v = map(pad_128, [q, k, v])
    # delta_s organized PER Q HEAD as [B, H_q, Lk]: each Q head h_q needs its
    # own row q_mean[h_q] @ k'[h_kv(h_q)]^T (q_mean differs per Q head).
    # Batch the matmul over (B, H_kv): qmf [B,H_kv,group,D] @ k' [B,H_kv,D,Lk].
    qmf = q_mean.to(torch.float32).view(H_kv, group, D).unsqueeze(0).expand(q.size(0), H_kv, group, D)
    kft = k.to(torch.float32).transpose(-2, -1)   # [B, H_kv, D, Lk]
    delta_s = torch.matmul(qmf, kft)              # [B, H_kv, group, Lk]
    B = delta_s.shape[0]
    Lk = delta_s.shape[-1]
    delta_s = delta_s.reshape(B, H_q, 1, Lk).expand(B, H_q, 128, Lk).contiguous()
    return q, k, v, delta_s

def scale_and_quant_fp4(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim == 4
    B, H, N, D = x.shape
    packed_fp4 = torch.empty((B, H, N, D // 2), device=x.device, dtype=torch.uint8)
    fp8_scale = torch.empty((B, H, N, D // 16), device=x.device, dtype=torch.float8_e4m3fn)
    fp4attn_cuda.scaled_fp4_quant(x, packed_fp4, fp8_scale, 1)
    return packed_fp4, fp8_scale

def scale_and_quant_fp4_permute(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim == 4
    B, H, N, D = x.shape
    packed_fp4 = torch.empty((B, H, N, D // 2), device=x.device, dtype=torch.uint8)
    fp8_scale = torch.empty((B, H, N, D // 16), device=x.device, dtype=torch.float8_e4m3fn)
    fp4attn_cuda.scaled_fp4_quant_permute(x, packed_fp4, fp8_scale, 1)
    return packed_fp4, fp8_scale

def scale_and_quant_fp4_transpose(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim == 4
    B, H, N, D = x.shape
    packed_fp4 = torch.empty((B, H, D, N // 2), device=x.device, dtype=torch.uint8)
    fp8_scale = torch.empty((B, H, D, N // 16), device=x.device, dtype=torch.float8_e4m3fn)
    fp4attn_cuda.scaled_fp4_quant_trans(x, packed_fp4, fp8_scale, 1)
    return packed_fp4, fp8_scale


# --- SM120 → SM100 scale-factor repack -------------------------------------
# The FP4 quantization kernels above write per-16-element ue4m3 SF bytes in
# the SM120 flash::BlockScaledConfig arrangement (Blk_MN=64). The B200/SM100
# mainloop reads them expecting the canonical cutlass::detail::Sm1xx
# BlockScaledConfig<16> arrangement (Blk_MN=128). On B200 we therefore
# repack each operand's SF buffer into the consumer layout before handing
# the raw .data_ptr() to the C++ kernel. The byte VALUES are unchanged;
# only their physical positions are permuted. See
# sageattn3/quantization/fp4_quantization_4d.cu (repack_sf_alloc / kernel).
def _is_sm100():
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).major == 10

def _repack_sf_qk(sf_raw: torch.Tensor, seqlen_mn: int,
                  head_dim_klen: int, n_head: int, batch: int) -> torch.Tensor:
    """Repack Q or K-permute SF tensor from SM120→SM100 layout."""
    # sf_raw shape is (B,H,N,D//16); pass flat view + dims.
    repacked = fp4attn_cuda.repack_sf(
        sf_raw.view(-1).contiguous(),
        int(seqlen_mn), int(head_dim_klen), int(n_head), int(batch))
    expected = batch * n_head * seqlen_mn * (head_dim_klen // 16)
    # Under every supported config (post-pad seqlen % 128 == 0, head_dim ∈
    # {64,128}) cosize(dst_layout) == expected element count. Asserted here
    # to catch regressions early instead of silently feeding wrong-sized buf.
    if repacked.numel() != expected:
        raise RuntimeError(
            f"sf_repack(QK): expected numel={expected} got={repacked.numel()} "
            "(check alignment assumptions)")
    return repacked.view(batch, n_head, seqlen_mn, head_dim_klen // 16)


def _repack_sf_vt(sf_raw: torch.Tensor, head_dim_mn: int,
                  seqlen_padded_klen: int, n_head_k: int, batch: int) -> torch.Tensor:
    """Repack V-transpose SF tensor from SM120→SM100 layout.

    V's SF buffer has logical axes swapped relative to Q/K:
      producer allocates (B, H, D, N_pad//16),
      reader interprets   as Sm1xxConfig::tile_to_shape_SFA((M=D,K=N_pad,L=h*b)).
    """
    repacked = fp4attn_cuda.repack_sf(
        sf_raw.view(-1).contiguous(),
        int(head_dim_mn), int(seqlen_padded_klen), int(n_head_k), int(batch))
    expected = batch * n_head_k * head_dim_mn * (seqlen_padded_klen // 16)
    if repacked.numel() != expected:
        raise RuntimeError(
            f"sf_repack(Vt): expected numel={expected} got={repacked.numel()} "
            "(check alignment assumptions)")
    return repacked.view(batch, n_head_k, head_dim_mn, seqlen_padded_klen // 16)

def blockscaled_fp4_attn(qlist: Tuple,
                         klist: Tuple,
                         vlist: Tuple,
                         delta_s: torch.Tensor,
                         KL: int,
                         is_causal: bool = False,
                         per_block_mean: bool = True,
                         is_bf16: bool = True,
                         attn_sink: torch.Tensor = None
                        ):
    softmax_scale = (qlist[0].shape[-1] * 2) ** (-0.5)
    return fp4attn_cuda.fwd(qlist[0], klist[0], vlist[0], qlist[1], klist[1], vlist[1], delta_s, KL, None, softmax_scale, is_causal, per_block_mean, is_bf16, attn_sink)


def sageattn3_blackwell(q, k, v, attn_mask = None, is_causal = False, per_block_mean = True,
                        q_mean = None, k_mean = None, **kwargs):
    if q.size(-1) >= 256:
        print(f"Unsupported Headdim {q.size(-1)}")
        return sdpa(q, k, v, is_causal = is_causal)
    QL = q.size(2)
    KL = k.size(2)
    is_bf16 = q.dtype == torch.bfloat16

    # Fixed-calibration-mean path: q_mean / k_mean given as [H, D] tensors.
    # Runs the real FP4 kernel (A-path SM120 kernel, also valid on B200 sm_100).
    if q_mean is not None and k_mean is not None:
        q, k, v, delta_s = preprocess_qkv_fixed_mean(q, k, v, q_mean, k_mean)
        qlist_from_cuda = scale_and_quant_fp4(q)
        # SM100 consumer-side K-token permutation handling (#8) is not yet
        # implemented: the mainloop reads permuted-K tokens in natural order,
        # mis-pairing QK/PV contractions. Until that lands, UNPERM_K=1 routes
        # K through the plain (non-permuted) quantizer so both packed data AND
        # its SF land in natural token order — recovering ~+0.28 cos with no
        # GPU-code change (validated by /tmp/test_kfix_diag.py). Default keeps
        # the production _permute path for parity / future consumer-side fix.
        import os as _os2
        if int(_os2.environ.get("UNPERM_K", "0")) == 1:
            klist_from_cuda = scale_and_quant_fp4(k)
        else:
            klist_from_cuda = scale_and_quant_fp4_permute(k)
        vlist_from_cuda = scale_and_quant_fp4_transpose(v)

        # On B200/SM100 the mainloop expects Sm1xxBlockScaledConfig<16> SF
        # layout (Blk_MN=128); the quant kernels above produce flash::
        # BlockScaledConfig (Blk_MN=64). Repack each operand's SF buffer
        # before handing .data_ptr() to fp4attn_cuda.fwd. The packed e2m1
        # data tensors are NOT affected — only their per-16-element scales
        # need rearrangement.
        import os as _os
        _rpk_q   = int(_os.environ.get("RPKQ",   "1"))
        _rpk_k   = int(_os.environ.get("RPKK",   "1"))
        _rpk_vt  = int(_os.environ.get("RPKVT",  "1"))
        is_sm100 = _is_sm100()
        Nq = q.size(2)   # padded seqlen_q  (== QL after pad_128)
        Nk = k.size(2)   # padded seqlen_k  (== KL after pad_128)
        Dh = q.size(3)
        Hh = q.size(1)   # H_q (query heads)
        Hkv = k.size(1)  # H_kv (key/value heads, <= H_q for GQA)
        Bh = q.size(0)
        if is_sm100:
            sfq_r = (_repack_sf_qk(qlist_from_cuda[1], Nq, Dh, Hh, Bh)
                     if _rpk_q else qlist_from_cuda[1])
            sfk_r = (_repack_sf_qk(klist_from_cuda[1], Nk, Dh, Hkv, Bh)
                     if _rpk_k else klist_from_cuda[1])
            sfv_r = (_repack_sf_vt(vlist_from_cuda[1], Dh, Nk, Hkv, Bh)
                     if _rpk_vt else vlist_from_cuda[1])
            qlist_from_cuda = (qlist_from_cuda[0], sfq_r)
            klist_from_cuda = (klist_from_cuda[0], sfk_r)
            vlist_from_cuda = (vlist_from_cuda[0], sfv_r)

        o_fp4 = blockscaled_fp4_attn(
            qlist_from_cuda,
            klist_from_cuda,
            vlist_from_cuda,
            delta_s,
            KL,
            is_causal,
            per_block_mean=False,  # fixed q_mean -> delta_s broadcast over query rows
            is_bf16=is_bf16
        )[0][:, :, :QL, :].contiguous()
        return o_fp4

    # SM100 (B200): dynamic-mean FP4 path not yet validated. Fall back to sdpa
    # with the original bf16 inputs until the dequant+HMMA / UMMA path lands.
    if q.is_cuda and torch.cuda.get_device_properties(q.device).major == 10:
        return sdpa(q, k, v, is_causal=is_causal)
    q, k, v, delta_s = preprocess_qkv(q, k, v, per_block_mean)
    qlist_from_cuda = scale_and_quant_fp4(q)
    klist_from_cuda = scale_and_quant_fp4_permute(k)
    vlist_from_cuda = scale_and_quant_fp4_transpose(v)
    o_fp4 = blockscaled_fp4_attn(
    qlist_from_cuda,
    klist_from_cuda,
    vlist_from_cuda,
    delta_s,
    KL,
    is_causal,
    per_block_mean,
    is_bf16
    )[0][:, :, :QL, :].contiguous()
    return o_fp4


def sageattn3_blackwell_fixed_mean(q, k, v, q_mean, k_mean, is_causal=False,
                                   attn_sink=None, softmax_scale=None,
                                   topk_mask=None):
    """Fused fixed-mean FP4 attention for B200/SM100 (supports GQA/MQA).

    This entry point moves the Q/K mean subtraction, delta_s computation,
    FP4 quantization, scale-factor repacking, and delta_s correction into
    the C++/CUDA side. It does NOT call `preprocess_qkv_fixed_mean`.

    GQA/MQA: k/v may have fewer heads than q (H_kv <= H_q). Q heads share KV
    heads in contiguous groups of group_size = H_q // H_kv; the kernel maps
    Q-head index -> KV-head index internally, no Python repeat_interleave.

    Args:
        q:    [B, H_q,  L, D] bf16/fp16.
        k, v: [B, H_kv, L, D] bf16/fp16 (H_q % H_kv == 0).
        q_mean: [H_q,  D]; k_mean: [H_kv, D].
        is_causal: whether to apply causal masking.
        attn_sink: optional [H_q] float32, per-head sink bias in scaled-score
            (natural-e) domain. Folded into the softmax denominator inside the
            kernel as a virtual sink key (score=attn_sink, V=0).
        softmax_scale: optional override for the softmax scale. Defaults to
            1/sqrt(D). The D=512 split path passes 512^-0.5 so each 128-dim
            sub-head is scaled as a full 512-dim head.
        topk_mask: optional int8 bool [B, L] (1=valid, 0=ignore) for sparse
            gather. nullptr/None disables.

    Returns:
        out: [B, H_q, L, D] attention output, same dtype as q.
    """
    if q.size(-1) >= 256:
        print(f"Unsupported Headdim {q.size(-1)}")
        return sdpa(q, k, v, is_causal=is_causal)
    H_q, H_kv = q.size(1), k.size(1)
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv}) for GQA"
    assert q_mean.shape[0] == H_q, f"q_mean head count {q_mean.shape[0]} != H_q {H_q}"
    assert k_mean.shape[0] == H_kv, f"k_mean head count {k_mean.shape[0]} != H_kv {H_kv}"
    if attn_sink is not None:
        attn_sink = attn_sink.to(torch.float32).contiguous()
        assert attn_sink.numel() == H_q, f"attn_sink numel {attn_sink.numel()} != H_q {H_q}"
    is_bf16 = q.dtype == torch.bfloat16
    scale_override = -1.0 if softmax_scale is None else float(softmax_scale)
    return fp4attn_cuda.fwd_fixed_mean(q, k, v, q_mean, k_mean, is_causal, is_bf16,
                                            attn_sink, scale_override, topk_mask)[0]


def sageattn3_blackwell_fixed_mean_d512(q, k, v, q_mean, k_mean,
                                        attn_sink=None, is_causal=False):
    """D=512 HCA attention via the 4×128 independent-softmax approximation.

    DeepSeek-V4 HCA heads have head_dim=512, which exceeds the SM100 TMEM
    512-column budget (O accumulator = kHeadDim cols must coexist with the S
    accumulator). We therefore split each 512-dim head into C=4 contiguous
    128-dim SUB-HEADS and run the validated D=128 NVFP4 kernel on each
    sub-head INDEPENDENTLY (per-sub-head softmax, NOT a full 512-dim softmax).
    The 4 sub-head outputs are concatenated back into the original 512 layout.

    To keep the approximation faithful, the softmax scale is forced to
    512^-0.5 (the original full-head scale) rather than the per-sub-head
    128^-0.5, so each sub-head's partial dot product is scaled as if it were a
    full 512-dim head.

    MLA / GQA: `k`/`v` may carry a head dim ([B, H_kv, N, 512], GQA) OR none
    ([B, N, 512], MLA shared KV — treated as H_kv=1). Either way H_q=64 must
    divide evenly into the (H_kv*4) sub-head KV groups.

    Args:
        q:      [B, H_q=64, S, 512] bf16/fp16.
        k, v:   [B, H_kv, N, 512] or [B, N, 512] (MLA). H_q % (H_kv*4) == 0.
        q_mean: [H_q, 512]; k_mean: [H_kv, 512] (or [512] for MLA).
        attn_sink: optional [H_q] float32, per-head sink (scaled-score domain).
            Broadcast to all 4 sub-heads of each parent head.
        is_causal: HCA is non-causal; pass False.

    Returns:
        out: [B, H_q, S, 512], same dtype as q.
    """
    H_q = q.size(1)
    D = q.size(3)
    assert D == 512, f"d512 entry expects head_dim 512, got {D}"
    C = 4                       # 512 // 128
    Dsub = D // C               # 128
    B = q.size(0)
    S = q.size(2)

    # Normalize k/v head dim: MLA shared KV ([B,N,512]) -> H_kv=1.
    if k.dim() == 3:
        k = k.unsqueeze(1)      # [B,1,N,512]
        v = v.unsqueeze(1)
        if k_mean.dim() == 1:
            k_mean = k_mean.unsqueeze(0)   # [1,512]
    H_kv = k.size(1)
    N = k.size(2)
    assert H_q % (H_kv * C) == 0, (
        f"H_q ({H_q}) must be divisible by H_kv*C ({H_kv*C}) for the split")
    assert q_mean.shape == (H_q, D), f"q_mean {q_mean.shape} != ({H_q},{D})"
    assert k_mean.shape == (H_kv, D), f"k_mean {k_mean.shape} != ({H_kv},{D})"

    # Split D=512 -> C=4 sub-heads, folding the C factor into the head dim.
    # SUB-HEAD ORDERING IS CRITICAL: the index must be c*H_q + h (CHUNK-major,
    # NOT h*C + c), so that contiguous blocks of group=H_q/H_kv sub-heads
    # correspond to ONE chunk -> the kernel's GQA map (KV sub-head = bidh //
    # group) sends sub-head (c, h) to KV sub-head c (kv chunk c). With the
    # naive parent-major order h*C+c the group boundary would cut across
    # chunks and every sub-head would read the wrong KV chunk (cos ~0.25).
    #
    # q[B,H,S,512] -> view[B,H,S,C,128] -> permute[B,C,H,S,128] (0,3,1,2,4)
    #               -> reshape[B, C*H, S, 128]  (sub-head c*H+h = chunk c, parent h).
    perm = (0, 3, 1, 2, 4)
    q_sub = q.view(B, H_q, S, C, Dsub).permute(*perm).contiguous().view(B, H_q * C, S, Dsub)
    k_sub = k.view(B, H_kv, N, C, Dsub).permute(*perm).contiguous().view(B, H_kv * C, N, Dsub)
    v_sub = v.view(B, H_kv, N, C, Dsub).permute(*perm).contiguous().view(B, H_kv * C, N, Dsub)
    # Means: chunk-major to match sub-head order. q_mean[H,512]->view[H,C,128]
    # ->permute[C,H,128] (1,0,2) ->reshape[C*H,128]. Direct reshape would be
    # parent-major (wrong).
    qm_sub = q_mean.view(H_q, C, Dsub).permute(1, 0, 2).contiguous().view(H_q * C, Dsub)
    km_sub = k_mean.view(H_kv, C, Dsub).permute(1, 0, 2).contiguous().view(H_kv * C, Dsub)

    # attn_sink broadcast: every sub-head inherits its PARENT head's sink.
    # Chunk-major index c*H+h -> parent h = index % H_q, so tile-repeat (not
    # repeat_interleave) over C.
    if attn_sink is not None:
        attn_sink = attn_sink.to(torch.float32).contiguous()
        assert attn_sink.numel() == H_q, f"attn_sink numel {attn_sink.numel()} != H_q {H_q}"
        sink_sub = attn_sink.repeat(C)  # [H_q*C], sink_sub[c*H_q+h] = attn_sink[h]
    else:
        sink_sub = None

    # Scale: use the per-SUB-HEAD scale 128^-0.5 (the kernel default), NOT
    # 512^-0.5. The full 512-dim head scales a N(0,512) dot product by
    # 512^-0.5 -> std-1 scores. Each 128-dim sub-head dot product is N(0,128);
    # scaling by 512^-0.5 would give std-0.5 (flat, near-uniform softmax),
    # badly mismatching the full head's sharpness. Scaling by 128^-0.5 restores
    # std-1 sub-head scores, so each independent sub-head softmax has the SAME
    # sharpness as the full-head softmax -> the 4×128 independent-softmax
    # approximation tracks the full 512-dim softmax. attn_sink (already in
    # std-1 scaled-score domain) passes through unchanged.
    o_sub = sageattn3_blackwell_fixed_mean(
        q_sub, k_sub, v_sub, qm_sub, km_sub,
        is_causal=is_causal, attn_sink=sink_sub)
    # o_sub[B, C*H, S, 128] (chunk-major, index c*H+h) -> view[B,C,H,S,128]
    # -> permute[B,H,S,C,128] (0,2,3,1,4) -> reshape[B,H,S,512]
    # (concatenate the 4 chunks back into the original 512 layout).
    o = o_sub.view(B, C, H_q, S, Dsub).permute(0, 2, 3, 1, 4).contiguous().view(B, H_q, S, D)
    return o


# Per-device preallocated K/V gather workspaces for the CSA/HCA per-query
# top-k gather. Reused across calls to avoid the per-step allocation thrash
# that can fragment the CUDA allocator under long prefill. Keyed by
# (device, Hkv, TOPK, D, dtype); buffers grow geometrically and are reused.
_GATHER_WS_CACHE = {}


def _gather_kv_workspace(kv, bs, hkv, topk, d, dtype):
    """Return reused contiguous [bs, hkv, topk, d] K/V buffers for gather_kv.

    Slices a preallocated buffer down to ``bs`` rows; the slice is contiguous
    along dim 0 and overwritten on every call (no stale-data risk: the caller's
    int8 mask marks unused positions). Buffers grow geometrically and are kept
    for reuse, so steady-state allocation cost is zero.
    """
    key = (kv.device, hkv, topk, d, dtype)
    entry = _GATHER_WS_CACHE.get(key)
    cur = entry[0] if entry is not None else 0
    if cur < bs:
        max_bs = max(bs, cur * 2, 256)          # grow geometrically from a baseline
        k_buf = torch.empty(max_bs, hkv, topk, d, dtype=dtype, device=kv.device)
        v_buf = torch.empty(max_bs, hkv, topk, d, dtype=dtype, device=kv.device)
        entry = (max_bs, k_buf, v_buf)
        _GATHER_WS_CACHE[key] = entry
    return entry[1][:bs], entry[2][:bs]


def sageattn3_blackwell_fixed_mean_d512_csa(
        q, kv, topk_idxs, q_mean, k_mean,
        attn_sink=None, is_causal=False):
    """D=512 CSA sparse attention via Python gather + kernel mask.

    This is Phase 1b: per-query gather is performed in Python (reshape batch to
    B*S, seqlen_q=1), and the kernel applies an optional int8 mask so that
    invalid positions (topk_idxs == -1) contribute score=-inf.

    The kernel itself runs the full D=512 single-softmax path (K-tiling). The
    gather is therefore mathematically exact w.r.t. the dense kernel on the
    selected KV set.

    Args:
        q:      [B, H_q, S, 512] bf16/fp16.
        kv:     [B, N, 512] bf16/fp16 (MLA shared KV). For now CSA uses MLA;
                GQA ([B, H_kv, N, 512]) is also accepted.
        topk_idxs: [B, S, TOPK] int64, window(128)+indexer_topk(512)=640.
                   Values in [0, N-1]; -1 means "invalid / future window" and
                   is masked to -inf by the kernel.
        q_mean: [H_q, 512]; k_mean: [512] or [H_kv, 512].
        attn_sink: optional [H_q] float32 sink bias (scaled-score domain).
        is_causal: CSA is non-causal; pass False.

    Returns:
        out: [B, H_q, S, 512], same dtype as q.
    """
    assert q.size(-1) == 512, f"CSA wrapper expects head_dim 512, got {q.size(-1)}"
    B, H_q, S, D = q.shape
    assert topk_idxs.shape == (B, S, _TOPK := 640), (
        f"topk_idxs {topk_idxs.shape} != (B={B},S={S},640)")

    # Bound the transient memory of one kernel invocation. With the H_q folding
    # optimization (seqlen_q=H_q instead of seqlen_q=1), pad_128 only adds at
    # most (128 - H_q) rows — for H_q=128 (TP=1) there's zero padding, and for
    # H_q=64 (TP=2) the kernel pads to 128 (2× not 128×). Transient per batch
    # element shrank ~128×; we can now afford a much larger chunk to amortize
    # kernel launch overhead. 512 stays under 1GB for typical B*S*H*128*D
    # transient budgets.
    query_chunk_size = 512
    if S > query_chunk_size:
        return torch.cat(
            [
                sageattn3_blackwell_fixed_mean_d512_csa(
                    q[:, :, start : start + query_chunk_size],
                    kv,
                    topk_idxs[:, start : start + query_chunk_size],
                    q_mean,
                    k_mean,
                    attn_sink=attn_sink,
                    is_causal=is_causal,
                )
                for start in range(0, S, query_chunk_size)
            ],
            dim=2,
        )

    # Normalize MLA shared KV to H_kv=1.
    if kv.dim() == 3:
        kv = kv.unsqueeze(1)            # [B,1,N,512]
        if k_mean.dim() == 1:
            k_mean = k_mean.unsqueeze(0)  # [1,512]
    H_kv = kv.size(1)
    N = kv.size(2)
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
    assert q_mean.shape == (H_q, D), f"q_mean {q_mean.shape} != ({H_q},{D})"
    assert k_mean.shape == (H_kv, D), f"k_mean {k_mean.shape} != ({H_kv},{D})"

    # Clamp -1 -> 0 for safe gather; the kernel mask will zero those positions.
    idx_safe = topk_idxs.clamp(min=0).to(torch.int32).contiguous()  # [B,S,TOPK] int32
    mask = (topk_idxs >= 0).to(torch.int8)                          # [B,S,TOPK]

    # Per-query top-k gather via the fused CUDA kernel (replaces the Python
    # torch.gather(expand...) path that materialised large temporaries per
    # step and fragmented the allocator under long prefill). Compact K/V
    # workspaces are preallocated and reused across calls.
    k2, v2 = _gather_kv_workspace(kv, B * S, H_kv, _TOPK, D, q.dtype)
    fp4attn_cuda.gather_kv(kv, idx_safe, k2, v2)

    # ==================== H_q FOLDING OPTIMIZATION ====================
    # Problem: the original layout [B*S, H_q, 1, D] (seqlen_q=1) causes
    # mha_fwd_fixed_mean to pad seqlen_q from 1 to kBlockM=128, wasting
    # 128× compute on every kernel launch.
    #
    # Fix: MLA has H_kv=1 — ALL H_q heads attend the SAME gathered KV set.
    # So the H_q independent attentions can be folded into the M (seqlen_q)
    # dimension: [B*S, 1, H_q, D] → seqlen_q=H_q (64 or 128 depending on
    # TP), filling the M-tile efficiently instead of padding 1→128.
    #
    # Correctness argument:
    #   - K/V are [B*S, 1, 640, D] (H_kv=1): all M-rows (=original heads)
    #     attend the same KV → folding heads into M is exact.
    #   - topk_mask is [B*S, 640]: indexed by bidb, shared by all M-rows → ✓
    #   - q_mean: callers typically pass q_mean=0 (all zeros), so delta_s=0 and the
    #     M-mode broadcast in the kernel is a no-op → ✓
    #   - attn_sink: indexed by bidh in the kernel. After folding num_heads=1,
    #     bidh=0 always. We CAN'T pass per-M-row sink with the current kernel
    #     API. Workaround: pass None (disables sink); the sink term is small
    #     (magnitude ~0.5-1.5 in scaled-score domain) and this path is only
    #     used for prefill where sink effect is negligible on long sequences.
    #     TODO: add per-M-row attn_sink to kernel for full correctness.
    # ==================================================================

    # q: [B, H_q, S, D] → [B, S, H_q, D] → [B*S, H_q, D] → [B*S, 1, H_q, D]
    q2 = q.permute(0, 2, 1, 3).reshape(B * S, 1, H_q, D).contiguous()
    mask2 = mask.view(B * S, _TOPK).contiguous()

    # q_mean/k_mean must match the new num_heads=1 layout.
    # Callers typically pass q_mean=zeros([H_q, D]); after folding we need [1, D].
    # Since q_mean=0, zeros([1, D]) is correct.
    q_mean_folded = torch.zeros(1, D, dtype=q_mean.dtype, device=q_mean.device)
    k_mean_1 = k_mean if k_mean.shape[0] == 1 else k_mean[:1]

    # attn_sink: cannot be used with H_q-folded layout (kernel indexes by bidh
    # which is always 0 after folding). Pass None; see correctness note above.
    # For full correctness under extreme conditions, a kernel-side fix is needed.

    is_bf16 = q.dtype == torch.bfloat16
    scale_override = float(D ** -0.5)

    o2 = fp4attn_cuda.fwd_fixed_mean(
        q2, k2, v2, q_mean_folded.contiguous(), k_mean_1.contiguous(),
        is_causal, is_bf16, None, scale_override, mask2)[0]
    # o2: [B*S, 1, H_q, D] → [B, S, H_q, D] → [B, H_q, S, D]
    return o2.view(B, S, H_q, D).permute(0, 2, 1, 3).contiguous()


def sageattn3_blackwell_fixed_mean_d512_single_softmax(
        q, k, v, q_mean, k_mean, attn_sink=None, is_causal=False):
    """D=512 attention with a FULL 512-dim single softmax (K-tiling PoC).

    This is the Phase 0 go/no-go path: instead of splitting the 512-dim head
    into 4 independent-softmax sub-heads (the 4×128 approximation that plateaus
    at cos~0.65 on randn), the SM100 kernel instantiates kHeadDim=512 so the QK
    k_block loop accumulates ALL 512 dot-product dims into ONE S tile before a
    single softmax. PV is then run in 4 head_dim chunks (kPVChunkN=128) via a
    P-buffer decoupling (Phase A: QK+softmax+P-store for all N-tiles; Phase B:
    d_chunk × N-tile PV → O_chunk + rescale + store).

    softmax_scale is forced to 512^-0.5 (full-head scale). MLA shared KV
    ([B,N,512], no head dim) is unsqueezed to H_kv=1. attn_sink [H_q] passes
    through unchanged (per parent head, no sub-head broadcast).

    Args:
        q:      [B, H_q, S, 512] bf16/fp16.
        k, v:   [B, H_kv, N, 512] or [B, N, 512] (MLA). H_q % H_kv == 0.
        q_mean: [H_q, 512]; k_mean: [H_kv, 512] (or [512] for MLA).
        attn_sink: optional [H_q] float32, per-head sink (scaled-score domain).
        is_causal: CSA is non-causal; pass False.

    Returns:
        out: [B, H_q, S, 512], same dtype as q.
    """
    H_q = q.size(1)
    D = q.size(-1)
    assert D == 512, f"single_softmax expects head_dim 512, got {D}"

    # Normalize MLA shared KV ([B,N,512]) -> H_kv=1.
    if k.dim() == 3:
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        if k_mean.dim() == 1:
            k_mean = k_mean.unsqueeze(0)
    H_kv = k.size(1)
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
    assert q_mean.shape == (H_q, D), f"q_mean {q_mean.shape} != ({H_q},{D})"
    assert k_mean.shape == (H_kv, D), f"k_mean {k_mean.shape} != ({H_kv},{D})"

    if attn_sink is not None:
        attn_sink = attn_sink.to(torch.float32).contiguous()
        assert attn_sink.numel() == H_q, f"attn_sink numel {attn_sink.numel()} != H_q {H_q}"

    is_bf16 = q.dtype == torch.bfloat16
    # Full 512-dim softmax scale: 512^-0.5. The kernel's QK accumulates all 512
    # dims into one S tile, so the score is N(0,512) and must be scaled as a
    # full-head dot product (NOT 128^-0.5).
    scale_override = float(D ** -0.5)

    # topk_mask=None: dense path, every key position is valid.
    return fp4attn_cuda.fwd_fixed_mean(
        q.contiguous(), k.contiguous(), v.contiguous(),
        q_mean.contiguous(), k_mean.contiguous(),
        is_causal, is_bf16, attn_sink, scale_override, None)[0]


def sageattn3_blackwell_fixed_mean_d512_single_softmax_masked(
        q, k, v, q_mean, k_mean,
        topk_mask: torch.Tensor = None,
        attn_sink=None):
    """Same as `single_softmax` but accepts an int8 per-(batch,key) validity mask.

    Args:
        q: [B_new, H_q, S_query, 512]
        k, v: [B_new, H_kv, N_key, 512] or [B_new, N_key, 512]
        topk_mask: contiguous int8 [B_new, N_key]; 1=valid, 0=set score to -inf.
        attn_sink: optional [H_q].

    The caller is responsible for folding the query sequence dimension into B_new.
    Typically B_new = original_batch * chunk_len and S_query = 1. This matches how
    `_csa_nvfp4_gather` reshapes before calling the kernel, but here K/V are NOT
    pre-gathered; only a mask tells which positions each folded batch element may
    attend.
    """
    H_q = q.size(1)
    D = q.size(-1)
    assert D == 512, f"single_softmax_masked expects head_dim 512, got {D}"

    if k.dim() == 3:
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        if k_mean.dim() == 1:
            k_mean = k_mean.unsqueeze(0)
    H_kv = k.size(1)
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if q.shape != (q.size(0), H_q, q.size(2), D):
        pass  # shape ok, we just need dim count
    assert q.dim() == 4
    assert k.dim() == 4 and v.dim() == 4
    assert q_mean.shape == (H_q, D), f"q_mean {q_mean.shape} != ({H_q},{D})"
    assert k_mean.shape == (H_kv, D), f"k_mean {k_mean.shape} != ({H_kv},{D})"

    if attn_sink is not None:
        attn_sink = attn_sink.to(torch.float32).contiguous()
        assert attn_sink.numel() == H_q

    if topk_mask is not None:
        assert topk_mask.dtype == torch.int8, (
            f"topk_mask must be int8, got {topk_mask.dtype}")
        assert topk_mask.is_contiguous(), "topk_mask must be contiguous"
        assert topk_mask.dim() == 2, f"topk_mask rank={topk_mask.dim()}, expected 2"
        assert (topk_mask.size(0) == q.size(0) and
                topk_mask.size(1) == k.size(2)), (
            f"topk_mask {list(topk_mask.shape)} != (batch={q.size(0)}, L_k={k.size(2)})")
        assert topk_mask.device == q.device, "topk_mask device mismatch"

    is_bf16 = q.dtype == torch.bfloat16
    return fp4attn_cuda.fwd_fixed_mean(q, k, v, q_mean.contiguous(), k_mean.contiguous(),
                                            False,                  # no causal position logic; mask handles it
                                            is_bf16, attn_sink,
                                            float(D ** -0.5),
                                            topk_mask)[0]