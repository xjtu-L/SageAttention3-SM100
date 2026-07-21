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
                         is_bf16: bool = True
                        ):
    softmax_scale = (qlist[0].shape[-1] * 2) ** (-0.5)
    return fp4attn_cuda.fwd(qlist[0], klist[0], vlist[0], qlist[1], klist[1], vlist[1], delta_s, KL, None, softmax_scale, is_causal, per_block_mean, is_bf16)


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


def sageattn3_blackwell_fixed_mean(q, k, v, q_mean, k_mean, is_causal=False):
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
    is_bf16 = q.dtype == torch.bfloat16
    return fp4attn_cuda.fwd_fixed_mean(q, k, v, q_mean, k_mean, is_causal, is_bf16)[0]