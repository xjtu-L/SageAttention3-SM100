/*
 * gather_kv.cuh — Per-query top-k gather of MLA shared KV into a compact
 * [B*S, Hkv, T, D] workspace.
 *
 * Replaces the Python torch.gather(expand...) path in
 * sageattn3_blackwell_fixed_mean_d512_csa (api.py), which materialised
 * large temporaries per prefill step and fragmented the CUDA allocator
 * under long prefill. This kernel does the
 * gather in one fused pass into preallocated, reused output buffers.
 *
 * One CUDA block per (query, topk-slot); coalesced copy of D elements per head.
 * MLA shared KV => V == K, so both outputs are filled from the same kv read.
 *
 *   kv    : [B, Hkv, N, D] (bf16/fp16), MLA shared KV (Hkv==1 typical)
 *   topk  : [B, S, T] int32; -1 = invalid (clamped to 0 here; the caller's
 *           int8 mask zeroes the softmax score for those positions downstream)
 *   k_out : [B*S, Hkv, T, D] preallocated, contiguous
 *   v_out : [B*S, Hkv, T, D] preallocated, contiguous (MLA v==k)
 */

#pragma once

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>

template <typename scalar_t>
__global__ void gather_kv_kernel(
    const scalar_t* __restrict__ kv,    // [B, Hkv, N, D]
    const int* __restrict__ topk,       // [B, S, T] int32, -1 = invalid
    scalar_t* __restrict__ k_out,       // [B*S, Hkv, T, D]
    scalar_t* __restrict__ v_out,       // [B*S, Hkv, T, D] (MLA v==k)
    int B, int S, int T, int N, int Hkv, int D) {
    long qt = blockIdx.x;
    int t = qt % T;
    long qg = qt / T;                 // b * S + s  (global query index)
    int s = qg % S;
    int b = qg / S;
    int kv_idx = topk[((long)b * S + s) * T + t];
    if (kv_idx < 0 || kv_idx >= N) kv_idx = 0;  // mask handles validity in the attn kernel
    long kv_base = (long)b * Hkv * N * D;
    long out_base = qg * Hkv * T * D;
    for (int h = 0; h < Hkv; ++h) {
        const scalar_t* src = kv + kv_base + (long)h * N * D + (long)kv_idx * D;
        scalar_t* dk = k_out + out_base + (long)h * T * D + (long)t * D;
        scalar_t* dv = v_out + out_base + (long)h * T * D + (long)t * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            scalar_t x = src[i];
            dk[i] = x;
            dv[i] = x;
        }
    }
}
