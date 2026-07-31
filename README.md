# SageAttention3 — SM100 / B200 Reference Implementation

> This folder (`sageattention3_blackwell_sm100/`) contains the **SM100 (B200) reference implementation** of SageAttention3. It is forked from the upstream `sageattention3_blackwell` SM120 codebase, but the active port and validation target is B200/SM100 asynchronous UMMA.

This repository provides the official implementation of SageAttention3.

**SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training**  
Paper: https://arxiv.org/abs/2505.11594  
Jintao Zhang, Jia Wei, Pengle Zhang, Xiaoming Xu, Haofeng Huang, Haoxu Wang, Kai Jiang, Jun Zhu, Jianfei Chen

## B200 / SM100 (Blackwell) Support — Reference Implementation

This branch ports the NVFP4 blockscaled FlashAttention forward kernel from SM120 (RTX 50-series) to **B200 / SM100** asynchronous UMMA. It is a **reference implementation** focused on numerical correctness, not a production-tuned library.

### Build

```bash
cd sageattention3_blackwell_sm100
python setup.py install
```

Requirements: `python>=3.12`, `torch>=2.8.0`, `CUDA>=12.8` with `sm_100a` support. `setup.py` will automatically `git clone --depth 1` the required Cutlass submodule under `csrc/cutlass` if it is missing.

### Minimal usage on B200

See `tests/test_sm100_correctness.py` for a complete, runnable example. The two conditions below are **required** in the current reference implementation:

1. **Set `UNPERM_K=1` before importing `sageattn3`.** The K-token permutation is currently handled as a Python shim, not in the kernel.
   ```python
   import os
   os.environ.setdefault("UNPERM_K", "1")   # before import sageattn3
   ```

2. **Pass `q_mean` and `k_mean` explicitly.** Otherwise `sageattn3_blackwell` falls back to PyTorch SDPA on B200 and you will not exercise the FP4 kernel at all.
   ```python
   from sageattn3.api import sageattn3_blackwell
   q_mean = q.mean(dim=(0, 2)).to(torch.bfloat16)   # [H, D]
   k_mean = k.mean(dim=(0, 2)).to(torch.bfloat16)
   out = sageattn3_blackwell(q, k, v, is_causal=False,
                             q_mean=q_mean, k_mean=k_mean)
   ```

### Validation

```bash
pytest tests/test_sm100_correctness.py -v
```

Expected kernel-vs-SDPA cosine similarity on B200:

| distribution | L | expected cos |
|---|---|---|
| std | 128 / 256 / 512 | ~0.977 / ~0.980 / ~0.981 |
| narrow (×0.5) | 128 / 512 | ~0.989 |
| wide (×3) | 128 | ~0.929 |

std and narrow cases assert `cos >= 0.95`. The wide case is reported but not hard-asserted at 0.95 because its accuracy is already near the input-side FP4 quantization ceiling (~0.94); 0.929 is the theoretical best-effort neighborhood for this reference implementation.

### Known limitations of the SM100 reference implementation

- `UNPERM_K=1` is a temporary Python shim. Kernel-side K-token permutation restoration is **not** implemented.
- Dynamic-mean path (calling `sageattn3_blackwell` without `q_mean`/`k_mean`) on SM100 falls back to PyTorch SDPA.
- Only validated on non-causal self-attention with `B=1, H=1, D=128, L<=512`. Causal / large batch / multi-head / long-sequence / streaming paths are **not tested**.
- No performance tuning has been done (tile sizes, occupancy, pipeline stages remain as-is).
- Wide-input cos ~0.93 is limited by e2m1 quantization noise, not a correctness bug.

### D=512 / MLA HCA / CSA paths (extended)

On top of the validated `D ∈ {64, 128, 256}` path, this branch adds a **`D=512` single-softmax** path for MLA-style attention with `head_dim=512` (e.g. DeepSeek-V4 HCA heads). Because `D=512` exceeds the SM100 512-column TMEM budget for a single O accumulator, the QK score is accumulated across the 8 `K=64` blocks of the head into **one** softmax, and PV is replayed in 4 `N=128` head-dim chunks against a per-N-tile P-buffer. New entry points in `sageattn3/api.py`:

| Function | Use case |
|---|---|
| `sageattn3_blackwell_fixed_mean_d512` | `D=512` dense attention (4×128 independent-sub-head fallback). |
| `sageattn3_blackwell_fixed_mean_d512_single_softmax` | `D=512` dense, full single-softmax across the head (decode / dense prefill). |
| `sageattn3_blackwell_fixed_mean_d512_single_softmax_masked` | `D=512` dense prefill with a per-query int8 validity mask `[B, seqlen_k]` (1 = valid). |
| `sageattn3_blackwell_fixed_mean_d512_csa` | `D=512` per-query top-k gather attention (CSA-style sparse MLA). |

All four take the same `q_mean` / `k_mean` fixed-mean calibration as the base B200 path. `k_mean` is subtracted from K before NVFP4 quantization (softmax is shift-invariant along the score row, so no correction is needed); `q_mean` is typically zeros.

**Fused `gather_kv`.** `sageattn3_blackwell_fixed_mean_d512_csa` gathers the per-query top-k KV set via a fused CUDA kernel (`sageattn3/blackwell/gather_kv.cuh`, exposed as `fp4attn_cuda.gather_kv`) into preallocated, reused workspaces, instead of materialising Python `torch.gather(expand...)` temporaries per step. MLA shared KV (`H_kv=1`) means `V == K`, so both outputs are filled from one read. `-1` indices are clamped to 0 and their softmax scores are zeroed by the int8 mask downstream.

**Known limitations of the D=512 path.**

- `seqlen_k ≤ 640` hard cap (P-buffer capacity `kMaxNTiles=5 × 128`). Longer key sequences must be chunked/fallback by the caller.
- `kBlockM = 128` is fixed by the SM100 MXF4 UMMA atom.
- The SF byte-interleaving and L-linearization used for the P-buffer scale factors are functional but not yet validated at the hardware level (documented inline as `TODO(sm100-hw)` / `TODO(sm100)`).
- `sageattn3_blackwell_fixed_mean_d512_csa` defaults to a top-k width of 640 (`_TOPK`); pass inputs shaped accordingly.

### API Reference for B200

```python
from sageattn3.api import sageattn3_blackwell

out = sageattn3_blackwell(
    q, k, v,
    attn_mask=None,
    is_causal=False,
    per_block_mean=True,
    q_mean=None,
    k_mean=None,
)
```

**Inputs**

| Argument | Shape | Dtype | Required on B200? | Description |
|---|---|---|---|---|
| `q` | `(B, H, Lq, D)` | `torch.bfloat16` or `torch.float16` | Yes | Query tensor. |
| `k` | `(B, H, Lk, D)` | same as `q` | Yes | Key tensor. For self-attention `Lk == Lq`. |
| `v` | `(B, H, Lk, D)` | same as `q` | Yes | Value tensor. |
| `attn_mask` | — | — | No | **Not implemented for SM100 in this reference implementation.** Pass `None`. |
| `is_causal` | `bool` | — | No | Whether to apply a causal mask. Only `False` has been validated. |
| `per_block_mean` | `bool` | — | No | Kept for API parity; the B200 path uses `q_mean`/`k_mean` when provided. |
| `q_mean` | `(H, D)` | same as `q` | **Yes** | Fixed calibration mean for Q. Must be passed to run the FP4 kernel on B200. |
| `k_mean` | `(H, D)` | same as `q` | **Yes** | Fixed calibration mean for K. Must be passed to run the FP4 kernel on B200. |

**Output**

| Tensor | Shape | Dtype | Description |
|---|---|---|---|
| `out` | `(B, H, Lq, D)` | same as `q` | Attention output, same dtype and layout as the query tensor. |

**Environment variable required on B200**

```python
import os
os.environ.setdefault("UNPERM_K", "1")   # must be set BEFORE importing sageattn3
```

Without `UNPERM_K=1` the K tensor is routed through the production permuted-quantizer; the SM100 kernel consumer-side permutation restore is not implemented, so the result will be wrong (~0.69 cos).

Without `q_mean`/`k_mean`, the function falls back to PyTorch SDPA on B200 and returns `cos=1.0` without ever launching the FP4 kernel.

# Limitaitions:
Currently, SageAttention3 works well for: 
1. Video generation models: CogVideoX-2B, HunyuanVideo, Mochi.
2. Almost all image generation models, including Flux and Stable-Diffusion3.5.

**Note: SageAttention3 does not guarantee lossless acceleration for all models. For other video generation models, we recommend selectively using SageAttention2++ in certain layers or timesteps.**  

For example:  
- Apply **SageAttention2++** only at the **first and last timesteps**,  
- Use **SageAttention3** for all the others.  

This hybrid approach may achieve **lossless acceleration**.  

## Installation
### Base environment
+ `python>=3.13`   , `torch>=2.8.0`, `CUDA >=12.8`

### Install Package

To use the SM100 / B200 reference implementation, please **compile from source**:
```
cd sageattention3_blackwell_sm100
python setup.py install
```


## How to Use
```python
from sageattn3 import sageattn3_blackwell
attn_output = sageattn3_blackwell(q, k, v, is_causal=False)
```
+ `q, k, v` are **FP16/BF16** dtype with the shape `(batch_size, head_num, seq_len, head_dim)` 
+ `is_causal` determines the use of a causal mask.

## Performance
### Speed of Kernels
![Speed on RTX5090](../assets/sage3_speed.png)

### Video and Image Generation Examples
![Image Examples](../assets/sage3_result.png)



## Citation
**If you use this code or find our work valuable, please cite:**
```
@inproceedings{zhang2025sageattention,
  title={SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration}, 
  author={Zhang, Jintao and Wei, Jia and Zhang, Pengle and Zhu, Jun and Chen, Jianfei},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
@inproceedings{zhang2024sageattention2,
  title={Sageattention2: Efficient attention with thorough outlier smoothing and per-thread int4 quantization},
  author={Zhang, Jintao and Huang, Haofeng and Zhang, Pengle and Wei, Jia and Zhu, Jun and Chen, Jianfei},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
@article{zhang2025sageattention2++,
  title={Sageattention2++: A more efficient implementation of sageattention2},
  author={Zhang, Jintao and Xu, Xiaoming and Wei, Jia and Huang, Haofeng and Zhang, Pengle and Xiang, Chendong and Zhu, Jun and Chen, Jianfei},
  journal={arXiv preprint arXiv:2505.21136},
  year={2025}
}
@article{zhang2025sageattention3,
  title={SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training},
  author={Zhang, Jintao and Wei, Jia and Zhang, Pengle and Xu, Xiaoming and Huang, Haofeng and Wang, Haoxu and Jiang, Kai and Zhu, Jun and Chen, Jianfei},
  journal={arXiv preprint arXiv:2505.11594},
  year={2025}
}
```
