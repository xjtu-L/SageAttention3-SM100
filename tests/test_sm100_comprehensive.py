"""Comprehensive correctness test for the fused fixed-mean SM100/B200 attention.

This test pushes the `sageattn3_blackwell_fixed_mean` entry point beyond the
reference smoke tests by exercising:

    * non-128-multiple sequence lengths (padding corner cases)
    * multi-batch / multi-head configurations
    * both bf16 and fp16
    * causal and non-causal masks
    * cross-attention (Lq != Lk)
    * multiple input distributions

Run with:
    UNPERM_K=1 pytest tests/test_sm100_comprehensive.py -v

Expected: all assertions pass on B200/SM100 within the stated cosine thresholds.
"""
import os

# The K-token permutation shim must be set BEFORE importing sageattn3.
os.environ.setdefault("UNPERM_K", "1")

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from sageattn3.api import sageattn3_blackwell_fixed_mean


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two tensors."""
    a = a.flatten().float()
    b = b.flatten().float()
    return float(a @ b / (a.norm() * b.norm() + 1e-8))


def _make_inputs(
    B: int,
    H: int,
    Lq: int,
    Lk: int,
    D: int,
    dtype: torch.dtype,
    dist: str,
    seed: int = 0,
):
    """Generate q, k, v and the corresponding fixed calibration means."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale = {"std": 1.0, "narrow": 0.5, "wide": 3.0}[dist]
    q = torch.randn(B, H, Lq, D, generator=g, device="cuda", dtype=dtype) * scale
    k = torch.randn(B, H, Lk, D, generator=g, device="cuda", dtype=dtype) * scale
    v = torch.randn(B, H, Lk, D, generator=g, device="cuda", dtype=dtype)
    return q, k, v


def _compute_means(q: torch.Tensor, k: torch.Tensor):
    """Compute per-head fixed means [H, D] as required by the API."""
    q_mean = q.mean(dim=(0, 2)).to(q.dtype)
    k_mean = k.mean(dim=(0, 2)).to(k.dtype)
    return q_mean, k_mean


def _run_case(
    B: int,
    H: int,
    Lq: int,
    Lk: int,
    D: int,
    dtype: torch.dtype,
    dist: str,
    is_causal: bool,
    seed: int = 0,
):
    """Run one fixed-mean kernel case and return cos similarity vs SDPA."""
    q, k, v = _make_inputs(B, H, Lq, Lk, D, dtype, dist, seed)
    q_mean, k_mean = _compute_means(q, k)

    ref = sdpa(q, k, v, is_causal=is_causal)
    out = sageattn3_blackwell_fixed_mean(
        q.clone(),
        k.clone(),
        v.clone(),
        q_mean,
        k_mean,
        is_causal=is_causal,
    )
    return _cos(out, ref)


# -----------------------------------------------------------------------------
# Core smoke tests (similar coverage to the reference test, but via pytest marks)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("L", [128, 256, 512])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_std_bf16(L: int, D: int, is_causal: bool):
    c = _run_case(1, 1, L, L, D, torch.bfloat16, "std", is_causal)
    print(f"std bf16 L={L} D={D} causal={is_causal} cos={c:.4f}")
    assert c >= 0.95, f"std bf16 L={L} D={D} causal={is_causal} cos={c:.4f} < 0.95"


@pytest.mark.parametrize("L", [128, 256, 512])
@pytest.mark.parametrize("is_causal", [False, True])
def test_narrow_bf16(L: int, is_causal: bool):
    c = _run_case(1, 1, L, L, 128, torch.bfloat16, "narrow", is_causal)
    print(f"narrow bf16 L={L} causal={is_causal} cos={c:.4f}")
    assert c >= 0.95, f"narrow bf16 L={L} causal={is_causal} cos={c:.4f} < 0.95"


# -----------------------------------------------------------------------------
# Padding corner cases: sequence lengths that are NOT multiples of 128.
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("L", [65, 129, 192, 384, 700])
@pytest.mark.parametrize("is_causal", [False, True])
def test_non_128_multiple(L: int, is_causal: bool):
    """Verify that internal padding to 128 does not corrupt the valid prefix.

    Because the FP4 scale factors are computed over the padded tensor, heavy
    padding can slightly change quantization scaling.  We therefore use a
    relaxed threshold for these cases.
    """
    c = _run_case(1, 1, L, L, 128, torch.bfloat16, "std", is_causal)
    print(f"non-128-multiple L={L} causal={is_causal} cos={c:.4f}")
    # L < 128 pads to 128; larger values pad to next multiple of 128.
    # We allow a small accuracy hit from scale computation over pad zeros.
    threshold = 0.93 if L < 128 else 0.95
    assert c >= threshold, (
        f"non-128-multiple L={L} causal={is_causal} cos={c:.4f} < {threshold}"
    )


# -----------------------------------------------------------------------------
# Multi-batch / multi-head
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("B", [2, 4])
@pytest.mark.parametrize("H", [2, 4, 8])
def test_multi_batch_multi_head(B: int, H: int):
    c = _run_case(B, H, 256, 256, 128, torch.bfloat16, "std", False)
    print(f"multi-batch B={B} H={H} cos={c:.4f}")
    assert c >= 0.95, f"multi-batch B={B} H={H} cos={c:.4f} < 0.95"


# -----------------------------------------------------------------------------
# Both supported dtypes
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dtype_fp16(dtype: torch.dtype):
    c = _run_case(1, 1, 256, 256, 128, dtype, "std", False)
    print(f"dtype={dtype} cos={c:.4f}")
    assert c >= 0.95, f"dtype={dtype} cos={c:.4f} < 0.95"


# -----------------------------------------------------------------------------
# Cross-attention (Lq != Lk)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "Lq,Lk",
    [
        (128, 256),
        (256, 128),
        (192, 384),
        (384, 192),
    ],
)
def test_cross_attention(Lq: int, Lk: int):
    """q_mean is derived from q (Lq rows), k_mean from k (Lk rows); delta_s
    becomes [B, H, 1, Lk_pad] and is consumed per query tile.
    """
    c = _run_case(1, 1, Lq, Lk, 128, torch.bfloat16, "std", False)
    print(f"cross-attention Lq={Lq} Lk={Lk} cos={c:.4f}")
    assert c >= 0.95, f"cross-attention Lq={Lq} Lk={Lk} cos={c:.4f} < 0.95"


# -----------------------------------------------------------------------------
# Wide distribution (quantization-noise ceiling)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("L", [128, 256])
def test_wide_report(L: int):
    c = _run_case(1, 1, L, L, 128, torch.bfloat16, "wide", False)
    print(f"wide L={L} cos={c:.4f} (near input-quantization ceiling ~0.94)")
    assert c >= 0.90, f"wide L={L} cos={c:.4f} < 0.90 (possible regression)"


# -----------------------------------------------------------------------------
# Determinism / seed sweep
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 42])
def test_seed_sweep(seed: int):
    """Make sure correctness is not tied to a single random seed."""
    c = _run_case(1, 1, 256, 256, 128, torch.bfloat16, "std", False, seed=seed)
    print(f"seed={seed} cos={c:.4f}")
    assert c >= 0.95, f"seed={seed} cos={c:.4f} < 0.95"


# -----------------------------------------------------------------------------
# CLI runner
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    torch.cuda.synchronize()

    # Quick manual run of the key cases when pytest is not available.
    for L in (128, 256, 512):
        for D in (64, 128):
            for causal in (False, True):
                test_std_bf16(L, D, causal)
    for L in (128, 256, 512):
        for causal in (False, True):
            test_narrow_bf16(L, causal)
    for L in (65, 129, 192, 384, 700):
        for causal in (False, True):
            test_non_128_multiple(L, causal)
    test_multi_batch_multi_head(2, 4)
    test_dtype_fp16(torch.bfloat16)
    test_dtype_fp16(torch.float16)
    test_cross_attention(128, 256)
    test_cross_attention(192, 384)
    test_wide_report(128)
    for seed in (0, 1, 42):
        test_seed_sweep(seed)

    print("All comprehensive fixed-mean checks passed.")
    sys.exit(0)
