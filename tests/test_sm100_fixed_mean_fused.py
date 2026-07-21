"""Correctness test for the fused fixed-mean SM100/B200 attention kernel.

This exercises the new `sageattn3_blackwell_fixed_mean` entry point, which
performs Q/K mean subtraction, delta_s computation, FP4 quantization, and the
SM100 UMMA attention kernel entirely on the GPU/C++ side (no Python
preprocessing).

Run with:
    pytest tests/test_sm100_fixed_mean_fused.py -v
"""
import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from sageattn3.api import sageattn3_blackwell_fixed_mean


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    return float(a @ b / (a.norm() * b.norm() + 1e-8))


def _make_inputs(B: int, H: int, Lq: int, Lk: int, D: int, dist: str, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale = {"std": 1.0, "narrow": 0.5, "wide": 3.0}[dist]
    q = torch.randn(B, H, Lq, D, generator=g, device="cuda", dtype=torch.bfloat16) * scale
    k = torch.randn(B, H, Lk, D, generator=g, device="cuda", dtype=torch.bfloat16) * scale
    v = torch.randn(B, H, Lk, D, generator=g, device="cuda", dtype=torch.bfloat16)
    return q, k, v


def _run_case(B: int, H: int, L: int, D: int, dist: str, is_causal: bool, seed: int = 0):
    q, k, v = _make_inputs(B, H, L, L, D, dist, seed)
    q_mean = q.mean(dim=(0, 2)).to(torch.bfloat16)
    k_mean = k.mean(dim=(0, 2)).to(torch.bfloat16)

    ref = sdpa(q, k, v, is_causal=is_causal)
    out = sageattn3_blackwell_fixed_mean(
        q.clone(), k.clone(), v.clone(),
        q_mean, k_mean,
        is_causal=is_causal,
    )
    return _cos(out, ref)


@pytest.mark.parametrize("L", [128, 256, 512])
def test_std_non_causal(L: int):
    c = _run_case(1, 1, L, 128, "std", is_causal=False)
    print(f"std non-causal L={L} cos={c:.4f}")
    assert c >= 0.95, f"std non-causal L={L} cos={c:.4f} < 0.95"


@pytest.mark.parametrize("L", [128, 256, 512])
def test_std_causal(L: int):
    c = _run_case(1, 1, L, 128, "std", is_causal=True)
    print(f"std causal L={L} cos={c:.4f}")
    assert c >= 0.95, f"std causal L={L} cos={c:.4f} < 0.95"


@pytest.mark.parametrize("L", [128, 512])
def test_narrow_non_causal(L: int):
    c = _run_case(1, 1, L, 128, "narrow", is_causal=False)
    print(f"narrow non-causal L={L} cos={c:.4f}")
    assert c >= 0.95, f"narrow non-causal L={L} cos={c:.4f} < 0.95"


@pytest.mark.parametrize("D", [64, 128])
def test_head_dim(D: int):
    c = _run_case(1, 1, 128, D, "std", is_causal=False)
    print(f"std non-causal D={D} cos={c:.4f}")
    assert c >= 0.95, f"std non-causal D={D} cos={c:.4f} < 0.95"


def test_wide_report_only():
    """Wide input: reported but not hard-asserted at 0.95."""
    c = _run_case(1, 1, 128, 128, "wide", is_causal=False)
    print(f"wide L=128 cos={c:.4f} (near input-quantization ceiling ~0.94)")
    assert c >= 0.90, f"wide L=128 cos={c:.4f} < 0.90 (possible regression)"


if __name__ == "__main__":
    import sys
    torch.cuda.synchronize()
    for L in (128, 256, 512):
        test_std_non_causal(L)
        test_std_causal(L)
    for L in (128, 512):
        test_narrow_non_causal(L)
    test_head_dim(64)
    test_head_dim(128)
    test_wide_report_only()
    print("All fixed-mean fused checks passed.")
    sys.exit(0)
