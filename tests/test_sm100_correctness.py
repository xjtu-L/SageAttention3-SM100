"""End-to-end numerical correctness test for the SM100/B200 NVFP4 attention kernel.

This is the reference-implementation smoke test: it runs the real FP4 kernel via
`sageattn3_blackwell(..., q_mean=..., k_mean=...)` and compares against PyTorch
SDPA on the original bf16 inputs using cosine similarity.

IMPORTANT: the SM100 port currently requires two conditions to take the correct
code path:

1. `UNPERM_K=1` must be set before importing `sageattn3` (the K-token
   permutation is still handled as a Python shim in this reference impl).
2. `q_mean` and `k_mean` must be passed explicitly; otherwise `api.py` falls
   back to PyTorch SDPA on B200 and the test would trivially report cos=1.0
   without ever launching the FP4 kernel.

Run with:
    pytest tests/test_sm100_correctness.py -v

The thresholds below reflect the reference-implementation accuracy floor on the
current B200/SM100 port.  See HANDOFF.md and the memory
`sm100-nvfp4-attention-port-pitfalls.md` for the diagnostic history.
"""
import os

# Must be set BEFORE importing sageattn3, because the K-permutation shim is read
# at module-import time in the quantization path.
os.environ.setdefault("UNPERM_K", "1")

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from sageattn3.api import preprocess_qkv_fixed_mean, sageattn3_blackwell


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    return float(a @ b / (a.norm() * b.norm() + 1e-8))


def _make_inputs(B: int, H: int, Lq: int, Lk: int, D: int, dist: str, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.randn(B, H, Lq, D, generator=g, device="cuda", dtype=torch.bfloat16)
    scale = {"std": 1.0, "narrow": 0.5, "wide": 3.0}[dist]
    q = t * scale
    # For this reference test we use self-attention-style shapes (Lq == Lk).
    k = torch.randn(B, H, Lk, D, generator=g, device="cuda", dtype=torch.bfloat16) * scale
    v = torch.randn(B, H, Lk, D, generator=g, device="cuda", dtype=torch.bfloat16)
    return q, k, v


def _run_case(B: int, H: int, L: int, D: int, dist: str, seed: int = 0):
    q, k, v = _make_inputs(B, H, L, L, D, dist, seed)

    # Fixed calibration means [H, D] as required by the FP4 path.
    q_mean = q.mean(dim=(0, 2)).to(torch.bfloat16)
    k_mean = k.mean(dim=(0, 2)).to(torch.bfloat16)

    ref = sdpa(q, k, v, is_causal=False)
    out = sageattn3_blackwell(
        q.clone(), k.clone(), v.clone(),
        is_causal=False, q_mean=q_mean, k_mean=k_mean,
    )
    return _cos(out, ref)


@pytest.mark.parametrize("L", [128, 256, 512])
def test_sm100_std(L: int):
    """Standard Gaussian input; cos should be comfortably above 0.95."""
    c = _run_case(1, 1, L, 128, "std")
    print(f"std L={L} cos={c:.4f}")
    assert c >= 0.95, f"std L={L} cos={c:.4f} < 0.95"


@pytest.mark.parametrize("L", [128, 512])
def test_sm100_narrow(L: int):
    """Narrow Gaussian input; quantization noise is small."""
    c = _run_case(1, 1, L, 128, "narrow")
    print(f"narrow L={L} cos={c:.4f}")
    assert c >= 0.95, f"narrow L={L} cos={c:.4f} < 0.95"


def test_sm100_wide():
    """Wide Gaussian input; reported but not hard-asserted.

    The wide distribution pushes attention scores far from the origin, so the
    e2m1 quantization of the probability matrix P is intrinsically noisier.
    REF_upper (input-only quantization ceiling) for this case is ~0.94, and the
    two-phase reference is ~0.90.  A cos around 0.93 is therefore at the
    theoretical best-effort neighborhood for this reference implementation.
    """
    c = _run_case(1, 1, 128, 128, "wide")
    print(f"wide L=128 cos={c:.4f} (near input-quantization ceiling ~0.94)")
    # Soft guard: if it suddenly drops well below 0.90, something regressed.
    assert c >= 0.90, f"wide L=128 cos={c:.4f} < 0.90 (possible regression)"


if __name__ == "__main__":
    # Simple CLI runner for users without pytest installed.
    import sys
    torch.cuda.synchronize()
    for L in (128, 256, 512):
        test_sm100_std(L)
    for L in (128, 512):
        test_sm100_narrow(L)
    test_sm100_wide()
    print("All SM100 correctness checks passed.")
    sys.exit(0)
