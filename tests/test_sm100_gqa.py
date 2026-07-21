"""GQA/MQA correctness for the SM100/B200 fixed-mean attention kernel.

Verifies sageattn3_blackwell_fixed_mean against torch sdpa when key/value
have FEWER heads than query (num_heads_q > num_heads_kv), across the
Qwen2.5 family (group sizes 6/8/7) and edge cases.

Reference: expand K/V to Q-head count via repeat_interleave (the standard
GQA grouping h_kv = h_q // group_size, identical to sdpa's built-in GQA),
then run plain MHA sdpa.

Run:
    pytest tests/test_sm100_gqa.py -v
    UNPERM_K=1 pytest tests/test_sm100_gqa.py -v
"""
import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from sageattn3.api import sageattn3_blackwell_fixed_mean

THRESH = 0.95


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    return float(a @ b / (a.norm() * b.norm() + 1e-8))


def _make_inputs(B, H_q, H_kv, Lq, Lk, D, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, H_q,  Lq, D, generator=g, device="cuda", dtype=dtype)
    k = torch.randn(B, H_kv, Lk, D, generator=g, device="cuda", dtype=dtype)
    v = torch.randn(B, H_kv, Lk, D, generator=g, device="cuda", dtype=dtype)
    return q, k, v


def _run_case(B, H_q, H_kv, Lq, Lk, D, is_causal=False,
              dtype=torch.bfloat16, seed=0):
    assert H_q % H_kv == 0, f"H_q {H_q} not divisible by H_kv {H_kv}"
    group = H_q // H_kv
    q, k, v = _make_inputs(B, H_q, H_kv, Lq, Lk, D, dtype, seed)
    q_mean = q.mean(dim=(0, 2)).to(dtype)   # [H_q,  D]
    k_mean = k.mean(dim=(0, 2)).to(dtype)   # [H_kv, D]

    # Reference: expand K/V to Q-head count (GQA groups h_kv = h_q // group),
    # then plain MHA sdpa. Version-independent (no reliance on sdpa GQA).
    k_ref = k.repeat_interleave(group, dim=1)
    v_ref = v.repeat_interleave(group, dim=1)
    ref = sdpa(q, k_ref, v_ref, is_causal=is_causal)

    out = sageattn3_blackwell_fixed_mean(
        q.clone(), k.clone(), v.clone(), q_mean, k_mean, is_causal=is_causal)
    return _cos(out, ref)


# --- Qwen2.5 family: group sizes 6 / 8 / 7 -------------------------------
@pytest.mark.parametrize("H_q,H_kv", [(12, 2), (16, 2), (28, 4)],
                         ids=["qwen25-1.5B-g6", "qwen25-3B-g8", "qwen25-7B-g7"])
def test_qwen25_family(H_q, H_kv):
    c = _run_case(1, H_q, H_kv, 256, 256, 128)
    print(f"Qwen2.5 {H_q}/{H_kv} cos={c:.4f}")
    assert c >= THRESH, f"Qwen2.5 {H_q}/{H_kv} cos={c:.4f} < {THRESH}"


def test_small_group2():
    c = _run_case(1, 4, 2, 256, 256, 128)
    print(f"small group2 cos={c:.4f}")
    assert c >= THRESH


def test_mqa():
    c = _run_case(1, 8, 1, 256, 256, 128)
    print(f"MQA 8/1 cos={c:.4f}")
    assert c >= THRESH


def test_head_dim_64():
    c = _run_case(1, 4, 2, 256, 256, 64)
    print(f"D=64 cos={c:.4f}")
    assert c >= THRESH


def test_causal():
    c = _run_case(1, 8, 2, 256, 256, 128, is_causal=True)
    print(f"causal 8/2 cos={c:.4f}")
    assert c >= THRESH


def test_multi_batch():
    c = _run_case(2, 4, 2, 256, 256, 128)
    print(f"B=2 cos={c:.4f}")
    assert c >= THRESH


def test_non_aligned_seq():
    c = _run_case(1, 4, 2, 129, 129, 128)
    print(f"L=129 cos={c:.4f}")
    assert c >= THRESH


def test_cross_attention():
    # Lq != Lk, non-causal only.
    c = _run_case(1, 4, 2, 128, 256, 128)
    print(f"cross Lq=128 Lk=256 cos={c:.4f}")
    assert c >= THRESH


def test_fp16():
    c = _run_case(1, 4, 2, 256, 256, 128, dtype=torch.float16)
    print(f"fp16 cos={c:.4f}")
    # NOTE: the SM100 kernel traits default ElementOut to bf16 (known baseline
    # issue), which can corrupt fp16 outputs. We still assert so a regression
    # surfaces; if this fails in isolation while bf16 passes, it is that known
    # dtype bug, not the GQA change.
    assert c >= THRESH, f"fp16 cos={c:.4f} < {THRESH}"


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("cfg", [(28, 4), (8, 1), (4, 2)], ids=["g7", "mqa", "g2"])
def test_seed_sweep(seed, cfg):
    H_q, H_kv = cfg
    c = _run_case(1, H_q, H_kv, 256, 256, 128, seed=seed)
    print(f"seed={seed} {H_q}/{H_kv} cos={c:.4f}")
    assert c >= THRESH, f"seed={seed} {H_q}/{H_kv} cos={c:.4f} < {THRESH}"


if __name__ == "__main__":
    import sys
    torch.cuda.synchronize()
    for cfg in [(12, 2), (16, 2), (28, 4)]:
        test_qwen25_family(*cfg)
    test_small_group2()
    test_mqa()
    test_head_dim_64()
    test_causal()
    test_multi_batch()
    test_non_aligned_seq()
    test_cross_attention()
    test_fp16()
    for seed in (0, 1, 42):
        for cfg in [(28, 4), (8, 1), (4, 2)]:
            test_seed_sweep(seed, cfg)
    print("All GQA checks passed.")
    sys.exit(0)
