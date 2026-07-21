# SageAttention3 SM100 / B200 fixed-mean Kernel 说明

## 1. 目标

- 输入：`q, k, v` + 离线固定均值 `q_mean, k_mean`。
- `q_mean` / `k_mean` 的维度为 `[head_num, channel_num]`（即 `[H, D]`）。
- 输出：与 `q` 同形状的 attention 结果 `[B, H, L, D]`。
- 全部预处理（减均值、算 `delta_s`、FP4 量化、SF repack、`delta_s` 回加）都在 C++/CUDA 侧完成，**不调用 Python 的 `preprocess_qkv_fixed_mean`**。

## 2. API 入口（输入 / 输出）

### 2.1 签名

```python
from sageattn3 import sageattn3_blackwell_fixed_mean

out = sageattn3_blackwell_fixed_mean(
    q, k, v,
    q_mean, k_mean,
    is_causal=False,
)
```

### 2.2 输入

| 张量 | 形状 | 说明 |
|---|---|---|
| `q` | `[B, H, L, D]` | query，bf16 或 fp16，contiguous |
| `k` | `[B, H, L, D]` | key，bf16 或 fp16，contiguous |
| `v` | `[B, H, L, D]` | value，bf16 或 fp16，contiguous |
| `q_mean` | `[H, D]` | **离线固定 Q 均值**，按 `[head_num, channel_num]` 传入 |
| `k_mean` | `[H, D]` | **离线固定 K 均值**，按 `[head_num, channel_num]` 传入 |
| `is_causal` | `bool` | 是否使用 causal mask |

> `q_mean` / `k_mean` 在 C++ 端自动广播到 `[B, H, 1, D]`，并完成后续所有计算。

### 2.3 输出

| 张量 | 形状 | 说明 |
|---|---|---|
| `out` | `[B, H, L, D]` | attention 输出，类型与 `q` 相同 |

等价公式：

```
Q' = Q - q_mean
K' = K - k_mean
delta_s = q_mean @ K'^T
out = softmax(scale * (Q' @ K'^T + delta_s)) @ V
      = softmax(scale * Q @ K^T) @ V
```

### 2.4 完整示例

```python
import torch
from sageattn3 import sageattn3_blackwell_fixed_mean

B, H, L, D = 1, 1, 128, 128
q = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")

# 离线固定均值，形状 [H, D]
q_mean = q.mean(dim=(0, 2)).to(torch.bfloat16)
k_mean = k.mean(dim=(0, 2)).to(torch.bfloat16)

out = sageattn3_blackwell_fixed_mean(
    q, k, v,
    q_mean, k_mean,
    is_causal=False,
)
# out: [B, H, L, D]
```

## 3. 数据流

```
Python 调用
│
├─ q          [B,H,L,D]
├─ k          [B,H,L,D]
├─ v          [B,H,L,D]
├─ q_mean     [H,D]      ← 固定均值输入
├─ k_mean     [H,D]      ← 固定均值输入
│
▼
sageattn3_blackwell_fixed_mean(q, k, v, q_mean, k_mean, is_causal)
│
▼  C++ / CUDA 端
├─ Q' = Q - broadcast(q_mean)
├─ K' = K - broadcast(k_mean)
├─ delta_s = q_mean @ K'^T   → [B,H,128,Nk]
├─ FP4 量化 Q'、K'、V
├─ SF repack（SM120 producer → SM100 consumer）
├─ SM100 UMMA attention mainloop
│   ├─ S = Q' @ K'^T
│   ├─ S += delta_s
│   ├─ softmax + causal mask
│   └─ O = P @ V
│
▼
返回 out  [B,H,L,D]      ← 输出
```

## 4. 快速验证

```bash
cd sageattention3_blackwell_sm100_fixedmean
export UNPERM_K=1
pip install -e . --no-build-isolation
UNPERM_K=1 pytest tests/test_sm100_fixed_mean_fused.py -v
```

当前覆盖：`D=64/128`、`L=128/256/512`、causal/non-causal、std/narrow/wide 分布。最新结果：

```
11 passed, 1 warning in 3.13s
```

## 5. 已知限制

- 需设置 `UNPERM_K=1`
- 主要验证场景：`B=1, H=1, L<=512, D∈{64,128}`。
- 大 batch / 多 head / 更长序列 / streaming / `attn_mask` 未充分测试。
- 未做性能调优。

## 6. 文件位置

所有相关代码在：

```
/root/paddlejob/inference-public/liangtai/sageattention3_blackwell_sm100_fixedmean/
```

关键文件：

- `sageattn3/api.py` — Python 入口 `sageattn3_blackwell_fixed_mean`
- `sageattn3/blackwell/api.cu` — C++ 实现 `mha_fwd_fixed_mean`
- `sageattn3/blackwell/sm100/mainloop_sm100.h` — 恢复 `delta_s` 加法
- `tests/test_sm100_fixed_mean_fused.py` — 正确性测试
