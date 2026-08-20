"""关键验证：RoPE 补偿的正确方式。

疑点：缓存 K0 已含位置 0..31 的 RoPE 旋转，复用时应该
  方式B：整体再旋转 delta=C（块内相对位置不变）→ 数学上正确
还是
  方式A：逐 token 旋转 C+i（我实验代码的做法）→ 双重旋转，疑似 bug

结论将决定报告中的 kv_cos 指标含义，必须查清。
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_transformer import MiniTransformer, apply_rope

model = MiniTransformer(vocab=512, d_model=64, n_heads=4, n_layers=2, d_ff=128, seed=42)
rng = np.random.default_rng(42)
block = rng.integers(0, 512, size=32)

# 原生前向（块在位置 0..31）
logits, kv, hids = model.forward(block, return_hidden=True)
K_native = kv[0][0]

# 离线 Prefill 得到的 K0
K0, V0 = model.prefill_block(block)
k0 = K0[0]
print("K0 == K_native max diff:", np.abs(k0 - K_native).max())

C = 32
# 方式A：对已旋转 K0 再旋转 C+i（我实验代码的做法）
posA = np.arange(32, dtype=np.float64) + C
kA = apply_rope(k0.reshape(-1, 16), np.repeat(posA, 4), model.freqs).reshape(32, 4, 16)
# 方式B：整体旋转 delta=C（块内相对位置不变）
posB = np.full(32, C, dtype=np.float64)
kB = apply_rope(k0.reshape(-1, 16), np.repeat(posB, 4), model.freqs).reshape(32, 4, 16)

# 原生：块在位置 32..63（前面有 C 个上下文 token）
ctx = rng.integers(0, 512, size=C)
tokens = np.concatenate([ctx, block])
logits2, kv2, _ = model.forward(tokens, return_hidden=True)
K_native2 = kv2[0][0][32:64]

def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

print("方式A(双旋转) vs 原生K: cos =", cos(kA, K_native2))
print("方式B(整体平移delta) vs 原生K: cos =", cos(kB, K_native2))
print("方式A vs 方式B: cos =", cos(kA, kB))

# 更深层验证：用 hiddens 直接算 K 对照（无上下文时原生 K 应与方式B一致）
# 无上下文情况 C=0：块在位置 0..31，原生 K 就是 K0
logits3, kv3, _ = model.forward(block, return_hidden=True)
print("无上下文时 方式B(C=0) vs 原生K: cos =", cos(kB, kv3[0][0]))
