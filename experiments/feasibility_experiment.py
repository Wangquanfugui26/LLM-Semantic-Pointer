"""可行性对照实验：验证「语义指针 KV 复用 + RoPE 补偿」在数学与工程上是否成立。

实验设计（全部基于真实 numpy RoPE Transformer，随机初始化，无占位哈希）：

- 实验 1（RoPE 数学恒等）：同一隐状态在不同位置，补偿后注意力分数应与原生一致。
- 实验 2（前缀复用，C=0）：块在序列开头时，离线 Prefill 的 KV 与原生 KV 是否一致。
- 实验 3（上下文内复用，C>0）：块前面有动态上下文时，离线 KV 补偿后与原生 KV 的差异。
- 实验 4（端到端精度）：投机前向（splice 补偿 KV）与原生前向的 logits 余弦相似度。
- 实验 5（验证通过率与 FLOPs 净收益）：给定阈值，验证通过率 × 算力节省。

输出：experiments/results/ 下的 CSV 表 + 控制台摘要。
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_transformer import (  # noqa: E402
    MiniTransformer,
    apply_rope,
    flops_estimate,
    rope_compensate,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
VOCAB = 512
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
D_FF = 128
BLOCK_LEN = 32
SUFFIX_LEN = 16
CONTEXT_LENS = [0, 4, 16, 32, 64]


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """平均 JS 散度（log2 底，0~1）。p/q: [N, H, L]。"""
    p = np.clip(p, 1e-12, None)
    q = np.clip(q, 1e-12, None)
    m = 0.5 * (p + q)
    return float(
        0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum()
    ) / (p.shape[0] * p.shape[1] * p.shape[2])


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------- 实验 1：RoPE 数学恒等 ----------------
def experiment1_rope_identity(model: MiniTransformer) -> dict:
    rng = np.random.default_rng(0)
    head_dim = model.head_dim
    results = []
    for delta in [1, 7, 33, 100]:
        errs = []
        for _ in range(50):
            h = rng.normal(0, 1, (head_dim,))
            # 位置 0 的 k：不旋转；补偿 delta 后与「位置 delta 直接计算」对比
            k0 = h
            k_delta_direct = apply_rope(h.copy(), np.array([delta]), model.freqs)[0]
            k_delta_comp = rope_compensate(k0[None, None, :], delta, model.freqs)[0, 0]
            errs.append(float(np.abs(k_delta_direct - k_delta_comp).max()))
        results.append({"delta": delta, "max_abs_err": max(errs)})
    return {"experiment": "1_rope_math_identity", "rows": results}


# ---------------- 实验 2/3/4/5：KV 复用 ----------------
def run_reuse_experiments(model: MiniTransformer) -> dict:
    rng = np.random.default_rng(SEED)
    n_ctx = len(CONTEXT_LENS)
    rows = []
    block = rng.integers(0, VOCAB, size=BLOCK_LEN)
    suffix = rng.integers(0, VOCAB, size=SUFFIX_LEN)

    # 离线 Prefill 块（位置 0，孤立，无上下文）
    K0, V0 = model.prefill_block(block)

    for C in CONTEXT_LENS:
        ctx = rng.integers(0, VOCAB, size=C)
        tokens = np.concatenate([ctx, block, suffix])
        N = tokens.shape[0]

        # 原生前向
        logits_native, kv_native, _ = model.forward(tokens)

        # 构造 spliced KV：把块区间替换为「补偿到 C 的离线 KV」
        # K0/V0 维度顺序为 [layers, L, H, D]，K0[li] 取第 li 层
        k_comp_layers = []
        v_block_layers = []
        for li in range(N_LAYERS):
            k_li = K0[li].copy()  # [L, H, D] 已含位置 0..L-1 的 RoPE 旋转
            v_li = V0[li].copy()
            # 正确补偿：整块平移到位置 C，块内相对位置不变，
            # 只需对每个 token 的 K 再旋转 delta=C（R(C+i)=R(C)·R(i)）。
            pos = np.full(BLOCK_LEN, C, dtype=np.float64)
            k_comp = apply_rope(
                k_li.reshape(-1, model.head_dim),
                np.repeat(pos, N_HEADS),
                model.freqs,
            ).reshape(BLOCK_LEN, N_HEADS, model.head_dim)
            k_comp_layers.append(k_comp)
            v_block_layers.append(v_li)

        spliced_kv = []
        for li in range(N_LAYERS):
            K_full = kv_native[li][0].copy()
            V_full = kv_native[li][1].copy()
            K_full[C : C + BLOCK_LEN] = k_comp_layers[li]
            V_full[C : C + BLOCK_LEN] = v_block_layers[li]
            spliced_kv.append((K_full, V_full))

        # 投机前向
        logits_spec, attn_spec, _ = model.forward_with_spliced_kv(tokens, spliced_kv, C, BLOCK_LEN)

        # 指标
        logit_cos = cosine_sim(logits_spec, logits_native)
        # 块内注意力差异：取最后 8 个块 token 对块区间的注意力（原生 vs 投机）
        # 需要原生注意力：重新前向取 attention —— 用 forward 不返回 attn，改为比较输出投影前的隐状态
        _, _, hiddens_native = model.forward(tokens, return_hidden=True)
        _, _, hiddens_spec = model.forward_with_spliced_kv(tokens, spliced_kv, C, BLOCK_LEN)
        # hiddens_spec 只返回 logits；改用隐状态比较：重新实现一个轻量比较
        block_hidden_cos = cosine_sim(hiddens_native[-1][C : C + BLOCK_LEN], hiddens_spec[-1][C : C + BLOCK_LEN])
        # 原生块区间 K vs 补偿后离线 K
        kv_cos = []
        for li in range(N_LAYERS):
            kv_cos.append(cosine_sim(kv_native[li][0][C : C + BLOCK_LEN], k_comp_layers[li]))
        kv_cos_mean = float(np.mean(kv_cos))

        # 验证通过率（logits 余弦阈值）
        pass_099 = int(logit_cos >= 0.99)
        pass_095 = int(logit_cos >= 0.95)

        # FLOPs：全量 vs 剔除块
        flop_total, flop_reduced = flops_estimate(
            N, BLOCK_LEN, VOCAB, D_MODEL, N_HEADS, N_LAYERS, D_FF
        )
        flops_saved_pct = (flop_total - flop_reduced) / flop_total * 100
        # 理想收益：p = BLOCK_LEN / N
        p = BLOCK_LEN / N
        rows.append(
            {
                "ctx_len": C,
                "seq_len": N,
                "p_static_share": round(p, 4),
                "logits_cos": round(logit_cos, 6),
                "block_hidden_cos": round(block_hidden_cos, 6),
                "kv_cos_mean": round(kv_cos_mean, 6),
                "verify_pass@0.99": pass_099,
                "verify_pass@0.95": pass_095,
                "flops_native": int(flop_total),
                "flops_scheme": int(flop_reduced),
                "flops_saved_pct": round(flops_saved_pct, 2),
            }
        )
        print(
            f"C={C:3d}  p={p:.3f}  logits_cos={logit_cos:.6f}  "
            f"hidden_cos={block_hidden_cos:.6f}  kv_cos={kv_cos_mean:.6f}  "
            f"pass@0.99={pass_099}  FLOPs省={flops_saved_pct:5.2f}%"
        )
    return {"experiment": "2_kv_reuse", "rows": rows}


def main() -> None:
    print("=== 构建微型 RoPE Transformer（随机初始化，float64）===")
    model = MiniTransformer(
        vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, d_ff=D_FF, seed=SEED
    )

    print("\n=== 实验 1：RoPE 补偿数学恒等 ===")
    r1 = experiment1_rope_identity(model)
    for r in r1["rows"]:
        print(f"  delta={r['delta']:4d}  max_abs_err={r['max_abs_err']:.3e}")

    print("\n=== 实验 2：KV 复用（C=上下文长度，块长 32）===")
    r2 = run_reuse_experiments(model)

    # 保存 CSV
    import csv

    with open(os.path.join(OUT_DIR, "experiment1_rope_identity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r1["rows"][0].keys()))
        w.writeheader()
        w.writerows(r1["rows"])
    with open(os.path.join(OUT_DIR, "experiment2_kv_reuse.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r2["rows"][0].keys()))
        w.writeheader()
        w.writerows(r2["rows"])
    with open(os.path.join(OUT_DIR, "experiment2_kv_reuse.json"), "w", encoding="utf-8") as f:
        json.dump(r2["rows"], f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到 {OUT_DIR}")


if __name__ == "__main__":
    main()
