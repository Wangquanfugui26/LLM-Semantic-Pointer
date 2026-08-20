"""扩展实验 + 可视化脚本。

产出（experiments/results/ 与 experiments/figures/）：
- 扩展 KV 复用实验：更长上下文（C=0..192），度量 logits/kv/hidden 余弦、验证通过率
- 预测头准确性实验：长度启发式 vs 余弦打分 vs 检索（oracle）
- 图表：fig_rope_identity.png / fig_kv_reuse_precision.png /
        fig_verify_passrate.png / fig_flops_savings.png / fig_predictor_accuracy.png
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mini_transformer import (  # noqa: E402
    MiniTransformer,
    apply_rope,
    flops_estimate,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

VOCAB = 512
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
D_FF = 128
BLOCK_LEN = 32
SUFFIX_LEN = 16
SEED = 42


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def extended_reuse_experiment(model: MiniTransformer) -> dict:
    """C 更大范围的 KV 复用实验，得到更有区分度的精度曲线。"""
    rng = np.random.default_rng(SEED)
    ctx_lens = [0, 8, 32, 64, 96, 128, 160, 192]
    block = rng.integers(0, VOCAB, size=BLOCK_LEN)
    suffix = rng.integers(0, VOCAB, size=SUFFIX_LEN)
    K0, V0 = model.prefill_block(block)

    rows = []
    for C in ctx_lens:
        ctx = rng.integers(0, VOCAB, size=C)
        tokens = np.concatenate([ctx, block, suffix])
        N = tokens.shape[0]
        logits_native, kv_native, hiddens_native = model.forward(tokens, return_hidden=True)

        k_comp_layers, v_block_layers = [], []
        for li in range(N_LAYERS):
            k_li = K0[li].copy()
            # 正确补偿：整块平移 delta=C（块内相对位置不变），R(C+i)=R(C)·R(i)
            pos = np.full(BLOCK_LEN, C, dtype=np.float64)
            k_comp = apply_rope(
                k_li.reshape(-1, model.head_dim),
                np.repeat(pos, N_HEADS),
                model.freqs,
            ).reshape(BLOCK_LEN, N_HEADS, model.head_dim)
            k_comp_layers.append(k_comp)
            v_block_layers.append(V0[li].copy())

        spliced_kv = []
        for li in range(N_LAYERS):
            K_full = kv_native[li][0].copy()
            V_full = kv_native[li][1].copy()
            K_full[C : C + BLOCK_LEN] = k_comp_layers[li]
            V_full[C : C + BLOCK_LEN] = v_block_layers[li]
            spliced_kv.append((K_full, V_full))

        logits_spec, _, hiddens_spec = model.forward_with_spliced_kv(tokens, spliced_kv, C, BLOCK_LEN)
        logit_cos = cosine_sim(logits_spec, logits_native)
        hidden_cos = cosine_sim(
            hiddens_native[-1][C : C + BLOCK_LEN], hiddens_spec[-1][C : C + BLOCK_LEN]
        )
        kv_cos = float(np.mean([
            cosine_sim(kv_native[li][0][C : C + BLOCK_LEN], k_comp_layers[li])
            for li in range(N_LAYERS)
        ]))
        p = BLOCK_LEN / N
        rows.append({
            "ctx_len": C, "seq_len": N, "p": round(p, 4),
            "logits_cos": round(logit_cos, 6),
            "hidden_cos": round(hidden_cos, 6),
            "kv_cos": round(kv_cos, 6),
            "pass@0.99": int(logit_cos >= 0.99),
            "pass@0.95": int(logit_cos >= 0.95),
            "flops_saved_pct": round(
                (flops_estimate(N, BLOCK_LEN, VOCAB, D_MODEL, N_HEADS, N_LAYERS, D_FF)[0]
                 - flops_estimate(N, BLOCK_LEN, VOCAB, D_MODEL, N_HEADS, N_LAYERS, D_FF)[1])
                / flops_estimate(N, BLOCK_LEN, VOCAB, D_MODEL, N_HEADS, N_LAYERS, D_FF)[0] * 100, 2),
        })
        print(f"C={C:4d}  p={p:.3f}  logits_cos={logit_cos:.6f}  kv_cos={kv_cos:.4f}  "
              f"hidden_cos={hidden_cos:.6f}  pass@0.99={rows[-1]['pass@0.99']}")
    return {"rows": rows}


def predictor_accuracy_experiment(model: MiniTransformer) -> dict:
    """预测头准确性：长度启发式 vs 余弦打分 vs oracle（检索直接命中）。

    构造 6 个"语义块"（随机 token 序列），生成查询 = 块文本 + 少量扰动，
    分别用三种方式预测，统计 top-1 命中率。
    """
    from predictor_head import PredictorHead  # noqa: E402

    rng = np.random.default_rng(7)
    n_blocks = 6
    block_tokens = []
    block_hiddens = []
    for _ in range(n_blocks):
        toks = rng.integers(0, VOCAB, size=BLOCK_LEN)
        block_tokens.append(toks)
        _, _, hids = model.forward(toks, return_hidden=True)
        block_hiddens.append(hids[-1].mean(axis=0))  # 池化表征

    # 查询：块 + 扰动
    queries = []
    labels = []
    for b in range(n_blocks):
        for _ in range(10):
            noise = rng.integers(0, VOCAB, size=4)
            queries.append(np.concatenate([block_tokens[b], noise]))
            labels.append(b)

    # oracle：检索直接命中（RAG 场景 = 检索结果即指针）
    oracle_hits = 0
    cos_hits = 0
    len_hits = 0
    for q, lab in zip(queries, labels):
        _, _, q_hids = model.forward(q, return_hidden=True)
        q_vec = q_hids[-1].mean(axis=0)

        # oracle：查询前缀与某块一致 → 直接命中
        for b, bt in enumerate(block_tokens):
            if np.array_equal(q[:BLOCK_LEN], bt):
                oracle_hits += 1
                break

        # 余弦打分
        sims = [cosine_sim(q_vec, bh) for bh in block_hiddens]
        if int(np.argmax(sims)) == lab:
            cos_hits += 1

        # 长度启发式（初版占位实现）：score = min(1.0, len/100)，阈值 0.5
        # 块长 32 -> score≈0.32 < 0.5 -> 永不触发复用
        len_hits = 0
        for q, lab in zip(queries, labels):
            scores = [min(1.0, BLOCK_LEN / 100.0) for _ in range(n_blocks)]
            best_id = int(np.argmax(scores))
            if scores[best_id] >= 0.5 and best_id == lab:
                len_hits += 1

    total = len(labels)
    return {
        "total": total,
        "oracle": round(oracle_hits / total, 4),
        "cosine": round(cos_hits / total, 4),
        "length_heuristic": round(len_hits / total, 4),
    }


def make_figures(reuse_rows: list, pred_acc: dict, rope_errs: list) -> None:
    ctx = [r["ctx_len"] for r in reuse_rows]
    logits_cos = [r["logits_cos"] for r in reuse_rows]
    kv_cos = [r["kv_cos"] for r in reuse_rows]
    hidden_cos = [r["hidden_cos"] for r in reuse_rows]
    p_share = [r["p"] for r in reuse_rows]
    flops_saved = [r["flops_saved_pct"] for r in reuse_rows]
    pass99 = [r["pass@0.99"] for r in reuse_rows]

    # 图 1：RoPE 补偿数学恒等（误差全为 0，即机器精度内完全精确）
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    deltas = [r["delta"] for r in rope_errs]
    errs = [r["max_abs_err"] for r in rope_errs]
    # 用 1e-16（机器精度）作为绘图下限，标注真实误差
    plot_vals = [max(e, 1e-16) for e in errs]
    bars = ax.bar([str(d) for d in deltas], plot_vals, color="#4C72B0")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-3)
    ax.set_xlabel("位置偏移 delta")
    ax.set_ylabel("补偿后最大绝对误差 (log)")
    ax.set_title("实验 1：RoPE 位置补偿数学恒等（float64）")
    for b, e in zip(bars, errs):
        ax.text(b.get_x() + b.get_width() / 2, max(e, 1e-16) * 1.6,
                "0.0" if e == 0 else f"{e:.1e}", ha="center", fontsize=9)
    ax.axhline(1e-16, ls="--", color="gray", lw=0.8)
    ax.text(0.02, 3e-16, "float64 机器精度 ~1e-16（误差为 0 = 完全精确）",
            fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_rope_identity.png"), dpi=150)
    plt.close(fig)

    # 图 2：KV 复用精度 vs 上下文长度
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(ctx, logits_cos, "o-", label="logits 余弦相似度", color="#C44E52")
    ax.plot(ctx, hidden_cos, "s--", label="块隐状态余弦相似度", color="#55A868")
    ax.plot(ctx, kv_cos, "^:", label="块 K 向量余弦相似度", color="#8172B2")
    ax.axhline(0.99, ls="--", color="gray", lw=0.8)
    ax.text(0.98, 0.991, "0.99 验证阈值", transform=ax.get_yaxis_transform(), fontsize=8, color="gray")
    ax.set_xlabel("静态块前的动态上下文长度 C")
    ax.set_ylabel("余弦相似度")
    ax.set_title("实验 2：KV 复用精度 vs 上下文长度（块长 32）")
    ax.legend()
    ax.set_ylim(0.3, 1.01)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_kv_reuse_precision.png"), dpi=150)
    plt.close(fig)

    # 图 3：验证通过率 + FLOPs 节省
    fig, ax1 = plt.subplots(figsize=(7, 4.4))
    ax1.bar([str(c) for c in ctx], pass99, color="#4C72B0", alpha=0.85, label="验证通过率 @0.99")
    ax1.set_ylabel("验证通过率", color="#4C72B0")
    ax1.set_ylim(0, 1.1)
    ax1.set_xlabel("上下文长度 C")
    ax2 = ax1.twinx()
    ax2.plot(ctx, flops_saved, "o--", color="#C44E52", label="理论 FLOPs 节省 %（剔除静态块）")
    ax2.set_ylabel("FLOPs 节省 %", color="#C44E52")
    ax2.set_ylim(0, 100)
    ax1.set_title("实验 3：验证通过率 vs 理论算力节省")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_verify_passrate.png"), dpi=150)
    plt.close(fig)

    # 图 4：静态块占比 p 与算力节省
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(p_share, flops_saved, "o-", color="#4C72B0")
    for i, c in enumerate(ctx):
        ax.annotate(f"C={c}", (p_share[i], flops_saved[i]), fontsize=8, xytext=(0, 6),
                    textcoords="offset points")
    ax.set_xlabel("静态块占比 p（= 块长 / 序列长）")
    ax.set_ylabel("理论 FLOPs 节省 %")
    ax.set_title("实验 4：收益边界 —— 静态块占比 p 决定算力节省")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_flops_savings.png"), dpi=150)
    plt.close(fig)

    # 图 5：预测头准确性对比
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    names = ["oracle（检索直接命中）", "余弦相似度预测头", "长度启发式（初版占位）"]
    vals = [pred_acc["oracle"], pred_acc["cosine"], pred_acc["length_heuristic"]]
    colors = ["#55A868", "#4C72B0", "#C44E52"]
    bars = ax.bar(names, [v * 100 for v in vals], color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{v * 100:.1f}%",
                ha="center", fontsize=9)
    ax.set_ylabel("Top-1 命中率 %")
    ax.set_ylim(0, 110)
    ax.set_title(f"实验 5：预测头 Top-1 命中率（{pred_acc['total']} 条查询）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_predictor_accuracy.png"), dpi=150)
    plt.close(fig)

    print(f"\n图表已保存到 {FIG_DIR}")


def main() -> None:
    model = MiniTransformer(vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
                            n_layers=N_LAYERS, d_ff=D_FF, seed=SEED)
    print("=== 扩展实验：KV 复用（C=0..192）===")
    reuse = extended_reuse_experiment(model)

    print("\n=== 实验：预测头准确性 ===")
    pred_acc = predictor_accuracy_experiment(model)
    print(f"  total={pred_acc['total']}  oracle={pred_acc['oracle']}  "
          f"cosine={pred_acc['cosine']}  length={pred_acc['length_heuristic']}")

    # RoPE 恒等误差（与 feasibility_experiment.py 一致）
    from rope_compensator import RoPECompensator  # noqa: E402

    comp = RoPECompensator(dim=model.head_dim, theta=model.theta)
    rng = np.random.default_rng(0)
    rope_errs = []
    for delta in [1, 7, 33, 100]:
        errs = []
        for _ in range(50):
            h = rng.normal(0, 1, (model.head_dim,))
            k_comp = comp.compensate(h[None, None, :], 0, delta)[0, 0]
            k_direct = apply_rope(h.copy(), np.array([delta]), model.freqs)[0]
            errs.append(float(np.abs(k_comp - k_direct).max()))
        rope_errs.append({"delta": delta, "max_abs_err": max(errs)})
        print(f"  RoPE delta={delta:4d}  max_abs_err={max(errs):.3e}")

    import csv
    import json

    with open(os.path.join(OUT_DIR, "extended_reuse.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reuse["rows"][0].keys()))
        w.writeheader()
        w.writerows(reuse["rows"])
    with open(os.path.join(OUT_DIR, "predictor_accuracy.json"), "w", encoding="utf-8") as f:
        json.dump(pred_acc, f, ensure_ascii=False, indent=2)

    make_figures(reuse["rows"], pred_acc, rope_errs)
    print("全部扩展实验完成。")


if __name__ == "__main__":
    main()
