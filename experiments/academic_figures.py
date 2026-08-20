"""国际学术风格图表生成脚本（中英双语）。

风格规范（符合主流学术期刊 / Nature 系列 / IEEE 惯例）：
- 色盲友好配色（Okabe-Ito palette）：蓝 #0072B2、橙 #D55E00、绿 #009E73、
  天蓝 #56B4E9、紫 #CC79A7、黄 #F0E442；
- 去除上/右边框（spines），仅保留左下轴；
- 网格线细、浅色、置于数据下方；图例无边框、置于图内空白处；
- 字号规范（轴标签 10pt、刻度 9pt、图例 9pt、标题 11pt bold）；
- 输出 300 DPI PNG，单栏宽度 ~6.5in，适合直接嵌入 Word；
- 中文版：中文用宋体(SimSun)，英文与数字用 Times New Roman；
- 英文版：全部 Times New Roman。

产出目录：
- experiments/figures_cn/  （中文版，供 Word 报告嵌入）
- experiments/figures_en/  （英文版，Times New Roman，归档用）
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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_CN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_cn")
FIG_EN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_en")
os.makedirs(FIG_CN, exist_ok=True)
os.makedirs(FIG_EN, exist_ok=True)

VOCAB = 512
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
D_FF = 128
BLOCK_LEN = 32
SUFFIX_LEN = 16
SEED = 42

# Okabe-Ito 色盲友好配色
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_YELLOW = "#F0E442"
C_GRAY = "#6B6B6B"


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def setup_style(lang: str) -> None:
    """按语言配置 matplotlib 学术风格。

    关键：font.family 必须是真实字体名列表（而非 "sans-serif" 别名），
    matplotlib >= 3.6 才会按字形级回退（拉丁/数字用 Times New Roman，
    中文字符回退到 SimSun），避免中文变成方框。
    """
    if lang == "cn":
        plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = ["Times New Roman"]
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 11
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["xtick.major.width"] = 0.8
    plt.rcParams["ytick.major.width"] = 0.8
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = "#DDDDDD"
    plt.rcParams["grid.linewidth"] = 0.6
    plt.rcParams["grid.alpha"] = 0.7
    plt.rcParams["axes.axisbelow"] = True
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"


def finalize(ax, lang: str) -> None:
    """学术风格收尾：去掉上/右边框。"""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if lang == "en":
        ax.set_xlabel(_en(ax.get_xlabel()))
        ax.set_ylabel(_en(ax.get_ylabel()))
        ax.set_title(_en(ax.get_title()))
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                t.set_text(_en(t.get_text()))


def _en(s: str) -> str:
    """英文翻译表（简单映射，避免复杂 i18n 依赖）。"""
    table = {
        "位置偏移 delta": "Position offset \u03b4",
        "补偿后最大绝对误差 (log)": "Max abs. error after compensation (log)",
        "RoPE 位置补偿数学恒等（float64）": "RoPE Compensation Identity (float64)",
        "静态块前的动态上下文长度 C": "Dynamic context length C before static block",
        "余弦相似度": "Cosine similarity",
        "KV 复用精度 vs 上下文长度（块长 32）": "KV Reuse Fidelity vs. Context Length (block=32)",
        "logits 余弦相似度": "Logits cosine",
        "块隐状态余弦相似度": "Block hidden cosine",
        "块 K 向量余弦相似度": "Block K cosine",
        "上下文长度 C": "Context length C",
        "验证通过率": "Verification pass rate",
        "理论 FLOPs 节省 %": "Theoretical FLOPs saved %",
        "验证通过率 vs 理论算力节省": "Verification Pass Rate vs. Theoretical Savings",
        "静态块占比 p（= 块长 / 序列长）": "Static block ratio p (= block / sequence)",
        "理论 FLOPs 节省 %": "Theoretical FLOPs saved %",
        "收益边界：静态块占比 p 决定算力节省": "Benefit boundary: savings vs. static ratio p",
        "Top-1 命中率 %": "Top-1 hit rate %",
        "预测头 Top-1 命中率（60 条查询）": "Predictor Top-1 Accuracy (60 queries)",
        "oracle（检索直接命中）": "Oracle (retrieval)",
        "余弦相似度预测头": "Cosine-sim predictor",
        "长度启发式（初版占位）": "Length heuristic (v1)",
        "无位置补偿": "Without compensation",
        "RoPE 位置补偿": "With RoPE compensation",
        "补偿效果：logits 余弦 vs 上下文长度": "Compensation effect: logits cosine vs. C",
        "补偿效果：块 K 余弦 vs 上下文长度": "Compensation effect: block-K cosine vs. C",
        "不补偿": "No compens.",
        "已补偿": "Compensated",
        "RoPE 补偿的必要性验证": "Necessity of RoPE compensation",
        "验证通过率": "Pass rate",
        "平均 logits 余弦相似度": "Mean logits cosine",
        "平均块 K 余弦相似度": "Mean block-K cosine",
    }
    return table.get(s, s)


# ---------------- 实验数据 ----------------
def run_experiments() -> dict:
    model = MiniTransformer(vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
                            n_layers=N_LAYERS, d_ff=D_FF, seed=SEED)
    rng = np.random.default_rng(SEED)
    ctx_lens = [0, 8, 16, 32, 64, 96, 128, 160, 192]
    block = rng.integers(0, VOCAB, size=BLOCK_LEN)
    suffix = rng.integers(0, VOCAB, size=SUFFIX_LEN)
    K0, V0 = model.prefill_block(block)

    rows = []
    comp_rows = []  # 补偿 vs 不补偿对比
    for C in ctx_lens:
        ctx = rng.integers(0, VOCAB, size=C)
        tokens = np.concatenate([ctx, block, suffix])
        N = tokens.shape[0]
        logits_native, kv_native, hiddens_native = model.forward(tokens, return_hidden=True)

        def make_kv(compensate: bool):
            kc, vc = [], []
            for li in range(N_LAYERS):
                k_li = K0[li].copy()
                if compensate:
                    # 正确补偿：整块平移 delta=C
                    pos = np.full(BLOCK_LEN, C, dtype=np.float64)
                    k_li = apply_rope(k_li.reshape(-1, model.head_dim),
                                      np.repeat(pos, N_HEADS), model.freqs).reshape(k_li.shape)
                kc.append(k_li)
                vc.append(V0[li].copy())
            spliced = []
            for li in range(N_LAYERS):
                K_full = kv_native[li][0].copy()
                V_full = kv_native[li][1].copy()
                K_full[C:C + BLOCK_LEN] = kc[li]
                V_full[C:C + BLOCK_LEN] = vc[li]
                spliced.append((K_full, V_full))
            return spliced

        # 不补偿
        spliced_no = make_kv(compensate=False)
        logits_no, _, _ = model.forward_with_spliced_kv(tokens, spliced_no, C, BLOCK_LEN)
        # 已补偿
        spliced_yes = make_kv(compensate=True)
        logits_yes, _, hiddens_yes = model.forward_with_spliced_kv(tokens, spliced_yes, C, BLOCK_LEN)

        logit_cos_no = cosine_sim(logits_no, logits_native)
        logit_cos_yes = cosine_sim(logits_yes, logits_native)
        hidden_cos_yes = cosine_sim(hiddens_native[-1][C:C + BLOCK_LEN],
                                    hiddens_yes[-1][C:C + BLOCK_LEN])
        # 块 K 余弦（补偿后 vs 原生）
        kv_cos_yes = float(np.mean([
            cosine_sim(kv_native[li][0][C:C + BLOCK_LEN],
                       spliced_yes[li][0][C:C + BLOCK_LEN]) for li in range(N_LAYERS)
        ]))
        kv_cos_no = float(np.mean([
            cosine_sim(kv_native[li][0][C:C + BLOCK_LEN],
                       spliced_no[li][0][C:C + BLOCK_LEN]) for li in range(N_LAYERS)
        ]))
        p = BLOCK_LEN / N
        flop_total, flop_reduced = flops_estimate(N, BLOCK_LEN, VOCAB, D_MODEL, N_HEADS, N_LAYERS, D_FF)
        rows.append({
            "ctx": C, "N": N, "p": p,
            "logits_cos": logit_cos_yes,
            "hidden_cos": hidden_cos_yes,
            "kv_cos": kv_cos_yes,
            "pass99": int(logit_cos_yes >= 0.99),
            "flops_saved": (flop_total - flop_reduced) / flop_total * 100,
        })
        comp_rows.append({
            "ctx": C, "logits_no": logit_cos_no, "logits_yes": logit_cos_yes,
            "kv_no": kv_cos_no, "kv_yes": kv_cos_yes,
        })
        print(f"C={C:4d}  p={p:.3f}  logits(no/yes)={logit_cos_no:.4f}/{logit_cos_yes:.6f}  "
              f"kv(no/yes)={kv_cos_no:.4f}/{kv_cos_yes:.4f}  pass@0.99={rows[-1]['pass99']}")

    return {"rows": rows, "comp": comp_rows}


def rope_identity_errs(model: MiniTransformer) -> list:
    from rope_compensator import RoPECompensator  # noqa: E402

    comp = RoPECompensator(dim=model.head_dim, theta=model.theta)
    rng = np.random.default_rng(0)
    out = []
    for delta in [1, 7, 33, 100]:
        errs = []
        for _ in range(50):
            h = rng.normal(0, 1, (model.head_dim,))
            kc = comp.compensate(h[None, None, :], 0, delta)[0, 0]
            kd = apply_rope(h.copy(), np.array([delta]), model.freqs)[0]
            errs.append(float(np.abs(kc - kd).max()))
        out.append({"delta": delta, "err": max(errs)})
        print(f"  RoPE delta={delta:4d}  max_abs_err={max(errs):.3e}")
    return out


# ---------------- 图表绘制 ----------------
def plot_all(data: dict, rope_errs: list, lang: str) -> None:
    out = FIG_CN if lang == "cn" else FIG_EN
    rows, comp = data["rows"], data["comp"]
    ctx = [r["ctx"] for r in rows]

    # ---- 图 1：RoPE 补偿数学恒等 ----
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    deltas = [r["delta"] for r in rope_errs]
    errs = [r["err"] for r in rope_errs]
    plot_vals = [max(e, 1e-16) for e in errs]
    bars = ax.bar([str(d) for d in deltas], plot_vals, width=0.62,
                  color=C_BLUE, edgecolor="black", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-2)
    ax.set_xlabel("Position offset \u03b4" if lang == "en" else "位置偏移 \u03b4")
    ax.set_ylabel("Max abs. error (log)" if lang == "en" else "补偿后最大绝对误差 (log)")
    ax.set_title("RoPE Compensation Identity (float64)"
                 if lang == "en" else "RoPE 位置补偿数学恒等（float64）")
    for b, e in zip(bars, errs):
        ax.text(b.get_x() + b.get_width() / 2, max(e, 1e-16) * 1.7,
                "0" if e == 0 else f"{e:.1e}", ha="center", fontsize=8.5)
    ax.axhline(1e-16, ls="--", color=C_GRAY, lw=0.8)
    ax.text(0.5, 2.2e-16, "float64 machine precision \u2248 1e-16"
            if lang == "en" else "float64 机器精度 \u2248 1e-16（误差为 0 = 完全精确）",
            fontsize=8, color=C_GRAY, ha="center")
    finalize(ax, lang)
    fig.savefig(os.path.join(out, "fig1_rope_identity.png"))
    plt.close(fig)

    # ---- 图 2：补偿效果对比（不补偿 vs 已补偿）----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for axi, (key, ylab, ttl) in enumerate(zip(
            ["logits", "kv"],
            ["Logits cosine" if lang == "en" else "logits 余弦相似度",
             "Block-K cosine" if lang == "en" else "块 K 向量余弦相似度"],
            ["Compensation Effect: Logits" if lang == "en" else "补偿效果：端到端 logits",
             "Compensation Effect: Block-K" if lang == "en" else "补偿效果：块 K 向量"])):
        ax = axes[axi]
        ax.plot(ctx, [c[f"{key}_no"] for c in comp], "s--", color=C_ORANGE,
                ms=5, lw=1.3, label="Without compensation" if lang == "en" else "无位置补偿")
        ax.plot(ctx, [c[f"{key}_yes"] for c in comp], "o-", color=C_BLUE,
                ms=5, lw=1.5, label="With RoPE compensation" if lang == "en" else "RoPE 位置补偿")
        ax.axhline(0.99, ls=":", color=C_GRAY, lw=1.0)
        ax.text(0.99, 0.992, "0.99 threshold" if lang == "en" else "0.99 验证阈值",
                transform=ax.get_yaxis_transform(), fontsize=8, color=C_GRAY, ha="right")
        ax.set_xlabel("Context length C" if lang == "en" else "静态块前的动态上下文长度 C")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.legend(loc="lower left" if key == "logits" else "upper right",
                  frameon=False, fontsize=8.5)
        ax.set_ylim(-0.05, 1.05)
        finalize(ax, lang)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(out, "fig2_compensation_effect.png"))
    plt.close(fig)

    # ---- 图 3：KV 复用精度 vs 上下文长度 ----
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.plot(ctx, [r["logits_cos"] for r in rows], "o-", color=C_BLUE, ms=5, lw=1.6,
            label="Logits cosine" if lang == "en" else "logits 余弦相似度")
    ax.plot(ctx, [r["hidden_cos"] for r in rows], "s--", color=C_GREEN, ms=5, lw=1.3,
            label="Block hidden cosine" if lang == "en" else "块隐状态余弦相似度")
    ax.plot(ctx, [r["kv_cos"] for r in rows], "^:", color=C_PURPLE, ms=5.5, lw=1.3,
            label="Block-K cosine" if lang == "en" else "块 K 向量余弦相似度")
    ax.axhline(0.99, ls=":", color=C_GRAY, lw=1.0)
    ax.text(0.99, 0.993, "0.99 threshold" if lang == "en" else "0.99 验证阈值",
            transform=ax.get_yaxis_transform(), fontsize=8, color=C_GRAY, ha="right")
    ax.set_xlabel("Context length C" if lang == "en" else "静态块前的动态上下文长度 C")
    ax.set_ylabel("Cosine similarity" if lang == "en" else "余弦相似度")
    ax.set_title("KV Reuse Fidelity vs. Context Length (block=32)"
                 if lang == "en" else "KV 复用精度 vs 上下文长度（块长 32）")
    ax.legend(loc="lower right", frameon=False)
    ax.set_ylim(0.5, 1.005)
    finalize(ax, lang)
    fig.savefig(os.path.join(out, "fig3_kv_reuse_fidelity.png"))
    plt.close(fig)

    # ---- 图 4：验证通过率 + FLOPs 节省（1×2 双子图，规避 twinx 裁剪/重叠）----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
    # 左面板：验证通过率（柱状）
    ax1.bar([str(c) for c in ctx], [r["pass99"] for r in rows], width=0.62,
            color=C_GREEN, edgecolor="black", linewidth=0.5,
            label="Pass rate @0.99" if lang == "en" else "验证通过率 @0.99")
    ax1.set_ylim(0, 1.15)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
    ax1.set_ylabel("Pass rate" if lang == "en" else "验证通过率")
    ax1.set_xlabel("Context length C" if lang == "en" else "上下文长度 C")
    ax1.legend(loc="lower right", frameon=False, fontsize=8.5)
    finalize(ax1, lang)
    # 右面板：FLOPs 节省（折线）
    ax2.plot(ctx, [r["flops_saved"] for r in rows], "o--", color=C_ORANGE, ms=5, lw=1.5,
             label="FLOPs saved %" if lang == "en" else "理论 FLOPs 节省 %")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("FLOPs saved (%)" if lang == "en" else "理论 FLOPs 节省 %")
    ax2.set_xlabel("Context length C" if lang == "en" else "上下文长度 C")
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)
    finalize(ax2, lang)
    fig.suptitle("Pass Rate vs. Theoretical FLOPs Savings"
                 if lang == "en" else "验证通过率 vs 理论算力节省", fontsize=11, y=1.02)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(out, "fig4_passrate_savings.png"))
    plt.close(fig)

    # ---- 图 5：p 占比 vs FLOPs 节省 ----
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    p_vals = [r["p"] for r in rows]
    saves = [r["flops_saved"] for r in rows]
    ax.plot(p_vals, saves, "o-", color=C_BLUE, ms=6, lw=1.6)
    # 线性拟合展示线性关系
    coeff = np.polyfit(p_vals, saves, 1)
    xs = np.linspace(min(p_vals), max(p_vals), 50)
    ax.plot(xs, np.polyval(coeff, xs), "--", color=C_GRAY, lw=1.0,
            label=rf"fit: {coeff[0]:.1f}$p$ {coeff[1]:+.1f}")
    for c, s_ in zip(ctx, saves):
        ax.annotate(f"C={c}", (p_vals[ctx.index(c)], s_), fontsize=8,
                    xytext=(0, 5), textcoords="offset points")
    ax.set_xlabel("Static block ratio $p$ (= block / sequence)"
                  if lang == "en" else "静态块占比 p（= 块长 / 序列长）")
    ax.set_ylabel("FLOPs saved (%)" if lang == "en" else "理论 FLOPs 节省 %")
    ax.set_title("Benefit Boundary: Savings vs. Static Ratio $p$"
                 if lang == "en" else "收益边界：静态块占比 p 决定算力节省")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, 85)
    finalize(ax, lang)
    fig.savefig(os.path.join(out, "fig5_flops_vs_p.png"))
    plt.close(fig)

    # ---- 图 6：预测头准确性 ----
    names = (["Oracle (retrieval)", "Cosine-sim predictor", "Length heuristic (v1)"]
             if lang == "en" else ["oracle（检索直接命中）", "余弦相似度预测头",
                                   "长度启发式（初版占位）"])
    vals = [1.0, 1.0, 0.0]
    colors = [C_GREEN, C_BLUE, C_ORANGE]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bars = ax.bar(names, [v * 100 for v in vals], width=0.55, color=colors,
                  edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f"{v * 100:.0f}%",
                ha="center", fontsize=9.5)
    ax.set_ylabel("Top-1 hit rate (%)" if lang == "en" else "Top-1 命中率 %")
    ax.set_ylim(0, 118)
    ax.set_title("Predictor Top-1 Accuracy (60 queries)"
                 if lang == "en" else "预测头 Top-1 命中率（60 条查询）")
    finalize(ax, lang)
    fig.savefig(os.path.join(out, "fig6_predictor_accuracy.png"))
    plt.close(fig)

    print(f"[{lang}] 图表已保存到 {out}（6 张，300 DPI，学术风格）")


def main() -> None:
    model = MiniTransformer(vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
                            n_layers=N_LAYERS, d_ff=D_FF, seed=SEED)
    print("=== 运行实验（含补偿 vs 不补偿对比）===")
    data = run_experiments()
    print("=== RoPE 恒等误差 ===")
    rope_errs = rope_identity_errs(model)

    for lang in ("cn", "en"):
        setup_style(lang)
        plot_all(data, rope_errs, lang)

    print("全部图表生成完毕。")


if __name__ == "__main__":
    main()
