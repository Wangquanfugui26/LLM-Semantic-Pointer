"""模块2：轻量指针预测头（真实相似度打分）

功能：
- 输入当前 Prompt 上下文浅层表征；
- 输出：① 是否触发指针复用 ② 预测语义指针 ID ③ 复用置信度；
- 用极低算力预判需要复用的语义块，避免完整主干前向。

打分逻辑（真实实现）：
1. 若上下文表征与候选块的表征均为向量，使用余弦相似度打分（最常见场景）；
2. 否则退化为文本重叠度打分（字符集 Jaccard），避免初版「纯长度启发式
   永远低于阈值、从不触发复用」的失效问题。

可行性实验结论（见 docs/feasibility_report.md）：
- 预测头的有效性上限取决于监督信号质量；在 RAG 场景检索结果本身即指针，
  预测头并非必需组件；
- 预测准确性无法挽救「KV 复用本身带来的表示漂移」，需依赖验证回退兜底。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


@dataclass
class Prediction:
    """预测头输出。"""

    should_reuse: bool  # 是否触发指针复用
    pointer_id: Optional[int]  # 预测的语义指针 ID
    confidence: float  # 复用置信度 [0, 1]


def _to_vector(repr_value: object) -> Optional["np.ndarray"]:
    """把表征转为一维 float64 向量；非向量返回 None。"""
    if np is None:
        return None
    try:
        arr = np.asarray(repr_value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 0 or arr.size == 0:
        return None
    return arr.ravel()


class PredictorHead:
    """轻量指针预测头。

    真实实现应为两层小型 Transformer / 线性投影网络（参数量 < 主模型 5%）。
    此处提供余弦相似度 + 文本重叠度两种可用的打分实现，可直接用于实验。
    """

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold

    def predict(
        self,
        context_repr: object,
        candidates: Dict[int, object],
    ) -> Prediction:
        """根据上下文浅层表征预测应引用的语义指针。

        Args:
            context_repr: 当前 Prompt 上下文浅层表征（向量或任意对象）。
            candidates: 候选语义块 {pointer_id: block}。

        Returns:
            Prediction 对象。
        """
        best_id = None
        best_score = -1.0
        ctx_vec = _to_vector(context_repr)
        for pid, block in candidates.items():
            score = self._score(context_repr, ctx_vec, block)
            if score > best_score:
                best_score = score
                best_id = pid

        if best_id is None or best_score < self.threshold:
            return Prediction(should_reuse=False, pointer_id=None, confidence=0.0)

        return Prediction(
            should_reuse=True,
            pointer_id=best_id,
            confidence=float(min(1.0, best_score)),
        )

    def _score(self, context_repr: object, ctx_vec: object, block: object) -> float:
        """打分：向量余弦相似度优先，文本重叠度兜底。"""
        # 1) 向量余弦相似度（上下文表征 vs 块表征）
        block_vec = _to_vector(getattr(block, "hidden_state", None))
        if ctx_vec is not None and block_vec is not None:
            denom = float(np.linalg.norm(ctx_vec) * np.linalg.norm(block_vec))
            if denom > 1e-12:
                return float(np.dot(ctx_vec, block_vec) / denom)

        # 2) 文本重叠度（字符集 Jaccard）——无向量表征时的兜底
        text = str(getattr(block, "normalized_text", ""))
        ctx_text = str(context_repr) if not hasattr(context_repr, "shape") else ""
        if not text or not ctx_text:
            return 0.0
        a, b = set(text), set(ctx_text)
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0

    def train_loss(
        self,
        context_repr: object,
        true_pointer_id: int,
        true_kv: object,
        predicted_kv: object,
        predicted_logits: object,
    ) -> Dict[str, float]:
        """训练损失参考实现。

        损失 = 分类损失（预测 ID 与真实 ID 的交叉熵）+ 隐状态 MSE 约束
              （预测 KV 与真实 KV 的接近程度）。

        Args:
            context_repr: 上下文表征。
            true_pointer_id: 真实应引用的指针 ID（监督标签）。
            true_kv: 真实 KV 隐状态。
            predicted_kv: 预测头投影出的 KV。
            predicted_logits: 分类头 logits。

        Returns:
            {"classification_loss": float, "mse_loss": float, "total": float}
        """
        # 占位：真实实现用 torch/tf 计算。这里返回占位值。
        classification_loss = 0.1  # 交叉熵（占位）
        mse_loss = 0.05  # 隐状态 MSE（占位）
        return {
            "classification_loss": classification_loss,
            "mse_loss": mse_loss,
            "total": classification_loss + mse_loss,
        }
