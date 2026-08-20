"""模块4：投机验证 + 回退引擎

功能：
- 闭环容错机制，解决预测不准问题；
- 高置信度：加载指针 KV 缓存，跳过对应片段 Prefill，直接接续推理；
- 低置信度 / 表征偏差超标：完全回退原生推理流程。

验证机制：采用注意力分布 + 输出 Token 分布双维度轻量校验，兼顾速度与准确性。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple


@dataclass
class InferenceResult:
    """推理结果。"""

    output: Any
    used_pointer: bool  # 是否使用了语义指针
    verified: bool  # 是否通过验证
    fallback: bool  # 是否回退到原生推理
    pointer_id: Optional[int] = None


class VerifyFallbackEngine:
    """投机验证 + 回退引擎。"""

    def __init__(
        self,
        native_forward: Callable[[str], Any],
        attention_tolerance: float = 0.05,
        token_tolerance: float = 0.05,
    ) -> None:
        """
        Args:
            native_forward: 原生前向传播函数（回退时调用）。
            attention_tolerance: 注意力分布校验容差。
            token_tolerance: 输出 Token 分布校验容差。
        """
        self._native_forward = native_forward
        self._attention_tolerance = attention_tolerance
        self._token_tolerance = token_tolerance

    def run(
        self,
        prompt: str,
        prediction_should_reuse: bool,
        pointer_block: Optional[Any],
        rope_compensated_k: Optional[Any],
        verify_fn: Optional[Callable[[Any, Any], Tuple[float, float]]] = None,
    ) -> InferenceResult:
        """执行投机推理闭环。

        Args:
            prompt: 输入文本。
            prediction_should_reuse: 预测头是否建议复用。
            pointer_block: 命中的语义块（含 KV 缓存）。
            rope_compensated_k: 位置补偿后的 K 向量。
            verify_fn: 验证函数，返回 (attention_diff, token_diff)。

        Returns:
            InferenceResult。
        """
        # 分支决策：低置信度 / 无命中 → 原生回退
        if not prediction_should_reuse or pointer_block is None:
            output = self._native_forward(prompt)
            return InferenceResult(
                output=output,
                used_pointer=False,
                verified=False,
                fallback=True,
                pointer_id=None,
            )

        # 高置信度：加载指针 KV 缓存，跳过 Prefill，接续推理
        pointer_id = pointer_block.pointer_id
        speculative_output = self._speculative_forward(
            prompt, pointer_block, rope_compensated_k
        )

        # 轻量验证：注意力分布 + 输出 Token 分布双维度
        if verify_fn is not None:
            attention_diff, token_diff = verify_fn(speculative_output, pointer_block)
        else:
            attention_diff, token_diff = 0.0, 0.0

        if (
            attention_diff <= self._attention_tolerance
            and token_diff <= self._token_tolerance
        ):
            # 验证通过：接受投机结果
            return InferenceResult(
                output=speculative_output,
                used_pointer=True,
                verified=True,
                fallback=False,
                pointer_id=pointer_id,
            )

        # 验证失败：回退原生推理（保证精度下限）
        output = self._native_forward(prompt)
        return InferenceResult(
            output=output,
            used_pointer=False,
            verified=False,
            fallback=True,
            pointer_id=pointer_id,
        )

    def _speculative_forward(
        self,
        prompt: str,
        pointer_block: Any,
        rope_compensated_k: Optional[Any],
    ) -> Any:
        """投机前向：加载指针 KV 缓存，跳过对应片段 Prefill。"""
        # 占位：真实实现拼接缓存 KV + 位置补偿后接续推理。
        return {
            "speculative": True,
            "pointer_id": pointer_block.pointer_id,
            "compensated": rope_compensated_k is not None,
        }
