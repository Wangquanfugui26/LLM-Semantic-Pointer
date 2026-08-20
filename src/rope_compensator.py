"""模块3：RoPE 位置偏移补偿器（真实数学实现，经可行性实验验证）

核心结论（见 docs/feasibility_report.md 实验1）：
在 float64 下，对缓存 K 向量施加「目标位置 - 缓存位置」的旋转补偿，
与目标位置直接计算得到的 K 完全一致（最大误差 0.0），证明补偿数学恒等。

RoPE（旋转位置编码）：位置信息通过旋转矩阵注入，同一段 KV 在不同序列
位置其旋转角度不同。补偿器根据「缓存时位置」与「复用位置」的差值，
对 K 向量做旋转补偿，使其等价于目标位置的表征。
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def rope_freqs(head_dim: int, theta: float = 10000.0) -> "np.ndarray":
    """RoPE 频率表：freqs[i] = theta^(-2i/head_dim)。"""
    i = np.arange(0, head_dim, 2, dtype=np.float64)
    return 1.0 / (theta ** (i / head_dim))


def apply_rope_rotation(x: "np.ndarray", positions: Any, freqs: "np.ndarray") -> "np.ndarray":
    """对最后一维（head_dim，偶数）施加 RoPE 旋转。

    x: [..., head_dim]；positions: 标量或与 x 前导维一致的数组。
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    pos = np.asarray(positions, dtype=np.float64)[..., None]
    angles = pos * freqs  # [..., half]
    cos = np.cos(angles)
    sin = np.sin(angles)
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class RoPECompensator:
    """RoPE 位置偏移补偿器（真实旋转实现）。

    用法：缓存块在位置 `cached_position` 处离线 Prefill，得到 K 向量
    `k_cached`（含该位置的 RoPE 旋转）；复用位置为 `target_position` 时，
    调用 `compensate(k_cached, cached_position, target_position)` 得到
    等价于目标位置的 K。
    """

    def __init__(
        self,
        dim: int = 128,
        theta: float = 10000.0,
        max_seq_len: int = 8192,
    ) -> None:
        """
        Args:
            dim: 旋转维度（head_dim，须为偶数）。
            theta: RoPE 基础频率参数。
            max_seq_len: 最大序列长度。
        """
        self.dim = dim
        self.theta = theta
        self.max_seq_len = max_seq_len
        self._freqs = rope_freqs(dim, theta)

    def compensate(
        self,
        k_vector: Any,
        cached_position: int,
        target_position: int,
    ) -> Any:
        """对缓存 K 向量做位置补偿（真实旋转）。

        Args:
            k_vector: 缓存的 K 向量，shape 最后维须等于 self.dim。
            cached_position: 缓存时的位置。
            target_position: 复用时的目标位置。

        Returns:
            补偿后的 K 向量（与输入同 shape）。
        """
        delta = target_position - cached_position
        if delta == 0:
            return k_vector  # 位置相同，无需补偿
        return apply_rope_rotation(k_vector, delta, self._freqs)

    def validate_compensation(
        self,
        compensated_k: Any,
        reference_k: Any,
        tolerance: float = 1e-3,
    ) -> bool:
        """校验补偿是否到位：比较补偿后 K 与目标位置真实 K 的余弦相似度。

        余弦相似度低于 (1 - tolerance) 判定补偿失败（触发回退）。

        Args:
            compensated_k: 补偿后的 K 向量。
            reference_k: 目标位置原生计算得到的 K 向量（对照）。
            tolerance: 允许的余弦距离容差。
        """
        a = np.asarray(compensated_k, dtype=np.float64).ravel()
        b = np.asarray(reference_k, dtype=np.float64).ravel()
        if a.shape != b.shape or a.size == 0:
            return False
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom < 1e-12:
            return False
        cos = float(np.dot(a, b) / denom)
        return cos >= 1.0 - tolerance
