"""模块1：离线语义指针缓存池（指针内存库）

功能：
- 对高频知识库、通用文档、业务固定片段做离线 Prefill；
- 预计算每段文本的多层 KV 缓存、Hidden 隐状态；
- 为每个语义块分配唯一语义指针 ID；
- 存储 RoPE 位置偏移元信息，用于后续位置补偿修正；
- 支持动态淘汰更新（LRU + 热度加权）。

本模块与具体推理引擎解耦，通过传入的 `prefill_fn` 回调获取 KV 缓存。
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class SemanticBlock:
    """一个已缓存的语义块。"""

    pointer_id: int
    text: str
    normalized_text: str
    kv_cache: object  # 预计算的 KV 隐状态（由 prefill_fn 产生）
    hidden_state: object  # Hidden 隐状态
    rope_offset: int  # 缓存时的 RoPE 位置偏移元信息
    hit_count: int = 0
    last_access: float = 0.0


class PointerCachePool:
    """离线语义指针缓存池。"""

    def __init__(
        self,
        prefill_fn: Callable[[str], Tuple[object, object]],
        max_blocks: int = 1024,
        length_threshold: int = 64,
    ) -> None:
        """
        Args:
            prefill_fn: 对一段文本做 Prefill，返回 (kv_cache, hidden_state)。
            max_blocks: 缓存池最大块数（超出触发淘汰）。
            length_threshold: 小于该长度的块不缓存（避免预测开销 > 收益）。
        """
        self._prefill_fn = prefill_fn
        self._max_blocks = max_blocks
        self._length_threshold = length_threshold
        self._blocks: Dict[int, SemanticBlock] = {}
        self._text_index: Dict[str, int] = {}  # normalized_text -> pointer_id
        self._next_id = 0
        self._lock = threading.Lock()

    @staticmethod
    def _normalize(text: str) -> str:
        """文本归一化：去空白、规范化，用于精确匹配。"""
        return " ".join(text.split()).strip()

    def add_block(self, text: str) -> Optional[int]:
        """将一段文本离线 Prefill 并加入缓存池，返回语义指针 ID。

        若文本过短（低于阈值）或已存在，则返回 None / 已有 ID。
        """
        normalized = self._normalize(text)
        if len(normalized) < self._length_threshold:
            return None

        with self._lock:
            if normalized in self._text_index:
                return self._text_index[normalized]

            kv_cache, hidden_state = self._prefill_fn(normalized)
            pointer_id = self._next_id
            self._next_id += 1

            block = SemanticBlock(
                pointer_id=pointer_id,
                text=text,
                normalized_text=normalized,
                kv_cache=kv_cache,
                hidden_state=hidden_state,
                rope_offset=0,  # 离线预计算时位置偏移为 0，复用时由补偿器调整
            )
            self._blocks[pointer_id] = block
            self._text_index[normalized] = pointer_id

            if len(self._blocks) > self._max_blocks:
                self._evict()
            return pointer_id

    def lookup_exact(self, text: str) -> Optional[int]:
        """精确匹配：文本归一化后与缓存块完全一致则命中。"""
        normalized = self._normalize(text)
        pointer_id = self._text_index.get(normalized)
        if pointer_id is not None:
            self._touch(pointer_id)
        return pointer_id

    def get_block(self, pointer_id: int) -> Optional[SemanticBlock]:
        block = self._blocks.get(pointer_id)
        if block is not None:
            self._touch(pointer_id)
        return block

    def _touch(self, pointer_id: int) -> None:
        block = self._blocks.get(pointer_id)
        if block is not None:
            block.hit_count += 1
            block.last_access = 0.0  # 简化：可用 time.time()

    def _evict(self) -> None:
        """淘汰策略：LRU + 热度加权。评分越低越先淘汰。"""
        if not self._blocks:
            return
        # 简化评分：命中次数越低、越久未访问，评分越低
        worst_id = min(
            self._blocks,
            key=lambda pid: (self._blocks[pid].hit_count, self._blocks[pid].last_access),
        )
        removed = self._blocks.pop(worst_id)
        self._text_index.pop(removed.normalized_text, None)

    def size(self) -> int:
        return len(self._blocks)

    def clear(self) -> None:
        with self._lock:
            self._blocks.clear()
            self._text_index.clear()


def default_prefill_fn(text: str) -> Tuple[object, object]:
    """默认 Prefill 回调（占位实现，供测试/演示使用）。

    真实场景应接入 Qwen / llama.cpp / vLLM 的 Prefill 接口。
    这里用一个确定性哈希模拟 KV 缓存，便于演示流水线。
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {"simulated_kv": digest}, {"simulated_hidden": digest[:32]}
