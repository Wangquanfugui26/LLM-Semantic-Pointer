"""离线构建语义指针缓存池脚本。

用法：
    python scripts/build_cache.py --kb knowledge_base.txt --out cache.pkl

从知识库文本文件（每行一个片段）离线 Prefill 并构建缓存池。
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pointer_cache import PointerCachePool, default_prefill_fn  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="离线构建语义指针缓存池")
    parser.add_argument("--kb", required=True, help="知识库文本文件（每行一个片段）")
    parser.add_argument("--out", default="cache.pkl", help="输出缓存文件")
    parser.add_argument("--threshold", type=int, default=64, help="最小片段长度阈值")
    args = parser.parse_args()

    with open(args.kb, "r", encoding="utf-8") as f:
        fragments = [line.strip() for line in f if line.strip()]

    pool = PointerCachePool(prefill_fn=default_prefill_fn,
                            length_threshold=args.threshold)
    cached = 0
    for frag in fragments:
        if pool.add_block(frag) is not None:
            cached += 1

    with open(args.out, "wb") as f:
        pickle.dump(pool, f)

    print(f"知识库片段总数: {len(fragments)}")
    print(f"成功缓存块数: {cached}")
    print(f"缓存池大小: {pool.size()}")
    print(f"缓存已保存到: {args.out}")


if __name__ == "__main__":
    main()
