"""流水线单元测试。

运行：python -m pytest tests/ -v
或：python tests/test_pipeline.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pointer_cache import PointerCachePool, default_prefill_fn  # noqa: E402
from predictor_head import PredictorHead, Prediction  # noqa: E402
from rope_compensator import RoPECompensator, apply_rope_rotation  # noqa: E402
from verify_fallback import VerifyFallbackEngine  # noqa: E402


def test_cache_pool_exact_match():
    pool = PointerCachePool(prefill_fn=default_prefill_fn, length_threshold=4)
    pid = pool.add_block("这是一个用于测试的固定知识库片段内容。")
    assert pid is not None
    # 精确匹配：归一化后一致
    assert pool.lookup_exact("  这是一个用于测试的固定知识库片段内容。  ") == pid
    # 未缓存文本不命中
    assert pool.lookup_exact("完全不同的文本") is None


def test_cache_pool_length_threshold():
    pool = PointerCachePool(prefill_fn=default_prefill_fn, length_threshold=50)
    # 过短文本不缓存
    assert pool.add_block("短") is None


def test_predictor_low_confidence_no_reuse():
    predictor = PredictorHead(threshold=0.99)
    pred = predictor.predict(context_repr="x", candidates={})
    assert pred.should_reuse is False
    assert isinstance(pred, Prediction)


def test_rope_compensator_same_position_no_change():
    comp = RoPECompensator(dim=8)
    k = {"simulated": True}
    result = comp.compensate(k, cached_position=5, target_position=5)
    # 位置相同，直接返回原向量
    assert result == k


def test_rope_compensator_real_rotation_identity():
    """真实数学验证：补偿旋转 == 目标位置直接旋转（float64 下误差为 0）。"""
    import numpy as np

    dim = 16
    comp = RoPECompensator(dim=dim)
    rng = np.random.default_rng(0)
    for delta in [1, 7, 33]:
        errs = []
        for _ in range(20):
            h = rng.normal(0, 1, (dim,))
            k_cached = h  # 位置 0 的 K（未旋转）
            k_comp = comp.compensate(k_cached[None, None, :], 0, delta)[0, 0]
            k_direct = apply_rope_rotation(h, delta, comp._freqs)  # 位置 delta 直接旋转
            errs.append(float(np.abs(k_comp - k_direct).max()))
        assert max(errs) < 1e-12, f"delta={delta} 补偿误差 {max(errs)} 非零"


def test_predictor_cosine_scoring():
    """预测头：向量余弦相似度打分应高于阈值触发复用。"""
    import numpy as np

    predictor = PredictorHead(threshold=0.9)
    ctx = np.array([1.0, 0.0, 0.5])
    block = type("B", (), {"hidden_state": np.array([1.0, 0.0, 0.5]), "normalized_text": "x"})()
    pred = predictor.predict(context_repr=ctx, candidates={7: block})
    assert pred.should_reuse is True
    assert pred.pointer_id == 7
    assert pred.confidence > 0.99


def test_verify_fallback_low_confidence_falls_back():
    def native(text):
        return f"native:{text}"

    engine = VerifyFallbackEngine(native_forward=native)
    result = engine.run(
        prompt="hello",
        prediction_should_reuse=False,
        pointer_block=None,
        rope_compensated_k=None,
    )
    assert result.fallback is True
    assert result.used_pointer is False


def test_verify_fallback_verify_failure_rolls_back():
    def native(text):
        return f"native:{text}"

    def bad_verify(out, block):
        # 返回超容差的偏差 → 触发回退
        return 1.0, 1.0

    engine = VerifyFallbackEngine(native_forward=native, attention_tolerance=0.05)
    block = type("B", (), {"pointer_id": 1})()
    result = engine.run(
        prompt="hello",
        prediction_should_reuse=True,
        pointer_block=block,
        rope_compensated_k=None,
        verify_fn=bad_verify,
    )
    assert result.fallback is True
    assert result.verified is False


if __name__ == "__main__":
    tests = [
        test_cache_pool_exact_match,
        test_cache_pool_length_threshold,
        test_predictor_low_confidence_no_reuse,
        test_rope_compensator_same_position_no_change,
        test_rope_compensator_real_rotation_identity,
        test_predictor_cosine_scoring,
        test_verify_fallback_low_confidence_falls_back,
        test_verify_fallback_verify_failure_rolls_back,
    ]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print("全部测试通过。")
