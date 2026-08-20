#!/usr/bin/env bash
# 一键运行演示脚本
set -e

cd "$(dirname "$0")/.."

echo "=== 运行最小可行性演示 ==="
python examples/demo_qwen.py

echo ""
echo "=== 运行单元测试 ==="
python tests/test_pipeline.py

echo ""
echo "=== 完成 ==="
