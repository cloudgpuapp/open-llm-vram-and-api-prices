#!/usr/bin/env bash
# 从 cloudgpu.app 拉最新数据集，覆盖 data/ 下的文件；内容没变就什么都不改
set -euo pipefail
cd "$(dirname "$0")/.."
for f in vram-requirements.json vram-requirements.csv model-api-prices.json model-api-prices.csv; do
  curl -fsSL --retry 3 "https://cloudgpu.app/data/$f" -o "data/$f.tmp"
  mv "data/$f.tmp" "data/$f"
done
