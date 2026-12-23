#!/bin/sh
# 把 Release 上的模型檔下載成 transformers.js 要的資料夾結構：<目的地>/contract-clause/{config.json,tokenizer.json,tokenizer_config.json,labels.json,onnx/model_quantized.onnx}
# 用法: sh fetch_model.sh <目的地，例如 docs/models> [tag，預設 v1.0.0]
set -e
DEST="${1:?目的地}"; TAG="${2:-v1.0.0}"
BASE="https://github.com/ElaineChi-art/contract-model/releases/download/$TAG"
mkdir -p "$DEST/contract-clause/onnx"
for f in config.json tokenizer.json tokenizer_config.json labels.json; do curl -fsSL -o "$DEST/contract-clause/$f" "$BASE/$f"; done
curl -fSL -o "$DEST/contract-clause/onnx/model_quantized.onnx" "$BASE/model_quantized.onnx"
ls -la "$DEST/contract-clause" "$DEST/contract-clause/onnx"
