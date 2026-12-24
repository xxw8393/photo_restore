#!/usr/bin/env bash
# 批量将 ONNX 模型转换为 MNN（fp16）并输出到 models/mnn/。
# 用法：
#   bash scripts/convert_all_mnn.sh              # 扫描 models/raw/ 与 models/ 下的 *.onnx
#   bash scripts/convert_all_mnn.sh --force      # 强制覆盖已存在的 *.mnn

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="$ROOT/models/raw"
MODELS_DIR="$ROOT/models"
OUT_DIR="$MODELS_DIR/mnn"
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

if ! command -v MNNConvert >/dev/null 2>&1; then
  echo "错误：未找到 MNNConvert，请先安装 MNN 工具链。" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# 待转换的 ONNX 文件名列表（与 Rust MnnEngine 加载名保持一致）
ONNX_MODELS=(
  "RetinaFace"
  "GFPGANv1Clean"
  "RestoreFormerPlusPlus"
  "ParseNet"
  "OSDFace_VRE_enc"
  "OSDFace_EmbedChange"
  "OSDFace_VAE_enc"
  "OSDFace_UNet"
  "OSDFace_VAE_dec"
  "lama"
  "DDColor"
)

# 对精度敏感的模型强制使用 FP32（其余使用 --fp16）
is_fp32_model() {
  case "$1" in
    lama|DDColor) return 0 ;;
    *) return 1 ;;
  esac
}

for name in "${ONNX_MODELS[@]}"; do
  src=""
  if [[ -f "$RAW_DIR/${name}.onnx" ]]; then
    src="$RAW_DIR/${name}.onnx"
  elif [[ -f "$MODELS_DIR/${name}.onnx" ]]; then
    src="$MODELS_DIR/${name}.onnx"
  else
    echo "[SKIP] 未找到 ${name}.onnx"
    continue
  fi

  dst="$OUT_DIR/${name}.mnn"
  if [[ -f "$dst" && "$FORCE" -eq 0 ]]; then
    echo "[OK]   已存在 $dst（加 --force 重转）"
    continue
  fi

  if is_fp32_model "$name"; then
    echo "[CONV fp32] $src -> $dst"
    MNNConvert -f ONNX --modelFile "$src" --MNNModel "$dst" --bizCode MNN
  else
    echo "[CONV fp16] $src -> $dst"
    MNNConvert -f ONNX --modelFile "$src" --MNNModel "$dst" --bizCode MNN --fp16
  fi
done

echo "完成：MNN 输出目录 $OUT_DIR"
