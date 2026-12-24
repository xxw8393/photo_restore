#!/usr/bin/env bash
# 模型目录初始化、下载、校验脚本
# 预设目录结构：
#   models/mnn/            Rust/MNN 端侧推理模型（*.mnn 与 OSDFace_VRE_embedding.bin）
#   models/qwen-edit-q4/   Qwen-Image-Edit-2511 MLX 4-bit 权重（Stage 2，25 GB）
#   models/loras/          4 步 Lightning LoRA 权重（Stage 2，576 MB）
#   models/raw/            原始 .pth / .onnx 转换暂存目录
#
# 用法：
#   bash scripts/setup_models.sh --check          # 检查所有模型是否就绪
#   bash scripts/setup_models.sh --download-qwen  # 下载 Qwen-Image-Edit-2511 q4 (MLX)
#   bash scripts/setup_models.sh --download-lora  # 下载 4 步 Lightning LoRA
#   bash scripts/setup_models.sh --convert-mnn <in.onnx> <out.mnn>  # ONNX -> MNN 转换封装

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="$ROOT/models"
MNN_DIR="$MODELS_DIR/mnn"
LORA_DIR="$MODELS_DIR/loras"
QWEN_DIR="$MODELS_DIR/qwen-edit-q4"
RAW_DIR="$MODELS_DIR/raw"
HF_BIN="$ROOT/.venv-qwen/bin/hf"

REQUIRED_MNN=(
  "RetinaFace.mnn"
  "GFPGANv1Clean.mnn"
  "RestoreFormerPlusPlus.mnn"
  "ParseNet.mnn"
  "OSDFace_VRE_enc.mnn"
  "OSDFace_EmbedChange.mnn"
  "OSDFace_VAE_enc.mnn"
  "OSDFace_UNet.mnn"
  "OSDFace_VAE_dec.mnn"
  "OSDFace_VRE_embedding.bin"
  "scunet.mnn"
  "sap_scratch.mnn"
  "lama.mnn"
  "DDColor.mnn"
  "modnet.mnn"
  "realesr_x2.mnn"
)

mkdir -p "$MNN_DIR" "$LORA_DIR" "$QWEN_DIR" "$RAW_DIR"

check_models() {
  local missing=0
  echo "=== 检查 MNN 核心模型（models/mnn/ 或 models/） ==="
  for f in "${REQUIRED_MNN[@]}"; do
    if [[ -f "$MNN_DIR/$f" ]]; then
      echo "  [OK] mnn/$f"
    elif [[ -f "$MODELS_DIR/$f" ]]; then
      echo "  [OK] $f (旧平铺位置，可迁移至 mnn/)"
    else
      echo "  [MISSING] $f"
      missing=$((missing + 1))
    fi
  done

  echo "=== 检查 Stage 2 大模型权重 ==="
  if [[ -d "$QWEN_DIR/q4/transformer" ]]; then
    echo "  [OK] qwen-edit-q4/q4"
  else
    echo "  [MISSING] qwen-edit-q4/q4 (运行 --download-qwen)"
    missing=$((missing + 1))
  fi

  local lora_file="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
  if [[ -f "$LORA_DIR/$lora_file" ]]; then
    echo "  [OK] loras/$lora_file"
  else
    echo "  [MISSING] loras/$lora_file (运行 --download-lora)"
    missing=$((missing + 1))
  fi

  echo "=== 校验完成：缺失 $missing 项 ==="
}

download_qwen() {
  echo ">>> 下载 Qwen-Image-Edit-2511 q4 (MLX) 到 $QWEN_DIR ..."
  "$HF_BIN" download fcreait/Qwen-Image-Edit-mflux --include "q4/*" --local-dir "$QWEN_DIR"
}

download_lora() {
  echo ">>> 下载 4 步 Lightning LoRA 到 $LORA_DIR ..."
  "$HF_BIN" download lightx2v/Qwen-Image-Edit-2511-Lightning \
    Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors \
    --local-dir "$LORA_DIR"
}

convert_mnn() {
  local in_onnx="${1:?缺少输入 ONNX 路径}"
  local out_mnn="${2:?缺少输出 MNN 路径}"
  if ! command -v MNNConvert >/dev/null 2>&1; then
    echo "错误：未找到 MNNConvert，请先安装 MNN 工具链。" >&2
    exit 1
  fi
  MNNConvert -f ONNX --modelFile "$in_onnx" --MNNModel "$out_mnn" --bizCode MNN --fp16
}

case "${1:---check}" in
  --check) check_models ;;
  --download-qwen) download_qwen ;;
  --download-lora) download_lora ;;
  --convert-mnn) convert_mnn "${2:-}" "${3:-}" ;;
  *)
    echo "用法: $0 [--check | --download-qwen | --download-lora | --convert-mnn <in.onnx> <out.mnn>]"
    exit 2
    ;;
esac
