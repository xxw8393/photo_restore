# 老照片修复（photo_restore）

面向严重破损与轻中度老照片的本地混合修复项目：**核心推理链全部 MNN 化并由 Rust（`native/`）离线驱动**；对于下半部大面积脱膜、水渍等重度缺损，可选接入可插拔的 **Stage 2 语义补全模块**（本地 MLX `Qwen-Image-Edit-2511 q4` + 4 步 Lightning LoRA，或云端 API）。

## 项目结构

```text
photo_restore/
├── native/                     # Rust + MNN 离线核心引擎（CLI: photo_restore, C ABI）
├── models/                     # 本地模型权重（*.mnn 与大模型权重分离）
│   ├── *.mnn                   # RetinaFace / GFPGAN / RestoreFormer++ / OSDFace / ParseNet / SCUNet / DDColor / MODNet / SAP / LaMa / RealESRGAN
│   ├── qwen-edit-q4/q4/        # （可选）Qwen-Image-Edit-2511 4-bit MLX 权重（25 GB）
│   └── loras/                  # （可选）4 步 Lightning LoRA（576 MB）
├── scripts/                    # 批处理与组合流水线脚本
│   ├── run_route2_pipeline.py  # 全自动路线 2 流水线（Stage 1 → 2 → 3）
│   ├── qwen_restore_batch.py   # Stage 2：Qwen-Image-Edit-2511 MLX 批处理
│   ├── paste_faces.py          # Stage 3：无重影原图人脸对齐回贴
│   └── fix_faces_fallback.py   # 独立云端成片人脸兜底工具（不依赖 Qwen/MLX）
├── input/                      # 待修复原图
├── output/                     # 修复成片与中间产物（output/work/）
└── docs/
    ├── integration-log.md      # 完整技术实施与踩坑记录（追加式）
    └── qwen-batch-pipeline.md  # MLX Qwen-Image-Edit 使用说明
```

## 三种使用场景

### 1. 轻中度破损（纯本地 Rust + MNN，最快最轻）

```bash
cargo build --manifest-path native/Cargo.toml --bin photo_restore
native/target/debug/photo_restore \
  --input input/input_new.jpg \
  --output output/out.png \
  --model osdface \
  --save-face-boxes output/face_boxes.json
```

支持模型档位：`auto` / `gfpgan` / `restoreformer` / `osdface`。

### 2. 重度破损 · 纯本地批量（路线 2：Stage 1 → 2 → 3）

在 **Apple M4 Pro · 48 GB** 上约 **8.5 分钟/张**（4 步档），支持单张与目录断点续跑：

```bash
# 单张（可配置 Stage 1 OSDFace 融合比例 与 Stage 2 步数）
.venv-qwen/bin/python scripts/run_route2_pipeline.py \
  --input input/input_new.jpg \
  --output output/input_new_final.png \
  --osd-weight 0.6 \
  --steps 4

# 批量处理整个 input/ 目录（--steps 可设为 8 提升衣物/背景纹理）
.venv-qwen/bin/python scripts/run_route2_pipeline.py \
  --input-dir input \
  --output-dir output \
  --osd-weight 0.6 \
  --steps 4
```

### 3. 重度破损 · 云端 API + 本地人脸兜底（不依赖 Qwen / MLX）

- **主流程**：将**原图**（仅做 EXIF 校正与裁边，不要先经小模型预处理以免引入伪影）直接传给云端 API 一步出图。
- **兜底工具**：仅当云端成片某张人脸画走样时，单独运行约 1.5 分钟的本地人脸身份回贴：

```bash
.venv-qwen/bin/python scripts/fix_faces_fallback.py \
  --orig input/input_new.jpg \
  --cloud output/cloud_restored.png \
  --output output/cloud_face_fixed.png \
  --osd-weight 0.6 \
  --blend 1.0 \
  --trim-border 0
```

## 环境依赖

- **Rust 工具链**：用于编译 `native/`（`cargo build --manifest-path native/Cargo.toml --bin photo_restore`）。
- **Python 3.12 + `uv`**（`.venv-qwen`）：用于 MLX `mflux` / OpenCV / 批处理脚本。

```bash
uv venv .venv-qwen
uv pip install --python .venv-qwen/bin/python mflux opencv-python pillow numpy
```

## 跨平台后端说明（Stage 2）

`scripts/qwen_restore_batch.py` 支持 `--backend auto|mlx|diffusers` 自动适配：
- **macOS (Apple Silicon)**：`auto` 默认走 **`mlx`**（`mflux-generate-qwen-edit`，使用 `models/qwen-edit-q4/q4`）。
- **Windows / Linux (NVIDIA GPU)**：`auto` 默认走 **`diffusers`**（`cuda + bfloat16`，无独显自动回退 `cpu`），支持 `--ref-image` 双图参考。

## 文档

- 完整技术实施细节、对比数据、根因排查与踩坑记录：[docs/integration-log.md](docs/integration-log.md)
- `Qwen-Image-Edit` 本地部署与批处理说明：[docs/qwen-batch-pipeline.md](docs/qwen-batch-pipeline.md)
