# Qwen-Image-Edit 本地批量老照片修复方案（路线 2）

适配环境：**Apple M4 Pro · 48 GB 统一内存 · 161 GB 可用磁盘**。

## 架构说明

- **Stage 1（预处理 + 人脸锚点）**：`scripts/qwen_restore_batch.py` 先做 EXIF 方向校正与扫描边框裁切；如需严格锁死人脸身份，可用 `native/target/debug/photo_restore` 导出 GFPGAN / RestoreFormer++ 修复后的人脸。
- **Stage 2（语义级重绘与上色）**：本地运行 `Qwen-Image-Edit`，通过固定中文 prompt + 固定 `--seed` + `--steps` 完成：
  - 下半部大面积脱膜 / 水渍缺损补全
  - 背景霉斑清洗与影楼暖灰棕背景重建
  - 零星白点去除与自然低饱和复古上色
- **Stage 3（批处理与可复现）**：支持 `--input-dir` / `--output-dir` 批量运行、自动跳过已生成文件、断点续跑。

## 1. 创建本地虚拟环境（`uv`）

```bash
cd /Users/xuxingwang/AI/photo_restore
uv venv .venv-qwen
uv pip install --python .venv-qwen/bin/python \
  torch torchvision diffusers transformers accelerate safetensors pillow modelscope
```

## 2. 下载模型权重（推荐 ModelScope 国内源）

```bash
.venv-qwen/bin/python -c "
from modelscope import snapshot_download
path = snapshot_download('Qwen/Qwen-Image-Edit', local_dir='models/Qwen-Image-Edit')
print('Downloaded to:', path)
"
```

## 3. 单张测试 & 批量修复

```bash
# 先 dry-run 检查任务列表
.venv-qwen/bin/python scripts/qwen_restore_batch.py \
  --input input/input_new.jpg \
  --output output/input_new_restored.png \
  --dry-run

# 单张修复（使用本地 ModelScope 模型）
.venv-qwen/bin/python scripts/qwen_restore_batch.py \
  --model models/Qwen-Image-Edit \
  --input input/input_new.jpg \
  --output output/input_new_restored.png \
  --seed 42 --steps 40

# 批量修复整个 input/ 目录
.venv-qwen/bin/python scripts/qwen_restore_batch.py \
  --model models/Qwen-Image-Edit \
  --input-dir input \
  --output-dir output \
  --seed 42 --steps 40
```

## 4. 说明

- 若 `Qwen-Image-Edit` 原版显存/内存占用偏高，可在 `models/` 中替换为量化版或开启 `pipe.enable_model_cpu_offload()`。
- 固定 `--seed` 与 `--prompt` 可保证同批次老照片风格高度一致、可稳定复现。
