#!/usr/bin/env python3
"""
批量老照片语义级修复脚本（默认走 Apple Silicon 原生 MLX / mflux，可选 diffusers）。

用法示例：
  # 单张修复（默认使用 mflux + models/qwen-edit-q4/q4）
  .venv-qwen/bin/python scripts/qwen_restore_batch.py \
      --input input/input_new.jpg \
      --output output/input_new_restored.png

  # 批量修复整个目录（跳过已存在的输出）
  .venv-qwen/bin/python scripts/qwen_restore_batch.py \
      --input-dir input \
      --output-dir output \
      --seed 42 \
      --steps 28
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_PROMPT = (
    "Restore this heavily damaged vintage Chinese family group portrait into a clean, sharp, "
    "photorealistic restored photograph while preserving EVERY person's exact facial identity, "
    "age, expression, hairstyle, cap, and exact seated/standing pose: "
    "Completely repair and reconstruct the severe peeling emulsion, water stains, white flaking, "
    "mold spots, and tears covering the lower 40% of the photo, seamlessly reconstructing natural, "
    "period-accurate 1960s-1970s Chinese clothing (muted olive-green Mao/military-style jacket and "
    "cap ONLY for the young man in back right, dark gray cap for the seated grandfather on the right, "
    "bare heads with NO extra caps for the woman in back left, the standing boy on the front left, "
    "the seated grandmother in the center, and the two young boys in front right wearing plaid shirts; "
    "keep the grandmother and grandfather clearly seated). "
    "Add the young girl from the second reference photo sitting on the seated grandmother's lap in the "
    "center foreground, wearing the striped sweater under a dark jacket with white socks, matching the "
    "vintage studio lighting and 1970s portrait tone. "
    "Thoroughly clean and smooth the moldy, stained backdrop into a natural, clean, softly textured "
    "vintage studio portrait wall. Preserve all 7 people's exact faces faithfully and crisply, "
    "removing small white dust/damage spots on the girl's mouth/hair and around the children's faces. "
    "Apply natural, subtle, harmonious vintage colorization with warm realistic skin tones and a "
    "neutral warm-gray/brown studio backdrop. Crop out the uneven white/black scan borders cleanly."
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if args.input:
        inp = Path(args.input)
        if not inp.is_file():
            sys.exit(f"输入文件不存在: {inp}")
        out = Path(args.output) if args.output else inp.with_name(f"{inp.stem}_restored.png")
        return [(inp, out)]

    if args.input_dir:
        in_dir = Path(args.input_dir)
        out_dir = Path(args.output_dir or "output")
        if not in_dir.is_dir():
            sys.exit(f"输入目录不存在: {in_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        return [
            (p, out_dir / f"{p.stem}_restored.png")
            for p in sorted(in_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]

    sys.exit("请指定 --input 或 --input-dir")


def preprocess_image(inp: Path, trim_border: int) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(inp)).convert("RGB")
    if trim_border > 0:
        w, h = img.size
        if w > trim_border * 2 + 16 and h > trim_border * 2 + 16:
            img = img.crop((trim_border, trim_border, w - trim_border, h - trim_border))
    return img


def find_mflux_bin() -> str:
    local = Path(sys.executable).parent / "mflux-generate-qwen-edit"
    if local.exists():
        return str(local)
    found = shutil.which("mflux-generate-qwen-edit")
    if found:
        return found
    sys.exit("未找到 mflux-generate-qwen-edit，请先安装: uv pip install mflux")


def run_mflux_job(
    mflux_bin: str,
    model_path: str,
    img: Image.Image,
    out: Path,
    prompt: str,
    seed: int,
    steps: int,
    guidance: float,
    lora: str | None = None,
    ref_image: str | None = None,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        img.save(tmp_path)
        image_paths = [str(tmp_path)]
        if ref_image:
            image_paths.append(ref_image)
        cmd = [
            mflux_bin,
            "--model",
            model_path,
            "--base-model",
            "qwen-image-edit-2511",
            "--image-paths",
            *image_paths,
            "--prompt",
            prompt,
            "--steps",
            str(steps),
            "--guidance",
            str(guidance),
            "--seed",
            str(seed),
            "--output",
            str(out),
        ]
        if lora:
            cmd.extend(["--lora", lora, "1.0", "--no-bake-lora"])
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def detect_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    return "diffusers"


def run_diffusers_job(
    model_path: str,
    img: Image.Image,
    out: Path,
    prompt: str,
    seed: int,
    steps: int,
    guidance: float,
    ref_image: str | None = None,
) -> None:
    """跨平台后备后端（Windows / Linux NVIDIA CUDA 或 CPU）。"""
    import torch
    from diffusers import QwenImageEditPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[INFO] diffusers 后端加载: {model_path} (device={device}, dtype={dtype})")
    pipe = QwenImageEditPipeline.from_pretrained(model_path, torch_dtype=dtype).to(device)
    images = [img]
    if ref_image:
        images.append(ImageOps.exif_transpose(Image.open(ref_image)).convert("RGB"))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    res = pipe(
        image=images[0] if len(images) == 1 else images,
        prompt=prompt,
        num_inference_steps=steps,
        true_cfg_scale=guidance,
        generator=gen,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    res.images[0].save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen-Image-Edit 跨平台批量老照片修复脚本")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "mlx", "diffusers"],
        help="推理后端：auto（macOS Apple Silicon 走 mlx，其他平台走 diffusers）",
    )
    parser.add_argument(
        "--model",
        default="models/qwen-edit-q4/q4",
        help="mflux 量化模型目录路径（默认 models/qwen-edit-q4/q4）",
    )
    parser.add_argument("--input", help="单张输入图片路径")
    parser.add_argument("--output", help="单张输出图片路径")
    parser.add_argument("--input-dir", help="批量输入目录")
    parser.add_argument("--output-dir", default="output", help="批量输出目录")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="修复指令 prompt")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子，保证可复现")
    parser.add_argument("--steps", type=int, default=28, help="推理步数")
    parser.add_argument("--guidance", type=float, default=4.0, help="引导强度")
    parser.add_argument("--lora", default=None, help="可选 LoRA safetensors 路径（如 4 步 Lightning LoRA）")
    parser.add_argument("--ref-image", default=None, help="可选第二张参考图路径（如补全缺失人物）")
    parser.add_argument("--trim-border", type=int, default=8, help="预处理裁掉的扫描边框像素数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    parser.add_argument("--dry-run", action="store_true", help="仅列出待处理任务，不执行推理")
    args = parser.parse_args()

    jobs = collect_jobs(args)
    if not jobs:
        print("[INFO] 没有找到可处理的图片。")
        return

    pending = [(i, o) for i, o in jobs if args.overwrite or not o.exists()]
    print(f"[INFO] 共 {len(jobs)} 张图片，待处理 {len(pending)} 张")
    if not pending:
        print("[INFO] 所有输出文件均已存在，跳过（使用 --overwrite 强制重跑）。")
        return

    if args.dry_run:
        for inp, out in pending:
            print(f"  [DRY-RUN] {inp} -> {out}")
        return

    backend = detect_backend(args.backend)
    print(f"[INFO] 使用后端: {backend}")
    mflux_bin = find_mflux_bin() if backend == "mlx" else ""
    for idx, (inp, out) in enumerate(pending, start=1):
        print(f"\n[{idx}/{len(pending)}] 处理: {inp} -> {out}")
        t0 = time.time()
        img = preprocess_image(inp, args.trim_border)
        if backend == "mlx":
            run_mflux_job(mflux_bin, args.model, img, out, args.prompt, args.seed, args.steps, args.guidance, args.lora, args.ref_image)
        else:
            run_diffusers_job(args.model, img, out, args.prompt, args.seed, args.steps, args.guidance, args.ref_image)
        print(f"[{idx}/{len(pending)}] 完成，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
