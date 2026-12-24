#!/usr/bin/env python3
"""
路线 2 全自动本地老照片修复流水线（支持单张或批量目录）：
  Stage 1: Rust photo_restore 分别跑 OSDFace + GFPGAN，导出原图人脸框并按 60%/40% 融合（零重影）。
  Stage 2: MLX Qwen-Image-Edit-2511 q4 + 4 步 Lightning LoRA (--no-bake-lora) 做语义补全与上色。
  Stage 3: scripts/paste_faces.py 实心五官核心区 (--blend 1.0) + matchTemplate 对齐 + 平滑暖肤色回贴。

用法示例：
  # 单张（4 步快速档，~8.5 分钟）
  .venv-qwen/bin/python scripts/run_route2_pipeline.py \
      --input input/input_new.jpg \
      --output output/input_new_final.png

  # 单张（8 步高质量档）
  .venv-qwen/bin/python scripts/run_route2_pipeline.py \
      --input input/input_new.jpg \
      --output output/input_new_final_8step.png \
      --steps 8

  # 批量处理整个目录（断点续跑，自动跳过已完成）
  .venv-qwen/bin/python scripts/run_route2_pipeline.py \
      --input-dir input \
      --output-dir output \
      --steps 4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str]) -> None:
    print(f"  [CMD] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if args.input:
        inp = Path(args.input)
        if not inp.is_file():
            sys.exit(f"输入文件不存在: {inp}")
        out = Path(args.output) if args.output else Path(args.output_dir) / f"{inp.stem}_final.png"
        return [(inp, out)]
    if args.input_dir:
        in_dir = Path(args.input_dir)
        out_dir = Path(args.output_dir)
        if not in_dir.is_dir():
            sys.exit(f"输入目录不存在: {in_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        return [
            (p, out_dir / f"{p.stem}_final.png")
            for p in sorted(in_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
    sys.exit("请指定 --input 或 --input-dir")


def blend_osd_gfp(osd_path: Path, gfp_path: Path, out_path: Path, osd_weight: float = 0.6) -> None:
    o = cv2.imread(str(osd_path))
    g = cv2.imread(str(gfp_path))
    if o is None or g is None:
        raise RuntimeError(f"融合读图失败: {osd_path}, {gfp_path}")
    b = np.clip(osd_weight * o.astype(np.float32) + (1.0 - osd_weight) * g.astype(np.float32), 0, 255)
    cv2.imwrite(str(out_path), b.astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description="路线 2 全自动本地老照片修复流水线")
    parser.add_argument("--input", help="单张输入图片路径")
    parser.add_argument("--output", help="单张最终输出路径")
    parser.add_argument("--input-dir", help="批量输入目录")
    parser.add_argument("--output-dir", default="output", help="输出目录")
    parser.add_argument("--work-dir", default="output/work", help="中间产物目录")
    parser.add_argument("--photo-restore-bin", default=str(ROOT / "native/target/debug/photo_restore"))
    parser.add_argument("--model", default=str(ROOT / "models/qwen-edit-q4/q4"))
    parser.add_argument(
        "--lora",
        default=str(ROOT / "models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
    )
    parser.add_argument("--steps", type=int, default=4, help="Stage 2 Qwen 推理步数（推荐 4 或 8）")
    parser.add_argument("--guidance", type=float, default=1.0, help="Stage 2 guidance")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子")
    parser.add_argument("--osd-weight", type=float, default=0.6, help="OSDFace 融合权重（其余为 GFPGAN）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有输出")
    parser.add_argument("--dry-run", action="store_true", help="仅打印计划，不执行")
    args = parser.parse_args()

    jobs = collect_jobs(args)
    pending = [(i, o) for i, o in jobs if args.overwrite or not o.exists()]
    print(f"[INFO] 共 {len(jobs)} 张图片，待处理 {len(pending)} 张（steps={args.steps}）")
    if not pending:
        return

    if args.dry_run:
        for inp, out in pending:
            print(f"  [DRY-RUN] {inp} -> {out}")
        return

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    for idx, (inp, out) in enumerate(pending, start=1):
        t0 = time.time()
        stem = inp.stem
        orig_osd = work_dir / f"{stem}_orig_osdface.png"
        orig_gfp = work_dir / f"{stem}_orig_gfpgan.png"
        orig_blend = work_dir / f"{stem}_orig_blend.png"
        boxes_json = work_dir / f"{stem}_face_boxes.json"
        qwen_out = work_dir / f"{stem}_qwen_{args.steps}step.png"
        out.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n=== [{idx}/{len(pending)}] {inp} -> {out} ===")

        # Stage 1: OSDFace + GFPGAN + 人脸框导出 + 融合
        if args.overwrite or not orig_osd.exists() or not boxes_json.exists():
            run_cmd([
                args.photo_restore_bin,
                "--input", str(inp),
                "--output", str(orig_osd),
                "--model", "osdface",
                "--save-face-boxes", str(boxes_json),
            ])
        if args.overwrite or not orig_gfp.exists():
            run_cmd([
                args.photo_restore_bin,
                "--input", str(inp),
                "--output", str(orig_gfp),
                "--model", "gfpgan",
            ])
        blend_osd_gfp(orig_osd, orig_gfp, orig_blend, args.osd_weight)
        print(f"  [Stage 1] 融合完成 -> {orig_blend}")

        # Stage 2: Qwen-Image-Edit-2511 q4 + Lightning LoRA (--no-bake-lora)
        if args.overwrite or not qwen_out.exists():
            run_cmd([
                py, str(ROOT / "scripts/qwen_restore_batch.py"),
                "--model", args.model,
                "--lora", args.lora,
                "--input", str(inp),
                "--output", str(qwen_out),
                "--seed", str(args.seed),
                "--steps", str(args.steps),
                "--guidance", str(args.guidance),
                "--overwrite",
            ])

        # Stage 3: 精确对齐 + 平滑暖肤色 + 实心核心区无重影回贴
        run_cmd([
            py, str(ROOT / "scripts/paste_faces.py"),
            "--orig-faces", str(orig_blend),
            "--base", str(qwen_out),
            "--boxes", str(boxes_json),
            "--output", str(out),
            "--blend", "1.0",
        ])
        print(f"=== [{idx}/{len(pending)}] 完成 -> {out}，总耗时 {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
