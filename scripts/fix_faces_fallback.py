#!/usr/bin/env python3
"""
独立的人脸身份兜底回贴工具（用于云端 API 成片偶尔把某张人脸画走样时）：
  1. 用原图跑 Rust photo_restore 的 OSDFace + GFPGAN，导出 RetinaFace 精确人脸框并按比例融合。
  2. 用 scripts/paste_faces.py 将融合后的原图人脸精确对齐、平滑暖肤色、无重影地回贴到云端成片上。
完全不依赖 Qwen / MLX，耗时约 1.5 分钟。

用法：
  .venv-qwen/bin/python scripts/fix_faces_fallback.py \
      --orig input/input_new.jpg \
      --cloud output/cloud_restored.png \
      --output output/cloud_face_fixed.png \
      --osd-weight 0.6 \
      --trim-border 0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str]) -> None:
    print(f"  [CMD] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="云端成片原图人脸身份兜底回贴工具")
    parser.add_argument("--orig", required=True, help="原始老照片路径")
    parser.add_argument("--cloud", required=True, help="云端 API 修复后的成片路径")
    parser.add_argument("--output", required=True, help="最终输出路径")
    parser.add_argument("--osd-weight", type=float, default=0.6, help="OSDFace 融合权重（其余为 GFPGAN）")
    parser.add_argument("--blend", type=float, default=1.0, help="回贴核心区权重（1.0 完全替换五官无重影）")
    parser.add_argument("--trim-border", type=int, default=0, help="云端输入相对原图裁掉的边框像素数")
    parser.add_argument("--photo-restore-bin", default=str(ROOT / "native/target/debug/photo_restore"))
    args = parser.parse_args()

    orig = Path(args.orig)
    cloud = Path(args.cloud)
    out = Path(args.output)
    if not orig.is_file():
        sys.exit(f"原图不存在: {orig}")
    if not cloud.is_file():
        sys.exit(f"云端成片不存在: {cloud}")

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="face_fallback_") as td:
        tmp = Path(td)
        orig_osd = tmp / "orig_osdface.png"
        orig_gfp = tmp / "orig_gfpgan.png"
        orig_blend = tmp / "orig_blend.png"
        boxes_json = tmp / "face_boxes.json"

        run_cmd([
            args.photo_restore_bin,
            "--input", str(orig),
            "--output", str(orig_osd),
            "--model", "osdface",
            "--save-face-boxes", str(boxes_json),
        ])
        run_cmd([
            args.photo_restore_bin,
            "--input", str(orig),
            "--output", str(orig_gfp),
            "--model", "gfpgan",
        ])

        o = cv2.imread(str(orig_osd)).astype(np.float32)
        g = cv2.imread(str(orig_gfp)).astype(np.float32)
        b = np.clip(args.osd_weight * o + (1.0 - args.osd_weight) * g, 0, 255).astype(np.uint8)
        cv2.imwrite(str(orig_blend), b)

        out.parent.mkdir(parents=True, exist_ok=True)
        run_cmd([
            sys.executable, str(ROOT / "scripts/paste_faces.py"),
            "--orig-faces", str(orig_blend),
            "--base", str(cloud),
            "--boxes", str(boxes_json),
            "--output", str(out),
            "--trim-border", str(args.trim_border),
            "--blend", str(args.blend),
        ])

    print(f"[OK] 人脸兜底回贴完成 -> {out}，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
