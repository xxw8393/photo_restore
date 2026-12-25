#!/usr/bin/env python3
"""
高低频分离织物纹理精修（纯代码，<1 秒，零模型依赖）：
  - 使用 SegFormer-B2 导出的衣物 Mask，只处理衣物区域（绝不触碰人脸、双手、背景）。
  - 保留低频光影/褶皱/纽扣与强边缘（如格子衬衫线条、衣领、纽扣），
    仅压平深色纯色外套上的 q4 斑驳颗粒，并叠加均匀细腻的棉/毛呢斜纹微纹理。

用法：
  .venv-qwen/bin/python scripts/fabric_texture_smooth.py \
      --input output/input_new_qwen_then_flux_v2.png \
      --mask input/input_new_mask_clothes.png \
      --output output/input_new_fabric_refined.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def make_cotton_weave(h: int, w: int, strength: float = 2.0) -> np.ndarray:
    """生成均匀细腻的斜纹棉/毛呢微纹理（均值为 0，周期 4px）。"""
    yy, xx = np.mgrid[0:h, 0:w]
    twill = (((xx + yy) % 4) == 0).astype(np.float32) - 0.25
    cross = (((xx - yy) % 4) == 0).astype(np.float32) - 0.25
    weave = 0.65 * twill + 0.35 * cross
    rng = np.random.default_rng(42)
    micro = rng.normal(0.0, 0.35, (h, w)).astype(np.float32)
    return (weave + micro) * strength


def main() -> None:
    parser = argparse.ArgumentParser(description="高低频分离 + 织物微纹理精修（仅衣物区域）")
    parser.add_argument("--input", required=True, help="输入图片路径")
    parser.add_argument("--mask", required=True, help="SegFormer 衣物 mask 路径")
    parser.add_argument("--output", required=True, help="输出图片路径")
    parser.add_argument("--smooth-strength", type=float, default=0.90, help="低频斑驳压平强度 (0~1)")
    parser.add_argument("--weave-strength", type=float, default=1.4, help="细织物微纹理强度")
    args = parser.parse_args()

    img = cv2.imread(args.input)
    mask_raw = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if img is None or mask_raw is None:
        raise SystemExit("读图失败，请检查 --input 与 --mask 路径")

    h, w = img.shape[:2]
    mask = cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0
    # 轻微羽化 mask 边界，防止衣服边缘接缝。
    mask = cv2.GaussianBlur(mask, (9, 9), 2.5)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    l = lab[:, :, 0]

    # 三尺度双边滤波：覆盖深色与中灰/军绿外套上的大尺度斑驳脏点，同时严格保护纽扣/衣领/格子线条。
    l_s1 = cv2.bilateralFilter(l, d=21, sigmaColor=58, sigmaSpace=21)
    l_s2 = cv2.bilateralFilter(l_s1, d=15, sigmaColor=44, sigmaSpace=15)
    l_smooth = cv2.bilateralFilter(l_s2, d=9, sigmaColor=30, sigmaSpace=9)
    # 局部梯度保护：高对比度格纹/边缘自动降低平滑权重。
    gx = cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_protect = np.clip(1.0 - grad / 52.0, 0.0, 1.0)

    weave = make_cotton_weave(h, w, strength=args.weave_strength)
    alpha = mask * edge_protect * args.smooth_strength

    out_lab = lab.copy()
    out_lab[:, :, 0] = np.clip(l * (1.0 - alpha) + (l_smooth + weave) * alpha, 0, 255)
    # 色度也轻度平滑，消除深色外套上的色斑。
    a_smooth = cv2.GaussianBlur(lab[:, :, 1], (11, 11), 3.0)
    b_smooth = cv2.GaussianBlur(lab[:, :, 2], (11, 11), 3.0)
    out_lab[:, :, 1] = lab[:, :, 1] * (1.0 - alpha * 0.6) + a_smooth * (alpha * 0.6)
    out_lab[:, :, 2] = lab[:, :, 2] * (1.0 - alpha * 0.6) + b_smooth * (alpha * 0.6)

    out = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    print(f"[OK] 织物纹理精修完成 -> {out_path} ({w}x{h})")


if __name__ == "__main__":
    main()
