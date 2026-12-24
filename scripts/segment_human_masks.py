#!/usr/bin/env python3
"""
使用 SegFormer-B2（mattmdjaga/segformer_b2_clothes）对老照片做精细人体/衣物/背景语义分割，
直接导出 GUI 可一键加载的 4 个 Mask 图层：
  <stem>_mask_face.png     （人脸 + 头发 + 颈部/皮肤）
  <stem>_mask_clothes.png  （帽子 + 上衣 + 裙子 + 裤子 + 连衣裙 + 腰带 + 围巾 + 鞋）
  <stem>_mask_bg.png       （背景）
  <stem>_mask_damage.png   （非背景区域内高亮低色度脱膜/白斑初稿）

用法：
  .venv-qwen/bin/python scripts/segment_human_masks.py --input input/input_new.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

MODEL_ID = "mattmdjaga/segformer_b2_clothes"

# SegFormer-B2 clothes 18 类标签：
# 0:Background, 1:Hat, 2:Hair, 3:Sunglasses, 4:Upper-clothes, 5:Skirt, 6:Pants, 7:Dress,
# 8:Belt, 9:Left-shoe, 10:Right-shoe, 11:Face, 12:Left-leg, 13:Right-leg, 14:Left-arm,
# 15:Right-arm, 16:Bag, 17:Scarf
BG_IDS = {0}
FACE_IDS = {2, 3, 11}
CLOTHES_IDS = {1, 4, 5, 6, 7, 8, 9, 10, 16, 17}


def main() -> None:
    parser = argparse.ArgumentParser(description="SegFormer-B2 精细人体/衣物/背景分割并导出 GUI Mask")
    parser.add_argument("--input", required=True, help="输入图片路径")
    parser.add_argument("--model", default=MODEL_ID, help="HuggingFace 模型 ID 或本地路径")
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.is_file():
        raise SystemExit(f"输入文件不存在: {inp}")

    img = Image.open(inp).convert("RGB")
    w, h = img.size

    print(f"[INFO] 加载语义分割模型: {args.model}")
    processor = SegformerImageProcessor.from_pretrained(args.model)
    model = AutoModelForSemanticSegmentation.from_pretrained(args.model)
    model.eval()

    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        up = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )
        pred = up.argmax(dim=1)[0].cpu().numpy()

    bg = np.isin(pred, list(BG_IDS)).astype(np.uint8) * 255
    face = np.isin(pred, list(FACE_IDS)).astype(np.uint8) * 255
    clothes = np.isin(pred, list(CLOTHES_IDS)).astype(np.uint8) * 255

    # 破损初稿：高亮低色度白斑/脱膜（排除背景）
    arr = np.array(img, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sat = arr.max(axis=2) - arr.min(axis=2)
    damage = ((luma > 205.0) & (sat < 32.0) & (bg == 0)).astype(np.uint8) * 255

    stem = inp.stem
    parent = inp.parent
    outputs_map = {
        "face": face,
        "clothes": clothes,
        "bg": bg,
        "damage": damage,
    }
    for key, mask in outputs_map.items():
        out_path = parent / f"{stem}_mask_{key}.png"
        Image.fromarray(mask, mode="L").save(out_path)
        cov = (mask > 0).mean() * 100.0
        print(f"  [OK] {out_path} ({cov:.1f}%)")


if __name__ == "__main__":
    main()
