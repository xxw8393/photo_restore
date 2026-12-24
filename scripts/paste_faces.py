#!/usr/bin/env python3
"""
将原图 GFPGAN 修复的人脸（100% 原图身份）精确对齐并回贴到 Qwen 底图上：
1. 逐脸局部模板匹配 (cv2.matchTemplate) 消除 Qwen 轻微位移，确保严丝合缝。
2. 仅融合原图人脸的 L（亮度/五官结构）通道并匹配目标亮度，保留 Qwen 的 a/b 暖肤色，彻底消除肤色不齐。

用法：
  .venv-qwen/bin/python scripts/paste_faces.py \
      --orig-faces output/input_new_orig_gfpgan.png \
      --base output/input_new_final_route2.png \
      --boxes output/orig_face_boxes.json \
      --output output/input_new_true_hybrid.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_oval_mask(h: int, w: int, feather: float = 0.28) -> np.ndarray:
    """内部核心区（五官）强制为 1.0 完全覆盖（零重影），仅最外圈皮肤边缘平滑羽化。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = (yy - (h - 1) * 0.5) / max(h * 0.46, 1.0)
    nx = (xx - (w - 1) * 0.5) / max(w * 0.42, 1.0)
    dist = np.sqrt(nx * nx + ny * ny)
    inner = 1.0 - feather
    mask = np.clip((1.0 - dist) / max(feather, 1e-4), 0.0, 1.0)
    # dist <= inner 时严格为 1.0，避免任何五官重影。
    mask[dist <= inner] = 1.0
    return (mask * mask * (3.0 - 2.0 * mask)).astype(np.float32)


def find_best_offset(
    src_l: np.ndarray,
    base_l: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    search_px: int,
) -> tuple[int, int]:
    """在局部窗口内用归一化互相关对齐原图人脸与 Qwen 人脸位置。"""
    bh, bw = base_l.shape[:2]
    tpl = src_l[y0:y1, x0:x1]
    th, tw = tpl.shape[:2]
    sx0 = max(0, x0 - search_px)
    sy0 = max(0, y0 - search_px)
    sx1 = min(bw, x1 + search_px)
    sy1 = min(bh, y1 + search_px)
    region = base_l[sy0:sy1, sx0:sx1]
    if region.shape[0] <= th or region.shape[1] <= tw:
        return 0, 0
    res = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    dx = (sx0 + max_loc[0]) - x0
    dy = (sy0 + max_loc[1]) - y0
    return int(dx), int(dy)


def blend_face_l_only(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray, weight: float) -> np.ndarray:
    """保留 ref 的 a/b 肤色通道，仅将 src 的 L（五官结构与明暗）对齐后按 mask 融合。"""
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    m = mask > 0.25
    if m.sum() >= 50:
        s_l = src_lab[:, :, 0][m]
        r_l = ref_lab[:, :, 0][m]
        s_mean, s_std = float(s_l.mean()), float(s_l.std()) + 1e-5
        r_mean, r_std = float(r_l.mean()), float(r_l.std())
        scale = float(np.clip(0.55 * (r_std / s_std) + 0.45, 0.75, 1.30))
        matched_l = (src_lab[:, :, 0] - s_mean) * scale + r_mean
        matched_l = np.clip(matched_l, 0, 255)
    else:
        matched_l = src_lab[:, :, 0]

    alpha = mask * weight
    out_lab = ref_lab.copy()
    # 1) 轻度平滑 Qwen 的 a/b 色度通道（消除错位的眼睑蓝边、鼻翼/嘴唇橙边），保留整体暖肤色基调。
    ref_a = cv2.GaussianBlur(ref_lab[:, :, 1], (25, 25), 9.0)
    ref_b = cv2.GaussianBlur(ref_lab[:, :, 2], (25, 25), 9.0)
    out_lab[:, :, 1] = ref_a * alpha + ref_lab[:, :, 1] * (1.0 - alpha)
    out_lab[:, :, 2] = ref_b * alpha + ref_lab[:, :, 2] * (1.0 - alpha)
    # 2) 不做过度双边磨皮，保留 GFPGAN 原始皮肤与五官质感；仅加极轻胶片颗粒消除蜡像感。
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 1.1, matched_l.shape).astype(np.float32)
    natural_l = np.clip(matched_l + grain, 0, 255)
    out_lab[:, :, 0] = natural_l * alpha + ref_lab[:, :, 0] * (1.0 - alpha)
    return cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="原图 GFPGAN 人脸精确对齐 + 肤色一致回贴")
    parser.add_argument("--orig-faces", required=True, help="原图经 GFPGAN 修复后的高清图")
    parser.add_argument("--base", required=True, help="Qwen 修复后的身体/背景底图")
    parser.add_argument("--boxes", required=True, help="RetinaFace 导出的 2x 人脸框 JSON 文件路径")
    parser.add_argument("--output", required=True, help="最终合成输出路径")
    parser.add_argument("--trim-border", type=int, default=8, help="Qwen 预处理裁掉的边框像素数（原图坐标系）")
    parser.add_argument("--blend", type=float, default=1.0, help="原图人脸核心区权重（1.0 彻底替换五官无重影）")
    args = parser.parse_args()

    orig = cv2.imread(args.orig_faces)
    base = cv2.imread(args.base)
    if orig is None or base is None:
        raise SystemExit("读图失败，请检查 --orig-faces 与 --base 路径")

    full_oh, full_ow = orig.shape[:2]
    tb = args.trim_border * 2
    if full_oh > tb * 2 + 32 and full_ow > tb * 2 + 32 and tb > 0:
        orig = orig[tb : full_oh - tb, tb : full_ow - tb]
    crop_oh, crop_ow = orig.shape[:2]

    bh, bw = base.shape[:2]
    orig_aligned = cv2.resize(orig, (bw, bh), interpolation=cv2.INTER_LANCZOS4)
    orig_l = cv2.cvtColor(orig_aligned, cv2.COLOR_BGR2GRAY)
    base_l = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)

    sx = bw / float(crop_ow)
    sy = bh / float(crop_oh)
    raw_boxes = json.loads(Path(args.boxes).read_text(encoding="utf-8"))
    print(f"[INFO] 载入 {len(raw_boxes)} 张人脸框")

    out = base.copy()
    for b in raw_boxes:
        x = int((b[0] - tb) * sx)
        y = int((b[1] - tb) * sy)
        w = int((b[2] - b[0]) * sx)
        h = int((b[3] - b[1]) * sy)
        pad_x = int(w * 0.12)
        pad_y_top = int(h * 0.14)
        pad_y_bot = int(h * 0.12)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y_top)
        x1 = min(bw, x + w + pad_x)
        y1 = min(bh, y + h + pad_y_bot)
        cw, ch = x1 - x0, y1 - y0
        if cw < 16 or ch < 16:
            continue

        # 局部搜索对齐（最多偏移框尺寸的 22%）。
        search_px = max(16, int(max(w, h) * 0.22))
        dx, dy = find_best_offset(orig_l, base_l, x0, y0, x1, y1, search_px)
        tx0 = np.clip(x0 + dx, 0, bw - cw)
        ty0 = np.clip(y0 + dy, 0, bh - ch)
        tx1, ty1 = tx0 + cw, ty0 + ch

        src_patch = orig_aligned[y0:y1, x0:x1]
        ref_patch = out[ty0:ty1, tx0:tx1]
        mask = make_oval_mask(ch, cw, feather=0.32)
        out[ty0:ty1, tx0:tx1] = blend_face_l_only(src_patch, ref_patch, mask, args.blend)
        print(f"  [PASTE] src=({x0},{y0}) -> dst=({tx0},{ty0}) shift=({dx:+d},{dy:+d}) size={cw}x{ch}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    print(f"[OK] 输出已保存: {out_path} ({bw}x{bh})")


if __name__ == "__main__":
    main()
