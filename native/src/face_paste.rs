//! Stage 1 人脸融合与 Stage 3 原图人脸精确对齐回贴（纯 Rust，零 Python/OpenCV 依赖）。
//!
//! 特性：
//! 1. `blend_bgr`: 将同一套 RetinaFace 对齐坐标下的 OSDFace 与 GFPGAN 按比例融合（零重影）。
//! 2. `find_best_offset`: 局部归一化互相关（NCC）对齐，修正大模型重绘产生的轻微位移。
//! 3. `make_oval_mask`: 核心五官区严格 `1.0` 实心平台，仅最外圈皮肤边缘平滑羽化（零重影）。
//! 4. `paste_faces_bgr`: 保留底图平滑暖色度（消除眼睑蓝边/嘴唇橙边），仅回贴原图亮度与五官结构并加极轻颗粒。

use crate::image_ops;

/// 按 `osd_weight` 融合两张同尺寸 BGR f32 [0,255] 图像（如 OSDFace + GFPGAN）。
pub fn blend_bgr(osd: &[f32], gfp: &[f32], osd_weight: f32) -> Vec<f32> {
    let w1 = osd_weight.clamp(0.0, 1.0);
    let w0 = 1.0 - w1;
    osd.iter()
        .zip(gfp.iter())
        .map(|(&o, &g)| (w1 * o + w0 * g).clamp(0.0, 255.0))
        .collect()
}

/// 内部核心区（dist <= 1 - feather）严格为 1.0，最外圈 smoothstep 羽化至 0.0。
pub fn make_oval_mask(h: usize, w: usize, feather: f32) -> Vec<f32> {
    let mut mask = vec![0.0f32; h * w];
    let inner = 1.0 - feather;
    let inv_f = 1.0 / feather.max(1e-4);
    let cy = (h.saturating_sub(1) as f32) * 0.5;
    let cx = (w.saturating_sub(1) as f32) * 0.5;
    let ry = (h as f32 * 0.46).max(1.0);
    let rx = (w as f32 * 0.42).max(1.0);
    for y in 0..h {
        let ny = (y as f32 - cy) / ry;
        for x in 0..w {
            let nx = (x as f32 - cx) / rx;
            let dist = (nx * nx + ny * ny).sqrt();
            let v = if dist <= inner {
                1.0
            } else {
                let t = ((1.0 - dist) * inv_f).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            mask[y * w + x] = v;
        }
    }
    mask
}

/// 局部归一化互相关（NCC）搜索最佳整数位移 `(dx, dy)`（步长 2 提速后再精搜 1px）。
pub fn find_best_offset(
    src_l: &[f32],
    base_l: &[f32],
    bw: usize,
    bh: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    search_px: isize,
) -> (isize, isize) {
    let n = (cw * ch) as f64;
    if n < 16.0 {
        return (0, 0);
    }
    // 预计算模板均值与标准差（采样步长 2 提速 4x）。
    let mut s_sum = 0.0f64;
    let mut s_sq = 0.0f64;
    let mut cnt = 0usize;
    for y in (0..ch).step_by(2) {
        let row = (y0 + y) * bw + x0;
        for x in (0..cw).step_by(2) {
            let v = src_l[row + x] as f64;
            s_sum += v;
            s_sq += v * v;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return (0, 0);
    }
    let s_mean = s_sum / cnt as f64;
    let s_var = (s_sq / cnt as f64 - s_mean * s_mean).max(1e-6);
    let s_std = s_var.sqrt();

    let score = |dx: isize, dy: isize| -> f64 {
        let tx0 = x0 as isize + dx;
        let ty0 = y0 as isize + dy;
        if tx0 < 0 || ty0 < 0 || tx0 + cw as isize > bw as isize || ty0 + ch as isize > bh as isize {
            return -1.0;
        }
        let tx0 = tx0 as usize;
        let ty0 = ty0 as usize;
        let mut b_sum = 0.0f64;
        let mut b_sq = 0.0f64;
        let mut cov = 0.0f64;
        for y in (0..ch).step_by(2) {
            let srow = (y0 + y) * bw + x0;
            let brow = (ty0 + y) * bw + tx0;
            for x in (0..cw).step_by(2) {
                let sv = src_l[srow + x] as f64 - s_mean;
                let bv = base_l[brow + x] as f64;
                b_sum += bv;
                b_sq += bv * bv;
                cov += sv * bv;
            }
        }
        let b_mean = b_sum / cnt as f64;
        let b_std = (b_sq / cnt as f64 - b_mean * b_mean).max(1e-6).sqrt();
        cov / (cnt as f64 * s_std * b_std)
    };

    let (mut best_dx, mut best_dy) = (0isize, 0isize);
    let mut best_s = -2.0f64;
    for dy in (-search_px..=search_px).step_by(2) {
        for dx in (-search_px..=search_px).step_by(2) {
            let s = score(dx, dy);
            if s > best_s {
                best_s = s;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }
    for dy in (best_dy - 1)..=(best_dy + 1) {
        for dx in (best_dx - 1)..=(best_dx + 1) {
            let s = score(dx, dy);
            if s > best_s {
                best_s = s;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }
    (best_dx, best_dy)
}

/// 将原图修复后的 BGR 人脸（按 `face_boxes` 与 `trim_border`）精确对齐并回贴到底图 `base_bgr`。
/// `face_boxes`: 原图 2× 坐标系下的 `[x1, y1, x2, y2]` 人脸框。
pub fn paste_faces_bgr(
    orig_bgr: &[f32],
    ow: usize,
    oh: usize,
    base_bgr: &[f32],
    bw: usize,
    bh: usize,
    face_boxes: &[[f32; 4]],
    trim_border_orig: usize,
    blend: f32,
) -> Vec<f32> {
    let tb = trim_border_orig * 2;
    let (crop_bgr, cw_src, ch_src) = if tb > 0 && ow > tb * 2 + 32 && oh > tb * 2 + 32 {
        let nx = ow - tb * 2;
        let ny = oh - tb * 2;
        let mut c = vec![0.0f32; nx * ny * 3];
        for y in 0..ny {
            let src = ((y + tb) * ow + tb) * 3;
            let dst = y * nx * 3;
            c[dst..dst + nx * 3].copy_from_slice(&orig_bgr[src..src + nx * 3]);
        }
        (c, nx, ny)
    } else {
        (orig_bgr.to_vec(), ow, oh)
    };

    let orig_aligned = image_ops::resize_bilinear(&crop_bgr, cw_src, ch_src, bw, bh);
    let orig_l = image_ops::bgr_to_gray(&orig_aligned, bw, bh);
    let base_l = image_ops::bgr_to_gray(base_bgr, bw, bh);

    let sx = bw as f32 / cw_src as f32;
    let sy = bh as f32 / ch_src as f32;
    let mut out = base_bgr.to_vec();

    // 简易确定性伪随机颗粒（消除蜡像感，保证可复现）。
    let mut rng_state: u32 = 42;
    let mut next_grain = || -> f32 {
        rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = (rng_state >> 8) as f32 / 16_777_215.0; // [0,1]
        (u - 0.5) * 2.2
    };

    for b in face_boxes {
        let fx = (b[0] - tb as f32) * sx;
        let fy = (b[1] - tb as f32) * sy;
        let fw = (b[2] - b[0]) * sx;
        let fh = (b[3] - b[1]) * sy;
        let x0 = (fx - fw * 0.12).max(0.0).floor() as usize;
        let y0 = (fy - fh * 0.14).max(0.0).floor() as usize;
        let x1 = (fx + fw * 1.12).min(bw as f32).ceil() as usize;
        let y1 = (fy + fh * 1.12).min(bh as f32).ceil() as usize;
        let cw = x1.saturating_sub(x0);
        let ch = y1.saturating_sub(y0);
        if cw < 16 || ch < 16 {
            continue;
        }

        let search_px = (fw.max(fh) * 0.22).max(16.0) as isize;
        let (dx, dy) = find_best_offset(&orig_l, &base_l, bw, bh, x0, y0, cw, ch, search_px);
        let tx0 = (x0 as isize + dx).clamp(0, (bw - cw) as isize) as usize;
        let ty0 = (y0 as isize + dy).clamp(0, (bh - ch) as isize) as usize;

        let mask = make_oval_mask(ch, cw, 0.32);

        // 统计 mask 内原图与底图亮度均值/标准差。
        let (mut s_sum, mut s_sq, mut r_sum, mut r_sq, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize);
        for y in 0..ch {
            for x in 0..cw {
                if mask[y * cw + x] > 0.25 {
                    let sl = orig_l[(y0 + y) * bw + (x0 + x)];
                    let rl = base_l[(ty0 + y) * bw + (tx0 + x)];
                    s_sum += sl;
                    s_sq += sl * sl;
                    r_sum += rl;
                    r_sq += rl * rl;
                    cnt += 1;
                }
            }
        }
        let (s_mean, s_std, r_mean, scale) = if cnt >= 50 {
            let sm = s_sum / cnt as f32;
            let rm = r_sum / cnt as f32;
            let ss = (s_sq / cnt as f32 - sm * sm).max(1e-4).sqrt();
            let rs = (r_sq / cnt as f32 - rm * rm).max(0.0).sqrt();
            let sc = (0.55 * (rs / ss) + 0.45).clamp(0.75, 1.30);
            (sm, ss, rm, sc)
        } else {
            (0.0, 1.0, 0.0, 1.0)
        };
        let _ = s_std;

        // 提取底图 patch 并对其做大核平滑获取无色边暖肤色比例。
        let mut ref_patch = vec![0.0f32; cw * ch * 3];
        for y in 0..ch {
            let src = ((ty0 + y) * bw + tx0) * 3;
            let dst = y * cw * 3;
            ref_patch[dst..dst + cw * 3].copy_from_slice(&out[src..src + cw * 3]);
        }
        let ref_smooth = image_ops::gaussian_blur(&ref_patch, cw, ch, 21, 7.0);

        for y in 0..ch {
            for x in 0..cw {
                let a = mask[y * cw + x] * blend;
                if a <= 1e-4 {
                    continue;
                }
                let p = (y * cw + x) * 3;
                let dst = ((ty0 + y) * bw + (tx0 + x)) * 3;
                let sl = orig_l[(y0 + y) * bw + (x0 + x)];
                let matched_l = ((sl - s_mean) * scale + r_mean + next_grain()).clamp(0.0, 255.0);
                // 保持平滑底图的暖色比例（消除眼睑蓝边与嘴唇橙边），仅替换亮度。
                let sr = ref_smooth[p];
                let sg = ref_smooth[p + 1];
                let sb = ref_smooth[p + 2];
                let s_gray = (0.114 * sr + 0.587 * sg + 0.299 * sb).max(1.0);
                let ratio = matched_l / s_gray;
                let nb = (sr * ratio).clamp(0.0, 255.0);
                let ng = (sg * ratio).clamp(0.0, 255.0);
                let nr = (sb * ratio).clamp(0.0, 255.0);
                out[dst] = nb * a + out[dst] * (1.0 - a);
                out[dst + 1] = ng * a + out[dst + 1] * (1.0 - a);
                out[dst + 2] = nr * a + out[dst + 2] * (1.0 - a);
            }
        }
    }

    out
}

/// 在已对齐的 512×512 正脸图（BGR f32 [0,255]）上，将完好一侧眼睛水平镜像并羽化融合到破损侧眼睛，
/// 作为送入 OSDFace / GFPGAN 前的结构草稿（零新增模型依赖）。
/// `src_is_left = true`: 用画面左侧完好眼镜像补右侧破损眼；`false`: 用右侧补左侧。
pub fn mirror_eye_fill_512(face_bgr: &mut [f32], src_is_left: bool) {
    const S: usize = 512;
    if face_bgr.len() < S * S * 3 {
        return;
    }
    // 对齐模板 FACE_TEMPLATE：覆盖眉毛、眼睛、脸颊与耳缘等高度对称区域（不含发型与嘴部）。
    let (y0, y1) = (160usize, 360usize);
    let (sx0, sx1) = if src_is_left { (96usize, 246usize) } else { (266usize, 416usize) };
    let (dx0, _dx1) = if src_is_left { (266usize, 416usize) } else { (96usize, 246usize) };
    let cw = sx1 - sx0;
    let ch = y1 - y0;

    // 1) 计算源/目标眼周平均亮度与标准差（排除高亮破损像素），做亮度与对比度对齐，避免修补眼过度锐利/突出。
    let (mut s_sum, mut s_sq, mut d_sum, mut d_sq, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize);
    for y in y0..y1 {
        for x in 0..cw {
            let sp = (y * S + (sx0 + x)) * 3;
            let dp = (y * S + (dx0 + (cw - 1 - x))) * 3;
            let sl = 0.114 * face_bgr[sp] + 0.587 * face_bgr[sp + 1] + 0.299 * face_bgr[sp + 2];
            let dl = 0.114 * face_bgr[dp] + 0.587 * face_bgr[dp + 1] + 0.299 * face_bgr[dp + 2];
            if dl <= 205.0 && sl <= 205.0 {
                s_sum += sl;
                s_sq += sl * sl;
                d_sum += dl;
                d_sq += dl * dl;
                cnt += 1;
            }
        }
    }
    let (s_mean, d_mean, c_scale) = if cnt >= 20 {
        let sm = s_sum / cnt as f32;
        let dm = d_sum / cnt as f32;
        let ss = (s_sq / cnt as f32 - sm * sm).max(1e-4).sqrt();
        let ds = (d_sq / cnt as f32 - dm * dm).max(1e-4).sqrt();
        // 只压低不放大（<= 1.0），防止修补眼比完好眼更锐利/突兀。
        (sm, dm, (ds / ss).clamp(0.65, 1.0))
    } else {
        (0.0, 0.0, 1.0)
    };

    // 2) 仅对破损像素（高亮低色度脱膜/白斑）做小区域镜像修补 + 软羽化，完好像素 100% 保留原图。
    let oval = make_oval_mask(ch, cw, 0.35);
    let orig = face_bgr.to_vec();
    let mut raw_dmg = vec![0.0f32; ch * cw];
    for dy in 0..ch {
        let y = y0 + dy;
        for dx in 0..cw {
            let dst_x = dx0 + dx;
            let dp = (y * S + dst_x) * 3;
            let (b, g, r) = (orig[dp], orig[dp + 1], orig[dp + 2]);
            let luma = 0.114 * b + 0.587 * g + 0.299 * r;
            let sat = r.max(g).max(b) - r.min(g).min(b);
            if luma > 205.0 && sat < 35.0 {
                raw_dmg[dy * cw + dx] = 1.0;
            }
        }
    }
    // 轻微膨胀 2px 覆盖破损边缘，再做柔和羽化避免硬边。
    let dmg_dil = image_ops::dilate_gray(&raw_dmg, cw, ch, 2);
    let dmg_soft = image_ops::gaussian_blur_gray(&dmg_dil, cw, ch, 7, 1.8);
    for dy in 0..ch {
        let y = y0 + dy;
        for dx in 0..cw {
            let a = (dmg_soft[dy * cw + dx] * oval[dy * cw + dx] * 0.75).clamp(0.0, 1.0);
            if a <= 1e-4 {
                continue;
            }
            let src_x = sx0 + (cw - 1 - dx);
            let dst_x = dx0 + dx;
            let sp = (y * S + src_x) * 3;
            let dp = (y * S + dst_x) * 3;
            for c in 0..3 {
                let sv = ((orig[sp + c] - s_mean) * c_scale + d_mean).clamp(0.0, 255.0);
                face_bgr[dp + c] = sv * a + orig[dp + c] * (1.0 - a);
            }
        }
    }
}

/// 通用自动检测：比较 512×512 正脸左右眼区域的高亮低色度破损占比（脱膜/白斑/划痕），
/// 仅当**单侧明显破损、另一侧完好**时自动执行 `mirror_eye_fill_512`，不误伤正常双眼。
/// 返回 `true` 表示已触发镜像补眼。
pub fn auto_mirror_eye_repair_512(face_bgr: &mut [f32]) -> bool {
    const S: usize = 512;
    if face_bgr.len() < S * S * 3 {
        return false;
    }
    let damage_frac = |x0: usize, x1: usize| -> f32 {
        let mut dmg = 0usize;
        let mut total = 0usize;
        for y in 160..360 {
            for x in x0..x1 {
                let p = (y * S + x) * 3;
                let (b, g, r) = (face_bgr[p], face_bgr[p + 1], face_bgr[p + 2]);
                let luma = 0.114 * b + 0.587 * g + 0.299 * r;
                let sat = r.max(g).max(b) - r.min(g).min(b);
                if luma > 205.0 && sat < 35.0 {
                    dmg += 1;
                }
                total += 1;
            }
        }
        if total == 0 { 0.0 } else { dmg as f32 / total as f32 }
    };

    let left_dmg = damage_frac(96, 246);
    let right_dmg = damage_frac(266, 416);
    if right_dmg > 0.08 && left_dmg < 0.03 && right_dmg > left_dmg * 2.5 {
        mirror_eye_fill_512(face_bgr, true);
        true
    } else if left_dmg > 0.08 && right_dmg < 0.03 && left_dmg > right_dmg * 2.5 {
        mirror_eye_fill_512(face_bgr, false);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_eye_fill_copies_mirrored_center() {
        const S: usize = 512;
        let mut img = vec![100.0f32; S * S * 3];
        // 在左侧完好眼中心 (192, 238) 放一个正常参考像素 150。
        let sp = (238 * S + 192) * 3;
        img[sp] = 150.0;
        img[sp + 1] = 150.0;
        img[sp + 2] = 150.0;
        // 在右侧镜像对应位置 (319, 238) 放一个破损高亮白斑 250。
        let dp = (238 * S + 319) * 3;
        img[dp] = 250.0;
        img[dp + 1] = 250.0;
        img[dp + 2] = 250.0;
        mirror_eye_fill_512(&mut img, true);
        // 破损白斑应被左侧完好像素拉回，而非保持 250。
        assert!(img[dp] < 200.0, "expected damaged pixel repaired, got {}", img[dp]);
        // 远离破损的完好像素必须保持 100 不动。
        let okp = (210 * S + 290) * 3;
        assert!((img[okp] - 100.0).abs() < 1e-3, "healthy pixel changed: {}", img[okp]);
    }

    #[test]
    fn oval_mask_has_opaque_core_and_zero_corners() {
        let m = make_oval_mask(100, 100, 0.3);
        assert_eq!(m[50 * 100 + 50], 1.0);
        assert_eq!(m[0], 0.0);
        assert_eq!(m[99 * 100 + 99], 0.0);
    }

    #[test]
    fn blend_bgr_respects_weight() {
        let a = vec![100.0, 100.0, 100.0];
        let b = vec![200.0, 200.0, 200.0];
        let out = blend_bgr(&a, &b, 0.6);
        assert!((out[0] - 140.0).abs() < 1e-4);
    }
}
