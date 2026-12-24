//! 回贴（paste）：parsing mask 处理 + 融合（use_parse=True 路径）。

use crate::align::invert_affine;
use crate::image_ops::{
    gaussian_blur_gray_f64, resize_lanczos4, warp_affine, warp_affine_gray_f64,
};

/// 19 类 parsing mask 的 colormap（facexlib MASK_COLORMAP）。
pub const MASK_COLORMAP: [f32; 19] = [
    0.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0,
    0.0, 255.0, 0.0, 0.0, 0.0,
];

/// 回贴用的逆仿射：invert(affine) × upscale，平移列再加 0.5*upscale。
pub fn inv_for_paste(affine: [f32; 6], upscale: f32) -> [f32; 6] {
    let mut inv = invert_affine(affine);
    for v in inv.iter_mut() {
        *v *= upscale;
    }
    inv[2] += 0.5 * upscale;
    inv[5] += 0.5 * upscale;
    inv
}

/// 由 19 类 parsing mask 生成 warp 后的软掩码（[w_up*h_up] f64，0..1）。
/// 使用 f64 对齐 facexlib 内部 `np.zeros(out.shape)`（默认 float64）。
pub fn mask_for_paste(parse_mask19: &[u8], inv: [f32; 6], w_up: usize, h_up: usize) -> Vec<f64> {
    let mut mask = vec![0.0f64; 512 * 512];
    for (i, &c) in parse_mask19.iter().enumerate() {
        mask[i] = MASK_COLORMAP[(c as usize).min(18)] as f64;
    }
    let mask = gaussian_blur_gray_f64(&mask, 512, 512, 101, 11.0);
    let mut mask = gaussian_blur_gray_f64(&mask, 512, 512, 101, 11.0);
    for x in 0..512 {
        for y in 0..10 {
            mask[y * 512 + x] = 0.0;
            mask[(511 - y) * 512 + x] = 0.0;
        }
    }
    for y in 0..512 {
        for x in 0..10 {
            mask[y * 512 + x] = 0.0;
            mask[y * 512 + 511 - x] = 0.0;
        }
    }
    for v in mask.iter_mut() {
        *v /= 255.0;
    }
    let inv64: [f64; 6] = [
        inv[0] as f64,
        inv[1] as f64,
        inv[2] as f64,
        inv[3] as f64,
        inv[4] as f64,
        inv[5] as f64,
    ];
    warp_affine_gray_f64(&mask, 512, 512, inv64, w_up, h_up, 0.0)
}

/// 单脸完整回贴（背景自动 LANCZOS4 上采样）。
pub fn paste_face(
    input_bgr: &[f32],
    input_w: usize,
    input_h: usize,
    restored_face: &[f32],
    parse_mask19: &[u8],
    affine: [f32; 6],
    upscale: f32,
) -> Vec<f32> {
    let w_up = (input_w as f32 * upscale).round() as usize;
    let h_up = (input_h as f32 * upscale).round() as usize;
    // cv2.resize(uint8) → cvRound + saturate（clip 到 [0,255]）。
    let mut result = resize_lanczos4(input_bgr, input_w, input_h, w_up, h_up);
    for v in result.iter_mut() {
        *v = v.round().clamp(0.0, 255.0);
    }

    let inv = inv_for_paste(affine, upscale);
    // cv2.warpAffine(uint8) → cvRound + saturate。
    let mut inv_restored = warp_affine(restored_face, 512, 512, inv, w_up, h_up, [0.0, 0.0, 0.0], false);
    for v in inv_restored.iter_mut() {
        *v = v.round().clamp(0.0, 255.0);
    }
    let mask = mask_for_paste(parse_mask19, inv, w_up, h_up);

    for i in 0..w_up * h_up {
        let m = mask[i];
        for c in 0..3 {
            let inv_v = inv_restored[i * 3 + c] as f64;
            let up_v = result[i * 3 + c] as f64;
            // numpy astype(uint8)：f64 融合后 truncate + saturate。
            result[i * 3 + c] = (m * inv_v + (1.0 - m) * up_v).trunc().clamp(0.0, 255.0) as f32;
        }
    }
    result
}
