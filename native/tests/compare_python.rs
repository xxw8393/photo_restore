//! 对比 Rust 前后处理与 Python（facexlib/GFPGANer）中间输出。

use restore_core::align::{estimate_similarity, FACE_TEMPLATE};
use restore_core::image_ops::{
    gaussian_blur_gray, resize_lanczos4, warp_affine, warp_affine_gray,
};
use restore_core::parse::{mask_for_paste, paste_face, MASK_COLORMAP};

fn dump_dir() -> String {
    std::env::var("DUMP_DIR").unwrap_or_else(|_| "../backend/dump".to_string())
}

fn read_f32(name: &str) -> Vec<f32> {
    let b = std::fs::read(format!("{}/{}", dump_dir(), name)).unwrap();
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn read_f64(name: &str) -> Vec<f64> {
    let b = std::fs::read(format!("{}/{}", dump_dir(), name)).unwrap();
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}
fn read_u8(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/{}", dump_dir(), name)).unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
fn mean_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / a.len() as f32
}

fn report(name: &str, a: &[f32], b: &[f32]) {
    println!(
        "{name}: max_abs={:.6} mean_abs={:.6}",
        max_abs_diff(a, b),
        mean_abs_diff(a, b)
    );
}

#[test]
fn compare_full_pipeline() {
    let w = 1297usize;
    let h = 1920usize;

    let input = read_f32("input.bin"); // BGR [h*w*3]
    let landmark_f64 = read_f64("landmark.bin"); // [5,2]
    let affine_f64 = read_f64("affine.bin"); // [2,3]
    let cropped = read_f32("cropped.bin");
    let restored = read_f32("restored.bin");
    let mask19 = read_u8("mask19.bin");
    let mask_blur = read_f32("mask_blur.bin");
    let mask_cut = read_f32("mask_cut.bin");
    let mask_norm = read_f32("mask_norm.bin");
    let mask_warp = read_f32("mask_warp.bin");
    let inv_affine_f64 = read_f64("inv_affine.bin");
    let final_img = read_f32("final.bin");

    // 1. 仿射对齐。
    let mut lm5 = [[0.0f32; 2]; 5];
    for i in 0..5 {
        lm5[i][0] = landmark_f64[i * 2] as f32;
        lm5[i][1] = landmark_f64[i * 2 + 1] as f32;
    }
    let affine = estimate_similarity(&lm5, &FACE_TEMPLATE);
    let affine_f64_v: Vec<f32> = affine_f64.iter().map(|&v| v as f32).collect();
    report("affine", &affine, &affine_f64_v);

    // 2. warp 对齐裁剪。
    let cropped_rs =
        warp_affine(&input, w, h, affine, 512, 512, [135.0, 133.0, 132.0], false);
    report("cropped", &cropped_rs, &cropped);

    // 3. mask 处理（colormap → 高斯×2 → 去黑边 → /255 → warp 三次）。
    let mut mask = vec![0.0f32; 512 * 512];
    for (i, &c) in mask19.iter().enumerate() {
        mask[i] = MASK_COLORMAP[(c as usize).min(18)];
    }
    let mask = gaussian_blur_gray(&mask, 512, 512, 101, 11.0);
    let mut mask = gaussian_blur_gray(&mask, 512, 512, 101, 11.0);
    report("mask_blur", &mask, &mask_blur);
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
    report("mask_cut", &mask, &mask_cut);
    for v in mask.iter_mut() {
        *v /= 255.0;
    }
    report("mask_norm", &mask, &mask_norm);

    let inv = {
        let mut inv = [0.0f32; 6];
        for i in 0..6 {
            inv[i] = inv_affine_f64[i] as f32;
        }
        inv
    };
    let mask_warp_rs = warp_affine_gray(&mask, 512, 512, inv, w * 2, h * 2, 0.0);
    report("mask_warp", &mask_warp_rs, &mask_warp);

    // 用 Rust 的 inv_for_paste（内部 invert + ×2 + offset）验证与 Python inv_affine 一致。
    let inv_rs = restore_core::parse::inv_for_paste(affine, 2.0);
    report("inv_affine", &inv_rs, &inv);

    // 4. 背景上采样 + 脸回贴。
    let upsample = read_f32("upsample.bin");
    let inv_restored = read_f32("inv_restored.bin");
    let upsample_rs = resize_lanczos4(&input, w, h, w * 2, h * 2);
    report("upsample", &upsample_rs, &upsample);
    let inv_restored_rs = warp_affine(&restored, 512, 512, inv, w * 2, h * 2, [0.0, 0.0, 0.0], false);
    report("inv_restored", &inv_restored_rs, &inv_restored);
    let minv = restore_core::align::invert_affine(inv);
    println!("Rust Minv = {minv:?}");
    if let Some(i) = inv_restored_rs
        .iter()
        .zip(inv_restored.iter())
        .position(|(a, b)| (a - b).abs() > 100.0)
    {
        let px = i / 3;
        let x = px % (w * 2);
        let y = px / (w * 2);
        let c = i % 3;
        let sx = minv[0] * x as f32 + minv[1] * y as f32 + minv[2];
        let sy = minv[3] * x as f32 + minv[4] * y as f32 + minv[5];
        println!(
            "first big diff: i={i} dst=({x},{y},{c}) src=({sx:.2},{sy:.2}) rust={} py={}",
            inv_restored_rs[i], inv_restored[i]
        );
    }

    // 完整 paste（Rust 自算 inv，非直接用 Python inv）。
    let final_rs = paste_face(&input, w, h, &restored, &mask19, affine, 2.0);
    report("final", &final_rs, &final_img);

    // 用 Python affine（LMEDS）跑 paste，排除 affine 精度差异。
    let affine_py = [
        affine_f64[0] as f32,
        affine_f64[1] as f32,
        affine_f64[2] as f32,
        affine_f64[3] as f32,
        affine_f64[4] as f32,
        affine_f64[5] as f32,
    ];
    let final_py = paste_face(&input, w, h, &restored, &mask19, affine_py, 2.0);
    report("final(py_affine)", &final_py, &final_img);

    // mask_for_paste 路径（f64，对齐 helper 内部 float64 mask）。
    let m2 = mask_for_paste(&mask19, inv_rs, w * 2, h * 2);
    let m2_f32: Vec<f32> = m2.iter().map(|&v| v as f32).collect();
    report("mask_for_paste", &m2_f32, &mask_warp);

    assert!(max_abs_diff(&affine, &affine_f64_v) < 1.0, "affine 差异过大");
    assert!(max_abs_diff(&cropped_rs, &cropped) <= 1.5, "cropped 差异过大");
    assert!(max_abs_diff(&mask, &mask_norm) < 1e-3, "mask_norm 差异过大");
    // 阈值 2.5：helper 内部 upsample 走 cv2.resize(uint8)（8U 定点 LANCZOS4），
    // Rust 用 f32 浮点 LANCZOS4，round 边界有 ±1 固有差异（融合后 ≤2）。
    assert!(max_abs_diff(&final_rs, &final_img) <= 2.5, "final 差异过大");
}
