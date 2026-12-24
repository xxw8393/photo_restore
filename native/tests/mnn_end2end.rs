//! 端到端验证：MnnEngine 推理 ≡ Python PyTorch（GFPGAN/ParseNet）。

use restore_core::engine;
use restore_core::image_ops::{denormalize_neg11_to_255, normalize_255_to_neg11, swap_rb};

fn dump_dir() -> String {
    std::env::var("DUMP_DIR").unwrap_or_else(|_| "../backend/dump".to_string())
}

fn model_dir() -> String {
    std::env::var("MODEL_DIR").unwrap_or_else(|_| "../models".to_string())
}

fn read_f32(name: &str) -> Vec<f32> {
    let b = std::fs::read(format!("{}/{}", dump_dir(), name)).unwrap();
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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

/// GFPGAN：MNN 推理 ≡ PyTorch restored.bin（uint8 定点 + 浮点误差内）。
#[test]
fn gfpgan_mnn_matches_pytorch() {
    let cropped = read_f32("cropped.bin"); // BGR [0,255] 512x512
    let restored_ref = read_f32("restored.bin"); // BGR [0,255] uint8 定点

    let mut g_in = cropped.clone();
    swap_rb(&mut g_in); // BGR → RGB
    normalize_255_to_neg11(&mut g_in); // [0,255] → [-1,1]

    let mut eng = engine::create(&model_dir()).expect("加载模型失败");
    let g_out = eng.gfpgan(&g_in).expect("gfpgan 推理失败"); // RGB [-1,1]

    // 诊断 dump：预处理输入（CHW）与原始输出（HWC [-1,1]）。
    {
        let mut chw = g_in.clone();
        // HWC → CHW
        let mut g_in_chw = vec![0f32; chw.len()];
        for y in 0..512 {
            for x in 0..512 {
                for c in 0..3 {
                    g_in_chw[c * 512 * 512 + y * 512 + x] = chw[(y * 512 + x) * 3 + c];
                }
            }
        }
        std::fs::create_dir_all("/tmp/mnn_dump").unwrap();
        let dump = |name: &str, d: &[f32]| {
            let bytes: Vec<u8> = d.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(format!("/tmp/mnn_dump/{name}.bin"), bytes).unwrap();
        };
        dump("rust_g_in_chw", &g_in_chw);
        dump("rust_g_out_hwc", &g_out);
    }

    let mut restored_rs = g_out;
    denormalize_neg11_to_255(&mut restored_rs); // [-1,1] → [0,255]
    swap_rb(&mut restored_rs); // RGB → BGR

    let md = max_abs_diff(&restored_rs, &restored_ref);
    let mean = restored_rs
        .iter()
        .zip(restored_ref.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / restored_rs.len() as f32;
    println!("gfpgan_mnn: max_abs={md:.6} mean_abs={mean:.6}");
    // MNN vs PyTorch 引擎固有浮点差（[-1,1] 尺度 ~0.06 → [0,255] 尺度 ~7.8）+ uint8 round(±0.5)。
    assert!(md <= 10.0, "gfpgan MNN 与 PyTorch 差异过大: {md}");
    assert!(mean <= 0.5, "gfpgan MNN 整体偏差过大: {mean}");
}

/// ParseNet：MNN 推理 argmax ≡ PyTorch mask19.bin（uint8）。
#[test]
fn parsenet_mnn_matches_pytorch() {
    let restored = read_f32("restored.bin"); // BGR [0,255] uint8（ParseNet 输入是 restored）
    let mask19_ref = read_u8("mask19.bin"); // [512,512] uint8

    // ParseNet 输入：restored → resize(512) → BGR→RGB → [0,255]→[-1,1]。
    // 注：restored 已是 512x512，无需 resize。
    let mut p_in = restored.clone();
    swap_rb(&mut p_in);
    normalize_255_to_neg11(&mut p_in);

    let mut eng = engine::create(&model_dir()).expect("加载模型失败");
    let mask_rs = eng.parsenet(&p_in).expect("parsenet 推理失败"); // [512,512] u8

    // 对比 argmax 结果（mask19 是 argmax 的 class index）。
    let mut diff = 0usize;
    for (a, b) in mask_rs.iter().zip(mask19_ref.iter()) {
        if a != b {
            diff += 1;
        }
    }
    let total = mask19_ref.len();
    println!("parsenet_mnn: 不一致像素 {diff}/{total} ({:.2}%)", diff as f64 * 100.0 / total as f64);
    // 浮点边界处 argmax 可能翻转，允许少量像素差异（<1%）。
    assert!(diff * 100 <= total, "parsenet MNN 与 PyTorch 差异过大");
}

/// 完整 enhance() 链（MnnEngine 检测+修复+融合）≡ Python final_multiface.bin（修复所有脸）。
#[test]
fn enhance_mnn_end_to_end() {
    let w = 1297usize;
    let h = 1920usize;
    let input = read_f32("input.bin"); // BGR [h*w*3]
    let final_img = read_f32("final_multiface.bin"); // BGR [2h*2w*3] uint8 定点

    let mut eng = engine::create(&model_dir()).expect("加载模型失败");
    let final_rs = restore_core::enhance(&mut *eng, &input, w, h);

    let md = max_abs_diff(&final_rs, &final_img);
    let mean = final_rs
        .iter()
        .zip(final_img.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / final_rs.len() as f32;
    println!("enhance_mnn: max_abs={md:.6} mean_abs={mean:.6}");
    // MNN vs PyTorch 引擎差异（gfpgan 浮点差 ~0.06 + landmark 微差 + mask 边界 argmax 翻转）
    // 累积到 final 的 max_abs 约 13（实测 13.2），阈值 20 留余量。
    assert!(md <= 20.0, "enhance MNN 与 PyTorch 差异过大: {md}");
    assert!(mean <= 1.0, "enhance MNN 整体偏差过大: {mean}");
}
