//! 用本地 models/realesr_x2.mnn 对任意图片做 2x 超分（纯 Rust + MNN）。
//! 用法: cargo run --manifest-path native/Cargo.toml --example realesr_run -- <in> <out>

use restore_core::engine::ModelKind;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let (inp, out) = (&args[1], &args[2]);
    let rgb = image::open(inp).expect("open input").to_rgb8();
    let (w, h) = rgb.dimensions();
    let mut bgr = vec![0.0f32; (w as usize) * (h as usize) * 3];
    for (i, px) in rgb.pixels().enumerate() {
        bgr[i * 3] = px[2] as f32;
        bgr[i * 3 + 1] = px[1] as f32;
        bgr[i * 3 + 2] = px[0] as f32;
    }

    let mut eng = restore_core::engine::create("models").expect("create engine");
    eng.load(ModelKind::Upscale);
    println!("RealESRGAN 2x 超分中… {w}x{h} -> {}x{}", w * 2, h * 2);
    let up = restore_core::upscale_realesrgan(&mut *eng, &bgr, w as usize, h as usize)
        .expect("realesrgan failed");
    eng.unload(ModelKind::Upscale);

    let mut out_u8: Vec<u8> = up.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
    for px in out_u8.chunks_exact_mut(3) {
        px.swap(0, 2);
    }
    image::RgbImage::from_raw(w * 2, h * 2, out_u8)
        .expect("invalid output size")
        .save(out)
        .expect("save failed");
    println!("完成 → {out} ({}x{})", w * 2, h * 2);
}
