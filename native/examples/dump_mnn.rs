//! dump：用确定性输入推理三个 MNN 模型，输出输入/输出到 /tmp/mnn_dump，供 Python 对比。

use restore_core::engine;

fn dump(name: &str, data: &[f32]) {
    let path = format!("/tmp/mnn_dump/{name}.bin");
    let bytes: Vec<u8> = data
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).unwrap();
}

fn main() {
    std::fs::create_dir_all("/tmp/mnn_dump").unwrap();
    let model_dir = "../models";
    let engine = engine::create(model_dir).expect("加载模型失败");
    let mut eng = engine;

    // 确定性输入：sin ramp。
    let mut gen = |n: usize| -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.013).sin()).collect()
    };

    // GFPGAN：512x512。
    let g_in = gen(1 * 3 * 512 * 512);
    dump("gfpgan_in", &g_in);
    let g_out = eng.gfpgan(&g_in).expect("gfpgan 推理失败");
    dump("gfpgan_out", &g_out);

    // ParseNet：512x512。
    let p_in = gen(1 * 3 * 512 * 512);
    dump("parsenet_in", &p_in);
    let p_out = eng.parsenet(&p_in).expect("parsenet 推理失败");
    let p_out_f: Vec<f32> = p_out.iter().map(|&b| b as f32).collect();
    dump("parsenet_out_u8", &p_out_f);

    // RetinaFace：768x1024（默认尺寸，便于对比）。
    let r_in = gen(1 * 3 * 768 * 1024);
    dump("retina_in", &r_in);
    let (loc, conf, ldm) = eng
        .retinaface(&r_in, 1024, 768)
        .expect("retinaface 推理失败");
    dump("retina_loc", &loc);
    dump("retina_conf", &conf);
    dump("retina_ldm", &ldm);

    println!("done");
}
