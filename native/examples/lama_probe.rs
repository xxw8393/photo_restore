//! 探针：检查 lama.mnn 的输入/输出 shape 与数值范围（用纯灰图 + 中心白洞 mask）。

use restore_core::engine::MnnModel;

fn main() {
    let mut m = MnnModel::load("models/lama.mnn").expect("load lama.mnn failed");
    println!("inputs:  {:?}", m.input_names());
    println!("outputs: {:?}", m.output_names());
    for n in m.input_names() {
        println!("  in  {n}: shape={:?}", m.input_shape(&n));
    }
    for n in m.output_names() {
        println!("  out {n}: shape={:?}", m.output_shape(&n));
    }

    const S: usize = 512;
    let img = vec![0.5f32; 3 * S * S];
    let mut mask = vec![0.0f32; S * S];
    for y in 200..312 {
        for x in 200..312 {
            mask[y * S + x] = 1.0;
        }
    }
    m.write_f32("image", &img).expect("write image");
    m.write_f32("mask", &mask).expect("write mask");
    m.run().expect("run");
    let out = m.read_f32("output").expect("read output");

    let (mut min_v, mut max_v, mut sum_in, mut cnt_in, mut sum_out, mut cnt_out) =
        (f32::MAX, f32::MIN, 0.0f64, 0usize, 0.0f64, 0usize);
    for y in 0..S {
        for x in 0..S {
            let v = out[y * S + x];
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            if mask[y * S + x] > 0.5 {
                sum_in += v as f64;
                cnt_in += 1;
            } else {
                sum_out += v as f64;
                cnt_out += 1;
            }
        }
    }
    println!(
        "ch0 min={min_v:.3} max={max_v:.3} mean_in_mask={:.3} mean_out_mask={:.3}",
        sum_in / cnt_in as f64,
        sum_out / cnt_out as f64
    );
    let center_vals: Vec<f32> = (250..258).map(|x| out[256 * S + x]).collect();
    println!("center row sample: {center_vals:?}");
}
