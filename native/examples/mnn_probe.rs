//! 探针：验证动态 RetinaFace.mnn 支持任意尺寸推理。

use mnn_rs::{Interpreter, ScheduleConfig};

fn try_size(h: i32, w: i32) -> bool {
    let interp = Interpreter::from_file("../models/RetinaFace.mnn").unwrap();
    let mut session = interp.create_session(ScheduleConfig::cpu()).unwrap();
    let mut t = session.get_input(None).unwrap();
    interp.resize_tensor(&mut t, &[1, 3, h, w]);
    interp.resize_session(&mut session);
    let n = t.element_count() as usize;
    let zeros = vec![0.0f32; n];
    t.write(&zeros).unwrap();
    match session.run() {
        Ok(()) => {
            // 读三个输出 shape（raw 规避 mnn-rs bug）。
            for on in ["bbox", "conf", "landmarks"] {
                let c = std::ffi::CString::new(on).unwrap();
                let p = unsafe {
                    mnn_rs_sys::mnn_interpreter_get_session_output(
                        session.interpreter(),
                        session.inner(),
                        c.as_ptr(),
                    )
                };
                let dims = unsafe { mnn_rs_sys::mnn_tensor_get_dimensions(p) } as usize;
                let shape: Vec<i32> = (0..dims)
                    .map(|i| unsafe { mnn_rs_sys::mnn_tensor_get_dim(p, i as i32) })
                    .collect();
                print!("{on}={shape:?} ");
            }
            println!("");
            true
        }
        Err(e) => {
            println!("[{h}x{w}] FAIL: {e}");
            false
        }
    }
}

fn main() {
    for (h, w) in [
        (768, 1024),  // 转换默认
        (1920, 1297), // 原图（w=1297,h=1920）
        (1297, 1920), // 转置
        (640, 640),
    ] {
        print!("[{h}x{w}] ");
        try_size(h, w);
    }
}
