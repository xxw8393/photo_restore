//! MNN 推理引擎封装（基于 mnn-rs 预编译 MNN 3.6.1）。
//!
//! 注意：mnn-rs 的 `Session::get_input/get_output(Some(name))` 存在 use-after-free
//! bug（`CString` 在 match 块内被 drop，名字指针悬垂），故此处取命名 tensor 一律
//! 走 raw FFI（`mnn_rs_sys`），自行保证 CString 生命周期。

use mnn_rs::{Interpreter, ScheduleConfig, Session};
use mnn_rs_sys as sys;
use std::ffi::CString;

/// 已加载的 MNN 模型 + 一个 CPU session。
pub struct MnnModel {
    // Rust 按字段声明顺序（自上而下）drop：session 声明在前、interp 在后，
    // 使 drop 时 session 先 release（release_session 需要 interp 指针仍有效），再 destroy interp。
    session: Session,
    interp: Interpreter,
}

impl MnnModel {
    pub fn load(path: &str) -> Result<Self, String> {
        let interp = Interpreter::from_file(path).map_err(|e| e.to_string())?;
        let session = interp
            .create_session(ScheduleConfig::cpu())
            .map_err(|e| e.to_string())?;
        Ok(Self { interp, session })
    }

    pub fn input_names(&self) -> Vec<String> {
        self.interp.get_input_names(&self.session)
    }

    pub fn output_names(&self) -> Vec<String> {
        self.interp.get_output_names(&self.session)
    }

    /// 取命名输入 tensor 指针（raw FFI，规避 mnn-rs 的 use-after-free bug）。
    fn raw_input(&self, name: &str) -> *mut sys::MNNTensor {
        let c = CString::new(name).expect("tensor 名含 NUL");
        unsafe {
            sys::mnn_interpreter_get_session_input(
                self.session.interpreter(),
                self.session.inner(),
                c.as_ptr(),
            )
        }
    }

    fn raw_output(&self, name: &str) -> *mut sys::MNNTensor {
        let c = CString::new(name).expect("tensor 名含 NUL");
        unsafe {
            sys::mnn_interpreter_get_session_output(
                self.session.interpreter(),
                self.session.inner(),
                c.as_ptr(),
            )
        }
    }

    pub fn input_shape(&self, name: &str) -> Vec<i32> {
        shape_of(self.raw_input(name))
    }

    pub fn output_shape(&self, name: &str) -> Vec<i32> {
        shape_of(self.raw_output(name))
    }

    /// 写 f32 输入（NCHW，按元素数校验）。
    pub fn write_f32(&self, name: &str, data: &[f32]) -> Result<(), String> {
        let p = self.raw_input(name);
        if p.is_null() {
            return Err(format!("输入 '{name}' 不存在"));
        }
        let count = unsafe { sys::mnn_tensor_get_element_count(p) } as usize;
        if data.len() != count {
            return Err(format!("输入 '{name}' 长度 {} != {count}", data.len()));
        }
        let host = unsafe { sys::mnn_tensor_get_host_data(p) };
        if host.is_null() {
            return Err(format!("输入 '{name}' 无 host 数据"));
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host as *mut f32, count) };
        Ok(())
    }

    /// 写 i32 输入（如 UNet timestep）。
    pub fn write_i32(&self, name: &str, data: &[i32]) -> Result<(), String> {
        let p = self.raw_input(name);
        if p.is_null() {
            return Err(format!("输入 '{name}' 不存在"));
        }
        let count = unsafe { sys::mnn_tensor_get_element_count(p) } as usize;
        if data.len() != count {
            return Err(format!("输入 '{name}' 长度 {} != {count}", data.len()));
        }
        let host = unsafe { sys::mnn_tensor_get_host_data(p) };
        if host.is_null() {
            return Err(format!("输入 '{name}' 无 host 数据"));
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host as *mut i32, count) };
        Ok(())
    }

    /// 读 f32 输出（NCHW）。
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let p = self.raw_output(name);
        if p.is_null() {
            return Err(format!("输出 '{name}' 不存在"));
        }
        let count = unsafe { sys::mnn_tensor_get_element_count(p) } as usize;
        let host = unsafe { sys::mnn_tensor_get_host_data(p) };
        if host.is_null() {
            return Err(format!("输出 '{name}' 无 host 数据"));
        }
        let mut out = vec![0f32; count];
        unsafe { std::ptr::copy_nonoverlapping(host as *const f32, out.as_mut_ptr(), count) };
        Ok(out)
    }

    /// 调整输入 shape 并 resize session（用于动态 shape 模型）。
    pub fn resize_input(&mut self, name: &str, shape: &[i32]) {
        let p = self.raw_input(name);
        if p.is_null() {
            return;
        }
        unsafe {
            sys::mnn_interpreter_resize_tensor(
                self.session.interpreter(),
                p,
                shape.as_ptr(),
                shape.len() as i32,
            );
            sys::mnn_interpreter_resize_session(
                self.session.interpreter(),
                self.session.inner(),
            );
        }
    }

    pub fn run(&mut self) -> Result<(), String> {
        self.session.run().map_err(|e| e.to_string())
    }
}

fn shape_of(p: *mut sys::MNNTensor) -> Vec<i32> {
    if p.is_null() {
        return Vec::new();
    }
    let dims = unsafe { sys::mnn_tensor_get_dimensions(p) } as usize;
    (0..dims)
        .map(|i| unsafe { sys::mnn_tensor_get_dim(p, i as i32) })
        .collect()
}

/// HWC [h,w,3] → CHW [3,h,w]。
fn hwc_to_chw(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                out[c * h * w + y * w + x] = src[(y * w + x) * 3 + c];
            }
        }
    }
    out
}

/// CHW [3,h,w] → HWC [h,w,3]。
fn chw_to_hwc(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                out[(y * w + x) * 3 + c] = src[c * h * w + y * w + x];
            }
        }
    }
    out
}

/// MNN 后端：三个模型各持一个 session。
pub struct MnnEngine {
    model_dir: std::path::PathBuf,
    retinaface: Option<MnnModel>,
    gfpgan: Option<MnnModel>,
    restoreformer: Option<MnnModel>,
    parsenet: Option<MnnModel>,
    osdface: Option<Osdface>,
    ddcolor: Option<MnnModel>,
    scunet: Option<MnnModel>,
    sap: Option<MnnModel>,
    lama: Option<MnnModel>,
    realesrgan: Option<MnnModel>,
    modnet: Option<MnnModel>,
}

/// 流水线阶段对应的模型组（懒加载/释放的最小粒度）。
pub enum ModelKind {
    /// RetinaFace + GFPGAN + RestoreFormer++ + ParseNet（修脸阶段，不含 OSDFace）。
    Face,
    /// OSDFace 扩散模型套件（仅 `--model osdface` 时按需加载，UNet 1.6GB 内存开销极大）。
    Osdface,
    /// SCUNet（去噪阶段）。
    Denoise,
    /// SAP + LaMa（划痕/缺角修复阶段）。
    Scratch,
    /// DDColor + MODNet（上色阶段）。
    Colorize,
    /// RealESRGAN（2× 放大阶段）。
    Upscale,
}

impl MnnEngine {
    fn load_one(&self, name: &str) -> Option<MnnModel> {
        MnnModel::load(self.model_dir.join(name).to_str()?).ok()
    }

    /// 按阶段懒加载模型（幂等：已加载则跳过）。
    pub fn load(&mut self, kind: ModelKind) {
        match kind {
            ModelKind::Face => {
                if self.retinaface.is_none() {
                    self.retinaface = self.load_one("RetinaFace.mnn");
                }
                if self.gfpgan.is_none() {
                    self.gfpgan = self.load_one("GFPGANv1Clean.mnn");
                }
                if self.restoreformer.is_none() {
                    self.restoreformer = self.load_one("RestoreFormerPlusPlus.mnn");
                }
                if self.parsenet.is_none() {
                    self.parsenet = self.load_one("ParseNet.mnn");
                }
            }
            ModelKind::Osdface => {
                if self.osdface.is_none() {
                    self.osdface = Osdface::load(&self.model_dir);
                }
            }
            ModelKind::Denoise => {
                if self.scunet.is_none() {
                    self.scunet = self.load_one("scunet.mnn");
                }
            }
            ModelKind::Scratch => {
                if self.sap.is_none() {
                    self.sap = self.load_one("sap_scratch.mnn");
                }
                if self.lama.is_none() {
                    self.lama = self.load_one("lama.mnn");
                }
            }
            ModelKind::Colorize => {
                if self.ddcolor.is_none() {
                    self.ddcolor = self.load_one("DDColor.mnn");
                }
                if self.modnet.is_none() {
                    self.modnet = self.load_one("modnet.mnn");
                }
            }
            ModelKind::Upscale => {
                if self.realesrgan.is_none() {
                    self.realesrgan = self.load_one("realesr_x2.mnn");
                }
            }
        }
    }

    /// 释放阶段模型，归还内存（幂等）。
    pub fn unload(&mut self, kind: ModelKind) {
        match kind {
            ModelKind::Face => {
                self.retinaface = None;
                self.gfpgan = None;
                self.restoreformer = None;
                self.parsenet = None;
            }
            ModelKind::Osdface => {
                self.osdface = None;
            }
            ModelKind::Denoise => {
                self.scunet = None;
            }
            ModelKind::Scratch => {
                self.sap = None;
                self.lama = None;
            }
            ModelKind::Colorize => {
                self.ddcolor = None;
                self.modnet = None;
            }
            ModelKind::Upscale => {
                self.realesrgan = None;
            }
        }
    }
}

impl crate::Infer for MnnEngine {
    fn retinaface(
        &mut self,
        input: &[f32],
        w: usize,
        h: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        // HWC → CHW；原图尺寸直接作为输入（facexlib use_origin_size=True）。
        let chw = hwc_to_chw(input, h, w);
        let m = self.retinaface.as_mut()?;
        m.resize_input("input", &[1, 3, h as i32, w as i32]);
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        let loc = m.read_f32("bbox").ok()?;
        let conf = m.read_f32("conf").ok()?;
        let ldm = m.read_f32("landmarks").ok()?;
        Some((loc, conf, ldm))
    }

    fn gfpgan(&mut self, input: &[f32]) -> Option<Vec<f32>> {
        const S: usize = 512;
        let chw = hwc_to_chw(input, S, S);
        let m = self.gfpgan.as_mut()?;
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        let out = m.read_f32("output").ok()?;
        Some(chw_to_hwc(&out, S, S))
    }

    fn restoreformer(&mut self, input: &[f32]) -> Option<Vec<f32>> {
        const S: usize = 512;
        let chw = hwc_to_chw(input, S, S);
        let m = self.restoreformer.as_mut()?;
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        let out = m.read_f32("output").ok()?;
        Some(chw_to_hwc(&out, S, S))
    }

    fn parsenet(&mut self, input: &[f32]) -> Option<Vec<u8>> {
        const S: usize = 512;
        const C: usize = 19;
        let chw = hwc_to_chw(input, S, S);
        let m = self.parsenet.as_mut()?;
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        let out = m.read_f32("output").ok()?;
        // 输出 [1, 19, 512, 512]（CHW），argmax 到 channel 维 → HWC u8 mask。
        if out.len() < C * S * S {
            return None;
        }
        let mut mask = vec![0u8; S * S];
        for y in 0..S {
            for x in 0..S {
                let base = y * S + x;
                let mut best = 0usize;
                let mut best_v = f32::MIN;
                for ci in 0..C {
                    let v = out[ci * S * S + base];
                    if v > best_v {
                        best_v = v;
                        best = ci;
                    }
                }
                mask[base] = best as u8;
            }
        }
        Some(mask)
    }

    fn osdface(&mut self, input: &[f32], timestep: i32) -> Option<Vec<f32>> {
        const S: usize = 512;
        let osd = self.osdface.as_mut()?;
        // alpha 查表（SD2.1 DDPM scheduler）：t 越小去噪越弱、细节保留越多。
        let (sqrt_a, sqrt_1a) = match timestep {
            199 => (0.8690443349926753f32, 0.4947342153289367f32),
            249 => (0.8218467533493734f32, 0.5697086220245348f32),
            299 => (0.769534154586345f32, 0.6386056568220166f32),
            349 => (0.7128510346589169f32, 0.7013154799273374f32),
            399 => (0.6527527309464328f32, 0.7575710344528583f32),
            449 => (0.5903674194734484f32, 0.8071346294294784f32),
            499 => (0.5269434787328264f32, 0.8499003295804439f32),
            549 => (0.4637857144733815f32, 0.8859474087384731f32),
            599 => (0.40218453821901234f32, 0.9155586257676566f32),
            699 => (0.28831972883677326f32, 0.9575341946706079f32),
            _ => return None,
        };
        let chw = hwc_to_chw(input, S, S);

        // VRE_enc: lq -> z(1,512,16,16)
        osd.vre_enc.write_f32("lq", &chw).ok()?;
        osd.vre_enc.run().ok()?;
        let z = osd.vre_enc.read_f32("z").ok()?;

        // 码本量化 -> feat(1,77,512)
        let feat = osd.quantize(&z);
        osd.embed_change.write_f32("feat", &feat).ok()?;
        osd.embed_change.run().ok()?;
        let prompt = osd.embed_change.read_f32("prompt").ok()?;

        // VAE_enc: lq -> mean(1,4,64,64)，乘 0.18215 得 latent。
        osd.vae_enc.write_f32("lq", &chw).ok()?;
        osd.vae_enc.run().ok()?;
        let mean = osd.vae_enc.read_f32("latent").ok()?;
        let latent: Vec<f32> = mean.iter().map(|v| v * 0.18215).collect();

        // UNet: latent(timestep) -> noise_pred(1,4,64,64)
        osd.unet.write_f32("sample", &latent).ok()?;
        osd.unet.write_i32("timestep", &[timestep]).ok()?;
        osd.unet.write_f32("encoder_hidden_states", &prompt).ok()?;
        osd.unet.run().ok()?;
        let pred = osd.unet.read_f32("noise_pred").ok()?;
        if pred.len() != latent.len() {
            return None;
        }

        // x0 = (latent - sqrt(1-a_t) * pred) / sqrt(a_t)
        let mut x0 = vec![0f32; latent.len()];
        for i in 0..latent.len() {
            x0[i] = (latent[i] - sqrt_1a * pred[i]) / sqrt_a;
        }
        // VAE_dec 输入 x0 / 0.18215
        for v in x0.iter_mut() {
            *v /= 0.18215;
        }
        osd.vae_dec.write_f32("latent", &x0).ok()?;
        osd.vae_dec.run().ok()?;
        let img = osd.vae_dec.read_f32("img").ok()?;
        let img: Vec<f32> = img.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        Some(chw_to_hwc(&img, S, S))
    }

    fn ddcolor(&mut self, gray_rgb: &[f32]) -> Option<Vec<f32>> {
        const S: usize = 512;
        let m = self.ddcolor.as_mut()?;
        let chw = hwc_to_chw(gray_rgb, S, S);
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        // 输出 ab 通道 NCHW (1,2,512,512)。
        m.read_f32("output").ok()
    }

    fn scunet(&mut self, rgb01: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
        // 整图推理会 SIGSEGV，必须 256×256 tile 切块（pad 0，无 overlap）。
        const TS: usize = 256;
        let m = self.scunet.as_mut()?;
        let mut out = vec![0f32; w * h * 3];
        let mut cnt = vec![0f32; w * h];
        for y0 in (0..h).step_by(TS) {
            for x0 in (0..w).step_by(TS) {
                let y1 = (y0 + TS).min(h);
                let x1 = (x0 + TS).min(w);
                let mut patch = vec![0f32; TS * TS * 3];
                for y in y0..y1 {
                    for x in x0..x1 {
                        for c in 0..3 {
                            patch[((y - y0) * TS + (x - x0)) * 3 + c] =
                                rgb01[(y * w + x) * 3 + c];
                        }
                    }
                }
                let chw = hwc_to_chw(&patch, TS, TS);
                m.resize_input("image", &[1, 3, TS as i32, TS as i32]);
                m.write_f32("image", &chw).ok()?;
                m.run().ok()?;
                let res = m.read_f32("denoised").ok()?;
                for y in y0..y1 {
                    for x in x0..x1 {
                        for c in 0..3 {
                            out[(y * w + x) * 3 + c] +=
                                res[c * TS * TS + (y - y0) * TS + (x - x0)];
                        }
                        cnt[y * w + x] += 1.0;
                    }
                }
            }
        }
        for i in 0..w * h {
            if cnt[i] > 0.0 {
                for c in 0..3 {
                    out[i * 3 + c] /= cnt[i];
                }
            }
        }
        Some(out)
    }

    fn sap_scratch(&mut self, gray_neg11: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
        let m = self.sap.as_mut()?;
        m.resize_input("input", &[1, 1, h as i32, w as i32]);
        m.write_f32("input", gray_neg11).ok()?;
        m.run().ok()?;
        let logits = m.read_f32("output").ok()?;
        Some(logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect())
    }

    fn lama(&mut self, bgr01: &[f32], mask: &[f32]) -> Option<Vec<f32>> {
        const S: usize = 512;
        let m = self.lama.as_mut()?;
        let chw = hwc_to_chw(bgr01, S, S);
        m.write_f32("image", &chw).ok()?;
        m.write_f32("mask", mask).ok()?;
        m.run().ok()?;
        // 输出已是 [0,255]（BGR，NCHW），不乘 255，转 HWC。
        let out = m.read_f32("output").ok()?;
        Some(chw_to_hwc(&out, S, S))
    }

    fn realesrgan(&mut self, rgb01: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
        let m = self.realesrgan.as_mut()?;
        let chw = hwc_to_chw(rgb01, w, h);
        m.resize_input("input", &[1, 3, h as i32, w as i32]);
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        let out = m.read_f32("output").ok()?;
        Some(chw_to_hwc(&out, h * 2, w * 2))
    }

    fn modnet(&mut self, rgb_neg11: &[f32]) -> Option<Vec<f32>> {
        const S: usize = 512;
        let m = self.modnet.as_mut()?;
        let chw = hwc_to_chw(rgb_neg11, S, S);
        m.resize_input("input", &[1, 3, S as i32, S as i32]);
        m.write_f32("input", &chw).ok()?;
        m.run().ok()?;
        m.read_f32("output").ok()
    }

    fn load(&mut self, kind: ModelKind) {
        MnnEngine::load(self, kind);
    }

    fn unload(&mut self, kind: ModelKind) {
        MnnEngine::unload(self, kind);
    }
}

/// OSDFace 子模型（服务端高质量档）：VRE_enc + 码本量化 + EmbedChange + VAE + UNet。
/// 量化在 CPU 侧实现（inference_time：取距离最近的 77 个像素的码本向量，不去重）。
struct Osdface {
    vre_enc: MnnModel,
    embed_change: MnnModel,
    vae_enc: MnnModel,
    unet: MnnModel,
    vae_dec: MnnModel,
    embedding: Vec<f32>, // (1024, 512) 码本权重，行主序
    e_norm: Vec<f32>,    // (1024,) 每个码本的 |e|^2
}

impl Osdface {
    const N_E: usize = 1024;
    const E_DIM: usize = 512;
    const N_MIN: usize = 77;

    fn load(dir: &std::path::Path) -> Option<Self> {
        let vre_enc = MnnModel::load(dir.join("OSDFace_VRE_enc.mnn").to_str()?).ok()?;
        let embed_change = MnnModel::load(dir.join("OSDFace_EmbedChange.mnn").to_str()?).ok()?;
        let vae_enc = MnnModel::load(dir.join("OSDFace_VAE_enc.mnn").to_str()?).ok()?;
        let unet = MnnModel::load(dir.join("OSDFace_UNet.mnn").to_str()?).ok()?;
        let vae_dec = MnnModel::load(dir.join("OSDFace_VAE_dec.mnn").to_str()?).ok()?;
        let bytes = std::fs::read(dir.join("OSDFace_VRE_embedding.bin")).ok()?;
        if bytes.len() != Self::N_E * Self::E_DIM * 4 {
            return None;
        }
        let embedding: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut e_norm = vec![0f32; Self::N_E];
        for k in 0..Self::N_E {
            let mut s = 0f32;
            for c in 0..Self::E_DIM {
                let v = embedding[k * Self::E_DIM + c];
                s += v * v;
            }
            e_norm[k] = s;
        }
        Some(Self {
            vre_enc,
            embed_change,
            vae_enc,
            unet,
            vae_dec,
            embedding,
            e_norm,
        })
    }

    /// z(1,512,16,16) NCHW → feat(1,77,512)，等价 inference_time 的前向部分。
    fn quantize(&self, z: &[f32]) -> Vec<f32> {
        const H: usize = 16;
        const W: usize = 16;
        let n_pix = H * W;
        let mut min_indices = vec![0usize; n_pix];
        let mut min_values = vec![f32::MAX; n_pix];
        for p in 0..n_pix {
            let mut z_norm = 0f32;
            for c in 0..Self::E_DIM {
                let v = z[c * n_pix + p];
                z_norm += v * v;
            }
            let mut best_k = 0usize;
            let mut best_d = f32::MAX;
            for k in 0..Self::N_E {
                let mut dot = 0f32;
                for c in 0..Self::E_DIM {
                    dot += z[c * n_pix + p] * self.embedding[k * Self::E_DIM + c];
                }
                let d = z_norm + self.e_norm[k] - 2.0 * dot;
                if d < best_d {
                    best_d = d;
                    best_k = k;
                }
            }
            min_indices[p] = best_k;
            min_values[p] = best_d;
        }
        let mut order: Vec<usize> = (0..n_pix).collect();
        order.sort_by(|&a, &b| {
            min_values[a]
                .partial_cmp(&min_values[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut feat = vec![0f32; Self::N_MIN * Self::E_DIM];
        // 官方 inference 去重：按 min_values 升序取 min_indices，跳过重复码本，选前 N_MIN 个不同码本。
        let mut seen = vec![false; Self::N_E];
        let mut count = 0usize;
        for &p in &order {
            let code = min_indices[p];
            if seen[code] {
                continue;
            }
            seen[code] = true;
            feat[count * Self::E_DIM..(count + 1) * Self::E_DIM]
                .copy_from_slice(&self.embedding[code * Self::E_DIM..(code + 1) * Self::E_DIM]);
            count += 1;
            if count >= Self::N_MIN {
                break;
            }
        }
        feat
    }
}

/// 构造 MNN 后端。不再预加载任何模型：模型按流水线阶段懒加载（见 `load`/`unload`）。
/// 缺失的模型在对应阶段推理时降级（返回 None），不再导致启动失败。
pub fn create(model_dir: &str) -> Option<Box<dyn crate::Infer>> {
    let dir = std::path::Path::new(model_dir);
    if !dir.exists() {
        return None;
    }
    Some(Box::new(MnnEngine {
        model_dir: dir.to_path_buf(),
        retinaface: None,
        gfpgan: None,
        restoreformer: None,
        parsenet: None,
        osdface: None,
        ddcolor: None,
        scunet: None,
        sap: None,
        lama: None,
        realesrgan: None,
        modnet: None,
    }))
}
