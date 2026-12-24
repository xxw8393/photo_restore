//! restore_core：跨平台人脸修复（C ABI）。
//!
//! 完整链路：RetinaFace 检测 → 仿射对齐 → 修复模型 → ParseNet 掩码 → 回贴。

pub mod align;
pub mod detection;
pub mod face_paste;
pub mod image_ops;
pub mod parse;
pub mod engine;

use std::os::raw::{c_char, c_int, c_uchar};
use std::slice;

/// 推理抽象（MNN 后端实现，见 engine 模块）。
pub trait Infer: Send {
    /// RetinaFace：输入 BGR f32（已减 mean），输出 loc[N*4] / conf[N*2] / ldm[N*10]（row-major）。
    fn retinaface(&mut self, input: &[f32], w: usize, h: usize)
        -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)>;
    /// GFPGAN：输入 RGB f32 [-1,1]（512×512），输出 RGB f32 [-1,1]。
    fn gfpgan(&mut self, input: &[f32]) -> Option<Vec<f32>>;

    /// RestoreFormer++：输入 RGB f32 [-1,1]（512×512），输出 RGB f32 [-1,1]。
    fn restoreformer(&mut self, input: &[f32]) -> Option<Vec<f32>>;

    /// ParseNet：输入 RGB f32 [-1,1]（512×512），输出 19 类 mask（u8，512×512）。
    fn parsenet(&mut self, input: &[f32]) -> Option<Vec<u8>>;

    /// OSDFace：输入 RGB f32 [-1,1]（512×512），输出 RGB f32 [-1,1]（单步扩散高质量档）。
    /// timestep 越小去噪越弱、细节保留越多（官方默认 399）。
    fn osdface(&mut self, input: &[f32], timestep: i32) -> Option<Vec<f32>>;

    /// DDColor：输入灰度 RGB f32 [0,1]（512×512 HWC），输出 ab 通道 NCHW（1×2×512×512）。
    fn ddcolor(&mut self, gray_rgb: &[f32]) -> Option<Vec<f32>>;

    /// SCUNet 降噪：输入 RGB f32 [0,1]（HWC），输出 RGB f32 [0,1]（HWC 同尺寸，256×256 tile）。
    fn scunet(&mut self, rgb01: &[f32], w: usize, h: usize) -> Option<Vec<f32>>;

    /// SAP 划痕检测：输入灰度 f32 [-1,1]（HWC 1ch），输出 sigmoid mask f32 [0,1]（HWC 1ch 同尺寸）。
    fn sap_scratch(&mut self, gray_neg11: &[f32], w: usize, h: usize) -> Option<Vec<f32>>;

    /// LaMa 填洞：输入 BGR f32 [0,1]（HWC 512×512）+ mask f32 [0,1]（1ch 512×512），
    /// 输出 BGR f32 [0,255]（HWC 512×512，已不需再乘 255）。
    fn lama(&mut self, bgr01: &[f32], mask: &[f32]) -> Option<Vec<f32>>;

    /// RealESRGAN 2x：输入 RGB f32 [0,1]（HWC），输出 RGB f32 [0,1]（HWC 2w×2h）。
    fn realesrgan(&mut self, rgb01: &[f32], w: usize, h: usize) -> Option<Vec<f32>>;

    /// MODNet 人像抠图：输入 RGB f32 [-1,1]（512×512 HWC），输出 alpha f32 [0,1]（512×512）。
    /// 注意：MODNet 训练数据为彩色人像，喂灰度图会输出全 0，须喂上色后的彩色图。
    fn modnet(&mut self, rgb_neg11: &[f32]) -> Option<Vec<f32>>;

    /// 按阶段懒加载模型组（默认空实现，无懒加载能力的后端忽略）。
    fn load(&mut self, _kind: crate::engine::ModelKind) {}

    /// 释放阶段模型组（默认空实现）。
    fn unload(&mut self, _kind: crate::engine::ModelKind) {}
}

const RETINA_MEAN: [f32; 3] = [104.0, 117.0, 123.0]; // BGR

/// 修复档：Auto 按退化程度分流，其余强制指定。
#[derive(Copy, Clone)]
pub enum EnhanceModel {
    Auto,
    RestoreFormer,
    Gfpgan,
    Osdface,
}

/// 完整增强链：输入 BGR f32 [0,255]，输出 BGR f32 [0,255]（2x 放大）。
pub fn enhance(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
) -> Vec<f32> {
    enhance_with(infer, input_bgr, w, h, EnhanceModel::Auto, 399, false)
}

/// DDColor 整图上色：输入 BGR f32 [0,255]（任意尺寸），输出 BGR f32 [0,255]（同尺寸）。
/// 返回 None 表示未加载 DDColor 模型。
pub fn colorize(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
    scratch_mask: Option<&[f32]>,
) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
    colorize_with_faces(infer, input_bgr, w, h, scratch_mask, None)
}

/// DDColor 整图上色 + 基于人脸框分块跑 MODNet 拼接人物 mask。
/// `face_boxes` 为当前图坐标系的 `[x1, y1, x2, y2]` 人脸框；为 `None` 或空时退回整图 MODNet。
pub fn colorize_with_faces(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
    scratch_mask: Option<&[f32]>,
    face_boxes: Option<&[[f32; 4]]>,
) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
    const S: usize = 512;
    // 灰度 → 512 → [0,1] → 灰度 RGB（DDColor 输入）。
    let gray = image_ops::bgr_to_gray(input_bgr, w, h);
    let gray_s = image_ops::resize_bilinear_1c(&gray, w, h, S, S);
    let gray_s01: Vec<f32> = gray_s.iter().map(|v| v / 255.0).collect();
    let gray_rgb = image_ops::gray_to_rgb(&gray_s01, S, S);
    // 推理 → ab NCHW (1,2,512,512)。
    let ab = infer.ddcolor(&gray_rgb)?;
    // ab 双线性回原尺寸。
    let mut a = image_ops::resize_bilinear_1c(&ab[0..S * S], S, S, w, h);
    let mut b = image_ops::resize_bilinear_1c(&ab[S * S..2 * S * S], S, S, w, h);
    // L* 精确计算（对齐 OpenCV BGR2Lab）。
    let mut l = image_ops::bgr_to_lab_l(input_bgr, w, h);
    // 人物 mask：先合成彩色 BGR，再走 MODNet（灰度图会输出全 0，必须喂彩色图）。
    let bgr_color = image_ops::lab_to_bgr(&l, &a, &b, w, h);
    let person_mask = match face_boxes {
        Some(boxes) if !boxes.is_empty() => modnet_tiled(infer, &bgr_color, w, h, boxes),
        _ => {
            let bgr_s = image_ops::resize_bilinear(&bgr_color, w, h, S, S);
            let mut rgb_neg11 = bgr_s;
            image_ops::swap_rb(&mut rgb_neg11);
            for v in rgb_neg11.iter_mut() {
                *v = (*v / 255.0 - 0.5) / 0.5;
            }
            infer
                .modnet(&rgb_neg11)
                .map(|alpha_s| image_ops::resize_bilinear_1c(&alpha_s, S, S, w, h))
        }
    };
    // 上色后处理：破损染色 + 划痕降亮 + 色偏校正（划痕修复放上色后，避免污染 DDColor 全局预测）。
    // 排除人脸框区域的 scratch_mask，防止划痕降亮在五官上产生平灰补丁。
    let filtered_scratch = match (scratch_mask, face_boxes) {
        (Some(mask), Some(boxes)) if !boxes.is_empty() => {
            let mut m = mask.to_vec();
            let wf = w as f32;
            let hf = h as f32;
            for b in boxes {
                let fw = b[2] - b[0];
                let fh = b[3] - b[1];
                let x0 = (b[0] - fw * 0.1).max(0.0).floor() as usize;
                let y0 = (b[1] - fh * 0.1).max(0.0).floor() as usize;
                let x1 = (b[2] + fw * 0.1).min(wf).ceil() as usize;
                let y1 = (b[3] + fh * 0.1).min(hf).ceil() as usize;
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        m[row + x] = 0.0;
                    }
                }
            }
            Some(m)
        }
        _ => None,
    };
    let effective_scratch = filtered_scratch.as_deref().or(scratch_mask);
    image_ops::colorize_refine(
        &mut l,
        &mut a,
        &mut b,
        w,
        h,
        effective_scratch,
        person_mask.as_deref(),
    );
    let out = image_ops::lab_to_bgr(&l, &a, &b, w, h);
    Some((out, person_mask))
}

/// 分块跑 MODNet：以 RetinaFace 脸框为锚点向身体方向扩展裁切，每块 resize 512 推理后按 max 拼回整图 mask。
fn modnet_tiled(
    infer: &mut dyn Infer,
    bgr_color: &[f32],
    w: usize,
    h: usize,
    face_boxes: &[[f32; 4]],
) -> Option<Vec<f32>> {
    const S: usize = 512;
    let wf = w as f32;
    let hf = h as f32;
    let mut mask = vec![0.0f32; w * h];
    let mut any_ok = false;

    for b in face_boxes {
        let fx1 = b[0].clamp(0.0, wf);
        let fy1 = b[1].clamp(0.0, hf);
        let fx2 = b[2].clamp(0.0, wf);
        let fy2 = b[3].clamp(0.0, hf);
        let fw = fx2 - fx1;
        let fh = fy2 - fy1;
        if fw < 4.0 || fh < 4.0 {
            continue;
        }
        // 脸框向身体/头发方向扩展为半身/全身 crop。
        let x0 = (fx1 - fw * 1.2).max(0.0).floor() as usize;
        let y0 = (fy1 - fh * 0.8).max(0.0).floor() as usize;
        let x1 = (fx2 + fw * 1.2).min(wf).ceil() as usize;
        let y1 = (fy2 + fh * 4.5).min(hf).ceil() as usize;
        let cw = x1.saturating_sub(x0);
        let ch = y1.saturating_sub(y0);
        if cw < 8 || ch < 8 {
            continue;
        }

        let mut crop = vec![0.0f32; cw * ch * 3];
        for y in 0..ch {
            let src_off = ((y0 + y) * w + x0) * 3;
            let dst_off = y * cw * 3;
            crop[dst_off..dst_off + cw * 3].copy_from_slice(&bgr_color[src_off..src_off + cw * 3]);
        }

        let mut rgb_neg11 = image_ops::resize_bilinear(&crop, cw, ch, S, S);
        image_ops::swap_rb(&mut rgb_neg11);
        for v in rgb_neg11.iter_mut() {
            *v = (*v / 255.0 - 0.5) / 0.5;
        }
        let Some(alpha_s) = infer.modnet(&rgb_neg11) else {
            continue;
        };
        let alpha = image_ops::resize_bilinear_1c(&alpha_s, S, S, cw, ch);
        any_ok = true;
        for y in 0..ch {
            let row = (y0 + y) * w + x0;
            for x in 0..cw {
                let v = alpha[y * cw + x];
                if v > mask[row + x] {
                    mask[row + x] = v;
                }
            }
        }
    }

    if any_ok {
        // 兜底保护：将 RetinaFace 检测到的所有人脸框（略微扩展）强制写入 person_mask=1.0，
        // 防止 MODNet 漏检的人脸被后续背景平滑误伤模糊。
        for b in face_boxes {
            let fw = b[2] - b[0];
            let fh = b[3] - b[1];
            let x0 = (b[0] - fw * 0.25).max(0.0).floor() as usize;
            let y0 = (b[1] - fh * 0.25).max(0.0).floor() as usize;
            let x1 = (b[2] + fw * 0.25).min(wf).ceil() as usize;
            let y1 = (b[3] + fh * 0.35).min(hf).ceil() as usize;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    mask[row + x] = 1.0;
                }
            }
        }
        Some(mask)
    } else {
        None
    }
}

/// SCUNet 降噪（霉斑/随机噪点）：输入 BGR f32 [0,255]，输出 BGR f32 [0,255]（同尺寸）。
pub fn denoise(infer: &mut dyn Infer, input_bgr: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
    let mut rgb01 = input_bgr.to_vec();
    image_ops::swap_rb(&mut rgb01); // BGR→RGB
    for v in rgb01.iter_mut() {
        *v /= 255.0;
    }
    let out = infer.scunet(&rgb01, w, h)?;
    let mut bgr = out;
    for v in bgr.iter_mut() {
        *v *= 255.0;
    }
    image_ops::swap_rb(&mut bgr); // RGB→BGR
    Some(bgr)
}

/// SAP 划痕检测：输入 BGR f32 [0,255]，输出 mask 概率 f32 [0,1]（原尺寸，1ch，已 sigmoid）。
pub fn scratch_prob(infer: &mut dyn Infer, input_bgr: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
    let gray = image_ops::bgr_to_gray(input_bgr, w, h);
    // 固定 256×256：SAP UNet 下采样 4 次要求 16 倍数，256 最稳（与 Python 验证一致）。
    const S: usize = 256;
    let gray_s = image_ops::resize_bilinear_1c(&gray, w, h, S, S);
    // [0,255] → [-1,1]（Normalize([0.5],[0.5])）。
    let neg11: Vec<f32> = gray_s.iter().map(|v| (v / 255.0 - 0.5) / 0.5).collect();
    let mask_s = infer.sap_scratch(&neg11, S, S)?;
    Some(image_ops::resize_bilinear_1c(&mask_s, S, S, w, h))
}

/// LaMa 填洞：输入 BGR f32 [0,255] + mask f32 [0,1]（1ch，原尺寸），输出 BGR f32 [0,255]（同尺寸）。
pub fn inpaint(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    mask: &[f32],
    w: usize,
    h: usize,
) -> Option<Vec<f32>> {
    const S: usize = 512;
    let bgr512 = image_ops::resize_bilinear(input_bgr, w, h, S, S);
    let mut mask512 = image_ops::resize_bilinear_1c(mask, w, h, S, S);
    // LaMa 要求严格二值化 mask {0.0, 1.0}。
    for v in mask512.iter_mut() {
        *v = if *v >= 0.5 { 1.0 } else { 0.0 };
    }
    let bgr01: Vec<f32> = bgr512.iter().map(|v| v / 255.0).collect();
    let out512 = infer.lama(&bgr01, &mask512)?; // 输出 BGR [0,255]（512×512）
    let out_full = image_ops::resize_bilinear(&out512, S, S, w, h);
    // 仅合成 mask 区域，非 mask 像素严格保留原图（防止整图被二次重采样或污染）。
    let mut blended = input_bgr.to_vec();
    for i in 0..(w * h) {
        let a = mask[i].clamp(0.0, 1.0);
        if a > 0.0 {
            let p = i * 3;
            blended[p] = out_full[p] * a + input_bgr[p] * (1.0 - a);
            blended[p + 1] = out_full[p + 1] * a + input_bgr[p + 1] * (1.0 - a);
            blended[p + 2] = out_full[p + 2] * a + input_bgr[p + 2] * (1.0 - a);
        }
    }
    Some(blended)
}

/// RealESRGAN 2x 放大：输入 BGR f32 [0,255]，输出 BGR f32 [0,255]（2w×2h）。
pub fn upscale_realesrgan(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
) -> Option<Vec<f32>> {
    let mut rgb01 = input_bgr.to_vec();
    image_ops::swap_rb(&mut rgb01);
    for v in rgb01.iter_mut() {
        *v /= 255.0;
    }
    let out = infer.realesrgan(&rgb01, w, h)?;
    let mut bgr = out;
    for v in bgr.iter_mut() {
        *v *= 255.0;
    }
    image_ops::swap_rb(&mut bgr);
    Some(bgr)
}

/// 划痕/折痕完整流程：SAP 检测 → 阈值 0.4 → 膨胀 → 熔断（>15%）→ LaMa 填洞。
pub fn inpaint_scratch(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
) -> Option<Vec<f32>> {
    let prob = scratch_prob(infer, input_bgr, w, h)?;
    let mut mask: Vec<f32> = prob.iter().map(|v| if *v >= 0.4 { 1.0 } else { 0.0 }).collect();
    mask = image_ops::dilate_gray(&mask, w, h, 2);
    let frac = mask.iter().filter(|v| **v > 0.5).count() as f32 / (w * h) as f32;
    if frac > 0.50 {
        return Some(input_bgr.to_vec()); // 熔断：mask 超过半图时放弃填洞。
    }
    inpaint(infer, input_bgr, &mask, w, h)
}

/// 2x 放大：use_rr 时优先 RealESRGAN（失败回退 lanczos4），否则直接 lanczos4。
fn up2x(infer: &mut dyn Infer, src: &[f32], w: usize, h: usize, use_rr: bool) -> Vec<f32> {
    if use_rr {
        if let Some(o) = upscale_realesrgan(infer, src, w, h) {
            return o;
        }
    }
    image_ops::resize_lanczos4(src, w, h, w * 2, h * 2)
}

/// 完整增强链（指定修复档）。
pub fn enhance_with(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
    model: EnhanceModel,
    timestep: i32,
    use_realesrgan: bool,
) -> Vec<f32> {
    enhance_with_boxes(infer, input_bgr, w, h, model, timestep, use_realesrgan).0
}

/// 完整增强链（指定修复档），同时返回 2× 坐标系下的 RetinaFace 人脸框 `[x1, y1, x2, y2]`。
pub fn enhance_with_boxes(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
    model: EnhanceModel,
    timestep: i32,
    use_realesrgan: bool,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    let wf = w as f32;
    let hf = h as f32;

    // 退化判断：全图噪声估计（中值滤波残差 std），重噪走 GFPGAN、轻退化走 RestoreFormer++。
    let gray = image_ops::bgr_to_gray(input_bgr, w, h);
    let noise_level = image_ops::noise_estimate_gray(&gray, w, h);
    let use_gfpgan = noise_level >= 6.5;

    // 1. 检测。
    let mut det_input = input_bgr.to_vec();
    for px in det_input.chunks_exact_mut(3) {
        px[0] -= RETINA_MEAN[0];
        px[1] -= RETINA_MEAN[1];
        px[2] -= RETINA_MEAN[2];
    }
    let Some((loc, conf, ldm)) = infer.retinaface(&det_input, w, h) else {
        return (up2x(infer, input_bgr, w, h, use_realesrgan), Vec::new());
    };

    let priors = detection::prior_box(h, w);
    let boxes = detection::decode(&loc, &priors);
    let landmarks = detection::decode_landm(&ldm, &priors);
    let scores: Vec<f32> = conf.chunks_exact(2).map(|c| c[1]).collect();

    // 过滤 + 排序 + NMS。
    let mut cand: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] > 0.97).collect();
    cand.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let cand_boxes: Vec<[f32; 4]> = cand.iter().map(|&i| boxes[i]).collect();
    let cand_scores: Vec<f32> = cand.iter().map(|&i| scores[i]).collect();
    let keep = detection::nms(&cand_boxes, &cand_scores, 0.4);

    // 提取人脸 5 点 landmark（原图坐标），eye_dist >= 5 保留；同步记录 2× 坐标系脸框供 MODNet 分块。
    let mut faces: Vec<[[f32; 2]; 5]> = Vec::new();
    let mut face_boxes_2x: Vec<[f32; 4]> = Vec::new();
    for &ki in &keep {
        let i = cand[ki];
        let mut lm5 = [[0.0f32; 2]; 5];
        for j in 0..5 {
            lm5[j][0] = landmarks[i][j * 2] * wf;
            lm5[j][1] = landmarks[i][j * 2 + 1] * hf;
        }
        let edx = lm5[0][0] - lm5[1][0];
        let edy = lm5[0][1] - lm5[1][1];
        if (edx * edx + edy * edy).sqrt() >= 5.0 {
            faces.push(lm5);
            let b = boxes[i];
            face_boxes_2x.push([
                b[0] * wf * 2.0,
                b[1] * hf * 2.0,
                b[2] * wf * 2.0,
                b[3] * hf * 2.0,
            ]);
        }
    }
    if faces.is_empty() {
        return (up2x(infer, input_bgr, w, h, use_realesrgan), Vec::new());
    }

    // 2. 背景上采样（多脸共享）。
    let w_up = w * 2;
    let h_up = h * 2;
    let mut result = up2x(infer, input_bgr, w, h, use_realesrgan);

    // 3-5. 逐脸：对齐 → 修复 → 掩码 → 融合。
    for lm5 in &faces {
        let affine = align::estimate_similarity(lm5, &align::FACE_TEMPLATE);
        let mut cropped =
            image_ops::warp_affine(input_bgr, w, h, affine, 512, 512, [135.0, 133.0, 132.0], false);
        // 通用单侧破损眼自动镜像补全（仅当一侧明显破损、另一侧完好时触发，不误伤正常双眼）。
        face_paste::auto_mirror_eye_repair_512(&mut cropped);

        // 修复档选择。
        let mut face_in = cropped;
        image_ops::swap_rb(&mut face_in); // BGR→RGB
        image_ops::normalize_255_to_neg11(&mut face_in);
        let restored_opt = match model {
            EnhanceModel::Osdface => infer.osdface(&face_in, timestep),
            EnhanceModel::Gfpgan => infer.gfpgan(&face_in),
            EnhanceModel::RestoreFormer => infer.restoreformer(&face_in),
            EnhanceModel::Auto => {
                if use_gfpgan {
                    infer.gfpgan(&face_in)
                } else {
                    infer.restoreformer(&face_in)
                }
            }
        };
        let Some(mut restored) = restored_opt else {
            continue;
        };
        image_ops::denormalize_neg11_to_255(&mut restored);
        image_ops::swap_rb(&mut restored); // RGB→BGR
        // round 对齐 tensor2img 的 uint8 定点（ParseNet 输入与 paste 均用定点值）。
        for v in restored.iter_mut() {
            *v = v.round();
        }

        // ParseNet（输入修复后 BGR）。
        let mut parse_in = restored.clone();
        image_ops::swap_rb(&mut parse_in);
        image_ops::normalize_255_to_neg11(&mut parse_in);
        let Some(mask19) = infer.parsenet(&parse_in) else {
            continue;
        };

        // 回贴。
        let inv = parse::inv_for_paste(affine, 2.0);
        let inv_restored = image_ops::warp_affine(&restored, 512, 512, inv, w_up, h_up, [0.0, 0.0, 0.0], false);
        let mask = parse::mask_for_paste(&mask19, inv, w_up, h_up);
        for i in 0..w_up * h_up {
            let m = mask[i];
            for c in 0..3 {
                let inv_v = inv_restored[i * 3 + c] as f64;
                let up_v = result[i * 3 + c] as f64;
                result[i * 3 + c] = (m * inv_v + (1.0 - m) * up_v) as f32;
            }
        }
    }
    // 对齐 paste_faces_to_input_image 末尾的 astype(uint8)（clamp 到 [0,255]）。
    for v in result.iter_mut() {
        *v = v.clamp(0.0, 255.0);
    }
    (result, face_boxes_2x)
}

/// 完整管线选项。
pub struct RestoreOptions {
    /// ①霉斑/噪点（SCUNet）。
    pub denoise: bool,
    /// ①后额外高斯平滑 σ（0=不额外平滑，用于结构性颗粒压噪）。
    pub smooth_sigma: f32,
    /// ②划痕/折痕（SAP + LaMa）。
    pub scratch: bool,
    /// ④放大用 RealESRGAN（否则 lanczos4）。
    pub upscale_realesrgan: bool,
    /// ⑤修脸档与 timestep。
    pub model: EnhanceModel,
    pub timestep: i32,
    /// ⑥上色（DDColor）。
    pub colorize: bool,
    /// ⑦轻锐化（USM）。
    pub sharpen: bool,
}

/// 完整管线：①霉斑/噪点 → ②划痕/折痕 → ④放大+⑤修脸 → ⑥上色 → ⑦轻锐化。
/// 注意顺序硬约束：霉斑/划痕必须在放大前处理。
pub fn restore_pipeline(
    infer: &mut dyn Infer,
    input_bgr: &[f32],
    w: usize,
    h: usize,
    opts: &RestoreOptions,
) -> Vec<f32> {
    use crate::engine::ModelKind;
    let mut img = input_bgr.to_vec();
    let mut cw = w;
    let mut ch = h;

    if opts.denoise {
        infer.load(ModelKind::Denoise);
        if let Some(out) = denoise(infer, &img, cw, ch) {
            img = out;
        }
        infer.unload(ModelKind::Denoise);
    }
    if opts.smooth_sigma > 0.0 {
        let k = ((opts.smooth_sigma * 6.0).ceil() as usize) | 1;
        img = image_ops::gaussian_blur(&img, cw, ch, k.max(3), opts.smooth_sigma);
    }
    if opts.scratch {
        // 灰度域 SAP+LaMa 划痕/破损填洞（在修脸和上色之前先清理物理破损）。
        infer.load(ModelKind::Scratch);
        if let Some(out) = inpaint_scratch(infer, &img, cw, ch) {
            img = out;
        }
        infer.unload(ModelKind::Scratch);
    }
    infer.load(ModelKind::Face);
    if matches!(opts.model, EnhanceModel::Osdface) {
        infer.load(ModelKind::Osdface);
    }
    if opts.upscale_realesrgan {
        infer.load(ModelKind::Upscale);
    }
    let (out_img, face_boxes_2x) =
        enhance_with_boxes(infer, &img, cw, ch, opts.model, opts.timestep, opts.upscale_realesrgan);
    img = out_img;
    infer.unload(ModelKind::Face);
    if matches!(opts.model, EnhanceModel::Osdface) {
        infer.unload(ModelKind::Osdface);
    }
    if opts.upscale_realesrgan {
        infer.unload(ModelKind::Upscale);
    }
    cw *= 2;
    ch *= 2;
    let mut person_mask: Option<Vec<f32>> = None;
    if opts.colorize {
        infer.load(ModelKind::Colorize);
        // 划痕修复移到上色后：灰度域 LaMa 会污染 DDColor 全局预测（全脸偏色），
        // 这里只取 SAP mask，在 colorize 内部做「划痕降亮」，不引入 inpainting 伪影。
        let scratch_mask = if opts.scratch {
            infer.load(ModelKind::Scratch);
            scratch_prob(infer, &img, cw, ch)
        } else {
            None
        };
        if let Some((out, mask)) = colorize_with_faces(
            infer,
            &img,
            cw,
            ch,
            scratch_mask.as_deref(),
            Some(&face_boxes_2x),
        ) {
            img = out;
            person_mask = mask;
        }
        infer.unload(ModelKind::Colorize);
        if opts.scratch {
            infer.unload(ModelKind::Scratch);
        }
    }
    if opts.sharpen {
        img = image_ops::unsharp_mask(&img, cw, ch, 1.0, 0.5, 4.0, person_mask.as_deref());
    }
    img
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

pub struct restore_engine {
    infer: Box<dyn Infer>,
}

fn err_ret() -> c_int {
    -1
}

/// 创建引擎。model_dir 指向含 *.mnn 的目录。失败返回 NULL。
#[no_mangle]
pub extern "C" fn restore_engine_create(model_dir: *const c_char) -> *mut restore_engine {
    if model_dir.is_null() {
        return std::ptr::null_mut();
    }
    let dir = unsafe { std::ffi::CStr::from_ptr(model_dir) }.to_string_lossy().to_string();
    match engine::create(&dir) {
        Some(infer) => Box::into_raw(Box::new(restore_engine { infer })),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn restore_engine_destroy(engine: *mut restore_engine) {
    if !engine.is_null() {
        unsafe {
            drop(Box::from_raw(engine));
        }
    }
}

#[no_mangle]
pub extern "C" fn restore_engine_enhance(
    engine: *mut restore_engine,
    bgr: *const c_uchar,
    w: c_int,
    h: c_int,
    out_bgr: *mut *mut c_uchar,
    out_w: *mut c_int,
    out_h: *mut c_int,
) -> c_int {
    if engine.is_null() || bgr.is_null() || out_bgr.is_null() || out_w.is_null() || out_h.is_null()
        || w <= 0
        || h <= 0
    {
        return err_ret();
    }
    let eng = unsafe { &mut *engine };
    let (w, h) = (w as usize, h as usize);
    let input_u8 = unsafe { slice::from_raw_parts(bgr, w * h * 3) };
    let input_f32 = image_ops::to_f32(input_u8);
    let out_f32 = enhance(eng.infer.as_mut(), &input_f32, w, h);
    let out_u8 = image_ops::to_u8(&out_f32);
    let (w2, h2) = (w * 2, h * 2);
    let len = out_u8.len();
    // malloc/free 对称契约：跨 ABI 输出内存统一走 C 分配器，free 侧无需长度。
    let ptr = unsafe { libc::malloc(len) } as *mut c_uchar;
    if ptr.is_null() {
        return err_ret();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(out_u8.as_ptr(), ptr, len);
        *out_w = w2 as c_int;
        *out_h = h2 as c_int;
        *out_bgr = ptr;
    }
    0
}

#[no_mangle]
pub extern "C" fn restore_engine_colorize(
    engine: *mut restore_engine,
    bgr: *const c_uchar,
    w: c_int,
    h: c_int,
    out_bgr: *mut *mut c_uchar,
    out_w: *mut c_int,
    out_h: *mut c_int,
) -> c_int {
    if engine.is_null() || bgr.is_null() || out_bgr.is_null() || out_w.is_null() || out_h.is_null()
        || w <= 0
        || h <= 0
    {
        return err_ret();
    }
    let eng = unsafe { &mut *engine };
    let (w, h) = (w as usize, h as usize);
    let input_u8 = unsafe { slice::from_raw_parts(bgr, w * h * 3) };
    let input_f32 = image_ops::to_f32(input_u8);
    let Some((out_f32, _)) = colorize(eng.infer.as_mut(), &input_f32, w, h, None) else {
        return err_ret();
    };
    let out_u8 = image_ops::to_u8(&out_f32);
    let len = out_u8.len();
    let ptr = unsafe { libc::malloc(len) } as *mut c_uchar;
    if ptr.is_null() {
        return err_ret();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(out_u8.as_ptr(), ptr, len);
        *out_w = w as c_int;
        *out_h = h as c_int;
        *out_bgr = ptr;
    }
    0
}

#[no_mangle]
pub extern "C" fn restore_free(ptr: *mut std::ffi::c_void) {
    if !ptr.is_null() {
        unsafe { libc::free(ptr) };
    }
}

#[no_mangle]
pub extern "C" fn restore_version() -> *const c_char {
    static VERSION: &[u8] = b"0.1.0\0";
    VERSION.as_ptr() as *const c_char
}
