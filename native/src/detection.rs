//! RetinaFace 检测后处理：PriorBox / decode / decode_landm / NMS。
//! 与 facexlib.retinaface 的 cfg 保持一致（resnet50）。

pub const MIN_SIZES: [[f32; 2]; 3] = [[16.0, 32.0], [64.0, 128.0], [256.0, 512.0]];
pub const STEPS: [f32; 3] = [8.0, 16.0, 32.0];
pub const VARIANCE: [f32; 2] = [0.1, 0.2];

/// 生成 priors（归一化坐标 [cx, cy, w, h]），顺序与 facexlib PriorBox.forward 一致。
pub fn prior_box(h: usize, w: usize) -> Vec<[f32; 4]> {
    let hf = h as f32;
    let wf = w as f32;
    let mut priors = Vec::new();
    for k in 0..3 {
        let fh = (hf / STEPS[k]).ceil() as usize;
        let fw = (wf / STEPS[k]).ceil() as usize;
        for i in 0..fh {
            for j in 0..fw {
                for &ms in &MIN_SIZES[k] {
                    let s_kx = ms / wf;
                    let s_ky = ms / hf;
                    let cx = (j as f32 + 0.5) * STEPS[k] / wf;
                    let cy = (i as f32 + 0.5) * STEPS[k] / hf;
                    priors.push([cx, cy, s_kx, s_ky]);
                }
            }
        }
    }
    priors
}

/// decode：loc [N*4] → boxes [N]（[x1,y1,x2,y2]，归一化）。
pub fn decode(loc: &[f32], priors: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let n = priors.len();
    let mut boxes = Vec::with_capacity(n);
    for i in 0..n {
        let (cx, cy, w, h) = (priors[i][0], priors[i][1], priors[i][2], priors[i][3]);
        let cx = cx + loc[i * 4] * VARIANCE[0] * w;
        let cy = cy + loc[i * 4 + 1] * VARIANCE[0] * h;
        let w = w * (loc[i * 4 + 2] * VARIANCE[1]).exp();
        let h = h * (loc[i * 4 + 3] * VARIANCE[1]).exp();
        boxes.push([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]);
    }
    boxes
}

/// decode_landm：ldm [N*10] → landmarks [N]（[5×2]，归一化）。
pub fn decode_landm(ldm: &[f32], priors: &[[f32; 4]]) -> Vec<[f32; 10]> {
    let n = priors.len();
    let mut landmarks = Vec::with_capacity(n);
    for i in 0..n {
        let (cx, cy, w, h) = (priors[i][0], priors[i][1], priors[i][2], priors[i][3]);
        let mut l = [0.0f32; 10];
        for j in 0..5 {
            l[j * 2] = cx + ldm[i * 10 + j * 2] * VARIANCE[0] * w;
            l[j * 2 + 1] = cy + ldm[i * 10 + j * 2 + 1] * VARIANCE[0] * h;
        }
        landmarks.push(l);
    }
    landmarks
}

#[inline]
fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    inter / (area_a + area_b - inter + 1e-12)
}

/// 标准 NMS（等价 torchvision.ops.nms）：按 score 降序（稳定），贪心抑制。
pub fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<usize> = Vec::new();
    for &i in &idx {
        let mut ok = true;
        for &j in &keep {
            if iou(&boxes[i], &boxes[j]) > iou_threshold {
                ok = false;
                break;
            }
        }
        if ok {
            keep.push(i);
        }
    }
    keep
}
