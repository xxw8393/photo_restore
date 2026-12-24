//! 图像算子：精确复现 OpenCV 语义（cv2.resize / GaussianBlur / warpAffine）。
//!
//! 所有图像均以 `Vec<f32>` 存储，3 通道 interleaved（BGR 或 RGB，由调用方约定）。
//! 像素索引：`(y * w + x) * 3 + c`。

#[inline]
fn clamp_f(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// cv2.BORDER_REFLECT_101 一维索引反射（不含端点）。
#[inline]
fn reflect101(x: isize, n: usize) -> isize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut x = x;
    while x < 0 || x >= n {
        if x < 0 {
            x = -x;
        } else {
            x = 2 * n - 2 - x;
        }
    }
    x
}

/// cv2.resize INTER_LINEAR（align_corners=false），3 通道。
pub fn resize_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh * 3];
    let fx = sw as f32 / dw as f32;
    let fy = sh as f32 / dh as f32;
    let swi = sw as isize;
    let shi = sh as isize;
    for dy in 0..dh {
        let sy = (dy as f32 + 0.5) * fy - 0.5;
        let y0f = sy.floor();
        let wy = sy - y0f;
        let y0 = clamp_f(y0f, 0.0, shi as f32 - 1.0) as isize;
        let y1 = clamp_f(y0f + 1.0, 0.0, shi as f32 - 1.0) as isize;
        for dx in 0..dw {
            let sx = (dx as f32 + 0.5) * fx - 0.5;
            let x0f = sx.floor();
            let wx = sx - x0f;
            let x0 = clamp_f(x0f, 0.0, swi as f32 - 1.0) as isize;
            let x1 = clamp_f(x0f + 1.0, 0.0, swi as f32 - 1.0) as isize;
            for c in 0..3 {
                let p00 = src[(y0 as usize * sw + x0 as usize) * 3 + c];
                let p10 = src[(y0 as usize * sw + x1 as usize) * 3 + c];
                let p01 = src[(y1 as usize * sw + x0 as usize) * 3 + c];
                let p11 = src[(y1 as usize * sw + x1 as usize) * 3 + c];
                let top = p00 * (1.0 - wx) + p10 * wx;
                let bot = p01 * (1.0 - wx) + p11 * wx;
                dst[(dy * dw + dx) * 3 + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    dst
}

/// 单通道双线性缩放（灰度 / ab 通道用）。
pub fn resize_bilinear_1c(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh];
    let fx = sw as f32 / dw as f32;
    let fy = sh as f32 / dh as f32;
    let swi = sw as isize;
    let shi = sh as isize;
    for dy in 0..dh {
        let sy = (dy as f32 + 0.5) * fy - 0.5;
        let y0f = sy.floor();
        let wy = sy - y0f;
        let y0 = clamp_f(y0f, 0.0, shi as f32 - 1.0) as isize;
        let y1 = clamp_f(y0f + 1.0, 0.0, shi as f32 - 1.0) as isize;
        for dx in 0..dw {
            let sx = (dx as f32 + 0.5) * fx - 0.5;
            let x0f = sx.floor();
            let wx = sx - x0f;
            let x0 = clamp_f(x0f, 0.0, swi as f32 - 1.0) as isize;
            let x1 = clamp_f(x0f + 1.0, 0.0, swi as f32 - 1.0) as isize;
            let p00 = src[y0 as usize * sw + x0 as usize];
            let p10 = src[y0 as usize * sw + x1 as usize];
            let p01 = src[y1 as usize * sw + x0 as usize];
            let p11 = src[y1 as usize * sw + x1 as usize];
            let top = p00 * (1.0 - wx) + p10 * wx;
            let bot = p01 * (1.0 - wx) + p11 * wx;
            dst[dy * dw + dx] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

#[inline]
fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-6 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos4_weight(x: f32) -> f32 {
    if x.abs() >= 4.0 {
        0.0
    } else {
        sinc(x) * sinc(x / 4.0)
    }
}

/// cv2.resize INTER_LANCZOS4（8 点核，可分离），3 通道。
pub fn resize_lanczos4(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let fx = sw as f32 / dw as f32;
    let fy = sh as f32 / dh as f32;
    let swi = sw as isize;
    let shi = sh as isize;
    // 先横向，再纵向。
    let mut tmp = vec![0.0f32; dw * sh * 3];
    for y in 0..sh {
        for dx in 0..dw {
            let sx = (dx as f32 + 0.5) * fx - 0.5;
            let base = sx.floor() as isize;
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for i in -3..=4 {
                let xi_raw = base + i;
                let xi = xi_raw.clamp(0, swi - 1);
                let w = lanczos4_weight(sx - xi_raw as f32);
                for c in 0..3 {
                    acc[c] += w * src[(y * sw + xi as usize) * 3 + c];
                }
                wsum += w;
            }
            for c in 0..3 {
                tmp[(y * dw + dx) * 3 + c] = if wsum != 0.0 { acc[c] / wsum } else { 0.0 };
            }
        }
    }
    let mut dst = vec![0.0f32; dw * dh * 3];
    for dy in 0..dh {
        let sy = (dy as f32 + 0.5) * fy - 0.5;
        let base = sy.floor() as isize;
        for dx in 0..dw {
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for i in -3..=4 {
                let yi_raw = base + i;
                let yi = yi_raw.clamp(0, shi - 1);
                let w = lanczos4_weight(sy - yi_raw as f32);
                for c in 0..3 {
                    acc[c] += w * tmp[(yi as usize * dw + dx) * 3 + c];
                }
                wsum += w;
            }
            for c in 0..3 {
                dst[(dy * dw + dx) * 3 + c] = if wsum != 0.0 { acc[c] / wsum } else { 0.0 };
            }
        }
    }
    dst
}

/// cv2.GaussianBlur（可分离高斯，BORDER_REFLECT_101），3 通道。
pub fn gaussian_blur(src: &[f32], w: usize, h: usize, ksize: usize, sigma: f32) -> Vec<f32> {
    let half = (ksize / 2) as isize;
    let mut kernel = vec![0.0f32; ksize];
    let mut sum = 0.0f32;
    for i in 0..ksize {
        let x = i as f32 - half as f32;
        let v = (-(x * x) / (2.0 * sigma * sigma)).exp();
        kernel[i] = v;
        sum += v;
    }
    for v in kernel.iter_mut() {
        *v /= sum;
    }
    let mut tmp = vec![0.0f32; w * h * 3];
    // 横向。
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let xi = reflect101(x as isize + k as isize - half, w);
                    acc += kv * src[(y * w + xi as usize) * 3 + c];
                }
                tmp[(y * w + x) * 3 + c] = acc;
            }
        }
    }
    let mut dst = vec![0.0f32; w * h * 3];
    // 纵向。
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let yi = reflect101(y as isize + k as isize - half, h);
                    acc += kv * tmp[(yi as usize * w + x) * 3 + c];
                }
                dst[(y * w + x) * 3 + c] = acc;
            }
        }
    }
    dst
}

/// cv2.warpAffine：给定 dst→src 逆映射矩阵（[m00,m01,m02,m10,m11,m12]）。
/// 双线性插值，边界常量 border。cubic=true 时用 INTER_CUBIC（三次插值）。
pub fn warp_affine(
    src: &[f32],
    sw: usize,
    sh: usize,
    m: [f32; 6],
    dw: usize,
    dh: usize,
    border: [f32; 3],
    cubic: bool,
) -> Vec<f32> {
    // cv2.warpAffine 的 M 是 src→dst 正向映射，内部用 M^-1 反查 src。
    let m = crate::align::invert_affine(m);
    let mut dst = vec![0.0f32; dw * dh * 3];
    let swi = sw as isize;
    let shi = sh as isize;
    let sample = |x: isize, y: isize, c: usize| -> f32 {
        if x < 0 || y < 0 || x >= swi || y >= shi {
            border[c]
        } else {
            src[(y as usize * sw + x as usize) * 3 + c]
        }
    };
    for dy in 0..dh {
        for dx in 0..dw {
            let sx = m[0] * dx as f32 + m[1] * dy as f32 + m[2];
            let sy = m[3] * dx as f32 + m[4] * dy as f32 + m[5];
            let x0f = sx.floor();
            let y0f = sy.floor();
            let x0 = x0f as isize;
            let y0 = y0f as isize;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let wx = sx - x0f;
            let wy = sy - y0f;
            for c in 0..3 {
                let v = if cubic {
                    cubic_interp(src, sw, sh, x0, y0, wx, wy, c, border[c])
                } else {
                    let p00 = sample(x0, y0, c);
                    let p10 = sample(x1, y0, c);
                    let p01 = sample(x0, y1, c);
                    let p11 = sample(x1, y1, c);
                    let top = p00 * (1.0 - wx) + p10 * wx;
                    let bot = p01 * (1.0 - wx) + p11 * wx;
                    top * (1.0 - wy) + bot * wy
                };
                dst[(dy * dw + dx) * 3 + c] = v;
            }
        }
    }
    dst
}

#[inline]
fn cubic_interp(
    src: &[f32],
    sw: usize,
    sh: usize,
    x0: isize,
    y0: isize,
    wx: f32,
    wy: f32,
    c: usize,
    border: f32,
) -> f32 {
    // 双三次插值（cv2 INTER_CUBIC，a=-0.75）。
    let a = -0.75f32;
    let swi = sw as isize;
    let shi = sh as isize;
    let mut col = [0.0f32; 4];
    for (j, yj) in (y0 - 1..=y0 + 2).enumerate() {
        let mut acc = 0.0f32;
        for (i, xi) in (x0 - 1..=x0 + 2).enumerate() {
            let p = if xi < 0 || yj < 0 || xi >= swi || yj >= shi {
                border
            } else {
                src[(yj as usize * sw + xi as usize) * 3 + c]
            };
            let wx_ = cubic_kernel(wx + 1.0 - i as f32, a);
            acc += p * wx_;
        }
        col[j] = acc;
    }
    let mut acc = 0.0f32;
    for (j, &v) in col.iter().enumerate() {
        acc += v * cubic_kernel(wy + 1.0 - j as f32, a);
    }
    acc
}

#[inline]
fn cubic_kernel(x: f32, a: f32) -> f32 {
    let ax = x.abs();
    if ax <= 1.0 {
        (a + 2.0) * ax * ax * ax - (a + 3.0) * ax * ax + 1.0
    } else if ax < 2.0 {
        a * ax * ax * ax - 5.0 * a * ax * ax + 8.0 * a * ax - 4.0 * a
    } else {
        0.0
    }
}

/// BGR ↔ RGB 通道交换（3 通道 interleaved）。
pub fn swap_rb(img: &mut [f32]) {
    for px in img.chunks_exact_mut(3) {
        px.swap(0, 2);
    }
}

/// [0,255] f32 → [-1,1]（先 /255 → [0,1] → ×2-1）。
pub fn normalize_255_to_neg11(img: &mut [f32]) {
    for v in img.iter_mut() {
        *v = *v / 255.0 * 2.0 - 1.0;
    }
}

/// [-1,1] f32 → [0,255]（先 +1 /2 → [0,1] → ×255，再 clamp 对齐 tensor2img 的 clamp(0,1)）。
pub fn denormalize_neg11_to_255(img: &mut [f32]) {
    for v in img.iter_mut() {
        *v = ((*v + 1.0) / 2.0 * 255.0).clamp(0.0, 255.0);
    }
}

/// 单通道 GaussianBlur（用于 mask）。
pub fn gaussian_blur_gray(src: &[f32], w: usize, h: usize, ksize: usize, sigma: f32) -> Vec<f32> {
    let half = (ksize / 2) as isize;
    let mut kernel = vec![0.0f32; ksize];
    let mut sum = 0.0f32;
    for i in 0..ksize {
        let x = i as f32 - half as f32;
        let v = (-(x * x) / (2.0 * sigma * sigma)).exp();
        kernel[i] = v;
        sum += v;
    }
    for v in kernel.iter_mut() {
        *v /= sum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (k, &kv) in kernel.iter().enumerate() {
                let xi = reflect101(x as isize + k as isize - half, w);
                acc += kv * src[y * w + xi as usize];
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut dst = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (k, &kv) in kernel.iter().enumerate() {
                let yi = reflect101(y as isize + k as isize - half, h);
                acc += kv * tmp[yi as usize * w + x];
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// 单通道高斯模糊（f64，对齐 facexlib 内部 `np.zeros` 默认 float64 的 mask 流程）。
pub fn gaussian_blur_gray_f64(src: &[f64], w: usize, h: usize, ksize: usize, sigma: f64) -> Vec<f64> {
    let half = (ksize / 2) as isize;
    let mut kernel = vec![0.0f64; ksize];
    let mut sum = 0.0f64;
    for i in 0..ksize {
        let x = i as f64 - half as f64;
        let v = (-(x * x) / (2.0 * sigma * sigma)).exp();
        kernel[i] = v;
        sum += v;
    }
    for v in kernel.iter_mut() {
        *v /= sum;
    }
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f64;
            for (k, &kv) in kernel.iter().enumerate() {
                let xi = reflect101(x as isize + k as isize - half, w);
                acc += kv * src[y * w + xi as usize];
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut dst = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f64;
            for (k, &kv) in kernel.iter().enumerate() {
                let yi = reflect101(y as isize + k as isize - half, h);
                acc += kv * tmp[yi as usize * w + x];
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// 单通道 warpAffine（双线性插值，常量边界）。
/// cv2.warpAffine 对 flags=INTER_AREA(3) 会 fallback 到 INTER_LINEAR(1)，与 facexlib paste 一致。
pub fn warp_affine_gray(
    src: &[f32],
    sw: usize,
    sh: usize,
    m: [f32; 6],
    dw: usize,
    dh: usize,
    border: f32,
) -> Vec<f32> {
    let m = crate::align::invert_affine(m);
    let mut dst = vec![0.0f32; dw * dh];
    let swi = sw as isize;
    let shi = sh as isize;
    for dy in 0..dh {
        for dx in 0..dw {
            let sx = m[0] * dx as f32 + m[1] * dy as f32 + m[2];
            let sy = m[3] * dx as f32 + m[4] * dy as f32 + m[5];
            let x0f = sx.floor();
            let y0f = sy.floor();
            let x0 = x0f as isize;
            let y0 = y0f as isize;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let wx = sx - x0f;
            let wy = sy - y0f;
            // cv2.warpAffine 对 flags=INTER_AREA 会 fallback 到 INTER_LINEAR（双线性），
            // 与 facexlib paste 内部 mask 的 warp（flags=3）一致。
            let sample = |x: isize, y: isize| -> f32 {
                if x < 0 || y < 0 || x >= swi || y >= shi {
                    border
                } else {
                    src[y as usize * sw + x as usize]
                }
            };
            let p00 = sample(x0, y0);
            let p10 = sample(x1, y0);
            let p01 = sample(x0, y1);
            let p11 = sample(x1, y1);
            let top = p00 * (1.0 - wx) + p10 * wx;
            let bot = p01 * (1.0 - wx) + p11 * wx;
            dst[dy * dw + dx] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

/// 单通道 warpAffine（双线性，f64）。
pub fn warp_affine_gray_f64(
    src: &[f64],
    sw: usize,
    sh: usize,
    m: [f64; 6],
    dw: usize,
    dh: usize,
    border: f64,
) -> Vec<f64> {
    let m = crate::align::invert_affine_f64(m);
    let mut dst = vec![0.0f64; dw * dh];
    let swi = sw as isize;
    let shi = sh as isize;
    for dy in 0..dh {
        for dx in 0..dw {
            let sx = m[0] * dx as f64 + m[1] * dy as f64 + m[2];
            let sy = m[3] * dx as f64 + m[4] * dy as f64 + m[5];
            let x0f = sx.floor();
            let y0f = sy.floor();
            let x0 = x0f as isize;
            let y0 = y0f as isize;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let wx = sx - x0f;
            let wy = sy - y0f;
            let sample = |x: isize, y: isize| -> f64 {
                if x < 0 || y < 0 || x >= swi || y >= shi {
                    border
                } else {
                    src[y as usize * sw + x as usize]
                }
            };
            let p00 = sample(x0, y0);
            let p10 = sample(x1, y0);
            let p01 = sample(x0, y1);
            let p11 = sample(x1, y1);
            let top = p00 * (1.0 - wx) + p10 * wx;
            let bot = p01 * (1.0 - wx) + p11 * wx;
            dst[dy * dw + dx] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

/// f32 图像 → u8（clip 到 [0,255]，round）。
pub fn to_u8(img: &[f32]) -> Vec<u8> {
    img.iter()
        .map(|&v| clamp_f(v, 0.0, 255.0).round() as u8)
        .collect()
}

/// u8 图像 → f32。
pub fn to_f32(img: &[u8]) -> Vec<f32> {
    img.iter().map(|&v| v as f32).collect()
}

/// BGR f32 HWC → 灰度 f32（rec.601 亮度）。
pub fn bgr_to_gray(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; w * h];
    for i in 0..w * h {
        let b = src[i * 3];
        let g = src[i * 3 + 1];
        let r = src[i * 3 + 2];
        dst[i] = 0.114 * b + 0.587 * g + 0.299 * r;
    }
    dst
}

/// 5×5 中值滤波（单通道，边界 reflect101）。
pub fn median_blur_gray_5x5(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; w * h];
    let mut win = [0.0f32; 25];
    for y in 0..h {
        for x in 0..w {
            let mut k = 0;
            for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    let xi = reflect101(x as isize + dx, w) as usize;
                    let yi = reflect101(y as isize + dy, h) as usize;
                    win[k] = src[yi * w + xi];
                    k += 1;
                }
            }
            win.sort_by(|a, b| a.partial_cmp(b).unwrap());
            dst[y * w + x] = win[12];
        }
    }
    dst
}

/// 噪声估计：中值滤波残差的标准差（灰度输入）。
pub fn noise_estimate_gray(src: &[f32], w: usize, h: usize) -> f32 {
    let med = median_blur_gray_5x5(src, w, h);
    let mut s = 0.0f64;
    for i in 0..w * h {
        let d = (src[i] - med[i]) as f64;
        s += d * d;
    }
    ((s / (w * h) as f64).sqrt()) as f32
}

/// 灰度 [0,1] → 灰度 RGB（三通道复制，DDColor 上色输入）。
pub fn gray_to_rgb(gray: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; w * h * 3];
    for i in 0..w * h {
        let v = gray[i];
        dst[i * 3] = v;
        dst[i * 3 + 1] = v;
        dst[i * 3 + 2] = v;
    }
    dst
}

/// BGR [0,255] → CIE Lab L* 通道 [0,100]（对齐 OpenCV float32 `BGR2Lab`）。
pub fn bgr_to_lab_l(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; w * h];
    let lin = |c: f32| {
        let c = c / 255.0;
        if c > 0.04045 {
            ((c + 0.055) / 1.055).powf(2.4)
        } else {
            c / 12.92
        }
    };
    for i in 0..w * h {
        let b = lin(src[i * 3]);
        let g = lin(src[i * 3 + 1]);
        let r = lin(src[i * 3 + 2]);
        let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
        let d = 6.0f32 / 29.0;
        let f = if y > d * d * d {
            y.cbrt()
        } else {
            y / (3.0 * d * d) + 4.0 / 29.0
        };
        dst[i] = 116.0 * f - 16.0;
    }
    dst
}

/// CIE Lab(D65) → BGR [0,255]。
/// `l` ∈ [0,100]，`a`/`b` ∈ [-127,127]（与 OpenCV float32 `LAB2RGB` 一致）。
pub fn lab_to_bgr(l: &[f32], a: &[f32], b: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; w * h * 3];
    let f_inv = |t: f32| {
        let d = 6.0f32 / 29.0;
        if t > d {
            t * t * t
        } else {
            3.0 * d * d * (t - 4.0 / 29.0)
        }
    };
    let srgb = |c: f32| {
        if c > 0.0031308 {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        } else {
            12.92 * c
        }
    };
    for i in 0..w * h {
        let fy = (l[i] + 16.0) / 116.0;
        let fx = fy + a[i] / 500.0;
        let fz = fy - b[i] / 200.0;
        let x = 0.950456 * f_inv(fx);
        let y = f_inv(fy);
        let z = 1.088754 * f_inv(fz);
        let r_lin = 3.240479 * x - 1.53715 * y - 0.498535 * z;
        let g_lin = -0.969256 * x + 1.875991 * y + 0.041556 * z;
        let b_lin = 0.055648 * x - 0.204043 * y + 1.057311 * z;
        dst[i * 3] = clamp_f(srgb(b_lin), 0.0, 1.0) * 255.0;
        dst[i * 3 + 1] = clamp_f(srgb(g_lin), 0.0, 1.0) * 255.0;
        dst[i * 3 + 2] = clamp_f(srgb(r_lin), 0.0, 1.0) * 255.0;
    }
    dst
}

/// 灰度膨胀（3×3 max filter，重复 radius 次），用于划痕 mask 扩边。
pub fn dilate_gray(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w < 3 || h < 3 {
        return src.to_vec();
    }
    let mut cur = src.to_vec();
    for _ in 0..radius {
        let mut next = cur.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let mut mx = cur[y * w + x];
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let v = cur[((y as i32 + dy) as usize) * w + ((x as i32 + dx) as usize)];
                        if v > mx {
                            mx = v;
                        }
                    }
                }
                next[y * w + x] = mx;
            }
        }
        cur = next;
    }
    cur
}

/// USM 轻锐化（高斯半径 sigma、强度 amount、阈值 threshold，阈值内不动避免放大噪点）。
/// USM 锐化。`person_mask`（可选，f32 [0,1] 1ch）为锐化白名单：仅 mask>0.5 的像素锐化，
/// 背景保持原图（避免放大/上色后的背景噪点被锐化放大）。
pub fn unsharp_mask(src: &[f32], w: usize, h: usize, sigma: f32, amount: f32, threshold: f32, person_mask: Option<&[f32]>) -> Vec<f32> {
    let blur = gaussian_blur(src, w, h, 5, sigma);
    let mut dst = src.to_vec();
    for i in 0..w * h {
        if let Some(mask) = person_mask {
            if mask[i] <= 0.5 {
                continue;
            }
        }
        for c in 0..3 {
            let idx = i * 3 + c;
            let diff = src[idx] - blur[idx];
            if diff.abs() >= threshold {
                dst[idx] = (src[idx] + amount * diff).clamp(0.0, 255.0);
            }
        }
    }
    dst
}

/// BGR [0,255] → CIE Lab a*/b* 通道（对齐 OpenCV float32 `BGR2Lab`）。
/// 返回 (a, b)，各 ∈ [-127,127]。
pub fn bgr_to_lab_ab(src: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut da = vec![0.0f32; w * h];
    let mut db = vec![0.0f32; w * h];
    let lin = |c: f32| {
        let c = c / 255.0;
        if c > 0.04045 {
            ((c + 0.055) / 1.055).powf(2.4)
        } else {
            c / 12.92
        }
    };
    let d = 6.0f32 / 29.0;
    let f = |t: f32| {
        if t > d * d * d {
            t.cbrt()
        } else {
            t / (3.0 * d * d) + 4.0 / 29.0
        }
    };
    for i in 0..w * h {
        let b = lin(src[i * 3]);
        let g = lin(src[i * 3 + 1]);
        let r = lin(src[i * 3 + 2]);
        let x = 0.412453 * r + 0.357580 * g + 0.180423 * b;
        let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
        let z = 0.019334 * r + 0.119193 * g + 0.950227 * b;
        let fy = f(y);
        da[i] = 500.0 * (f(x / 0.950456) - fy);
        db[i] = 200.0 * (fy - f(z / 1.088754));
    }
    (da, db)
}

/// DDColor 上色后处理：破损染色 + 划痕降亮 + 色偏校正。
/// 就地修改 l/a/b（Lab）。`scratch_mask` 为划痕概率 f32 [0,1]（1ch，可选）。
/// `person_mask` 为人物区域 f32 [0,1]（1ch，可选）：破损染色只在人物区域内做，
/// 避免背景白墙/天空（高亮低色度）被误判为衣服破损。
pub fn colorize_refine(
    l: &mut [f32],
    a: &mut [f32],
    b: &mut [f32],
    w: usize,
    h: usize,
    scratch_mask: Option<&[f32]>,
    person_mask: Option<&[f32]>,
) {
    let n = w * h;
    // ① 破损染色：低色度(chroma<12)+高亮(L>75) 的像素，ab 用邻域非破损高斯加权均值填充。
    let mut weight = vec![1.0f32; n];
    let mut aw = vec![0.0f32; n];
    let mut bw = vec![0.0f32; n];
    for i in 0..n {
        let chroma = (a[i] * a[i] + b[i] * b[i]).sqrt();
        let in_person = person_mask.map_or(true, |m| m[i] > 0.5);
        if in_person && chroma < 12.0 && l[i] > 75.0 {
            weight[i] = 0.0;
        } else {
            aw[i] = a[i];
            bw[i] = b[i];
        }
    }
    let a_blur = gaussian_blur_gray(&aw, w, h, 41, 15.0);
    let b_blur = gaussian_blur_gray(&bw, w, h, 41, 15.0);
    let w_blur = gaussian_blur_gray(&weight, w, h, 41, 15.0);
    for i in 0..n {
        if weight[i] == 0.0 && w_blur[i] > 0.05 {
            a[i] = a_blur[i] / w_blur[i];
            b[i] = b_blur[i] / w_blur[i];
        }
    }
    // ② 划痕/背景平滑已撤回：MODNet 在重度破损老照片上易漏检（误模糊衣物与人脸），
    // 硬阈值 scratch_mask 降亮又易产生平灰补丁。暂保持原 L/a/b，待接入真正的语义级 Inpainting/去霉模型。
    let _ = scratch_mask;
    // ③ 色偏校正（对齐参照 target：DDColor 系统性偏红 a+12、背景偏黄 b+4.5、衣服/腿偏蓝 b-12）。
    // 按色度平滑门控：纯白/中性灰边缘（chroma≈0）不做反向偏移，避免产生青色边条。
    for y in 0..h {
        let yy = y as f32 / h as f32;
        let upper = 1.0 - ((yy - 0.26) / 0.06).clamp(0.0, 1.0);
        let lower = ((yy - 0.58) / 0.08).clamp(0.0, 1.0);
        for x in 0..w {
            let i = y * w + x;
            let chroma = (a[i] * a[i] + b[i] * b[i]).sqrt();
            let strength = ((chroma - 2.0) / 8.0).clamp(0.0, 1.0);
            a[i] -= 12.0 * strength;
            b[i] += (12.0 * lower - 4.5 * upper) * strength;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorize_refine_respects_person_mask() {
        // 16x16 图：左半为背景(mask=0, 高亮低色度)，右半为人物(mask=1)。
        // 人物区内放一个高亮低色度像素(damaged)，其余像素有明显色度(a=20, b=10)。
        let (w, h) = (16, 16);
        let n = w * h;
        let mut l_no_mask = vec![85.0f32; n];
        let mut a_no_mask = vec![0.0f32; n];
        let mut b_no_mask = vec![0.0f32; n];
        let mut mask = vec![0.0f32; n];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x >= w / 2 {
                    mask[i] = 1.0;
                    if !(x == 12 && y == 8) {
                        a_no_mask[i] = 20.0;
                        b_no_mask[i] = 10.0;
                    }
                }
            }
        }
        let mut l_masked = l_no_mask.clone();
        let mut a_masked = a_no_mask.clone();
        let mut b_masked = b_no_mask.clone();

        colorize_refine(&mut l_no_mask, &mut a_no_mask, &mut b_no_mask, w, h, None, None);
        colorize_refine(&mut l_masked, &mut a_masked, &mut b_masked, w, h, None, Some(&mask));

        // 背景像素(0, 8)：无 mask 会被邻域染色，有 mask 时既不触发破损染色也不受色偏反向偏移(chroma=0 -> a=0)。
        let bg = 8 * w;
        assert!(a_no_mask[bg] > 0.0, "unmasked bg should be over-tinted: {}", a_no_mask[bg]);
        assert!(a_masked[bg].abs() < 1e-4, "bg should stay neutral: {}", a_masked[bg]);
        // 人物区破损像素(12, 8)：有 mask 时应被邻域(a=20, b=10)填充，再经色偏校正仍明显偏正。
        let fg = 8 * w + 12;
        assert!(a_masked[fg] > -3.0, "person damaged pixel should be tinted: {}", a_masked[fg]);
    }
}
