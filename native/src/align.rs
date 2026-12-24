//! 仿射对齐：相似变换估计（Umeyama，等价 cv2.estimateAffinePartial2D 最小二乘）
//! 与逆仿射（cv2.invertAffineTransform）。

/// FFHQ 512×512 标准 5 点 landmark 模板（facexlib face_template，crop_ratio=(1,1)）。
pub const FACE_TEMPLATE: [[f32; 2]; 5] = [
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
];

/// 2×2 SVD：A = U @ diag(s) @ V^T。返回 (U, s, V)。
fn svd2x2(a: f32, b: f32, c: f32, d: f32) -> ([[f32; 2]; 2], [f32; 2], [[f32; 2]; 2]) {
    // A^T A = [[e, f], [f, g]]
    let e = a * a + c * c;
    let f = a * b + c * d;
    let g = b * b + d * d;

    // 特征值（对称 2×2 闭式）。
    let tr = e + g;
    let det = e * g - f * f;
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let l1 = tr / 2.0 + disc;
    let l2 = (tr / 2.0 - disc).max(0.0);
    let s1 = l1.sqrt();
    let s2 = l2.sqrt();

    // 大特征值对应特征向量（V 第一列）。
    let (vx, vy) = if f.abs() > 1e-12 {
        let x = 1.0f32;
        let y = -(e - l1) / f;
        let n = (x * x + y * y).sqrt();
        (x / n, y / n)
    } else if e >= g {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    // 第二列（正交）。
    let (v2x, v2y) = (-vy, vx);

    // U 列 = A @ V 列 / 奇异值。
    let u1x = (a * vx + b * vy) / if s1 > 1e-12 { s1 } else { 1.0 };
    let u1y = (c * vx + d * vy) / if s1 > 1e-12 { s1 } else { 1.0 };
    let u2x = (a * v2x + b * v2y) / if s2 > 1e-12 { s2 } else { 1.0 };
    let u2y = (c * v2x + d * v2y) / if s2 > 1e-12 { s2 } else { 1.0 };

    ([[u1x, u2x], [u1y, u2y]], [s1, s2], [[vx, v2x], [vy, v2y]])
}

/// 相似变换估计（Umeyama）：dst ≈ s*R*src + t。
/// 输入各 5 个点（[[x,y];5]），返回 2×3 矩阵 [a,b,tx;c,d,ty]（行主序，与 cv2 一致）。
pub fn estimate_similarity(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> [f32; 6] {
    let n = 5.0f32;
    let mut mx = [0.0f32; 2];
    let mut my = [0.0f32; 2];
    for i in 0..5 {
        mx[0] += src[i][0];
        mx[1] += src[i][1];
        my[0] += dst[i][0];
        my[1] += dst[i][1];
    }
    mx[0] /= n;
    mx[1] /= n;
    my[0] /= n;
    my[1] /= n;

    // 协方差 X_c^T @ Y_c。
    let mut c00 = 0.0f32;
    let mut c01 = 0.0f32;
    let mut c10 = 0.0f32;
    let mut c11 = 0.0f32;
    let mut sxx = 0.0f32;
    for i in 0..5 {
        let x0 = src[i][0] - mx[0];
        let x1 = src[i][1] - mx[1];
        let y0 = dst[i][0] - my[0];
        let y1 = dst[i][1] - my[1];
        // X_c^T @ Y_c：行 i 是 [x0,x1]，列 j 是 [y0,y1]
        c00 += x0 * y0;
        c01 += x0 * y1;
        c10 += x1 * y0;
        c11 += x1 * y1;
        sxx += x0 * x0 + x1 * x1;
    }

    let (u, s, v) = svd2x2(c00, c01, c10, c11);
    // 反射修正：R = U @ diag(1, det(U)*det(V)) @ V^T
    let det_u = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let det_v = v[0][0] * v[1][1] - v[0][1] * v[1][0];
    let det = det_u * det_v;
    let sgn = if det >= 0.0 { 1.0 } else { -1.0 };
    // R = V @ diag(1,sgn) @ U^T（Kabsch：C = X^T Y → R = V U^T）
    let r00 = v[0][0] * u[0][0] + v[0][1] * sgn * u[0][1];
    let r01 = v[0][0] * u[1][0] + v[0][1] * sgn * u[1][1];
    let r10 = v[1][0] * u[0][0] + v[1][1] * sgn * u[0][1];
    let r11 = v[1][0] * u[1][0] + v[1][1] * sgn * u[1][1];

    // 缩放 s = trace(diag(s) @ diag(1,sgn)) / Sxx = (s1 + sgn*s2) / Sxx
    let scale = if sxx > 1e-12 { (s[0] + sgn * s[1]) / sxx } else { 1.0 };

    let a = scale * r00;
    let b = scale * r01;
    let c = scale * r10;
    let d = scale * r11;
    let tx = my[0] - (a * mx[0] + b * mx[1]);
    let ty = my[1] - (c * mx[0] + d * mx[1]);

    [a, b, tx, c, d, ty]
}

/// 逆仿射（cv2.invertAffineTransform）：2×3 矩阵求逆。
pub fn invert_affine(m: [f32; 6]) -> [f32; 6] {
    let (a, b, tx) = (m[0], m[1], m[2]);
    let (c, d, ty) = (m[3], m[4], m[5]);
    let det = a * d - b * c;
    let inv_det = 1.0 / det;
    [
        d * inv_det,
        -b * inv_det,
        (b * ty - d * tx) * inv_det,
        -c * inv_det,
        a * inv_det,
        (c * tx - a * ty) * inv_det,
    ]
}

pub fn invert_affine_f64(m: [f64; 6]) -> [f64; 6] {
    let (a, b, tx) = (m[0], m[1], m[2]);
    let (c, d, ty) = (m[3], m[4], m[5]);
    let det = a * d - b * c;
    let inv_det = 1.0 / det;
    [
        d * inv_det,
        -b * inv_det,
        (b * ty - d * tx) * inv_det,
        -c * inv_det,
        a * inv_det,
        (c * tx - a * ty) * inv_det,
    ]
}
