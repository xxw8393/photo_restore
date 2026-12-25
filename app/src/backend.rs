use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

/// 按 `\n` 与 `\r` 同时切分，确保 tqdm 等进度条每一步都能实时推送到 UI。
fn forward_stream<R: Read + Send + 'static>(reader: R, tx: mpsc::Sender<BackendEvent>) {
    let mut br = BufReader::new(reader);
    let mut buf = [0u8; 512];
    let mut pending = Vec::new();
    while let Ok(n) = br.read(&mut buf) {
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            if b == b'\n' || b == b'\r' {
                if !pending.is_empty() {
                    let s = String::from_utf8_lossy(&pending).trim().to_string();
                    if !s.is_empty() {
                        let _ = tx.send(BackendEvent::Log(s));
                    }
                    pending.clear();
                }
            } else {
                pending.push(b);
            }
        }
    }
    if !pending.is_empty() {
        let s = String::from_utf8_lossy(&pending).trim().to_string();
        if !s.is_empty() {
            let _ = tx.send(BackendEvent::Log(s));
        }
    }
}

fn run_stream(cmd: &mut Command, tx: &mpsc::Sender<BackendEvent>) -> bool {
    let Ok(mut child) = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() else {
        return false;
    };
    let tx_out = tx.clone();
    let out_h = child.stdout.take().map(|out| thread::spawn(move || forward_stream(out, tx_out)));
    let tx_err = tx.clone();
    let err_h = child.stderr.take().map(|err| thread::spawn(move || forward_stream(err, tx_err)));
    let ok = child.wait().map(|s| s.success()).unwrap_or(false);
    if let Some(h) = out_h {
        let _ = h.join();
    }
    if let Some(h) = err_h {
        let _ = h.join();
    }
    ok
}

pub const DEFAULT_QWEN_PROMPT: &str = "Restore this heavily damaged vintage Chinese family group portrait into a clean, sharp, photorealistic restored photograph while preserving EVERY person's exact facial identity, age, expression, hairstyle, cap, and exact seated/standing pose: Completely repair and reconstruct the severe peeling emulsion, water stains, white flaking, mold spots, and tears covering the lower 40% of the photo, seamlessly reconstructing natural, period-accurate 1960s-1970s Chinese clothing (muted olive-green Mao/military-style jacket and cap ONLY for the young man in back right, dark gray cap for the seated grandfather on the right, bare heads with NO extra caps for the woman in back left, the standing boy on the front left, the seated grandmother in the center, and the two young boys in front right wearing plaid shirts; keep the grandmother and grandfather clearly seated). Add the young girl from the second reference photo sitting on the seated grandmother's lap in the center foreground, wearing the striped sweater under a dark jacket with white socks, matching the vintage studio lighting and 1970s portrait tone. Thoroughly clean and smooth the moldy, stained backdrop into a natural, clean, softly textured vintage studio portrait wall. Apply natural, subtle, harmonious vintage colorization with warm realistic skin tones and a neutral warm-gray/brown studio backdrop. Crop out the uneven white/black scan borders cleanly.";

#[derive(Clone)]
pub struct RestoreConfig {
    pub osd_weight: f32,
    pub qwen_steps: u32,
    pub paste_blend: f32,
    pub mirror_eyes: bool,
    pub with_fabric: bool,
    pub prompt: String,
    pub ref_image: Option<PathBuf>,
}

impl Default for RestoreConfig {
    fn default() -> Self {
        Self {
            osd_weight: 0.6,
            qwen_steps: 4,
            paste_blend: 1.0,
            mirror_eyes: true,
            with_fabric: false,
            prompt: DEFAULT_QWEN_PROMPT.to_string(),
            ref_image: None,
        }
    }
}

pub enum BackendEvent {
    Status(String),
    Log(String),
    StageReady(usize, PathBuf), // 0=S1, 1=S2, 2=S3, 3=S4(FLUX), 4=S5(ESRGAN), 5=S6(布纹)
    Done(PathBuf),
    Error(String),
}

pub struct Backend {
    root: PathBuf,
    photo_restore_bin: PathBuf,
    python_bin: PathBuf,
    qwen_model: PathBuf,
    qwen_lora: PathBuf,
}

impl Backend {
    pub fn discover() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("app 不在 photo_restore 下")
            .to_path_buf();
        let photo_restore_bin = ["debug", "release"]
            .iter()
            .map(|p| root.join("native/target").join(p).join("photo_restore"))
            .find(|p| p.exists())
            .unwrap_or_else(|| root.join("native/target/debug/photo_restore"));
        let python_bin = root.join(".venv-qwen/bin/python");
        let qwen_model = root.join("models/qwen-edit-q4/q4");
        let qwen_lora = root.join("models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors");
        Backend {
            root,
            photo_restore_bin,
            python_bin,
            qwen_model,
            qwen_lora,
        }
    }

    /// 单独运行某一个阶段（only_stage = Some(1/2/3)），或全部串联（None）。
    pub fn restore_stage(
        &self,
        input: &Path,
        output: &Path,
        cfg: RestoreConfig,
        only_stage: Option<usize>,
    ) -> Receiver<BackendEvent> {
        let (tx, rx) = mpsc::channel();
        let root = self.root.clone();
        let bin = self.photo_restore_bin.clone();
        let py = self.python_bin.clone();
        let qwen_model = self.qwen_model.clone();
        let qwen_lora = self.qwen_lora.clone();
        let input = input.to_path_buf();
        let output = output.to_path_buf();

        thread::spawn(move || {
            let work_dir = output.parent().unwrap_or(Path::new(".")).join("work");
            let _ = std::fs::create_dir_all(&work_dir);
            let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
            let orig_osd = work_dir.join(format!("{stem}_orig_osdface.png"));
            let orig_gfp = work_dir.join(format!("{stem}_orig_gfpgan.png"));
            let orig_blend = work_dir.join(format!("{stem}_orig_blend.png"));
            let boxes_json = work_dir.join(format!("{stem}_face_boxes.json"));
            let qwen_out = work_dir.join(format!("{stem}_qwen_{}step.png", cfg.qwen_steps));
            let s3_out = work_dir.join(format!("{stem}_s3_hybrid.png"));
            let s4_out = work_dir.join(format!("{stem}_s4_flux.png"));
            let s5_out = work_dir.join(format!("{stem}_s5_realesr2x.png"));

            let run_s1 = only_stage.is_none() || only_stage == Some(1);
            let run_s2 = only_stage.is_none() || only_stage == Some(2);
            let run_s3 = only_stage.is_none() || only_stage == Some(3);
            let run_s4 = only_stage.is_none() || only_stage == Some(4);
            let run_s5 = only_stage.is_none() || only_stage == Some(5);

            // Stage 1: OSDFace + GFPGAN + 人脸框导出 + 融合
            if run_s1 {
                if !orig_osd.exists() || !boxes_json.exists() {
                    let _ = tx.send(BackendEvent::Status("Stage 1/3：OSDFace 人脸修复…".into()));
                    let ok = run_stream(
                        Command::new(&bin).args([
                            "--input", &input.to_string_lossy(),
                            "--output", &orig_osd.to_string_lossy(),
                            "--model", "osdface",
                            "--save-face-boxes", &boxes_json.to_string_lossy(),
                        ]),
                        &tx,
                    );
                    if !ok {
                        let _ = tx.send(BackendEvent::Error("Stage 1 OSDFace 失败".into()));
                        return;
                    }
                }
                if !orig_gfp.exists() {
                    let _ = tx.send(BackendEvent::Status("Stage 1/3：GFPGAN 人脸修复…".into()));
                    let ok = run_stream(
                        Command::new(&bin).args([
                            "--input", &input.to_string_lossy(),
                            "--output", &orig_gfp.to_string_lossy(),
                            "--model", "gfpgan",
                        ]),
                        &tx,
                    );
                    if !ok {
                        let _ = tx.send(BackendEvent::Error("Stage 1 GFPGAN 失败".into()));
                        return;
                    }
                }
                if let Err(e) = blend_images(&orig_osd, &orig_gfp, &orig_blend, cfg.osd_weight) {
                    let _ = tx.send(BackendEvent::Error(format!("Stage 1 融合失败: {e}")));
                    return;
                }
                let _ = tx.send(BackendEvent::StageReady(0, orig_blend.clone()));
                if only_stage == Some(1) {
                    let _ = tx.send(BackendEvent::Done(orig_blend));
                    return;
                }
            }

            // Stage 2: Qwen-Image-Edit-2511 q4 + Lightning LoRA
            if run_s2 {
                let steps_str = cfg.qwen_steps.to_string();
                let _ = tx.send(BackendEvent::Status(format!(
                    "Stage 2/3：Qwen 大模型重绘中（{steps_str} 步）…"
                )));
                let qwen_script = root.join("scripts/qwen_restore_batch.py");
                let use_lora = cfg.qwen_steps == 4;
                let guidance = if use_lora { "1.0" } else { "4.0" };
                let mut qwen_args = vec![
                    qwen_script.to_string_lossy().into_owned(),
                    "--model".into(),
                    qwen_model.to_string_lossy().into_owned(),
                    "--input".into(),
                    input.to_string_lossy().into_owned(),
                    "--output".into(),
                    qwen_out.to_string_lossy().into_owned(),
                    "--prompt".into(),
                    cfg.prompt.clone(),
                    "--steps".into(),
                    steps_str.clone(),
                    "--guidance".into(),
                    guidance.into(),
                    "--overwrite".into(),
                ];
                if use_lora {
                    qwen_args.push("--lora".into());
                    qwen_args.push(qwen_lora.to_string_lossy().into_owned());
                }
                if let Some(ref_img) = &cfg.ref_image {
                    qwen_args.push("--ref-image".into());
                    qwen_args.push(ref_img.to_string_lossy().into_owned());
                }
                let ok = run_stream(Command::new(&py).args(&qwen_args), &tx);
                if !ok {
                    let _ = tx.send(BackendEvent::Error("Stage 2 Qwen 大模型执行失败".into()));
                    return;
                }
                let _ = tx.send(BackendEvent::StageReady(1, qwen_out.clone()));
                if only_stage == Some(2) {
                    let _ = tx.send(BackendEvent::Done(qwen_out));
                    return;
                }
            }

            // Stage 3: 纯 Rust 无重影人脸回贴
            if run_s3 {
                if !orig_blend.exists() || !qwen_out.exists() || !boxes_json.exists() {
                    let _ = tx.send(BackendEvent::Error(
                        "Stage 3 缺少前置产物，请先运行 Stage 1 和 Stage 2".into(),
                    ));
                    return;
                }
                let _ = tx.send(BackendEvent::Status("Stage 3/5：纯 Rust 人脸精确回贴…".into()));
                let blend_str = format!("{:.2}", cfg.paste_blend);
                let ok = run_stream(
                    Command::new(&bin).args([
                        "--input", &orig_blend.to_string_lossy(),
                        "--base", &qwen_out.to_string_lossy(),
                        "--boxes", &boxes_json.to_string_lossy(),
                        "--output", &s3_out.to_string_lossy(),
                        "--blend", &blend_str,
                        "--trim-border", "8",
                    ]),
                    &tx,
                );
                if !ok {
                    let _ = tx.send(BackendEvent::Error("Stage 3 人脸回贴失败".into()));
                    return;
                }
                let _ = tx.send(BackendEvent::StageReady(2, s3_out.clone()));
                if only_stage == Some(3) {
                    let _ = tx.send(BackendEvent::Done(s3_out));
                    return;
                }
            }

            // Stage 4: FLUX.1 Kontext q4 洗背景与织物精修（12 步, 896x1296）
            if run_s4 {
                if !s3_out.exists() {
                    let _ = tx.send(BackendEvent::Error("Stage 4 缺少 Stage 3 产物".into()));
                    return;
                }
                let _ = tx.send(BackendEvent::Status("Stage 4/5：FLUX.1 Kontext 洗背景精修（约 9 分钟）…".into()));
                let kontext_bin = root.join(".venv-qwen/bin/mflux-generate-kontext");
                let ok = run_stream(
                    Command::new(&kontext_bin).args([
                        "-q", "4",
                        "--image-path", &s3_out.to_string_lossy(),
                        "--width", "896",
                        "--height", "1296",
                        "--prompt", "Keep EVERY person's exact face, identity, expression, gender, age, hairstyle, cap, and exact seated/standing pose completely unchanged. Completely clean and smooth the mottled, blotchy, wrinkled background wall into a spotless, evenly lit, finely textured vintage warm-gray studio portrait backdrop. Re-render all clothing with smooth, clean, finely woven, high-resolution realistic cotton and wool fabric texture, crisp plaid lines, natural soft folds, removing all grain, blotches, and painterly noise.",
                        "--steps", "12",
                        "--guidance", "2.5",
                        "--seed", "42",
                        "--output", &s4_out.to_string_lossy(),
                    ]),
                    &tx,
                );
                if !ok {
                    let _ = tx.send(BackendEvent::Error("Stage 4 FLUX 精修失败".into()));
                    return;
                }
                let _ = tx.send(BackendEvent::StageReady(3, s4_out.clone()));
                if only_stage == Some(4) {
                    let _ = tx.send(BackendEvent::Done(s4_out));
                    return;
                }
            }

            // Stage 5: 纯 Rust RealESRGAN 2x 超分（~13s）
            if run_s5 {
                let esr_in = if s4_out.exists() { &s4_out } else { &s3_out };
                let _ = tx.send(BackendEvent::Status("Stage 5/5：RealESRGAN 2x 超分中…".into()));
                let esr_target = if cfg.with_fabric { &s5_out } else { &output };
                let ok = run_stream(
                    Command::new("cargo").args([
                        "run",
                        "--manifest-path", &root.join("native/Cargo.toml").to_string_lossy(),
                        "--example", "realesr_run",
                        "--",
                        &esr_in.to_string_lossy(),
                        &esr_target.to_string_lossy(),
                    ]),
                    &tx,
                );
                if !ok {
                    let _ = tx.send(BackendEvent::Error("Stage 5 RealESRGAN 超分失败".into()));
                    return;
                }
                if cfg.with_fabric {
                    let _ = tx.send(BackendEvent::StageReady(4, s5_out.clone()));
                    let mask_path = input.with_file_name(format!("{stem}_mask_clothes.png"));
                    if mask_path.exists() {
                        let _ = tx.send(BackendEvent::Status("可选 Stage 6：织物纹理精修…".into()));
                        let fab_script = root.join("scripts/fabric_texture_smooth.py");
                        let _ = run_stream(
                            Command::new(&py).args([
                                fab_script.to_string_lossy().as_ref(),
                                "--input", &s5_out.to_string_lossy(),
                                "--mask", &mask_path.to_string_lossy(),
                                "--output", &output.to_string_lossy(),
                            ]),
                            &tx,
                        );
                    } else {
                        let _ = std::fs::copy(&s5_out, &output);
                    }
                }
                let _ = tx.send(BackendEvent::StageReady(4, output.clone()));
                let _ = tx.send(BackendEvent::Done(output));
            }
        });

        rx
    }

    pub fn restore(&self, input: &Path, output: &Path, cfg: RestoreConfig) -> Receiver<BackendEvent> {
        self.restore_stage(input, output, cfg, None)
    }
}

fn blend_images(osd: &Path, gfp: &Path, out: &Path, osd_w: f32) -> Result<(), String> {
    let o = image::open(osd).map_err(|e| e.to_string())?.to_rgb8();
    let g = image::open(gfp).map_err(|e| e.to_string())?.to_rgb8();
    if o.dimensions() != g.dimensions() {
        return Err("OSDFace 与 GFPGAN 尺寸不一致".into());
    }
    let w1 = osd_w.clamp(0.0, 1.0);
    let w0 = 1.0 - w1;
    let mut dst = image::RgbImage::new(o.width(), o.height());
    for (p_o, (p_g, p_d)) in o.pixels().zip(g.pixels().zip(dst.pixels_mut())) {
        for c in 0..3 {
            p_d[c] = (w1 * p_o[c] as f32 + w0 * p_g[c] as f32)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    dst.save(out).map_err(|e| e.to_string())
}
