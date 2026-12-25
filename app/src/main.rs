mod backend;

use std::path::{Path, PathBuf};
use std::sync::mpsc;

use backend::{Backend, BackendEvent, RestoreConfig};
use eframe::egui;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 640.0])
            .with_title("老照片修复"),
        ..Default::default()
    };
    eframe::run_native(
        "photo_restore",
        options,
        Box::new(|_cc| Ok(Box::new(PhotoRestoreApp::default()))),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskLayer {
    Damage = 0,
    Face = 1,
    Clothes = 2,
    Background = 3,
}

impl MaskLayer {
    const ALL: [MaskLayer; 4] = [
        MaskLayer::Damage,
        MaskLayer::Face,
        MaskLayer::Clothes,
        MaskLayer::Background,
    ];

    fn label(self) -> &'static str {
        match self {
            MaskLayer::Damage => "破损",
            MaskLayer::Face => "人脸",
            MaskLayer::Clothes => "衣物",
            MaskLayer::Background => "背景",
        }
    }

    fn key(self) -> &'static str {
        match self {
            MaskLayer::Damage => "damage",
            MaskLayer::Face => "face",
            MaskLayer::Clothes => "clothes",
            MaskLayer::Background => "bg",
        }
    }

    fn color(self) -> [u8; 3] {
        match self {
            MaskLayer::Damage => [255, 64, 64],
            MaskLayer::Face => [64, 220, 96],
            MaskLayer::Clothes => [64, 150, 255],
            MaskLayer::Background => [255, 200, 48],
        }
    }
}

struct PhotoRestoreApp {
    backend: Backend,
    input_path: Option<PathBuf>,
    input_tex: Option<egui::TextureHandle>,
    input_size: Option<[usize; 2]>,
    result_tex: Option<egui::TextureHandle>,
    stage_texs: [Option<egui::TextureHandle>; 5],
    active_stage_view: usize,
    current_stage: usize, // 0=未开始, 1..5=Stage1..5, 6=完成
    cfg: RestoreConfig,
    rx: Option<mpsc::Receiver<BackendEvent>>,
    status: String,
    log_line: String,
    is_processing: bool,
    // 交互式多图层 Mask 编辑状态（0 = 忽略，255 = 选中）
    edit_mask: bool,
    tool_mode: u8, // 0=画笔, 1=橡皮擦, 2=点选删块(Photoshop魔棒式一键移除连通区域)
    brush_radius: f32,
    active_layer: MaskLayer,
    layer_enabled: [bool; 4],
    mask_bufs: [Vec<u8>; 4],
    mask_tex: Option<egui::TextureHandle>,
    mask_dirty: bool,
}

impl Default for PhotoRestoreApp {
    fn default() -> Self {
        Self {
            backend: Backend::discover(),
            input_path: None,
            input_tex: None,
            input_size: None,
            result_tex: None,
            stage_texs: [None, None, None, None, None],
            active_stage_view: 4,
            current_stage: 0,
            cfg: RestoreConfig::default(),
            rx: None,
            status: String::new(),
            log_line: String::new(),
            is_processing: false,
            edit_mask: false,
            tool_mode: 2, // 默认「点选删块」，自动初稿后直接点击即可移除误判区域
            brush_radius: 24.0,
            active_layer: MaskLayer::Damage,
            layer_enabled: [true, true, true, true],
            mask_bufs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            mask_tex: None,
            mask_dirty: false,
        }
    }
}

impl PhotoRestoreApp {
    fn load_texture(
        &self,
        ctx: &egui::Context,
        name: &str,
        path: &Path,
    ) -> Option<egui::TextureHandle> {
        let img = image::open(path).ok()?;
        let rgba = img.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        Some(ctx.load_texture(name, color, egui::TextureOptions::LINEAR))
    }

    fn load_input(&mut self, ui: &egui::Ui, path: PathBuf) {
        match self.load_texture(ui.ctx(), "input", &path) {
            Some(tex) => {
                let sz = tex.resolution();
                let n = sz[0] * sz[1];
                self.input_size = Some(sz);
                self.mask_bufs = [vec![0u8; n], vec![0u8; n], vec![0u8; n], vec![0u8; n]];
                self.mask_tex = None;
                self.mask_dirty = true;
                self.input_tex = Some(tex);
                self.input_path = Some(path);
                self.result_tex = None;
                self.stage_texs = [None, None, None, None, None];
                self.current_stage = 0;
                self.status.clear();
            }
            None => {
                self.status = format!("加载图片失败: {}", path.display());
            }
        }
    }

    fn refresh_mask_texture(&mut self, ctx: &egui::Context) {
        let Some([w, h]) = self.input_size else {
            return;
        };
        if !self.mask_dirty {
            return;
        }
        let n = w * h;
        let mut rgba = vec![0u8; n * 4];
        for layer in MaskLayer::ALL {
            let idx = layer as usize;
            if !self.layer_enabled[idx] || self.mask_bufs[idx].len() != n {
                continue;
            }
            let [r, g, b] = layer.color();
            for i in 0..n {
                if self.mask_bufs[idx][i] > 0 {
                    let p = i * 4;
                    rgba[p] = r;
                    rgba[p + 1] = g;
                    rgba[p + 2] = b;
                    rgba[p + 3] = 115;
                }
            }
        }
        let color = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
        self.mask_tex = Some(ctx.load_texture("mask_overlay", color, egui::TextureOptions::NEAREST));
        self.mask_dirty = false;
    }

    fn paint_mask_at(&mut self, u: f32, v: f32) {
        let Some([w, h]) = self.input_size else {
            return;
        };
        let buf = &mut self.mask_bufs[self.active_layer as usize];
        let cx = u * (w as f32);
        let cy = v * (h as f32);
        let r = self.brush_radius;
        let r2 = r * r;
        let val = if self.tool_mode == 1 { 0u8 } else { 255u8 };
        let x0 = (cx - r).max(0.0) as usize;
        let y0 = (cy - r).max(0.0) as usize;
        let x1 = ((cx + r).ceil() as usize).min(w);
        let y1 = ((cy + r).ceil() as usize).min(h);
        for y in y0..y1 {
            let dy = y as f32 - cy;
            for x in x0..x1 {
                let dx = x as f32 - cx;
                if dx * dx + dy * dy <= r2 {
                    buf[y * w + x] = val;
                }
            }
        }
        self.mask_dirty = true;
    }

    /// 类似 Photoshop 魔棒：自动命中鼠标下方最顶层的可见色块（红/绿/蓝/黄任意一层），一键 BFS 移除整块连通区域。
    fn erase_connected_region_at(&mut self, u: f32, v: f32) {
        let Some([w, h]) = self.input_size else {
            return;
        };
        let sx = (u * w as f32).clamp(0.0, (w.saturating_sub(1)) as f32) as usize;
        let sy = (v * h as f32).clamp(0.0, (h.saturating_sub(1)) as f32) as usize;
        let p = sy * w + sx;
        // 按绘制逆序（从顶层到底层）查找鼠标命中的第一个可见图层。
        let hit = MaskLayer::ALL
            .iter()
            .rev()
            .copied()
            .find(|&layer| {
                let idx = layer as usize;
                self.layer_enabled[idx] && self.mask_bufs[idx].get(p).copied().unwrap_or(0) > 0
            });
        let Some(target_layer) = hit else {
            return;
        };
        let buf = &mut self.mask_bufs[target_layer as usize];
        let mut stack = vec![(sx, sy)];
        let mut removed = 0usize;
        while let Some((x, y)) = stack.pop() {
            let i = y * w + x;
            if buf[i] == 0 {
                continue;
            }
            buf[i] = 0;
            removed += 1;
            if x > 0 && buf[i - 1] > 0 {
                stack.push((x - 1, y));
            }
            if x + 1 < w && buf[i + 1] > 0 {
                stack.push((x + 1, y));
            }
            if y > 0 && buf[i - w] > 0 {
                stack.push((x, y - 1));
            }
            if y + 1 < h && buf[i + w] > 0 {
                stack.push((x, y + 1));
            }
        }
        self.mask_dirty = true;
        self.status = format!("已移除「{}」层选中区域（{removed} 像素）", target_layer.label());
    }

    fn generate_auto_masks(&mut self) {
        let Some(input) = &self.input_path else {
            return;
        };
        let Ok(img) = image::open(input) else {
            self.status = "自动生成 Mask 失败：无法读取原图".to_string();
            return;
        };
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let n = w * h;
        let mut damage = vec![0u8; n];
        let mut face = vec![0u8; n];
        let mut clothes = vec![0u8; n];
        let mut bg = vec![0u8; n];

        // 1) 快速自动初稿：背景边缘带 + 高亮低色度脱膜/白斑/水渍区（供用户点选删块/微调）
        for y in 0..h {
            for x in 0..w {
                let p = rgb.get_pixel(x as u32, y as u32);
                let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let sat = max_c - min_c;
                let i = y * w + x;
                let is_bg = x < w / 10 || x >= w * 9 / 10 || y < h / 8;
                if is_bg {
                    bg[i] = 255;
                } else if luma > 205.0 && sat < 32.0 {
                    damage[i] = 255;
                } else if y >= h * 35 / 100 {
                    // 2) 中下部非背景/非破损区 → 「衣物」层初稿（供快速勾选/点选删块）
                    clothes[i] = 255;
                }
            }
        }
        // 3) 若同目录或 work/ 下存在 RetinaFace 导出的 <stem>_face_boxes.json，填充「人脸」层
        let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
        let box_candidates = [
            input.with_file_name(format!("{stem}_face_boxes.json")),
            input
                .parent()
                .unwrap_or(Path::new("."))
                .join("work")
                .join(format!("{stem}_face_boxes.json")),
        ];
        if let Some(bpath) = box_candidates.iter().find(|p| p.exists()) {
            if let Ok(txt) = std::fs::read_to_string(bpath) {
                let nums: Vec<f32> = txt
                    .split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
                    .filter_map(|s| if s.is_empty() { None } else { s.parse::<f32>().ok() })
                    .collect();
                for chunk in nums.chunks_exact(4) {
                    // face_boxes.json 为 2x 坐标系，除以 2 映射回原图。
                    let x0 = (chunk[0] * 0.5).max(0.0) as usize;
                    let y0 = (chunk[1] * 0.5).max(0.0) as usize;
                    let x1 = ((chunk[2] * 0.5).ceil() as usize).min(w);
                    let y1 = ((chunk[3] * 0.5).ceil() as usize).min(h);
                    for y in y0..y1 {
                        let row = y * w;
                        for x in x0..x1 {
                            let i = row + x;
                            face[i] = 255;
                            clothes[i] = 0;
                            damage[i] = 0;
                        }
                    }
                }
            }
        }
        self.mask_bufs[MaskLayer::Damage as usize] = damage;
        self.mask_bufs[MaskLayer::Face as usize] = face;
        self.mask_bufs[MaskLayer::Clothes as usize] = clothes;
        self.mask_bufs[MaskLayer::Background as usize] = bg;
        self.layer_enabled = [true, true, true, true];

        // 4) 若同目录有已保存的 <stem>_mask_*.png，优先覆盖载入。
        let mut loaded = 0usize;
        for layer in MaskLayer::ALL {
            let p = input.with_file_name(format!("{stem}_mask_{}.png", layer.key()));
            if let Ok(mimg) = image::open(&p) {
                let gray = mimg
                    .resize_exact(w as u32, h as u32, image::imageops::FilterType::Nearest)
                    .to_luma8();
                self.mask_bufs[layer as usize] = gray.into_raw();
                self.layer_enabled[layer as usize] = true;
                loaded += 1;
            }
        }
        self.edit_mask = true;
        self.mask_dirty = true;
        self.status = if loaded > 0 {
            format!("已生成破损/背景初稿，并加载 {loaded} 个已有 Mask 图层（可用画笔/橡皮擦微调）")
        } else {
            "已自动生成「破损/背景」初稿 Mask（可用画笔/橡皮擦微调）".to_string()
        };
    }

    fn load_auto_masks(&mut self) {
        let (Some(input), Some([w, h])) = (&self.input_path, self.input_size) else {
            return;
        };
        let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
        let mut loaded = 0usize;
        for layer in MaskLayer::ALL {
            let p = input.with_file_name(format!("{stem}_mask_{}.png", layer.key()));
            if let Ok(img) = image::open(&p) {
                let gray = img
                    .resize_exact(w as u32, h as u32, image::imageops::FilterType::Nearest)
                    .to_luma8();
                self.mask_bufs[layer as usize] = gray.into_raw();
                self.layer_enabled[layer as usize] = true;
                loaded += 1;
            }
        }
        self.mask_dirty = true;
        self.status = if loaded > 0 {
            format!("已加载 {loaded} 个自动解析 Mask 图层")
        } else {
            "未找到 <原图>_mask_{damage,face,clothes,bg}.png".to_string()
        };
    }

    fn save_mask(&mut self) {
        let (Some(input), Some([w, h])) = (&self.input_path, self.input_size) else {
            return;
        };
        let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
        let mut saved = 0usize;
        for layer in MaskLayer::ALL {
            let idx = layer as usize;
            if !self.layer_enabled[idx] || !self.mask_bufs[idx].iter().any(|&v| v > 0) {
                continue;
            }
            let out = input.with_file_name(format!("{stem}_mask_{}.png", layer.key()));
            if let Some(gray) = image::GrayImage::from_raw(w as u32, h as u32, self.mask_bufs[idx].clone()) {
                if gray.save(&out).is_ok() {
                    saved += 1;
                }
            }
        }
        self.status = format!("已保存 {saved} 个启用中的 Mask 图层");
    }

    fn start_restore_stage(&mut self, only_stage: Option<usize>) {
        let Some(input) = &self.input_path else {
            return;
        };
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("restored");
        let output = input.with_file_name(format!("{stem}_restored.png"));
        self.rx = Some(self.backend.restore_stage(input, &output, self.cfg.clone(), only_stage));
        self.is_processing = true;
        self.current_stage = only_stage.unwrap_or(1);
        self.status = match only_stage {
            Some(s) => format!("Stage {s}/3：启动中…"),
            None => "Stage 1/3：启动修复引擎...".to_string(),
        };
    }

    fn start_restore(&mut self) {
        self.start_restore_stage(None);
    }

    fn poll_backend(&mut self, ui: &egui::Ui) {
        if self.is_processing {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(120));
        }
        let mut events = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }

        let mut finished = false;
        for ev in events {
            match ev {
                BackendEvent::Log(line) => {
                    self.log_line = line;
                }
                BackendEvent::Status(msg) => {
                    if msg.contains("Stage 5") || msg.contains("RealESRGAN") || msg.contains("Stage 6") {
                        self.current_stage = 5;
                    } else if msg.contains("Stage 4") || msg.contains("FLUX") {
                        self.current_stage = 4;
                    } else if msg.contains("Stage 3") || msg.contains("回贴") {
                        self.current_stage = 3;
                    } else if msg.contains("Stage 2") || msg.contains("Qwen") || msg.contains("上色") {
                        self.current_stage = 2;
                    } else if msg.contains("Stage 1") || msg.contains("修脸") || msg.contains("模型") {
                        self.current_stage = 1;
                    }
                    self.status = msg;
                }
                BackendEvent::StageReady(stage_idx, path) => {
                    if stage_idx < 5 {
                        if let Some(tex) = self.load_texture(ui.ctx(), &format!("stage_{stage_idx}"), &path) {
                            self.stage_texs[stage_idx] = Some(tex.clone());
                            self.active_stage_view = stage_idx;
                            if stage_idx == 4 {
                                self.result_tex = Some(tex);
                            }
                        }
                    }
                }
                BackendEvent::Done(path) => {
                    self.status = "完成".to_string();
                    self.current_stage = 6;
                    self.is_processing = false;
                    finished = true;
                    match self.load_texture(ui.ctx(), "result", &path) {
                        Some(tex) => {
                            self.stage_texs[4] = Some(tex.clone());
                            self.result_tex = Some(tex);
                            self.active_stage_view = 4;
                        }
                        None => {
                            self.status = format!("修复完成，但结果图加载失败: {}", path.display());
                        }
                    }
                }
                BackendEvent::Error(msg) => {
                    self.status = format!("错误: {msg}");
                    self.is_processing = false;
                    finished = true;
                }
            }
        }
        if finished {
            self.rx = None;
        }
    }
}

impl eframe::App for PhotoRestoreApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_backend(ui);

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("老照片修复");
                ui.separator();
                if ui
                    .add_enabled(!self.is_processing, egui::Button::new("打开图片"))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("图片", &["jpg", "jpeg", "png", "webp", "bmp"])
                        .pick_file()
                    {
                        self.load_input(ui, path);
                    }
                }
                let can_restore = self.input_tex.is_some() && !self.is_processing;
                if ui
                    .add_enabled(can_restore, egui::Button::new("修复"))
                    .clicked()
                {
                    self.start_restore();
                }
                if self.input_tex.is_some() {
                    ui.separator();
                    if ui.button("自动初稿").clicked() {
                        self.generate_auto_masks();
                    }
                    ui.checkbox(&mut self.edit_mask, "编辑 Mask");
                    if self.edit_mask {
                        for layer in MaskLayer::ALL {
                            let idx = layer as usize;
                            let prev = self.layer_enabled[idx];
                            ui.checkbox(&mut self.layer_enabled[idx], "");
                            if prev != self.layer_enabled[idx] {
                                self.mask_dirty = true;
                            }
                            ui.selectable_value(&mut self.active_layer, layer, layer.label());
                        }
                        ui.separator();
                        ui.selectable_value(&mut self.tool_mode, 2, "点选删块");
                        ui.selectable_value(&mut self.tool_mode, 0, "画笔");
                        ui.selectable_value(&mut self.tool_mode, 1, "橡皮擦");
                        ui.add(egui::Slider::new(&mut self.brush_radius, 8.0..=80.0).text("笔刷"));
                        if ui.button("清空当前层").clicked() {
                            self.mask_bufs[self.active_layer as usize].fill(0);
                            self.mask_dirty = true;
                        }
                        if ui.button("加载自动解析").clicked() {
                            self.load_auto_masks();
                        }
                        if ui.button("保存启用层").clicked() {
                            self.save_mask();
                        }
                    }
                }
                if !self.status.is_empty() || self.current_stage > 0 {
                    ui.separator();
                    let progress = match self.current_stage {
                        1 => 0.18,
                        2 => 0.42,
                        3 => 0.56,
                        4 => 0.80,
                        5 => 0.94,
                        6 => 1.0,
                        _ => 0.0,
                    };
                    if self.is_processing || self.current_stage == 6 {
                        ui.add(
                            egui::ProgressBar::new(progress)
                                .desired_width(120.0)
                                .show_percentage(),
                        );
                    }
                    ui.label(&self.status);
                }
            });
        });

        egui::Panel::bottom("log_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.small("日志:");
                ui.small(if self.log_line.is_empty() {
                    "就绪"
                } else {
                    self.log_line.as_str()
                });
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::Panel::left("input_panel")
                .resizable(true)
                .default_size(400.0)
                .show(ui, |ui| {
                    ui.label("原图");
                    if self.edit_mask {
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(egui::Color32::from_rgb(255, 96, 96), "■ 红=破损(待修复)");
                            ui.colored_label(egui::Color32::from_rgb(64, 220, 96), "■ 绿=人脸(锁死)");
                            ui.colored_label(egui::Color32::from_rgb(64, 150, 255), "■ 蓝=衣物");
                            ui.colored_label(egui::Color32::from_rgb(255, 200, 48), "■ 黄=背景");
                        });
                        ui.small("提示：先点「自动初稿」，再用「点选删块」左键点色块一键删掉误判区域。");
                    }
                    ui.separator();
                    if let Some(tex) = &self.input_tex {
                        let desired = tex.resolution_vec2();
                        let avail = ui.available_size();
                        let scale = (avail.x / desired.x.max(1.0))
                            .min(avail.y / desired.y.max(1.0))
                            .min(1.0);
                        let draw_size = desired * scale;
                        let (rect, resp) = ui.allocate_exact_size(
                            draw_size,
                            if self.edit_mask {
                                egui::Sense::click_and_drag()
                            } else {
                                egui::Sense::hover()
                            },
                        );
                        ui.painter().image(
                            tex.id(),
                            rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                        if self.edit_mask {
                            let interact = if self.tool_mode == 2 {
                                resp.clicked()
                            } else {
                                resp.clicked() || resp.dragged()
                            };
                            if interact && rect.width() > 0.0 && rect.height() > 0.0 {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    let u = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
                                    let v = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0);
                                    if self.tool_mode == 2 {
                                        self.erase_connected_region_at(u, v);
                                    } else {
                                        self.paint_mask_at(u, v);
                                    }
                                }
                            }
                            self.refresh_mask_texture(ui.ctx());
                            if let Some(mtex) = &self.mask_tex {
                                ui.painter().image(
                                    mtex.id(),
                                    rect,
                                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                    egui::Color32::WHITE,
                                );
                            }
                        }
                    } else {
                        ui.label("打开一张图片开始");
                    }
                });

            egui::CentralPanel::default().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("阶段产物预览");
                    ui.separator();
                    let names = ["S1 人脸", "S2 Qwen", "S3 回贴", "S4 FLUX", "S5 超分"];
                    for (i, label) in names.iter().enumerate() {
                        ui.selectable_value(&mut self.active_stage_view, i, *label);
                    }
                });
                ui.separator();

                let can_run = self.input_tex.is_some() && !self.is_processing;
                match self.active_stage_view {
                    0 => {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Slider::new(&mut self.cfg.osd_weight, 0.0..=1.0)
                                    .text("OSDFace权重"),
                            );
                            ui.separator();
                            ui.checkbox(&mut self.cfg.mirror_eyes, "面部增强修复");
                            if ui.add_enabled(can_run, egui::Button::new("只跑 Stage 1")).clicked() {
                                self.start_restore_stage(Some(1));
                            }
                        });
                    }
                    1 => {
                        ui.horizontal(|ui| {
                            ui.label("Qwen模式:");
                            ui.selectable_value(&mut self.cfg.qwen_steps, 4, "4步加速(LoRA)");
                            ui.selectable_value(&mut self.cfg.qwen_steps, 28, "28步标准(无LoRA)");
                            ui.separator();
                            if ui.button("选择参考图").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("图片", &["jpg", "jpeg", "png", "webp", "bmp"])
                                    .pick_file()
                                {
                                    self.cfg.ref_image = Some(path);
                                }
                            }
                            if let Some(ref_img) = &self.cfg.ref_image {
                                let name = ref_img
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("已选");
                                ui.small(name);
                                if ui.small_button("✕").clicked() {
                                    self.cfg.ref_image = None;
                                }
                            } else {
                                ui.small("无参考图");
                            }
                            ui.separator();
                            if ui.add_enabled(can_run, egui::Button::new("只跑 Stage 2")).clicked() {
                                self.start_restore_stage(Some(2));
                            }
                        });
                        egui::ScrollArea::vertical()
                            .max_height(84.0)
                            .show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.cfg.prompt)
                                        .desired_rows(3)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("输入 Stage 2 修复提示词…"),
                                );
                            });
                    }
                    2 => {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Slider::new(&mut self.cfg.paste_blend, 0.0..=1.0)
                                    .text("回贴权重"),
                            );
                            if ui.add_enabled(can_run, egui::Button::new("只跑 Stage 3")).clicked() {
                                self.start_restore_stage(Some(3));
                            }
                        });
                    }
                    3 => {
                        ui.horizontal(|ui| {
                            ui.label("FLUX.1 Kontext q4 · 12步洗背景精修 (896×1296)");
                            if ui.add_enabled(can_run, egui::Button::new("只跑 Stage 4")).clicked() {
                                self.start_restore_stage(Some(4));
                            }
                        });
                    }
                    _ => {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.cfg.with_fabric, "可选：布纹精修");
                            if ui.add_enabled(can_run, egui::Button::new("只跑 Stage 5")).clicked() {
                                self.start_restore_stage(Some(5));
                            }
                        });
                    }
                }
                ui.separator();
                let active_tex = self.stage_texs[self.active_stage_view]
                    .as_ref()
                    .or(self.result_tex.as_ref());
                if let Some(tex) = active_tex {
                    let desired = tex.resolution_vec2();
                    let avail = ui.available_size();
                    let scale = (avail.x / desired.x.max(1.0))
                        .min(avail.y / desired.y.max(1.0))
                        .min(1.0);
                    ui.image((tex.id(), desired * scale));
                } else {
                    ui.label("点击「修复」后，此处按阶段展示预览产物");
                }
            });
        });
    }
}
