# 老照片修复 GUI — 模型接入与验证全记录

- 日期：2026-12-23（起始 2026-12-21，跨 2 天）
- 项目路径：`/Users/xuxingwang/AI/photo_restore/`（当前未 git init，无 commit 锚定）
- 环境：macOS Apple Silicon；Rust（`native/`）；Python `backend/.venv`（torch 2.16.0，uv 管理，无 pip，装包用 `uv pip install --python backend/.venv/bin/python <pkg>`）
- 本图为验证基准：输入 `/tmp/input_new.jpg`（902×1306），目标参照 `/tmp/target.jpg`（"别人效果"）

## 一、目标与方案演进

**目标**：本地离线跨平台 GUI 修老照片（人脸 + 整图），端侧可跑。

**方案演进**：
1. 初始计划（2026-12-21，见 `docs/superpowers/plans/2026-12-21-photo-restore.md`）：Rust GUI + Python/PyTorch(MPS) 子进程后端，GFPGAN 起步。
2. 实际定型：**Rust FFI + MNN 唯一推理引擎**（mac 强模型 / 安卓轻模型，推理代码不变）。Python 仅用于离线转换模型（pth → ONNX → MNN），运行时无 Python 依赖。

## 二、管线原则

- **核心一条：别让后一步改前一步刚定好的结构。**
- **主链路（最终版）**：
  ```
  ①霉斑/噪点(SCUNet) → ②划痕/折痕(SAP检测+LaMa填) → ③大块缺失(Moebius,端侧跳过)
  → ④放大(RealESRGAN) → ⑤修脸(RestoreFormer++/CodeFormer/OSDFace) → ⑥上色(DDColor) → ⑦轻锐化(USM,可选)
  ```
- **顺序硬约束**：霉斑/划痕必须在放大前处理，否则 RealESRGAN 把霉斑当纹理放大成一片，后续修脸/上色全在错误底子上。
- **锐化不是必须**：扩散派(SUPIR/OSDFace/HYPIR)不需；GAN派(CodeFormer/GFPGAN)需轻锐化。USM 半径 0.8–1.2、强度 40–60%、阈值 3–5，只锐人脸/文字/建筑边缘。
- **护栏**：划痕 mask 检测 >15% 熔断跳过；上色 L 通道守卫（不动亮度）；mask 默认半自动预览，纪实/证据图宁可少修。

## 三、模型接入清单与验证结果

| 模型 | 环节 | 来源 | 许可证 | MNN 大小 | 对拍/验证结果 |
|---|---|---|---|---|---|
| RetinaFace | 人脸检测 | — | — | models/RetinaFace.mnn | 已有 |
| RestoreFormer++ | ⑤修脸(默认档) | — | — | models/RestoreFormerPlusPlus.mnn | 已有 |
| CodeFormer | ⑤修脸(GAN派) | — | — | models/CodeFormer.mnn | 已有 |
| GFPGANv1Clean | ⑤修脸(GAN派) | — | — | models/GFPGANv1Clean.mnn | 已有 |
| OSDFace | ⑤修脸(CVPR2025单步扩散) | — | — | models/OSDFace_*.mnn (1.73GB fp16) | 已有 |
| DDColor-L | ⑥上色 | modelscope | Apache-2.0 | models/DDColor.mnn (933.6MB fp32) | **torch vs MNN = 0.60 灰度级**（torch vs ONNX runtime = 41 级，是 ONNX runtime 问题） |
| RealESRGAN_x2 | ④放大 | HF ai-forever | BSD-3-Clause | 66.9MB | **torch vs MNN = 0.0000** |
| SCUNet | ①霉斑/随机噪点 | HF Heliosoph/scunet-onnx | Apache-2.0 | 73.7MB ×2 (PSNR/GAN) | 高频 1.93 → 1.55 (PSNR) / 1.54 (GAN) |
| SAP 划痕检测 | ②出 mask | HF Bringing-Old-Photos-Back-to-Life | MIT | 150.5MB | **torch vs MNN = 0.00001**（sigmoid 后） |
| LaMa | ②填洞 | HF opencv/inpainting_lama | Apache-2.0 | 205.2MB | mask 区被填充、非 mask 区改动 0.0 |
| Moebius | ③大块缺失 | hustvl | hustvl-license-1.0 | — | **端侧不可行**，仅服务端/PC 档 |

### 各模型转换/推理要点（详见 `backend/experiments/README.md`）

- **DDColor**：torch 构造 `last_norm='Spectral'` + `load_state_dict(sd, strict=False)`。输入 [0,1] 灰度 RGB(512×512)，输出 ab(1,2,512,512)，ab 值域 a∈[-11.6,40.0]、b∈[-9.7,55.2]，**无需 +128/clip**。Lab→RGB 用 D65 标准公式（已对拍 OpenCV）。
- **RealESRGAN_x2**：RRDBNet(num_feat=64, num_block=23, num_grow_ch=32, scale=2)。输入 RGB [0,1] 动态尺寸，输出 2×。**注意：x2plus 是「增强细节」型超分，不压噪（实测高频反升），压噪交给 SCUNet。**
- **SCUNet**：输入 RGB [0,1] 动态尺寸；**整图 902×1306 推理会 SIGSEGV，必须 256×256 tile 切块**。
- **SAP**：输入 **1 通道灰度**，归一化 [-1,1]（`(x/255-0.5)/0.5`），256×256；输出 logits 需 sigmoid 后阈值 ≥0.4 得 mask。权重是 PyTorch 旧格式，导出必须 `weights_only=False`。
- **LaMa**：输入固定 512×512：`image`(1,3,BGR,/255) + `mask`(1,1,0/1)；输出**已是 [0,255]，直接 clip 转 uint8，不要 ×255**。

## 四、指标数据（882×1322 对齐）

指标定义：饱和度=RGB max-min/max 均值；高频=|gray−GaussianBlur(σ1)|.mean；清晰度=Laplacian var；斑驳=GaussianBlur(σ15).std。

| 方案 | 饱和度 | 高频噪点 | 清晰度 | 斑驳 |
|---|---|---|---|---|
| 原图 | 0.054 | 1.90 | 263 | 36.8 |
| 别人效果（参照） | 0.202 | 1.02 | 45 | 59.1 |
| 去斑驳→修脸→上色 | 0.339 | 1.92 | 103 | 33.1 |
| +平滑σ3.0 | 0.376 | 1.10 | 15 | 33.2 |

放大方式对比（2x 原尺寸高频）：lanczos4 = 0.70，RealESRGAN_x2 = 1.61。
SCUNet 降噪：原图 1.93 → PSNR 版 1.55（清晰度 272→245）/ GAN 版 1.54（清晰度 230）。

**关键结论**：
1. 上色 + 去斑驳已达标（饱和度 0.339 超参照，斑驳 33 低噪）。
2. 高频噪点（1.92 vs 参照 1.02）根因：enhance_with 放大是 **lanczos4 插值**（非 AI 超分、不压噪、带 ringing）；修脸只动人脸框不管背景噪点。逐步骤：1.90 → 去斑驳 1.52 → 2x 放大加回 1.90 → 上色 1.92。
3. 这张图的"噪点"主要是**结构性颗粒/霉斑纹理**（非随机噪点），SCUNet 保护结构所以只能降到 1.55；参照的 1.02 是强平滑抹颗粒的代价（清晰度仅 45）。

## 五、折痕/霉斑诊断（当前图）

- Canny 边缘占比 0.059；长直线（折痕候选）259 条；暗斑像素（局部暗>30）0.119；高频噪点 1.9。
- 无法仅靠数据区分「折痕」与「衣物纹理」、「霉斑」与「自然阴影」，需人工看图确认。

## 六、关键技术决策

1. **MNN 唯一引擎**：DDColor 用 MNN 而非 ONNX runtime（后者对拍偏差 41 级，MNN 仅 0.60 级）。
2. **压噪与放大分离**：RealESRGAN_x2 不压噪（实测高频反升），压噪独立接 SCUNet，放大独立接 RealESRGAN。
3. **Moebius 端侧不可行**：Sana 架构 + flash-linear-attention + lambda-networks + VAE encoder/decoder(3 ONNX) + DDIM 多步，MNN 转不了；且它是 inpainting（有 mask 才有用），不是折痕/霉斑检测器。
4. **端侧填洞选 SAP + LaMa**（全 CNN 可量化），替代 Moebius；Moebius 仅留服务端/PC 大块缺失档。
5. **SCUNet/LaMa/SAP/RealESRGAN 均走 HF**（modelscope 无这些学术模型）；DDColor 走 modelscope（modelscope 优先原则）。

## 七、Rust 代码改动（已落，编译通过）

1. `native/src/image_ops.rs`：`gray_to_rgb`、`resize_bilinear_1c`、`lab_to_bgr`、`bgr_to_lab_l`。
2. `native/src/lib.rs`：`Infer` trait 加 `fn ddcolor`；高层 `pub fn colorize(...)`；C ABI `restore_engine_colorize`。
3. `native/src/engine.rs`：`MnnEngine` 加 `ddcolor: Option<MnnModel>`；`create()` 加载 DDColor.mnn（缺失降级）。
4. `native/src/photo_restore.rs`：`--colorize` 开关（只上色，`px.swap(0,2)`）。

## 八、备份与脚本

- 原版权重 + 转换脚本 + MNN 产物全部备份在 `backend/experiments/`（按模型分目录），总览见 `backend/experiments/README.md`（来源 URL、下载命令、转换步骤、许可证、Rust 集成注意事项、对拍记录）。
- 转换脚本（均可重跑）：`RealESRGAN/{export_onnx,convert_mnn}.py`、`SAP/{export_onnx,convert_mnn}.py`、`SCUNet/convert_mnn.py`、`LaMa/convert_mnn.py`。
- SAP 架构代码备份在 `backend/experiments/SAP/detection_models/`。

## 九、当前状态与下一步

**已完成**：DDColor（上色）、RealESRGAN（放大）、SCUNet（压噪）、SAP+LaMa（划痕/折痕）全部接入 MNN 并对拍通过；修脸模型（RestoreFormer++/CodeFormer/GFPGAN/OSDFace）此前已就位。端侧管线组件全部齐全。

**下一步（未做）**：Rust 集成。
1. `engine.rs` 加 `scunet`、`sap`、`lama`、`realesrgan` 四个 `Option<MnnModel>` 字段 + `Infer` trait 对应方法。
2. `image_ops.rs` 加 SCUNet tile 切块、SAP 灰度归一化+sigmoid+阈值 mask、LaMa 填洞、RealESRGAN 2x 放大。
3. `lib.rs` 串管线（霉斑→划痕→放大→修脸→上色→锐化），`photo_restore.rs` 加各环节 CLI 开关。
4. 验证：完整管线输出高频噪点、清晰度、饱和度、斑驳四指标，对照参照值（1.02/45/0.202/59.1）。

## 十、Rust 集成（已完成）

**日期**：2026-01（会话接续）。**改动文件**：`native/src/{engine.rs, lib.rs, image_ops.rs, bin/photo_restore.rs}`。

### 改动清单
1. `lib.rs` `Infer` trait 加 4 方法：`scunet` / `sap_scratch` / `lama` / `realesrgan`。
2. `engine.rs` `MnnEngine` 加 4 字段（`Option<MnnModel>`）+ 实现 + `create()` 加载（缺失降级 None）。
   - SCUNet：256×256 tile（pad 0 无 overlap），输入 `image`/输出 `denoised`。
   - SAP：输入 `input` 1ch [-1,1]，输出 `output` logits→sigmoid。
   - LaMa：输入 `image`(BGR/255) + `mask`(1ch 0/1)，输出 `output`（已 [0,255]，不乘 255）。
   - RealESRGAN：输入 `input` RGB [0,1]，输出 `output` 2x。
3. `lib.rs` 高层：`denoise` / `scratch_prob` / `inpaint` / `upscale_realesrgan` / `inpaint_scratch`（阈值 0.4 + dilate×2 + >15% 熔断）+ `up2x`（RealESRGAN 优先，失败回退 lanczos4）+ `RestoreOptions` + `restore_pipeline`（①霉斑→②划痕→④放大+⑤修脸→⑥上色→⑦锐化）。
4. `image_ops.rs` 加 `dilate_gray`（3×3 max）+ `unsharp_mask`（USM sigma=1.0 amount=0.5 threshold=4）。
5. `photo_restore.rs` 加 `--denoise` / `--scratch` / `--realesrgan` / `--sharpen` 开关；任一开启走 `restore_pipeline`。
6. 4 个 MNN 拷入 `models/`：`scunet.mnn`、`sap_scratch.mnn`、`lama.mnn`、`realesr_x2.mnn`。

### 关键坑
- **SAP cat 错误**：SAP UNet 下采样 4 次要求输入 16 倍数；按比例缩放 902×1306→177×256（非 16 倍数）触发 `concat size not match`。修复：固定 256×256（与 Python 验证一致）。
- SCUNet 整图 SIGSEGV，必须 tile（256×256）；resize 输入后输出 shape 自动更新，无需显式 resize 输出。

### 验证（对拍）
- SCUNet：Rust 高频 1.93→1.53，Python 1.55；逐像素对拍差异 0.49（PSNR≈54dB，MNN 多线程浮点误差）。
- RealESRGAN：2x 高频 1.69（Python torch 1.61）。
- SAP+LaMa：填洞生效（cat 修复后 mask 区被填）。
- 完整管线（`--denoise --scratch --realesrgan --sharpen --colorize`）：饱和度 0.286（超参照 0.202）、高频 3.88（**超标**，参照 1.02）、清晰度 742（超参照 45）、斑驳 26.8。

### 遗留（管线策略，非集成 bug）
高频 3.88 超标根因：RealESRGAN x2plus 是增强细节型（高频反升 1.93→1.69），结构性颗粒被当纹理放大；SCUNet 保护结构只能降到 1.53，叠加修脸/上色后噪声放大。参照值 1.02/45 是「强平滑抹颗粒」的代价。下一步需在放大前加更强的结构性颗粒抑制（或换轻噪 RealESRGAN 档）。

## 十、Moebius 补细节（PC 档 Python，端侧跳过）

- 日期：2026-12-23
- 结论：划痕修复用 Moebius（mask 引导 inpainting）明显优于 LaMa 填充；上色后饱和度 0.217 贴参照 0.202（LaMa 版 0.310 偏高 50%），且无 LaMa 填充接缝伪影。

### 依赖链（全部跑通）
- clone `backend/experiments/Moebius/`（hustvl/Moebius）；`model_lib/__init__.py` 注释 `unet_gla`（仅训练用，推理不需要 fla）。
- diffusers 0.27.2→0.38.0；transformers 5.27.1→4.44.2（diffusers 0.38 要 hub<2.0，transformers 5.x 要 hub>=2.4，冲突；4.44.2 兼容，勿再升 transformers）。
- 新装 einops 0.8.2 / timm 1.0.32 / accelerate 1.16.0 / omegaconf 2.4.0。
- 兼容 hack（脚本开头，import diffusers 前）：transformers 4.44 无 `Dinov2WithRegisters*`（diffusers 0.38 的 autoencoder_rae.py 会 import），补 stub 类绕过。

### 三个关键坑（已修）
1. VAE 必须用 PixelHacker 的（`backend/experiments/PixelHacker_vae/`，167MB），scaling_factor=0.13025（不是 SD 的 0.18215）。用 SD vae 会 latent 尺度错位，输出全黑。
2. Lambda 层只吃正方形输入：`vanillaλ.py` 用 `int(sqrt(n))` 反推 h=w，非正方形 latent 崩（如 64×88 → sqrt(5632)=75 ≠ 88）。修复：resize 短边 512 → pad 到 64 倍数正方形。
3. paste 在原分辨率做：Moebius 内部 512 分辨率 paste 再放大回 1804 会把好区糊掉；改成外层 `gen×mask + 原图×(1-mask)`（mask 高斯软边 σ3），非划痕区 100% 保持。

### 推理链（`backend/moebius_detail.py`，已定稿）
- `build_removal_model(config, 20)`（UNet2DLambdaDWConvMixFFNConditionModel_prune_down_mid_up_block_8x8，in_channels=9）→ `load_removal_model(model, ft_ffhq/diffusion_pytorch_model.bin, cpu, f32)`。
- VAE=AutoencoderKL(PixelHacker)；scheduler=DDIMScheduler(beta_start=0.00085, beta_end=0.012, scaled_linear, 1000, clip_sample=False)。
- `pipe(images, masks, image_size=512, strength=0.99, num_steps=20, guidance_scale=4.5, paste=False)`；mask 来自 SAP（灰度[-1,1] 256²，sigmoid 阈值 0.4 + dilate×2）。
- 设备：Mac CPU float32（0.2B 参数 + 20 步约 4 分钟）；MPS 未测，Lambda 网络部分 op 可能不支持。

### 指标（四指标口径不变）
| 版本 | 饱和度 | 高频 | 清晰度 | 斑驳 |
|---|---|---|---|---|
| 参照 target | 0.202 | 1.02 | 45 | 59.1 |
| σ2.0+LaMa+上色 | 0.310 | 1.54 | 192 | 38.3 |
| σ2.0+Moebius+上色 | 0.217 | 0.88 | 36 | 37.5 |
| σ2.0+Moebius+上色+USM0.3 | 0.217 | 0.90 | 45 | 37.5 |

- 划痕区局部高频：原始 1.09 → LaMa 4.72（填充伪影）→ Moebius 0.48（平滑皮肤）。
- 划痕区高亮白线(>180)占比：20.3% → 7.2%。
- USM（`unsharp_mask` 逻辑，sigma=1.0 threshold=4.0）amount=0.3 时清晰度精确匹配参照 45（Rust 管线默认 0.5 会过锐到 51）。
- 斑驳 37.5 低于参照 59.1 是 σ2.0 平滑的设计结果（抹大尺度明暗波动），非 bug。

### 产物
- `output/final_moebius_sharp.png`（最终：上色+锐化）、`output/final_moebius.png`（上色未锐化）、`output/final_moebius_before_color.png`（上色前）。
- `output/final_compare_sharp.png`（参照|未锐化|锐化 全图对比）、`output/moebius_vs_lama.png`（划痕区 400×400 三版对比）。

### 遗留
- 端侧（Rust/MNN）无 Moebius，划痕仍走 LaMa；Moebius 是 PC 档 Python 增强步骤。
- 清晰度 36→45 靠 USM amount=0.3 补齐；若后续要更接近参照的斑驳 59.1，需在 SCUNet σ 上做取舍（σ 越小斑驳越高但噪点越多）。

## 2026-12-24 · SCUNet "Rust bug" 排查结论（反转：无 bug）

### 结论
- **Rust SCUNet 推理无 bug**。此前会话判定的"Rust 高频 1.63 vs Python 0.92 差异"是**错误基准**：那个 Python 0.92 是 MNN Tensor 布局错乱（`Tensor_DimensionType_Tensorflow` 即 NHWC 声明，却喂 `rgb01.transpose(2,0,1)` 的 NCHW 数据）产生的伪影，不是正确降噪结果。
- 本日志 §128 早已记录正确对拍：**Rust 1.53 ≈ Python 1.55，逐像素差异 0.49（PSNR≈54dB）**，与本次复测一致。

### 证据（2026-12-24 复测）
- ONNX ground truth（`scunet_color_real_psnr.onnx`，onnxruntime CPU）单 tile 256×256：输出 vs 输入差 **0.0067**（0-1 尺度）。
- Rust `Infer::scunet` 同一 patch：输出 vs 输入差 **0.0067**。二者逐元素一致。
- MNN 四种「数据布局 × 维度声明」组合，仅「NCHW 数据 + Caffe(NCHW)」得 0.0067（与 Rust、ONNX 一致），其余三种（含 Tensorflow 声明）得 0.12–0.15 的**伪降噪**。
- scunet.mnn 输入维度类型 = **Caffe_C4(NC4HW4)**，标准 NCHW 喂入即正确；C=3 时 NCHW 与 NC4HW4 前 3 通道排列一致，Rust `write_f32` 直写无错位。

### 根因澄清
- `models/scunet.mnn` 来自 `scunet_color_real_psnr.onnx`（σ=15 PSNR 版），**保护结构、不抹颗粒**，对 input_new 高频仅 1.93→1.53（target 尺寸 1.78→1.50），是模型特性非 bug。
- 历史"σ2.0"强平滑（高频 0.88–0.95，清晰度 36）是**临时脚本产物**（脚本已丢失），与 scunet.mnn 不同源，非 SCUNet σ=15 可复现。σ2.0 的强平滑等效量级约 GaussianBlur σ1.5–2.0（高频 0.91/0.71）。

### 处置
- 已清理 `engine.rs` scunet 与 `bin/scunet_probe.rs` 的临时 debug 代码，编译通过（仅既有 1 warning）。
- 待定：是否保留 `bin/scunet_probe.rs` 作调试工具；σ2.0 降噪脚本需重建或改用 GaussianBlur σ≈1.5 替代（若坚持要参照的 0.95 高频）。

## 2026-12-24 · CodeFormer 弃用 + MODNet 闭环 + 模型懒加载

> 锚定：`/Users/xuxingwang/AI/photo_restore/`（未 git init，无 commit）；改动文件 `native/src/{lib.rs, engine.rs, image_ops.rs}`、`native/src/bin/photo_restore.rs`；编译 `cargo build` 通过（仅既有 1 warning：`restore_engine` 非 camelCase）。

### ① CodeFormer 放弃（用户定案）
- 用户明确：历史记录 CodeFormer 效果完全打不过 GFPGAN 和 RestoreFormer，不做集成。
- 已核实三张对比图存在：`/tmp/cmp_CodeFormer.png`、`/tmp/cmp_GFPGAN.png`、`/tmp/cmp_RestoreFormer++.png`（均 1297×1920）。
- `models/CodeFormer.mnn`（360MB）保持未接入。

### ② MODNet 人像 mask 闭环（已写入，编译通过）
- **用途**：给「衣服破损染色」与「锐化」做人物白名单（人物 vs 背景二分，替代 SCHP 20 类）。
- 接入点：
  - `lib.rs` `Infer` trait 加 `fn modnet(rgb_neg11) -> Option<Vec<f32>>`（512×512 alpha 单通道）。
  - `engine.rs` 加 `modnet: Option<MnnModel>` + 推理方法（输入 `input` 1×3×512×512，输出 `output` 1×1×512×512）。
  - `lib.rs` `colorize`：DDColor 上色得 l/a/b 后先 `lab_to_bgr` 合成彩色 → resize 512 → BGR→RGB → [-1,1] → `modnet()` 得 alpha → resize 回原尺寸得 `person_mask`；返回类型改 `Option<(Vec<f32>, Option<Vec<f32>>)>`（bgr + mask）。
  - `image_ops.rs` `colorize_refine` 加第 7 参 `person_mask`：破损判定（chroma<12 && L>75）加 `person_mask.map_or(true, |m| m[i] > 0.5)`，只在人物内做。
  - `image_ops.rs` `unsharp_mask` 加 `person_mask`：只锐 mask>0.5 像素，背景保持原图。
  - `restore_pipeline` 保存 person_mask 并传给 sharpen；`restore_engine_colorize` / `bin/photo_restore.rs` 适配新返回。
- **关键前提**：MODNet 训练数据是彩色人像，喂灰度图输出全 0，必须喂 DDColor 上色后的彩色图。

### ③ 模型按阶段懒加载（已写入，编译通过）
- `engine.rs`：`MnnEngine` 模型字段全部 Option 化 + 加 `model_dir`；新增 `ModelKind`（Face/Denoise/Scratch/Colorize/Upscale 五阶段）+ `load`/`unload`；`create` 不再预加载任何模型（只校验目录存在），缺失模型在对应阶段推理时降级返回 None。
- `lib.rs`：`Infer` trait 加 `load`/`unload`（默认空实现）；`restore_pipeline` 按阶段 load → 用后立即 unload（Denoise→SCUNet；Scratch→SAP+LaMa；Face→RetinaFace+GFPGAN/RF+++ParseNet+OSDFace；Upscale→RealESRGAN；Colorize→DDColor+MODNet）。
- **顺带修字段顺序 bug**：`MnnModel` 原声明 `session` 在前、`interp` 在后，但 Rust 逆声明序 drop 会先 destroy interp 再 release_session，release 时 interp 指针已悬垂（use-after-free），导致 unload 时 MNN 底层内存不释放。已改为 `interp` 在前、`session` 在后，使 session 先 release、interp 后 destroy。

### ④ 实测发现的两个问题（待解决）
1. **MODNet 整图检测率过低**：整图 resize 512 后每张脸仅约 50×60（原图 902×1306 放大 2× 后 1804×2612 再缩 512），MODNet 检测不到人物。实测：
   - 修脸+上色图（`/tmp/rust_pipeline_modnet.png` 1804×2612）整图跑 MODNet：alpha>0.5 占比 0.41%，7 张脸只检测到 1 张（bbox 589,946,197,196）。
   - 同图逐脸 patch 放大 512 再跑：4/7 张脸检测到（上色未修脸图 5/7）。
   - **结论**：整图跑 MODNet 不可用，需「RetinaFace 脸框 → 身体扩展 → 分块跑 MODNet → 拼接」，或改用 RetinaFace 框 + 身体估计。**未改，待定方案。**
2. **修脸内存 23.5GB 异常**：懒加载改造后实测（`/usr/bin/time -l` maxrss）：
   - `--denoise`（SCUNet）0.98GB 正常；`--colorize`（1× 上色）40MB；`--sharpen`（走修脸 enhance_with）**23.5GB**。
   - 单脸（300×400）22.9GB vs 7 脸（902×1306）23.5GB，几乎与脸数量/图尺寸无关 → 固定开销。
   - 对照 Python MNN：RetinaFace 902×1306 推理 1.01GB、GFPGAN 512×512 推理 2.45GB，合计约 2.5GB；Rust 侧 23GB 异常。
   - **定位中**：非懒加载引入（懒加载前 create 全量 4.2GB + 推理临时，量级应相当），是 `enhance_with` 既有问题；待分阶段 RSS 采样定位到具体暴涨步骤。

### ⑤ 后续待做（pending）
1. ~~定位 `enhance_with` 修脸 23.5GB 内存来源~~ → **已定位并修复**（见下节）。
2. ~~解决 MODNet 整图检测率低~~ → **已按方案 1 落地分块 MODNet**（见下节）。
3. 数值验证 MODNet 限定后的破损染色（对比「无 mask 47.2% 全图过触发」→「有 mask 只人物区域」）。
4. 待用户定：σ2.0 降噪方案（真强降噪 vs GaussianBlur σ≈1.5 妥协）、`bin/scunet_probe.rs` 去留。

## 2026-12-24 · MODNet 分块人像 mask 落地（方案 1）

- **改动**（`native/src/lib.rs`）：
  - 新增 `enhance_with_boxes(...) -> (Vec<f32>, Vec<[f32; 4]>)`，返回 2× 坐标系下 RetinaFace 通过 `eye_dist >= 5.0` 过滤的人脸框 `[x1, y1, x2, y2]`；`enhance_with` 保持签名不变。
  - 新增 `colorize_with_faces(..., face_boxes: Option<&[[f32; 4]]>)` 与 `modnet_tiled(...)`；`colorize` 保持签名不变。
  - 分块策略：以每个脸框向左右扩展 `1.2 * fw`、向上 `0.8 * fh`、向下 `4.5 * fh`（覆盖头发/肩颈/上身衣物），裁切 resize 512 跑 MODNet 后按逐像素 `max` 拼回整图 `person_mask`；无有效人脸框时退回整图 MODNet。
  - `restore_pipeline` 改为调用 `enhance_with_boxes` 并将 `face_boxes_2x` 传入 `colorize_with_faces`。
- **编译验证**：`cargo build --manifest-path native/Cargo.toml` 通过（仅既有 1 warning）。
- **待测**：真机/本地带 `--colorize --sharpen` 实测分块 mask 覆盖率与破损染色占比（对应 #3）。

## 2026-12-24 · `MnnModel` drop 顺序 SIGSEGV 修复 + 全管线端到端跑通

- **根因**：此前误以为 Rust 结构体按逆声明序 drop，将 `MnnModel` 改为 `interp` 在前、`session` 在后。实际 Rust 按**声明顺序（自上而下）** drop，导致 `unload(ModelKind::Face)` 时先销毁 `interp` 再 release `session`，触发 use-after-free SIGSEGV（exit 139）。
- **修复**：`native/src/engine.rs` 将 `MnnModel` 字段改回 `session` 在前、`interp` 在后。
- **端到端验证**：
  - 命令：`photo_restore --input /tmp/input_new.jpg --output /tmp/rust_pipeline_tiled_modnet.png --colorize --sharpen`
  - 结果：**exit 0**，输出 `/tmp/rust_pipeline_tiled_modnet.png`（1804×2612），耗时 `52.19s`，peak memory footprint **4.93 GB**（`4926821104` bytes，较此前 22.74 GB 下降约 17.8 GB）。

## 2026-12-24 · 边缘青色条纹门控修复 + `--scratch --denoise` 实测

- **边缘青色条纹根因与修复**（`native/src/image_ops.rs`）：
  - `colorize_refine` 原先无条件执行 `a -= 12.0`、`b -= 4.5 * upper`，导致中性白/灰扫描边框被偏移为青色。
  - 改为按色度平滑门控：`strength = ((chroma - 2.0) / 8.0).clamp(0.0, 1.0)`，边框（`chroma <= 2`）保持中性，有色区域（`chroma >= 10`）维持完整校正。
  - 单测 `colorize_refine_respects_person_mask` 通过（1 passed）。
- **全管线 v2 实测**：
  - 命令：`photo_restore --input /Users/xuxingwang/AI/photo_restore/input/input_new.jpg --output /tmp/rust_pipeline_v2.png --colorize --sharpen --scratch --denoise`
  - 结果：**exit 0**，耗时 `65.17s`，peak memory footprint **7.02 GB**（`7020796600` bytes）。
  - 视觉结论：
    - 左右与顶部**青色边条已完全消除**。
    - `--denoise`（SCUNet）轻微压平了颗粒且保留了五官细节。
    - `--scratch` 当前的硬阈值 `L > mean+std → mean` 降亮在右前男孩眼周与背景霉斑处产生了**明显的平灰轮廓补丁**，不适合直接开启；后续应排除人脸区域并改为软过渡或 LaMa inpainting。

## 2026-12-24 · 路线 2（Rust MNN + 本地 Qwen-Image-Edit-2511 MLX）完整落地与对比定案

### ① Rust MNN 引擎收尾修复
- `native/src/bin/photo_restore.rs`：
  - 独立修脸分支补充 `eng.load(restore_core::engine::ModelKind::Face)` / `Osdface` 及对应 `unload`（修复懒加载改造后单跑修脸直接回退 `lanczos4` 的问题）。
  - 新增 `--save-face-boxes <path>` 参数，导出 RetinaFace 检测到的 2× 坐标系人脸框 JSON（供 `Stage 3` 精确对齐回贴）。
- `native/src/lib.rs`：`modnet_tiled` 增加 RetinaFace 人脸框兜底保护（强制写入 `person_mask=1.0`）；撤回 `image_ops.rs` 中基于不稳定 MODNet mask 的背景高斯模糊。
- `LaMa / SAP` 实测结论：`lama.mnn` 在当前 Rust 调用路径下 mask 区域输出棋盘花屏噪点，`sap_scratch.mnn` 易将暗色眉毛/眼睛/嘴唇误判为划痕；重度 40% 脱膜缺损不再依赖像素级填洞，改由大模型语义补全。

### ② 本地 MLX `Qwen-Image-Edit-2511 q4` 调优实测（Apple M4 Pro · 48 GB）
- 运行环境：`.venv-qwen`（`mflux==0.25.0`, `mlx==0.32.5`, `mlx-metal==0.32.5`）。
- 权重：`fcreait/Qwen-Image-Edit-mflux` `q4/`（**25 GB**）→ `models/qwen-edit-q4/q4/`；4 步蒸馏 LoRA `lightx2v/Qwen-Image-Edit-2511-Lightning`（**576 MB**）→ `models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors`。
- 关键踩坑与对比：
  1. 误传 `--base-model qwen-image-edit`（2509 配置）跑 2511 权重，28 步 `37m02s`（29.28 GB），整图颗粒未收敛。
  2. 修正为 `--base-model qwen-image-edit-2511`（28 步 `37m42s`，29.17 GB）：清晰度大增，但泛化中文 prompt 导致奶奶从坐姿变成站姿且多画绿帽。
  3. 切换**精确英文 prompt（明示坐姿与无帽约束）+ 4 步 Lightning LoRA**（`6m15s`，36.37 GB）：速度提升 **6×**，坐姿与帽子归属完全正确。
  4. 增加 **`--no-bake-lora`**（`6m30s`，**30.13 GB**）：吃满 100% LoRA 更新（消除烘培量化损失 43% 的 warning），内存降低 **6.24 GB**，纹理更干净。

### ③ Stage 1 人脸三方案同场对比 + 融合定案
在同一张 Qwen 底图上回贴原图人脸（`input/input_new.jpg`）：
- `RestoreFormer++`（`32s`）：在重度霉斑老照片上保留过多原图脏点，排第三。
- `GFPGAN`（`32s`）：干净顺滑但放大略偏蜡感，左后女孩嘴角与中间小男孩脸颊有轻微残留，排第二。
- `OSDFace`（`1m16s`）：皮肤质感真实自然、白点与脸颊划痕清除最彻底，排第一。
- **`60% OSDFace + 40% GFPGAN` 融合（定案最强）**：二者共享同一套原图 RetinaFace 对齐坐标，像素级融合**零重影**，兼具 `OSDFace` 真实皮肤质感与 `GFPGAN` 眉眼清晰度。

### ④ Stage 3 回贴脚本打磨（`scripts/paste_faces.py`）
- `cv2.matchTemplate` 逐脸局部对齐，消除 Qwen 轻微位移（实测最大偏移 24 px）。
- `make_oval_mask` 内部核心区强制 `1.0` 实心平台（`--blend 1.0`），仅最外圈皮肤羽化，彻底杜绝双层眼/鼻/嘴重影。
- 对人脸区内 Qwen 的 `a`/`b` 色度通道做 `GaussianBlur(25, 9.0)` 平滑，消除眼睑蓝边与嘴唇/鼻翼橙边并保持暖肤色一致。
- 去掉过度 `bilateralFilter` 磨皮并加入极轻胶片颗粒（`σ=1.1`）。

### ⑤ 自动化与解耦脚本
- `scripts/run_route2_pipeline.py`：一键串联 `Stage 1（可配 --osd-weight）→ Stage 2（可配 --steps 4/8）→ Stage 3`，支持单张与 `--input-dir` 断点续跑批量处理。
- `scripts/fix_faces_fallback.py`：独立云端 API 成片人脸兜底工具（不依赖 Qwen/MLX，约 1.5 分钟），仅在云端成片人脸走样时使用。
- 结论：**原图直接喂云端 API 效果上限最高**（避免前序小模型伪影干扰）；纯本地重度破损走路线 2 三阶段全流程。

### ⑥ 纯 Rust Stage 3 收口与模型目录脚本（追加）
- `native/src/face_paste.rs`：纯 Rust 实现 `blend_bgr`、`find_best_offset`、`make_oval_mask`、`paste_faces_bgr`（单测 **3 passed**，零 Python/OpenCV 依赖）。
- `native/src/bin/photo_restore.rs`：新增 `--base <底图> --boxes <boxes.json> [--blend 1.0] [--trim-border 8]` 纯 Rust 回贴模式，实测 <1s 输出 `output/input_new_rust_stage3.png`（1760×2560）。
- `scripts/setup_models.sh`：预设 `models/{mnn,qwen-edit-q4,loras,raw}/` 目录与 `--check`/`--download-qwen`/`--download-lora`/`--convert-mnn` 脚本，实测缺失 0 项。

### ⑦ `lama.mnn` 探针定位、GUI Mask 编辑器与 FP32 策略（2026-12-25 追加）
- `native/examples/lama_probe.rs`：纯灰图 `0.5` + 中心白洞 mask 实测：
  - `mask` 外区域精准输出 `127.500`（Rust 输入/输出缩放正确）；
  - `mask` 内区域输出交替 `0.0 / 255.0` 棋盘格（根因是 `models/lama.mnn` fp16 转换下 LaMa FFT/FourierUnit 算子溢出）。
- `native/src/lib.rs`：`inpaint()` 补充 `mask512` 严格二值化（`>= 0.5 ? 1.0 : 0.0`），并改为仅合成 `mask` 区域，防止非 mask 像素被污染。
- `app/src/main.rs`：新增交互式 Mask 编辑器（`编辑 Mask` 开关、`画笔`/`橡皮擦`、笔刷大小 `8..=80`、`清空`、`保存 Mask` 输出 `<原图>_mask.png`），`cargo check --manifest-path app/Cargo.toml` 通过。
- `scripts/convert_all_mnn.sh`：将 **`lama`** 与 **`DDColor`** 设为强制 **FP32** 转换（不加 `--fp16`），其余模型维持 `--fp16`。

### ⑧ 终极纯本地流水线定案（2026-12-25 追加）
- **新增组件**：
  - `scripts/segment_human_masks.py`：`SegFormer-B2`（`mattmdjaga/segformer_b2_clothes`，~109 MB）生成像素级 `face`/`clothes`/`bg`/`damage` 四层 Mask。
  - `native/examples/realesr_run.rs`：纯 Rust + 本地 `models/realesr_x2.mnn` 执行 2× 超分（实测 `896×1296 → 1792×2592` 仅 **`13s`**）。
  - `app/src/main.rs` & `app/src/backend.rs`：按阶段分组 UI、`自动初稿`、`点选删块`（自动命中顶层可见色块）、`面部增强修复` 开关（局部对称补损 + 亮度/对比度匹配）、`4步加速(LoRA)`/`28步标准(无LoRA)`、多行 Prompt、双图参考图、`tqdm` `\r` 实时日志底栏。
- **关键实测结论**：
  - `lama.mnn` 与 `DDColor.mnn` 均已确认是 FP32；`lama.mnn` 棋盘格为 MNN 运行时对 FFT/FourierUnit 算子的兼容 bug。
  - `FLUX.1 Kontext q4`（`9.61 GB`，`20.49 GB` 峰值 MLX，`42s/it`）直接修原图会严重漂移人脸与构图，但作为 **`Qwen → Stage 3` 之后的精修 pass**（`896×1296`，`12 步`，`guidance 2.5`，仅 `8m52s`）可彻底洗平背景并保持 7 人身份与坐姿 100% 锁死。
  - `RealESRGAN` 2× 超分（`13s`）显著提升全局锐度与织物平滑度；自动选块高频布纹移植（`<1s`，严格排除 `face` mask 与高色度格子衬衫）作为可选锦上添花步骤。
- **固化最终纯本地流程**：
  `Stage 1（OSDFace 60% + GFPGAN 40% + 局部对称补损） → Stage 2（Qwen-Image-Edit-2511 q4 4 步 LoRA --no-bake-lora） → Stage 3（纯 Rust 无重影回贴） → Stage 4（FLUX.1 Kontext q4 12 步 guidance 2.5 洗背景） → Stage 5（RealESRGAN 2× 超分） → [可选] 自动选块高频布纹移植`。

## 2026-12-24 · 修脸 23.5GB 内存峰值定位与修复

- **根因**：`ModelKind::Face` 懒加载时无条件加载了 `OSDFace_UNet.mnn`（1.6GB）及配套 `VAE_enc`/`VAE_dec`/`VRE_enc`/`EmbedChange`，即使在 `auto` / `gfpgan` / `restoreformer` 模式下也会触发 OSDFace 的巨大内存分配。
- **验证证据**：
  - 加 `[RSS]` 打点跑 `photo_restore --input /tmp/cmp_GFPGAN.png --output /tmp/rss_test_out.png --sharpen`，日志停在 `after OSDFace_VAE_enc`（即加载 `OSDFace_UNet.mnn` 时），peak memory footprint **22.74 GB**（`22739798544` bytes）。
- **修复**：
  - `native/src/engine.rs`：新增 `ModelKind::Osdface`，将 `self.osdface` 的 load/unload 从 `ModelKind::Face` 拆分出去。
  - `native/src/lib.rs`：`restore_pipeline` 仅在 `matches!(opts.model, EnhanceModel::Osdface)` 时 load/unload `ModelKind::Osdface`。
- **修复后复测**：同一命令 peak memory footprint **5.50 GB**（`5503800360` bytes），下降约 **17.2 GB**（沙箱内因 `Init Metal Error` 在后续阶段 exit 139，非本次内存问题）。
