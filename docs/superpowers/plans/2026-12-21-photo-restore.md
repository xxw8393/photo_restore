# 老照片人脸修复工具 — 实现计划

- 日期：2026-12-21
- 环境：macOS Apple Silicon（Homebrew），Rust 1.100.1，系统 Python 3.15.2（PyTorch 未装）
- 目录：`/Users/xuxingwang/AI/photo_restore/`

## 一、目标与范围

做一个**本地离线**的桌面软件，修复老旧照片中的模糊/破损**人脸**。

- 形态：桌面 GUI（Rust + egui + wgpu）
- 推理：本地离线，Python(PyTorch/MPS) 后端，子进程调用
- 平台：先 macOS，Windows/Linux 后端接口留口子，后续加 CUDA/CPU
- 范围：人脸修复（GFPGAN 起步，效果不达标再上 CodeFormer）；超分后置

## 二、技术方案（已定稿）

```
Rust 外壳 (eframe/egui + wgpu)        推理后端 (子进程 CLI)
────────────────────────────        ──────────────────────────
图片导入 / 预览 / 前后对比            Python + PyTorch(MPS)
任务队列 / 进度 / 取消               GFPGAN（Apache 2.0，可商用）
子进程生命周期管理                    模型本地部署，首次运行下载
```

- 后端模型：GFPGAN v1.4（人脸修复）+ facexlib 的人脸检测（RetinaFace）
- 通信：`std::process::Command` 起 Python CLI，stdout 输出进度/结果 JSON，退出码判成败
- 模型目录：`~/Library/Application Support/photo_restore/models/`
- 后端选型（2026-12-21 定稿）：人脸修复用 PyTorch(MPS) 官方（零转换、效果最好）；超分后置用阿里 MNN（Apache 2.0，Metal/CUDA/Vulkan 官方维护，桌面端比 ncnn 成熟）。两者均通过子进程 CLI 接入，MNN 超分阶段单独验证模型转换可行性。

## 三、项目结构

```
photo_restore/
├── app/                      # Rust GUI 外壳
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs           # eframe 入口
│       ├── ui.rs             # 图片导入、前后对比、任务面板
│       └── backend.rs        # 子进程起停、进度解析
├── backend/                  # Python 推理后端
│   ├── restore.py            # 封装 GFPGAN 推理的 CLI（含 MPS device 处理）
│   └── requirements.txt
├── models/                   # 模型本地部署（gitignore）
└── docs/superpowers/plans/   # 本计划
```

## 四、关键风险与对策

| 风险 | 对策 |
|---|---|
| 系统 Python 3.15 太新，PyTorch 无对应 wheel | 用 uv 建独立 Python 3.12 venv，不碰系统 Python |
| GFPGAN MPS 支持需改 device 逻辑 | restore.py 里统一处理 `device='mps'`，含 fallback CPU |
| facexlib 依赖版本兼容差 | venv 内锁定版本，装失败时按官方 requirements 逐项降级 |
| CodeFormer license 非商用 + 依赖重 | 后置，MVP 只做 GFPGAN |

## 五、里程碑 M1：推理后端跑通（先验证，不写 GUI）

### Task 1: 建独立 venv 并装 PyTorch(MPS) + GFPGAN
**Files:** `backend/requirements.txt`
**Steps:**
1. 检查本机是否有 `uv`；无则 `brew install uv`
2. `uv venv --python 3.12 backend/.venv`
3. 装 `torch`（MPS 版 wheel）+ `gfpgan` + 依赖，锁定版本写入 requirements.txt
4. 验证：`python -c "import torch; torch.backends.mps.is_available()"` 返回 True
**Done when:** venv 内 `import torch` 且 MPS 可用，`import gfpgan` 成功。

### Task 2: 封装 restore CLI
**Files:** `backend/restore.py`
**Steps:**
1. 写 CLI：`--input`（图路径）、`--output`（图路径）、`--model`（默认 GFPGANv1.4）、`--device`（默认 mps）
2. 内部：人脸检测 → 逐人脸修复 → 回贴原图，处理 `device='mps'` 与 CPU fallback
3. stdout 输出 JSON（状态/进度/输出路径），失败非零退出码
4. 下载模型到 `models/`（GFPGANv1.4.pth + 人脸检测权重）
**Done when:** 命令行跑一张含人脸的老照片，输出修复后图片，MPS 加速生效（日志确认 device）。

## 六、里程碑 M2：Rust GUI 壳

### Task 3: eframe 项目骨架 + 图片导入预览
**Files:** `app/Cargo.toml`, `app/src/main.rs`, `app/src/ui.rs`
**Steps:**
1. `cargo new app`，加 `eframe`、`image`、`rfd`（文件对话框）依赖
2. 实现：拖入/选择图片 → 用 egui 纹理显示原图
3. 布局：左侧原图、右侧结果、底部按钮（修复/另存为）
**Done when:** `cargo run` 打开窗口，能导入并显示一张图片。

### Task 4: 子进程调后端 + 前后对比
**Files:** `app/src/backend.rs`, `app/src/ui.rs`
**Steps:**
1. backend.rs：`std::process::Command` 起 `backend/.venv/bin/python restore.py`，异步读 stdout，解析进度 JSON，退出码判成败
2. UI 接上：点「修复」→ 起子进程 → 进度条 → 结果显示在右侧，支持拖滑块前后对比
3. 处理：子进程崩溃/模型缺失时给可读错误提示
**Done when:** GUI 导入图片→点修复→右侧出现修复结果，前后对比滑块可用。

## 七、里程碑 M3：打磨

### Task 5: 模型首次运行下载 + 错误处理
**Files:** `app/src/backend.rs`, `backend/restore.py`
**Steps:**
1. 启动时检查模型文件存在，缺失则从官方源下载并显示进度
2. 网络失败/磁盘不足给出明确错误与重试入口
**Done when:** 全新机器首次运行能自动下齐模型并完成一次修复。

### Task 6: 批处理队列 + 进度
**Files:** `app/src/backend.rs`, `app/src/ui.rs`
**Steps:**
1. 多图排队、顺序执行、逐张进度显示
2. 支持中途取消（杀子进程）
**Done when:** 拖入多张图可批量修复，能逐张看进度并可取消。

## 八、验收总标准

1. macOS 上 `cargo run` 启动 GUI，导入一张老照片 → 点修复 → 本地 MPS 推理 → 显示修复结果。
2. 全程离线，模型本地部署，无云 API。
3. 无 GPU 时自动 fallback CPU 并提示慢。
