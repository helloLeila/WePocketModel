# AirGapDocRAG（WePocketModel 社区 Demo）项目长期归档

> 档案定位：本文件为工程排障与复现档案，所有数据、路径、报错原文与结论均严格取自 2026-12-04 至 2026-12-08 的实际工作记录；记录中未出现的信息统一标注「未提及」，未经实测项标注「未实测」或「待确认」。

---

## 一、术语速查表

| 术语 | 一句大白话（生活类比） | 它在本文里起什么作用 | 出现在哪一节 | 不懂它会卡在哪一步 |
| --- | --- | --- | --- | --- |
| 模型（Model） | 一套学过海量图文知识的“大脑结构图纸” | 指 `WePocketModel`（WePM），负责看图、检索、判别与回答 | 二、四、五、七、九、十 | 分不清“仓库代码”和“可运行的 AI 本体” |
| 权重（Weights） | 灌进“大脑图纸”里的全部记忆参数（动辄数 GB 的大文件） | `WePocketModel1.0-2B` 约 4.5 GB，决定模型真正的识别与回答能力 | 二、五、七（05）、九 | 只克隆代码不下载权重导致无法启动 |
| Checkpoint（检查点） | 某一次训练定格并打包发布的完整权重文件夹 | 本文使用的官方发布包 `WePocketModel1.0-2B` 与 `2B-MLX` | 二、七（05）、九、十一 | 找不到应该传给 `--model` 的目录 |
| 推理（Inference） | 已经学成毕业的“大脑”开始做题干活的过程（只读权重不修改） | 本系统所有的向量编码、门控判别与问答生成都属于推理 | 二、四、五、七（03）、十 | 混淆“运行使用”与“重新训练/微调” |
| 显存（VRAM） | 显卡专属的“高速工作台”，工作台够大才能把整个模型摊开 | Linux GB10 运行 2B BF16 约占 5–6 GiB | 二、五、七（03）、九 | 看不懂为什么笔记本或小卡装不下模型 |
| 统一内存（Unified Memory） | CPU 与 GPU 共用同一张大桌面，不用来回搬运数据 | GB10（121 GiB）和 M3 Pro（18 GB）均属统一内存架构 | 二、七（03）、九、十 | 误判 M3 Pro 峰值 9.0 GiB 占用是否异常 |
| OOM（Out Of Memory） | 工作台被彻底堆满，程序被系统强制踢掉 | 本项目 2B 实机未触发 OOM（上游 README 仅记录 16 GiB CPU 加载 2B 时 swap 暴涨）；用于评估内存安全边界 | 一、二、八 | 盲目切换 4B 或同时多开实例导致崩溃 |
| CUDA | 英伟达显卡的专用高速计算通道 | Linux 服务器上 PyTorch 调用 NVIDIA GB10 的底层接口（版本 13.0） | 二、四、七（02/03）、九 | 装错 CPU 版 PyTorch 导致跑不出 GPU 速度 |
| 依赖（Dependencies） | 做菜前必须配齐的锅碗瓢盆（第三方软件包） | 本 Demo 零额外 Web/向量库依赖，仅用官方推理依赖 + 标准库 | 二、四、五、七（09）、九 | 环境缺包报 `ModuleNotFoundError` |
| Token | 模型读写文字或图像时的“最小计数砖块” | 控制视觉输入压缩量（MGVB）与回答输出长度上限（`--max-new-tokens`） | 四、五、七（03）、十 | 看不懂 MGVB 压缩 `-41.8% ~ -54.5%` 的意义 |
| VLM（视觉语言模型） | 同时长了“眼睛”和“嘴巴”，能看图并说话的模型 | WePM 本质是改造后的多模态 VLM（仅处理图和文，无语音/视频） | 四、五、七（03） | 误以为模型支持语音或视频输入 |
| RAG（检索增强生成） | 考试时先翻书找到对应页，再照着书本原文写答案，不靠死记硬背 | 本系统的核心架构：先找相关文档页，核对后再看图生成带页码的回答 | 二、四、五、七（01-04） | 不理解为何还要建向量索引而不是把全库图一次性塞给模型 |
| Embedding / 向量 | 把一句话或一张图浓缩成一串坐标数字，意思越像坐标越近 | Stage 1 将每页图和查询词转成 1024 维数字用于快速初筛与截图反查 | 四、五、七（01）、九、十 | 无法理解“相似度 `sim`”和“向量稀释”怎么回事 |
| MRL（套娃表征学习） | 像套娃一样可以按需截短的向量（如从 2048 维截成 1024 维仍好用） | 本文选用 `1024d` 平衡精度与本地缓存体积 | 四、七（01）、九 | 看不懂 `--embedding-dim 1024` 的含义 |
| E-slot / J-slot | 同一个模型脑子里专门划出的“记特征格子”和“做判断题格子” | WePM 用 `E-slot` 出向量、`J-slot` 免解码直接出概率判断 | 四、五、七（01-03） | 无法理解单模型如何同时做检索、精排和生成 |
| MGVB（多粒度视觉瓶颈） | 快递打包压缩袋：把一张高清图压成固定数量的“视觉砖块”且保留关键字 | 将 1440×810/1280×720 页面从 880–992 个视觉 Token 压至 512 个 | 四、七（03）、十 | 看不懂 `MGVB -48.4%` 与密集小字扫描件限制 |
| `noul` / `choice` / `score` | WePM 的三种现成“选择题答题卡”：是非题、多选题、打分题 | `noul` 做逐页相关性门控，`choice` 做路由与入库自动分类，`score` 做 L0–L3 证据评级 | 四、七（01-03）、十 | 看不懂门控阈值 `0.50` 和拒答日志里的各项分数 |
| Cross-Encoder（交叉编码器） | 把问题和整张页面摆在一起“面对面逐字核对”的精排方式 | Stage 2a 用 WePM `J-slot (noul)` 对初筛候选页逐页精排纠错 | 四、七（01/03） | 分不清初筛相似度 `sim` 与精排门控分 `gate` 的区别 |
| BM25 / RRF | BM25 是“按字面关键词精确查字典”；RRF 是把“看图排名”和“查字典排名”合二为一的计分法 | 与 5 区域视觉向量融合，防止 `10.88.10.10` 这类角落字符被漏召回 | 四、七（01） | 不理解为什么纯看图搜 IP 容易排靠后 |
| BF16 / FP32 / INT4 | 记录权重数字的精细度：FP32 最细最占空间，BF16 折中，INT4 压缩最狠 | GB10 与 M3 Pro 实测均用 BF16；PyTorch 与 MLX 的 BF16 微小数值差引发临界分值差异 | 二、七（02）、十、十一 | 看不懂同一模型在 GB10 得 >0.50、M3 Pro 得 0.4971 的原因 |
| MLX / Metal | 苹果芯片（M1/M2/M3/M4）专属的 AI 计算框架与底层显卡引擎 | M3 Pro 上零 PyTorch 运行 `WePocketModel1.0-2B-MLX` 的核心后端 | 二、四、七（02/03）、九、十 | 在 Mac 上盲目折腾 PyTorch MPS 或被多线程 Metal 崩溃卡住 |
| GGUF | 面向 CPU 运行的轻量量化模型打包格式（通常配合 llama.cpp） | 代码已通过 `UniModelGGUF` 接线但未实机测试 | 二、八、九、十一 | 误以为仓库里的 GGUF 路径已经过实测 |
| SSH 隧道（端口转发） | 在本机和远程服务器之间挖一条加密地下管道，把远程网页映射到本机端口 | 本地浏览器通过 `127.0.0.1:7860` 访问远程 GB10 上的 Web 界面 | 七（07）、九 | 服务器明明启动了却在本地打不开网页或报 `Connection refused` |
| `tmux` | 服务器上的“防断电后台房间”，关掉 SSH 窗口后房间里的程序继续跑 | 让 `app.py serve` 在会话退出后持续常驻监听 `7860` | 七（07）、九 | 每次断开 SSH 就导致服务死掉 |
| NDJSON / 流式推送 | 做好一道菜就端上一道（每行一个 JSON），不用等满汉全席全做完再上桌 | `/api/ask-stream` 实时回传 `recall -> decide -> done` 三个真实阶段数据 | 四、七（10）、十三 | 看不懂前端如何实时刷新召回页码和 J-slot 分数 |
| OOXML | 微软 Office（`.pptx`/`.docx`）的标准内部压缩包 XML 格式 | 手工拼装 XML 缺规范字段导致 WPS 打不开，需经 LibreOffice 规范化重导出 | 七（08） | 排查不了“为什么 PowerPoint/LibreOffice 能开但 WPS 打不开” |
| Pillow / `poppler` / LibreOffice | 分别是 Python 读图库、PDF 转图片工具集、无头办公软件转换器 | 实现离线自动把 `.pdf`/`.pptx`/`.docx` 拆成页面图片并提取原生文本 | 七（08）、九 | 上传 SVG/PDF/PPTX 时触发解码失败或拆页不可用 |
| SHA-256 | 给每个文件内容算出的唯一“数字指纹”，改一个像素指纹就变 | 本地向量索引缓存键，文件内容不变时二次启动 `<0.01s` 秒级加载 | 四、七（03）、九 | 找不到向量缓存为何能跨重启命中以及何时失效 |
| Fork / PR / Issue / Rebase | Fork=抄一份副本到自己名下；Issue=先发帖立项；PR=交作业请求合并；Rebase=把自己的改动平整搬到最新官方底座上 | 腾讯仓库要求先提 `[DEMO]` Issue 获确认后再从 Fork 发 PR | 二、七（06/10）、十一 | 跳过 Issue 直接发 PR 被打回，或改了上游根文件导致冲突 |
| `PYTHONPATH` | 告诉 Python“去哪些额外文件夹找代码模块”的环境变量 | 跑上游 `inference/test_runtime_contracts.py` 必须设 `PYTHONPATH=inference` | 七（09）、九 | 跑上游契约测试报 `ModuleNotFoundError: No module named 'checkpoint'` |
| Preflight 校验（前置校验） | 飞机起飞前先查油量和舱门，有问题当场停飞，不升空后再返航 | `app.py` 在加载 25 秒大模型前先校验文件存在性与图片可解码性 | 七（09）、十三 | 传错路径或坏图要白等 25 秒才报错 |
| PyTorch / Transformers | Python 圈最主流的深度学习框架与大模型加载库 | Linux GB10 运行 `WePocketModel1.0-2B` 的核心软件底座（`torch 2.10.0` + `transformers 5.3.0`） | 二、七（02）、八、九 | 在 Linux 与 macOS MLX 之间混淆该装哪一套运行环境 |
| MPS（Metal Performance Shaders） | PyTorch 针对苹果芯片提供的 GPU 后端接口 | 上游 `UniModelTransformers` 明确不支持 `mps`，故 Mac 放弃此路径改走 MLX | 八 | 在 M 系列 Mac 上徒劳尝试 `--device mps` 报不支持错误 |
| OCR（光学字符识别） | 把图片里的文字扫描转成纯文本的传统外挂工具 | 常规文档方案需额外挂 OCR；本系统靠 WePM 直读像素，无需外部 OCR | 四、七（10） | 分不清“先 OCR 转文字再检索”与“多模态直接看图检索”的差异 |
| ViT（视觉 Transformer） | 多模态模型里专门负责“看图片并切块编码”的视觉眼睛模块 | M3 Pro 上单页 `1440×810` 图像走一次 ViT 约 `1.8–2.0s`，是门控耗时的物理瓶颈 | 七（03） | 看不懂为何 M3 Pro 逐页门控比文本检索慢数十倍 |
| Prompt（提示词） | 交给大模型干活时的指令文案与格式要求 | 决定短词查找是否完整作答、是否标注 `[Page N]`、以及门控严格程度 | 四、七（01） | 遇到裸词复读或门控偏严时不知从何调整 |
| DLP（防泄密） | 企业防止机密文件外发的拦截审查体系 | 早期曾设独立 Tab 4「JEV 定密与防泄密台」，因靠概率判断站不住脚而被放弃 | 七（10）、八 | 误以为 2B 模型概率输出可直接替代确定性企业 DLP 网关 |
| CLI / API / HTTP / URL | CLI=命令行操作；HTTP=网页通信协议；API=程序接口地址；URL=网址链接 | `app.py` 提供 CLI，`server.py` 暴露本地 HTTP API（`/api/ask` 等） | 四、七（04/09）、九、十三 | 分不清“命令行直接跑”和“浏览器调本地接口”的区别 |
| JSON / Base64 / Canvas / SVG / PNG / JPEG | JSON=结构化数据格式；Base64=把二进制文件编成纯文本传；Canvas=浏览器画布；SVG=矢量图；PNG/JPEG=常见位图格式 | 前端用 Canvas 把 SVG 转为 PNG 再以 Base64 JSON 上传；README 效果图压为 JPEG | 七（08/10）、九、十三 | 上传 SVG 报无法识别图片时找不到原因 |
| TLS / SSL / NAT / Xet | TLS/SSL=网络加密握手协议；NAT=公网中转地址映射；Xet=Hugging Face 大文件加速存储接口 | 代理下载权重时遇 SSL 断流、SSH 公网中转易 NAT 假死、国内拉权重遇 Xet 429 限流 | 七（05/07） | 下载模型或连 SSH 隧道断线时分不清网络层故障点 |
| `venv` / `aarch64` / `keyring` / `trace` / `CDP` | `venv`=隔离的 Python 虚拟环境；`aarch64`=64 位 ARM 处理器架构；`keyring`=系统密码钥匙串；`trace`=单次查询的完整诊断记录；`CDP`=控制无头浏览器的调试协议 | 隔离 CUDA/MLX 环境、识别 GB10 主机架构、排查 `gh` 多账号串号、记录评测与自动截屏 | 二、七（06/10）、九、十三 | 混用虚拟环境或排查多账号 403 时找不到凭据存放在哪 |
| 余弦相似度（`sim`） | 衡量“两段意思有多像”的分数，范围 0 到 1，越靠近 1 越像 | Stage 1 粗排与局部截图反查原件的核心打分指标 | 四、七（01/04）、十 | 分不清 `sim=0.69` 和门控概率 `gate=0.32` 哪个代表“确认相关” |
| 作用域（Scope） | 搜索框当前允许翻找的“文件抽屉范围”（全部 / 中文 / 英文 / 已上传） | 控制检索覆盖哪些文档页；上传后若被锁死在 `uploaded` 会屏蔽内置页 | 七（04）、十 | 明明库里有这页却搜不到，找不到被谁过滤掉了 |
| 多跳（Multi-hop） | 一道题的答案分散在两页以上，必须把几页信息拼起来才能答全 | 如 `cross_page_compare` 需同时结合 Page 7 显存与 Page 10 续航 | 七（02）、十 | 不理解为什么跨页对比时单页门控容易把第二页误杀 |
| 光栅化（Rasterization） | 把代码画出来的矢量图（SVG）或 PDF/PPT 拍成由像素点组成的普通图片 | 前端把 SVG 转 PNG、后端把 PDF/PPTX 转图片后模型才能“看图” | 七（08）、九 | 上传矢量图或文档时不明白为什么要先转成图片 |
| 竞态（Race Condition） | 两个程序抢同一份资源（如端口号），谁慢半拍就撞车失败 | `tmux kill-session` 后不等 1 秒立刻重启导致新旧进程抢 `7860` 端口失败 | 七（07）、九 | 看不懂为什么同一条启动脚本有时能起有时秒退 |
| 冷启动 / 热启动 | 冷启动=第一次从硬盘完整读文件，较慢；热启动=缓存里已有现成数据，极快 | M3 Pro 冷加载 `4.80s`/热 `1.62s`；冷建库 `53.1s`/缓存命中 `0.007s` | 四、七（03）、十 | 把首次建库耗时误当成以后每次启动都要等那么久 |
| 端到端（End-to-End） | 从你按下回车提问开始，到最终答案完整出来为止的全程总耗时 | 衡量用户真实等待时间（GB10 `3.2–5.3s` vs M3 Pro `14.2–36.7s`） | 四、七（03）、十 | 只看单步 `0.1s` 向量召回而误判整体响应速度 |
| 回归测试 / 契约测试 | 回归测试=改完 Bug 后把老题重跑一遍防改坏；契约测试=官方自带的底层接口体检 | 本项目每次提交前跑 `7/7` 离线单测 + `4/4` 上游运行时契约测试 | 二、七（01/09）、九 | 改完一处修好新问题却悄悄把旧功能或官方接口改坏 |
| 硬编码（Hardcode） | 把某个具体数值或特例直接写死在代码里，不留配置余地 | M3 Pro 遇 `0.4971` 时拒绝为单题写硬编码补丁，改为开放阈值参数并如实记录 | 七（02）、八 | 为了凑单次测试通过率把通用系统改坏 |

---

## 二、项目速览

- **安装的模型**：
  - Linux 端：`tencent/WePocketModel1.0-2B`（来源：Hugging Face `Tencent/WePocketModel` 官方发布；格式：Transformers BF16，约 `4.5 GB`；本机下载时的具体权重 commit 哈希：**未提及**，上游 `embedding-dimensions` 文档曾提及同仓不可变 revision（通俗说：锁定在某个历史时刻、永远不会变动的版本编号）`68d8975772f76ea053ce9f696e47b185d51936b4`）。
  - macOS 端：`tencent/WePocketModel1.0-2B-MLX`（来源：Hugging Face 官方 `-MLX` 仓库，内含官方 `runtime/`；格式：MLX BF16，权重 `4.47 GB`；具体 commit 哈希：**未提及**）。
- **运行环境**：
  - **环境 A（主力开发与 GPU 实测）**：主机 `gx10-a9b2`（Ubuntu Linux `6.17.0-1014-nvidia aarch64`），`NVIDIA GB10`（CUDA Capability `12.1`，`121 GiB` 统一内存），驱动 `NVIDIA-SMI 580.142`，`CUDA 13.0`，`Python 3.12.3`，`torch==2.10.0+cu130`、`torchvision==0.25.0`、`transformers==5.3.0`、`huggingface-hub==1.22.0`、`accelerate==1.14.0`、`safetensors==0.8.0`、`Pillow==12.3.0`、`pillow-heif==1.1.1`、`numpy==2.2.6`。
  - **环境 B（Apple Silicon 跨端实测）**：`Apple M3 Pro`（11 核 CPU `5P+6E` / 14 核 GPU，`18 GB` 统一内存），`macOS 26.6.2 (25G83)`，`Python 3.13.4`，`mlx 0.32.4` / `mlx-vlm 0.8.1` / `transformers 5.24.1`（独立环境，零 PyTorch）。
- **做的 Demo**：`AirGapDocRAG`（位于 `demos/airgap-doc-rag/`），基于单个常驻 WePM 模型的纯离线办公文档多模态检索引擎，支持多区域视觉 + 原生文本混合召回、J-slot 免解码精排/路由/零解码拒答/入库自动贴标、局部截图反查原件、双页 V1/V2 版本比对与单页表格转 Markdown。
- **当前进度**：代码已基于上游最新 `origin/main`（`131053c8`）单提交干净整理（36 个文件严格位于 `demos/airgap-doc-rag/`），通过 7/7 离线单测 + 4/4 上游契约测试与双端实机验证，已推送至 Fork `helloLeila/WePocketModel` 分支 `feat/airgap-doc-rag`（Commit `b029afb2cd0ab399d97b88d64a43dd4a5cf32e5b`），并已用 `helloLeila` 提交上游 `[DEMO]` Issue `#24`（`https://github.com/Tencent/WePocketModel/issues/24`），**当前处于等待维护者确认、尚未发 PR 阶段**。

---

## 三、阅读路线

- **完全不懂技术的读者**：按顺序读 **一（术语速查表）→ 五（背景扫盲）→ 四（用途与闪光点）→ 十（Demo 实例）→ 十一（当前状态与下一步）**；可跳过 **七（问题主线）中的代码原理段、九（环境与安装）与十三（文件索引）**，遇到陌生名词直接对照文内解释框或回翻第一章。
- **有技术基础的工程师 / 后续接手排障者**：直接读 **二（项目速览）→ 七（问题主线）→ 八（放弃的方案）→ 九（环境与安装）→ 十二（问题速查表）→ 十三（文件索引）**；无需通读 **五（背景扫盲）**。
- **只想看结论与进度的读者**：只读 **二（项目速览）、四（系统用途与闪光点）、十一（当前状态与下一步）** 这三节。

---

## 四、这个系统是什么、用途、闪光点

### 1. 系统是什么与具体用途
`AirGapDocRAG` 是一个部署在本地机器上、运行期完全断网的办公文档检索与核验工具。它把用户本地的 `.pdf` / `.pptx` / `.docx` 或文档图片拆成逐页图像，仅驻留一个 `WePocketModel` 实例，承接三类具体任务：
- **离线文档检索与原图核验（Tab 1：`检索与核验`）**：
  - 输入：本地文档库（内置 11 页中英文样例 + 用户随时上传的 PDF/PPTX/DOCX/图片）+ 自然语言问题、两字短词（如 `拓扑`、`换屏`）或角落网段 IP（如 `10.88.10.10`）。
  - 输出：带可点击 `[Page N]` 标签的中文/英文事实回答、右侧同步联动的高清原图（支持左右拖拽分栏与 `150%` 放大）、以及单模型三阶段实时流式进度与评分条；若文档库中无依据，直接输出拒答原因并跳过文本解码。
- **局部截图反查原件与双页版本比对（Tab 2：`截图溯源与对比`）**：
  - 输入：被裁掉标题与页码的局部表格/架构图截图（或任选库内两页，如 V1 价格表 vs V2 双十一调价单）。
  - 输出：定位出的源 `.pptx/.pdf` 文件名、具体页码与余弦相似度（通俗说：画面有多像的 0–1 分数，越近 1 越像）；或两页之间的逐项价格与审批门槛差异说明。
- **单页结构化提取与上传自动贴标（Tab 3：`单页提取` + 左侧上传）**：
  - 输入：指定单页文档图像，或拖入新的 `.pdf` / `.pptx` / `.docx` 文件。
  - 输出：结构化 Markdown 表格、规则条款清单或摘要；新导入页面自动获得 `价格配置表` / `网络拓扑图` / `数据统计图` / `条款与制度` / `排期计划表` 语义分类标签（通俗说：按页面内容意思自动归类贴的标签）。

### 2. 闪光点（问题 + 对比 + 实测证据）

1. **单份 4.5 GB 权重替代四模型拼接，MGVB 压缩视觉 Token 同时保留细粒度可读性**
   - 解决的具体问题：常规离线图表/表格 RAG 必须同时加载 OCR、视觉 Embedding、Cross-Encoder Reranker 与 VLM 四套独立模型，显存占用高且切换复杂。
   - 相比常规做法的优势：仅加载 1 次 `WePocketModel1.0-2B`（~4.5 GB）常驻，共享同一视觉编码器与语言主干；内置 MGVB 将单页原生视觉 Token 固定压至 `512` 个，不依赖外部 OCR 即可直读表格单价、拓扑连线与红章文字。
   - 证据支撑：GB10 与 M3 Pro 实测 MGVB 稳定压缩 **`-41.8% ~ -54.5%`**（中文 1440×810 页 `992 -> 512`，英文 1280×720 页 `880 -> 512`）；在无外部 OCR 下，GB10 对价格表（P1）、拓扑图（P2）、销量柱状图（P3）、盖章保修页（P4）均一次答准关键数字（`4,999/4,200 元`、`10.10.0.1`、`4,800 台 / 40%`、`580 元`、`30% -> 10%`）。
2. **5 区域重叠分块视觉向量 + 原生文本 BM25 RRF + 自适应 J-slot 精排，解决整图稀释与小字漏检**
   - 解决的具体问题：只给整页算 1 个全局向量时，页面角落的网段 IP 或 2 字短词特征会被整页画面稀释，导致初筛排名靠后甚至误拒答。
   - 相比常规做法的优势：每页拆为「整图 + 4 个 64%×64% 重叠象限」5 视图编码（按 SHA-256 增量缓存，通俗说：给每页图算唯一数字指纹，图没改过就直接复用旧结果），与零依赖原生文本 BM25 做 RRF 融合（通俗说：把“看图排名”和“字面查字典排名”按名次倒数相加合并），再由 `J-slot (noul)` 逐页看图精排并在初筛未过门控时自动扩窗复核（通俗说：前 4 页全没过关时自动再往后多看 4 页复查）。
   - 证据支撑：GB10 全库实测搜 `拓扑` 命中 P2（`gate=97.5%`）、搜 `10.88.10.10` 命中 P2（`gate=96.7%`）、搜 `苏晴` 实现初筛 `#2 -> 精排 #1 ↑1` 提拔；局部拓扑裁剪图 `0.169s` 以 `99.6%` 相似度锁定源 `.pptx · 第 2/3 页`。
3. **J-slot 免解码三头联动（`noul / choice / score`）+ 无依据短路拒答，遏制幻觉且省去多余前向**
   - 解决的具体问题：传统 VLM 靠 Prompt 拼接 JSON 判断相关性和是否拒答，既耗费解码时间又容易格式不稳定或强行编造答案。
   - 相比常规做法的优势：`J-slot` 单次前向零 Token 解码（通俗说：模型把图和题扫一眼就直接出概率分数，不需要一个字一个字往下生成）即输出校准概率；当所有候选页均未过 `noul` 门控且未强制生成时，直接短路（通俗说：立刻踩刹车结束）跳过路由、充分度评估与文本生成。
   - 证据支撑：GB10 搜「食堂下周三菜单」扩窗复核 8 页后最高仅 `0.5%`、M3 Pro 复核最高 `0.18%`，均以 **`0.0s` 解码耗时**直接拒答；优化后单测验证 `decide_route_s == 0.0`、`decide_score_s == 0.0`、`generate_s == 0.0`；导入 2 页 V2 调价 PPTX 自动贴标 `[价格配置表 / 排期计划表]`。
4. **零额外框架依赖 + Linux NVIDIA CUDA 与 macOS Apple Silicon MLX 双端实机验证**
   - 解决的具体问题：上游已有社区 Demo 多局限在单平台（如仅 Apple Silicon MLX 或仅 CPU），部分依赖 FastAPI/FAISS 等外部框架。
   - 相比常规做法的优势：纯 Python 标准库 HTTP 服务 + `/api/ask-stream` 实时流式推送（通俗说：每做完一个阶段就立刻把结果推给页面，不用干等全程结束）；同一份代码按权重目录自动路由 Transformers 或 MLX（零 PyTorch，内置单线程 Metal 串行队列——通俗说：给苹果显卡配一个单人窗口排队机，防止多线程同时抢显卡闪退）。
   - 证据支撑：GB10（CUDA BF16）黄金 9 题 **`9/9`** 命中（`3.2–5.3s/题`）；M3 Pro 18 GB（MLX BF16）冷加载 **`4.80s`**、热加载 **`1.62s`**、缓存建库 **`0.007s`**、峰值内存 **`~9.0 GiB`**、默认阈值 **`8/9`** 命中（唯一临界项 P7 `0.4971` 调 `0.45` 恢复）；离线单测 `7/7` + 上游契约测试 `4/4` 全过。

---

## 五、背景扫盲（汇总）

> 注：本节使用最粗颗粒度串联全局，不引入未解释的概念；具体术语的就地解释方框亦随其首次出现在后续章节中给出。

1. **这个模型是干什么的**：`WePocketModel` 是腾讯开源的一个轻量级看图说话智能体（只处理图片和文字，不处理语音和视频），专门为了塞进个人电脑、手机等本地设备运行而设计。它最大的特点是“一脑三用”——同一套大约 4.5 GB 的记忆文件，既能把图片和问题浓缩成特征坐标用来快速翻找，又能直接做“相关不相关 / 选哪条路 / 证据够不够”的选择题打分，还能直接看图写出带出处的文字答案。
2. **为什么装它要配置环境**：从 GitHub 下载下来的只是一堆“操作说明书”（代码），真正干活需要三样东西配齐——能跑说明书的 Python 运行环境、负责把计算任务交给显卡加速的翻译层（在英伟达显卡上是 PyTorch + CUDA，在苹果 M 系列芯片上是 MLX）、以及从网上单独下载下来的 4.5 GB 记忆文件（权重）。此外，如果想直接拖入 PDF 或 PPT 文件，还需要本机装好把它们一页页转成图片的转换工具。
3. **整个系统大致经过哪几步**：
   - **准备阶段（建库）**：把 PDF/PPT/图片拆成单页，每页切出“整页 + 4 个重叠局部区域”算出数字特征存进本地缓存，并顺手提取文档里的原生文字；如果是新上传文件，还会让模型自动给每页贴上“价格表 / 拓扑图 / 条款制度”等分类标签。
   - **查找与核对阶段（召回 + 精排）**：用户输入问题或关键词后，先同时按“图片特征”和“文字字面”快速挑出最像的几页，再让模型逐页看高清原图打分核对（没过及格线会自动扩大范围再查一轮）。
   - **裁决与输出阶段（路由 + 生成或拒答）**：如果确认所有页都不相关，立刻停止并告诉用户“库里没依据”，绝不硬编；如果确认有依据，决定单页直答还是跨页对比，最后照着过关的原图写出带 `[Page N]` 页码链接的答案。

---

## 六、时间线索引

- **2026-12-04 04:02–04:26 UTC**：研读 `Tencent/WePocketModel` 仓库结构与 Demo 规范，确认 GB10 硬件环境，选定离线文档多模态 RAG 方向。
- **2026-12-04 04:27–05:36 UTC**：搭建 `.venv` 环境，排障并完成 `WePocketModel1.0-2B` 权重下载，实现首版单模型常驻 Demo、CLI、HTML 报告与本地 Web 服务，实机跑通 GB10。
- **2026-12-04 05:41–08:38 UTC**：打通 SSH 隧道访问与 `tmux` 常驻；补齐 SVG 上传、双语切换、PDF/PPTX/DOCX 离线拆页、局部截图反查原件与 WPS 兼容 PPTX 生成；自查素材合规性。
- **2026-12-04 08:38–09:44 UTC**：启用新 GitHub 账号 `helloLeila` Fork 仓库；重构规范目录为 `demos/airgap-doc-rag/`（分支 `feat/airgap-doc-rag`）；砍掉鸡肋的 Tab 4「JEV 定密台」，将 J-slot 能力回归检索精排与入库自动贴标，推送初版提交 `20889a3`。
- **2026-12-05 – 2026-12-07 19:26 UTC**：重写高可读性星辰办公本 Pro 样例集；上线 5 区域分块 + 原生文本 BM25 RRF + 自适应扩窗 + 单页删除；连续迭代去除界面“AI 模板味”、上线完整模型规格栏、`/api/ask-stream` 实时流式推送与可拖拽高清预览；拉取上游最新 `main`（`131053c8`）核实与 `photo-finder` 无重复；补拍并嵌入实机效果图，切换 `gh` 账号为 `helloLeila` 推送 Rebase 后提交 `6fcea19`。
- **2026-12-08 03:57–06:35 UTC**：按维护者评审视角补齐 6 项规范（`app.py` 加载前前置校验、`.gitignore`、英文主图、已实测/未实测区分、下载与网络说明），推送 `66cffc1`；新增 Apple Silicon MLX 零 PyTorch 适配与单测，推送 `f5d082a`。
- **2026-12-08 09:05–13:00 UTC**：在 Apple M3 Pro 18 GB 完成 9 题 MLX 实测并合入双端对比表（`98cbbf5`）；修复 `engine.py` 拒答多余视觉前向、新增 `run.sh`、补充 WePM 架构详解与完整安装步骤（`b029afb`）；使用 `helloLeila` 正式提交上游 `[DEMO]` Issue `#24`。

---

## 七、问题主线

> 排序规则：按工程重要性与排查难度由高到低编号（`01` 至 `10`），不按时间顺序。每个问题均为固定五段，且首次出现的关键术语附有就地解释方框。

---

### 问题 01｜单向量稀释 + 门控提示词过严导致短词与角落小字误拒答及单字复读

**一句话白话版：搜页面里的两字短词或角落 IP 编号时，系统明明翻到了正确那一页，却因“整页大杂烩向量把小字冲淡”和“裁判太死板”把正确答案直接拦下拒答了。**

> **术语就地解释｜Embedding（向量）& Cross-Encoder（交叉编码器）**：Embedding 是提前把每页图片单独压成一串坐标数字，搜的时候拿问题坐标去比距离，速度快但细节容易被稀释；Cross-Encoder 则是把问题和整张图摆在一起现场逐字核对，精度高但慢。本系统先用 `E-slot` 做 Embedding 初筛，再用 `J-slot (noul)` 做 Cross-Encoder 复核。

1. **卡点**
   - 当时在 Web 端对已入库的架构图和网络拓扑图测试短词与细粒度实体搜索：预期输入「江苏」「拓扑」或角落服务器 IP「10.88.10.0 / 10.88.10.10」时直接命中对应页面并给出完整中文解释。
   - 实际出现三类故障：
     - 搜「江苏」被拒答，界面原文：`Abstained — the local document deck does not contain verified evidence to answer this question. All top-3 retrieved pages fell below the noul evidence gate threshold (0.50); highest relevance was Page 7 (0.32). Inspected: Page 7 (sim=0.69, gate=0.32), Page 4 (sim=0.46, gate=0.01), Page 1 (sim=0.44, gate=0.04).`
     - 搜子网 IP `10.88.10.0` 时，包含该 IP 的拓扑图页在整图单向量初筛中掉到第 4 名。
     - 放行裸关键词（如 `10.88.10.10`、`拓扑`）后，生成阶段只吐出极短的复读词，不解释该 IP/拓扑在图里的具体作用。
2. **当时的判断**
   - 看到「江苏」日志中 `Page 7 (sim=0.69, gate=0.32)` 与第二名 `Page 4 (sim=0.46, gate=0.01)` 的悬殊差距，先**排除了“模型看不懂中文”和“Stage 1 召回失效”**——因为初筛已把 `Page 7` 排到绝对第一，`gate` 也是其他页的 32 倍。
   - 进而怀疑卡在两层：① `noul` 门控提示词按“是否能回答完整问句里的具体数字”编写，遇到 2 字裸关键词时模型认为“这不是一个带明确答案的问题”，只给到 `0.32` 而未达固定 `0.50` 门槛；② 对角落网段 IP 排第 4，判断是单张 `1440×810` 整图只压缩成一个 `1024d` 向量导致局部小字表征被整页版面稀释（通俗说：整页内容太多，角落几个小字的特征被平均摊薄了）；③ 裸词复读则判断是生成 Prompt 直接把“用户问题：10.88.10.10”丢给 2B 模型，缺乏“请解释该关键词在图中的角色与规则”的指令引导。
3. **验证**
   - 检查 `engine.py` 中 `_retrieve()`、`_gate_batch()` 与 `_generate_answer()` 的实现，确认每页仅存 1 个全局向量、无词面融合、无扩窗机制，且生成 Prompt 未区分完整问句与短词查找。
   - 改造后在 GB10 实机 `scope=all` 跑短词与 IP 回归测试：`"拓扑"` 命中 P2（`gate=97.4%`→`97.5%`）、`"10.88.10.10"` 命中 P2（`gate=96.7%`，输出完整中文拓扑解释）、`"换屏"` 命中 P4（准确答出 `580 元`）、`"苏晴"` 触发 J-slot 精排从 `#2 -> #1 ↑1`；同时越界查询（如「食堂下周三菜单」）仍保持 `< 0.5%` 拒答，证明既解决漏检又未破坏防幻觉底线。
4. **解法**
   - 检索层从“单张整图向量”升级为**多区域 5 视图 `E-slot` 索引**（`TILE_BOXES`：整页 + 4 个 `64%×64%` 重叠象限，每页取全图与最佳局部块相似度最大值），并与零依赖的**原生文档文本/元数据中英文 BM25** 通过 RRF（倒数秩融合）合并排序，从根本上消除小字稀释与纯视觉精确字符失准。
   - 门控层升级为**自适应级联扩窗**（通俗说：初筛前 4 页全没过关时，自动再往后多审 4 页复查）+**短词相对校准**（通俗说：对 `<=12` 字短词，若第 1 名比第 2 名高出 `>= 2.2` 倍且不低于 `0.22` 就放行，避免误杀）；同时在拒答卡片提供“仍基于最高分页强制回答”按钮。
   - 生成层识别短词查找模式（长度 `<=16` 且不含疑问词），自动改写为“完整说明该关键词/数值在图中的具体含义、核心指标与关联规则并标注 `[Page N]`”的提示，并结合中文页面特征锁定中文输出。
5. **回看**
   - 重来时，在设计文档检索的第一天就应把“整图多区域分块 + 词面 BM25 RRF + 短词/长问句双模板”作为默认基线，并且验收用例从一开始就必须包含 2 字短词和 1 个角落 IP，而不只测完整长问句。

---

### 问题 02｜跨页多跳对比回退单页，以及 M3 Pro MLX 下的 BF16 临界分值回归

**一句话白话版：需要同时看两页才能对比的问题，第二页只含一半信息导致单页打分没过及格线被扔掉；换到苹果 M3 上跑时，第一页又因为显卡小数点尾数差了 0.0029 卡在及格线外。**

> **术语就地解释｜BF16（Brain Float 16）& `choice` 路由**：BF16 是一种用 16 位二进制存小数的压缩格式，不同芯片（英伟达 CUDA vs 苹果 MLX）底层乘法累加顺序略有差异，会导致概率在小数点后第三位轻微波动；`choice` 是 WePM 的多选决策头，用于在“单页直答 / 跨页对比 / 拒答”之间判别。

1. **卡点**
   - 运行英文跨页对比黄金题 `cross_page_compare`（需结合 Page 7 显存对比与 Page 10 电池续航对比），预期路由为 `cross_page_compare` 并同时引用 `[7, 10]`。
   - 实际出现两次卡点：
     - **GB10 阶段**：虽然 `J-slot choice` 已给出 `cross_page_compare` 高概率（`63.7%`），但第二页 Page 10 单页 `noul` 仅 `0.236`（低于 `0.50`），被 Stage 2a 提前淘汰，导致只剩 1 页而回退为 `single_page_qa`。
     - **M3 Pro MLX 实测阶段**：同一题在第 8 题输出 `Route: abstain ❌（期望 cross_page_compare）| P7 noul=0.4971，差 0.3 个百分点没过 0.50`，日志原文：`Abstained — all 6 inspected candidates below gate; highest Page 7 (0.50)、Page 10 (0.23)、Page 11 (0.16)。`
2. **当时的判断**
   - 对 GB10 回退单页，首先**排除了“模型不知道要跨页”**——因为 `choice` 头已经判对了 `cross_page_compare (63.7%)`。问题根源在于多跳问题的天然结构：单看任意一张子页都只能回答一半问题，单页二分类门控 `noul` 必然压低第二页分数，用严格的 `0.50` 硬切会把互补页误杀。
   - 对 M3 Pro 的 `0.4971`，对照其余 8 题在两端的 `noul` 分数（P1 `98.8%` vs `98.9%`、P2 `91.7%` vs `91.8%`、P3 `97.7%` vs `97.7%`、P4 `95.9%` vs `95.6%`、P6 `98.6%` vs `98.5%`、P9 `95.7%` vs `95.4%`），**排除了 MLX 适配层图像预处理错误或管线逻辑 Bug**——所有高置信度页面两端误差均在 `0.1%–0.3%` 以内，正是这 `0.3%` 左右的 BF16 跨后端数值差把刚好卡在 `0.50` 边缘的 P7 推到了 `0.4971`。
3. **验证**
   - GB10 加入互补页挽救逻辑后重跑 `cross_page_compare`，成功命中 `cross_page_compare` 并引用 `[7, 10]`（总耗时 `5.26s`）。
   - M3 Pro 上对比全部 9 题 trace，确认 8/9 题与 GB10 结论完全一致（含两题越界拒答 `0.0018` / `0.0387`），且 P7（`0.4971`）与 P10（`0.23`）相对排序完全正确；调至 `--gate-threshold 0.45` 即可恢复跨页合成路径（注：M3 上调整阈值重跑的实测输出未单独贴出，按用户分析结论记录，具体重跑耗时**待确认**）。
4. **解法**
   - 在 `engine.py` 中建立**`choice` 信号驱动的多跳互补页挽救机制**（通俗说：题目答案拆在两页里，当只有 1 页过了严格 `0.50` 门控，但路由头明确判断需要跨页对比且第 2 名页面也有 `>= 0.20` 局部证据时，把这页配对页拉回来一起交给模型看）。
   - 对 M3 Pro 的 `0.4971` 边界现象，不在代码里做针对单题的硬编码 hack（通俗说：不为这一道题强行写死特例补丁），而是在中英文 README 与 `[DEMO]` Issue 中如实记录为 `8/9`（`gate=0.50`），并将跨后端 BF16 边界敏感性写入「已知限制」，指引用户可通过 `--gate-threshold 0.45` 处理临界跨页召回。
5. **回看**
   - 以后做跨端（CUDA vs MLX）评测时，第一眼就应比对各题原始 `noul` 概率差值，区分“结构性偏差（差 >5%）”还是“BF16 浮点边界抖动（差 <0.5%）”，能几秒内定性而不必怀疑推理适配层写错。

---

### 问题 03｜Apple M3 Pro 端到端偏慢、Metal 路由抖动与拒答链路多余视觉前向

**一句话白话版：M3 Pro 跑一题要 16~36 秒（比 GB10 慢约 4 倍），顺藤摸瓜还揪出代码里一个真毛病——明明所有页面都没过关、注定要拒答，程序还是白跑了两遍看图打分再把结果扔掉。**

> **术语就地解释｜ViT 视觉前向 & Metal 调度抖动**：每次把一张高清图片送进模型“看一遍”，都要运行一次视觉编码器（ViT 前向）；Metal 是苹果 GPU 的底层调度器，当内存接近上限（如 18 GB 内存里模型占 9 GB）并与浏览器等后台应用争抢时，单次任务可能被临时换页或降速，造成耗时突增。

1. **卡点**
   - M3 Pro 18 GB 上跑完 9 题 `eval` 后，模型加载极快（冷 `4.80s` / 热 `1.62s`），但单题端到端耗时达 `14.2s–36.7s`（均值 `20.5s`），11 页 5 视图冷建库 `53.141s`；其中第 6 题 `single_page_kpi` 出现 `Timing: total=36.687s (gate=7.447s route=17.427s gen=6.279s)`，第 9 题 `out_of_scope_abstain` 达 `30.000s (gate=20.912s route=4.369s gen=0.000s)`。
2. **当时的判断**
   - 拆解各阶段耗时：`embed` 仅 `0.06–0.21s`，`gen` 仅 `4.05–6.28s`，真正的大头是 `gate`（`6.07–20.91s`）与拒答时的 `route`（`2.06–4.56s`）。
   - **排除了“MLX 生成解码慢”和“模型加载异常”**；判断由两层叠加造成：① 物理算力差异——M3 Pro 14 核 GPU 单次处理一张 `1440×810` 幻灯片的 ViT 前向约 `1.8–2.0s`（GB10 仅 ~`0.45s`），逐页门控 4–6 页自然累加到 8–20 秒；`single_page_kpi` 的 `route=17.427s` 与其他同规模单页路由（`1.88–2.19s`）相差 8 倍，判断为 18 GB 内存下（模型峰值 `9.0 GiB`）的偶发 Metal 调度抖动。② **代码层真实冗余**：复查 `engine.py` 第 1091–1129 行发现，当 `verified == []`（所有候选页均低于门控阈值）且 `not force_generate` 时，后续逻辑必然强制令 `final_route = "abstain"`，但此前代码仍执意调用了 `_route_query()` 和 `_score_sufficiency()`，白白多跑了 2 轮完整视觉推理（在 M3 上多耗 4–6 秒，在 GB10 上多耗 ~1 秒）。
3. **验证**
   - 对照 M3 Pro 第 5 题 `zh_abstain`（`route=2.063s`）和第 9 题 `out_of_scope_abstain`（`route=4.369s`），证实这两题 `verified` 为空却依然产生了数秒 `route` + `score` 耗时。
   - 在 `engine.py` 加入无过筛页早退短路后，于 `tests/test_pipeline.py` 新增断言 `self.assertEqual(trace.timings["decide_route_s"], 0.0)` 与 `self.assertEqual(trace.timings["decide_score_s"], 0.0)`，7/7 单测通过，证实拒答路径不再触发任何多余视觉前向。
4. **解法**
   - 在 `engine.py` 中增加**门控零命中早退短路**：当 `not verified and not force_generate` 时，直接跳过 `_route_query()` 和 `_score_sufficiency()`，置 `final_route = "abstain"`、`route_sec = 0.0`、`score_sec = 0.0`、`suff_level = 0`，实现真正的“门控未过即止损”。
   - 针对 M3 Pro 物理带宽限制，不在默认精度上强行降质，而在 README 中如实给出耗时分布剖析，提示笔记本端可将 `--top-k` 调至 `2–3` 按比例提速；同时保留 `--mlx-quantize-bits 4` 作为未实测可选省内存开关。
5. **回看**
   - 每条流水线写完后应立即画一张“每次调用会触发几次视觉编码”的账单表，重点审查“失败/早退分支有没有把前面已经算出但注定丢弃的分支也执行了”。

---

### 问题 04｜作用域静默锁死与“未入库附件”导致的误拒答

**一句话白话版：用户搜库里明明有的「拓扑」和页面上看到的「报销标准」却全部变拒答——前者是前端上传文件后偷偷把搜索范围锁死在“仅新上传”，后者是测试附件还在“待导入抽屉”里根本没点入库。**

1. **卡点**
   - 故障 A：用户上传/导入新文档后，在搜索框输入「拓扑」（内置 Page 2 就是内网拓扑图），系统却只查了新上传的 2 页并报错：`已拒答 — 当前素材库未通过证据门控验证。前 2 页召回结果均未达到 noul 门控阈值（0.50），最高分为 Page 13（0.03）。（已检查：Page 13 (sim=0.57, gate=0.03), Page 12 (sim=0.57, gate=0.01)...）`
   - 故障 B：用户在界面左侧看到《员工差旅住宿与报销标准.pdf》，直接输入「报销标准」或「差旅报销标准」，结果全部变成拒答。
2. **当时的判断**
   - 故障 A 中，日志明确写着 `前 2 页召回结果... Page 13, Page 12`——整个库有 13 页却只查了 2 页，立刻**排除了模型检索失效**，直接定位到前端 `scope` 过滤逻辑：检查 `workbench.html` 发现 `uploadFiles()` 和 `importPresetOffice()` 成功后把 `currentScope` 静默改成了 `"uploaded"`，导致内置的 Page 1–11 被全部屏蔽。
   - 故障 B 中，直接调用在线服务 `/api/state` 核对当前已索引页面列表，发现只有默认 11 页（Page 1–5 星辰办公本 + Page 6–11 英文基准），**排除了 PDF 解析丢字或中文检索失效**；确认《员工差旅住宿与报销标准.pdf》只是摆在左侧默认展开的“测试附件”抽屉里供下载/试导，尚未点击入库。
3. **验证**
   - 修复 `currentScope` 保持 `"all"` 后，在 GB10 实机先导入 `sample_pricing_v2_promo.pptx` 与 `sample_travel_reimbursement.pdf`，再分别搜 `"拓扑"`（命中 Page 2，`97.4%`）与 `"深圳出差住宿"`（命中新导入 PDF，答出 `650 元/晚` 与 `6 小时一等座`，`3.70s`），确认跨内置与新上传文档联合检索正常。
4. **解法**
   - 前端将默认搜索作用域定死为 `"all"`，上传或导入预设附件后**不再自动切换 `currentScope`**，同时在拒答卡片检测若处于非全库过滤状态，提供「切至全部文档重试」一键按钮。
   - 对左侧测试附件抽屉做明确的状态消歧（通俗说：把“还没导入”和“已经入库”标得清清楚楚，让人一眼不再看混）：默认折叠并改名为「待导入测试样例包」，每个条目动态比对 `/api/state` 渲染 **`未入库`**（琥珀色）或 **`已入库`**（绿色）徽章，同时补齐入库加载旋转动画、单页删除与一键清空上传接口（`POST /api/delete-page`）。
5. **回看**
   - 凡是“系统里明明有却查不到”的工单，第一步先查 `/api/state` 确认“该页到底在不在当前检索集合里（是否入库、是否被 scope/checkbox 过滤）”，十秒就能区分是数据范围问题还是模型算法问题。

---

### 问题 05｜Hugging Face 模型权重下载断链、参数冲突与国内 429 限流

**一句话白话版：下 4.5 GB 模型权重时一连踩了三个坑——走代理 SSL 半路断开、下载命令同时传了两个互相打架的目录参数、在 Mac 国内直连又碰到接口限流 429 卡死。**

> **术语就地解释｜TLS/SSL、Xet 与目录参数互斥**：TLS/SSL 是下载网站与本机间的加密通道，代理不稳定会直接掐断握手；Xet 是 Hugging Face 底层大文件分发接口，国内高并发易触发 429 限流；`--cache-dir`（共享哈希缓存）与 `--local-dir`（直存指定文件夹）在 `hf download` 中互斥，不能同时传。

1. **卡点**
   - 坑 1（Linux GB10 初次下载）：通过代理下载权重中断报错：`huggingface_hub.errors.LocalEntryNotFoundError: Got: ConnectError: [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1000)`。
   - 坑 2（Linux GB10 CLI 参数冲突）：执行 `hf download` 时同时传了 `--local-dir` 与 `--cache-dir`，报错：`Error: Cannot use both --local-dir and --cache-dir at the same time. Use --cache-dir (or set the HF_HOME environment variable) for shared caching, or --local-dir for a one-off download to a specific directory.`
   - 坑 3（macOS M3 Pro 国内拉取 `2B-MLX`）：Xet API 限流触发 HTTP 429 卡死。
2. **当时的判断**
   - 坑 1 的 `_ssl.c:1000 UNEXPECTED_EOF_WHILE_READING` 指向 TLS 代理链路不稳定或单连接中断，**排除了模型仓库名拼错或权限受限**（`tencent/WePocketModel1.0-2B` 为公开 Apache-2.0 仓库）；且测速发现代理下 HF CDN 8 路并发约 `0.30 MiB/s`、ModelScope 4 路约 `0.24 MiB/s`。
   - 坑 2 报错信息直接点明参数互斥，无需猜测。
   - 坑 3 中，M3 侧检查发现虽然 Xet API 返回 429，但直链 `resolve/main/<file>` 仍返回 `206 Partial Content` 和 `x-linked-size`（通俗说：服务器支持分段断点续传，并能正常返回文件真实大小），确认文件托管直链本身可用。
3. **验证**
   - Linux 端仅设 `HF_HOME=/home/allrank/.cache/wepm-hf-cache` 并单传 `--local-dir /home/allrank/.cache/wepm-hf-cache/WePocketModel1.0-2B` 完成下载，随后加 `--local-files-only` 离线加载 `WePocketModel1.0-2B` 成功。
   - Mac M3 端通过 8 路并发 `curl` 16 MiB 分片走 `resolve/main/<file>` 实测 `2.3–4.4 MB/s` 下完 `WePocketModel1.0-2B-MLX`（权重 `4.47 GB`），随后加 `--local-files-only` 离线运行通过。
4. **解法**
   - 严格分离“一次性下载”与“离线运行”两阶段：`hf download` 只传 `--local-dir`（不叠用 `--cache-dir`），并在 README 中补充国内镜像环境变量提示 `export HF_ENDPOINT=https://hf-mirror.com`；运行与常驻脚本一律固定 `--local-files-only` 指向本地目录，彻底避免启动时再去碰外网。
5. **回看**
   - 任何涉及 GB 级大模型权重的项目，第一动作应先把权重完整落盘到本地固定目录并验证校验和，后续一切代码调试全部强制加 `--local-files-only`，把网络波动从排障变量里彻底剔除。

---

### 问题 06｜GitHub 多账号凭据串号导致推送 Fork 报 403

**一句话白话版：为了隔离历史记录特意新开了 `helloLeila` 账号，但推代码时系统偷偷拿了旧账号 `<OLD_GITHUB_ACCOUNT_A>` 的钥匙去开新账号仓库的门，被 GitHub 当场报 403 拒之门外。**

> **术语就地解释｜`keyring`（系统钥匙串）与提交作者（`user.name`）分离**：Git 仓库里的 `user.name` 只决定提交记录上署谁的名字，不决定上传时出示哪把门禁卡；真正负责远程鉴权的是系统钥匙串里 `gh` CLI 当前激活的账号 Token。

1. **卡点**
   - 将 Rebase 后的 `feat/airgap-doc-rag` 分支推送到 `https://github.com/helloLeila/WePocketModel.git` 时失败，报错原文：
     `remote: Permission to helloLeila/WePocketModel.git denied to <OLD_GITHUB_ACCOUNT_A>.`
     `fatal: unable to access 'https://github.com/helloLeila/WePocketModel.git/': The requested URL returned error: 403`
2. **当时的判断**
   - 报错原文直接点出了 `denied to <OLD_GITHUB_ACCOUNT_A>`，立即**排除了 `helloLeila` Token 权限不足或仓库 URL 拼错**。
   - 检查 `git config --local --list` 确认局部 `user.name=helloLeila` 无误，因此怀疑是 `gh` CLI 钥匙串里的全局“当前活跃账号”在服务重启或环境切换后回落到了默认账号 `<OLD_GITHUB_ACCOUNT_A>`，导致 Git HTTPS 凭据助手取错了 Token。
3. **验证**
   - 执行 `gh auth status`，输出证实 keyring 中同时登录了 `<OLD_GITHUB_ACCOUNT_A>`（`Active account: true`）、`<OLD_GITHUB_ACCOUNT_B>`（`false`）和 `helloLeila`（`false`）。
   - 执行 `gh auth switch --user helloLeila` 后校验 `gh api user --jq .login` 返回 `helloLeila`，再用 `-c credential.helper= -c credential.helper='!gh auth git-credential'` 推送立即成功（`ls-remote` 远端查询返回精确 Commit 指纹）。
4. **解法**
   - 形成严格的多账号隔离规范：本地仓库 `user.name` / `user.email` 锁定 `helloLeila`，所有远端 `git push` 与 `gh issue create` 操作前均先执行 `gh auth switch --user helloLeila`，并显式清空外层旧凭据助手（`-c credential.helper=`）仅走 `gh auth git-credential`，确保认证主体与提交作者 100% 一致。
5. **回看**
   - 在多 GitHub 账号共用同一台 Linux 开发机时，绝不能假设 `git config user.name` 会控制 HTTPS 推送身份（它只写进 commit metadata——通俗说：提交记录上的署名卡片，不管远程门禁鉴权），推送或提 Issue 前必须先跑 `gh api user --jq .login` 验明正身。

---

### 问题 07｜远程 SSH 隧道断连、`tmux` 重启竞态与本地端口无法访问

**一句话白话版：远程服务器跑着网页但本地死活打不开，先后撞上三个原因——后台进程随会话死了、重启 `tmux` 时旧进程还没死透新进程就抢端口失败、以及公网 SSH 管道发呆假死。**

> **术语就地解释｜SSH 端口转发（`-L 127.0.0.1:7860:127.0.0.1:7860`）& `tmux`**：`-L` 把远程服务器上仅本机可见的 `7860` 端口加密映射到你自己电脑的 `7860` 端口；`tmux` 则是服务器上脱离当前终端窗口独立存活的会话容器。

1. **卡点**
   - 故障 A：用户本地运行 `ssh -p <SSH_PORT> <SSH_USER>@<REMOTE_HOST_IP> -N -L 7860:127.0.0.1:7860` 后访问浏览器，终端刷屏报错：`channel 2: open failed: connect failed: Connection refused`。
   - 故障 B：改为 `tmux` 常驻后，某次更新代码无间隔连续执行 `tmux kill-session -t wepm-workbench && tmux new-session -d -s wepm-workbench ...`，服务意外退出导致无法访问。
   - 故障 C：服务端 `tmux` 存活且本机 `curl 127.0.0.1:7860` 1.7ms 返回 `HTTP 200`，但用户本地浏览器仍打不开 `http://127.0.0.1:7860`。
2. **当时的判断**
   - 故障 A 的 `Connection refused` 是远程 `127.0.0.1:7860` 拒绝连接，说明**隧道本身已通，是远程服务端进程没在监听**（工具子进程随会话结束或服务器重启被回收）。
   - 故障 B 检查 `/tmp/wepm_workbench.log` 发现端口未正常起服，判断是 `tmux kill-session` 异步释放（通俗说：后台慢慢回收、不会等清理完才返回）端口/GPU 显存尚未完成，`new-session` 立刻拉起发生竞态（通俗说：旧程序还没彻底松开 `7860` 端口，新程序就抢着启动撞车了）。
   - 故障 C 在服务器上实测 `curl` 返回 `200` 且服务端日志无任何外部请求到达，**排除了服务端崩溃**，判断故障出在本地电脑到公网中转端口的 SSH 隧道静默假死、旧 SSH 窗口占着本地 `7860`、或本地代理劫持了 `127.0.0.1`。
3. **验证**
   - 在 `tmux kill-session` 与 `tmux new-session` 之间插入 `sleep 1` 并轮询 `/api/state` 至 `HTTP 200`，后续 5+ 次重启均在 `25–28s` 内稳定就绪。
   - 改用带心跳与端口冲突报错参数的隧道命令后，本地浏览器稳定打开 `http://127.0.0.1:7860`。
4. **解法**
   - 服务端固化启动脚本 `/tmp/start_wepm_workbench.sh` 并由 `tmux` 会话 `wepm-workbench` 托管；每次重启固定采用 `tmux kill-session ...; sleep 1; tmux new-session ...` 消除端口释放竞态。
   - 客户端 SSH 隧道固定加上 `-o ServerAliveInterval=30 -o ExitOnForwardFailure=yes`（每 30 秒发心跳防止公网 NAT 静默断链——通俗说：防止路由器长时间不见流量悄悄掐断管道且不报错；本地端口冲突时立刻报错而非静默失效）。
5. **回看**
   - 远程网页打不开时，按“两段二分法” 10 秒定界：先在服务器本机 `curl -I http://127.0.0.1:7860`（不通查 `tmux` 和日志；通了且日志没请求，100% 是本地 SSH 隧道或代理问题）。

---

### 问题 08｜文件格式解码失败（SVG）与手工 PPTX 在 WPS 中打不开

**一句话白话版：系统一开始只能读普通照片，传矢量图 SVG 直接报错，后来手工代码拼出来的 PPT 文件在 WPS 里又打不开——因为图片库不认矢量代码，而 WPS 对 Office 压缩包内部清单查得极严。**

> **术语就地解释｜SVG & OOXML**：SVG 不是像素点阵，而是一段画线指令代码，普通图片库 Pillow 读不了它；OOXML 是 `.pptx` 压缩包内部的一套严格 XML 目录与关系规范，少写几个元数据或样式声明就会被 WPS 判定为损坏文件。

1. **卡点**
   - 故障 A：用户上传矢量图，界面报错：`Upload failed: Could not decode image (ai_knowledge_system_map.svg): cannot identify image file <_io.BytesIO object at 0xe0d5187707c0>`。
   - 故障 B：脚本手工拼装 ZIP/XML 生成的测试 `.pptx` 附件，在用户电脑上用 WPS 打开失败（用户反馈「你这 ppt 为啥 wps 打不开啊」）。
   - 故障 C：早期版本仅支持图片输入，不符合企业文档多为 `.pdf` / `.pptx` / `.docx` 的真实形态。
2. **当时的判断**
   - 故障 A 报错来自 Pillow 的 `Image.open()`，明确是 Pillow 原生不支持矢量 SVG（只支持光栅位图），**排除了文件上传截断或 Base64 编码错误**。
   - 故障 B 检查手工生成的 `.pptx` 内部 ZIP 结构，发现缺少完整 `docProps/core.xml`、`docProps/app.xml`、完整主题/母版关系等标准 OOXML 组件；LibreOffice 容错高（通俗说：文件少几个非核心标签也能宽容打开）能正常显示，但 WPS 校验严格直接拒开。
3. **验证**
   - 故障 A：在浏览器端利用原生 `<canvas>` 将 `.svg` 光栅化（通俗说：把矢量画线代码拍成普通像素图片）为白底高清 PNG（1200–2048px）后再上传，成功入库并可检索。
   - 故障 B：用本机无头 LibreOffice（`soffice --headless --convert-to pptx`）对生成稿做标准 OOXML 规范化重导出（通俗说：让标准办公软件打开再另存一遍，自动补齐手工少写的内部清单文件），检查导出的 ZIP 目录树已补齐 `_rels/.rels`、`docProps/core.xml`、`docProps/app.xml` 等完整规范件；测试附件经 `pdftoppm` 与 `libreoffice` 拆页也全部通过离线单测。
4. **解法**
   - 前端 `workbench.html` 新增 `rasterizeSvgToPngDataUrl()`，上传或反查 `.svg` 时零后端依赖地在浏览器内先转为标准 PNG；后端 `server.py` 与 `engine.py` 集成 `pdftoppm` + `pdftotext` + 无头 `libreoffice` 离线自动拆页与原生文本提取（单文件上限 30 页）。
   - 测试件生成脚本 `scripts/generate_sample_office_docs.py` 先生成幻灯片再过一遍无头 LibreOffice `Impress Office Open XML` 过滤器规范化输出，保证 WPS、PowerPoint 与 LibreOffice 均可正常打开。
5. **回看**
   - 永远不要假设“能被 Python 脚本或某一款阅读器打开的手工 Office ZIP”就能在 WPS / MS Office 打开；凡是程序生成的 `.pptx`，出厂前统一过一遍 LibreOffice 规范化导出最稳妥。

---

### 问题 09｜上游契约测试路径缺失、前置校验缺失与命令工作目录报错

**一句话白话版：跑官方自带的契约测试时找不到同目录模块报错；而且命令行传了损坏图片或不存在的目录时，程序傻傻等 25 秒把 4.5 GB 大模型加载完才报错退出。**

> **术语就地解释｜`PYTHONPATH` 与 Preflight 校验**：`PYTHONPATH` 告诉 Python 除当前目录外还要去哪些文件夹找 `.py` 模块；Preflight（前置校验）指在执行耗时的权重加载前先把参数、路径和图像可读性全部验完，有错立刻毫秒级退出。

1. **卡点**
   - 故障 A：在仓库根目录直接跑上游契约测试，报错：`ImportError: Failed to import test module: test_runtime_contracts ... File ".../inference/test_runtime_contracts.py", line 13, in <module> from checkpoint import ... ModuleNotFoundError: No module named 'checkpoint'`。
   - 故障 B：在维护者 PR 自审中对照上游已合并 PR #10（`fix(demo): decode image inputs before loading the model`），发现 `app.py` 第 203 行先执行 `_create_backend(args)` 加载 25 秒模型，晚于权重加载才去校验 `--docs` / `--query` / `--query-image`。
   - 故障 C：在非仓库根目录或未 `cd` 的独立 shell 会话执行相对路径 `.venv/bin/python` 时报错：`bash: line 1: .venv/bin/python: No such file or directory`。
2. **当时的判断**
   - 故障 A 堆栈清楚显示 `inference/test_runtime_contracts.py` 用顶层导入 `from checkpoint import ...`，要求 `inference/` 目录本身在模块搜索路径中，**排除了依赖未安装或代码被改坏**。
   - 故障 B 属于典型的端侧大模型体验硬伤：在冷加载耗时数十秒的场景下，输入校验滞后于权重加载会浪费审稿人大量时间，也是上游维护者刚在 PR #10 专门修过的同款问题。
3. **验证**
   - 故障 A：加 `PYTHONPATH=inference .venv/bin/python -m unittest inference/test_runtime_contracts.py -v`，4/4 全部 `OK`（`0.005s`）。
   - 故障 B：新增 `_preflight_validate()` 并在 `tests/test_pipeline.py` 注入会抛 `AssertionError` 的假 `_create_backend`（通俗说：在测试里把“加载模型”换成一个一碰就报警的假函数，没报警就证明根本没去加载模型），验证损坏 PNG、缺失 `--docs` 目录、空白 `--query` 均返回退出码 `2` 且绝不触发模型加载。
4. **解法**
   - 契约测试固定带 `PYTHONPATH=inference` 运行；`app.py` 在 `_create_backend(args)` 之前插入 `_preflight_validate(args)`（校验参数范围、路径存在性、支持扩展名、Pillow `img.load()` 预解码以及 `--queries` JSON 结构）；新增 `run.sh` 通过 `SCRIPT_DIR` 自动定位仓库根目录和虚拟环境，规避工作目录相对路径失误。
5. **回看**
   - 任何启动耗时超过 3 秒的 CLI 工具都必须坚持“先校验全部输入与文件解码，最后一步再加载重资源（模型/数据库）”；同时养成参考目标仓库近期已合并 PR 的习惯，能直接摸清维护者的代码品味。

---

### 问题 10｜产品定位偏差、交互视觉多次返工与上游撞车/PR 越界风险

**一句话白话版：一开始为了凑全模型接口硬做了个鸡肋 Tab 4、前端套出了浓重的“AI 聊天页模板味”且假进度条每次都一样；中途还发现上游刚合了个名字带 `docs` 的相册 Demo，以及 Mac 侧差点改了仓库根 README 踩到 PR 禁区。**

1. **卡点**
   - 定位与素材：初期单独做了第 4 个 Tab「JEV 定密与审核台（含半屏裸 JSON）」被用户指出鸡肋；初版测试图使用晦涩的自造项目代号，业务上难以读懂；分支名曾用 `feat/demo-local-doc-rag`，目录名可读性弱。
   - 前端交互与视觉：先后暴露无滚动条丢内容、首屏空白卡顿、顶部标题两行折行/胶囊裁切、居中大标题+圆角卡片+渐变条的“AI 模板味重”、顶部模型信息缩写过简（`WePM1.0-2B · cuda:0 · 11 页离线`）、三步加载框每次显示一模一样、副标题「本地视觉文档检索与核验工作台」显土、图片预览太小/拉宽后不可调节、以及 Tab 2 局部截图试测按钮不明显。
   - 上游合规风险：① 上游在克隆后新合并了 `demos/photo-finder`（内含 `docs/` 目录），引发是否功能重复的担忧；② 上游新增 commit `555cec1` 要求 README 放运行效果图；③ M3 本机辅助生成的未提交补丁修改了仓库根目录 `README.md` / `README_zh.md`。
2. **当时的判断**
   - 定位上，**排除了“把模型所有 API 单独堆成一个玩具页面”的做法**：WePM 的核心卖点是单模型在真实业务链路里的协同能力，把 `J-slot` 融入检索精排、路由、拒答和入库自动贴标才符合工程逻辑。
   - 上游撞车排查中，拉取 `origin/main` 逐文件比对 `demos/photo-finder`，**排除了场景重复**：`photo-finder` 的 `docs/` 只是 3 张 README 截图，本体是 Apple Silicon MLX 自然照片/生活相册检索（且依赖 FastAPI/FAISS），而本项目是零框架依赖的办公文档（PDF/PPTX/表格/拓扑图）全链路视觉 RAG + CUDA/MLX 双端实测，与上游已合并的 4 个 Demo 完全互补。
   - PR 范围排查中，对照 `demos/README_zh.md`「请只提交与 Demo 相关的改动」及已合并 4 个 Demo 的目录结构，确认**严禁改动仓库根 `README.md` / `README_zh.md`**，否则极易冲突或被打回。
3. **验证**
   - 通过无头 Chrome（通俗说：不弹界面窗口、在后台自动打开网页并截图的浏览器）实拍中英文 `1440×900` 截图与 CDP 真实 GPU 交互截图，肉眼逐张核对无折行、无截断、无空白废区；实测 `/api/ask-stream` 返回真实 `recall (0.742s, pages=[2,9,10,6]) -> decide (2.115s, kept=[2], 97.46%) -> done (5.481s)` 三段流式数据；`git diff --name-only origin/main..HEAD` 验证 36 个文件 100% 严格落于 `demos/airgap-doc-rag/` 内。
4. **解法**
   - **架构与命名收口**：删除 Tab 4 及全部 DLP 噱头，规范命名为 `demos/airgap-doc-rag/`（分支 `feat/airgap-doc-rag`），样例全面重写为高可读性的「星辰办公本 Pro」日常商业文档与英文多图表基准集。
   - **界面去 AI 化与真实反馈**：改为 1px 细线全屏三栏桌面文档引擎布局（品牌副标题升级为 `WePocketModel 端侧文档引擎`），顶部设完整常驻模型规格栏 + 可展开 `模型参数` 面板；保留 `Top-K` / `Gate` 工程参数；中右分栏加入可左右拖拽调节的分隔条（双击复位 50/50）与 `150%` 页内放大；后端新增 `/api/ask-stream` NDJSON 流式接口替换静态假加载框；Tab 2 上方增加高亮「一键试测」引导条。
   - **上游规范对齐**：在 `demos/airgap-doc-rag/docs/` 内置 4 张压缩至 `1440×900`（合计 ~940 KB）的实机效果图并嵌入中英文 README；所有文档改动严格限定在 Demo 目录内，分支干净 rebase 至最新 `origin/main`（`131053c8`）。
5. **回看**
   - 开源贡献前必须先 `git fetch origin main` 看清上游最新提交与已合并同类 PR 的目录惯例；前端重构每次改动必须用无头浏览器实拍目标语言（中文+英文）截图自检，绝不靠盲写 CSS 猜测视觉效果。

---

## 八、想过但放弃的方案

1. **独立的 Tab 4「JEV 定密与防泄密（DLP）审核台」**
   - 原本考虑：单独开辟一个页面，让用户选已入库页面并编辑 JSON 测试 `choice / score / noul` 防泄密判定，以此强行覆盖 WePM 的 JEV 全部接口。
   - 放弃原因与判断依据：交互上沦为与核心检索割裂的孤岛；工程上真正的企业 DLP 依赖确定性规则（通俗说：写死的黑白分明硬条件，而非靠 AI 猜概率）、水印指纹与权限网关，把 2B 模型的概率输出包装成“防泄密网关”会被资深评审人视为硬套概念。最终彻底删除 Tab 4 及 `/api/decide`，将 `noul / choice / score` 全部自然融入主链路（精排纠错、多页路由、入库自动分类贴标与零解码拒答）。
2. **打包部署成一个公开上线的公网网站来测试 Mac/展示效果**
   - 原本考虑：把系统部署成公网可访问的在线网站。
   - 放弃原因与判断依据：① WePM 是 2B/4B 视觉大模型，上线公网需长期租用 GPU 服务器；② 直接违背 `AirGapDocRAG` “本地断网离线、数据不出本机”的核心产品定位；③ 腾讯仓库社区 Demo 评审看重的是在个人电脑/端侧设备上用一条命令本地可复现，而非公网 SaaS 链接。最终改为直接在 Apple M3 Pro 本机走官方 MLX 后端本地实测。
3. **在 Mac 上直接用 PyTorch MPS 后端运行 `UniModelTransformers`**
   - 原本考虑：复用 Linux 的 PyTorch 路径在 Mac GPU 上运行。
   - 放弃原因与判断依据：查阅上游 `inference/runtime.py` 第 380 行源码明确写死 `if self.device.type not in {"cpu", "cuda"}: raise ValueError("supported inference devices are cpu and cuda")`，官方 Transformers 运行时不接受 `mps`。因此改为接入官方 `-MLX` 仓库自带的 `wepm_mlx.runtime.WePMRuntime`（零 PyTorch），并用单线程队列串行化 Metal 调用。
4. **使用旧目录/分支名（`demos/local-doc-rag`、`feat/demo-local-doc-rag`、`visual-doc-rag`）**
   - 原本考虑：沿用开发期临时命名或改为 `visual-doc-rag`。
   - 放弃原因与判断依据：`local-doc-rag` 辨识度偏弱、`feat/demo-local-doc-rag` 冗长不专业；用户认为 `visual-doc-rag` 容易听成“虚拟文档”且不突出离线防幻觉难度。最终统一收口为 `demos/airgap-doc-rag/` 与单提交分支（通俗说：把零碎修改整理成一整条干净记录的分支）`feat/airgap-doc-rag`，并在本地和远端彻底删除旧分支。
5. **修改上游仓库根目录 `README.md` / `README_zh.md` 添加 Demo 入口**
   - 原本考虑：M3 侧辅助生成的未提交补丁在根 `README.md` / `README_zh.md` 中增加了本 Demo 指针。
   - 放弃原因与判断依据：上游 `demos/README_zh.md` 明确要求「请只提交与 Demo 相关的改动」，且核查已合并的 4 个社区 Demo 均未改动根 README；改动根文件会制造合并冲突并违反 PR 范围约束。最终严格只提交 `demos/airgap-doc-rag/` 下文件。
6. **保留 Perplexity 风格的居中大标题 + 2×2 圆角卡片 + 静态三步加载条界面**
   - 原本考虑：用常见的居中“Ask anything...”搜索英雄页与 2×2 场景卡片做展示。
   - 放弃原因与判断依据：用户明确反馈“AI 味道重”、空白区过多、右侧图片预览不突出、三步加载框每次显示一样没有信息量。最终改为全屏 1px 细线三栏桌面文档引擎布局 + 可拖拽高清预览画布 + `/api/ask-stream` 真实阶段流式推送。
7. **在 `M3 Pro` 上强行把代码默认 `gate_threshold` 从 `0.50` 下调，或跳过 `0.4971` 不报**
   - 原本考虑：为了凑出 M3 Pro `9/9` 而修改默认阈值或掩盖临界回归。
   - 放弃原因与判断依据：上游 `CONTRIBUTING.md` 强调实事求是报告实测结果与限制；`0.4971` 属于 PyTorch CUDA 与 MLX 之间正常的 BF16 边界数值差，如实写为 `8/9` 并说明 `--gate-threshold 0.45` 可恢复，比硬凑满分更受维护者信任。

---

## 九、环境与安装

> 以下仅收录经实机验证、可直接照抄复现的关键命令、配置与路径。

### 1. 环境 A：Linux + NVIDIA GB10（CUDA 13.0，Transformers BF16）

```bash
# 1) 克隆仓库（复现本 Demo 分支）
git clone -b feat/airgap-doc-rag https://github.com/helloLeila/WePocketModel.git
cd WePocketModel

# 2) 创建 Python 3.12 虚拟环境并安装 PyTorch + 官方推理依赖
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r inference/requirements.txt

# 3) 首次下载 WePocketModel1.0-2B 权重（勿同时传 --local-dir 与 --cache-dir）
# 如国内受限可先执行：export HF_ENDPOINT=https://hf-mirror.com
hf download tencent/WePocketModel1.0-2B --local-dir /home/allrank/.cache/wepm-hf-cache/WePocketModel1.0-2B

# 4) 可选：安装离线 PDF/PPTX/DOCX 拆页系统工具
sudo apt-get install -y poppler-utils libreoffice-impress libreoffice-writer
```

### 2. 环境 B：macOS Apple Silicon M3 Pro（MLX BF16，零 PyTorch）

```bash
# 1) 克隆分支并建独立 MLX 虚拟环境（与 PyTorch 分开）
git clone -b feat/airgap-doc-rag https://github.com/helloLeila/WePocketModel.git
cd WePocketModel
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -U pip huggingface_hub

# 2) 下载官方 2B-MLX 权重并安装权重目录自带依赖
# 国内如遇 Xet 限流可设 HF_ENDPOINT=https://hf-mirror.com
hf download tencent/WePocketModel1.0-2B-MLX --local-dir ./checkpoints/WePocketModel1.0-2B-MLX
python -m pip install -r ./checkpoints/WePocketModel1.0-2B-MLX/requirements.txt

# 3) 离线运行评测或启动 Web 服务
python demos/airgap-doc-rag/app.py eval \
  --model ./checkpoints/WePocketModel1.0-2B-MLX \
  --local-files-only \
  --json-out output/m3_eval.json \
  --html-out output/m3_report.html

python demos/airgap-doc-rag/app.py serve \
  --model ./checkpoints/WePocketModel1.0-2B-MLX \
  --local-files-only \
  --port 7860
```

### 3. 关键常驻脚本、SSH 隧道与忽略配置

**服务器常驻启动脚本（`/tmp/start_wepm_workbench.sh`）：**
```bash
#!/usr/bin/env bash
set -euo pipefail
cd /home/allrank/rui/WePocketModel
export HF_HOME=/home/allrank/.cache/wepm-hf-cache
exec .venv/bin/python demos/airgap-doc-rag/app.py serve \
  --model /home/allrank/.cache/wepm-hf-cache/WePocketModel1.0-2B \
  --device cuda:0 \
  --local-files-only \
  --host 127.0.0.1 \
  --port 7860
```

**`tmux` 安全重启命令（必须留 `sleep 1` 防竞态）：**
```bash
tmux kill-session -t wepm-workbench 2>/dev/null || true
sleep 1
tmux new-session -d -s wepm-workbench /tmp/start_wepm_workbench.sh
```

**本地电脑访问远程 GB10 的 SSH 隧道命令（带心跳与冲突检测）：**
```bash
ssh -p <SSH_PORT> -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -N -L 127.0.0.1:7860:127.0.0.1:7860 <SSH_USER>@<REMOTE_HOST_IP>
```

**Demo 目录 `.gitignore`（`demos/airgap-doc-rag/.gitignore`）：**
```gitignore
.venv/
__pycache__/
*.pyc
output/
*.egg-info/
.DS_Store
```

### 4. 权重与数据存放路径

- Linux GB10 本地权重目录：`/home/allrank/.cache/wepm-hf-cache/WePocketModel1.0-2B`（环境变量 `HF_HOME=/home/allrank/.cache/wepm-hf-cache`）
- macOS M3 Pro 本地权重目录：`./checkpoints/WePocketModel1.0-2B-MLX`
- 多区域 5 视图向量索引缓存：`~/.cache/wepm-airgap-doc-rag/index_*_v2.npz`（按页面 SHA-256 增量缓存——通俗说：只给新加或改过的页算特征，没动过的页直接复用旧文件；可用 `--index-cache` 自定义）
- 内置样例幻灯片与 Office 测试包：`demos/airgap-doc-rag/sample_docs/`（11 页）、`demos/airgap-doc-rag/sample_office_docs/`（V2 PPTX、差旅 PDF 与 2 张裁剪图）
- Web 上传拆页临时目录：系统临时目录 `wepm_airgap_uploads_*`（进程级临时目录，通俗说：程序启动时现建、退出时自动 `shutil.rmtree` 删干净的临时文件夹）

### 5. 离线单元测试与上游契约测试命令

```bash
# Demo 离线单元测试（7/7，零 GPU/零权重依赖）
.venv/bin/python -m unittest discover -s demos/airgap-doc-rag/tests -v

# 上游运行时契约测试（4/4，必须设 PYTHONPATH=inference）
PYTHONPATH=inference .venv/bin/python -m unittest inference/test_runtime_contracts.py -v
```

---

## 十、Demo 实例

### 实例 1：GB10 CUDA 单次裸 IP 检索（短文本小字召回）
- **输入**：`POST /api/ask` 或 CLI `--query "10.88.10.10" --scope all --top-k 4 --gate-threshold 0.50`
- **关键实测输出**：
  ```text
  route: single_page_qa cited: [2] top_gate: 0.9672 total_s: 3.442
  ```
- **验证了什么**：验证 5 区域重叠块向量 + BM25 RRF 与短词生成提示改写生效——仅输入角落 IP 也能排第 1 命中 Page 2（门控 `96.72%`）并输出完整中文拓扑解释而非单字复读。

### 实例 2：GB10 CUDA 实时流式阶段推送（`/api/ask-stream`）
- **输入**：`curl -sN -X POST http://127.0.0.1:7860/api/ask-stream -H "Content-Type: application/json" -d '{"query":"拓扑","scope":"all","top_k":4,"gate_threshold":0.5}'`
- **关键实测输出（原文）**：
  ```text
  recall {'event': 'recall', 'seconds': 0.742, 'pages': [2, 9, 10, 6], 'top_sim': 0.601}
  decide {'event': 'decide', 'seconds': 2.115, 'kept_pages': [2], 'inspected_count': 4, 'expanded': False, 'top_page': 2, 'top_gate': 0.9746, 'final_route': 'single_page_qa', 'sufficiency_level': 2, 'abstained': False, 'generating_pages': [2]}
  done {'route': 'single_page_qa', 'cited': [2], 'total_s': 5.481}
  ```
- **验证了什么**：验证后端真实分阶段推送召回页码、J-slot 相关性（`97.46%`）与路由决策，前端不再显示静态假加载条，并在 `decide` 阶段即联动切换右侧高清原图。

### 实例 3：GB10 CUDA 局部截图反查原件与越界零解码拒答
- **局部截图输入**：Tab 2 一键试测「拓扑图局部截图」（裁掉标题与页码的 `Page 2` 片段）
  - **实测输出**：`0.169s`，视觉相似度 **`99.6%`**，锁定 `星辰办公本Pro_产品定价与部署手册.pptx · 第 2/3 页`（`Page 2`）。
- **越界拒答输入**：`"公司食堂下周三的午餐菜单和园区班车发车时间表是什么？"`
  - **实测输出**：自动扩窗复核 8 页候选，最高分仅 `0.5%`（`L0 无关`），触发 `无依据拒答`，**生成耗时 `0.0s`**（总耗时 `3.211s`）。
- **验证了什么**：验证 `E-slot` 图像反查毫秒级定位能力，以及无依据时由 `J-slot` 拦截跳过解码、不产生幻觉。

### 实例 4：Apple M3 Pro 18 GB（MLX BF16，零 PyTorch）9 题完整实测
- **运行命令**：`python demos/airgap-doc-rag/app.py eval --model ./checkpoints/WePocketModel1.0-2B-MLX --local-files-only --json-out output/m3_eval.json --html-out output/m3_report.html`
- **关键实测输出（原文摘录）**：
  ```text
  [WePM Ready] model=./checkpoints/WePocketModel1.0-2B-MLX backend=mlx device=apple-silicon precision=bf16 load=4.80s | indexed=11 pages (encoded=11, cached=0, 53.141s)
  [WePM Ready] ... load=1.62s | indexed=11 pages (encoded=0, cached=11, 0.007s)

  1) zh_product_pricing      Route: single_page_qa | P1 KEEP noul=0.9887 | total=17.533s | MGVB 7875->3584 (-54.5%)
  2) zh_topology_diagram     Route: single_page_qa | P2 KEEP noul=0.9176 | total=15.910s
  3) zh_sales_chart          Route: single_page_qa | P3 KEEP noul=0.9767 | total=16.247s
  4) zh_warranty_stamped     Route: single_page_qa | P4 KEEP noul=0.9560 | total=16.990s
  5) zh_abstain              Route: abstain | 5 页复核，最高 noul=0.0018 | total=14.208s (gen=0.000s)
  6) single_page_kpi         Route: single_page_qa | P6 KEEP noul=0.9850 | total=36.687s (route=17.427s)
  7) cross_lingual_cn_region Route: single_page_qa | P9 KEEP noul=0.9543 | total=21.310s
  8) cross_page_compare      Route: abstain ❌ | P7 noul=0.4971 (<0.50) | total=16.694s
  9) out_of_scope_abstain    Route: abstain | 6 页扩窗复核，最高 noul=0.0387 | total=30.000s (gen=0.000s)
  ```
- **验证了什么**：验证零 PyTorch 的 Apple Silicon MLX 自动识别与单线程 Metal 串行队列（通俗说：单人窗口排队机，防止多线程抢苹果显卡闪退）在 M3 Pro 上完整跑通（冷加载 `4.80s`、热加载 `1.62s`、缓存建库 `0.007s`、峰值内存 `~9.0 GiB`、默认阈值 `8/9` 命中），并暴露出 `0.4971` BF16 边界差与拒答阶段多余视觉前向的优化点。

---

## 十一、当前状态与下一步

### 1. 已完成且验证过的
- **核心引擎与双端后端**：5 区域混合召回 + BM25 RRF + 自适应 J-slot 精排/路由/拒答短路/入库自动贴标 + 局部截图反查 + V1/V2 对比 + 单页提取；`wepm_backend.py` 支持 CUDA/CPU Transformers 与 Apple Silicon MLX（单线程 Metal 队列，零 PyTorch）；`app.py` 具备加载前输入前置校验。
- **桌面端 Web 界面与流式进度**：常驻模型完整规格栏 + 可展开参数面板、可左右拖拽分栏、高清原图 `150%` 放大与翻页、`/api/ask-stream` 实时阶段推送、高亮截图试测条、单页删除/清空与未入库状态标识。
- **双端实机与自动化验证**：GB10 CUDA `9/9` 黄金题 + 短词/IP/截图/Office 上传实测通过；Apple M3 Pro 18 GB MLX `8/9`（默认 `0.50` 门控）实测通过；7/7 离线单测 + 4/4 上游契约测试通过；隐私审计 0 命中。
- **文档与仓库提交流程**：中英文 README 已含 4 张实机截图（~940 KB）、WePM 机制详解、完整双端安装步骤、双端对比表与最小样例输出；已基于最新 `origin/main`（`131053c8`）单提交干净推送至 Fork `helloLeila/WePocketModel:feat/airgap-doc-rag`（Commit `b029afb2cd0ab399d97b88d64a43dd4a5cf32e5b`，36 文件）；已用 `helloLeila` 提交上游 `[DEMO]` Issue `#24`（`https://github.com/Tencent/WePocketModel/issues/24`）。

### 2. 做完但没验证的
- `WePocketModel1.0-4B` 权重实机基准测试（代码已按官方接口接线，未实机运行）。
- CPU `GGUF`（`UniModelGGUF`，`--device cpu --gguf-variant q4`）实机运行（代码已接线，未实机运行）。
- Apple Silicon MLX 4-bit 量化（`--mlx-quantize-bits 4`）实机对比（代码与单测已就绪，未在 M3 Pro 实机跑对照）。
- `engine.py` 拒答短路优化（跳过 `_route_query` + `_score_sufficiency`）已在离线单测断言验证，**尚未在 M3 Pro 实机重测新版拒答耗时**，且 GB10 正在运行的 `tmux` 常驻进程尚未重启载入这最后一次 `engine.py` 短路改动（如要体验新版拒答提速需重启一次 `wepm-workbench`）。
- `run.sh` 已通过 `bash -n` 语法校验，尚未在 M3 Pro 上实际执行验证。

### 3. 没做的
- 尚未向 `Tencent/WePocketModel` 发起 Pull Request（按官方规范须等待 Issue `#24` 获维护者确认后再发 PR）。
- 尚未在 M3 Pro 本机清理未提交的旧 README 草稿补丁（需用户在本机按需执行 `git checkout -- . && git fetch origin && git reset --hard origin/feat/airgap-doc-rag`——通俗说：丢弃本机未提交草稿，强制对齐远端最新分支，并关闭 7860 进程释放 9 GB 内存）。

### 4. 下一步计划
1. 关注 `https://github.com/Tencent/WePocketModel/issues/24` 的维护者回复。
2. 若维护者提出范围/复现/代码微调建议：在本仓库 `feat/airgap-doc-rag` 修改、重跑 7/7 单测 + 4/4 契约测试、推送 Fork 并在 Issue `#24` 回复确认。
3. 收到维护者确认后，以 `helloLeila` 账号从 `helloLeila/WePocketModel:feat/airgap-doc-rag` 向 `Tencent/WePocketModel:main` 发起 Pull Request，描述中写明 `Closes #24` 并附上测试命令与结果。

---

## 十二、问题速查表

| 编号 | 一句话症状 | 关键词 | 解法一句话 | 定位 |
| --- | --- | --- | --- | --- |
| 01 | 搜短词「江苏/拓扑」或角落 IP 误拒答/排靠后/复读 | `Abstained`, `noul`, `0.32`, `10.88.10.10`, 短词 | 改 5 区域分块 + BM25 RRF + 自动扩窗 + 短词校准与生成提示改写 | 七·问题 01 |
| 02 | 跨页对比回退单页；M3 Pro 上 P7 得 `0.4971` 拒答 | `cross_page_compare`, `0.4971`, `BF16`, `MLX` | 加入 `choice` 驱动的互补页挽救；跨端 BF16 边界用 `--gate-threshold 0.45` | 七·问题 02 |
| 03 | M3 Pro 单题 15–36s 偏慢；拒答仍多跑两轮视觉前向 | `M3 Pro`, `Metal`, `17.427s`, `gate`, `abstain` | `verified==[]` 时短路跳过 route/score；笔记本可降 `--top-k` | 七·问题 03 |
| 04 | 上传后搜「拓扑」拒答；搜「报销标准」查不到 | `currentScope`, `uploaded`, 未入库, 测试附件 | 上传后保持 `scope=all`；抽屉默认折叠并显式标 `未入库/已入库` | 七·问题 04 |
| 05 | 下载权重报 SSL 断链、参数冲突或国内 429 卡死 | `UNEXPECTED_EOF`, `--local-dir`, `--cache-dir`, `429` | 单传 `--local-dir` + 镜像 `HF_ENDPOINT`；运行期固定 `--local-files-only` | 七·问题 05 |
| 06 | 推 Fork 报 403 且提示被旧账号 `<OLD_GITHUB_ACCOUNT_A>` 拒绝 | `403`, `denied to <OLD_GITHUB_ACCOUNT_A>`, `gh auth` | `gh auth switch --user helloLeila` 并显式走 `!gh auth git-credential` | 七·问题 06 |
| 07 | SSH 转发报 `Connection refused` 或本地打不开 7860 | `Connection refused`, `tmux`, `SSH 隧道`, `7860` | `tmux` 常驻 + 重启加 `sleep 1`；SSH 加 `ServerAliveInterval=30` | 七·问题 07 |
| 08 | 传 `.svg` 解码失败；手工 `.pptx` 在 WPS 打不开 | `cannot identify image file`, `SVG`, `WPS`, `OOXML` | 浏览器 Canvas 预栅格化 SVG；PPTX 经无头 LibreOffice 规范化导出 | 七·问题 08 |
| 09 | 契约测试找不到 `checkpoint`；坏图等 25 秒才报错 | `ModuleNotFoundError`, `PYTHONPATH`, `preflight` | 跑契约测试加 `PYTHONPATH=inference`；`app.py` 加载模型前做前置校验 | 七·问题 09 |
| 10 | Tab 4 鸡肋、AI 模板味重、假进度条、上游撞车/越界担忧 | `JEV`, `photo-finder`, `ask-stream`, 根 `README` | 砍 Tab 4 回归三栏桌面引擎 + 流式进度；不碰根 README 并比对确认无重复 | 七·问题 10 |

---

## 十三、文件索引

| 路径 | 一句话说明 |
| --- | --- |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/app.py` | 统一 CLI 入口（`ask \| eval \| serve`），含模型加载前 `_preflight_validate()` 前置校验与 `--mlx-quantize-bits` 参数 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/engine.py` | 核心单模型多模态文档引擎：5 区域视觉 + BM25 RRF、自适应扩窗、J-slot 精排/路由/拒答短路/自动贴标与阶段回调 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/wepm_backend.py` | 单实例常驻后端适配层，自动路由 CUDA/CPU Transformers、CPU GGUF 与 Apple Silicon MLX（内置单线程 Metal 队列） |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/server.py` | 零依赖 Python 标准库 HTTP 服务，暴露 `/api/ask`、`/api/ask-stream`（NDJSON）、`/api/image-search`、`/api/upload`、`/api/delete-page`、`/api/compare`、`/api/analyze` |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/report.py` | 将评测 trace 渲染为离线单文件交互式 HTML 报告（通俗说：把所有文字、图片和点击交互打包进单个 `.html` 文件，断网双击可看） |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/templates/workbench.html` | 3 视图桌面端前端（完整模型规格栏、实时流式进度、可拖拽高清原图画布、Canvas SVG 栅格化与高亮截图试测条） |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/templates/report.html` | 离线单文件 HTML 评测报告模板 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/run.sh` | 一键启动脚本，自动识别 `.venv-mlx`/`.venv` 与本地权重目录 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/.gitignore` | 忽略虚拟环境、缓存与评测输出产物 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/README.md` | 英文主文档（含英文 UI 首图、WePM 机制详解、完整双端安装步骤、GB10+M3 Pro 实测表与样例输出） |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/README_zh.md` | 中文主文档（对应完整中文版） |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/docs/*.jpg` | 4 张 `1440×900` 实机 GPU 效果图（英文主图、中文拓扑问答、零解码拒答、局部截图反查，合计 ~940 KB） |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/sample_docs/` | 11 页高可读性合成样例图（P1–5 中文星辰办公本 Pro、P6–11 英文 Aurora 基准）及 `manifest.json` |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/sample_office_docs/` | WPS 兼容 V2 调价 `.pptx`、差旅报销 `.pdf`、2 张裁剪测试图及 `manifest.json` |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/sample_queries.json` | 9 条中英文黄金评测题定义 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/scripts/generate_sample_deck.py` | 无头 Chrome + Pillow 可复现样例幻灯片生成脚本 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/scripts/generate_sample_office_docs.py` | 标准 OOXML `.pptx`（经 LibreOffice 规范化）、`.pdf` 与裁剪截图生成脚本 |
| `/home/allrank/rui/WePocketModel/demos/airgap-doc-rag/tests/test_pipeline.py` | 7 项离线单元测试（多视图缓存、混合召回与拒答短路、流式接口、前置校验、MLX 自动识别、全套 HTTP API） |
| `/tmp/start_wepm_workbench.sh` | GB10 服务器 `tmux` 会话 `wepm-workbench` 用的离线常驻启动脚本 |
| `/tmp/wepm_workbench.log` | GB10 常驻服务标准输出与运行日志 |
| `/home/allrank/rui/MEMORY.md` | 项目级简明工作记忆（含最新 Commit SHA 与 Issue `#24` 链接） |
| `/home/allrank/.gemini/antigravity-cli/brain/72b4e581-a454-46fe-8175-2c781fb2f9c7/scratch/demo_issue_draft.md` | 上游 `[DEMO]` Issue 草稿存档 |
| `/home/allrank/.gemini/antigravity-cli/brain/72b4e581-a454-46fe-8175-2c781fb2f9c7/scratch/issue_submit_body.md` | 实际提交至 `Tencent/WePocketModel#24` 的最终正文文件 |
| `/home/allrank/.gemini/antigravity-cli/brain/72b4e581-a454-46fe-8175-2c781fb2f9c7/scratch/capture_demo_shots.py` | 零依赖 Chrome DevTools Protocol 实机截图采集脚本 |

---

## 十四、维护规则

1. **新问题往哪补、怎么编号**：
   - 新增故障或排障记录统一追加到 **「七、问题主线」**，编号从 **`11`** 开始顺序递增（`问题 11`、`问题 12`……），不得重排或复用已固定的 `01`–`10` 编号；
   - 每次新增问题必须同步在 **「十二、问题速查表」** 追加对应一行，若引入了本文未收录的新技术名词，必须同步补进 **「一、术语速查表」** 并在该词首次出现处附解释方框。
2. **哪些内容允许改写**：
   - 允许更新：**「二、项目速览」**的“当前进度”、**「六、时间线索引」**（只追加新行）、**「十一、当前状态与下一步」**（如把“做完但没验证的”通过实测后移入“已完成且验证过的”，或补充 PR 编号与合并 Commit SHA）、以及 **「十三、文件索引」** 新增文件行。
   - 若实机补充了 `4B`、`GGUF`、`--mlx-quantize-bits 4` 或新版拒答短路后的 M3 Pro 耗时，应将对应数字追加进 **「十、Demo 实例」** 并注明测试日期与 Commit SHA。
3. **哪些内容禁止改动**：
   - 禁止删除或篡改 **「七、问题主线」** 已归档问题的报错原文、当时判断与历史实测数值；若某问题后续出现更优解法，在该节末尾追加「后续演进（日期）」附注，不覆盖原始排障轨迹。
   - 禁止写入未在实测或日志中出现过的推测数据；无记录项继续保持「未提及」或「待确认」。
