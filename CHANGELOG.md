# Mycelia（智丝）演进与改动日志 (CHANGELOG)

本文件配合 Git 提交树记录 **Mycelia（智丝）通识自生长千脑框架** 的每一次关键架构迭代、设计动机与真实实验对比，方便在 `SourceGit` / `GitHub Desktop` 中随时溯源复盘。

---

## [v2.2] — `Mycelia-LLM` 独立中文自生长大语言模型嫁接（`Qwen2.5-1.5B-Instruct` + 3 领域中文零边界分裂 + 交互聊天）
- **独立纯文本 LLM 自生长引擎**（[mycelia/llm_brain.py](mycelia/llm_brain.py) + 专属中文交互聊天入口 [chat_mycelia_llm.py](chat_mycelia_llm.py)，与方案 B 多模态 `vlm_brain.py` 完全解耦分立）：
  - 嫁接单份冻结 **`Qwen/Qwen2.5-1.5B-Instruct`**（15.4 亿参数，Apache-2.0，`bf16` + 梯度检查点在 RTX 5060 8GB 显存稳控 `~3.0–4.5 GB`）；
  - 每根皮层柱为仅 `2.18M` 参数（占底座 `0.14%`）的热插拔 LoRA 适配器，支持 `disable_adapter()` 误差 `0.000000` 精准原生底座兜底。
- **3 领域中文持续学习 + 日常中文通用推理兜底实测**（[run_v22_llm_qwen_benchmark.py](run_v22_llm_qwen_benchmark.py)）：
  - 连续流式学习 **时代 1（工业与矿山安全应急特种规程）→ 时代 2（私有 `Mycelia-DSL` 神经形态代码编译器）→ 时代 3（《星穹工坊》古风奇物鉴宝体系）** + **第 4 组（12 道未见日常中文常识/烹饪/数学推理题）**，全程 0 边界信号、0 旧数据回放、0 Task ID：
  - **零误差自主分裂**：恰在 Era 2 第一步（**Step 31, `8.01σ`**）与 Era 3 第一步（**Step 61, `9.50σ`**）精准自发长出 3 柱 LoRA（总计 `6.54M` 参数）；
  - **四世界路由 `100.0%` & 全面击溃普通连续 LoRA 灾难性遗忘**：`Mycelia-LLM` 三领域协议格式 **`95.8%`**、核心语义/代码命中率 **`79.2%`**（Era 1 核心险情与三步规程 **`75.0%`** / Era 2 DSL 编译 **`87.5%`** / Era 3 鉴宝 **`75.0%`**），对比普通连续 LoRA 将 Era 1 遗忘至 **`0.0%`**（瓦斯报警竟胡说成古风奇物！）、Era 2 跌至 **`6.2%`**（代码编译胡说成“修仙光子脑”！）；
  - **通用中文智商零损伤**：普通连续 LoRA 把 **75% 的日常中文问题**（含“西红柿炒鸡蛋”“天空为什么是蓝色的”“鸡兔同笼”）全都洗脑成了古风奇物鉴宝辞（`GenClean` 暴跌至 **`25.0%`**），而 `Mycelia-LLM` **`100.0%`** 精准触发原生冻结 Qwen 兜底（`GenClean = 100.0%`），逻辑与数学解答 0 退化！
- **Origin 2024 交付**：`Origin_v22_Fig1_LLM_Qwen15B_Morphogenesis_DualY.png` 及原生工程 `Mycelia_v22_LLM_Qwen15B.opju`。

## [v2.1] — `Mycelia-VLM` 原生多模态视觉语言大脑嫁接（`SmolVLM-500M` + 自生长热插拔 LoRA 微柱 + 原生底座兜底）
- **通用多模态自生长大脑引擎**（[mycelia/vlm_brain.py](mycelia/vlm_brain.py) + 现场交互聊天工具 [chat_mycelia_vlm.py](chat_mycelia_vlm.py)）：
  - 将 Mycelia 生物形态发生律直接嫁接到单份冻结的原生开源多模态模型 **`HuggingFaceTB/SmolVLM-500M-Instruct`**（5.07 亿参数，Apache-2.0，RTX 5060 加载仅占 `988 MB` 显存，峰值 `< 2.0 GB`）；
  - 每根皮层微柱为一个热插拔 PEFT LoRA 适配器（仅 `2.08M` 参数，占底座 `0.41%`），借助 `disable_adapter()` 提取零漂移冻结多模态隐状态，融合**在线无回放白化流形距离 + 生成 Token NLL 预测误差（RPE）**触发 LIF 写保护与零边界自发分裂；
  - 独创 **原生冻结皮层兜底（Base-Cortex Fallback）**：当用户提出日常通用视觉问答时，自动关闭全部专有 LoRA 旁路（`disable_adapter()` 与原生底座误差 `0.000000`），彻底保护通用多模态智商零污染。
- **3 时代真图多模态持续学习 + 日常通用 VQA 实测**（[run_v21_vlm_multimodal.py](run_v21_vlm_multimodal.py)）：
  - 连续输入 **Era 1（海洋野生动物真图调查）→ Era 2（城市车队真图调度）→ Era 3（本机 COMSOL 5.4 真有限元 2D 云图诊断）** + **Domain 4（从未训练的日常通用图片自由问答）**，全程 0 边界信号、0 旧图回放、0 Task ID：
  - **自主精准分裂**：恰在 Era 2 第一步（**Step 41, `8.71σ`**）与 Era 3 第一步（**Step 81, `9.21σ`**）零误差自发长出 `col_0 → col_1 → col_2`（3 柱 LoRA 总计 `6.24M` 参数）；
  - **全面碾压普通连续 LoRA**：`Mycelia-VLM` 三时代跨世界路由准确率 **`100.0%`**、协议格式准确率 **`100.0%`**、真图视觉+代码精确命中均值 **`74.3%`**（Era 1 `62.0%` / Era 2 `90.0%` / Era 3 `70.8%`）——直接翻倍领先普通连续 LoRA 的 **`37.3%`**（普通 LoRA 将 Era 1 遗忘至 **`2.0%`**、Era 2 遗忘至 **`14.0%`**，且把日常城堡照片串台胡说成 `"Crack-Leak - Adsorbent-Bag - Wall-Pipe"`！）；
  - **通用智商 0 损伤**：20/20 未见日常通用问答 **`100.0%`** 精准回退原生冻结底座（`base_cortex`），回答自然流畅零串台。
- **Origin 2024 交付**：`Origin_v21_Fig1_VLM_Morphogenesis_DualY.png` 及原生工程 `Mycelia_v21_VLM_Multimodal.opju`。

## [v2.0] — 模块化 PyTorch 开源库（`mycelia/`）+ 10 时代 Split-CIFAR-100（100 类）3 种子攻克与真像素遮挡压测
- **标准可安装开源库重构**（[pyproject.toml](pyproject.toml)、[mycelia/](mycelia/)、[tests/test_mycelia_core.py](tests/test_mycelia_core.py)）：
  - 将全部核心器官与大脑内核整理为自包含、支持 `pip install -e .` 的 `mycelia` 包（`protocol.py`、`organs.py`、`lite_brain.py`、`cortical_brain.py`、`vision_stem.py`），原顶层脚本保留 100% 向后兼容薄封装；
  - 新增 7 项核心自动化单元测试（严格验证 E(2) 360° 旋转平移不变性 `<1e-4`、JEPA 对角掩码零自泄露、CfC 剪枝、BCS 防塌缩、v1.1 兼容性与 v2.0 自主分裂白化），2.5 秒全绿通过。
- **高维多柱架构突破（`MyceliaCorticalBrain`）**：
  1. **通用底座在线无回放白化路由**：各微柱在自身生命期内仅累积紧致 $D\times D$ 类内散度统计量（零旧图存储），实时合并全局白化算子 $W=\Sigma_{\text{reg}}^{-1/2}$，彻底消除 10 柱“黑洞柱吞噬”（无 Task-ID 路由精度由 `v1.1` 的 `56.27%` 飙升至 **`84.72%`**，10 柱负载均衡在 `933–1,058 / 1,000`）；
  2. **保前景 33% 下分位数 JEPA 坏块雷达**：把 50% 中位数门控升级为抗 44%+ 重度遮挡的 33% 下分位数 + 自然流形离群协同门控，兼顾纯净前景零误伤与重度遮挡块自动抑制；
  3. **轻量化 10 柱扩展**：单微柱仅 ~143K 参数，长满 10 根完整皮层柱总计 **`1.43M`**（比 `DINOv2-ViT-S/14` 轻 15 倍）。
- **10 时代 Split-CIFAR-100（100 类，3 随机种子 `2026~2028`）实测战绩**（[run_v20_cifar100_benchmark.py](run_v20_cifar100_benchmark.py)）：
  - **自主分裂稳定性**：3/3 种子全部 **9/9 精准触发 `1 → 10` 柱自发分裂（27/27 零漏裂、零误裂、0 时代边界信号）**；
  - **纯净 100 类精度**：`Mycelia v2.0 (Foveal10)` **`83.43 ± 0.11%`**（较 `v1.1` `55.98%` **`+27.45%`**，大幅领先上帝边界 `LwF 14.34% / EWC 10.06% / Naive 9.86%` 与 `NCM-CLS 81.25%`，逼平静态白化表 `Whitened-NCM-CLS 83.66%`；Era 1 `85.5%` vs Era 10 `86.2%` 几乎零遗忘）；
  - **真 RGB 像素块遮挡压测**：33.3% / 44.4% 原始 RGB 区域被黑块/噪点毁损后，无监督 JEPA 雷达自动将遮挡块权重压低 **`9.10× / 4.31×`**，`Foveal10` 取得 **`66.20 ± 0.09% / 57.18 ± 0.23%`**（**44% 遮挡下反超全量混训的非持续学习 `Joint Upper-Bound MLP 54.66%` 高达 `+2.52%`**）；纯 9 块空间版 `Mycelia v2.0 (9-Patch)` 在 33%/44% 遮挡下（`62.61% / 51.92%`）全面反超同源 `Whitened-NCM-PatchAvg (62.29% / 50.99%)`，关掉 JEPA 门控消融即掉点 `-1.72% / -3.13%`。
- **Origin 2024 出版级交付**：`Origin_v20_Fig1_SplitCIFAR100_10Era_Curves.png`、`Origin_v20_Fig2_CIFAR100_Morphogenesis_DualY.png`、`Origin_v20_Fig3_CIFAR100_Pixel_Occlusion.png` 及原生工程 `Mycelia_v20_SplitCIFAR100.opju`。

## [v1.1] — 双通道自由能惊喜度（感官流形 + 多巴胺 RPE）+ 生物 LIF 漏积分 + 5 种子 SCI Q1 统计套件
- **核心算法升级**（[mycelia_lite.py](mycelia_lite.py)，依然 100% 无 Task ID、无阶段边界、零旧数据回放）：
  1. **真正生物 LIF 漏积分点火器（Leaky Integrate-and-Fire）**：将原滑动平均蓄水池升级为 $R_t = 0.75\,R_{t-1} + \max(0, S_{\text{total}} - \tau_{\text{base}})$，数学上彻底消除原 EMA 公式的渐近上限死锁盲区；
  2. **双通道自由能惊喜度（Dual-Channel Free-Energy Surprise）**：融合无监督感官流形陌生度 $S_{\text{sensory}}$ 与更新前多巴胺预测误差惊喜度 $S_{\text{RPE}}$（$S_{\text{total}} = \max(S_{\text{sensory}}, S_{\text{RPE}})$），在流形重叠区依然稳定保护短期记忆并精准触发自发分裂。
- **5 随机种子（`2026~2030`）× 5 模型 SCI Q1 补强实测**（[run_v11_sci_reinforcement.py](run_v11_sci_reinforcement.py)）：
  - 同口径新增 **EWC-Transformer**（*PNAS* 2017）与 **LwF-Transformer**（*IEEE TPAMI* 2018），即使给 EWC/LwF 额外开放“真实纪元边界通知”作为强上限对照：
  - **COMSOL 5.4 真有限元（5 种子）**：`Mycelia-Lite` **5/5 种子全部精准 `[67, 134]` 分裂（202K 参数）**，达 **`92.58 ± 2.60%`**（90% 坏探头 **`70.88 ± 6.09%`**），方差较单通道感官惊喜（`80.47 ± 18.10%`）骤降 **7 倍**；对比 `EWC` `33.33%`、`LwF` `37.06 ± 6.45%`、`FixedTF/JEPA` `33.33%`；
  - **GitHub `waico/SKAB` 真实水循环（5 种子）**：`Mycelia-Lite` **5/5 种子全部在 Era 2 精准分裂（平均 148.4K）**，达 **`78.38 ± 10.03%`**，**Era 1 平均遗忘率仅 `1.00 ± 1.57%`**（较单通道消融 `25.94%` 骤降 **26 倍**！），85% 坏传感器下 **`64.10 ± 9.04%`**；对比 `EWC` `49.31%`、`LwF` `49.72%`、`FixedTF` `49.88%`、`FixedJEPA` `50.13%`；
  - **敏感性与延迟**：$\tau_{\text{base}} \in \{0.95, 1.15, 1.35\}$ 三档全部精准 `[67, 134]` 达 `98.75%`（坏探头 `80.83%`）；普通笔记本 CPU 单样本推理 **`6.96 ms`（144 Hz）**、批量 **`0.456 ms/样本`**。
- **Origin 2024 统计曲线交付**：`Origin_v11_Fig1_COMSOL_5Seed_vs_EWC_LwF.png`、`Origin_v11_Fig2_SKAB_5Seed_vs_EWC_LwF.png` 与原生工程 `Mycelia_v11_SCI_5Seed_Baselines.opju`。

## [v1.0] — GitHub 开源正式发布版（全跨平台即装即跑 + 零隐私/路径残留 + 双语旗舰文档）
- **全面跨平台化与隐私/路径清洗**：
  - 彻底清除所有代码、JSON 配置、脚本与文档中的个人本机路径残留（全面改用 `Path(__file__).resolve().parent`、`$PSScriptRoot` 与 `--skab-dir` / `SKAB_DATA_DIR` 参数化接口），确保全球开发者在 Windows / Linux / macOS 下 `git clone` 即可复现；
  - 补齐标准开源基础设施：**MIT `LICENSE`**、精简 **`requirements.txt`**、完善 **`.gitignore`**（隔离 `external_data/`）与 30 秒零外部数据依赖的快速体验脚本 **[quick_demo.py](quick_demo.py)**；
  - 通过官方 `privacy_and_size_audit.py` 体检（总大小 ~13.5 MB，单文件最大 1.85 MB，0 嵌套 `.git`、0 隐私信息、0 断链、0 GPL 数据混入）。
- **国际开源旗舰文档与架构图**：
  - 绘制高分辨率系统架构与活体形态发生全景图 **[assets/mycelia_architecture.png](assets/mycelia_architecture.png)**；
  - 编写完整国际英文主 **[README.md](README.md)** 与原生简体中文 **[README_ZH.md](README_ZH.md)**，完整呈现 5 个世界（含本机 COMSOL 5.4 真有限元与 GitHub `waico/SKAB` 真实水循环）的实测对照表、Origin 2024 出版级曲线、诚实局限性分析与 BibTeX 引用。

## [v0.6] — 本机 COMSOL 5.4 真实有限元 (FEM) 离线自动仿真 Skill + GitHub `waico/SKAB` 真实水循环双线验证
- **永久 COMSOL 5.4 离线有限元自动仿真 Skill（`comsol-fem-simulation`）**：
  - 严格离线调用本机 COMSOL Multiphysics 5.4 独立 Java API（`comsolcompile.exe` + 自带 JRE `ModelUtil.initStandalone(false)`），纯 ASCII 目录中转 + 单 JVM 参数化循环 + Java 1.6 语法兼容护栏，零弹窗、零触碰许可/升级设置；
  - 编写 [comsol_sim/MyceliaComsolSim.java](comsol_sim/MyceliaComsolSim.java)，67.2 秒内真实求解 **6 工况 × 30 组参数化 = 180 条 COMSOL 5.4 有限元（BDF 隐式时间步 + 非结构三角网格）瞬态 PDE 轨迹**，输出 6 个可直接在 COMSOL 5.4 GUI 打开的原生 `.mph` 工程、6 张 33×33 FEM 云图 CSV（渲染见 [assets/v06_comsol_fem_snapshots.png](assets/v06_comsol_fem_snapshots.png)）与全量 8 探针数据 `comsol_fem_180runs_probes.csv`。
- **双真实世界严苛防泄露实测**（[v06_real_worlds.py](v06_real_worlds.py)、[archive/run_v06_comsol_skab_experiment.py](archive/run_v06_comsol_skab_experiment.py)，一字未改 `MyceliaLiteBrain` 内核，100% 无 Task ID / 无旧数据回放）：
  - **Track A（本机 COMSOL 5.4 真 FEM，严格按 Run 切分 20 训练 / 10 未见测试，200 步 3 纪元）**：
    - 零误分裂：Step 67（`8.72σ`）与 Step 134（`2.84σ`）精准自发长成 3 柱，总参数仅 **202,131**（比 `FixedTransformer` 230,694 轻 **12.4%**，比 `FixedJEPA` 619,782 轻 **67.4%**）；
    - 终态三纪元综合 **`98.19%`**（Era 1=`99.17%` / Era 2=`96.25%` / Era 3=`99.17%`，Step 180 峰值达 `99.9%`），全面碾压退化至 **`33.33%`** 的固定 Transformer 与固定 JEPA（净胜 **`+64.86%`**）；90% 重度坏探头下达 **`64.17%`**（基线 `26.46%` / `20.21%`）。
  - **Track B（GitHub 开源水循环 8 传感器台架 `waico/SKAB`，严格按独立 CSV 实验文件切分，140 步 2 纪元）**：
    - 采用物理满量程无截断归一化，在 Step 71 阀门节流工况到来时无监督困惑度跃升至 **`3.50σ`** 精准分裂为 2 柱，总参数仅 **135,010**（比 `FixedTransformer` 轻 **41.4%**，比 `FixedJEPA` 轻 **78.2%**）；
    - Era 1 记忆 **`85.94% → 85.94%`（0.0% 遗忘！）**，Era 2 达 **`97.19%`**，全局综合 **`91.56%`**（对比 FixedTF `45.78%`、FixedJEPA `37.66%`，净胜 **`+45.78% ~ +53.90%`**）；85% 故障传感器下达 **`79.75%`**（基线 `43.50%` / `32.50%`）。
- **Origin 2024 出版级交付**：自动输出 4 张 3216×2461 白底科研图（`Origin_v06_Fig1~4*.png`）及原生工程 `Mycelia_v06_COMSOL_And_SKAB.opju`。

## [v0.5] — 真实 2D 偏微分方程（ADR-PDE）多物理场 + Mycelia-Lite 极轻量化内核（比固定基线更小！）
- **真实 2D 物理场引擎（COMSOL 探针格式完全兼容）**（[pde_world.py](pde_world.py)）：
  - 在 RTX 5060 GPU 上批量求解真实 2D 达西渗流-对流扩散反应偏微分方程（$\partial C/\partial t + \mathbf{u}\cdot\nabla C = D\nabla^2 C - \lambda C + S$），采用自适应内子步严格锁定全局 $\text{CFL} \le 0.42$（彻底消除高网格显式数值振荡），4.6 秒解出 10,200 条真实瞬态物理场；
  - 空间布设 8 个物理探针（Domain Point Probes），按不规则连续时间步 $\Delta t$ 采集 $[C, |\nabla C|, \partial C/\partial t]$ 三通道数据，涵盖 3 纪元 6 种真实工况（稳态渗流、周期入口扩散、吸附层饱和穿透波、内部裂隙单点泄漏、双源交叉羽团污染、防渗墙边界击穿激波），叠加 360° 任意流向旋转与 90% 概率 1~2 探头故障注入；
  - 内置 `load_comsol_probe_csv()` 通用解析器，可直接无缝读取 COMSOL 5.4+ 导出的探针 CSV 表格，并自动生成 6 工况物理场云图 [results/v05_pde_field_snapshots.png](results/v05_pde_field_snapshots.png)。
- **Mycelia-Lite 极轻量化自生长内核**（[mycelia_lite.py](mycelia_lite.py)）：
  - 提出**“共享冻结初级感官底座 + 极轻皮层微柱（`d_model=48`, `ood_dim=16`）”**减重机制：第 1 根种子柱发育成熟后，自动锁定共享初级感官底座（`PDESensorStem` 仅 ~1.2K 参数），后续每分裂一根极轻微柱仅增 ~67K 参数；
  - 完整继承 v0.4 的无干预自然律（能力驱动成熟 + 困惑写保护 + 连续突触代谢剪枝）。
- **实测重大里程碑（200 步全自动 PDE 演化，100% Replay-Free & Task-ID-Free）**：
  - **结构与参数量反杀**：从初始 1 柱 **68,017** 参数出发，在 Step 67（Era 2 到来，`6.55σ`）与 Step 135（Era 3 到来后经 Step 134 写保护蓄水溢出，`2.24σ`）零误判精准自发分裂 2 次，最终长成 3 柱总参数量仅 **202,131**——**甚至比固定结构 `FixedTransformer`（230,694）轻 12.4%，比 `FixedJEPA`（619,782）轻 67.4%（轻 3 倍以上）！**
  - **三纪元抗遗忘全面碾压**：Step 200 终态 **Era 1 = `99.58%` / Era 2 = `97.50%` / Era 3 = `90.42%`**，全局综合 **`95.83%`**（`FixedTransformer` 与 `FixedJEPA` 均塌缩至 **`33.33%`**，净胜 **`+62.50%`**）；
  - **重度故障探头鲁棒性**：90% 样本含 1~2 个坏探头下达到 **`62.29%`**（峰值 ~68%），为固定基线（均为 **`20.21%`**）的 **3 倍以上（`+42.08%`）**；表征标准差 `Emb_Std = 1.0354`（零塌缩），活跃液态突触自然代谢至 `92.34%`。
- **Origin 2024 出版级科研交付**：通过 `origin_v05_spec.json` 调用永久 `origin-scientific-plotting` Skill 自动生成 4 张 3216×2461 白底科研图（`Origin_v05_Fig1~4*.png`）及可编辑原生工程 `Mycelia_v05_PDE_Lite.opju`。

## [v0.4] — 能力驱动成熟 + 困惑写保护 (Surprise Write-Gate) + 200 步长周期自然演化
- **核心自然律升级**（[archive/autonomous_evolution.py](archive/autonomous_evolution.py)，依然 100% 无阶段通知 / 无 Task ID / 零旧数据回放）：
  1. **能力驱动成熟律（Competence-Based Maturation）**：柱子须同时满足基础发育期与近期在线掌握度达标才进入成熟态，让慢学习模态拥有足够发育时间，避免未学会前提前误分裂。
  2. **困惑写保护（Surprise Write-Gate / Metaplasticity）**：成熟柱突遇高度陌生新流时本能暂停覆盖写入（并阻止陌生样本污染自身流形标定缓存），只将困惑积攒进蓄水池，彻底杜绝延迟分裂覆盖坏短期记忆，同时偶发 1 步噪点不触发误分裂。
  3. **200 步大规模长周期演化**：数据池扩展至单世界 9,000 条样本流 × 200 高密度连续时间窗（3 纪元自然涌现）。
- **实测重大突破（对比 v0.3）**：
  - **多物理场 6 测点监测（200 步）**：v0.3 中被延迟分裂写坏为 `0.0%` 的 **Era 2 记忆被 100% 救活至 `100.0%`**！最终三纪元并驾齐驱：**`Era 1 = 96.7% / Era 2 = 100.0% / Era 3 = 99.6%`**，无 Task ID 全局综合 **`98.8%`**（坏探头下 **`86.5%`**），较死锁在 `33.3%` 的固定 Transformer 与固定 JEPA 净胜 **`+65.5%`**！且 Step 74 偶发 1 步尖峰成功防抖未误分裂。
  - **2D 视觉空间探索（200 步）**：真实展现“摸索震荡 → 慢慢追上来”过程，在 Era 2 尾段（Step 125~133）与 Era 3 后段（Step 165~200）均成功反超死锁的固定基线，且远古 Era 1 记忆全程维持 `40%~70%` 未归零。
- **永久 Origin 2024 Skill 实战出图**：通过 `origin_v04_spec.json` 一键调用 `origin-scientific-plotting` Skill 自动生成 4 张 3216×2461 白底出版级 PNG (`Origin_v04_Fig1~4*.png`) 与原生工程 `Mycelia_v04_200Steps.opju`。

## [v0.3] — 80 步完全无干预自然演化 & 本机 Origin 2024 科研自动化出图
- **核心理念升级**：撤除人工阶段切分接口，改为极简底层自然律驱动的 `AutonomousMycelia`（[archive/autonomous_evolution.py](archive/autonomous_evolution.py)），初始仅 **1 根种子柱**，在 80 个连续高密度时间窗口（6,600 条样本流 × 3 纪元）中自主犯错、积累困惑度蓄水池、自发分裂与连续“用进废退”代谢。
- **实测真实发现**：
  - 多物理场监测：Step 27 爆发 `8.54σ` 瞬间自发分裂（1→2 柱），Era 1/2 保持 95%~99.6%（固定基线暴跌至 50%）；Step 54~58 在 Era 3 到来时因母柱尚未封存发生延迟分裂，真实暴露出“延迟分裂写坏 Era 2 短期记忆”现象，Step 59 蓄水池溢出醒悟分裂（2→3 柱），最终综合 `66.4%`（固定基线 `33.3%` 的 2 倍），Era 1 长期记忆稳守 `100.0%`。
  - 2D 视觉探索：暴露出 80 步对视觉模态学习时间不足的问题，验证了不同模态需要不同的自主发育周期。
- **Origin 2024 专业科研绘图**：离线 COM 首次跑通 `plot_mycelia_origin.ps1`，输出 4 张 3216×2461 白底 SCI 出版级 PNG 与原生可编辑工程 `Mycelia_Autonomous_80Steps.opju`。

## [v0.2] — 一核双界（视觉 + 6 测点物理监测）无 Task ID 持续学习 3 种子验证
- **核心架构**：完成领域无关的 `MyceliaBrain`（[mycelia_brain.py](mycelia_brain.py)）与跨模态 `VisualWorld` / `PhysicsSensorWorld`（[worlds.py](worlds.py)）。
- **核心机制打通**：
  - 2 层旋转不变几何偏置融合 + 24 维紧致瓶颈 + Tied 全协方差马氏能量 + 自顶向下预测编码（Top-Down Predictive Verification）；
  - 消除 `mean(min)` 的 Jensen 向下偏置，引入抗离群 Median + MAD 能量标定；
  - 严格 **100% Replay-Free（零旧数据回放）** 与 **Task-ID-Free** 持续学习及赫布跨柱剪枝。
- **3 种子实测战绩**：
  - 视觉世界：全部 3 种子自动触发 2→4 柱生长并精准剪断跨团废边至边密度 `33.3%`，旧类留存 `74.7%` / 综合 `72.2%`（固定 Transformer & 固定 JEPA 均为 `0.0%` / `50.0%`）。
  - 物理监测：全部 3 种子自动触发 2→4 柱生长并剪枝至 `33.3%`，旧工况留存 `100.0%` / 综合 `97.4%` / 坏探头诊断 `85.7%`（固定基线仅 `0.0%` / `50.0%` / `35.6%`）。

## [v0.1] — 三大开源底座源码解剖与核心“器官移植”
- 完成 `thousandbrainsproject/tbp.monty` (MIT)、`facebookresearch/eb_jepa` (Apache-2.0)、`mlech26l/ncps` (Apache-2.0) 源码级解剖，编写 [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md) 与规范合规声明 [NOTICE.md](NOTICE.md)。
- 移植并构建 [cmp_protocol.py](cmp_protocol.py)（统一可微皮层消息协议 `CorticalPacket` + E(2) 旋转不变参考系）与 [organs.py](organs.py)（`CfCLiquidOrgan` 液态时间单元 + `EppsPulleyBCSLoss` 特征函数防塌缩 + 单次并行对角掩码 `JEPAEnergyOrgan`）。
