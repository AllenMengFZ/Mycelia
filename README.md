# Mycelia（智丝）— 通识自生长千脑神经形态原型框架

> **核心哲学**：“结构决定功能，功能反过来重塑结构。”  
> **Mycelia** 取意于自然界最具自组织生命力的**真菌菌丝网络**——哪里遇到陌生养分（高 Surprise 新知识），就自动分叉长出新的功能分支；冗余无效的连接，则在协作演化中自动修剪萎缩。

## 一、从三大开源底座移植了什么？（严格规范署名，详见 [NOTICE.md](NOTICE.md) 与 [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md)）

| 器官模块 | 来源开源项目 | 开源协议 | 本地归档位置 |
| :--- | :--- | :---: | :--- |
| 统一皮层消息协议 (`cmp_protocol.py`) | `thousandbrainsproject/tbp.monty` | MIT | `D:\开源工具库\AI与大模型工具\tbp.monty\` |
| Epps-Pulley BCS 防塌缩 + 能量预测 (`organs.py`) | `facebookresearch/eb_jepa` | Apache-2.0 | `D:\开源工具库\AI与大模型工具\eb_jepa\` |
| 闭式连续时间液态单元 CfC + 突触掩码 (`organs.py`) | `mlech26l/ncps` | Apache-2.0 | `D:\开源工具库\AI与大模型工具\ncps\` |
| **Surprise 活体生长/赫布剪枝/无TaskID路由** (`mycelia_brain.py`) | **Mycelia 原创核心** | — | 本项目 |

## 二、为什么说它是“通识性”的？

`mycelia_brain.py` / `mycelia_lite.py` 中的核心大脑**不含任何“图片”“像素”“波形”硬编码**。只需编写不到 20 行的极简 `SensorAdapter` / `SensorStem` 将观测打包为统一 `CorticalPacket`，同一个大脑内核即可无缝运行在：
1. **世界 1（2D 视觉局部探索）**：360° 旋转、大块遮挡、Stage 1→2 严禁复习旧类的持续学习；
2. **世界 2（6 测点多物理场连续监测）**：不规则连续采样 $\Delta t$、单/双故障探头注入、多纪元新异常突变工况持续学习；
3. **世界 3（v0.5 GPU 2D ADR-PDE 多物理场，`pde_world.py`）**：严格满足 $\text{CFL}\le 0.42$ 的 2D 达西渗流–对流扩散反应瞬态求解器；
4. **世界 4（v0.6 本机 COMSOL Multiphysics 5.4 真实有限元 FEM，`comsol_sim/` + `v06_real_worlds.py`）**：由 COMSOL 5.4 离线 Java API 实算 180 条非结构三角网格 BDF 隐式有限元瞬态场（含 6 个原生 `.mph` 工程），严格按独立 Run 切分未见测试；
5. **世界 5（v0.6 GitHub 开源真实水循环 8 传感器台架 `waico/SKAB`）**：只读接入国际开源水循环管道与泵体实测 CSV（46,806 条 1Hz 物理数据，按独立 CSV 文件严格切分训练/测试），同一 `Mycelia-Lite` 内核零改动直出 **91.56%**（0.0% 遗忘）！

## 三、快速运行与查看

- **v0.6 本机 COMSOL 5.4 真有限元 (FEM) + GitHub `waico/SKAB` 双真实世界实测（最新里程碑！）**：
  - COMSOL 5.4 源码与 6 个可双击打开的原生 `.mph` 工程：`comsol_sim/MyceliaComsolSim.java`、`comsol_sim/comsol_regime0..5.mph`
  - 6 工况 COMSOL 5.4 真实有限元云图与 8 探针实景：**`v06_comsol_fem_snapshots.png`**
  - 原生 Origin 2024 工程：**`Mycelia_v06_COMSOL_And_SKAB.opju`**
  - 4 张 3216×2461 白底出版级科研图：`Origin_v06_Fig1_COMSOL_FEM_Accuracy.png`、`Origin_v06_Fig2_COMSOL_3Era_Retention.png`、`Origin_v06_Fig3_COMSOL_Morphogenesis_DualY.png`、`Origin_v06_Fig4_SKAB_Real_WaterLoop.png`
  - 复现脚本：`python run_v06_comsol_skab_experiment.py`（数据详见 `v06_comsol_fem_200steps.csv`、`v06_skab_real_140steps.csv`、`v06_summary.json`）
- **v0.5 真实 2D PDE 多物理场 + `Mycelia-Lite` 轻量化自生长**：
  - 核心代码：`pde_world.py`（2D ADR-PDE 求解器 + COMSOL CSV 接口）、`mycelia_lite.py`（共享冻结底座 + 极轻微柱，3 柱总计仅 202K 参数，轻于 231K 的 FixedTransformer 与 620K 的 FixedJEPA）、`run_v05_pde_experiment.py`
  - 6 工况真实物理场云图与 8 探针布设：**`v05_pde_field_snapshots.png`**
  - 原生 Origin 2024 工程（双击可直接二次编辑/导出 EPS/PDF/TIFF）：**`Mycelia_v05_PDE_Lite.opju`**
  - 4 张 3216×2461 白底出版级科研图：`Origin_v05_Fig1_PDE_200Step_Accuracy.png`、`Origin_v05_Fig2_PDE_3Era_Retention.png`、`Origin_v05_Fig3_PDE_Morphogenesis_DualY.png`、`Origin_v05_Fig4_Lite_Params_And_Synapses.png`
  - 一键复现：`python run_v05_pde_experiment.py`（RTX 5060 全程约 2.5 分钟），并用 `origin_v05_spec.json` 触发 Origin 自动出图；
- **阶段对照总看板**：双击 **`dashboard.html`**；
- **v0.4 200 步长周期自然无干预演化（困惑写保护 + Origin 2024 出版级曲线）**：
  - 数据表：`autonomous_physics_200steps.csv`、`autonomous_visual_200steps.csv`（单世界 9,000 条流 × 200 密集步）
  - 原生 Origin 2024 工程：**`Mycelia_v04_200Steps.opju`**
  - 4 张超清白底科研图：`Origin_v04_Fig1~4*.png`
- **Git 版本历史**：本项目已建规范本地 Git 仓库（`v0.1` → `v0.2` → `v0.3` → `v0.4` → `v0.5`），可用 `SourceGit` 或 `GitHub Desktop` 直接打开查看每次架构改动与实验对比（详见 [CHANGELOG.md](CHANGELOG.md)）；
- 一键重新在 RTX 5060 GPU 上复现双世界 3 种子阶段对比实验：双击 **`一键运行Mycelia实验.bat`**。
