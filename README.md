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

`mycelia_brain.py` 中的 `MyceliaBrain` **不含任何“图片”“像素”“波形”硬编码**。只需在 `worlds.py` 中写一个不到 20 行的极简 `SensorAdapter` 将观测打包为统一 `CorticalPacket`，同一个大脑内核即可无缝运行在：
1. **世界 1（2D 视觉局部探索）**：360° 旋转、大块遮挡、Stage 1→2 严禁复习旧类的持续学习；
2. **世界 2（6 测点多物理场连续监测）**：不规则连续采样 $\Delta t$、单/双故障探头注入、Stage 1→2 新异常突变工况持续学习。

## 三、快速运行与查看

- **阶段对照总看板**：双击 **`dashboard.html`**；
- **v0.4 200 步长周期自然无干预演化（困惑写保护 + Origin 2024 出版级曲线）**：
  - 数据表：`autonomous_physics_200steps.csv`、`autonomous_visual_200steps.csv`（单世界 9,000 条流 × 200 密集步）
  - 原生 Origin 2024 工程（双击可直接二次精修/导出 EPS/PDF/TIFF）：**`Mycelia_v04_200Steps.opju`**
  - 4 张 3216×2461 超清白底科研图：`Origin_v04_Fig1_Physics_200Step_Accuracy.png`、`Origin_v04_Fig2_Physics_3Era_Retention.png`、`Origin_v04_Fig3_Physics_Morphogenesis_DualY.png`、`Origin_v04_Fig4_Visual_200Step_CatchUp.png`
  - 复现 200 步实验：`python autonomous_evolution.py`；复现 Origin Skill 自动出图：传入 `origin_v04_spec.json` 调用 `origin_plot_template.ps1`；
- **Git 版本历史**：本项目已建规范本地 Git 仓库（`v0.1` → `v0.2` → `v0.3` → `v0.4`），可用 `SourceGit` 或 `GitHub Desktop` 直接打开查看每次架构改动与实验对比（详见 [CHANGELOG.md](CHANGELOG.md)）；
- 一键重新在 RTX 5060 GPU 上复现双世界 3 种子阶段对比实验：双击 **`一键运行Mycelia实验.bat`**。
