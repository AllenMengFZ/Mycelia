<div align="center">

# Mycelia (智丝) `v2.2`

**A Domain-Agnostic, Self-Growing Cortical Neural Framework Inspired by Thousand Brains, EB-JEPA, and Liquid Neural Circuits**

*"Structure determines function, and function reshapes structure."*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](pyproject.toml)
[![Replay-Free](https://img.shields.io/badge/Continual_Learning-100%25_Replay--Free-10B981.svg)](#key-experimental-results)
[![Task-ID-Free](https://img.shields.io/badge/Inference-100%25_Task--ID--Free-8B5CF6.svg)](#key-experimental-results)
[![Boundary-Free](https://img.shields.io/badge/Mitosis-Zero_Era_Boundaries-F59E0B.svg)](#key-experimental-results)

**English** | [**简体中文 (Chinese README)**](README_ZH.md) | [**Changelog**](CHANGELOG.md) | [**Architecture Anatomy**](ANATOMY_AND_TRANSPLANT.md) | [**Open-Source Notices**](NOTICE.md)

</div>

---

<p align="center">
  <img src="assets/mycelia_architecture.png" alt="Mycelia Architecture & Biological Morphogenesis" width="100%"/>
</p>

## What's New in `v2.2`, `v2.1` & `v2.0`

- **NEW (`v2.2`) — `Mycelia-LLM` (Track A): Standalone Chinese Self-Growing LLM Brain on `Qwen2.5-1.5B-Instruct` + Interactive Chat (`chat_mycelia_llm.py`)**:
  - Completely decoupled from `Mycelia-VLM` (`v2.1`, Track B). Grafts Mycelia onto frozen `Qwen/Qwen2.5-1.5B-Instruct` (1.54B params, Apache-2.0, `~3.0 GB` VRAM in `bf16`) with `2.18M`-param hot-swappable LoRA cortical columns (`0.14%` of backbone each!).
  - Across **3 distinct Chinese specialist domains** (Mine/Industrial Safety SOP → Proprietary `Mycelia-DSL` Code Compiler → Original Sci-Fi Artifact Appraisal Guild) with **0 era boundaries, 0 replay, 0 Task IDs**:
    - Exact first-step mitosis at **Step 31 (`8.01σ`)** & **Step 61 (`9.50σ`)** (`1 → 3` LoRA columns = `6.54M` total params) and **`100.0%` routing accuracy across all 4 worlds** (3 learned domains + everyday Chinese QA fallback!).
    - Retains **`75.0%`** Era-1 core safety SOP, **`87.5%`** Era-2 DSL code compilation, and **`75.0%`** Era-3 lore appraisal (`79.2%` semantic avg, `95.8%` protocol avg) vs **Naive Sequential LoRA collapsing to `0.0%` on Era 1, `6.2%` on Era 2, AND corrupting 75% of everyday Chinese questions (`GenClean = 25.0%`)** — turning *"How to cook tomato & egg"* and *"Chicken & Rabbit math problem"* into fantasy artifact jargon!
    - **`100.0%` Base-Cortex Fallback on Everyday Chinese QA & Math (`GenClean = 100.0%`)** — zero loss of Qwen2.5's native fluency or reasoning!

- **`v2.1` — `Mycelia-VLM` (Track B): Native Multimodal Vision-Language Grafting (`SmolVLM-500M` + Hot-Swappable Self-Growing LoRA Columns + Base-Cortex Fallback)**:
  - Grafts Mycelia onto a single frozen `HuggingFaceTB/SmolVLM-500M-Instruct` (507M params, Apache-2.0, **< 2 GB VRAM** on an RTX 5060 Laptop!) so the living brain **genuinely sees real images, reasons, and generates fluent natural language**!
  - Across **3 unseen real-image multimodal domains** (Marine Wildlife Photos → Urban Vehicle Dispatch Photos → Genuine COMSOL 5.4 2D FEM Contour Maps) with **0 era boundary signals, 0 replay, 0 Task IDs**:
    - Autonomously triggers exact mitosis on the VERY FIRST STEP of Era 2 (**Step 41, `8.71σ`**) and Era 3 (**Step 81, `9.21σ`**), growing `1 → 3` hot-swappable LoRA columns (`2.08M` params/col = `6.24M` total, `1.23%` of backbone).
    - Achieves **`100.0%`** Task-ID-free domain routing, **`100.0%`** protocol compliance, and **`74.3%`** exact visual-object + code generation accuracy (`E1 62.0% / E2 90.0% / E3 70.8%`) — **2× higher than Naive Sequential LoRA (`37.3%`, which forgets Era 1 down to `2.0%` and Era 2 to `14.0%`!)**.
    - **100.0% Native Base-Cortex Fallback on Everyday General VQA**: Never-trained everyday photos route automatically to `base_cortex (disable_adapter(), 0.000000 diff)`, avoiding the catastrophic jargon hallucination suffered by Naive LoRA (which described an unseen castle photo as `"Hint-to-Crack-Leak - Adsorbent-Bag - Wall-Pipe"`!).
    - Includes interactive CLI **[chat_mycelia_vlm.py](chat_mycelia_vlm.py)** so anyone can feed local images + questions and inspect live cortical routing!

- **`v2.0` — Conquered 10-Era Split-CIFAR-100 (100 Classes, 3 Seeds, Self-Supervised `DINOv2-ViT-S/14`)**:
  - **27/27 Exact Autonomous Mitosis Events** (`1 → 10` micro-columns across 3/3 seeds with **zero era boundary signals, zero replay, zero Task IDs**, totaling only **1.43M trainable parameters** — 15× lighter than ViT-S / 60× lighter than ViT-B).
  - **`83.43 ± 0.11%`** clean 100-class accuracy (`+27.45%` over `v1.1`, `+69.1%–+73.6%` over Oracle-Boundary `LwF`/`EWC`/`Naive`, `+2.18%` over `NCM-CLS`, and within `0.23%` of static `Whitened-NCM-CLS 83.66%` — with **near-zero forgetting**: Era 1 `85.5%` vs Era 10 `86.2%`).
  - **Beats Non-Continual Joint MLP Under Real RGB Pixel Occlusion**: At **44.4% destroyed raw image area**, `Mycelia v2.0` scores **`57.18 ± 0.23%`**, beating even the non-continual `Joint Upper-Bound MLP (54.66%)` by **`+2.52%`** while its unsupervised cross-patch JEPA radar suppresses occluded quadrants by **`9.10×` (33% occ) / `4.31×` (44% occ)**!
- **Installable Modular PyTorch Package (`mycelia/` + `pyproject.toml`)**:
  - `pip install -e .` gives clean imports (`from mycelia import MyceliaCorticalBrain, MyceliaLiteBrain, CorticalPacket`) with **7 automated core unit tests** (`python -m unittest discover -s tests -v`) and 100% backward compatibility with all `v0.1–v1.1` scripts.
- **Universal Stem-Space Online Shrinkage Whitening**:
  - Eliminates multi-column "black-hole" routing collapse (`route_acc`: `56.27% → 84.72%`, column wins evenly balanced `933–1,058` out of 1,000 per era) using only compact `D × D` within-class scatter matrices — **zero stored images or old feature buffers**.

---

## Why Mycelia?

Mainstream deep learning architectures (Transformers, fixed-backbone JEPAs) lock their neural topology before training begins and rely on massive data replay to avoid catastrophic forgetting. When deployed in evolving physical, industrial, or visual worlds—where **new unseen regimes emerge dynamically** and **sensors/pixels fail unexpectedly**—fixed architectures either overwrite past knowledge (forgetting drops to `0%`) or require expensive full retraining.

**Mycelia** (named after living fungal mycelial networks) lets **structural morphogenesis co-evolve with experience**:
1. **Competence-Based Maturation** ensures immature columns master their current era before locking in;
2. **Dual-Channel Free-Energy Surprise + True LIF Accumulator** (`R_t = 0.75 R_{t-1} + excess`) fuses sensory manifold novelty with pre-update prediction error and immediately activates the **Surprise Write-Gate** to halt destructive overwriting;
3. **Spontaneous Mitosis (Neurogenesis)** locks the shared primary sensory stem, seals the mature column, and sprouts a new lightweight cortical micro-column (`~67K` edge physics / `~143K` 100-class vision);
4. **Continuous Metabolism** dynamically prunes weak `CfC` liquid synapses and redundant inter-column Hebbian edges;
5. **Task-ID-Free Energy Routing & Unsupervised JEPA Sensor Gating** routes unseen inputs to the lowest-energy column while automatically masking broken probes or occluded image quadrants in a single forward pass.

---

## Key Experimental Results

All Mycelia benchmarks below operate under strict **100% Replay-Free**, **100% Task-ID-Free**, and **Zero Manual Era Boundary** protocols (whereas `EWC` and `LwF` are explicitly granted oracle era boundaries!).

### Track 0A (`v2.2`): Chinese Self-Growing LLM Continual Learning (`Qwen2.5-1.5B-Instruct`, 3 Specialist Domains + Everyday QA)

| Model | Era Boundaries | LoRA Params | Auto Mitosis | Era 1 (Safety SOP) | Era 2 (Mycelia-DSL) | Era 3 (Artifact Lore) | Everyday Chinese QA & Math (`GenClean`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mycelia-LLM` (3 Auto LoRA Cols)** | **0 (Blind)** | **6.54M** *(0.42%)* | **Step 31 (`8.01σ`)<br>Step 61 (`9.50σ`)** | **`75.0%`** *(Proto/Route 100%)* | **`87.5%`** *(Route 100%)* | **`75.0%`** *(Route 100%)* | **`100.0%`** (`100%` Base-Cortex Fallback!) |
| `Naive Sequential LoRA` *(1 LoRA)* | None | 2.18M | Fixed | **0.0%** *(Scrambled!)* | **6.2%** *(Forgot!)* | 68.8% | **25.0%** *(75% brainwashed into lore jargon!)* |
| `Frozen Base Qwen2.5-1.5B` | N/A | 0 | Frozen | 0.0% | 31.2% | 0.0% | 100.0% (zero private-domain skills) |

### Track 0B (`v2.1`): Native Multimodal Vision-Language Continual Learning (`SmolVLM-500M`, Real Photos + COMSOL FEM Maps)

| Model | Era Boundaries | LoRA Params | Auto Mitosis | Era 1 (Marine) | Era 2 (Fleet) | Era 3 (COMSOL FEM) | 3-Era Exact Avg | Everyday General VQA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mycelia-VLM` (3 Auto LoRA Cols)** | **0 (Blind)** | **6.24M** *(1.23%)* | **Step 41 (`8.71σ`)<br>Step 81 (`9.21σ`)** | **`62.0%`** *(Route 100%)* | **`90.0%`** *(Route 100%)* | **`70.8%`** *(Route 100%)* | **`74.3%`** *(Protocol 100%)* | **`100%` Base-Cortex Fallback** (`"An apple is red and round."`) |
| `Naive Sequential LoRA` *(1 LoRA)* | None | 2.08M | Fixed | **2.0%** *(Forgot!)* | **14.0%** *(Forgot!)* | 95.8% | 37.3% | Hallucinates FEM jargon on castle photos! |
| `Frozen Base SmolVLM-500M` | N/A | 0 | Frozen | 0.0% | 0.0% | 0.0% | 0.0% | 100% fluent (zero domain skills) |

### Track 1: Mainstream AI Continual-Learning Benchmark — 10-Era Split-CIFAR-100 (`v2.0`, 3 Seeds, `DINOv2-ViT-S/14`)

| Model | Era Boundaries | Trainable Params | Auto Mitosis (3/3 Seeds) | Clean 100-Class | 33.3% Real Pixel Occ | 44.4% Real Pixel Occ | JEPA Clean/Occ Weight Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Joint Upper-Bound MLP (Non-CL)* | *All jointly* | *710K* | *Fixed* | *87.76%* | *66.58%* | *54.66%* | — |
| **`Mycelia v2.0 (Foveal10)`** | **0 (Blind)** | **1.43M (10 cols)** | **9/9 exact (27/27)** | **`83.43 ± 0.11%`** | **`66.20 ± 0.09%`** | **`57.18 ± 0.23%`** *(+2.52% > Joint!)* | **`9.10× / 4.31×`** |
| *└ Ablation: `Foveal10` No-JEPA-Gate* | 0 (Blind) | 1.43M | 9/9 exact | 83.53 ± 0.09% | 65.39 ± 0.26% *(↓0.81%)* | 55.95 ± 0.49% *(↓1.23%)* | 1.00× |
| **`Mycelia v2.0 (9-Patch Spatial)`** | **0 (Blind)** | **1.43M (10 cols)** | **9/9 exact (27/27)** | **`81.14 ± 0.26%`** | **`62.61 ± 0.38%`** *(> WNCM-Patch)* | **`51.92 ± 0.14%`** *(> WNCM-Patch)* | **`7.34× / 4.00×`** |
| *└ Ablation: `9-Patch` No-JEPA-Gate* | 0 (Blind) | 1.43M | 9/9 exact | 81.75 ± 0.09% | 60.89 ± 0.34% *(↓1.72%)* | 48.79 ± 0.55% *(↓3.13%)* | 1.00× |
| `Whitened-NCM (DINOv2 CLS)` *(Static)* | N/A | 186K (table) | Static | 83.66 ± 0.00% | 66.63 ± 0.00% | 58.00 ± 0.00% | — |
| `Whitened-NCM (PatchAvg)` *(Static)* | N/A | 186K (table) | Static | 82.19 ± 0.00% | 62.29 ± 0.00% | 50.99 ± 0.00% | — |
| `NCM (DINOv2 CLS)` *(Static)* | N/A | 38.4K | Static | 81.25 ± 0.00% | 63.47 ± 0.00% | 54.54 ± 0.00% | — |
| `Mycelia v1.1 (Direct Port)` | 0 (Blind) | 1.33M (10 cols) | 9/9 exact | 55.98 ± 0.83% | 36.47 ± 1.13% | 24.96 ± 1.69% | — |
| `LwF` *(Oracle Boundary)* | **Oracle** | 710K | Fixed | 14.34 ± 0.10% | 11.32 ± 0.47% | 10.04 ± 0.42% | — |
| `EWC` *(Oracle Boundary)* | **Oracle** | 710K | Fixed | 10.06 ± 0.35% | 9.30 ± 0.11% | 8.72 ± 0.04% | — |
| `Naive Fine-Tune` | None | 710K | Fixed | 9.86 ± 0.06% | 9.17 ± 0.06% | 8.56 ± 0.04% | — |

> **Latency (10 grown columns)**: Batch `B=64` achieves **`0.737 ms/img` (CPU)** & **`0.857 ms/img` (GPU)** (>1,160–1,350 img/s); single-sample `B=1` runs in **`22.4 ms` (CPU, 45 Hz)**.

### Track 2: Real Multi-Physics FEM & Industrial Sensor Streams (`v0.5–v1.1`, 5-Seed Statistical Suite)

| Domain / World | Model | Final Params | Auto Mitosis | Held-Out Multi-Era Avg | Era-1 Forgetting / Retention | Heavy Faulty Sensors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COMSOL 5.4 Real FEM (5-Seed)** *(v1.1)*<br>180 parametric FEM runs, 8 probes, 360° rotations, 3 eras / 6 regimes | **`Mycelia-Lite`** | **202,131** *(12.4% < TF)* | **5/5 exact `[67, 134]`** | **`92.58 ± 2.60%`**<br>*(v0.6 peak 99.9%)* | Near-zero forgetting | **`70.88 ± 6.09%`** *(90% faulty)* |
| | `LwF (Oracle)` / `EWC (Oracle)` | 230,694 | Fixed | 37.06% / 33.33% | Severe forgetting | 24.5% / 22.9% |
| | `FixedTF` / `FixedJEPA` | 231K / 620K | Fixed | 33.33% / 33.33% | 0.0% / 0.0% / 100% | 26.5% / 20.2% |
| **Real Water-Loop `waico/SKAB` (5-Seed)** *(v1.1)*<br>46,806 1 Hz rows × 8 sensors, held-out experiment CSVs, 2 eras | **`Mycelia-Lite`** | **148.4K avg** *(35.6% < TF)* | **5/5 Era-2 split** | **`78.38 ± 10.03%`**<br>*(v0.6 single 91.56%)* | **`1.00 ± 1.57%` forget**<br>*(26× < sensory-only!)* | **`64.10 ± 9.04%`** *(85% faulty)* |
| | `LwF` / `EWC` / `FixedTF` / `FixedJEPA` | 231K–620K | Fixed | 49.3%–50.1% | Severe forgetting | 32.5%–43.5% |
| **GPU 2D ADR-PDE Multi-Physics** *(v0.5)*<br>10,200 CFL-stable ($\le 0.42$) PDE runs, 3 eras | **`Mycelia-Lite`** | **202,131** | Step 67 / 135 | **`95.83%`** | **99.6% / 97.5% / 90.4%** | **`62.29%`** *(vs 20.21%)* |

> **Edge Latency (COMSOL 3-col `Mycelia-Lite`)**: Laptop CPU `B=1` **`6.96 ms` (144 Hz)**, CPU `B=32` **`0.456 ms/sample`**, GPU `B=32` **`0.626 ms/sample`**.

---

## Visual Showcase (`Origin 2024` 300+ DPI Publication Figures)

### 1. `v2.1` Multimodal VLM Grafting & `v2.0` 10-Era Split-CIFAR-100
| `Mycelia-VLM` 1→3 LoRA Mitosis on `SmolVLM-500M` (`v2.1`) | 10-Era Split-CIFAR-100 (3-Seed Mean, `v2.0`) |
| :---: | :---: |
| <img src="Origin_v21_Fig1_VLM_Morphogenesis_DualY.png" width="100%"/> | <img src="Origin_v20_Fig1_SplitCIFAR100_10Era_Curves.png" width="100%"/> |
| **Autonomous 1→10 Mitosis & 9 Surprise Pulses (`v2.0`)** | **Real RGB Pixel Occlusion (Beats Joint MLP at 44%!)** |
| <img src="Origin_v20_Fig2_CIFAR100_Morphogenesis_DualY.png" width="100%"/> | <img src="Origin_v20_Fig3_CIFAR100_Pixel_Occlusion.png" width="100%"/> |

### 2. Genuine COMSOL 5.4 FEM Fields & Real Industrial `waico/SKAB` Water-Loop Testbed
<p align="center">
  <img src="v06_comsol_fem_snapshots.png" alt="COMSOL 5.4 FEM 6 Physical Regimes" width="96%"/>
</p>

| COMSOL 5.4 Surprise-Driven Mitosis (1→2→3 Cols) | Real `waico/SKAB` Water-Loop (5-Seed vs EWC/LwF) |
| :---: | :---: |
| <img src="Origin_v06_Fig3_COMSOL_Morphogenesis_DualY.png" width="100%"/> | <img src="Origin_v11_Fig2_SKAB_5Seed_vs_EWC_LwF.png" width="100%"/> |

> Native editable Origin 2024 `.opju` workbooks (`Mycelia_v20_SplitCIFAR100.opju`, `Mycelia_v11_SCI_5Seed_Baselines.opju`, `Mycelia_v06_COMSOL_And_SKAB.opju`, `Mycelia_v05_PDE_Lite.opju`) and COMSOL 5.4 `.mph` models (`comsol_sim/comsol_regime0..5.mph`) are included for full transparency.

---

## Quickstart & Python Library API

### 1. Install `mycelia-brain` (`pip install -e .`)
```bash
git clone https://github.com/AllenMengFZ/Mycelia.git
cd Mycelia
pip install -e .                  # Core PyTorch library (physics / custom cortical stems)
pip install -e ".[vision]"        # Optional: adds torchvision for Split-CIFAR-100 / vision stems
python -m unittest discover -s tests -v   # Run all 7 core unit tests (~2.5s)
```

### 2. Plug Mycelia into Any Custom Continual-Learning Stream (15 Lines)
```python
import torch
from mycelia import FrozenVisionCorticalStem, MyceliaCorticalBrain

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
brain = MyceliaCorticalBrain(
    shared_stem=FrozenVisionCorticalStem(patch_dim=384, grid_size=3, include_fovea=True),
    d_stem=384, d_model=64, ood_dim=48, num_total_classes=100,
    num_spatial_sensors=9, has_foveal_sensor=True, device=device,
)

# Stream batches continuously — NEVER pass era IDs or replay old data!
for step, (patches, global_cls, labels) in enumerate(your_continual_stream, start=1):
    info = brain.live_one_step(step, {"patches": patches, "global": global_cls}, labels)
    # info["grew_now"] == 1 whenever Surprise + LIF autonomously sprouts a new cortical column!

# Task-ID-Free inference with automatic unsupervised JEPA bad-patch / faulty-sensor gating:
preds = brain({"patches": test_patches, "global": test_cls})["preds"]
```

### 3. Reproduce Full Benchmarks
```bash
# 30-second zero-setup COMSOL 5.4 FEM live self-growing demo (GPU or CPU)
python quick_demo.py

# v2.2 (Track A): Graft Mycelia onto Qwen2.5-1.5B-Instruct (3 Chinese domains) & launch live Chinese chat!
pip install -e ".[vlm]"
python run_v22_llm_qwen_benchmark.py --steps-per-era 30 --batch-size 4
python chat_mycelia_llm.py

# v2.1 (Track B): Graft Mycelia onto SmolVLM-500M (3 real-image multimodal eras) & launch interactive chat!
pip install -e ".[vlm]"
python run_v21_vlm_multimodal.py --steps-per-era 40 --batch-size 4
python chat_mycelia_vlm.py

# v2.0: 3-Seed 10-Era Split-CIFAR-100 + Real RGB Pixel Occlusion (auto-downloads CIFAR-100 & DINOv2)
python run_v20_cifar100_benchmark.py --backbone dinov2_vits14 --seeds 2026 2027 2028

# v1.1: 5-Seed SCI Statistical Suite (COMSOL 5.4 + waico/SKAB vs EWC/LwF + latency)
git clone https://github.com/waico/SKAB.git external_data/SKAB
python run_v11_sci_reinforcement.py --skab-dir external_data/SKAB/data

# v0.5 / v0.6: GPU 2D ADR-PDE & COMSOL 5.4 FEM standalone tracks
python run_v05_pde_experiment.py
python run_v06_comsol_skab_experiment.py --skip-skab
```

---

## Open-Source Organ Transplants & Attribution

See [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md) and [NOTICE.md](NOTICE.md) for complete source-level attribution:

| Module in Mycelia | Upstream Open-Source Inspiration | License | What Was Transplanted / Adapted |
| :--- | :--- | :---: | :--- |
| `mycelia/protocol.py` | [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) | MIT | Differentiable `CorticalPacket` protocol & E(2) rotation-invariant reference frames |
| `mycelia/organs.py` | [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) | Apache-2.0 | Epps-Pulley BCS anti-collapse & 1-pass diagonal-masked JEPA energy radar |
| `mycelia/organs.py` | [`mlech26l/ncps`](https://github.com/mlech26l/ncps) | Apache-2.0 | Closed-form continuous-time (`CfC`) liquid dynamics & dynamic `synapse_mask` pruning |
| `mycelia/cortical_brain.py` & `lite_brain.py` | **Mycelia Original Core** | MIT | Dual-Channel Surprise + LIF mitosis, write-gate, online replay-free shrinkage whitening & JEPA gating |
| `mycelia/vision_stem.py` *(eval loader)* | [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2) | Apache-2.0 | Optional frozen self-supervised vision foundation stem (downloaded on demand, not bundled) |
| `v06_real_worlds.py` *(eval loader)* | [`waico/SKAB`](https://github.com/waico/SKAB) | GPL-3.0 | External real water-loop benchmark (NOT bundled in this repo; cloned separately by user) |

---

## Honest Limitations & Next Frontiers

We value scientific transparency over hype. Verified current boundaries of `Mycelia v2.0`:
1. **Static Classification vs. Static Lookup Tables**: On clean static Split-CIFAR-100, `Mycelia v2.0 (83.43%)` matches within `0.23%` of a pure static whitened prototype table (`Whitened-NCM-CLS 83.66%`). Mycelia's true structural advantage shines when **dynamical sequence modeling (`CfC`)**, **boundary-free self-growing modularity**, and **localized sensor/pixel corruption** matter — not as a replacement for static lookup tables on clean IID photos.
2. **Ultra-Long Horizons (50–100+ Eras)**: Growing one `~67K–143K` micro-column per era stays ultra-light up to ~10–20 eras (`1.43M` params), but lifelong 100-era scaling will require **sleep-phase column consolidation / merging** to bound parameter growth sub-linearly.
3. **Label-Free Embodied Closed-Loop Control (Next Frontier)**: In supervised continual streams, Dual-Channel Surprise pairs unsupervised sensory novelty with pre-update classification RPE. Extending Mycelia to **unlabeled closed-loop robotics / continuous control** (replacing classification RPE with **action-conditioned next-state world-model prediction error**) is our planned next milestone!

---

## Repository Structure

```text
Mycelia/
├── pyproject.toml                       # PEP 621 installable package config (`pip install -e .`)
├── mycelia/                             # Clean self-contained Python library (v2.0)
│   ├── __init__.py                      # Public API exports
│   ├── protocol.py                      # CorticalPacket + E(2) rotation-invariant frames
│   ├── organs.py                        # CfCLiquidOrgan + EppsPulleyBCSLoss + JEPAEnergyOrgan
│   ├── lite_brain.py                    # MyceliaLiteBrain (v0.5–v1.1 ultra-light edge brain)
│   ├── cortical_brain.py                # MyceliaCorticalBrain (v2.0 scalable whitened cortical brain)
│   └── vision_stem.py                   # Frozen DINOv2 / ConvNeXt patch stem + RGB pixel occlusion
├── tests/test_mycelia_core.py           # 7 automated core unit tests (E(2), JEPA mask, CfC, mitosis)
├── run_v20_cifar100_benchmark.py        # v2.0 3-seed 10-era Split-CIFAR-100 + RGB occlusion suite
├── run_v11_sci_reinforcement.py         # v1.1 5-seed COMSOL + SKAB vs EWC/LwF + latency suite
├── quick_demo.py                        # 30-second zero-setup COMSOL 5.4 FEM live demo
├── comsol_sim/                          # COMSOL 5.4 Java source, 6 native .mph models & 180-run CSV
├── Origin_v20_Fig1~3*.png               # Origin 2024 300+ DPI v2.0 figures (+ .opju workbook)
├── LICENSE / NOTICE.md / CHANGELOG.md / ANATOMY_AND_TRANSPLANT.md / README_ZH.md
```

---

## Citation

```bibtex
@software{mycelia2026,
  author       = {AllenMengFZ},
  title        = {Mycelia: A Domain-Agnostic, Self-Growing Cortical Framework for Replay-Free Continual Learning},
  year         = {2026},
  version      = {2.0.0},
  url          = {https://github.com/AllenMengFZ/Mycelia}
}
```
