<div align="center">

# Mycelia (智丝)

**A Domain-Agnostic, Self-Growing Cortical Framework Inspired by Thousand Brains, EB-JEPA, and Liquid Neural Circuits**

*"Structure determines function, and function reshapes structure."*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![Replay-Free](https://img.shields.io/badge/Continual_Learning-100%25_Replay--Free-10B981.svg)](#key-experimental-results)
[![Task-ID-Free](https://img.shields.io/badge/Inference-100%25_Task--ID--Free-8B5CF6.svg)](#key-experimental-results)

**English** | [**简体中文 (Chinese README)**](README_ZH.md) | [**Changelog**](CHANGELOG.md) | [**Architecture Anatomy**](ANATOMY_AND_TRANSPLANT.md) | [**Open-Source Notices**](NOTICE.md)

</div>

---

<p align="center">
  <img src="assets/mycelia_architecture.png" alt="Mycelia-Lite v1.0 Architecture & Biological Morphogenesis" width="100%"/>
</p>

## Why Mycelia?

Mainstream deep learning architectures (Transformers, fixed-backbone JEPAs) lock their neural topology before training begins and rely on massive data replay to avoid catastrophic forgetting. When deployed in evolving physical or industrial worlds—where **new unseen regimes emerge dynamically** and **sensors fail unexpectedly**—fixed architectures either overwrite past knowledge (forgetting drops to `0%`) or require expensive full retraining.

**Mycelia** (named after living fungal mycelial networks) takes a different path: **let structural morphogenesis co-evolve with experience**.
Starting from a single lightweight micro-column (**68K parameters**), Mycelia monitors its own internal **Surprise (novelty energy)** without ever being told task boundaries or replaying old training data. When an unfamiliar physical era emerges:
1. **Competence-Based Maturation** ensures immature columns finish learning before locking in;
2. **Surprise Write-Gate (Metaplasticity)** immediately pauses destructive weight overwriting upon sudden novelty spikes;
3. **Spontaneous Mitosis (Neurogenesis)** locks the shared primary sensory stem (~1.2K params), seals the mature column, and sprouts a new lightweight micro-column (~67K params);
4. **Continuous Metabolism** dynamically prunes weak `CfC` liquid synapses and redundant inter-column Hebbian edges;
5. **Task-ID-Free Energy Routing & Sensor Gating** routes unseen test inputs to the lowest-energy column while automatically masking broken or occluded sensors in a single forward pass.

> **Result**: Even **after growing to 3 complete columns (202,131 params)**, `Mycelia-Lite` is **12.4% smaller than a Fixed Transformer (230,694)** and **67.4% smaller (3.1× lighter) than a Fixed JEPA (619,782)**—while outperforming both by **+45% to +65% accuracy** on genuine **COMSOL Multiphysics 5.4 FEM** simulations and the real-world **Skoltech Water-Circulation (`waico/SKAB`)** industrial sensor testbed!

---

## Key Experimental Results

All benchmarks below are evaluated under strict **100% Replay-Free**, **100% Task-ID-Free**, and **Zero Manual Stage Signal** protocols (the model is never informed when a new era begins or which era a test sample belongs to).

| Domain / World (Same Unmodified Core!) | Model | Final Params | Mitosis Events (Auto) | Held-Out Multi-Era Avg | Per-Era Retention (Final) | Heavy Faulty Sensor / Occlusion |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COMSOL Multiphysics 5.4 Real FEM** *(v0.6)*<br>180 parametric FEM runs (20 train / 10 held-out test per regime), 8 probes, 360° flow rotations, 3 eras / 6 regimes, 200 steps | **`Mycelia-Lite`** | **202,131** *(12.4% < TF)* | Step 67 (`8.72σ`)<br>Step 134 (`2.84σ`) | **98.19%**<br>*(peak 99.9%)* | **99.2% / 96.3% / 99.2%** | **64.17%** *(90% faulty)* |
| | `FixedTransformer` | 230,694 | Fixed | 33.33% | 0.0% / 0.0% / 100% | 26.46% |
| | `FixedJEPA` | 619,782 | Fixed | 33.33% | 0.0% / 0.0% / 100% | 20.21% |
| **Real Industrial Water-Loop `waico/SKAB`** *(v0.6)*<br>46,806 1 Hz physical rows × 8 sensors, strict held-out experiment CSV files, 2 eras / 4 states, 140 steps | **`Mycelia-Lite`** | **135,010** *(41.4% < TF)* | Step 71 (`3.50σ`) | **91.56%** | **85.9% → 85.9% (0.0% forget!)**<br>Era 2: **97.2%** | **79.75%** *(85% faulty)* |
| | `FixedTransformer` | 230,500 | Fixed | 45.78% | Severe forgetting | 43.50% |
| | `FixedJEPA` | 619,588 | Fixed | 37.66% | Severe forgetting | 32.50% |
| **GPU 2D ADR-PDE Multi-Physics** *(v0.5)*<br>10,200 CFL-stable ($\le 0.42$) transient PDE trajectories, 8 probes, 3 eras, 200 steps | **`Mycelia-Lite`** | **202,131** | Step 67 (`6.55σ`)<br>Step 135 (`2.24σ`) | **95.83%** | **99.6% / 97.5% / 90.4%** | **62.29%** *(90% faulty)* |
| | `FixedTF` / `FixedJEPA` | 231K / 620K | Fixed | 33.33% / 33.33% | 0% / 0% / 100% | 20.21% / 20.21% |
| **6-Probe Physical Monitoring** *(v0.4)*<br>9,000 trajectories, irregular $\Delta t$, 3 eras, 200 steps | **`Mycelia v0.4`** | 595,683 | Step 67 (`6.44σ`)<br>Step 134 (`4.10σ`) | **98.75%** | **96.7% / 100.0% / 99.6%** | **86.46%** |
| **2D Visual Exploration (3-Seed)** *(v0.2)*<br>360° rotations, 2-stage continual learning | **`Mycelia v0.2`** | ~950K (4 cols) | Auto 2→4 cols (3/3) | **72.2%** *(old 74.7%)* | Old 74.7% vs **0.0%** base | 31.3% *(vs 26.7%–29.9%)* |

---

## Visual Showcase (COMSOL 5.4 FEM & Origin 2024 Publication Plots)

### 1. Genuine COMSOL Multiphysics 5.4 Finite-Element 6-Regime Fields & 8 Probes
<p align="center">
  <img src="v06_comsol_fem_snapshots.png" alt="COMSOL 5.4 FEM 6 Physical Regimes" width="96%"/>
</p>

### 2. Autonomous Neurogenesis, Zero-Forgetting & Real Water-Loop Testbed (`Origin 2024` 300+ DPI)
| COMSOL 5.4 FEM Accuracy & Fault Tolerance | COMSOL 5.4 Surprise-Driven Mitosis (1→2→3 Cols) |
| :---: | :---: |
| <img src="Origin_v06_Fig1_COMSOL_FEM_Accuracy.png" width="100%"/> | <img src="Origin_v06_Fig3_COMSOL_Morphogenesis_DualY.png" width="100%"/> |
| **Real `waico/SKAB` Water-Loop Testbed (0.0% Forgetting)** | **Model Size (< FixedTF Line) + Synaptic Pruning Sawtooth** |
| <img src="Origin_v06_Fig4_SKAB_Real_WaterLoop.png" width="100%"/> | <img src="Origin_v05_Fig4_Lite_Params_And_Synapses.png" width="100%"/> |

> Native editable COMSOL `.mph` models (`comsol_sim/comsol_regime0..5.mph`) and Origin 2024 `.opju` workbooks (`Mycelia_v06_COMSOL_And_SKAB.opju`, `Mycelia_v05_PDE_Lite.opju`, `Mycelia_v04_200Steps.opju`) are included for full transparency and reproducibility.

---

## Quickstart (30 Seconds, Zero External Data Required)

### 1. Install Dependencies
```bash
git clone https://github.com/AllenMengFZ/Mycelia.git
cd Mycelia
pip install -r requirements.txt
```

### 2. Run the 30-Second Live Self-Growing Demo (Works on GPU or CPU)
```bash
python quick_demo.py
```
This runs `Mycelia-Lite` vs `FixedTransformer` on the bundled genuine COMSOL 5.4 FEM dataset (`comsol_sim/comsol_fem_180runs_probes.csv`) across 3 unseen eras, printing spontaneous mitosis events, parameter counts, and held-out accuracy live.

### 3. Reproduce Full Benchmarks
```bash
# v1.1 SCI Q1 Statistical Suite: 5-seed mean±std vs EWC/LwF/FixedTF/FixedJEPA + sensitivity + CPU/GPU latency
python run_v11_sci_reinforcement.py --skab-dir external_data/SKAB/data

# v0.6 Track A: Full 200-step COMSOL 5.4 FEM benchmark (out-of-the-box)
python run_v06_comsol_skab_experiment.py --skip-skab

# v0.6 Track A + Track B: Include GitHub waico/SKAB real water-loop benchmark
git clone https://github.com/waico/SKAB.git external_data/SKAB
python run_v06_comsol_skab_experiment.py --skab-dir external_data/SKAB/data

# v0.5: Full GPU 2D ADR-PDE solver + 200-step Mycelia-Lite comparison
python run_v05_pde_experiment.py

# v0.4: 200-step autonomous evolution on physical + visual worlds
python autonomous_evolution.py
```

---

## Open-Source Organ Transplants & Attribution

Mycelia stands on the shoulders of three outstanding open-source projects—cleanly audited at the source-code level (see [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md) and [NOTICE.md](NOTICE.md)):

| Module in Mycelia | Upstream Open-Source Inspiration | License | What Was Transplanted / Adapted |
| :--- | :--- | :---: | :--- |
| `cmp_protocol.py` | [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) | MIT | Differentiable `CorticalPacket` protocol & E(2) rotation-invariant reference frames |
| `organs.py` (`EppsPulleyBCSLoss`, `JEPAEnergyOrgan`) | [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) | Apache-2.0 | Epps-Pulley characteristic-function anti-collapse (BCS) & 1-pass cross-sensor JEPA energy |
| `organs.py` (`CfCLiquidOrgan`) | [`mlech26l/ncps`](https://github.com/mlech26l/ncps) | Apache-2.0 | Closed-form continuous-time (`CfC`) liquid dynamics & dynamic `synapse_mask` pruning |
| `mycelia_lite.py` / `mycelia_brain.py` | **Mycelia Original Core** | MIT | Shared frozen stem, Surprise Write-Gate, competence maturation, spontaneous mitosis, Hebbian rewiring & Task-ID-Free energy routing |
| `v06_real_worlds.py` *(eval loader only)* | [`waico/SKAB`](https://github.com/waico/SKAB) | GPL-3.0 | External real hydraulic benchmark (NOT bundled in this repository; cloned separately by user) |

---

## Honest Limitations & Roadmap

We prefer scientific honesty over hype. Current verified boundaries of `Mycelia v1.0`:
1. **Complex Vision Modality Still Lags Physical Streams**: While `Mycelia` excels on multi-sensor physics, COMSOL FEM, and real industrial streams (`91.6%–98.8%`), high-dimensional 2D visual exploration under severe 85% occlusion currently reaches `31.3%–36.5%` in fully un-intervened autonomous runs (`v0.2`/`v0.4`), indicating that richer visual primary stems (e.g., frozen DINOv2 / ConvNeXt features) are needed for natural images.
2. **Column Count Scaling**: Each era currently sprouts a ~67K micro-column. Scaling smoothly to 50–100+ eras will benefit from **column merging / sleep-phase consolidation** (distilling older overlapping columns into compact shared attractors).
3. **Subtle Shift Sensitivity**: Pure unsupervised sensory-manifold surprise triggers cleanly when physical regimes shift noticeably (e.g., COMSOL regimes, SKAB valve throttling), but extremely subtle concept drifts with nearly identical input distributions motivate future integration of biological **prediction-error (dopaminergic RPE) surprise**.

---

## Repository Structure

```text
Mycelia/
├── cmp_protocol.py                 # Differentiable Cortical Messaging Protocol (CMP) + E(2) frames
├── organs.py                       # CfC Liquid Organ + Epps-Pulley BCS + 1-Pass JEPA Energy Radar
├── mycelia_lite.py                 # Mycelia-Lite core (shared frozen stem + 67K micro-columns + 5 natural laws)
├── mycelia_brain.py                # Full MyceliaBrain + FixedTransformer / FixedJEPA baselines
├── pde_world.py                    # CFL-stable GPU 2D ADR-PDE solver + COMSOL CSV loader
├── v06_real_worlds.py              # COMSOL 5.4 FEM loader + external waico/SKAB read-only loader
├── quick_demo.py                   # 30-second zero-setup demo on bundled COMSOL 5.4 FEM data
├── run_v06_comsol_skab_experiment.py  # Full v0.6 dual real-world benchmark
├── run_v05_pde_experiment.py       # Full v0.5 GPU PDE + parameter weight-loss benchmark
├── autonomous_evolution.py         # v0.4 200-step autonomous evolution (Physics + Visual)
├── comsol_sim/                     # COMSOL 5.4 Java source, 6 native .mph models & 180-run probe CSV
├── assets/mycelia_architecture.png # System architecture & morphogenesis overview diagram
├── Origin_v06_Fig1~4*.png          # Publication-grade 300+ DPI Origin 2024 figures (+ .opju projects)
├── LICENSE / NOTICE.md / CHANGELOG.md / ANATOMY_AND_TRANSPLANT.md / README_ZH.md
```

---

## Citation

If Mycelia inspires your research or engineering project, feel free to cite:
```bibtex
@software{mycelia2026,
  author       = {AllenMengFZ},
  title        = {Mycelia: A Domain-Agnostic, Self-Growing Cortical Framework for Replay-Free Continual Learning},
  year         = {2026},
  version      = {1.0},
  url          = {https://github.com/AllenMengFZ/Mycelia}
}
```
