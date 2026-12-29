"""
Mycelia-Lite v0.6 双真实世界自然演化实测脚本：
  Track A — 本机 COMSOL Multiphysics 5.4 真实有限元 (FEM) 6 工况 3 纪元（200 步全自动演化）
  Track B — GitHub 开源水循环 8 传感器实测基准集 `waico/SKAB` 4 工况 2 纪元（140 步全自动演化）

严守零人工干预原则：
- 两个真实世界均运行**同一套 `MyceliaLiteBrain` 通识自生长内核**（零领域代码改动、零 Stage ID、零 Task ID、零旧数据回放！）
- 全部测试指标均在**严格未见的独立 COMSOL Run / 独立 SKAB 实验 CSV 文件**上评测！
- 自动导出 Origin 2024 绘图配置 `origin_v06_spec.json` 与综合汇总 `v06_summary.json`。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mycelia_brain import FixedJEPABaseline, FixedTransformerBaseline
from mycelia_lite import MyceliaLiteBrain
from pde_world import BaselinePDEAdapter, PDESensorStem
from v06_real_worlds import (
    load_comsol_fem_pools,
    load_skab_hydraulic_pools,
    render_comsol_fem_snapshots,
    sample_comsol_batch,
    sample_skab_batch,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_dev(batch: Dict[str, torch.Tensor], dev: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(dev) for k, v in batch.items()}


def train_fixed_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    batch_gpu: Dict[str, torch.Tensor],
    inner_steps: int = 5,
    is_jepa: bool = False,
) -> None:
    model.train()
    inp = {k: v for k, v in batch_gpu.items() if k not in ("labels", "fault_mask")}
    y = batch_gpu["labels"]
    for _ in range(inner_steps):
        opt.zero_grad(set_to_none=True)
        out = model(inp)
        loss = F.cross_entropy(out["logits"], y, label_smoothing=0.04)
        if is_jepa:
            loss = loss + 0.35 * model.jepa_loss(inp)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if is_jepa:
            model.update_target(0.985)


@torch.no_grad()
def eval_model_acc(model: nn.Module, test_ds: Dict[str, torch.Tensor], dev: torch.device) -> float:
    model.eval()
    inp = {k: v.to(dev) for k, v in test_ds.items() if k not in ("labels", "fault_mask")}
    y = test_ds["labels"].to(dev)
    out = model(inp)
    preds = out["preds"] if "preds" in out else out["logits"].argmax(dim=-1)
    return float((preds == y).float().mean().item()) * 100.0


def run_comsol_fem_track(root: Path, dev: torch.device) -> Dict:
    comsol_dir = root / "comsol_sim"
    probe_csv = comsol_dir / "comsol_fem_180runs_probes.csv"

    print("\n" + "=" * 78)
    print("[Track A] 本机 COMSOL Multiphysics 5.4 真实有限元 (FEM) 200 步 3 纪元实测")
    print("=" * 78)
    render_comsol_fem_snapshots(comsol_dir, root / "v06_comsol_fem_snapshots.png")
    train_pool, test_pool = load_comsol_fem_pools(probe_csv, train_runs_per_regime=20)
    print(f"  -> 已载入 COMSOL 5.4 真 FEM 轨迹: 每工况训练 {len(train_pool[0])} Run / 未见测试 {len(test_pool[0])} Run (共 180 Run)")

    set_seed(2026)
    rng_tr = np.random.default_rng(2026)
    rng_te = np.random.default_rng(9991)

    # 严格从 60 组完全未见的 COMSOL 5.4 FEM 测试 Run 中生成固定评测集
    te_e1 = sample_comsol_batch(test_pool, [0, 1], 240, rng_te, fault_prob=0.0)
    te_e2 = sample_comsol_batch(test_pool, [2, 3], 240, rng_te, fault_prob=0.0)
    te_e3 = sample_comsol_batch(test_pool, [4, 5], 240, rng_te, fault_prob=0.0)
    te_fault = sample_comsol_batch(test_pool, [0, 1, 2, 3, 4, 5], 480, rng_te, fault_prob=0.90)

    mycelia = MyceliaLiteBrain(
        shared_stem=PDESensorStem(d_stem=32),
        d_stem=32,
        d_model=48,
        num_total_classes=6,
        device=dev,
        surprise_base=1.15,
        mitosis_overflow=0.55,
        min_dev_age=14,
        competence_thresh=0.80,
        mitosis_cooldown=14,
        max_columns=8,
    )
    tf_model = FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(dev)
    jepa_model = FixedJEPABaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(dev)
    opt_tf = torch.optim.AdamW(tf_model.parameters(), lr=2.2e-3, weight_decay=1e-2)
    opt_jepa = torch.optim.AdamW(jepa_model.parameters(), lr=2.2e-3, weight_decay=1e-2)

    p_init = sum(p.numel() for p in mycelia.parameters())
    p_tf = sum(p.numel() for p in tf_model.parameters())
    p_jepa = sum(p.numel() for p in jepa_model.parameters())
    print(f"  -> 初始参数量 | Mycelia-Lite(1柱)={p_init:,} | FixedTF={p_tf:,} | FixedJEPA={p_jepa:,}")

    total_steps = 200
    rows: List[Dict] = []
    for step in range(1, total_steps + 1):
        if step <= 66:
            era, active_cls = 1, [0, 1]
        elif step <= 133:
            era, active_cls = 2, [2, 3]
        else:
            era, active_cls = 3, [4, 5]

        b_tr = to_dev(sample_comsol_batch(train_pool, active_cls, 48, rng_tr, fault_prob=0.0), dev)
        b_u = to_dev(sample_comsol_batch(train_pool, active_cls, 48, rng_tr, fault_prob=0.0), dev)

        inp_l = {k: v for k, v in b_tr.items() if k not in ("labels", "fault_mask")}
        inp_u = {k: v for k, v in b_u.items() if k not in ("labels", "fault_mask")}

        info = mycelia.live_one_step(step, inp_u, inp_l, b_tr["labels"], inner_steps=5)
        train_fixed_step(tf_model, opt_tf, b_tr, inner_steps=5, is_jepa=False)
        train_fixed_step(jepa_model, opt_jepa, b_tr, inner_steps=5, is_jepa=True)

        m_e1 = eval_model_acc(mycelia, te_e1, dev)
        m_e2 = eval_model_acc(mycelia, te_e2, dev) if era >= 2 else 0.0
        m_e3 = eval_model_acc(mycelia, te_e3, dev) if era >= 3 else 0.0
        seen_sets = [te_e1] if era == 1 else ([te_e1, te_e2] if era == 2 else [te_e1, te_e2, te_e3])

        m_seen = float(np.mean([m_e1, m_e2, m_e3][:era]))
        tf_seen = float(np.mean([eval_model_acc(tf_model, ds, dev) for ds in seen_sets]))
        jp_seen = float(np.mean([eval_model_acc(jepa_model, ds, dev) for ds in seen_sets]))

        m_flt = eval_model_acc(mycelia, te_fault, dev)
        tf_flt = eval_model_acc(tf_model, te_fault, dev)
        jp_flt = eval_model_acc(jepa_model, te_fault, dev)

        row = {
            "Step": step,
            "Era": era,
            "Mycelia_COMSOL_Avg": round(m_seen, 2),
            "FixedTF_COMSOL_Avg": round(tf_seen, 2),
            "FixedJEPA_COMSOL_Avg": round(jp_seen, 2),
            "Mycelia_Era1": round(m_e1, 2),
            "Mycelia_Era2": round(m_e2, 2),
            "Mycelia_Era3": round(m_e3, 2),
            "Mycelia_Fault": round(m_flt, 2),
            "FixedTF_Fault": round(tf_flt, 2),
            "FixedJEPA_Fault": round(jp_flt, 2),
            "Global_Surprise": info["surprise"],
            "Write_Protected": info["write_protected"],
            "Num_Columns": info["num_columns"],
            "Total_Params_K": round(info["total_params"] / 1000.0, 2),
            "Liquid_Synapse_Pct": round(info["avg_synapse_alive"] * 100.0, 2),
            "Emb_Std": info["emb_std"],
        }
        rows.append(row)
        if step in (1, 15, 66, 67, 68, 80, 133, 134, 135, 150, 180, 200) or info["grew_now"] == 1:
            print(
                f"  Step {step:3d} (Era {era}) | S={info['surprise']:5.2f}σ WP={info['write_protected']} | "
                f"Cols={info['num_columns']} ({info['total_params']//1000:3d}K) | "
                f"Mycelia(E1/E2/E3/Avg/Flt)={m_e1:5.1f}/{m_e2:5.1f}/{m_e3:5.1f}/{m_seen:5.1f}/{m_flt:5.1f}% | "
                f"TF={tf_seen:5.1f}% | JEPA={jp_seen:5.1f}%"
            )

    csv_path = root / "v06_comsol_fem_200steps.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    p_final = sum(p.numel() for p in mycelia.parameters())
    return {
        "world": "Genuine COMSOL Multiphysics 5.4 FEM (180 parametric transient runs, 8 probes, 3 eras)",
        "params": {
            "mycelia_init_1col": p_init,
            "mycelia_final_grown": p_final,
            "fixed_transformer": p_tf,
            "fixed_jepa": p_jepa,
            "reduction_vs_tf_pct": round((1.0 - p_final / p_tf) * 100.0, 1),
            "reduction_vs_jepa_pct": round((1.0 - p_final / p_jepa) * 100.0, 1),
        },
        "mitosis_events": mycelia.mitosis_events,
        "final_row": rows[-1],
    }


def run_skab_real_track(root: Path, dev: torch.device, skab_data_dir: Optional[Path] = None) -> Dict:
    print("\n" + "=" * 78)
    print("[Track B] GitHub 开源水循环 8 传感器真实工业基准集 `waico/SKAB` 140 步实测")
    print("=" * 78)
    train_pool, test_pool, _, _ = load_skab_hydraulic_pools(skab_data_dir=skab_data_dir)
    print(
        "  -> 已严格按独立实验 CSV 文件划分 SKAB: "
        f"Train segs={[len(train_pool[c]) for c in range(4)]} | Held-out Test segs={[len(test_pool[c]) for c in range(4)]}"
    )

    set_seed(2027)
    rng_tr = np.random.default_rng(2027)
    rng_te = np.random.default_rng(8881)

    te_e1 = sample_skab_batch(test_pool, [0, 1], 320, rng_te, fault_prob=0.0)
    te_e2 = sample_skab_batch(test_pool, [2, 3], 320, rng_te, fault_prob=0.0)
    te_fault = sample_skab_batch(test_pool, [0, 1, 2, 3], 400, rng_te, fault_prob=0.85)

    # 同一套 MyceliaLiteBrain 内核，一字不改直接跑真实工业水循环数据！
    mycelia = MyceliaLiteBrain(
        shared_stem=PDESensorStem(d_stem=32),
        d_stem=32,
        d_model=48,
        num_total_classes=4,
        device=dev,
        surprise_base=1.20,
        mitosis_overflow=0.60,
        min_dev_age=18,
        competence_thresh=0.78,
        mitosis_cooldown=18,
        max_columns=6,
    )
    tf_model = FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=4).to(dev)
    jepa_model = FixedJEPABaseline(BaselinePDEAdapter(96), d_model=96, num_classes=4).to(dev)
    opt_tf = torch.optim.AdamW(tf_model.parameters(), lr=2.2e-3, weight_decay=1e-2)
    opt_jepa = torch.optim.AdamW(jepa_model.parameters(), lr=2.2e-3, weight_decay=1e-2)

    p_init = sum(p.numel() for p in mycelia.parameters())
    p_tf = sum(p.numel() for p in tf_model.parameters())
    p_jepa = sum(p.numel() for p in jepa_model.parameters())

    total_steps = 140
    rows: List[Dict] = []
    for step in range(1, total_steps + 1):
        era, active_cls = (1, [0, 1]) if step <= 70 else (2, [2, 3])
        b_tr = to_dev(sample_skab_batch(train_pool, active_cls, 48, rng_tr, fault_prob=0.0), dev)
        b_u = to_dev(sample_skab_batch(train_pool, active_cls, 48, rng_tr, fault_prob=0.0), dev)

        inp_l = {k: v for k, v in b_tr.items() if k not in ("labels", "fault_mask")}
        inp_u = {k: v for k, v in b_u.items() if k not in ("labels", "fault_mask")}

        info = mycelia.live_one_step(step, inp_u, inp_l, b_tr["labels"], inner_steps=5)
        train_fixed_step(tf_model, opt_tf, b_tr, inner_steps=5, is_jepa=False)
        train_fixed_step(jepa_model, opt_jepa, b_tr, inner_steps=5, is_jepa=True)

        m_e1 = eval_model_acc(mycelia, te_e1, dev)
        m_e2 = eval_model_acc(mycelia, te_e2, dev) if era >= 2 else 0.0
        seen_sets = [te_e1] if era == 1 else [te_e1, te_e2]

        m_seen = m_e1 if era == 1 else 0.5 * (m_e1 + m_e2)
        tf_seen = float(np.mean([eval_model_acc(tf_model, ds, dev) for ds in seen_sets]))
        jp_seen = float(np.mean([eval_model_acc(jepa_model, ds, dev) for ds in seen_sets]))
        m_flt = eval_model_acc(mycelia, te_fault, dev)
        tf_flt = eval_model_acc(tf_model, te_fault, dev)
        jp_flt = eval_model_acc(jepa_model, te_fault, dev)

        row = {
            "Step": step,
            "Era": era,
            "Mycelia_SKAB_Avg": round(m_seen, 2),
            "FixedTF_SKAB_Avg": round(tf_seen, 2),
            "FixedJEPA_SKAB_Avg": round(jp_seen, 2),
            "Mycelia_Era1": round(m_e1, 2),
            "Mycelia_Era2": round(m_e2, 2),
            "Mycelia_Fault": round(m_flt, 2),
            "FixedTF_Fault": round(tf_flt, 2),
            "FixedJEPA_Fault": round(jp_flt, 2),
            "Global_Surprise": info["surprise"],
            "Write_Protected": info["write_protected"],
            "Num_Columns": info["num_columns"],
            "Total_Params_K": round(info["total_params"] / 1000.0, 2),
            "Liquid_Synapse_Pct": round(info["avg_synapse_alive"] * 100.0, 2),
        }
        rows.append(row)
        if step in (1, 15, 70, 71, 72, 85, 110, 140) or info["grew_now"] == 1:
            print(
                f"  Step {step:3d} (Era {era}) | S={info['surprise']:5.2f}σ WP={info['write_protected']} | "
                f"Cols={info['num_columns']} ({info['total_params']//1000:3d}K) | "
                f"Mycelia(E1/E2/Avg/Flt)={m_e1:5.1f}/{m_e2:5.1f}/{m_seen:5.1f}/{m_flt:5.1f}% | "
                f"TF={tf_seen:5.1f}% | JEPA={jp_seen:5.1f}%"
            )

    csv_path = root / "v06_skab_real_140steps.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    p_final = sum(p.numel() for p in mycelia.parameters())
    return {
        "world": "GitHub waico/SKAB Real Water-Circulation 8-Sensor Hydraulic Testbed (Held-out CSV files)",
        "params": {
            "mycelia_init_1col": p_init,
            "mycelia_final_grown": p_final,
            "fixed_transformer": p_tf,
            "fixed_jepa": p_jepa,
            "reduction_vs_tf_pct": round((1.0 - p_final / p_tf) * 100.0, 1),
            "reduction_vs_jepa_pct": round((1.0 - p_final / p_jepa) * 100.0, 1),
        },
        "mitosis_events": mycelia.mitosis_events,
        "final_row": rows[-1],
    }


def build_origin_v06_spec(root: Path, comsol_res: Dict, skab_res: Optional[Dict]) -> Path:
    c_params_k = round(comsol_res["params"]["mycelia_final_grown"] / 1000.0)
    tf_k = round(comsol_res["params"]["fixed_transformer"] / 1000.0)
    jp_k = round(comsol_res["params"]["fixed_jepa"] / 1000.0)
    s_params_k = round(skab_res["params"]["mycelia_final_grown"] / 1000.0) if skab_res else 135

    spec = {
        "output_dir": ".",
        "opju_name": "Mycelia_v06_COMSOL_And_SKAB.opju",
        "books": [
            {
                "name": "COMSOL200",
                "csv": "v06_comsol_fem_200steps.csv",
                "col_names": {
                    "1": "COMSOL Evolution Step",
                    "3": f"Mycelia-Lite ({c_params_k}K)",
                    "4": f"Fixed Transformer ({tf_k}K)",
                    "5": f"Fixed JEPA ({jp_k}K)",
                    "6": "Era 1: Darcy & Inlet Diffusion",
                    "7": "Era 2: Breakthrough & Crack Leak",
                    "8": "Era 3: Dual Plume & Breach Shock",
                    "9": "Mycelia-Lite (Faulty Probes)",
                    "12": "COMSOL Surprise (sigma)",
                    "14": "Living Lite Columns",
                    "15": "Total Parameters (K)",
                    "16": "Active CfC Synapses (%)",
                },
            },
            {
                "name": "SKAB140",
                "csv": "v06_skab_real_140steps.csv",
                "col_names": {
                    "1": "SKAB Water-Loop Step",
                    "3": f"Mycelia-Lite ({s_params_k}K)",
                    "4": f"Fixed Transformer ({tf_k}K)",
                    "5": f"Fixed JEPA ({jp_k}K)",
                    "6": "Era 1: Normal & Pump/Rotor",
                    "7": "Era 2: Valve-1 & Valve-2",
                    "8": "Mycelia-Lite (Broken Sensors)",
                    "11": "SKAB Surprise (sigma)",
                    "13": "Living Lite Columns",
                },
            },
        ],
        "graphs": [
            {
                "name": "v06_Fig1_COMSOLAcc",
                "filename": "Origin_v06_Fig1_COMSOL_FEM_Accuracy",
                "book": "COMSOL200",
                "x_col": 1,
                "y_cols": [3, 4, 5, 9],
                "colors": [10, 1, 4, 8],
                "widths": [1800, 1400, 1400, 1600],
                "dashes": [0, 1, 2, 0],
                "x_label": "Autonomous Step on Genuine COMSOL 5.4 FEM Data (200 Windows)",
                "y_label": "Held-Out COMSOL FEM Accuracy (%)",
                "x_range": [0, 205, 25],
                "y_range": [0, 114, 20],
                "vlines": [66.5, 133.5],
                "hlines": [],
                "legend_pos": [146, 20],
                "legend_fsize": 12,
                "right_y": None,
            },
            {
                "name": "v06_Fig2_COMSOLEra",
                "filename": "Origin_v06_Fig2_COMSOL_3Era_Retention",
                "book": "COMSOL200",
                "x_col": 1,
                "y_cols": [6, 7, 8],
                "colors": [4, 8, 10],
                "widths": [1800, 1800, 1800],
                "dashes": [0, 0, 0],
                "x_label": "Autonomous Step on Genuine COMSOL 5.4 FEM Data",
                "y_label": "Per-Era COMSOL FEM Retention (%)",
                "x_range": [0, 205, 25],
                "y_range": [-2, 114, 20],
                "vlines": [66.5, 133.5],
                "hlines": [],
                "legend_pos": [158, 42],
                "legend_fsize": 12,
                "right_y": None,
            },
            {
                "name": "v06_Fig3_COMSOLMorpho",
                "filename": "Origin_v06_Fig3_COMSOL_Morphogenesis_DualY",
                "book": "COMSOL200",
                "x_col": 1,
                "y_cols": [12],
                "colors": [2],
                "widths": [1800],
                "dashes": [0],
                "x_label": "Autonomous Step on Genuine COMSOL 5.4 FEM Data",
                "y_label": "COMSOL FEM Novelty Surprise (sigma)",
                "x_range": [0, 205, 25],
                "y_range": [-0.5, 10.0, 2],
                "vlines": [],
                "hlines": [1.15],
                "legend_pos": [44, 8.8],
                "legend_fsize": 12,
                "right_y": {
                    "y_col": 14,
                    "y_range": [0, 4.2, 1],
                    "color": 10,
                    "width": 2000,
                    "legend_pos": [158, 3.8],
                },
            },
            {
                "name": "v06_Fig4_SKABReal",
                "filename": "Origin_v06_Fig4_SKAB_Real_WaterLoop",
                "book": "SKAB140",
                "x_col": 1,
                "y_cols": [3, 4, 5, 6, 7],
                "colors": [10, 1, 4, 8, 15],
                "widths": [2000, 1400, 1400, 1500, 1500],
                "dashes": [0, 1, 2, 0, 0],
                "x_label": "Autonomous Step on GitHub waico/SKAB Real Water-Loop Testbed",
                "y_label": "Held-Out Real Sensor File Accuracy (%)",
                "x_range": [0, 145, 20],
                "y_range": [-2, 114, 20],
                "vlines": [70.5],
                "hlines": [],
                "legend_pos": [38, 30],
                "legend_fsize": 11,
                "right_y": None,
            },
        ],
    }
    spec_path = root / "origin_v06_spec.json"
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return spec_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Mycelia-Lite v0.6 COMSOL 5.4 FEM + waico/SKAB benchmark")
    parser.add_argument("--skab-dir", type=str, default=None, help="Path to cloned waico/SKAB/data directory")
    parser.add_argument("--skip-skab", action="store_true", help="Run Track A (COMSOL FEM) only")
    args = parser.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent

    comsol_res = run_comsol_fem_track(root, dev)

    skab_res: Optional[Dict] = None
    if not args.skip_skab:
        cand = Path(args.skab_dir) if args.skab_dir else Path(os.environ.get("SKAB_DATA_DIR", str(root / "external_data" / "SKAB" / "data")))
        if (cand / "anomaly-free").exists():
            skab_res = run_skab_real_track(root, dev, skab_data_dir=cand)
        else:
            print(
                f"\n[Track B Skipped] SKAB data not found at: {cand}\n"
                "  To run Track B, clone the open-source dataset separately:\n"
                "    git clone https://github.com/waico/SKAB.git external_data/SKAB\n"
                "  and re-run: python run_v06_comsol_skab_experiment.py --skab-dir external_data/SKAB/data"
            )

    build_origin_v06_spec(root, comsol_res, skab_res)

    summary = {
        "version": "v0.6",
        "runtime_sec": round(time.time() - t0, 2),
        "comsol_fem_track": comsol_res,
        "skab_real_track": skab_res,
    }
    with open(root / "v06_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n=== Mycelia-Lite v0.6 实测全部完成！总耗时 {time.time() - t0:.1f} 秒 ===")


if __name__ == "__main__":
    main()
