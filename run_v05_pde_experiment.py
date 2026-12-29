"""
Mycelia-Lite v0.5 主实验脚本 — 真实 2D ADR-PDE 多物理场 200 步自然演化 + 轻量化减重实测
并自动生成 origin_v05_spec.json 供永久 `origin-scientific-plotting` Skill 一键绘制出版级曲线！
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from mycelia_brain import (
    FixedJEPABaseline,
    FixedTransformerBaseline,
    count_total_params,
)
from mycelia_lite import MyceliaLiteBrain
from pde_world import (
    PDE_CLASSES,
    BaselinePDEAdapter,
    PDESensorStem,
    generate_pde_dataset,
    render_pde_field_snapshots,
)

OUT_DIR = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _strip_meta(ds: Dict, idx: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: v[idx].to(device)
        for k, v in ds.items()
        if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask")
    }


def _eval_acc(model: torch.nn.Module, ds: Dict, device: torch.device, batch_size: int = 128) -> float:
    model.eval()
    n = len(ds["labels"])
    correct = 0
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = torch.arange(s, min(n, s + batch_size))
            out = model(_strip_meta(ds, idx, device))
            correct += int((out["preds"] == ds["labels"][idx].to(device)).sum().item())
    return round(100.0 * correct / max(1, n), 2)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    set_seed(seed)
    print(f"=== Mycelia-Lite v0.5 真实 2D 偏微分方程多物理场 200 步自然演化 | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===")

    # 1. 绘制 6 工况真实 2D PDE 物理云图快照（让用户直观看到偏微分方程解出的真实物理场）
    print("[1/4] 渲染 6 种真实 2D ADR-PDE 物理云图与 8 探针空间布设...")
    render_pde_field_snapshots(OUT_DIR / "v05_pde_field_snapshots.png", device=device)

    # 2. 用 GPU 2D PDE 求解器批量求解 9,000 条真实瞬态物理场轨迹（3 纪元 × 3,000 条 + 独立测试集）
    print("[2/4] 正在 GPU 上数值求解 2D 达西渗流-对流扩散反应 PDE（共 10,200 条真实瞬态物理场）...")
    t_pde = time.perf_counter()
    eras = [[0, 1], [2, 3], [4, 5]]
    era_bounds = [66, 133]
    total_steps = 200

    era_u, era_l, era_t = [], [], []
    for ei, cls_list in enumerate(eras):
        era_u.append(generate_pde_dataset(cls_list, 2400, seed=500 + ei * 10 + 1, fault_prob=0.0, device=device))
        era_l.append(generate_pde_dataset(cls_list, 600, seed=500 + ei * 10 + 2, fault_prob=0.0, device=device))
        era_t.append(generate_pde_dataset(cls_list, 240, seed=9500 + ei * 10 + 1, fault_prob=0.0, device=device))
    test_all_fault = generate_pde_dataset([0, 1, 2, 3, 4, 5], 480, seed=9599, fault_prob=0.90, device=device)
    print(f"  -> PDE 数值求解全部完成！耗时 {time.perf_counter() - t_pde:.1f} 秒")

    # 3. 初始化超轻量化 Mycelia-Lite v0.5 与两大固定基线
    set_seed(seed)
    mycelia = MyceliaLiteBrain(
        shared_stem=PDESensorStem(d_stem=32),
        d_stem=32,
        d_model=48,
        num_total_classes=len(PDE_CLASSES),
        device=device,
        surprise_base=1.15,
        mitosis_overflow=0.55,
        min_dev_age=14,
        competence_thresh=0.80,
        mitosis_cooldown=14,
        max_columns=6,
    ).to(device)

    set_seed(seed)
    fixed_tf = FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=len(PDE_CLASSES)).to(device)
    opt_tf = torch.optim.AdamW(fixed_tf.parameters(), lr=1.5e-3, weight_decay=1e-2)

    set_seed(seed)
    fixed_jepa = FixedJEPABaseline(BaselinePDEAdapter(96), d_model=96, num_classes=len(PDE_CLASSES)).to(device)
    opt_jepa = torch.optim.AdamW([p for p in fixed_jepa.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-2)

    p_init_m = count_total_params(mycelia)
    p_tf = count_total_params(fixed_tf)
    p_jp = count_total_params(fixed_jepa)
    print(f"[3/4] 初始参数量对比 | Mycelia-Lite(1柱)={p_init_m:,} | FixedTF={p_tf:,} | FixedJEPA={p_jp:,}")

    rng = np.random.default_rng(seed + 19)
    rows: List[Dict] = []

    for step in range(1, total_steps + 1):
        cur_era = 0 if step <= era_bounds[0] else (1 if step <= era_bounds[1] else 2)
        u_ds, l_ds = era_u[cur_era], era_l[cur_era]
        u_idx = torch.from_numpy(rng.choice(len(u_ds["labels"]), size=64, replace=False)).long()
        l_idx = torch.from_numpy(rng.choice(len(l_ds["labels"]), size=48, replace=False)).long()

        u_gpu = _strip_meta(u_ds, u_idx, device)
        l_gpu = _strip_meta(l_ds, l_idx, device)
        y_gpu = l_ds["labels"][l_idx].to(device)

        # (A) Mycelia-Lite 自然生活 1 步（零阶段通知！）
        m_st = mycelia.live_one_step(step, u_gpu, l_gpu, y_gpu, inner_steps=5)

        # (B) Fixed Transformer 同等在线学习
        fixed_tf.train()
        for _ in range(5):
            opt_tf.zero_grad(set_to_none=True)
            loss_tf = F.cross_entropy(fixed_tf(l_gpu)["logits"], y_gpu, label_smoothing=0.04)
            loss_tf.backward()
            torch.nn.utils.clip_grad_norm_(fixed_tf.parameters(), 1.0)
            opt_tf.step()

        # (C) Fixed JEPA 同等在线学习
        fixed_jepa.train()
        for _ in range(5):
            opt_jepa.zero_grad(set_to_none=True)
            jst = fixed_jepa.jepa_loss(u_gpu)
            loss_j = 0.35 * jst["loss"] + F.cross_entropy(fixed_jepa(l_gpu)["logits"], y_gpu, label_smoothing=0.04)
            loss_j.backward()
            torch.nn.utils.clip_grad_norm_([p for p in fixed_jepa.parameters() if p.requires_grad], 1.0)
            opt_jepa.step()
            fixed_jepa.update_target(momentum=0.985)

        # 实时高密度评测
        m_e1 = _eval_acc(mycelia, era_t[0], device)
        m_e2 = _eval_acc(mycelia, era_t[1], device)
        m_e3 = _eval_acc(mycelia, era_t[2], device)
        m_seen = round(float(np.mean([m_e1] if cur_era == 0 else ([m_e1, m_e2] if cur_era == 1 else [m_e1, m_e2, m_e3]))), 2)

        tf_e1 = _eval_acc(fixed_tf, era_t[0], device)
        tf_e2 = _eval_acc(fixed_tf, era_t[1], device)
        tf_e3 = _eval_acc(fixed_tf, era_t[2], device)
        tf_seen = round(float(np.mean([tf_e1] if cur_era == 0 else ([tf_e1, tf_e2] if cur_era == 1 else [tf_e1, tf_e2, tf_e3]))), 2)

        jp_e1 = _eval_acc(fixed_jepa, era_t[0], device)
        jp_e2 = _eval_acc(fixed_jepa, era_t[1], device)
        jp_e3 = _eval_acc(fixed_jepa, era_t[2], device)
        jp_seen = round(float(np.mean([jp_e1] if cur_era == 0 else ([jp_e1, jp_e2] if cur_era == 1 else [jp_e1, jp_e2, jp_e3]))), 2)

        m_flt = _eval_acc(mycelia, test_all_fault, device)
        tf_flt = _eval_acc(fixed_tf, test_all_fault, device)
        jp_flt = _eval_acc(fixed_jepa, test_all_fault, device)

        row = {
            "Step": step,
            "Era": cur_era + 1,
            "MyceliaLite_Seen_Avg": m_seen,
            "FixedTF_Seen_Avg": tf_seen,
            "FixedJEPA_Seen_Avg": jp_seen,
            "MyceliaLite_Era1": m_e1,
            "MyceliaLite_Era2": m_e2,
            "MyceliaLite_Era3": m_e3,
            "MyceliaLite_Fault": m_flt,
            "FixedTF_Fault": tf_flt,
            "FixedJEPA_Fault": jp_flt,
            "Global_Surprise": m_st["surprise"],
            "Surprise_Pool": m_st["surprise_pool"],
            "Write_Protected": m_st["write_protected"],
            "Num_Columns": m_st["num_columns"],
            "Total_Params_K": round(m_st["total_params"] / 1000.0, 2),
            "Edge_Density_Pct": round(m_st["edge_density"] * 100.0, 2),
            "Liquid_Synapse_Pct": round(m_st["avg_synapse_alive"] * 100.0, 2),
            "Emb_Std": m_st["emb_std"],
        }
        rows.append(row)

        if step in (1, 15, 45, 66, 67, 75, 110, 133, 134, 145, 175, total_steps) or m_st["grew_now"]:
            print(
                f"  Step {step:3d} (Era {cur_era+1}) | S={m_st['surprise']:5.2f}σ (WP={m_st['write_protected']}) "
                f"| Cols={m_st['num_columns']} ({row['Total_Params_K']:.0f}K) Syn={row['Liquid_Synapse_Pct']:5.1f}% "
                f"| MyceliaLite(E1/E2/E3/Avg/Flt)={m_e1:5.1f}/{m_e2:5.1f}/{m_e3:5.1f}/{m_seen:5.1f}/{m_flt:5.1f}% "
                f"| TF={tf_seen:5.1f}% | JEPA={jp_seen:5.1f}%"
            )

    csv_path = OUT_DIR / "v05_pde_200steps.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    p_final_m = count_total_params(mycelia)
    summary = {
        "version": "v0.5",
        "world": "2D Advection-Diffusion-Reaction + Darcy Seepage PDE (8 Probes, COMSOL-compatible)",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "params": {
            "mycelia_lite_init_1col": p_init_m,
            "mycelia_lite_final_grown": p_final_m,
            "fixed_transformer": p_tf,
            "fixed_jepa": p_jp,
            "reduction_vs_fixed_tf_pct": round((1.0 - p_final_m / p_tf) * 100.0, 1),
            "reduction_vs_fixed_jepa_pct": round((1.0 - p_final_m / p_jp) * 100.0, 1),
        },
        "mitosis_events": mycelia.mitosis_events,
        "final_row": rows[-1],
    }
    (OUT_DIR / "v05_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成 Origin 2024 Skill 配置文件 origin_v05_spec.json
    max_s = max(r["Global_Surprise"] for r in rows)
    y_top_s = max(6.0, float(np.ceil(max_s * 1.15)))
    origin_spec = {
        "output_dir": str(OUT_DIR),
        "opju_name": "Mycelia_v05_PDE_Lite.opju",
        "books": [
            {
                "name": "PDE200",
                "csv": str(csv_path),
                "col_names": {
                    "1": "Evolution Step",
                    "3": f"Mycelia-Lite v0.5 ({round(p_final_m/1000)}K)",
                    "4": f"Fixed Transformer ({round(p_tf/1000)}K)",
                    "5": f"Fixed JEPA ({round(p_jp/1000)}K)",
                    "6": "Era 1: Darcy & Inlet Diffusion",
                    "7": "Era 2: Breakthrough & Crack Leak",
                    "8": "Era 3: Dual Plume & Breach Shock",
                    "9": "Mycelia-Lite (Faulty Probes)",
                    "10": "Fixed TF (Faulty Probes)",
                    "12": "Global Surprise (sigma)",
                    "15": "Living Lite Columns",
                    "16": "Total Parameters (K)",
                    "18": "Active CfC Synapses (%)",
                },
            }
        ],
        "graphs": [
            {
                "name": "v05_Fig1_PDEAcc",
                "filename": "Origin_v05_Fig1_PDE_200Step_Accuracy",
                "book": "PDE200",
                "x_col": 1,
                "y_cols": [3, 4, 5, 9],
                "colors": [10, 1, 4, 8],
                "widths": [1800, 1400, 1400, 1600],
                "dashes": [0, 1, 2, 0],
                "x_label": "Autonomous PDE Evolution Step (200 Windows, 9000 PDE Runs)",
                "y_label": "Task-ID-Free Accuracy (%)",
                "x_range": [0, 205, 25],
                "y_range": [0, 114, 20],
                "vlines": [66.5, 133.5],
                "hlines": [],
                "legend_pos": [146, 22],
                "legend_fsize": 12,
                "right_y": None,
            },
            {
                "name": "v05_Fig2_PDEEra",
                "filename": "Origin_v05_Fig2_PDE_3Era_Retention",
                "book": "PDE200",
                "x_col": 1,
                "y_cols": [6, 7, 8],
                "colors": [4, 8, 10],
                "widths": [1800, 1800, 1800],
                "dashes": [0, 0, 0],
                "x_label": "Autonomous PDE Evolution Step (200 Windows)",
                "y_label": "Per-Era Physical Regime Retention (%)",
                "x_range": [0, 205, 25],
                "y_range": [-2, 114, 20],
                "vlines": [66.5, 133.5],
                "hlines": [],
                "legend_pos": [38, 34],
                "legend_fsize": 12,
                "right_y": None,
            },
            {
                "name": "v05_Fig3_PDEMorpho",
                "filename": "Origin_v05_Fig3_PDE_Morphogenesis_DualY",
                "book": "PDE200",
                "x_col": 1,
                "y_cols": [12],
                "colors": [2],
                "widths": [1800],
                "dashes": [0],
                "x_label": "Autonomous PDE Evolution Step (200 Windows)",
                "y_label": "Global PDE Novelty Surprise (sigma)",
                "x_range": [0, 205, 25],
                "y_range": [-0.5, y_top_s, max(2, int(round(y_top_s / 4.0)))],
                "vlines": [],
                "hlines": [1.15],
                "legend_pos": [44, round(y_top_s * 0.88, 1)],
                "legend_fsize": 13,
                "right_y": {
                    "y_col": 15,
                    "y_range": [0, 4.2, 1],
                    "color": 10,
                    "width": 2000,
                    "legend_pos": [155, 3.8],
                },
            },
            {
                "name": "v05_Fig4_Efficiency",
                "filename": "Origin_v05_Fig4_Lite_Params_And_Synapses",
                "book": "PDE200",
                "x_col": 1,
                "y_cols": [16],
                "colors": [4],
                "widths": [2000],
                "dashes": [0],
                "x_label": "Autonomous PDE Evolution Step (200 Windows)",
                "y_label": "Growing Model Size (K Parameters)",
                "x_range": [0, 205, 25],
                "y_range": [0, max(260, int(p_tf / 1000) + 30), 50],
                "vlines": [66.5, 133.5],
                "hlines": [round(p_tf / 1000.0, 1)],
                "legend_pos": [38, 215],
                "legend_fsize": 12,
                "right_y": {
                    "y_col": 18,
                    "y_range": [50, 105, 10],
                    "color": 8,
                    "width": 1800,
                    "legend_pos": [150, 99],
                },
            },
        ],
    }
    (OUT_DIR / "origin_v05_spec.json").write_text(json.dumps(origin_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== Mycelia-Lite v0.5 全部完成！耗时 {summary['runtime_sec']:.1f} 秒 ===")
    print(f"最终参数对比: Mycelia-Lite(最终 {rows[-1]['Num_Columns']} 柱) = {p_final_m:,} | FixedTF = {p_tf:,} ({summary['params']['reduction_vs_fixed_tf_pct']:+.1f}%) | FixedJEPA = {p_jp:,} ({summary['params']['reduction_vs_fixed_jepa_pct']:+.1f}%)")


if __name__ == "__main__":
    main()
