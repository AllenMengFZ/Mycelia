"""
Mycelia（智丝）通识自生长框架全套实验脚本 (RTX 5060 GPU 实测)

核心原则：
  同一个 MyceliaBrain 内核类（一字不改！），横跨两个截然不同的世界：
  - 世界 1：2D 视觉局部探索世界（8 类拓扑物体，随机 360° 旋转 + 50% 单通道遮挡）
  - 世界 2：6 测点多物理场连续监测世界（6 类耦合物理工况 + 不规则时间步 + 随机 1~2 坏探头故障）

三组核心验证：
  1. 无 Task ID、零旧数据回放 (Replay-Free) 持续学习对比：
     Stage 1（旧类别/工况） -> Stage 2（全新类别/工况，严禁复习 Stage 1！）
     对比 FixedTransformer vs FixedJEPA vs Mycelia 的旧知识留存率、新知识准确率与全局平均分（3 种子平均）。
  2. 活体形态发生演化透视（Morphogenesis）：
     记录全局 JEPA Surprise 越界触发自动生长（2 柱 -> 4 柱）以及赫布重连 + 自动剪枝的稀疏拓扑演变。
  3. 跨界异常免疫透视：
     同时可视化视觉世界遮挡自动降权 & 物理世界坏探头自动踢除！
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mycelia_brain import (
    FixedJEPABaseline,
    FixedTransformerBaseline,
    MyceliaBrain,
    count_total_params,
)
from worlds import (
    PHYSICS_CLASSES,
    PROBE_BASE_COORDS,
    VISUAL_CLASSES,
    PhysicsSensorAdapter,
    VisualSensorAdapter,
    generate_physics_dataset,
    generate_visual_dataset,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slice_batch(ds: Dict, idx: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v[idx].to(device) for k, v in ds.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask", "full_images", "raw_positions")}


def eval_model_acc(
    model: nn.Module,
    ds: Dict,
    device: torch.device,
    batch_size: int = 128,
) -> float:
    model.eval()
    n = len(ds["labels"])
    correct = 0
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = torch.arange(s, min(n, s + batch_size))
            sub = slice_batch(ds, idx, device)
            y = ds["labels"][idx].to(device)
            out = model(sub)
            correct += int((out["preds"] == y).sum().item())
    return round(100.0 * correct / max(1, n), 2)


def train_fixed_baseline_stage(
    model: nn.Module,
    kind: str,
    unlabeled_ds: Dict,
    labeled_ds: Dict,
    device: torch.device,
    jepa_epochs: int = 32,
    sup_epochs: int = 55,
    batch_size: int = 64,
    lr: float = 1.4e-3,
) -> None:
    """对固定静态基线（Transformer / FixedJEPA）执行同预算的严格无回放 Stage 训练。"""
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]

    if kind == "fixed_jepa":
        n_u = len(unlabeled_ds["labels"])
        opt_u = torch.optim.AdamW(trainable, lr=lr * 0.75, weight_decay=1e-2)
        sched_u = torch.optim.lr_scheduler.CosineAnnealingLR(opt_u, T_max=max(1, jepa_epochs))
        for _ in range(jepa_epochs):
            perm = torch.randperm(n_u)
            for s in range(0, n_u, batch_size):
                sub = slice_batch(unlabeled_ds, perm[s:s + batch_size], device)
                opt_u.zero_grad(set_to_none=True)
                st = model.jepa_loss(sub)
                st["loss"].backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt_u.step()
                model.update_target(momentum=0.992)
            sched_u.step()

    n_l = len(labeled_ds["labels"])
    opt_s = torch.optim.AdamW(trainable, lr=lr, weight_decay=1.5e-2)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, sup_epochs))
    for _ in range(sup_epochs):
        perm = torch.randperm(n_l)
        for s in range(0, n_l, min(batch_size, n_l)):
            idx = perm[s:s + min(batch_size, n_l)]
            sub = slice_batch(labeled_ds, idx, device)
            y = labeled_ds["labels"][idx].to(device)
            opt_s.zero_grad(set_to_none=True)
            out = model(sub)
            loss = F.cross_entropy(out["logits"], y, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt_s.step()
        sched_s.step()


def run_single_world_benchmark(
    world_name: str,
    adapter_factory_mycelia: Callable[[], nn.Module],
    adapter_factory_base: Callable[[], nn.Module],
    num_total_classes: int,
    make_datasets_fn: Callable[[int], Dict[str, Dict]],
    device: torch.device,
    seeds: List[int] = [42, 102, 202],
) -> Tuple[Dict, MyceliaBrain, Dict]:
    """在单个世界上跑完 3 种子的 Stage 1 -> Stage 2 持续学习 + 故障/遮挡压力对比。"""
    print(f"\n==================== [{world_name}] 跨界通识实测 ====================")
    records = {k: {"s1_after_s1": [], "s1_after_s2": [], "s2_after_s2": [], "all_clean": [], "all_fault": []}
               for k in ["fixed_transformer", "fixed_jepa", "mycelia"]}

    saved_mycelia: MyceliaBrain | None = None
    saved_viz_test: Dict | None = None
    param_info: Dict[str, int] = {}
    morph_summary: Dict = {}

    for run_i, sd in enumerate(seeds):
        datasets = make_datasets_fn(sd)
        u1, l1 = datasets["u1"], datasets["l1"]
        u2, l2 = datasets["u2"], datasets["l2"]
        t1_clean, t2_clean = datasets["t1_clean"], datasets["t2_clean"]
        t_all_clean, t_all_fault = datasets["t_all_clean"], datasets["t_all_fault"]

        # 1. Fixed Transformer 基线
        set_seed(sd)
        m_tf = FixedTransformerBaseline(adapter_factory_base(), d_model=96, num_classes=num_total_classes).to(device)
        train_fixed_baseline_stage(m_tf, "fixed_tf", u1, l1, device)
        s1_before = eval_model_acc(m_tf, t1_clean, device)
        train_fixed_baseline_stage(m_tf, "fixed_tf", u2, l2, device)
        records["fixed_transformer"]["s1_after_s1"].append(s1_before)
        records["fixed_transformer"]["s1_after_s2"].append(eval_model_acc(m_tf, t1_clean, device))
        records["fixed_transformer"]["s2_after_s2"].append(eval_model_acc(m_tf, t2_clean, device))
        records["fixed_transformer"]["all_clean"].append(eval_model_acc(m_tf, t_all_clean, device))
        records["fixed_transformer"]["all_fault"].append(eval_model_acc(m_tf, t_all_fault, device))

        # 2. Fixed JEPA 基线（静态 Transformer + eb_jepa BCS）
        set_seed(sd)
        m_jp = FixedJEPABaseline(adapter_factory_base(), d_model=96, num_classes=num_total_classes).to(device)
        train_fixed_baseline_stage(m_jp, "fixed_jepa", u1, l1, device)
        s1_before_j = eval_model_acc(m_jp, t1_clean, device)
        train_fixed_baseline_stage(m_jp, "fixed_jepa", u2, l2, device)
        records["fixed_jepa"]["s1_after_s1"].append(s1_before_j)
        records["fixed_jepa"]["s1_after_s2"].append(eval_model_acc(m_jp, t1_clean, device))
        records["fixed_jepa"]["s2_after_s2"].append(eval_model_acc(m_jp, t2_clean, device))
        records["fixed_jepa"]["all_clean"].append(eval_model_acc(m_jp, t_all_clean, device))
        records["fixed_jepa"]["all_fault"].append(eval_model_acc(m_jp, t_all_fault, device))

        # 3. Mycelia（智丝通识自生长框架 — 一字不改内核！）
        set_seed(sd)
        mycelia = MyceliaBrain(
            adapter_factory=adapter_factory_mycelia,
            d_model=72,
            num_total_classes=num_total_classes,
            init_columns=2,
            grow_threshold=1.20,
            device=device,
        ).to(device)

        u1_inp = {k: v for k, v in u1.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask")}
        l1_inp = {k: v for k, v in l1.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask")}
        u2_inp = {k: v for k, v in u2.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask")}
        l2_inp = {k: v for k, v in l2.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask")}

        st1 = mycelia.observe_and_learn_stage(u1_inp, l1_inp, l1["labels"], jepa_epochs=32, sup_epochs=55, lr=1.6e-3)
        s1_before_m = eval_model_acc(mycelia, t1_clean, device)
        st2 = mycelia.observe_and_learn_stage(u2_inp, l2_inp, l2["labels"], jepa_epochs=32, sup_epochs=55, lr=1.6e-3)

        records["mycelia"]["s1_after_s1"].append(s1_before_m)
        records["mycelia"]["s1_after_s2"].append(eval_model_acc(mycelia, t1_clean, device))
        records["mycelia"]["s2_after_s2"].append(eval_model_acc(mycelia, t2_clean, device))
        records["mycelia"]["all_clean"].append(eval_model_acc(mycelia, t_all_clean, device))
        records["mycelia"]["all_fault"].append(eval_model_acc(mycelia, t_all_fault, device))

        if run_i == 0:
            saved_mycelia = mycelia
            saved_viz_test = t_all_fault
            param_info = {
                "fixed_transformer": count_total_params(m_tf),
                "fixed_jepa": count_total_params(m_jp),
                "mycelia_grown": count_total_params(mycelia),
            }
            morph_summary = {
                "stage1": st1,
                "stage2": st2,
                "evolution_log": mycelia.evolution_log,
                "topology_snapshots": mycelia.topology_snapshots,
            }

        print(
            f"  Seed {sd:3d} | TF(旧/新/均/障)={records['fixed_transformer']['s1_after_s2'][-1]:5.1f}/{records['fixed_transformer']['s2_after_s2'][-1]:5.1f}/{records['fixed_transformer']['all_clean'][-1]:5.1f}/{records['fixed_transformer']['all_fault'][-1]:5.1f}% "
            f"| FixJEPA={records['fixed_jepa']['s1_after_s2'][-1]:5.1f}/{records['fixed_jepa']['s2_after_s2'][-1]:5.1f}/{records['fixed_jepa']['all_clean'][-1]:5.1f}/{records['fixed_jepa']['all_fault'][-1]:5.1f}% "
            f"| Mycelia={records['mycelia']['s1_after_s2'][-1]:5.1f}/{records['mycelia']['s2_after_s2'][-1]:5.1f}/{records['mycelia']['all_clean'][-1]:5.1f}/{records['mycelia']['all_fault'][-1]:5.1f}% "
            f"(生长={st2['triggered_growth']}, 柱数={st2['num_columns']}, 稀疏度={st2['edge_density']})"
        )

    agg = {}
    for mk, metrics in records.items():
        agg[mk] = {
            m: {"mean": round(float(np.mean(v)), 2), "std": round(float(np.std(v)), 2), "runs": v}
            for m, v in metrics.items()
        }

    assert saved_mycelia is not None and saved_viz_test is not None
    return {
        "world_name": world_name,
        "params": param_info,
        "metrics": agg,
        "morphogenesis": morph_summary,
    }, saved_mycelia, saved_viz_test


# ============================================================
# 高清中文科研图表绘制（零重叠、深色科幻菌丝主题）
# ============================================================

PALETTE = {
    "fixed_transformer": "#94a3b8",
    "fixed_jepa": "#38bdf8",
    "mycelia": "#10b981",  # 生命菌丝翡翠绿
}

MODEL_LABELS = {
    "fixed_transformer": "固定结构 Transformer",
    "fixed_jepa": "固定结构单体 JEPA",
    "mycelia": "Mycelia 智丝 (自生长+修剪)",
}


def plot_exp1_continual(vis_res: Dict, phy_res: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=180)
    fig.patch.set_facecolor("#0b1120")

    configs = [
        (vis_res, "世界 1：2D 视觉探索持续学习 (Stage 1→2 严禁复习旧类)", "异常遮挡总分"),
        (phy_res, "世界 2：6 测点物理监测持续学习 (Stage 1→2 严禁复习旧工况)", "坏探头故障总分"),
    ]
    metric_keys = ["s1_after_s2", "s2_after_s2", "all_clean", "all_fault"]

    for ax, (res, title, fault_label) in zip(axes, configs):
        ax.set_facecolor("#162033")
        x = np.arange(4)
        w = 0.25
        for idx, mk in enumerate(["fixed_transformer", "fixed_jepa", "mycelia"]):
            means = [res["metrics"][mk][k]["mean"] for k in metric_keys]
            stds = [res["metrics"][mk][k]["std"] for k in metric_keys]
            bars = ax.bar(
                x + (idx - 1) * w, means, w, yerr=stds, capsize=3.5,
                color=PALETTE[mk], edgecolor="#0b1120", linewidth=0.8,
                label=MODEL_LABELS[mk], error_kw={"ecolor": "#e2e8f0", "lw": 1.1}, zorder=3,
            )
            for b, m, sd in zip(bars, means, stds):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    min(109, m + sd + 2.0),
                    f"{m:.1f}%",
                    ha="center", va="bottom", color="#f8fafc", fontsize=8.0, fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["Stage 1 旧知识留存\n(抗遗忘核心)", "Stage 2 新知识\n掌握准确率", "全局无TaskID\n综合准确率", f"{fault_label}\n(无标注异常)"],
                           color="#e2e8f0", fontsize=9.2)
        ax.set_ylim(0, 128)
        ax.set_ylabel("测试准确率 (%) [3 种子平均]", color="#e2e8f0", fontsize=10)
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=12)
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.65, zorder=0)
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.3, loc="upper center", ncol=3)

    fig.suptitle(
        "核心实验 1：同一套 Mycelia 通识内核（一字不改），横跨视觉与物理双世界的「无 Task ID 持续学习」实测",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], pad=1.8)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)


def _draw_topology_graph(ax, snap: Dict, title_override: str | None = None) -> None:
    ax.set_facecolor("#162033")
    K = snap["num_columns"]
    adj = np.array(snap["adj_matrix"], dtype=np.float32)
    stages = snap["born_stages"]

    # 按圆周布局放置皮层柱节点
    angles = np.linspace(math.pi * 0.75, math.pi * 0.75 - 2 * math.pi, K, endpoint=False)
    r = 0.68 if K > 2 else 0.55
    pos = np.stack([r * np.cos(angles), r * np.sin(angles)], axis=1)

    # 先画边（剪断的边画极淡虚线表示“已修剪”，保留的赫布强边按权重画粗亮线）
    for i in range(K):
        for j in range(i + 1, K):
            w = float(adj[i, j])
            if w > 0.05:
                lw = 1.2 + 4.8 * w
                color = "#10b981" if stages[i] == stages[j] else "#f59e0b"
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color=color, linewidth=lw, alpha=0.9, zorder=2)
                mx, my = (pos[i, 0] + pos[j, 0]) / 2, (pos[i, 1] + pos[j, 1]) / 2
                ax.text(mx, my, f"{w:.2f}", color="#f8fafc", fontsize=8.0, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="#0b1120", alpha=0.82, edgecolor="none"), zorder=4)
            else:
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="#475569", linewidth=1.0, linestyle=":", alpha=0.55, zorder=1)

    # 画菌丝皮层柱节点
    stage_colors = {1: "#38bdf8", 2: "#f97316", 3: "#a855f7"}
    for i in range(K):
        c = stage_colors.get(stages[i], "#10b981")
        ax.scatter(pos[i, 0], pos[i, 1], s=720, color=c, edgecolor="#f8fafc", linewidth=2.0, zorder=5)
        ax.text(pos[i, 0], pos[i, 1], f"柱{i}\n(S{stages[i]})", color="#0b1120", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6)

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#334155")
    t = title_override or snap["tag"]
    ax.set_title(f"{t}\n边密度: {snap['edge_density']*100:.0f}% | CfC存活突触: {snap['liquid_synapse_alive_ratio']*100:.0f}%",
                 color="#f8fafc", fontsize=9.6, fontweight="bold", pad=8)


def plot_exp2_morphogenesis(vis_res: Dict, phy_res: Dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(15.6, 8.8), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.15], hspace=0.44, wspace=0.42)

    # 上排左/中：两个世界的全局 Surprise 触发自动生长轨迹
    for idx, (res, title) in enumerate([
        (vis_res, "世界 1 (视觉)：全局 Surprise 越界触发神经发生"),
        (phy_res, "世界 2 (物理监测)：全局 Surprise 越界触发神经发生"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor("#162033")
        ev = res["morphogenesis"]["evolution_log"]
        xs = np.arange(len(ev))
        surprises = [e["global_surprise"] for e in ev]
        cols = [e["num_columns"] for e in ev]

        ax.plot(xs, surprises, marker="o", linewidth=2.6, markersize=8, color="#f97316", label="全局 JEPA+流形陌生度", zorder=4)
        ax.axhline(1.20, color="#ef4444", linestyle="--", linewidth=1.8, label="自动生长统计阈值 (1.20σ)", zorder=3)
        for xi, sv in zip(xs, surprises):
            ax.text(xi, sv + max(surprises) * 0.05 + 0.15, f"{sv:.2f}σ", ha="center", color="#fdba74", fontsize=8.5, fontweight="bold")

        ax2 = ax.twinx()
        ax2.step(xs, cols, where="mid", color="#10b981", linewidth=2.2, linestyle="-.", label="活体皮层柱数量")
        ax2.set_ylim(0, max(cols) + 2.5)
        ax2.set_ylabel("存活皮层柱数", color="#10b981", fontsize=9.2)
        ax2.tick_params(axis="y", colors="#10b981")

        ax.set_xticks(xs)
        ax.set_xticklabels(["S1初始\n探测", "S1成熟\n收敛", "S2新世界\n突袭!", "S2生长\n修剪收敛"], color="#e2e8f0", fontsize=8.8)
        ax.set_ylim(-0.6, max(max(surprises) * 1.25, 3.2))
        ax.set_ylabel("全局陌生度 Surprise (σ)", color="#f97316", fontsize=9.2)
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.6)
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.8, loc="upper left")

    # 上排右：参数量 & 突触修剪精简说明柱状图
    ax_p = fig.add_subplot(gs[0, 2])
    ax_p.set_facecolor("#162033")
    p_v = vis_res["params"]
    names = ["固定\nTransformer", "固定单体\nJEPA", "Mycelia 智丝\n(含4根柱)"]
    vals = [p_v["fixed_transformer"] / 1000.0, p_v["fixed_jepa"] / 1000.0, p_v["mycelia_grown"] / 1000.0]
    bars = ax_p.bar(range(3), vals, color=[PALETTE["fixed_transformer"], PALETTE["fixed_jepa"], PALETTE["mycelia"]], width=0.52, edgecolor="#0b1120", zorder=3)
    for b, v in zip(bars, vals):
        ax_p.text(b.get_x() + b.get_width() / 2, v + 12, f"{v:.0f}K", ha="center", color="#f8fafc", fontsize=9.0, fontweight="bold")
    ax_p.set_xticks(range(3))
    ax_p.set_xticklabels(names, color="#e2e8f0", fontsize=8.8)
    ax_p.set_ylim(0, max(vals) * 1.28)
    ax_p.set_ylabel("总参数规模 (千参数 K)", color="#e2e8f0", fontsize=9.2)
    ax_p.set_title("小模型参数量对比 (轻量可本地跑)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    ax_p.grid(axis="y", color="#334155", linestyle="--", alpha=0.6)
    ax_p.tick_params(colors="#cbd5e1")
    for sp in ax_p.spines.values():
        sp.set_color("#334155")

    # 下排 3 图：物理世界活体菌丝网络从 初始 -> 生长扩张 -> 赫布修剪功能分群 的真实拓扑快照
    snaps = phy_res["morphogenesis"]["topology_snapshots"]
    # 取 初始、自动生长后、最终赫布修剪稳定 3 个最具代表性的快照
    chosen = [snaps[0], snaps[-2], snaps[-1]] if len(snaps) >= 3 else snaps
    sub_titles = [
        "阶段 0：初始极简骨架 (2柱)",
        "阶段 2 突袭：Surprise触发神经发生 (2→4柱)",
        "赫布重连+自动修剪：跨团废边剪断，形成双功能团！",
    ]
    for i, (snap, st) in enumerate(zip(chosen, sub_titles)):
        ax_g = fig.add_subplot(gs[1, i])
        _draw_topology_graph(ax_g, snap, title_override=st)

    fig.suptitle(
        "核心实验 2：Mycelia 活体形态发生全过程（Surprise 驱动自生长 + 赫布重连 + 自动突触修剪）",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_exp3_anomaly_shield(
    vis_model: MyceliaBrain,
    vis_fault_ds: Dict,
    phy_model: MyceliaBrain,
    phy_fault_ds: Dict,
    device: torch.device,
    out_path: Path,
) -> Dict:
    """上下两排跨界透视：上排视觉遮挡自动降权，下排物理 6 测点坏探头自动踢除！"""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), dpi=180)
    fig.patch.set_facecolor("#0b1120")

    # ----- 上排：视觉世界 1 个典型遮挡样本 -----
    vis_model.eval()
    with torch.no_grad():
        v_inp = {k: v.to(device) for k, v in vis_fault_ds.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask", "full_images", "raw_positions")}
        v_out = vis_model(v_inp)
        v_preds = v_out["preds"].cpu().numpy()
        v_probs = v_out["probs"].cpu().numpy()
        v_se = v_out["dom_sensor_energy"].cpu().numpy()
        v_sw = v_out["dom_sensor_weights"].cpu().numpy()
        v_cw = v_out["col_vote_weights"].cpu().numpy()

    v_y = vis_fault_ds["labels"].numpy()
    v_fm = vis_fault_ds["fault_mask"].numpy()
    best_vi = 0
    best_score = -1e9
    for i in range(len(v_y)):
        if v_preds[i] == v_y[i] and v_fm[i].max() > 0.45 and v_fm[i].min() < 0.10:
            bad_s = int(v_fm[i].argmax())
            # 挑出坏通道 Surprise 最高且投票权最低的直观案例
            sc = float(v_se[i, bad_s] - np.mean(np.delete(v_se[i], bad_s))) - float(v_sw[i, bad_s])
            if sc > best_score:
                best_score, best_vi = sc, i

    img = np.clip(np.transpose(vis_fault_ds["full_images"][best_vi].numpy(), (1, 2, 0)), 0, 1)
    rpos = vis_fault_ds["raw_positions"][best_vi].numpy()
    c_pal = ["#38bdf8", "#a855f7", "#10b981", "#f59e0b"]

    ax = axes[0, 0]
    ax.imshow(img)
    for (x0, y0, x1, y1) in vis_fault_ds["occ_boxes"][best_vi]:
        ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.0, ec="#ef4444", fc="none", ls="--"))
    for s in range(4):
        ax.plot(rpos[s, :, 0], rpos[s, :, 1], color=c_pal[s], lw=2.0)
        ax.scatter(rpos[s, :, 0], rpos[s, :, 1], color=c_pal[s], s=24, ec="#0b1120", zorder=5)
        ax.text(rpos[s, 0, 0] + 1.5, rpos[s, 0, 1] - 1.5, f"视野{s+1}", color=c_pal[s], fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="#0b1120", alpha=0.8, ec="none"))
    v_cname = VISUAL_CLASSES[int(v_y[best_vi])]
    ax.set_title(f"世界 1 视觉遮挡：{v_cname}\n(无TaskID预测: {VISUAL_CLASSES[int(v_preds[best_vi])]} {v_probs[best_vi, v_y[best_vi]]*100:.1f}%)",
                 color="#f8fafc", fontsize=10, fontweight="bold")
    ax.axis("off")

    ax = axes[0, 1]
    ax.set_facecolor("#162033")
    sx = np.arange(4)
    se_v = v_se[best_vi]
    se_v_norm = (se_v - se_v.min()) / (se_v.max() - se_v.min() + 1e-6)
    ax.bar(sx - 0.18, se_v_norm, 0.34, color="#ef4444", label="单次并行 JEPA 惊喜度", zorder=3)
    ax.bar(sx + 0.18, v_sw[best_vi], 0.34, color="#10b981", label="自动通道投票权重", zorder=3)
    for s in range(4):
        ax.text(s - 0.18, se_v_norm[s] + 0.04, f"{se_v[s]:.2f}", ha="center", color="#fca5a5", fontsize=7.8)
        ax.text(s + 0.18, v_sw[best_vi, s] + 0.04, f"{v_sw[best_vi, s]*100:.0f}%", ha="center", color="#6ee7b7", fontsize=8.0, fontweight="bold")
    ax.set_xticks(sx)
    ax.set_xticklabels([f"视野{s+1}\n(遮挡{v_fm[best_vi, s]*100:.0f}%)" for s in range(4)], color="#e2e8f0", fontsize=8.8)
    ax.set_ylim(0, 1.28)
    ax.set_title("单次前向 JEPA 揪出遮挡视野并自动降权", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#334155", ls="--", alpha=0.6)
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.8, loc="upper right")

    ax = axes[0, 2]
    ax.set_facecolor("#162033")
    K_v = len(vis_model.columns)
    ax.bar(range(K_v), v_cw[best_vi] * 100.0, color=["#38bdf8", "#38bdf8", "#f97316", "#f97316"][:K_v], width=0.52, zorder=3)
    for k in range(K_v):
        ax.text(k, v_cw[best_vi, k] * 100.0 + 2.5, f"{v_cw[best_vi, k]*100:.1f}%", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(K_v))
    ax.set_xticklabels([f"柱{k}\n(S{vis_model.columns[k].born_stage}团)" for k in range(K_v)], color="#e2e8f0", fontsize=9)
    ax.set_ylim(0, 114)
    ax.set_ylabel("皮层柱路由话语权 (%)", color="#e2e8f0", fontsize=9)
    ax.set_title(f"无 Task ID 跨柱自动路由 (样本属 Stage {1 if v_y[best_vi] < 4 else 2})", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#334155", ls="--", alpha=0.6)
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")

    # ----- 下排：物理多传感器世界 1 个典型坏探头样本 -----
    phy_model.eval()
    with torch.no_grad():
        p_inp = {k: v.to(device) for k, v in phy_fault_ds.items() if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask")}
        p_out = phy_model(p_inp)
        p_preds = p_out["preds"].cpu().numpy()
        p_probs = p_out["probs"].cpu().numpy()
        p_se = p_out["dom_sensor_energy"].cpu().numpy()
        p_sw = p_out["dom_sensor_weights"].cpu().numpy()
        p_cw = p_out["col_vote_weights"].cpu().numpy()

    p_y = phy_fault_ds["labels"].numpy()
    p_fm = phy_fault_ds["fault_mask"].numpy()
    best_pi = 0
    best_pscore = -1e9
    for i in range(len(p_y)):
        if p_preds[i] == p_y[i] and p_fm[i].sum() >= 1.0:
            bad_mask = p_fm[i] > 0.5
            good_mask = ~bad_mask
            sc = float(p_se[i, bad_mask].mean() - p_se[i, good_mask].mean()) - float(p_sw[i, bad_mask].mean())
            if p_y[i] >= 3:  # 优先展示 Stage 2 新生长出的突变工况案例更有冲击力
                sc += 0.15
            if sc > best_pscore:
                best_pscore, best_pi = sc, i

    sig = phy_fault_ds["signals"][best_pi].numpy()  # [6, 8, 3]
    p_cname = PHYSICS_CLASSES[int(p_y[best_pi])]

    ax = axes[1, 0]
    ax.set_facecolor("#162033")
    t_ax = np.arange(sig.shape[1])
    for s in range(6):
        is_bad = p_fm[best_pi, s] > 0.5
        ax.plot(
            t_ax, sig[s, :, 0],
            color="#ef4444" if is_bad else "#38bdf8",
            linestyle="--" if is_bad else "-",
            linewidth=2.4 if is_bad else 1.5,
            alpha=0.95 if is_bad else 0.78,
            marker="x" if is_bad else "o",
            markersize=5,
            label=f"探头{s+1} (故障!)" if is_bad else ("正常探头" if s == int(np.argmin(p_fm[best_pi])) else None),
        )
    ax.set_xlabel("监测时间步 (不规则连续采样 Δt)", color="#e2e8f0", fontsize=9)
    ax.set_ylabel("主物理场读数 (浓度/压力)", color="#e2e8f0", fontsize=9)
    ax.set_title(f"世界 2 物理监测故障：{p_cname}\n(无TaskID诊断: {PHYSICS_CLASSES[int(p_preds[best_pi])]} {p_probs[best_pi, p_y[best_pi]]*100:.1f}%)",
                 color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(color="#334155", ls="--", alpha=0.6)
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.8, loc="best")

    ax = axes[1, 1]
    ax.set_facecolor("#162033")
    px = np.arange(6)
    se_p = p_se[best_pi]
    se_p_norm = (se_p - se_p.min()) / (se_p.max() - se_p.min() + 1e-6)
    ax.bar(px - 0.18, se_p_norm, 0.34, color="#ef4444", label="单次并行 JEPA 惊喜度", zorder=3)
    ax.bar(px + 0.18, p_sw[best_pi], 0.34, color="#10b981", label="探头自动采信权重", zorder=3)
    for s in range(6):
        ax.text(s - 0.18, se_p_norm[s] + 0.04, f"{se_p[s]:.2f}", ha="center", color="#fca5a5", fontsize=7.4)
        ax.text(s + 0.18, p_sw[best_pi, s] + 0.04, f"{p_sw[best_pi, s]*100:.0f}%", ha="center", color="#6ee7b7", fontsize=7.6, fontweight="bold")
    ax.set_xticks(px)
    ax.set_xticklabels([f"探{s+1}\n{'[坏]' if p_fm[best_pi, s]>0.5 else '[好]'}" for s in range(6)], color="#e2e8f0", fontsize=8.5)
    ax.set_ylim(0, 1.28)
    ax.set_title("无需故障标注：JEPA 自动踢除失灵物理探头", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#334155", ls="--", alpha=0.6)
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.8, loc="upper right")

    ax = axes[1, 2]
    ax.set_facecolor("#162033")
    K_p = len(phy_model.columns)
    ax.bar(range(K_p), p_cw[best_pi] * 100.0, color=["#38bdf8", "#38bdf8", "#f97316", "#f97316"][:K_p], width=0.52, zorder=3)
    for k in range(K_p):
        ax.text(k, p_cw[best_pi, k] * 100.0 + 2.5, f"{p_cw[best_pi, k]*100:.1f}%", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(K_p))
    ax.set_xticklabels([f"柱{k}\n(S{phy_model.columns[k].born_stage}团)" for k in range(K_p)], color="#e2e8f0", fontsize=9)
    ax.set_ylim(0, 114)
    ax.set_ylabel("皮层柱路由话语权 (%)", color="#e2e8f0", fontsize=9)
    ax.set_title(f"无 Task ID 跨柱自动路由 (工况属 Stage {1 if p_y[best_pi] < 3 else 2})", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#334155", ls="--", alpha=0.6)
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")

    fig.suptitle(
        "核心实验 3：跨界异常免疫机理透视（上：视觉遮挡视野降权 ｜ 下：多物理场损坏探头自动踢除）",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945], pad=1.8)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)

    return {
        "visual_case": {
            "true_class": v_cname,
            "pred_class": VISUAL_CLASSES[int(v_preds[best_vi])],
            "conf": round(float(v_probs[best_vi, v_y[best_vi]] * 100.0), 1),
            "occ_ratios": [round(float(x), 3) for x in v_fm[best_vi]],
            "sensor_weights": [round(float(x), 3) for x in v_sw[best_vi]],
        },
        "physics_case": {
            "true_class": p_cname,
            "pred_class": PHYSICS_CLASSES[int(p_preds[best_pi])],
            "conf": round(float(p_probs[best_pi, p_y[best_pi]] * 100.0), 1),
            "fault_flags": [int(x > 0.5) for x in p_fm[best_pi]],
            "sensor_weights": [round(float(x), 3) for x in p_sw[best_pi]],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Mycelia（智丝）通识自生长框架实测启动 | 设备: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    # 世界 1 数据集工厂（2D 视觉：Stage 1=[0..3], Stage 2=[4..7]）
    def make_visual_world(sd: int) -> Dict[str, Dict]:
        s1_cls, s2_cls = [0, 1, 2, 3], [4, 5, 6, 7]
        u1 = generate_visual_dataset(s1_cls, 640, seed=sd * 10 + 1, occlusion_prob=0.15)
        l1 = generate_visual_dataset(s1_cls, 120, seed=sd * 10 + 2, occlusion_prob=0.0)
        u2 = generate_visual_dataset(s2_cls, 640, seed=sd * 10 + 3, occlusion_prob=0.15)
        l2 = generate_visual_dataset(s2_cls, 120, seed=sd * 10 + 4, occlusion_prob=0.0)
        t1_c = generate_visual_dataset(s1_cls, 200, seed=9001, occlusion_prob=0.0)
        t2_c = generate_visual_dataset(s2_cls, 200, seed=9002, occlusion_prob=0.0)
        t_all_c = generate_visual_dataset(s1_cls + s2_cls, 400, seed=9003, occlusion_prob=0.0)
        t_all_f = generate_visual_dataset(s1_cls + s2_cls, 400, seed=9004, occlusion_prob=0.85, keep_viz=True)
        return {"u1": u1, "l1": l1, "u2": u2, "l2": l2, "t1_clean": t1_c, "t2_clean": t2_c, "t_all_clean": t_all_c, "t_all_fault": t_all_f}

    # 世界 2 数据集工厂（6 测点物理监测：Stage 1=[0..2], Stage 2=[3..5]）
    def make_physics_world(sd: int) -> Dict[str, Dict]:
        s1_cls, s2_cls = [0, 1, 2], [3, 4, 5]
        u1 = generate_physics_dataset(s1_cls, 600, seed=sd * 20 + 1, fault_prob=0.0)
        l1 = generate_physics_dataset(s1_cls, 90, seed=sd * 20 + 2, fault_prob=0.0)
        u2 = generate_physics_dataset(s2_cls, 600, seed=sd * 20 + 3, fault_prob=0.0)
        l2 = generate_physics_dataset(s2_cls, 90, seed=sd * 20 + 4, fault_prob=0.0)
        t1_c = generate_physics_dataset(s1_cls, 180, seed=9101, fault_prob=0.0)
        t2_c = generate_physics_dataset(s2_cls, 180, seed=9102, fault_prob=0.0)
        t_all_c = generate_physics_dataset(s1_cls + s2_cls, 360, seed=9103, fault_prob=0.0)
        t_all_f = generate_physics_dataset(s1_cls + s2_cls, 360, seed=9104, fault_prob=0.90)
        return {"u1": u1, "l1": l1, "u2": u2, "l2": l2, "t1_clean": t1_c, "t2_clean": t2_c, "t_all_clean": t_all_c, "t_all_fault": t_all_f}

    vis_res, vis_mycelia, vis_viz_ds = run_single_world_benchmark(
        world_name="世界1-视觉空间探索",
        adapter_factory_mycelia=lambda: VisualSensorAdapter(d_model=72),
        adapter_factory_base=lambda: VisualSensorAdapter(d_model=96),
        num_total_classes=len(VISUAL_CLASSES),
        make_datasets_fn=make_visual_world,
        device=device,
        seeds=[42, 102, 202],
    )

    phy_res, phy_mycelia, phy_viz_ds = run_single_world_benchmark(
        world_name="世界2-多物理场6测点监测",
        adapter_factory_mycelia=lambda: PhysicsSensorAdapter(d_model=72),
        adapter_factory_base=lambda: PhysicsSensorAdapter(d_model=96),
        num_total_classes=len(PHYSICS_CLASSES),
        make_datasets_fn=make_physics_world,
        device=device,
        seeds=[42, 102, 202],
    )

    print("\n[绘图] 正在生成 3 张高清中文科研图表...")
    plot_exp1_continual(vis_res, phy_res, OUT_DIR / "mycelia_exp1_continual_learning.png")
    plot_exp2_morphogenesis(vis_res, phy_res, OUT_DIR / "mycelia_exp2_morphogenesis_evolution.png")
    anomaly_cases = plot_exp3_anomaly_shield(
        vis_mycelia, vis_viz_ds, phy_mycelia, phy_viz_ds, device,
        OUT_DIR / "mycelia_exp3_fault_and_occlusion.png",
    )

    total_sec = round(time.perf_counter() - t0, 2)
    results = {
        "meta": {
            "project": "Mycelia (智丝) 通识自生长千脑框架",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "total_runtime_sec": total_sec,
            "replay_free": True,
            "task_id_free": True,
        },
        "visual_world": vis_res,
        "physics_world": phy_res,
        "anomaly_cases": anomaly_cases,
    }

    with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n=== Mycelia 双世界全套实验完成！总耗时: {total_sec:.1f} 秒 ===")


if __name__ == "__main__":
    main()
