"""
Mycelia（智丝）v0.4 自然无干预长周期演化实验 (200-Step Autonomous Life-Stream)

本版 v0.4 相对 v0.3 的 2 项纯粹生物自然律升级（全程依然零 Stage ID / 零 Task ID / 零旧数据回放）：
1. 能力驱动发育成熟律 (Competence-Based Maturation):
   一根菌丝柱不再机械按“活够12步”判定成熟，而是必须活够基础发育期且自身近期在线掌握度平稳达标后，
   才进入成熟态——让学习较慢的视觉模态自然拥有更长的发育期，绝不未学走路就提前误分裂。
2. 困惑写保护机制 (Surprise Write-Gate / Metaplasticity):
   当已成熟柱子突然遭遇高陌生度数据流 (cur_surprise > surprise_base) 时，
   大脑本能抑制对旧脑区的覆盖写入（并阻止陌生样本污染旧柱标定缓存），只将困惑积攒进蓄水池；
   - 若仅偶发 1 步噪点 -> 蓄水池回落，不误分裂；
   - 若连续多步陌生导致蓄水池溢出 -> 毫发无损封存旧柱记忆，原地分裂长出 1 根全新菌丝柱学习新世界！
3. 拉长至 200 个高密度连续时间窗口（单世界 9,000 条样本流 × 3 纪元自然涌现），
   导出标准 200 步密集 CSV 交由本机 Origin 2024 Skill 自动绘制出版级长演化曲线！
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mycelia_brain import (
    FixedJEPABaseline,
    FixedTransformerBaseline,
    MycelialColumn,
    count_total_params,
)
from worlds import (
    PHYSICS_CLASSES,
    VISUAL_CLASSES,
    PhysicsSensorAdapter,
    VisualSensorAdapter,
    generate_physics_dataset,
    generate_visual_dataset,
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
        if isinstance(v, torch.Tensor) and k not in ("labels", "fault_mask", "full_images", "raw_positions")
    }


def _eval_acc(model: nn.Module, ds: Dict, device: torch.device, batch_size: int = 128) -> float:
    model.eval()
    n = len(ds["labels"])
    if n == 0:
        return 0.0
    correct = 0
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = torch.arange(s, min(n, s + batch_size))
            out = model(_strip_meta(ds, idx, device))
            correct += int((out["preds"] == ds["labels"][idx].to(device)).sum().item())
    return round(100.0 * correct / n, 2)


# ============================================================
# v0.4 极简生物自然律驱动的活体 Mycelia（写保护 + 能力成熟 + 无干预自演化）
# ============================================================

class AutonomousMycelia(nn.Module):
    """
    出生时仅有 1 根种子皮层柱，全程无任何人工阶段/任务边界提示。
    底层 5 条极简自然律：
      1) 能力驱动成熟：age >= min_dev_age 且近期平滑在线准确率 >= competence_thresh 才进入成熟态；
      2) 困惑写保护：已成熟柱遇高陌生流 (E > surprise_base) 自动关停破坏性覆盖写入，守住短期记忆；
      3) 蓄水池溢出分裂：持续高困惑灌满蓄水池 -> 封存老柱、分裂长出 1 根新菌丝柱（带冷却期）；
      4) 在线小步渐进学习：允许初期犯错、震荡与慢慢爬坡；
      5) 连续赫布增益/自然衰减 + CfC 液态突触自然代谢（用进废退）。
    """

    def __init__(
        self,
        adapter_factory: Callable[[], nn.Module],
        d_model: int = 72,
        num_total_classes: int = 6,
        device: torch.device = torch.device("cuda"),
        surprise_base: float = 1.15,
        mitosis_overflow: float = 0.55,
        min_dev_age: int = 14,
        competence_thresh: float = 0.80,
        mitosis_cooldown: int = 14,
        max_columns: int = 8,
    ):
        super().__init__()
        self.adapter_factory = adapter_factory
        self.d_model = d_model
        self.num_total_classes = num_total_classes
        self.device_ref = device

        self.surprise_base = surprise_base
        self.mitosis_overflow = mitosis_overflow
        self.min_dev_age = min_dev_age
        self.competence_thresh = competence_thresh
        self.mitosis_cooldown = mitosis_cooldown
        self.max_columns = max_columns

        # 出生：仅 1 根种子柱！
        seed_col = MycelialColumn(
            adapter=adapter_factory(),
            d_model=d_model,
            num_total_classes=num_total_classes,
            col_id=0,
            born_stage=1,
        ).to(device)
        self.columns = nn.ModuleList([seed_col])
        self.col_ages: List[int] = [0]
        self.col_ema_acc: List[float] = [0.0]
        self.col_competent: List[bool] = [False]
        self.col_optimizers: List[torch.optim.Optimizer] = [
            torch.optim.AdamW(seed_col.parameters(), lr=2.2e-3, weight_decay=1e-2)
        ]
        # 每根活跃柱近期干净经验窗口（仅用于自身流形标定，绝不跨柱回放训练！）
        self._recent_buf: Dict[int, List[Tuple[Dict[str, torch.Tensor], torch.Tensor]]] = {0: []}

        self.adj_weights = torch.ones((1, 1), dtype=torch.float32)
        self.surprise_pool: float = 0.0
        self.steps_since_mitosis: int = 0
        self.mitosis_events: List[Dict] = []

    def _active_col_idx(self) -> int:
        for i in range(len(self.columns) - 1, -1, -1):
            if not self.columns[i].mature:
                return i
        return len(self.columns) - 1

    @torch.no_grad()
    def _measure_stream_surprise(self, batch_gpu: Dict[str, torch.Tensor]) -> float:
        calibrated = [i for i, c in enumerate(self.columns) if c.known_class_mask.any()]
        if not calibrated:
            return 0.0
        means = []
        for idx in calibrated:
            col = self.columns[idx]
            col.eval()
            out = col(batch_gpu, use_sensor_gating=True)
            means.append(float(out["novelty_energy"].mean().item()))
        return min(means)

    @torch.no_grad()
    def _soft_calibrate_active(self, col_idx: int) -> None:
        buf = self._recent_buf.get(col_idx, [])
        if not buf:
            return
        col = self.columns[col_idx]
        col.eval()
        keys = buf[0][0].keys()
        cat_inp = {k: torch.cat([b[0][k] for b in buf], dim=0).to(self.device_ref) for k in keys}
        cat_y = torch.cat([b[1] for b in buf], dim=0).to(self.device_ref)

        out = col(cat_inp, use_sensor_gating=True)
        emb_l = out["emb"]
        emb_norm = out["emb_norm"]
        jepa_e = out["sample_jepa_energy"]
        td_e = out["td_error"]

        unique_cls = cat_y.unique()
        col.known_class_mask.zero_()
        centered = []
        for c in unique_cls:
            ci = int(c.item())
            m = cat_y == ci
            if m.sum() >= 2:
                col.class_prototypes[ci].copy_(F.normalize(emb_norm[m].mean(dim=0), dim=-1))
                mu_c = emb_l[m].mean(dim=0)
                col.class_means_raw[ci].copy_(mu_c)
                centered.append(emb_l[m] - mu_c.unsqueeze(0))
                col.known_class_mask[ci] = True

        if not centered:
            return
        H_c = torch.cat(centered, dim=0).float()
        cov = (H_c.T @ H_c) / max(1, H_c.shape[0] - 1)
        avg_v = torch.diag(cov).mean().clamp_min(0.06)
        prec = torch.linalg.pinv(0.84 * cov + 0.16 * avg_v * torch.eye(col.ood_dim, device=cov.device))
        col.precision_mat.copy_(prec)

        known_idx = col.known_class_mask
        c_means = col.class_means_raw[known_idx]
        diff = emb_l.unsqueeze(1) - c_means.unsqueeze(0)
        mahal = torch.sqrt((torch.matmul(diff, prec) * diff).sum(dim=-1).clamp_min(1e-6)).min(dim=-1).values
        protos = F.normalize(col.class_prototypes[known_idx], dim=-1)
        pdist = 1.0 - (emb_norm @ protos.T).max(dim=-1).values

        def _med_mad(t: torch.Tensor, mn: float):
            med = torch.median(t)
            mad = torch.median((t - med).abs()) * 1.4826
            return med, mad.clamp_min(mn)

        jm, js = _med_mad(jepa_e, 0.025)
        tm, ts = _med_mad(td_e, 0.025)
        mm, ms = _med_mad(mahal, 0.25)
        pm, ps = _med_mad(pdist, 0.012)
        col.jepa_mu.copy_(jm)
        col.jepa_sigma.copy_(js)
        col.td_mu.copy_(tm)
        col.td_sigma.copy_(ts)
        col.mahal_mu.copy_(mm)
        col.mahal_sigma.copy_(ms)
        col.proto_mu.copy_(pm)
        col.proto_sigma.copy_(ps)

    def _spontaneous_mitosis(self, step: int, trigger_s: float) -> int:
        parent_idx = self._active_col_idx()
        parent_col = self.columns[parent_idx]
        # 因有困惑写保护，母柱在等待分裂期间毫发无损，直接以纯净缓存定格封存！
        self._soft_calibrate_active(parent_idx)
        for p in parent_col.parameters():
            p.requires_grad_(False)
        parent_col.mature = True
        self._recent_buf.pop(parent_idx, None)

        new_id = len(self.columns)
        new_col = MycelialColumn(
            adapter=self.adapter_factory(),
            d_model=self.d_model,
            num_total_classes=self.num_total_classes,
            col_id=new_id,
            born_stage=new_id + 1,
        ).to(self.device_ref)
        self.columns.append(new_col)
        self.col_ages.append(0)
        self.col_ema_acc.append(0.0)
        self.col_competent.append(False)
        self.col_optimizers.append(
            torch.optim.AdamW(new_col.parameters(), lr=2.2e-3, weight_decay=1e-2)
        )
        self._recent_buf[new_id] = []

        old_k = new_id
        new_k = new_id + 1
        new_adj = torch.full((new_k, new_k), 0.36, dtype=torch.float32)
        new_adj[:old_k, :old_k] = self.adj_weights
        new_adj.fill_diagonal_(1.0)
        self.adj_weights = new_adj

        self.surprise_pool = 0.0
        self.steps_since_mitosis = 0
        self.mitosis_events.append({
            "step": step,
            "new_col_id": new_id,
            "num_columns": new_k,
            "surprise": round(trigger_s, 3),
        })
        print(f"    [Step {step:3d} 自发分裂!] 持续困惑溢出 (E={trigger_s:.2f}σ) -> 完好封存母柱{parent_idx}，自然长出新菌丝柱 {new_id} (总柱数={new_k})")
        return new_id

    @torch.no_grad()
    def _natural_metabolism_step(self, batch_gpu: Dict[str, torch.Tensor], active_idx: int) -> Tuple[float, float]:
        K = len(self.columns)
        if K > 1:
            acts = []
            for col in self.columns:
                col.eval()
                out = col(batch_gpu, use_sensor_gating=True)
                a = torch.sigmoid(-1.30 * out["novelty_energy"] + 0.50)
                acts.append(a)
            A = torch.stack(acts, dim=1)
            co = ((A.T @ A) / max(1, A.shape[0])).cpu()

            updated = self.adj_weights.clone()
            for i in range(K):
                for j in range(K):
                    if i == j:
                        updated[i, j] = 1.0
                        continue
                    if i == active_idx or j == active_idx:
                        w_next = 0.85 * float(updated[i, j].item()) + 0.15 * float(co[i, j].item())
                        updated[i, j] = 0.0 if w_next < 0.16 else min(1.0, w_next)
            updated.fill_diagonal_(1.0)
            self.adj_weights = updated

        # 内部 CfC 液态突触自然代谢（仅对未写保护且已度过初期的活跃柱做温和“用进废退”）
        col = self.columns[active_idx]
        if self.col_ages[active_idx] >= 8 and self.col_ages[active_idx] % 2 == 0:
            cur_alive = float(col.liquid_organ.synapse_mask.mean().item())
            if cur_alive > 0.60:
                mag = (col.liquid_organ.ff1.weight.abs() + col.liquid_organ.ff2.weight.abs()) * col.liquid_organ.synapse_mask
                alive_vals = mag[col.liquid_organ.synapse_mask > 0.5]
                if alive_vals.numel() > 10:
                    natural_thresh = float(alive_vals.mean().item()) * 0.24
                    new_mask = ((mag >= natural_thresh) & (col.liquid_organ.synapse_mask > 0.5)).float()
                    if float(new_mask.mean().item()) >= 0.50:
                        col.liquid_organ.synapse_mask.copy_(new_mask)

        off = ~torch.eye(K, dtype=torch.bool)
        edge_density = float((self.adj_weights[off] > 0.05).float().mean().item()) if K > 1 else 1.0
        avg_syn = float(np.mean([float(c.liquid_organ.synapse_mask.mean().item()) for c in self.columns]))
        return round(edge_density, 4), round(avg_syn, 4)

    def live_one_step(
        self,
        step: int,
        unlabeled_gpu: Dict[str, torch.Tensor],
        labeled_gpu: Dict[str, torch.Tensor],
        labels_gpu: torch.Tensor,
        inner_steps: int = 5,
    ) -> Dict[str, float]:
        self.steps_since_mitosis += 1
        active_idx = self._active_col_idx()

        # 1. 先感知当前外部世界的真实陌生度
        cur_surprise = self._measure_stream_surprise(labeled_gpu)

        # 2. 只有当活跃柱真正“发育成熟”(能力达标) 后，才启动困惑蓄水池与困惑写保护！
        is_competent = self.col_competent[active_idx]
        write_protected = False
        if is_competent:
            excess = max(0.0, cur_surprise - self.surprise_base)
            self.surprise_pool = 0.50 * self.surprise_pool + 0.50 * excess
            if cur_surprise > self.surprise_base:
                write_protected = True
        else:
            self.surprise_pool = 0.50 * self.surprise_pool

        # 3. 检查是否自发分裂（蓄水池溢出 + 冷却期满 + 柱数未达上限）
        grew_now = 0
        if (
            is_competent
            and self.surprise_pool >= self.mitosis_overflow
            and self.steps_since_mitosis >= self.mitosis_cooldown
            and len(self.columns) < self.max_columns
        ):
            active_idx = self._spontaneous_mitosis(step=step, trigger_s=cur_surprise)
            grew_now = 1
            write_protected = False  # 新分裂柱完全开放学习！

        col = self.columns[active_idx]
        opt = self.col_optimizers[active_idx]
        last_pred_loss = 0.0
        last_emb_std = 0.0

        # 4. 困惑写保护核心：若已成熟老柱正遭遇高度陌生新世界且蓄水池尚未溢出，
        #    本能暂停破坏性覆盖写入，守住旧短期记忆，等待下一两步确认后自然分裂！
        if not write_protected:
            col.train()
            trainable = [p for p in col.parameters() if p.requires_grad]
            batch_acc_sum = 0.0
            for _ in range(inner_steps):
                opt.zero_grad(set_to_none=True)
                st = col.jepa_self_supervised_step(unlabeled_gpu)
                use_gate = self.col_ages[active_idx] >= 8
                out = col(labeled_gpu, use_sensor_gating=use_gate)
                loss_ce = F.cross_entropy(out["logits"], labels_gpu, label_smoothing=0.04)
                w_pos = F.normalize(col.proto_weights[labels_gpu], dim=-1)
                loss_compact = (1.0 - (out["emb_norm"] * w_pos).sum(dim=-1)).mean()
                B_s, S_s, _ = out["sensor_states"].shape
                td_in = torch.cat([w_pos.unsqueeze(1).expand(B_s, S_s, col.ood_dim), out["sensor_geo"].mean(dim=2)], dim=-1)
                td_hat = col.td_predictor(td_in)
                s_tgt = out["sensor_states"].detach()
                loss_td = 0.65 * (1.0 - (F.normalize(td_hat, dim=-1) * F.normalize(s_tgt, dim=-1)).sum(dim=-1)).mean() \
                          + 0.35 * F.smooth_l1_loss(td_hat, s_tgt)

                total_loss = 0.35 * st["loss"] + loss_ce + 0.35 * loss_compact + 0.25 * loss_td
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                col.update_jepa_target(momentum=0.985)
                last_pred_loss = float(st["pred_loss"].item())
                last_emb_std = float(st["emb_std"].item())
                with torch.no_grad():
                    batch_acc_sum += float((out["logits"].argmax(dim=-1) == labels_gpu).float().mean().item())

            self.col_ages[active_idx] += 1
            step_acc = batch_acc_sum / inner_steps
            self.col_ema_acc[active_idx] = 0.70 * self.col_ema_acc[active_idx] + 0.30 * step_acc
            if (not self.col_competent[active_idx]) and self.col_ages[active_idx] >= self.min_dev_age and self.col_ema_acc[active_idx] >= self.competence_thresh:
                self.col_competent[active_idx] = True

            # 仅在未触发写保护的正常学习期记录近期干净体验并刷新流形标尺
            buf = self._recent_buf.setdefault(active_idx, [])
            buf.append(({k: v.detach().cpu() for k, v in labeled_gpu.items()}, labels_gpu.detach().cpu()))
            if len(buf) > 6:
                buf.pop(0)
            self._soft_calibrate_active(active_idx)

        # 5. 连续自然赫布代谢与液态突触微修剪
        edge_density, avg_syn = self._natural_metabolism_step(labeled_gpu, active_idx)

        return {
            "surprise": round(cur_surprise, 4),
            "surprise_pool": round(self.surprise_pool, 4),
            "write_protected": int(write_protected),
            "grew_now": grew_now,
            "num_columns": len(self.columns),
            "edge_density": edge_density,
            "avg_synapse_alive": avg_syn,
            "pred_loss": round(last_pred_loss, 4),
            "emb_std": round(last_emb_std, 4),
        }

    @torch.no_grad()
    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self.eval()
        K = len(self.columns)
        col_outputs = [col(raw_batch, use_sensor_gating=True) for col in self.columns]
        novelties = torch.stack([o["novelty_energy"] for o in col_outputs], dim=1)
        B = novelties.shape[0]
        device = novelties.device

        adj = self.adj_weights.to(device)
        adj_norm = adj / adj.sum(dim=1, keepdim=True).clamp_min(1e-6)
        routed_novelty = novelties @ adj_norm.T

        col_vote_weights = F.softmax(-2.2 * routed_novelty, dim=-1)
        col_probs = torch.zeros(B, K, self.num_total_classes, device=device)
        for k, (col, out) in enumerate(zip(self.columns, col_outputs)):
            logits_k = out["logits"].clone()
            if col.known_class_mask.any():
                logits_k[:, ~col.known_class_mask] = -1e4
            col_probs[:, k, :] = F.softmax(logits_k, dim=-1)

        final_probs = (col_probs * col_vote_weights.unsqueeze(-1)).sum(dim=1)
        return {"probs": final_probs, "preds": final_probs.argmax(dim=-1)}


# ============================================================
# 连续 200 步长周期自然演化实验（物理 + 视觉双世界）
# ============================================================

def run_continuous_world(
    tag: str,
    world_title: str,
    eras: List[List[int]],
    era_boundaries: List[int],
    total_steps: int,
    gen_fn: Callable,
    adapter_factory_mycelia: Callable[[], nn.Module],
    adapter_factory_base: Callable[[], nn.Module],
    num_total_classes: int,
    device: torch.device,
    fault_arg_name: str,
    fault_val: float,
    seed: int = 42,
) -> Dict:
    print(f"\n================ [{world_title}] 连续 {total_steps} 步自然无干预演化 (v0.4) ================")
    set_seed(seed)

    # 更大规模连续数据池（每纪元 2400 无标注 + 600 在线体验 = 单世界 9,000 条样本流！）
    era_unlabeled, era_labeled, era_tests = [], [], []
    for ei, cls_list in enumerate(eras):
        era_unlabeled.append(gen_fn(cls_list, 2400, seed=seed * 100 + ei * 10 + 1))
        era_labeled.append(gen_fn(cls_list, 600, seed=seed * 100 + ei * 10 + 2))
        era_tests.append(gen_fn(cls_list, 240, seed=8000 + ei * 10 + 1))

    all_classes = [c for e in eras for c in e]
    test_all_fault = gen_fn(all_classes, 480, seed=8999, **{fault_arg_name: fault_val})

    set_seed(seed)
    mycelia = AutonomousMycelia(
        adapter_factory=adapter_factory_mycelia,
        d_model=72,
        num_total_classes=num_total_classes,
        device=device,
        surprise_base=1.15,
        mitosis_overflow=0.55,
        min_dev_age=14,
        competence_thresh=0.80,
        mitosis_cooldown=14,
        max_columns=6,
    ).to(device)

    set_seed(seed)
    fixed_tf = FixedTransformerBaseline(adapter_factory_base(), d_model=96, num_classes=num_total_classes).to(device)
    opt_tf = torch.optim.AdamW(fixed_tf.parameters(), lr=1.5e-3, weight_decay=1e-2)

    set_seed(seed)
    fixed_jepa = FixedJEPABaseline(adapter_factory_base(), d_model=96, num_classes=num_total_classes).to(device)
    opt_jepa = torch.optim.AdamW([p for p in fixed_jepa.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-2)

    rng = np.random.default_rng(seed + 7)
    rows: List[Dict] = []

    for step in range(1, total_steps + 1):
        cur_era = 0 if step <= era_boundaries[0] else (1 if step <= era_boundaries[1] else 2)

        u_ds = era_unlabeled[cur_era]
        l_ds = era_labeled[cur_era]
        u_idx = torch.from_numpy(rng.choice(len(u_ds["labels"]), size=64, replace=False)).long()
        l_idx = torch.from_numpy(rng.choice(len(l_ds["labels"]), size=48, replace=False)).long()

        u_gpu = _strip_meta(u_ds, u_idx, device)
        l_gpu = _strip_meta(l_ds, l_idx, device)
        y_gpu = l_ds["labels"][l_idx].to(device)

        m_stat = mycelia.live_one_step(step, u_gpu, l_gpu, y_gpu, inner_steps=5)

        fixed_tf.train()
        for _ in range(5):
            opt_tf.zero_grad(set_to_none=True)
            loss_tf = F.cross_entropy(fixed_tf(l_gpu)["logits"], y_gpu, label_smoothing=0.04)
            loss_tf.backward()
            torch.nn.utils.clip_grad_norm_(fixed_tf.parameters(), 1.0)
            opt_tf.step()

        fixed_jepa.train()
        for _ in range(5):
            opt_jepa.zero_grad(set_to_none=True)
            j_st = fixed_jepa.jepa_loss(u_gpu)
            loss_j = 0.35 * j_st["loss"] + F.cross_entropy(fixed_jepa(l_gpu)["logits"], y_gpu, label_smoothing=0.04)
            loss_j.backward()
            torch.nn.utils.clip_grad_norm_([p for p in fixed_jepa.parameters() if p.requires_grad], 1.0)
            opt_jepa.step()
            fixed_jepa.update_target(momentum=0.985)

        m_e1 = _eval_acc(mycelia, era_tests[0], device)
        m_e2 = _eval_acc(mycelia, era_tests[1], device)
        m_e3 = _eval_acc(mycelia, era_tests[2], device)
        seen_m = [m_e1] if cur_era == 0 else ([m_e1, m_e2] if cur_era == 1 else [m_e1, m_e2, m_e3])
        m_seen_avg = round(float(np.mean(seen_m)), 2)

        tf_e1 = _eval_acc(fixed_tf, era_tests[0], device)
        tf_e2 = _eval_acc(fixed_tf, era_tests[1], device)
        tf_e3 = _eval_acc(fixed_tf, era_tests[2], device)
        seen_tf = [tf_e1] if cur_era == 0 else ([tf_e1, tf_e2] if cur_era == 1 else [tf_e1, tf_e2, tf_e3])
        tf_seen_avg = round(float(np.mean(seen_tf)), 2)

        jp_e1 = _eval_acc(fixed_jepa, era_tests[0], device)
        jp_e2 = _eval_acc(fixed_jepa, era_tests[1], device)
        jp_e3 = _eval_acc(fixed_jepa, era_tests[2], device)
        seen_jp = [jp_e1] if cur_era == 0 else ([jp_e1, jp_e2] if cur_era == 1 else [jp_e1, jp_e2, jp_e3])
        jp_seen_avg = round(float(np.mean(seen_jp)), 2)

        m_fault = _eval_acc(mycelia, test_all_fault, device)
        tf_fault = _eval_acc(fixed_tf, test_all_fault, device)
        jp_fault = _eval_acc(fixed_jepa, test_all_fault, device)

        row = {
            "Step": step,
            "Era": cur_era + 1,
            "Mycelia_Seen_Avg": m_seen_avg,
            "FixedTF_Seen_Avg": tf_seen_avg,
            "FixedJEPA_Seen_Avg": jp_seen_avg,
            "Mycelia_Era1": m_e1,
            "Mycelia_Era2": m_e2,
            "Mycelia_Era3": m_e3,
            "FixedTF_Era1": tf_e1,
            "FixedJEPA_Era1": jp_e1,
            "Mycelia_Fault": m_fault,
            "FixedTF_Fault": tf_fault,
            "FixedJEPA_Fault": jp_fault,
            "Global_Surprise": m_stat["surprise"],
            "Surprise_Pool": m_stat["surprise_pool"],
            "Write_Protected": m_stat["write_protected"],
            "Num_Columns": m_stat["num_columns"],
            "Edge_Density_Pct": round(m_stat["edge_density"] * 100.0, 2),
            "Liquid_Synapse_Pct": round(m_stat["avg_synapse_alive"] * 100.0, 2),
            "Emb_Std": m_stat["emb_std"],
        }
        rows.append(row)

        if step in (1, 20, 45, 66, 67, 72, 100, 133, 134, 140, 170, total_steps) or m_stat["grew_now"]:
            print(
                f"  Step {step:3d} (Era {cur_era+1}) | S={m_stat['surprise']:5.2f}σ (Pool={m_stat['surprise_pool']:.2f} WP={m_stat['write_protected']}) "
                f"| Cols={m_stat['num_columns']} Edge={row['Edge_Density_Pct']:5.1f}% Syn={row['Liquid_Synapse_Pct']:5.1f}% "
                f"| Mycelia(E1/E2/E3/Avg)={m_e1:5.1f}/{m_e2:5.1f}/{m_e3:5.1f}/{m_seen_avg:5.1f}% "
                f"| TF={tf_seen_avg:5.1f}% | JEPA={jp_seen_avg:5.1f}%"
            )

    csv_path = OUT_DIR / f"autonomous_{tag}_{total_steps}steps.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"  -> {total_steps} 步高密度演化数据表已导出: {csv_path}")
    return {
        "tag": tag,
        "world_title": world_title,
        "total_steps": total_steps,
        "era_boundaries": era_boundaries,
        "csv_path": str(csv_path),
        "mitosis_events": mycelia.mitosis_events,
        "final_row": rows[-1],
        "final_params": {
            "fixed_transformer": count_total_params(fixed_tf),
            "fixed_jepa": count_total_params(fixed_jepa),
            "mycelia_final": count_total_params(mycelia),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Mycelia v0.4 200 步长周期自然无干预演化 | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===")

    phy_summary = run_continuous_world(
        tag="physics",
        world_title="多物理场6测点连续监测（3纪元 × 200步）",
        eras=[[0, 1], [2, 3], [4, 5]],
        era_boundaries=[66, 133],
        total_steps=200,
        gen_fn=generate_physics_dataset,
        adapter_factory_mycelia=lambda: PhysicsSensorAdapter(d_model=72),
        adapter_factory_base=lambda: PhysicsSensorAdapter(d_model=96),
        num_total_classes=len(PHYSICS_CLASSES),
        device=device,
        fault_arg_name="fault_prob",
        fault_val=0.85,
        seed=42,
    )

    vis_summary = run_continuous_world(
        tag="visual",
        world_title="2D视觉空间探索（3纪元 × 200步）",
        eras=[[0, 1], [2, 3, 4], [5, 6, 7]],
        era_boundaries=[66, 133],
        total_steps=200,
        gen_fn=generate_visual_dataset,
        adapter_factory_mycelia=lambda: VisualSensorAdapter(d_model=72),
        adapter_factory_base=lambda: VisualSensorAdapter(d_model=96),
        num_total_classes=len(VISUAL_CLASSES),
        device=device,
        fault_arg_name="occlusion_prob",
        fault_val=0.80,
        seed=42,
    )

    summary = {
        "version": "v0.4",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "physics": phy_summary,
        "visual": vis_summary,
    }
    out_json = OUT_DIR / "autonomous_v04_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Mycelia v0.4 全部 200 步长周期演化完成！耗时 {summary['runtime_sec']:.1f} 秒 ===")


if __name__ == "__main__":
    main()
