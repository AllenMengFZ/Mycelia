"""
Mycelia-Lite v0.5 — 共享冻结初级感官底座 + 超轻量化自生长菌丝微柱架构

核心减重突破（兑现“更小规模、更低成本、更高抗遗忘与自愈能力”）：
1. 共享初级感官皮层 (SharedSensorStem):
   模拟人脑共享初级感觉通路（丘脑/V1）——仅在第 1 根种子柱初期发育期学习，
   种子柱发育成熟后立即冻结为全局共享只读通路！后续每长出 1 根新菌丝微柱都不再复制底座！
2. 极轻量化菌丝微柱 (LiteMycelialColumn):
   - d_model = 48, CfC liquid backbone = 56, 1 层几何参考系融合, 16 维紧致瓶颈 + Tied 全协方差马氏能量；
   - 单根微柱仅 ~48K 参数（比 v0.4 暴瘦 >75%！）；
   - 自发分裂长到 3 根完整菌丝柱后，全系统总参数量仅 ~155K（甚至小于静态 FixedTransformer 的 ~235K，比 FixedJEPA 的 ~625K 小 4 倍！）。
3. 完整继承 v0.4 极简生物自然律（零 Stage ID / 零 Task ID / 零旧数据回放）：
   - 能力驱动成熟 + 困惑写保护 (Surprise Write-Gate) + 持续蓄水池溢出分裂 + 连续赫布代谢 + CfC 液态突触自然修剪！
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cmp_protocol import CorticalPacket, compute_universal_reference_frame
from organs import CfCLiquidOrgan, JEPAEnergyOrgan


class LiteMycelialColumn(nn.Module):
    """
    超轻量化菌丝微柱（单柱仅 ~48K 参数！），接收共享初级感官底座输出的 CorticalPacket。
    """

    def __init__(
        self,
        d_stem: int = 32,
        d_model: int = 48,
        num_total_classes: int = 6,
        col_id: int = 0,
        born_stage: int = 1,
    ):
        super().__init__()
        self.col_id = col_id
        self.born_stage = born_stage
        self.d_model = d_model
        self.ood_dim = 16
        self.num_total_classes = num_total_classes

        # 极轻量专属微投影适配器（仅 ~1.6K 参数，把共享感官特征投影到本柱专属坐标空间）
        self.micro_adapter = nn.Sequential(
            nn.Linear(d_stem, d_model),
            nn.LayerNorm(d_model),
        )
        self.step_geo_proj = nn.Sequential(
            nn.Linear(9, 24),
            nn.GELU(),
            nn.Linear(24, d_model),
        )

        # 移植器官 1: MIT ncps 闭式连续时间液态单元（轻量化 backbone=56）
        self.liquid_organ = CfCLiquidOrgan(input_size=d_model, hidden_size=d_model, backbone_units=56)
        # 移植器官 2: Meta eb_jepa 单次并行跨传感器能量与 Epps-Pulley BCS 防塌缩器官
        self.jepa_organ = JEPAEnergyOrgan(d_model=d_model, nhead=4, geo_dim=5)

        # 单层旋转不变几何参考系跨传感器融合（兼顾轻量化与高保真空间拓扑推理）
        self.fuse_norm1 = nn.LayerNorm(d_model)
        self.fuse_q = nn.Linear(d_model, d_model)
        self.fuse_k = nn.Linear(d_model, d_model)
        self.fuse_v = nn.Linear(d_model, d_model)
        self.fuse_geo_bias = nn.Sequential(nn.Linear(5, 8), nn.GELU(), nn.Linear(8, 4))
        self.fuse_proj = nn.Linear(d_model, d_model)
        self.fuse_norm2 = nn.LayerNorm(d_model)
        self.fuse_ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

        # 16 维紧致瓶颈 + 超球面余弦原型头
        self.pool_proj = nn.Sequential(
            nn.Dropout(0.10),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, self.ood_dim),
        )
        self.proto_weights = nn.Parameter(torch.randn(num_total_classes, self.ood_dim) * 0.1)
        self.cos_scale = 14.0
        self.surprise_temp = nn.Parameter(torch.tensor(2.2))

        # 轻量自顶向下预测编码验证头（仅 ~3.6K 参数）
        self.td_predictor = nn.Sequential(
            nn.Linear(self.ood_dim + 5, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 熟悉度与流形标定缓冲区
        self.mature: bool = False
        self.register_buffer("known_class_mask", torch.zeros(num_total_classes, dtype=torch.bool))
        self.register_buffer("class_prototypes", torch.zeros(num_total_classes, self.ood_dim))
        self.register_buffer("class_means_raw", torch.zeros(num_total_classes, self.ood_dim))
        self.register_buffer("precision_mat", torch.eye(self.ood_dim))
        self.register_buffer("jepa_mu", torch.tensor(0.20))
        self.register_buffer("jepa_sigma", torch.tensor(0.08))
        self.register_buffer("mahal_mu", torch.tensor(3.5))
        self.register_buffer("mahal_sigma", torch.tensor(0.8))
        self.register_buffer("proto_mu", torch.tensor(0.15))
        self.register_buffer("proto_sigma", torch.tensor(0.08))

    def encode_sensors(self, pkt: CorticalPacket) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, T, _ = pkt.obs_features.shape
        step_geo, sensor_geo = compute_universal_reference_frame(pkt.coords, pkt.deltas)
        x = self.micro_adapter(pkt.obs_features) + self.step_geo_proj(step_geo)
        seq = x.reshape(B * S, T, self.d_model)
        dt_seq = pkt.dt.reshape(B * S, T, 1)
        sensor_states = self.liquid_organ(seq, dt_seq).view(B, S, self.d_model) + x.mean(dim=2)
        return sensor_states, sensor_geo

    def jepa_self_supervised_step(self, pkt: CorticalPacket) -> Dict[str, torch.Tensor]:
        sensor_states, sensor_geo = self.encode_sensors(pkt)
        return self.jepa_organ.compute_loss(sensor_states, sensor_geo)

    @torch.no_grad()
    def update_jepa_target(self, momentum: float = 0.985) -> None:
        self.jepa_organ.update_target(momentum=momentum)

    def forward(self, pkt: CorticalPacket, use_sensor_gating: bool = True) -> Dict[str, torch.Tensor]:
        sensor_states, sensor_geo = self.encode_sensors(pkt)
        z_online, _, sensor_energy = self.jepa_organ.predict_sensors(sensor_states, sensor_geo)

        if use_sensor_gating:
            e_det = sensor_energy.detach()
            e_mean = e_det.mean(dim=1, keepdim=True)
            e_std = e_det.std(dim=1, keepdim=True).clamp_min(0.03)
            e_z = F.relu((e_det - e_mean) / e_std - 0.35)
            temp = F.softplus(self.surprise_temp).clamp(1.2, 5.0)
            sensor_weights = F.softmax(-temp * e_z, dim=-1)
        else:
            B, S = sensor_energy.shape
            sensor_weights = torch.full((B, S), 1.0 / S, device=sensor_energy.device)

        # 单层几何参考系融合 + 坏探头门控屏蔽
        B, S, D = z_online.shape
        H, hd = 4, D // 4
        h_in = self.fuse_norm1(z_online)
        q = self.fuse_q(h_in).view(B, S, H, hd).transpose(1, 2)
        k = self.fuse_k(h_in).view(B, S, H, hd).transpose(1, 2)
        v = self.fuse_v(h_in).view(B, S, H, hd).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        attn = attn + self.fuse_geo_bias(sensor_geo).permute(0, 3, 1, 2)
        if use_sensor_gating:
            attn = attn + torch.log(sensor_weights.clamp_min(1e-4)).view(B, 1, 1, S)
        attn = F.softmax(attn, dim=-1)
        z_fused = z_online + self.fuse_proj((attn @ v).transpose(1, 2).contiguous().view(B, S, D))
        z_fused = z_fused + self.fuse_ffn(self.fuse_norm2(z_fused))

        h_world = (z_fused * sensor_weights.unsqueeze(-1)).sum(dim=1)
        emb = self.pool_proj(h_world)
        emb_norm = F.normalize(emb, dim=-1)
        w_norm = F.normalize(self.proto_weights, dim=-1)
        logits = self.cos_scale * (emb_norm @ w_norm.T)

        k_clean = max(2, int(math.ceil(S * 0.6)))
        clean_e, _ = torch.topk(sensor_energy, k=k_clean, dim=-1, largest=False)
        sample_jepa_energy = clean_e.mean(dim=-1)

        if self.known_class_mask.any():
            known_idx = self.known_class_mask
            c_means = self.class_means_raw[known_idx]
            diff = emb.unsqueeze(1) - c_means.unsqueeze(0)
            quad = (torch.matmul(diff, self.precision_mat) * diff).sum(dim=-1).clamp_min(1e-6)
            mahal_dist = torch.sqrt(quad).min(dim=-1).values
            active_protos = F.normalize(self.class_prototypes[known_idx], dim=-1)
            proto_dist = 1.0 - (emb_norm @ active_protos.T).max(dim=-1).values
        else:
            mahal_dist = torch.ones_like(sample_jepa_energy)
            proto_dist = torch.ones_like(sample_jepa_energy)

        z_jepa = F.relu((sample_jepa_energy - self.jepa_mu) / self.jepa_sigma.clamp_min(0.025))
        z_mahal = (mahal_dist - self.mahal_mu) / self.mahal_sigma.clamp_min(0.22)
        z_proto = (proto_dist - self.proto_mu) / self.proto_sigma.clamp_min(0.012)
        novelty_energy = 0.15 * z_jepa + 0.50 * z_mahal + 0.35 * z_proto

        return {
            "logits": logits,
            "emb": emb,
            "emb_norm": emb_norm,
            "sensor_states": sensor_states,
            "sensor_geo": sensor_geo,
            "sensor_energy": sensor_energy,
            "sensor_weights": sensor_weights,
            "sample_jepa_energy": sample_jepa_energy,
            "mahal_dist": mahal_dist,
            "proto_dist": proto_dist,
            "novelty_energy": novelty_energy,
        }


class MyceliaLiteBrain(nn.Module):
    """
    Mycelia-Lite v0.5 超轻量化通识自生长大脑：
    - 1 份共享初级感官底座 `shared_stem`（种子柱发育成熟后即冻结为通用感官中继站，零漂移、零重复参数！）
    - 动态生长的极轻量化 `LiteMycelialColumn` 微柱池（出生仅 1 柱 ~52K，长到 3 柱也仅 ~155K！）
    - 完整保留 5 条自然无干预生物律（能力成熟 + 困惑写保护 + 蓄水池溢出分裂 + 连续赫布与液态突触代谢）。
    """

    def __init__(
        self,
        shared_stem: nn.Module,
        d_stem: int = 32,
        d_model: int = 48,
        num_total_classes: int = 6,
        device: torch.device = torch.device("cuda"),
        surprise_base: float = 1.15,
        mitosis_overflow: float = 1.35,
        min_dev_age: int = 14,
        competence_thresh: float = 0.80,
        mitosis_cooldown: int = 14,
        max_columns: int = 8,
    ):
        super().__init__()
        self.shared_stem = shared_stem.to(device)
        self.stem_frozen: bool = False
        self.d_stem = d_stem
        self.d_model = d_model
        self.num_total_classes = num_total_classes
        self.device_ref = device

        self.surprise_base = surprise_base
        self.mitosis_overflow = mitosis_overflow
        self.min_dev_age = min_dev_age
        self.competence_thresh = competence_thresh
        self.mitosis_cooldown = mitosis_cooldown
        self.max_columns = max_columns

        seed_col = LiteMycelialColumn(d_stem=d_stem, d_model=d_model, num_total_classes=num_total_classes, col_id=0, born_stage=1).to(device)
        self.columns = nn.ModuleList([seed_col])
        self.col_ages: List[int] = [0]
        self.col_ema_acc: List[float] = [0.0]
        self.col_competent: List[bool] = [False]

        # 第 1 根种子柱联合发育共享初级感官底座
        self.col_optimizers: List[torch.optim.Optimizer] = [
            torch.optim.AdamW(list(self.shared_stem.parameters()) + list(seed_col.parameters()), lr=2.4e-3, weight_decay=1e-2)
        ]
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

    def _encode_packet(self, raw_batch: Dict[str, torch.Tensor]) -> CorticalPacket:
        if self.stem_frozen:
            with torch.no_grad():
                return self.shared_stem(raw_batch)
        return self.shared_stem(raw_batch)

    @torch.no_grad()
    def _measure_stream_surprise(
        self,
        batch_gpu: Dict[str, torch.Tensor],
        labels_gpu: Optional[torch.Tensor] = None,
    ) -> float:
        calibrated = [i for i, c in enumerate(self.columns) if c.known_class_mask.any()]
        if not calibrated:
            return 0.0
        self.shared_stem.eval()
        pkt = self.shared_stem(batch_gpu)
        means = []
        best_pre_acc = 0.0
        for idx in calibrated:
            col = self.columns[idx]
            col.eval()
            out = col(pkt, use_sensor_gating=True)
            means.append(float(out["novelty_energy"].mean().item()))
            if labels_gpu is not None:
                # Biological dopaminergic Reward Prediction Error (RPE): check pre-update prediction accuracy
                # across ALL existing columns (100% Task-ID-Free, Boundary-Free, Replay-Free!)
                logits_k = out["logits"].clone()
                logits_k[:, ~col.known_class_mask] = -1e4
                acc_k = float((logits_k.argmax(dim=-1) == labels_gpu).float().mean().item())
                if acc_k > best_pre_acc:
                    best_pre_acc = acc_k

        sensory_s = min(means)
        if labels_gpu is not None:
            active_idx = self._active_col_idx()
            ref_mastery = max(self.col_ema_acc[active_idx], 0.80)
            rpe_gap = max(0.0, (ref_mastery - best_pre_acc) - 0.38)
            rpe_s = 4.2 * rpe_gap
            return max(sensory_s, rpe_s)
        return sensory_s

    @torch.no_grad()
    def _soft_calibrate_active(self, col_idx: int) -> None:
        buf = self._recent_buf.get(col_idx, [])
        if not buf:
            return
        self.shared_stem.eval()
        col = self.columns[col_idx]
        col.eval()

        keys = buf[0][0].keys()
        cat_inp = {k: torch.cat([b[0][k] for b in buf], dim=0).to(self.device_ref) for k in keys}
        cat_y = torch.cat([b[1] for b in buf], dim=0).to(self.device_ref)

        pkt = self.shared_stem(cat_inp)
        out = col(pkt, use_sensor_gating=True)
        emb_l, emb_norm, jepa_e = out["emb"], out["emb_norm"], out["sample_jepa_energy"]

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
        avg_v = torch.diag(cov).mean().clamp_min(0.05)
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
        mm, ms = _med_mad(mahal, 0.22)
        pm, ps = _med_mad(pdist, 0.012)
        col.jepa_mu.copy_(jm); col.jepa_sigma.copy_(js)
        col.mahal_mu.copy_(mm); col.mahal_sigma.copy_(ms)
        col.proto_mu.copy_(pm); col.proto_sigma.copy_(ps)

    def _spontaneous_mitosis(self, step: int, trigger_s: float) -> int:
        # 首次自发分裂时锁定共享初级感官皮层，确保所有老柱感官输入永远零漂移且新柱零重复底座！
        if not self.stem_frozen:
            for p in self.shared_stem.parameters():
                p.requires_grad_(False)
            self.stem_frozen = True

        parent_idx = self._active_col_idx()
        parent_col = self.columns[parent_idx]
        self._soft_calibrate_active(parent_idx)
        for p in parent_col.parameters():
            p.requires_grad_(False)
        parent_col.mature = True
        self._recent_buf.pop(parent_idx, None)

        new_id = len(self.columns)
        new_col = LiteMycelialColumn(
            d_stem=self.d_stem,
            d_model=self.d_model,
            num_total_classes=self.num_total_classes,
            col_id=new_id,
            born_stage=new_id + 1,
        ).to(self.device_ref)
        self.columns.append(new_col)
        self.col_ages.append(0)
        self.col_ema_acc.append(0.0)
        self.col_competent.append(False)
        self.col_optimizers.append(torch.optim.AdamW(new_col.parameters(), lr=2.4e-3, weight_decay=1e-2))
        self._recent_buf[new_id] = []

        old_k, new_k = new_id, new_id + 1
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
            "total_params": sum(p.numel() for p in self.parameters()),
        })
        print(
            f"    [Step {step:3d} 轻量分裂!] 持续困惑溢出 (E={trigger_s:.2f}σ) -> 锁定共享感官底座 & 封存母柱{parent_idx}，"
            f"长出极轻微柱 {new_id} (总柱数={new_k}, 全脑仅 {sum(p.numel() for p in self.parameters()):,} 参数!)"
        )
        return new_id

    @torch.no_grad()
    def _natural_metabolism_step(self, batch_gpu: Dict[str, torch.Tensor], active_idx: int) -> Tuple[float, float]:
        K = len(self.columns)
        self.shared_stem.eval()
        pkt = self.shared_stem(batch_gpu)
        if K > 1:
            acts = []
            for col in self.columns:
                col.eval()
                a = torch.sigmoid(-1.30 * col(pkt, use_sensor_gating=True)["novelty_energy"] + 0.50)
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

        col = self.columns[active_idx]
        if self.col_ages[active_idx] >= 8 and self.col_ages[active_idx] % 2 == 0:
            cur_alive = float(col.liquid_organ.synapse_mask.mean().item())
            if cur_alive > 0.58:
                mag = (col.liquid_organ.ff1.weight.abs() + col.liquid_organ.ff2.weight.abs()) * col.liquid_organ.synapse_mask
                alive_vals = mag[col.liquid_organ.synapse_mask > 0.5]
                if alive_vals.numel() > 10:
                    natural_thresh = float(alive_vals.mean().item()) * 0.25
                    new_mask = ((mag >= natural_thresh) & (col.liquid_organ.synapse_mask > 0.5)).float()
                    if float(new_mask.mean().item()) >= 0.48:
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

        cur_surprise = self._measure_stream_surprise(labeled_gpu, labels_gpu=labels_gpu)
        is_competent = self.col_competent[active_idx]
        write_protected = False
        if is_competent:
            excess = max(0.0, cur_surprise - self.surprise_base)
            # True Leaky Integrate-and-Fire (LIF) accumulator: avoids EMA deadlock zone on sustained moderate surprise,
            # while single-step noise spikes decay harmlessly without false mitosis!
            self.surprise_pool = 0.75 * self.surprise_pool + excess
            if cur_surprise > self.surprise_base:
                write_protected = True
        else:
            self.surprise_pool = 0.75 * self.surprise_pool

        grew_now = 0
        if (
            is_competent
            and self.surprise_pool >= self.mitosis_overflow
            and self.steps_since_mitosis >= self.mitosis_cooldown
            and len(self.columns) < self.max_columns
        ):
            active_idx = self._spontaneous_mitosis(step=step, trigger_s=cur_surprise)
            grew_now = 1
            write_protected = False

        col = self.columns[active_idx]
        opt = self.col_optimizers[active_idx]
        last_pred_loss, last_emb_std = 0.0, 0.0

        if not write_protected:
            if not self.stem_frozen:
                self.shared_stem.train()
            else:
                self.shared_stem.eval()
            col.train()
            trainable = [p for p in col.parameters() if p.requires_grad]
            if not self.stem_frozen:
                trainable = [p for p in self.shared_stem.parameters() if p.requires_grad] + trainable

            batch_acc_sum = 0.0
            for _ in range(inner_steps):
                opt.zero_grad(set_to_none=True)
                pkt_u = self._encode_packet(unlabeled_gpu)
                st = col.jepa_self_supervised_step(pkt_u)

                pkt_l = self._encode_packet(labeled_gpu)
                use_gate = self.col_ages[active_idx] >= 8
                out = col(pkt_l, use_sensor_gating=use_gate)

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
            if (not self.col_competent[active_idx]) and self.col_ages[active_idx] >= self.min_dev_age and (
                self.col_ema_acc[active_idx] >= self.competence_thresh or self.col_ages[active_idx] >= self.min_dev_age * 2
            ):
                self.col_competent[active_idx] = True

            buf = self._recent_buf.setdefault(active_idx, [])
            buf.append(({k: v.detach().cpu() for k, v in labeled_gpu.items()}, labels_gpu.detach().cpu()))
            if len(buf) > 8:
                buf.pop(0)
            self._soft_calibrate_active(active_idx)

        edge_density, avg_syn = self._natural_metabolism_step(labeled_gpu, active_idx)
        return {
            "surprise": round(cur_surprise, 4),
            "surprise_pool": round(self.surprise_pool, 4),
            "write_protected": int(write_protected),
            "grew_now": grew_now,
            "num_columns": len(self.columns),
            "total_params": sum(p.numel() for p in self.parameters()),
            "edge_density": edge_density,
            "avg_synapse_alive": avg_syn,
            "pred_loss": round(last_pred_loss, 4),
            "emb_std": round(last_emb_std, 4),
        }

    @torch.no_grad()
    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self.eval()
        pkt = self.shared_stem(raw_batch)
        K = len(self.columns)
        col_outputs = [col(pkt, use_sensor_gating=True) for col in self.columns]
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
        return {"probs": final_probs, "preds": final_probs.argmax(dim=-1), "col_vote_weights": col_vote_weights}
