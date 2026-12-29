"""
Mycelia（智丝）通识自生长大脑内核 + 公平对比基线

架构融合声明（详见 NOTICE.md 与 ANATOMY_AND_TRANSPLANT.md）：
- 统一协议 CMP      <- 移植自 thousandbrainsproject/tbp.monty (MIT)
- 液态时间器官 CfC  <- 移植自 mlech26l/ncps (Apache-2.0)
- 能量预测与 BCS    <- 移植自 facebookresearch/eb_jepa (Apache-2.0)
- 活体生长/赫布修剪 <- Mycelia 原创形态发生引擎 (MorphogenesisEngine)

通识承诺：
  MyceliaBrain 内部不含任何“图像”“像素”“流体”“传感器类型”硬编码。
  任何外部世界只需提供一个轻量 adapter_factory()，将原始观测映射为标准 CorticalPacket，
  同一套大脑内核即可在任意模态上自动完成：
    1. 无标注 JEPA 潜空间自监督学习
    2. 单次并行跨通道 Surprise 屏蔽遮挡/损坏探头
    3. 全局 Surprise 越界自动触发神经发生（生长新皮层柱 + 冻结旧柱防遗忘）
    4. 赫布协同连接重塑与冗余突触自动修剪
    5. 无 Task ID 的真实类增量持续学习推理
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cmp_protocol import CorticalPacket, compute_universal_reference_frame
from organs import CfCLiquidOrgan, EppsPulleyBCSLoss, JEPAEnergyOrgan


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================
# 单根菌丝皮层柱 (Mycelial Column)
# ============================================================

class MycelialColumn(nn.Module):
    """
    Mycelia 的基本活体单元：每根菌丝皮层柱自带
      - 轻量局部感官接口 (adapter: 原始观测 -> CorticalPacket)
      - 形态几何编码器 (step_geo -> D)
      - CfC 闭式连续时间液态动力学器官 (源自 ncps)
      - 单次并行对角掩码 JEPA 能量器官 (源自 eb_jepa)
      - Surprise 门控多传感器汇聚 + 余弦原型/分类读出头
      - 熟悉度能量统计标尺 (jepa_mu/sigma, proto_mu/sigma) 用于无 Task ID 路由与触发新柱生长
    """

    def __init__(
        self,
        adapter: nn.Module,
        d_model: int = 72,
        num_total_classes: int = 8,
        col_id: int = 0,
        born_stage: int = 1,
    ):
        super().__init__()
        self.col_id = col_id
        self.born_stage = born_stage
        self.d_model = d_model
        self.num_total_classes = num_total_classes

        self.adapter = adapter
        self.step_geo_proj = nn.Sequential(
            nn.Linear(9, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        # 移植器官 1: MIT ncps CfC 液态动力学心脏
        self.liquid_organ = CfCLiquidOrgan(input_size=d_model, hidden_size=d_model, backbone_units=84)
        # 移植器官 2: Meta eb_jepa 单次并行能量与防塌缩器官
        self.jepa_organ = JEPAEnergyOrgan(d_model=d_model, nhead=4, geo_dim=5)

        # 跨传感器几何参考系融合（2层轻量几何偏置注意力，将局部部件按旋转不变拓扑拼成完整表征，同时用 sensor_weights 屏蔽坏通道）
        self.fuse_layers = nn.ModuleList([
            nn.ModuleDict({
                "q": nn.Linear(d_model, d_model),
                "k": nn.Linear(d_model, d_model),
                "v": nn.Linear(d_model, d_model),
                "geo_bias": nn.Sequential(nn.Linear(5, 12), nn.GELU(), nn.Linear(12, 4)),
                "proj": nn.Linear(d_model, d_model),
                "norm1": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model)),
                "norm2": nn.LayerNorm(d_model),
            })
            for _ in range(2)
        ])

        # 多传感器融合投影（低维 24 维紧致瓶颈，避免 120 样本在 72 维上估计协方差严重过拟合！）+ 超球面余弦原型分类头
        self.ood_dim = 24
        self.pool_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_model, self.ood_dim),
        )
        self.proto_weights = nn.Parameter(torch.randn(num_total_classes, self.ood_dim) * 0.1)
        self.cos_scale = 14.0
        self.surprise_temp = nn.Parameter(torch.tensor(2.0))

        # 本柱成熟与记忆标定缓冲区（无梯度，随模型保存）
        self.mature: bool = False
        self.subspace_rank = 6
        self.register_buffer("known_class_mask", torch.zeros(num_total_classes, dtype=torch.bool))
        self.register_buffer("class_prototypes", torch.zeros(num_total_classes, self.ood_dim))
        self.register_buffer("world_mean", torch.zeros(d_model))
        self.register_buffer("world_basis", torch.zeros(d_model, self.subspace_rank))
        self.register_buffer("jepa_mu", torch.tensor(0.25))
        self.register_buffer("jepa_sigma", torch.tensor(0.10))
        self.register_buffer("proto_mu", torch.tensor(0.20))
        self.register_buffer("proto_sigma", torch.tensor(0.10))
        # 低维瓶颈空间 (24 维) 类条件中心 + 共享类内全协方差逆矩阵 (无过拟合 Tied Mahalanobis)
        self.register_buffer("class_means_raw", torch.zeros(num_total_classes, self.ood_dim))
        self.register_buffer("precision_mat", torch.eye(self.ood_dim))
        self.register_buffer("mahal_mu", torch.tensor(4.0))
        self.register_buffer("mahal_sigma", torch.tensor(1.0))
        # 自顶向下预测编码器官 (Top-Down Predictive Coding Verification)
        self.td_predictor = nn.Sequential(
            nn.Linear(self.ood_dim + 5, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.register_buffer("td_mu", torch.tensor(0.30))
        self.register_buffer("td_sigma", torch.tensor(0.08))

    def encode_sensors(self, raw_batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """原始多传感器输入 -> 统一 CMP 协议 -> CfC 液态动力学传感器状态 [B, S, D] 及传感器拓扑 [B, S, S, 5]。"""
        packet: CorticalPacket = self.adapter(raw_batch)
        B, S, T, D = packet.obs_features.shape
        step_geo, sensor_geo = compute_universal_reference_frame(packet.coords, packet.deltas)

        x = packet.obs_features + self.step_geo_proj(step_geo)  # [B, S, T, D]
        seq = x.reshape(B * S, T, D)
        dt_seq = packet.dt.reshape(B * S, T, 1)

        sensor_states = self.liquid_organ(seq, dt_seq).view(B, S, D) + x.mean(dim=2)
        return sensor_states, sensor_geo

    def jepa_self_supervised_step(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        sensor_states, sensor_geo = self.encode_sensors(raw_batch)
        return self.jepa_organ.compute_loss(sensor_states, sensor_geo)

    @torch.no_grad()
    def update_jepa_target(self, momentum: float = 0.992) -> None:
        self.jepa_organ.update_target(momentum=momentum)

    def forward(
        self,
        raw_batch: Dict[str, torch.Tensor],
        use_sensor_gating: bool = True,
    ) -> Dict[str, torch.Tensor]:
        sensor_states, sensor_geo = self.encode_sensors(raw_batch)
        z_online, _, sensor_energy = self.jepa_organ.predict_sensors(sensor_states, sensor_geo)

        # 通道级 Surprise 门控：自动降权被遮挡视野或损坏物理探头！
        if use_sensor_gating:
            e_det = sensor_energy.detach()
            e_mean = e_det.mean(dim=1, keepdim=True)
            e_std = e_det.std(dim=1, keepdim=True).clamp_min(0.03)
            # 只有明显高于样本均值的异常通道才会被强力压制，避免正常干净样本被过度尖锐门控扭曲！
            e_z = F.relu((e_det - e_mean) / e_std - 0.35)
            temp = F.softplus(self.surprise_temp).clamp(1.2, 5.0)
            sensor_weights = F.softmax(-temp * e_z, dim=-1)  # [B, S]
        else:
            B, S = sensor_energy.shape
            sensor_weights = torch.full((B, S), 1.0 / S, device=sensor_energy.device)

        # 2层跨传感器几何参考系融合（将旋转不变 sensor_geo 注入注意力，并用 sensor_weights 屏蔽遮挡/坏探头！）
        B, S, D = z_online.shape
        H = 4
        hd = D // H
        z_fused = z_online
        for blk in self.fuse_layers:
            h_in = blk["norm1"](z_fused)
            q = blk["q"](h_in).view(B, S, H, hd).transpose(1, 2)
            k = blk["k"](h_in).view(B, S, H, hd).transpose(1, 2)
            v = blk["v"](h_in).view(B, S, H, hd).transpose(1, 2)
            attn = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            attn = attn + blk["geo_bias"](sensor_geo).permute(0, 3, 1, 2)
            if use_sensor_gating:
                attn = attn + torch.log(sensor_weights.clamp_min(1e-4)).view(B, 1, 1, S)
            attn = F.softmax(attn, dim=-1)
            out_a = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
            z_fused = z_fused + blk["proj"](out_a)
            z_fused = z_fused + blk["ffn"](blk["norm2"](z_fused))

        # 用惊喜度权重过滤后汇总未压扁的 72 维世界表征 h_world（保留丰富几何流形供 SVD 正交残差 OOD 检测！）
        h_world = (z_fused * sensor_weights.unsqueeze(-1)).sum(dim=1)  # [B, D]
        emb = self.pool_proj(h_world)
        emb_norm = F.normalize(emb, dim=-1)

        # 超球面余弦原型分类头
        w_norm = F.normalize(self.proto_weights, dim=-1)
        cos_all = emb_norm @ w_norm.T  # [B, C]
        logits = self.cos_scale * cos_all

        # 样本整体 JEPA 能量：取可靠性最高的前 60% 传感器均值（避免单个坏探头污染整个样本的领域熟悉度判断！）
        k_clean = max(2, int(math.ceil(S * 0.6)))
        clean_e, _ = torch.topk(sensor_energy, k=k_clean, dim=-1, largest=False)
        sample_jepa_energy = clean_e.mean(dim=-1)  # [B]

        # 计算熟悉度能量：JEPA 跨传感器能量 + 自顶向下预测编码核验误差 (Top-Down Verification) + 类条件马氏距离
        mean_geo = sensor_geo.mean(dim=2)  # [B, S, 5]
        if self.known_class_mask.any():
            known_idx = self.known_class_mask
            # 1) 选出本柱最自信的已知类别假设原型 p_hat
            known_logits = logits.clone()
            known_logits[:, ~known_idx] = -1e4
            best_c = known_logits.argmax(dim=-1)  # [B]
            w_all = F.normalize(self.proto_weights, dim=-1)
            hyp_proto = w_all[best_c].unsqueeze(1).expand(B, S, self.ood_dim)  # [B, S, ood_dim]
            # 自顶向下反推各传感器在当前几何位姿下“按理应看到的特征”
            td_pred = self.td_predictor(torch.cat([hyp_proto, mean_geo], dim=-1))  # [B, S, D]
            # 与传感器真实状态 (detach 防止退化) 核对误差
            td_per_sensor = 0.65 * (1.0 - (F.normalize(td_pred, dim=-1) * F.normalize(sensor_states.detach(), dim=-1)).sum(dim=-1)) \
                            + 0.35 * F.smooth_l1_loss(td_pred, sensor_states.detach(), reduction="none").mean(dim=-1)
            # 取最干净的前 60% 传感器均值（防单通道遮挡/坏探头干扰全局领域判定）
            clean_td, _ = torch.topk(td_per_sensor, k=k_clean, dim=-1, largest=False)
            td_error = clean_td.mean(dim=-1)  # [B]

            # 2) 低维紧致空间 (24 维) 全协方差类条件马氏距离 (Tied Mahalanobis)
            c_means = self.class_means_raw[known_idx]  # [Ck, ood_dim]
            diff = emb.unsqueeze(1) - c_means.unsqueeze(0)  # [B, Ck, ood_dim]
            prec = self.precision_mat  # [ood_dim, ood_dim]
            quad = (torch.matmul(diff, prec) * diff).sum(dim=-1).clamp_min(1e-6)  # [B, Ck]
            mahal_dist = torch.sqrt(quad).min(dim=-1).values  # [B]
            # 3) 超球面原型余弦距离
            active_protos = F.normalize(self.class_prototypes[known_idx], dim=-1)
            proto_dist = 1.0 - (emb_norm @ active_protos.T).max(dim=-1).values
        else:
            td_pred = self.td_predictor(torch.cat([emb_norm.unsqueeze(1).expand(B, S, self.ood_dim), mean_geo], dim=-1))
            td_per_sensor = 0.65 * (1.0 - (F.normalize(td_pred, dim=-1) * F.normalize(sensor_states.detach(), dim=-1)).sum(dim=-1)) \
                            + 0.35 * F.smooth_l1_loss(td_pred, sensor_states.detach(), reduction="none").mean(dim=-1)
            td_error = td_per_sensor.mean(dim=-1)
            mahal_dist = torch.ones_like(sample_jepa_energy)
            proto_dist = torch.ones_like(sample_jepa_energy)

        # JEPA 局部预测偏离（仅惩罚偏高异常）+ 24D全协方差马氏距离 + 超球面原型余弦距离
        z_jepa = F.relu((sample_jepa_energy - self.jepa_mu) / self.jepa_sigma.clamp_min(0.025))
        z_mahal = (mahal_dist - self.mahal_mu) / self.mahal_sigma.clamp_min(0.25)
        z_proto = (proto_dist - self.proto_mu) / self.proto_sigma.clamp_min(0.012)
        novelty_energy = 0.15 * z_jepa + 0.50 * z_mahal + 0.35 * z_proto

        return {
            "logits": logits,
            "emb": emb,
            "emb_norm": emb_norm,
            "h_world": h_world,
            "sensor_states": sensor_states,
            "sensor_geo": sensor_geo,
            "sensor_energy": sensor_energy,
            "sensor_weights": sensor_weights,
            "sample_jepa_energy": sample_jepa_energy,
            "td_error": td_error,
            "proto_dist": proto_dist,
            "mahal_dist": mahal_dist,
            "novelty_energy": novelty_energy,
        }

    @torch.no_grad()
    def calibrate_and_freeze(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        unlabeled_batch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, float]:
        """在所负责的数据流上标定类别原型、SVD 主成分流形子空间与正常能量分布 (mu, sigma)，并冻结本柱权重防遗忘！"""
        self.eval()
        out = self.forward(labeled_batch, use_sensor_gating=True)
        emb_norm = out["emb_norm"]
        jepa_e = out["sample_jepa_energy"]
        h_world = out["h_world"]

        # 用统计学抗离群中位数 + MAD (Median Absolute Deviation) 标定纯净世界基准，彻底杜绝遮挡噪点稀释标准差！
        def _robust_mu_sigma(t: torch.Tensor, min_std: float) -> Tuple[torch.Tensor, torch.Tensor]:
            med = torch.median(t)
            mad = torch.median((t - med).abs()) * 1.4826
            return med, mad.clamp_min(min_std)

        # 联合标注样本与无标注流计算类内协方差，并用标注+无标注联合的 Median/MAD 标定中心基准
        emb_l = out["emb"]
        unique_cls = labels.unique()
        self.known_class_mask.zero_()
        for c in unique_cls:
            ci = int(c.item())
            mask_c = labels == ci
            self.class_prototypes[ci].copy_(F.normalize(emb_norm[mask_c].mean(dim=0), dim=-1))
            self.class_means_raw[ci].copy_(emb_l[mask_c].mean(dim=0))
            self.known_class_mask[ci] = True

        known_idx = self.known_class_mask
        if unlabeled_batch is not None:
            u_out = self.forward(unlabeled_batch, use_sensor_gating=True)
            u_keep = max(24, int(len(u_out["sample_jepa_energy"]) * 0.75))
            clean_idx = torch.topk(u_out["sample_jepa_energy"], k=u_keep, largest=False).indices
            e_ref = torch.cat([jepa_e, u_out["sample_jepa_energy"][clean_idx]], dim=0)
            emb_ref = torch.cat([emb_l, u_out["emb"][clean_idx]], dim=0)
            td_ref = torch.cat([out["td_error"], u_out["td_error"][clean_idx]], dim=0)
            u_logits = u_out["logits"][clean_idx].clone()
            u_logits[:, ~known_idx] = -1e4
            u_pseudo = u_logits.argmax(dim=-1)
            all_emb = torch.cat([emb_l, u_out["emb"][clean_idx]], dim=0)
            all_y = torch.cat([labels, u_pseudo], dim=0)
        else:
            e_ref, emb_ref, td_ref = jepa_e, emb_l, out["td_error"]
            all_emb, all_y = emb_l, labels

        centered_parts = []
        for c in unique_cls:
            ci = int(c.item())
            m_c = all_y == ci
            if m_c.sum() > 1:
                mu_c = all_emb[m_c].mean(dim=0)
                self.class_means_raw[ci].copy_(mu_c)
                centered_parts.append(all_emb[m_c] - mu_c.unsqueeze(0))

        H_c = torch.cat(centered_parts, dim=0).float()  # [N, ood_dim]
        cov = (H_c.T @ H_c) / max(1, H_c.shape[0] - 1)
        avg_var = torch.diag(cov).mean().clamp_min(0.05)
        cov_reg = 0.85 * cov + 0.15 * avg_var * torch.eye(self.ood_dim, device=cov.device)
        prec = torch.linalg.pinv(cov_reg)
        self.precision_mat.copy_(prec)

        c_means = self.class_means_raw[known_idx]
        diff = emb_ref.unsqueeze(1) - c_means.unsqueeze(0)
        mahal_ref = torch.sqrt((torch.matmul(diff, prec) * diff).sum(dim=-1).clamp_min(1e-6)).min(dim=-1).values
        active_protos = F.normalize(self.class_prototypes[known_idx], dim=-1)
        proto_ref = 1.0 - (F.normalize(emb_ref, dim=-1) @ active_protos.T).max(dim=-1).values

        j_mu, j_sig = _robust_mu_sigma(e_ref, 0.025)
        t_mu, t_sig = _robust_mu_sigma(td_ref, 0.025)
        m_mu, m_sig = _robust_mu_sigma(mahal_ref, 0.25)
        p_mu, p_sig = _robust_mu_sigma(proto_ref, 0.012)
        self.jepa_mu.copy_(j_mu)
        self.jepa_sigma.copy_(j_sig)
        self.td_mu.copy_(t_mu)
        self.td_sigma.copy_(t_sig)
        self.mahal_mu.copy_(m_mu)
        self.mahal_sigma.copy_(m_sig)
        self.proto_mu.copy_(p_mu)
        self.proto_sigma.copy_(p_sig)

        # 冻结保护旧柱核心参数（防止后续新任务梯度冲刷遗忘）
        for p in self.parameters():
            p.requires_grad_(False)
        self.mature = True

        return {
            "jepa_mu": float(self.jepa_mu.item()),
            "td_mu": float(self.td_mu.item()),
            "mahal_mu": float(self.mahal_mu.item()),
            "known_classes": [int(c.item()) for c in unique_cls],
        }


# ============================================================
# Mycelia（智丝）通识自生长大脑内核
# ============================================================

class MyceliaBrain(nn.Module):
    """
    领域无关的通识自生长千脑框架：
    - 初始仅含极简 init_columns 根菌丝皮层柱；
    - 接收任意世界的数据流时，自动测量全局陌生度 (Global Surprise)；
    - 越过阈值 -> 自动触发 Neurogenesis（长出新菌丝柱 + 冻结老柱保护旧记忆）；
    - 随训练动态执行赫布协同连线增强与弱连接修剪（adj_weights 稀疏演化）；
    - 推理时零 Task ID，靠各柱 JEPA+流形熟悉度能量经稀疏赫布图协同路由共识投票！
    """

    def __init__(
        self,
        adapter_factory: Callable[[], nn.Module],
        d_model: int = 72,
        num_total_classes: int = 8,
        init_columns: int = 2,
        grow_threshold: float = 2.0,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.adapter_factory = adapter_factory
        self.d_model = d_model
        self.num_total_classes = num_total_classes
        self.grow_threshold = grow_threshold
        self.device_ref = device

        self.columns = nn.ModuleList([
            MycelialColumn(
                adapter=adapter_factory(),
                d_model=d_model,
                num_total_classes=num_total_classes,
                col_id=i,
                born_stage=1,
            )
            for i in range(init_columns)
        ])

        # 动态柱间稀疏连接邻接矩阵（非梯度，由赫布法则 + 自动修剪驱动演化！）
        K = init_columns
        adj = torch.full((K, K), 0.50, dtype=torch.float32)
        adj.fill_diagonal_(1.0)
        self.adj_weights: torch.Tensor = adj

        # 完整演化日志（用于绘制活体生长与剪枝拓扑演化图）
        self.evolution_log: List[Dict] = []
        self.topology_snapshots: List[Dict] = []
        self.stage_counter: int = 1
        self.step_counter: int = 0

    def _record_topology_snapshot(self, tag: str) -> None:
        K = len(self.columns)
        adj_np = self.adj_weights.detach().cpu().numpy().copy()
        off_mask = ~np.eye(K, dtype=bool)
        active_edges = int((adj_np[off_mask] > 0.05).sum())
        max_edges = int(off_mask.sum())
        density = active_edges / max(1, max_edges)
        syn_alive = [float(col.liquid_organ.synapse_mask.mean().item()) for col in self.columns]
        self.topology_snapshots.append({
            "tag": tag,
            "step": self.step_counter,
            "num_columns": K,
            "born_stages": [col.born_stage for col in self.columns],
            "mature_flags": [col.mature for col in self.columns],
            "adj_matrix": np.round(adj_np, 3).tolist(),
            "edge_density": round(float(density), 3),
            "active_edges": active_edges,
            "max_edges": max_edges,
            "liquid_synapse_alive_ratio": round(float(np.mean(syn_alive)), 3),
        })

    @torch.no_grad()
    def measure_global_surprise(self, raw_batch: Dict[str, torch.Tensor]) -> Tuple[float, List[float]]:
        """测量输入数据流对当前所有已成熟皮层柱的全局陌生度（最小标准化能量均值）。"""
        mature_cols = [c for c in self.columns if c.mature]
        if not mature_cols:
            return 0.0, [0.0 for _ in self.columns]
        col_novelties = []
        for col in mature_cols:
            col.eval()
            out = col(raw_batch, use_sensor_gating=True)
            col_novelties.append(out["novelty_energy"])  # [B]
        stacked = torch.stack(col_novelties, dim=1)  # [B, K_mature]
        # 消除 Jensen 向下偏置：先求每根柱子对整批数据流的平均陌生度，再取最懂这批流的柱子最小值！
        col_means = stacked.mean(dim=0)  # [K_mature]
        global_s = float(col_means.min().item())
        per_col = [round(float(x.item()), 3) for x in col_means]
        return global_s, per_col

    def grow_columns(self, num_new: int = 2, trigger_surprise: float = 0.0) -> List[int]:
        """
        神经发生（Neurogenesis）：
        当全局 Surprise 越过阈值时自动分裂长出新菌丝皮层柱，并扩展柱间稀疏邻接图！
        """
        self.stage_counter += 1
        old_k = len(self.columns)
        new_ids = []
        for idx in range(num_new):
            new_id = len(self.columns)
            # 从母柱继承通用底层结构尺度，独立初始化新柱以便学习全新规律
            new_col = MycelialColumn(
                adapter=self.adapter_factory(),
                d_model=self.d_model,
                num_total_classes=self.num_total_classes,
                col_id=new_id,
                born_stage=self.stage_counter,
            ).to(self.device_ref)
            self.columns.append(new_col)
            new_ids.append(new_id)

        # 扩展柱间连接矩阵：新柱之间初始强探索连接 (0.55)，新旧柱之间弱试探连接 (0.28) 等待赫布竞争筛选
        new_k = len(self.columns)
        new_adj = torch.full((new_k, new_k), 0.28, dtype=torch.float32)
        new_adj[:old_k, :old_k] = self.adj_weights
        new_adj[old_k:, old_k:] = 0.55
        new_adj.fill_diagonal_(1.0)
        self.adj_weights = new_adj

        self._record_topology_snapshot(f"阶段{self.stage_counter}自动生长后({old_k}→{new_k}柱)")
        print(
            f"  [Mycelia Morphogenesis] 全局 Surprise={trigger_surprise:.2f} > 阈值 {self.grow_threshold:.2f} "
            f"-> 自动触发神经发生！冻结 {old_k} 根旧柱，生长新菌丝柱 {new_ids} (总柱数={new_k})"
        )
        return new_ids

    @torch.no_grad()
    def hebbian_update_and_prune(
        self,
        current_probe_batch: Dict[str, torch.Tensor],
        newly_matured_ids: List[int],
        eta: float = 0.65,
        prune_edge_thresh: float = 0.25,
        liquid_keep_ratio: float = 0.72,
    ) -> Dict[str, float]:
        """
        严格零旧数据回放 (100% Replay-Free) 的增量赫布重塑 + 自动突触修剪：
        仅使用当前阶段的数据流，不触碰任何旧阶段样本！
        - 任意新成熟柱与同团新柱在当前数据流上共同高激活 (Fire Together) -> 连线强化变粗；
        - 新柱与旧冻结柱在当前数据流上一高一低互斥激活 -> 共同活跃度极低 -> 连线衰减并低于阈值被自动剪断；
        - 旧成熟柱内部已巩固的长期突触受保护不被当前新流冲毁。
        同时对新成熟柱内部 CfC 液态突触执行结构化剪枝！
        """
        K = len(self.columns)
        if K <= 1:
            return {"edge_density": 1.0, "liquid_alive": 1.0}

        col_acts = []
        for col in self.columns:
            col.eval()
            out = col(current_probe_batch, use_sensor_gating=True)
            # 熟悉度激活响应 [B], 范围 (0, 1): 熟悉流 (novelty<=0.3) 高激活, 陌生流 (novelty>=1.2) 低激活
            act = torch.sigmoid(-1.35 * out["novelty_energy"] + 0.55)
            col_acts.append(act)
        A = torch.stack(col_acts, dim=1)  # [B, K]

        # 赫布协同激活矩阵：co_act[i, j] = mean_b(act_i * act_j)
        co_act = ((A.T @ A) / max(1, A.shape[0])).cpu()  # [K, K]

        new_set = set(newly_matured_ids)
        updated = self.adj_weights.clone()
        for i in range(K):
            for j in range(K):
                if i == j:
                    updated[i, j] = 1.0
                    continue
                # 仅更新涉及新成熟柱的连接，巩固保护老功能团内部长期突触
                if i in new_set or j in new_set:
                    w_new = (1.0 - eta) * float(updated[i, j].item()) + eta * float(co_act[i, j].item())
                    updated[i, j] = 0.0 if w_new < prune_edge_thresh else min(1.0, w_new)

        updated.fill_diagonal_(1.0)
        self.adj_weights = updated

        # 仅统计液态突触存活率（内部突触修剪已在冻结标定前完成并经巩固微调，避免冻结后断崖掉点！）
        syn_ratios = [float(col.liquid_organ.synapse_mask.mean().item()) for col in self.columns]

        off = ~torch.eye(K, dtype=torch.bool)
        density = float((self.adj_weights[off] > 0.05).float().mean().item())
        return {
            "edge_density": round(density, 3),
            "liquid_alive": round(float(np.mean(syn_ratios)), 3),
        }

    def observe_and_learn_stage(
        self,
        unlabeled_batch: Dict[str, torch.Tensor],
        labeled_batch: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        jepa_epochs: int = 35,
        sup_epochs: int = 55,
        batch_size: int = 64,
        lr: float = 1.6e-3,
        past_probe_batches: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, float]:
        """
        核心在线学习入口（完全不传入 stage_id！完全靠全局 Surprise 自主决定是否生长！）：
        1. 先测全局 Surprise，记录演化曲线；
        2. 若已有成熟柱且全局 Surprise > grow_threshold -> 自动生长新柱；
        3. 对当前活跃（未冻结）菌丝柱执行：
           - Phase A: eb_jepa 无标注潜空间能量自监督（Epps-Pulley BCS 防塌缩）
           - Phase B: 少量/当前阶段监督分类（给不同活跃柱不同随机子采样视角，促进多元专长互补）
        4. 标定活跃柱的正常能量分布并冻结保护旧记忆；
        5. 执行赫布连接重塑与冗余突触自动修剪！
        """
        self.to(self.device_ref)

        # 如果是第一次启动，记录初始拓扑快照
        if len(self.topology_snapshots) == 0:
            self._record_topology_snapshot(f"初始极简骨架({len(self.columns)}柱)")

        # 1. 检测全局陌生度（完全无标签！）
        probe_sub = {k: v[:min(96, len(labels))].to(self.device_ref) for k, v in labeled_batch.items() if isinstance(v, torch.Tensor)}
        global_s, per_col_s = self.measure_global_surprise(probe_sub)
        self.step_counter += 1
        self.evolution_log.append({
            "step": self.step_counter,
            "event": "stage_arrival_probe",
            "global_surprise": round(global_s, 3),
            "num_columns": len(self.columns),
            "edge_density": self.topology_snapshots[-1]["edge_density"],
        })

        # 2. 自动判断是否需要触发神经发生（生长新皮层柱）
        grew = False
        if any(c.mature for c in self.columns) and global_s > self.grow_threshold:
            self.grow_columns(num_new=2, trigger_surprise=global_s)
            grew = True

        active_cols = [c for c in self.columns if not c.mature]
        if not active_cols:
            # 兜底：若都已成熟但未超阈值，仍允许最后两柱微调或直接返回
            active_cols = list(self.columns[-2:])
            for c in active_cols:
                for p in c.parameters():
                    p.requires_grad_(True)

        # 3A. 对活跃菌丝柱运行 eb_jepa 无标注能量自监督预训练
        n_u = int(next(iter(unlabeled_batch.values())).shape[0])
        u_gpu = {k: v.to(self.device_ref) for k, v in unlabeled_batch.items() if isinstance(v, torch.Tensor)}
        l_gpu = {k: v.to(self.device_ref) for k, v in labeled_batch.items() if isinstance(v, torch.Tensor)}
        y_gpu = labels.to(self.device_ref)

        last_emb_std = 0.0
        last_pred_loss = 0.0
        for col_idx, col in enumerate(active_cols):
            col.train()
            params = [p for p in col.parameters() if p.requires_grad]
            opt_u = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
            sched_u = torch.optim.lr_scheduler.CosineAnnealingLR(opt_u, T_max=max(1, jepa_epochs))

            for ep in range(jepa_epochs):
                perm = torch.randperm(n_u, device=self.device_ref)
                for s in range(0, n_u, batch_size):
                    idx = perm[s:s + batch_size]
                    sub_u = {k: v[idx] for k, v in u_gpu.items()}
                    opt_u.zero_grad(set_to_none=True)
                    st = col.jepa_self_supervised_step(sub_u)
                    st["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_u.step()
                    col.update_jepa_target(momentum=0.992)
                    last_emb_std = float(st["emb_std"].item())
                    last_pred_loss = float(st["pred_loss"].item())
                sched_u.step()

            # 3B. 监督阶段：利用自监督学到的潜空间与局部参考系进行高效判别训练
            n_l = len(y_gpu)
            opt_s = torch.optim.AdamW(params, lr=lr * 1.25, weight_decay=1.0e-2)
            sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, sup_epochs))
            for ep in range(sup_epochs):
                use_gate = ep >= (sup_epochs // 2)
                perm = torch.randperm(n_l, device=self.device_ref)
                for s in range(0, n_l, min(batch_size, n_l)):
                    idx = perm[s:s + min(batch_size, n_l)]
                    sub_l = {k: v[idx] for k, v in l_gpu.items()}
                    opt_s.zero_grad(set_to_none=True)
                    out = col(sub_l, use_sensor_gating=use_gate)
                    loss_ce = F.cross_entropy(out["logits"], y_gpu[idx], label_smoothing=0.03)
                    w_pos = F.normalize(col.proto_weights[y_gpu[idx]], dim=-1)
                    loss_compact = (1.0 - (out["emb_norm"] * w_pos).sum(dim=-1)).mean()
                    # 训练自顶向下预测编码验证器：从真实类别原型 + 几何位姿反推各传感器真实特征
                    B_s, S_s, D_s = out["sensor_states"].shape
                    td_in = torch.cat([w_pos.unsqueeze(1).expand(B_s, S_s, col.ood_dim), out["sensor_geo"].mean(dim=2)], dim=-1)
                    td_hat = col.td_predictor(td_in)
                    s_tgt = out["sensor_states"].detach()
                    loss_td = 0.65 * (1.0 - (F.normalize(td_hat, dim=-1) * F.normalize(s_tgt, dim=-1)).sum(dim=-1)).mean() \
                              + 0.35 * F.smooth_l1_loss(td_hat, s_tgt)
                    loss_jepa_anchor = out["sensor_energy"].mean() * 0.20
                    loss = loss_ce + 0.65 * loss_compact + 0.60 * loss_td + loss_jepa_anchor
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_s.step()
                    col.update_jepa_target(momentum=0.995)
                sched_s.step()

            # 3C. 先执行内部 CfC 液态突触结构化修剪，再进行 15 epoch 轻量巩固微调，随后才标定冻结！
            col.liquid_organ.prune_weak_synapses(keep_ratio=0.72)
            opt_c = torch.optim.AdamW(params, lr=lr * 0.4, weight_decay=1.0e-2)
            for _ in range(15):
                perm = torch.randperm(n_l, device=self.device_ref)
                for s in range(0, n_l, min(batch_size, n_l)):
                    idx = perm[s:s + min(batch_size, n_l)]
                    sub_l = {k: v[idx] for k, v in l_gpu.items()}
                    opt_c.zero_grad(set_to_none=True)
                    out = col(sub_l, use_sensor_gating=True)
                    loss_ce = F.cross_entropy(out["logits"], y_gpu[idx], label_smoothing=0.03)
                    w_pos = F.normalize(col.proto_weights[y_gpu[idx]], dim=-1)
                    loss_compact = (1.0 - (out["emb_norm"] * w_pos).sum(dim=-1)).mean()
                    B_s, S_s, D_s = out["sensor_states"].shape
                    td_in = torch.cat([w_pos.unsqueeze(1).expand(B_s, S_s, col.ood_dim), out["sensor_geo"].mean(dim=2)], dim=-1)
                    td_hat = col.td_predictor(td_in)
                    s_tgt = out["sensor_states"].detach()
                    loss_td = 0.65 * (1.0 - (F.normalize(td_hat, dim=-1) * F.normalize(s_tgt, dim=-1)).sum(dim=-1)).mean() \
                              + 0.35 * F.smooth_l1_loss(td_hat, s_tgt)
                    loss = loss_ce + 0.65 * loss_compact + 0.60 * loss_td + out["sensor_energy"].mean() * 0.15
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_c.step()

            # 4. 在巩固完成后的最终权重上标定世界流形子空间与能量基准，并冻结保护本柱核心记忆
            u_cal = {k: v[:min(256, n_u)] for k, v in u_gpu.items()}
            col.calibrate_and_freeze(l_gpu, y_gpu, unlabeled_batch=u_cal)

        # 记录训练成熟后的低 Surprise 状态
        post_s, _ = self.measure_global_surprise(probe_sub)
        self.step_counter += 1

        # 5. 严格 Replay-Free 赫布协同连接重塑与冗余突触自动修剪
        newly_ids = [c.col_id for c in active_cols]
        prune_stats = self.hebbian_update_and_prune(probe_sub, newly_matured_ids=newly_ids)
        self._record_topology_snapshot(f"阶段{self.stage_counter}赫布修剪稳定({len(self.columns)}柱)")

        self.evolution_log.append({
            "step": self.step_counter,
            "event": "stage_converged_and_pruned",
            "global_surprise": round(post_s, 3),
            "num_columns": len(self.columns),
            "edge_density": prune_stats["edge_density"],
            "liquid_alive": prune_stats["liquid_alive"],
        })

        return {
            "pre_surprise": round(global_s, 3),
            "post_surprise": round(post_s, 3),
            "triggered_growth": grew,
            "num_columns": len(self.columns),
            "emb_std": round(last_emb_std, 4),
            "pred_loss": round(last_pred_loss, 4),
            "edge_density": prune_stats["edge_density"],
            "liquid_alive": prune_stats["liquid_alive"],
        }

    @torch.no_grad()
    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        无 Task ID 跨柱共识推理！
        所有存活菌丝柱并行给出各自对样本的 JEPA+流形熟悉度能量，
        通过演化后的稀疏赫布邻接图 adj_weights 传播共识支持度，
        自动将样本路由到最熟悉该领域的菌丝功能团进行投票输出。
        """
        self.eval()
        K = len(self.columns)
        col_outputs = [col(raw_batch, use_sensor_gating=True) for col in self.columns]

        # 收集各柱陌生度能量 [B, K] 与各柱只在自己已知类上的概率分布 [B, K, C]
        novelties = torch.stack([o["novelty_energy"] for o in col_outputs], dim=1)  # [B, K]
        B = novelties.shape[0]
        device = novelties.device

        # 经由稀疏赫布邻接图做一轮柱间协同平滑（同功能团互相印证，已剪断的跨团边不互相干扰！）
        adj = self.adj_weights.to(device)  # [K, K]
        row_sum = adj.sum(dim=1, keepdim=True).clamp_min(1e-6)
        adj_norm = adj / row_sum
        routed_novelty = novelties @ adj_norm.T  # [B, K]

        # 柱级路由权重（能量越低 = 越熟悉该世界 = 投票话语权越大！）
        col_vote_weights = F.softmax(-2.2 * routed_novelty, dim=-1)  # [B, K]

        # 每根柱子在自己负责的类别空间内计算规范化概率分布，防止未知类 logit 噪音污染
        col_probs = torch.zeros(B, K, self.num_total_classes, device=device)
        for k, (col, out) in enumerate(zip(self.columns, col_outputs)):
            logits_k = out["logits"].clone()
            if col.known_class_mask.any():
                logits_k[:, ~col.known_class_mask] = -1e4
            col_probs[:, k, :] = F.softmax(logits_k, dim=-1)

        # 加权跨柱共识概率
        final_probs = (col_probs * col_vote_weights.unsqueeze(-1)).sum(dim=1)  # [B, C]

        # 挑选主导柱的传感器级 Surprise 与门控权重供异常/遮挡透视分析
        dom_col_idx = col_vote_weights.argmax(dim=-1)  # [B]
        all_sensor_e = torch.stack([o["sensor_energy"] for o in col_outputs], dim=1)    # [B, K, S]
        all_sensor_w = torch.stack([o["sensor_weights"] for o in col_outputs], dim=1)   # [B, K, S]
        b_idx = torch.arange(B, device=device)
        dom_sensor_e = all_sensor_e[b_idx, dom_col_idx]  # [B, S]
        dom_sensor_w = all_sensor_w[b_idx, dom_col_idx]  # [B, S]

        return {
            "probs": final_probs,
            "preds": final_probs.argmax(dim=-1),
            "col_novelties": novelties,
            "col_vote_weights": col_vote_weights,
            "dom_sensor_energy": dom_sensor_e,
            "dom_sensor_weights": dom_sensor_w,
        }


# ============================================================
# 两大公平对比基线（固定静态结构，均使用完全相同的 SensorAdapter 与 CMP 输入）
# ============================================================

class FixedTransformerBaseline(nn.Module):
    """基线 1：固定静态结构 Transformer（验证持续学习中的经典灾难性遗忘与对坏探头的脆弱性）。"""

    def __init__(self, adapter: nn.Module, d_model: int = 96, num_classes: int = 8):
        super().__init__()
        self.adapter = adapter
        self.d_model = d_model
        self.pose_proj = nn.Linear(4, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pkt: CorticalPacket = self.adapter(raw_batch)
        B, S, T, D = pkt.obs_features.shape
        raw_pose = torch.cat([pkt.coords, pkt.deltas], dim=-1)
        x = pkt.obs_features + self.pose_proj(raw_pose)
        h = self.norm(self.encoder(x.reshape(B, S * T, D)))
        emb = h.mean(dim=1)
        logits = self.head(emb)
        return {"logits": logits, "probs": F.softmax(logits, dim=-1), "preds": logits.argmax(dim=-1), "emb": emb}


class FixedJEPABaseline(nn.Module):
    """
    基线 2：固定静态结构单体 JEPA + Transformer（使用同款 eb_jepa Epps-Pulley BCS 防塌缩）。
    专门用于验证用户的核心洞见：光把 JEPA 塞进静态固定 Transformer，遇到新任务结构死板，照样会灾难性遗忘！
    """

    def __init__(self, adapter: nn.Module, d_model: int = 96, num_classes: int = 8):
        super().__init__()
        self.adapter = adapter
        self.d_model = d_model
        self.pose_proj = nn.Linear(4, d_model)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        self.target_adapter = copy.deepcopy(self.adapter)
        self.target_pose_proj = copy.deepcopy(self.pose_proj)
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_norm = copy.deepcopy(self.norm)
        for mod in [self.target_adapter, self.target_pose_proj, self.target_encoder, self.target_norm]:
            for p in mod.parameters():
                p.requires_grad_(False)

        p_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(p_layer, num_layers=2, enable_nested_tensor=False)
        self.pred_head = nn.Linear(d_model, d_model)
        self.reg_loss_fn = EppsPulleyBCSLoss(num_slices=96, bcs_coeff=1.2, std_coeff=0.6)
        self.head = nn.Linear(d_model, num_classes)

    @torch.no_grad()
    def update_target(self, momentum: float = 0.992) -> None:
        for om, tm in [
            (self.adapter, self.target_adapter),
            (self.pose_proj, self.target_pose_proj),
            (self.encoder, self.target_encoder),
            (self.norm, self.target_norm),
        ]:
            for po, pt in zip(om.parameters(), tm.parameters()):
                pt.data.mul_(momentum).add_(po.data, alpha=1.0 - momentum)

    def jepa_loss(self, raw_batch: Dict[str, torch.Tensor], mask_ratio: float = 0.45) -> Dict[str, torch.Tensor]:
        pkt = self.adapter(raw_batch)
        B, S, T, D = pkt.obs_features.shape
        L = S * T
        device = pkt.obs_features.device

        with torch.no_grad():
            tpkt = self.target_adapter(raw_batch)
            t_pe = self.target_pose_proj(torch.cat([tpkt.coords, tpkt.deltas], dim=-1))
            z_tgt = self.target_norm(self.target_encoder((tpkt.obs_features + t_pe).reshape(B, L, D)))

        pe = self.pose_proj(torch.cat([pkt.coords, pkt.deltas], dim=-1)).reshape(B, L, D)
        tok = pkt.obs_features.reshape(B, L, D) + pe
        num_mask = max(1, int(L * mask_ratio))
        idx = torch.rand(B, L, device=device).argsort(dim=1)[:, :num_mask]
        mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        mask.scatter_(1, idx, True)

        masked = torch.where(mask.unsqueeze(-1), self.mask_token.expand(B, L, -1) + pe, tok)
        z_ctx = self.norm(self.encoder(masked))
        pred_in = torch.where(mask.unsqueeze(-1), self.mask_token.expand(B, L, -1) + pe, z_ctx)
        z_pred = self.pred_head(self.predictor(pred_in))

        zp, zt = z_pred[mask], z_tgt[mask].detach()
        pred_loss = (
            0.65 * (1.0 - (F.normalize(zp, dim=-1) * F.normalize(zt, dim=-1)).sum(dim=-1)).mean()
            + 0.35 * F.smooth_l1_loss(zp, zt)
        )
        reg_loss, emb_std = self.reg_loss_fn(z_ctx.reshape(-1, D))
        return {"loss": pred_loss + 0.25 * reg_loss, "pred_loss": pred_loss.detach(), "emb_std": torch.tensor(emb_std, device=device)}

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pkt = self.adapter(raw_batch)
        B, S, T, D = pkt.obs_features.shape
        pe = self.pose_proj(torch.cat([pkt.coords, pkt.deltas], dim=-1))
        h = self.norm(self.encoder((pkt.obs_features + pe).reshape(B, S * T, D)))
        emb = h.mean(dim=1)
        logits = self.head(emb)
        return {"logits": logits, "probs": F.softmax(logits, dim=-1), "preds": logits.argmax(dim=-1), "emb": emb}
