"""
Mycelia 核心移植器官库 (Transplanted Organs)

本文件清晰封装了从两大开源底座解剖并精准移植的核心器官：
1. CfCLiquidOrgan  —— 移植自 MIT CSAIL `mlech26l/ncps` (Apache-2.0, ncps/torch/cfc_cell.py)
   闭式连续时间液态神经动力学单元，自带 LeCun 激活与动态突触稀疏掩码。
2. EppsPulleyBCSLoss & JEPAEnergyOrgan —— 移植自 Meta FAIR `facebookresearch/eb_jepa` (Apache-2.0, eb_jepa/losses.py & jepa.py)
   包含 Epps-Pulley 特征函数切片防塌缩正则 (BCS/SIGReg) 与单次并行对角掩码跨通道 JEPA 能量预测器。
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 器官 A：MIT `ncps` 闭式连续时间液态单元 (Apache-2.0 移植改编)
# 来源: https://github.com/mlech26l/ncps (ncps/torch/cfc_cell.py)
# ============================================================

class LeCunTanh(nn.Module):
    """原样移植自 ncps/torch/cfc_cell.py 的 LeCun 缩放双曲正切激活。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 1.7159 * torch.tanh(0.666 * x)


class CfCLiquidOrgan(nn.Module):
    """
    闭式连续时间液态动力学器官 (Closed-form Continuous-time Organ)。
    - 核心公式直接源自 ncps/torch/cfc_cell.py:
        t_interp = sigmoid(time_a(x) * dt + time_b(x))
        h_next   = tanh(ff1(x)) * (1 - t_interp) + t_interp * tanh(ff2(x))
    - 保留动态突触掩码 synapse_mask，支持 Mycelia 在演化中对内部突触权重做真实结构化剪枝。
    """

    def __init__(self, input_size: int, hidden_size: int, backbone_units: int = 96):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.backbone = nn.Sequential(
            nn.Linear(input_size + hidden_size, backbone_units),
            LeCunTanh(),
        )
        self.ff1 = nn.Linear(backbone_units, hidden_size)
        self.ff2 = nn.Linear(backbone_units, hidden_size)
        self.time_a = nn.Linear(backbone_units, hidden_size)
        self.time_b = nn.Linear(backbone_units, hidden_size)
        self.out_norm = nn.LayerNorm(hidden_size)

        # 可动态修剪的突触掩码（灵感来自 ncps Wiring sparsity_mask）
        self.register_buffer("synapse_mask", torch.ones(hidden_size, backbone_units))

    def step(self, inp: torch.Tensor, hx: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """单步闭式液态更新: inp [N, D_in], hx [N, H], dt [N, 1] -> [N, H]。"""
        x = self.backbone(torch.cat([inp, hx], dim=-1))
        w1 = self.ff1.weight * self.synapse_mask
        w2 = self.ff2.weight * self.synapse_mask
        f1 = torch.tanh(F.linear(x, w1, self.ff1.bias))
        f2 = torch.tanh(F.linear(x, w2, self.ff2.bias))
        t_interp = torch.sigmoid(self.time_a(x) * dt + self.time_b(x))
        return f1 * (1.0 - t_interp) + t_interp * f2

    def forward(self, seq: torch.Tensor, dt_seq: torch.Tensor) -> torch.Tensor:
        """
        沿时间维推进连续液态状态:
          seq    : [N, T, D_in]
          dt_seq : [N, T, 1]
        返回最终汇总状态 [N, H]。
        """
        N, T, _ = seq.shape
        hx = torch.zeros(N, self.hidden_size, device=seq.device, dtype=seq.dtype)
        states = []
        for t in range(T):
            hx = self.step(seq[:, t, :], hx, dt_seq[:, t, :])
            states.append(hx)
        # 融合终态与过程均值，兼顾终局记忆与全局波形特征
        stacked = torch.stack(states, dim=1)
        return self.out_norm(0.6 * hx + 0.4 * stacked.mean(dim=1))

    @torch.no_grad()
    def prune_weak_synapses(self, keep_ratio: float = 0.72) -> float:
        """按突触综合幅值修剪最弱的神经元连接，返回当前存活突触比例。"""
        mag = (self.ff1.weight.abs() + self.ff2.weight.abs()) * self.synapse_mask
        active_vals = mag[self.synapse_mask > 0.5]
        if active_vals.numel() == 0:
            return 0.0
        target_keep = max(1, int(self.synapse_mask.numel() * keep_ratio))
        if active_vals.numel() <= target_keep:
            return float(self.synapse_mask.mean().item())
        thresh = torch.topk(active_vals, target_keep, largest=True).values[-1]
        self.synapse_mask.copy_((mag >= thresh).float())
        return float(self.synapse_mask.mean().item())


# ============================================================
# 器官 B：Meta `eb_jepa` 防塌缩正则 + 单次并行 JEPA 能量器官 (Apache-2.0 移植改编)
# 来源: https://github.com/facebookresearch/eb_jepa (eb_jepa/losses.py, L54-106, L347-401)
# ============================================================

def epps_pulley_1d(x: torch.Tensor, t_min: float = -3.0, t_max: float = 3.0, n_points: int = 10) -> torch.Tensor:
    """
    直接移植自 Meta eb_jepa/losses.py (L361-373):
    Epps-Pulley 特征函数高斯性检验统计量，防止潜空间分布塌缩。
    x: [N, num_slices]
    """
    t = torch.linspace(t_min, t_max, n_points, device=x.device, dtype=x.dtype)
    exp_f = torch.exp(-0.5 * t ** 2)
    x_t = x.unsqueeze(2) * t  # [N, M, P]
    # 实部/虚部分开计算以在各种 CUDA 驱动上保持最高数值稳定性
    cos_mean = torch.cos(x_t).mean(dim=0)  # [M, P]
    sin_mean = torch.sin(x_t).mean(dim=0)  # [M, P]
    diff_sq = (cos_mean - exp_f) ** 2 + sin_mean ** 2
    err = exp_f * diff_sq
    return torch.trapz(err, t, dim=1)


class EppsPulleyBCSLoss(nn.Module):
    """
    移植自 Meta eb_jepa/losses.py 的 BCS (Batched Characteristic Slicing) + HingeStd 联合防塌缩正则。
    """

    def __init__(self, num_slices: int = 128, bcs_coeff: float = 1.5, std_coeff: float = 0.5):
        super().__init__()
        self.num_slices = num_slices
        self.bcs_coeff = bcs_coeff
        self.std_coeff = std_coeff
        self.step_count = 0

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, float]:
        z_f = z.float()
        if z_f.shape[0] <= 3:
            return z_f.sum() * 0.0, float(z_f.std(dim=0).mean().item())

        z_c = z_f - z_f.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_c.var(dim=0) + 1e-4)
        std_loss = F.relu(0.90 - std).mean()

        # 随机单位方向切片投影（复现 eb_jepa BCS）
        with torch.no_grad():
            g = torch.Generator(device=z_f.device)
            g.manual_seed(self.step_count + 17)
            proj = torch.randn(z_f.size(1), self.num_slices, device=z_f.device, generator=g)
            proj = proj / (proj.norm(p=2, dim=0, keepdim=True) + 1e-6)
        self.step_count += 1

        sliced = (z_c / (std.unsqueeze(0) + 1e-4)) @ proj
        bcs_loss = epps_pulley_1d(sliced).mean()
        return self.bcs_coeff * bcs_loss + self.std_coeff * std_loss, float(std.mean().item())


class JEPAEnergyOrgan(nn.Module):
    """
    单次前向并行的「跨传感器 JEPA 潜空间能量预测器官」。

    相比 v1 的留一柱法（需前向跑 S+1 遍），本器官采用「对角线掩码 (-inf) 几何交叉注意力」：
    - 预测每个传感器 s 时，严格屏蔽 s 自身，仅用其他所有传感器 j != s 的潜状态 + 相对空间几何 sensor_geo[s, j]
      在潜空间一次性并行预测目标状态 z_hat[s]！
    - 能量误差 E_s = ||z_hat[s] - z_target[s]|| 即为每个传感器的实时物理违和感 (Surprise)：
      • 遮挡视野 / 损坏探头 -> 与其他传感器推演出的世界严重冲突 -> E_s 暴涨 -> 自动屏蔽！
      • 全新陌生世界/工况 -> 所有传感器的平均能量 E_sample 一起暴涨 -> 触发 Mycelia 自动长出新皮层柱！
    """

    def __init__(self, d_model: int = 80, nhead: int = 4, geo_dim: int = 5):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # 在线投影（形成目标潜空间，配合 EMA Target 防止自预测作弊）
        self.online_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.target_proj = copy.deepcopy(self.online_proj)
        for p in self.target_proj.parameters():
            p.requires_grad_(False)

        # 几何查询/键值编码（单次并行跨传感器预测器）
        self.q_geo = nn.Sequential(
            nn.Linear(geo_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.geo_bias = nn.Sequential(
            nn.Linear(geo_dim, nhead * 2),
            nn.GELU(),
            nn.Linear(nhead * 2, nhead),
        )
        self.pred_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.reg_loss_fn = EppsPulleyBCSLoss(num_slices=96, bcs_coeff=1.2, std_coeff=0.6)

    @torch.no_grad()
    def update_target(self, momentum: float = 0.992) -> None:
        for po, pt in zip(self.online_proj.parameters(), self.target_proj.parameters()):
            pt.data.mul_(momentum).add_(po.data, alpha=1.0 - momentum)

    def predict_sensors(
        self,
        sensor_states: torch.Tensor,
        sensor_geo: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        输入:
          sensor_states : [B, S, D]   经过 CfC 液态器官后的各传感器潜状态
          sensor_geo    : [B, S, S, 5] 旋转不变传感器成对相对空间关系
        返回:
          z_online      : [B, S, D]
          z_pred        : [B, S, D]   由其余传感器 j!=s 推演出的潜预测
          sensor_energy : [B, S]      每个传感器的实时 JEPA 能量误差 (Surprise)
        """
        B, S, D = sensor_states.shape
        z_online = self.online_proj(sensor_states)
        with torch.no_grad():
            z_target = self.target_proj(sensor_states)

        # 用“相对所有其它传感器的平均几何特征”做 Query（完全不偷看自身视觉/物理内容！）
        mean_geo = sensor_geo.mean(dim=2)  # [B, S, 5]
        q = self.q_geo(mean_geo).view(B, S, self.nhead, self.head_dim).transpose(1, 2)  # [B, H, S, hd]
        k = self.k_proj(z_online).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(z_online).view(B, S, self.nhead, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn + self.geo_bias(sensor_geo).permute(0, 3, 1, 2)  # [B, H, S, S]

        # 关键：严格对角线置 -inf，禁止传感器 s 偷看自己！
        eye = torch.eye(S, dtype=torch.bool, device=sensor_states.device).view(1, 1, S, S)
        attn = attn.masked_fill(eye, -1e9)
        attn = F.softmax(attn, dim=-1)

        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        z_pred = self.pred_mlp(ctx)

        # 能量误差：余弦偏差 + SmoothL1 残差（越小越符合该柱子的世界模型规律）
        cos_err = 1.0 - (F.normalize(z_pred, dim=-1) * F.normalize(z_target, dim=-1)).sum(dim=-1)
        l1_err = F.smooth_l1_loss(z_pred, z_target, reduction="none").mean(dim=-1)
        sensor_energy = 0.65 * cos_err + 0.35 * l1_err  # [B, S]
        return z_online, z_pred, sensor_energy

    def compute_loss(
        self,
        sensor_states: torch.Tensor,
        sensor_geo: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        z_online, _, sensor_energy = self.predict_sensors(sensor_states, sensor_geo)
        pred_loss = sensor_energy.mean()
        reg_loss, emb_std = self.reg_loss_fn(z_online.reshape(-1, self.d_model))
        total = pred_loss + 0.25 * reg_loss
        return {
            "loss": total,
            "pred_loss": pred_loss.detach(),
            "reg_loss": reg_loss.detach(),
            "emb_std": torch.tensor(emb_std, device=sensor_states.device),
            "sensor_energy": sensor_energy.detach(),
        }
