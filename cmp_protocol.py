"""
Mycelia 统一皮层消息协议 (CMP, Cortical Messaging Protocol)

灵感与协议规范移植自:
  Thousand Brains Project — tbp.monty (MIT License, src/tbp/monty/cmp.py)

核心设计原则（通识性基石）：
  无论外部世界是 2D 视觉局部扫描、3D 点云，还是多物理场连续传感器监测，
  前端 SensorAdapter 都把原始观测统一打包为 CorticalPacket，
  大脑内核 MyceliaBrain 绝不接触任何原始像素或领域专属字段！
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class CorticalPacket:
    """
    可微皮层消息包（对应 tbp.monty 中 Message 的 PyTorch 张量实现）。

    字段说明:
      obs_features : [B, S, T, D]   非形态内容特征（经领域轻量 SensorAdapter 编码至统一维度 D）
      coords       : [B, S, T, 2]   传感器在局部/拓扑参考系下的 2D 空间坐标（形态特征）
      deltas       : [B, S, T, 2]   每步相对位移或状态变化量 Δp_t（形态运动特征）
      dt           : [B, S, T, 1]   连续时间间隔 Δt（供移植自 ncps 的 CfC 液态神经元使用）
      domain_name  : str            仅用于日志标识，大脑内核计算严禁读取分支
    """
    obs_features: torch.Tensor
    coords: torch.Tensor
    deltas: torch.Tensor
    dt: torch.Tensor
    domain_name: str = "generic"

    @property
    def batch_size(self) -> int:
        return int(self.obs_features.shape[0])

    @property
    def num_sensors(self) -> int:
        return int(self.obs_features.shape[1])

    @property
    def num_steps(self) -> int:
        return int(self.obs_features.shape[2])


def compute_universal_reference_frame(
    coords: torch.Tensor,
    deltas: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    领域无关的通用旋转+平移不变参考系提取器（适用于任意 S 传感器 × T 时间步）。

    不论传感器是在物体表面移动（视觉世界），还是固定分布在监测空间中的物理探头（物理场世界），
    均基于质心锚点与成对相对距离/夹角构建严格 E(2) 旋转+平移不变的几何关系。

    输入:
      coords: [B, S, T, 2]
      deltas: [B, S, T, 2]
    返回:
      step_geo   : [B, S, T, 5]   每个传感器每步的局部形态特征 [dist_global, dist_self, step_len, radial_vel, tang_vel]
      sensor_geo : [B, S, S, 5]   任意两个传感器之间的旋转不变相对空间拓扑 [dist_ij, proj_rad, proj_tan, cos_ang, sin_ang]
    """
    B, S, T, _ = coords.shape
    eps = 1e-6

    # 1. 全局与单传感器质心
    g_center = coords.mean(dim=(1, 2), keepdim=True)  # [B, 1, 1, 2]
    s_center = coords.mean(dim=2, keepdim=True)       # [B, S, 1, 2]

    rel_g = coords - g_center
    dist_g = torch.norm(rel_g, dim=-1, keepdim=True)
    dist_s = torch.norm(coords - s_center, dim=-1, keepdim=True)
    step_len = torch.norm(deltas, dim=-1, keepdim=True)

    # 径向/切向局部标架（保留手性且严格 360° 旋转不变）
    rad = rel_g / (dist_g + eps)
    tan = torch.stack([-rad[..., 1], rad[..., 0]], dim=-1)
    vel_rad = (deltas * rad).sum(dim=-1, keepdim=True)
    vel_tan = (deltas * tan).sum(dim=-1, keepdim=True)

    # 相对传感器起点的位移投影 & 相邻步转向角 (cos, sin) —— 严格 E(2) 旋转不变，完整保留轨迹折角几何！
    rel_start = coords - coords[:, :, :1, :]
    start_rad = (rel_start * rad).sum(dim=-1, keepdim=True)
    start_tan = (rel_start * tan).sum(dim=-1, keepdim=True)

    prev_d = torch.cat([deltas[:, :, :1, :], deltas[:, :, :-1, :]], dim=2)
    pn = torch.norm(prev_d, dim=-1, keepdim=True) + eps
    cn = step_len + eps
    turn_cos = (prev_d * deltas).sum(dim=-1, keepdim=True) / (pn * cn)
    turn_sin = (prev_d[..., 0:1] * deltas[..., 1:2] - prev_d[..., 1:2] * deltas[..., 0:1]) / (pn * cn)
    t_mask = torch.zeros_like(turn_cos)
    if T > 2:
        t_mask[:, :, 2:, :] = 1.0
    turn_cos = turn_cos * t_mask
    turn_sin = turn_sin * t_mask

    step_geo = torch.cat([dist_g, dist_s, step_len, vel_rad, vel_tan, start_rad, start_tan, turn_cos, turn_sin], dim=-1)  # [B, S, T, 9]

    # 2. 传感器间成对相对几何（跨通道 JEPA 能量预测器与空间参考系用）
    sc = s_center.squeeze(2)                       # [B, S, 2]
    sg = sc - g_center.squeeze(2)                  # [B, S, 2]
    sg_rad = sg / (torch.norm(sg, dim=-1, keepdim=True) + eps)
    sg_tan = torch.stack([-sg_rad[..., 1], sg_rad[..., 0]], dim=-1)

    diff = sc.unsqueeze(2) - sc.unsqueeze(1)       # [B, S, S, 2]
    d_ij = torch.norm(diff, dim=-1, keepdim=True)
    rad_i = sg_rad.unsqueeze(2)
    tan_i = sg_tan.unsqueeze(2)
    rad_j = sg_rad.unsqueeze(1)

    proj_rad = (diff * rad_i).sum(dim=-1, keepdim=True)
    proj_tan = (diff * tan_i).sum(dim=-1, keepdim=True)
    ang_cos = (rad_i * rad_j).sum(dim=-1, keepdim=True)
    ang_sin = rad_i[..., 0:1] * rad_j[..., 1:2] - rad_i[..., 1:2] * rad_j[..., 0:1]
    sensor_geo = torch.cat([d_ij, proj_rad, proj_tan, ang_cos, ang_sin], dim=-1)  # [B, S, S, 5]

    return step_geo, sensor_geo
