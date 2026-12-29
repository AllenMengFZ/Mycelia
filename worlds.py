"""
“一核双界”跨模态测试基准 (Dual-World Benchmark for Universal MyceliaBrain)

同一套 MyceliaBrain 大脑内核（一行内核代码不改！），只需接入不到 30 行的轻量 SensorAdapter，
即可同时在两个截然不同的世界里执行「无 Task ID 持续学习 + 活体生长修剪 + 异常屏蔽」：

1. 世界 1 (VisualWorld)        : 2D 多视角空间探索世界（8类拓扑物体，360°旋转 + 50%大块遮挡）
   - Stage 1: 前 4 类物体 [0, 1, 2, 3]
   - Stage 2: 后 4 类全新物体 [4, 5, 6, 7]（禁止复习 Stage 1！）

2. 世界 2 (PhysicsSensorWorld) : 6 测点多物理场连续监测世界（贴合流体/渗流/吸附/多点环境安全监测背景）
   - 6 个分布在 2D 空间坐标的监测探头，采集 3 通道耦合物理波形（浓度/场强、梯度变化率、高频扰动）× 8 时间步；
   - Stage 1: 3 种基础稳态/常规物理工况 [0, 1, 2]
   - Stage 2: 3 种前所未见的突变/异常物理工况 [3, 4, 5]（禁止复习 Stage 1！）
   - 故障注入: 测试时随机搞坏 1~2 个物理探头（卡死/强漂移/白噪失灵），严禁泄露故障掩码给模型！
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from cmp_protocol import CorticalPacket


# ============================================================
# 世界 1：2D 视觉局部探索世界 + 极简 VisualSensorAdapter
# ============================================================

VISUAL_CLASSES = [
    "L形机械臂", "T形探针", "双峰拱桥", "非对称风车",  # Stage 1 (0..3)
    "钩形扳手", "错位双环", "三角天线", "阶梯模块",    # Stage 2 (4..7)
]


def _visual_primitives() -> List[Dict]:
    return [
        # 0: L形机械臂
        {"segments": [((-0.65, -0.55), (-0.65, 0.55), 0.11), ((-0.65, -0.55), (0.45, -0.55), 0.11), ((0.45, -0.55), (0.65, -0.35), 0.08)],
         "rings": [((-0.65, -0.55), 0.17, 0.06)], "nodes": [(-0.65, 0.55, 0.11), (0.65, -0.35, 0.11)]},
        # 1: T形探针
        {"segments": [((0.0, -0.70), (0.0, 0.45), 0.11), ((-0.65, 0.45), (0.65, 0.45), 0.10), ((-0.25, -0.25), (0.25, -0.25), 0.07)],
         "rings": [((0.0, 0.45), 0.16, 0.055)], "nodes": [(-0.65, 0.45, 0.10), (0.65, 0.45, 0.10), (0.0, -0.70, 0.11)]},
        # 2: 双峰拱桥
        {"segments": [((-0.72, -0.35), (0.72, -0.35), 0.09), ((-0.70, -0.35), (-0.42, 0.52), 0.10), ((-0.42, 0.52), (-0.05, -0.35), 0.10), ((-0.05, -0.35), (0.35, 0.30), 0.10), ((0.35, 0.30), (0.70, -0.35), 0.10)],
         "rings": [], "nodes": [(-0.42, 0.52, 0.11), (0.35, 0.30, 0.11)]},
        # 3: 非对称风车
        {"segments": [((0.0, 0.0), (0.0, 0.72), 0.09), ((0.0, 0.0), (0.55, 0.0), 0.09), ((0.0, 0.0), (0.0, -0.45), 0.09), ((0.0, 0.0), (-0.68, 0.0), 0.09), ((0.0, 0.72), (0.30, 0.62), 0.075), ((-0.68, 0.0), (-0.60, -0.28), 0.075)],
         "rings": [((0.0, 0.0), 0.20, 0.06)], "nodes": [(0.30, 0.62, 0.10), (-0.60, -0.28, 0.10)]},
        # 4: 钩形扳手
        {"segments": [((-0.52, -0.58), (0.35, 0.42), 0.11), ((0.35, 0.42), (0.72, 0.30), 0.10), ((0.72, 0.30), (0.68, -0.08), 0.09), ((0.35, 0.42), (0.18, 0.74), 0.09)],
         "rings": [((-0.52, -0.58), 0.22, 0.065)], "nodes": [(0.68, -0.08, 0.10), (0.18, 0.74, 0.10)]},
        # 5: 错位双环
        {"segments": [((-0.38, -0.20), (0.42, 0.28), 0.09), ((-0.38, -0.20), (-0.72, 0.28), 0.08)],
         "rings": [((-0.38, -0.20), 0.33, 0.075), ((0.42, 0.28), 0.24, 0.07)], "nodes": [(-0.72, 0.28, 0.10), (0.42, 0.28, 0.10)]},
        # 6: 三角天线
        {"segments": [((-0.55, -0.52), (0.55, -0.52), 0.095), ((-0.55, -0.52), (-0.08, 0.22), 0.095), ((0.55, -0.52), (-0.08, 0.22), 0.095), ((-0.08, 0.22), (-0.08, 0.70), 0.085), ((-0.08, 0.70), (-0.36, 0.56), 0.075), ((-0.08, 0.70), (0.28, 0.58), 0.075)],
         "rings": [((-0.08, 0.22), 0.15, 0.055)], "nodes": [(-0.55, -0.52, 0.10), (0.55, -0.52, 0.10), (0.28, 0.58, 0.10)]},
        # 7: 阶梯模块
        {"segments": [((-0.72, -0.48), (-0.20, -0.48), 0.105), ((-0.20, -0.48), (-0.20, 0.05), 0.105), ((-0.20, 0.05), (0.30, 0.05), 0.105), ((0.30, 0.05), (0.30, 0.58), 0.105), ((0.30, 0.58), (0.72, 0.58), 0.10), ((-0.20, -0.48), (-0.20, -0.74), 0.08)],
         "rings": [((0.72, 0.58), 0.14, 0.05)], "nodes": [(-0.72, -0.48, 0.10), (0.72, 0.58, 0.10)]},
    ]


_VIS_PRIMS = _visual_primitives()


def _render_vis(cid: int, angle: float, shift: Tuple[float, float], scale: float = 0.72, img_size: int = 64):
    prim = _VIS_PRIMS[cid]
    grid = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid)
    tx, ty = (xx - shift[0]) / scale, (yy - shift[1]) / scale
    ca, sa = math.cos(angle), math.sin(angle)
    ox, oy = ca * tx + sa * ty, -sa * tx + ca * ty

    ch0 = np.zeros((img_size, img_size), dtype=np.float32)
    ch1 = np.zeros((img_size, img_size), dtype=np.float32)
    ch2 = np.zeros((img_size, img_size), dtype=np.float32)
    pts = []

    for p0, p1, w in prim["segments"]:
        vx, vy = p1[0] - p0[0], p1[1] - p0[1]
        vv = vx * vx + vy * vy + 1e-8
        t = np.clip(((ox - p0[0]) * vx + (oy - p0[1]) * vy) / vv, 0.0, 1.0)
        dist = np.sqrt((ox - (p0[0] + t * vx)) ** 2 + (oy - (p0[1] + t * vy)) ** 2)
        ch0 = np.maximum(ch0, np.clip(1.0 - (dist / (w * 1.15)) ** 2, 0.0, 1.0) * 0.95)
        ch1 = np.maximum(ch1, np.exp(-((dist / (w * 0.48)) ** 2)) * (0.55 + 0.45 * np.sin(t * 4.0 * math.pi)))
        for k in np.linspace(0.1, 0.9, 5):
            pts.append((p0[0] + k * vx, p0[1] + k * vy))
    for center, rad, th in prim["rings"]:
        r = np.sqrt((ox - center[0]) ** 2 + (oy - center[1]) ** 2)
        d = np.abs(r - rad)
        ch0 = np.maximum(ch0, np.clip(1.0 - (d / (th * 1.35)) ** 2, 0.0, 1.0) * 0.95)
        ch1 = np.maximum(ch1, np.exp(-((d / (th * 0.58)) ** 2)) * 0.9)
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            pts.append((center[0] + rad * math.cos(a), center[1] + rad * math.sin(a)))
    for cx, cy, nr in prim["nodes"]:
        r = np.sqrt((ox - cx) ** 2 + (oy - cy) ** 2)
        ch2 = np.maximum(ch2, np.exp(-((r / (nr * 0.85)) ** 2)))
        pts.append((cx, cy))

    img = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    arr = np.asarray(pts, dtype=np.float32)
    rx = ca * arr[:, 0] - sa * arr[:, 1]
    ry = sa * arr[:, 0] + ca * arr[:, 1]
    px = ((rx * scale + shift[0]) + 1.0) * 0.5 * (img_size - 1)
    py = ((ry * scale + shift[1]) + 1.0) * 0.5 * (img_size - 1)
    return img, np.stack([px, py], axis=-1)


def _crop(img: np.ndarray, cx: float, cy: float, ps: int = 12) -> np.ndarray:
    c, h, w = img.shape
    half = ps // 2
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1, y0, y1 = ix - half, ix - half + ps, iy - half, iy - half + ps
    patch = np.zeros((c, ps, ps), dtype=np.float32)
    sx0, sx1, sy0, sy1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        patch[:, sy0 - y0:sy0 - y0 + (sy1 - sy0), sx0 - x0:sx0 - x0 + (sx1 - sx0)] = img[:, sy0:sy1, sx0:sx1]
    return patch


def generate_visual_dataset(
    class_subset: List[int],
    num_samples: int,
    seed: int = 42,
    occlusion_prob: float = 0.0,
    noise_std: float = 0.04,
    num_sensors: int = 4,
    num_steps: int = 4,
    keep_viz: bool = False,
) -> Dict:
    rng = np.random.default_rng(seed)
    labels = np.array([class_subset[i % len(class_subset)] for i in range(num_samples)], dtype=np.int64)
    rng.shuffle(labels)

    patches = np.zeros((num_samples, num_sensors, num_steps, 3, 12, 12), dtype=np.float32)
    coords = np.zeros((num_samples, num_sensors, num_steps, 2), dtype=np.float32)
    deltas = np.zeros((num_samples, num_sensors, num_steps, 2), dtype=np.float32)
    dts = np.ones((num_samples, num_sensors, num_steps, 1), dtype=np.float32)
    occ_flags = np.zeros((num_samples, num_sensors), dtype=np.float32)

    full_imgs = np.zeros((num_samples, 3, 64, 64), dtype=np.float32) if keep_viz else None
    raw_pos = np.zeros((num_samples, num_sensors, num_steps, 2), dtype=np.float32) if keep_viz else None
    occ_boxes_all: List[List[Tuple[int, int, int, int]]] = []

    for i in range(num_samples):
        cid = int(labels[i])
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        shift = (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12)))
        scale = float(rng.uniform(0.69, 0.77))
        clean_img, skel = _render_vis(cid, angle, shift, scale=scale)

        # 4 个象限传感器轨迹
        ctr = skel.mean(axis=0)
        vecs = skel - ctr
        b_ang = rng.uniform(0, 2 * math.pi)
        angs = (np.arctan2(vecs[:, 1], vecs[:, 0]) - b_ang) % (2 * math.pi)
        traj = np.zeros((num_sensors, num_steps, 2), dtype=np.float32)
        for s in range(num_sensors):
            idx = np.where((angs >= s * 2 * math.pi / num_sensors) & (angs < (s + 1) * 2 * math.pi / num_sensors))[0]
            cur = (skel[rng.choice(idx)] if len(idx) > 0 else skel[rng.integers(0, len(skel))]).copy()
            cur = np.clip(cur + rng.normal(0, 1.2, 2), 4.0, 59.0)
            traj[s, 0] = cur
            for t in range(1, num_steps):
                ds = np.linalg.norm(skel - cur, axis=1)
                cand = np.where((ds >= 8.0) & (ds <= 21.0))[0]
                nxt = skel[rng.choice(cand)] if len(cand) > 0 else skel[np.argsort(ds)[min(3, len(ds) - 1)]]
                cur = np.clip(nxt + rng.normal(0, 1.0, 2), 4.0, 59.0)
                traj[s, t] = cur

        # 大块遮挡注入（严禁泄露给模型）
        obs = clean_img.copy()
        omask = np.zeros((64, 64), dtype=np.float32)
        boxes = []
        if occlusion_prob > 0 and rng.random() < occlusion_prob:
            # 故意遮住 1 根完整传感器的区域，制造真实的单通道重度遮挡压力测试
            target_s = int(rng.integers(0, num_sensors))
            tc = traj[target_s].mean(axis=0)
            bw, bh = int(rng.integers(20, 28)), int(rng.integers(20, 28))
            x0 = int(np.clip(tc[0] - bw // 2, 2, 62 - bw))
            y0 = int(np.clip(tc[1] - bh // 2, 2, 62 - bh))
            x1, y1 = x0 + bw, y0 + bh
            obs[:, y0:y1, x0:x1] = rng.uniform(0.05, 0.35, size=(3, bh, bw)).astype(np.float32)
            omask[y0:y1, x0:x1] = 1.0
            boxes.append((x0, y0, x1, y1))

        if noise_std > 0:
            obs = np.clip(obs + rng.normal(0, noise_std, obs.shape).astype(np.float32), 0.0, 1.0)

        for s in range(num_sensors):
            s_occ = []
            for t in range(num_steps):
                patches[i, s, t] = _crop(obs, traj[s, t, 0], traj[s, t, 1], 12)
                s_occ.append(float(_crop(omask[None, ...], traj[s, t, 0], traj[s, t, 1], 12).mean()))
            occ_flags[i, s] = float(np.mean(s_occ))

        npos = (traj / 32.0) - 1.0
        npos = npos - npos.mean(axis=(0, 1), keepdims=True)
        coords[i] = npos
        deltas[i, :, 1:, :] = npos[:, 1:, :] - npos[:, :-1, :]

        if keep_viz:
            full_imgs[i] = obs
            raw_pos[i] = traj
            occ_boxes_all.append(boxes)

    data = {
        "patches": torch.from_numpy(patches),
        "coords": torch.from_numpy(coords),
        "deltas": torch.from_numpy(deltas),
        "dt": torch.from_numpy(dts),
        "labels": torch.from_numpy(labels),
        "fault_mask": torch.from_numpy(occ_flags),  # 仅用于可视化，严禁输入模型！
    }
    if keep_viz:
        data["full_images"] = torch.from_numpy(full_imgs)
        data["raw_positions"] = torch.from_numpy(raw_pos)
        data["occ_boxes"] = occ_boxes_all
    return data


class VisualSensorAdapter(nn.Module):
    """世界 1 轻量适配器（1x1 全局池化具备强局部旋转鲁棒性，供所有模型公平共用）：将 12x12 局部视觉块打包成标准 CMP CorticalPacket。"""

    def __init__(self, d_model: int = 72):
        super().__init__()
        self.d_model = d_model
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, d_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(d_model),
        )

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> CorticalPacket:
        patches = raw_batch["patches"]  # [B, S, T, 3, 12, 12]
        B, S, T, C, H, W = patches.shape
        obs = self.cnn(patches.view(B * S * T, C, H, W)).view(B, S, T, self.d_model)
        return CorticalPacket(
            obs_features=obs,
            coords=raw_batch["coords"],
            deltas=raw_batch["deltas"],
            dt=raw_batch["dt"],
            domain_name="visual_2d",
        )


# ============================================================
# 世界 2：多物理场 6 测点连续监测世界 + 极简 PhysicsSensorAdapter
# （贴合流体/渗流/吸附/地下连续环境监测与故障探头屏蔽痛点）
# ============================================================

PHYSICS_CLASSES = [
    "稳态均衡流场", "低频周期渗流", "对称梯度扩散",      # Stage 1: 基础工况 (0..2)
    "局部单点泄漏", "高频共振冲击", "非对称边界击穿",    # Stage 2: 全新异常工况 (3..5)
]

# 6 个物理监测探头在空间中的分布坐标（类似地下空间/管道/反应床多点环形+中心布设）
PROBE_BASE_COORDS = np.array([
    [-0.75, -0.45],
    [ 0.00, -0.78],
    [ 0.75, -0.45],
    [ 0.75,  0.45],
    [ 0.00,  0.78],
    [-0.75,  0.45],
], dtype=np.float32)


def generate_physics_dataset(
    class_subset: List[int],
    num_samples: int,
    seed: int = 99,
    fault_prob: float = 0.0,
    noise_std: float = 0.06,
    num_steps: int = 8,
    keep_viz: bool = False,
) -> Dict:
    """
    生成 6 测点 × 8 时间步 × 3 物理量通道的连续监测流（含空间传播延迟、任意空间朝向旋转与不规则采样 dt）。
    物理量 3 通道: [主物理场幅值(如浓度/压力), 时间变化率(梯度), 局部微扰能量]
    """
    rng = np.random.default_rng(seed)
    S = len(PROBE_BASE_COORDS)
    labels = np.array([class_subset[i % len(class_subset)] for i in range(num_samples)], dtype=np.int64)
    rng.shuffle(labels)

    signals = np.zeros((num_samples, S, num_steps, 3), dtype=np.float32)
    coords = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    deltas = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    dts = np.zeros((num_samples, S, num_steps, 1), dtype=np.float32)
    fault_mask = np.zeros((num_samples, S), dtype=np.float32)  # 1.0 表示该物理探头损坏！

    for i in range(num_samples):
        cid = int(labels[i])
        # 随机整体空间旋转（模拟不同方向入射流/未知场主轴方向）
        ang = float(rng.uniform(0, 2 * math.pi))
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float32)
        p_xy = PROBE_BASE_COORDS @ R.T + rng.normal(0, 0.03, (S, 2)).astype(np.float32)

        # 不规则采样时间间隔 dt（充分考验移植自 ncps 的 CfC 连续时间器官！）
        dt_step = rng.uniform(0.55, 1.45, size=(num_steps,)).astype(np.float32)
        t_grid = np.cumsum(dt_step)
        t_norm = t_grid / t_grid[-1]  # [0..1]
        phase = float(rng.uniform(0, 2 * math.pi))

        # 场参考空间坐标（在内部生成物理波时用未旋转基准坐标以便物理传播自洽）
        bx, by = PROBE_BASE_COORDS[:, 0], PROBE_BASE_COORDS[:, 1]
        sig = np.zeros((S, num_steps, 3), dtype=np.float32)

        for s in range(S):
            r = math.sqrt(bx[s] ** 2 + by[s] ** 2)
            if cid == 0:  # 稳态均衡流场（缓慢微弱基线 + 空间均匀）
                v = 0.35 + 0.12 * np.sin(1.2 * t_norm * math.pi + phase) + 0.06 * bx[s]
                micro = 0.10 + 0.05 * np.cos(2.0 * t_norm * math.pi)
            elif cid == 1:  # 低频周期渗流（沿 x 轴行波传播延迟）
                delay = 0.55 * (bx[s] + 0.8)
                v = 0.55 * np.sin(2.4 * math.pi * (t_norm - 0.35 * delay) + phase)
                micro = 0.25 + 0.20 * np.abs(np.cos(2.4 * math.pi * (t_norm - 0.35 * delay) + phase))
            elif cid == 2:  # 对称梯度扩散（由中心向外衰减的指数上升扩散波）
                v = (1.15 - 0.55 * r) * (1.0 - np.exp(-3.2 * t_norm)) - 0.25
                micro = 0.18 * np.exp(-1.5 * t_norm) + 0.12 * r
            elif cid == 3:  # 局部单点泄漏（在固定偏心漏点 (-0.5, -0.3) 爆发指数尖峰并按距离衰减）
                d_leak = math.sqrt((bx[s] + 0.50) ** 2 + (by[s] + 0.30) ** 2)
                onset = np.clip((t_norm - 0.20 - 0.25 * d_leak) * 4.5, 0.0, 4.0)
                v = 1.25 * np.exp(-1.35 * d_leak) * (1.0 - np.exp(-onset)) - 0.15
                micro = 0.65 * np.exp(-1.4 * d_leak) * np.sin(5.0 * math.pi * t_norm + phase) ** 2
            elif cid == 4:  # 高频共振冲击（全测点高频强衰减振荡 + 反相耦合）
                sign = 1.0 if (s % 2 == 0) else -1.0
                env = np.exp(-2.2 * (t_norm - 0.35) ** 2)
                v = sign * 0.95 * env * np.sin(7.5 * math.pi * t_norm + phase)
                micro = 0.78 * env
            else:  # 5: 非对称边界击穿（阶跃突变 + 强烈斜向梯度反演）
                proj = 0.7 * bx[s] - 0.7 * by[s]
                step_wave = 1.0 / (1.0 + np.exp(-12.0 * (t_norm - 0.45 - 0.18 * proj)))
                v = (0.95 * proj + 0.40) * step_wave - 0.30 * (1.0 - step_wave)
                micro = 0.50 * step_wave * (1.0 - step_wave) * 4.0 + 0.20 * abs(proj)

            grad = np.zeros_like(v)
            grad[1:] = (v[1:] - v[:-1]) / (dt_step[1:] + 1e-4)
            sig[s, :, 0] = v
            sig[s, :, 1] = grad
            sig[s, :, 2] = micro

        # 注入基础传感器白噪声
        sig = sig + rng.normal(0.0, noise_std, sig.shape).astype(np.float32)

        # 故障注入（测试坏探头屏蔽！随机搞坏 1~2 个探头：剧烈漂移/高频胡言乱语/卡死）
        if fault_prob > 0 and rng.random() < fault_prob:
            n_bad = 2 if (fault_prob >= 0.8 and rng.random() < 0.55) else 1
            bad_ids = rng.choice(S, size=n_bad, replace=False)
            for bid in bad_ids:
                fault_mask[i, bid] = 1.0
                mode = int(rng.integers(0, 3))
                if mode == 0:  # 剧烈阶跃漂移饱和
                    sig[bid, :, 0] = rng.choice([-2.8, 2.8]) + rng.normal(0, 0.2, num_steps)
                    sig[bid, :, 1] = rng.normal(0, 1.5, num_steps)
                    sig[bid, :, 2] = 2.2
                elif mode == 1:  # 彻底失灵随机白噪爆表
                    sig[bid] = rng.normal(0.0, 2.0, (num_steps, 3)).astype(np.float32)
                else:  # 反向异常尖刺污染
                    sig[bid] = -2.2 * sig[bid] + rng.uniform(1.2, 2.4, (num_steps, 3)).astype(np.float32)

        signals[i] = sig
        coords[i] = np.repeat(p_xy[:, None, :], num_steps, axis=1)
        # 物理测点虽位置不动，把物理状态步间变化作为形态动力学 delta 编码
        deltas[i, :, 1:, 0] = sig[:, 1:, 0] - sig[:, :-1, 0]
        deltas[i, :, 1:, 1] = sig[:, 1:, 2] - sig[:, :-1, 2]
        dts[i] = np.repeat(dt_step[None, :, None], S, axis=0)

    return {
        "signals": torch.from_numpy(signals),
        "coords": torch.from_numpy(coords),
        "deltas": torch.from_numpy(deltas),
        "dt": torch.from_numpy(dts),
        "labels": torch.from_numpy(labels),
        "fault_mask": torch.from_numpy(fault_mask),  # 仅用于可视化统计，严禁输入模型！
    }


class PhysicsSensorAdapter(nn.Module):
    """世界 2 轻量适配器（仅 16 行）：将物理测点 3 通道读数打包成标准 CMP CorticalPacket。"""

    def __init__(self, d_model: int = 72):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(3, 48),
            nn.GELU(),
            nn.Linear(48, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> CorticalPacket:
        sig = raw_batch["signals"]  # [B, S, T, 3]
        obs = self.mlp(sig)
        return CorticalPacket(
            obs_features=obs,
            coords=raw_batch["coords"],
            deltas=raw_batch["deltas"],
            dt=raw_batch["dt"],
            domain_name="physics_6probe",
        )
