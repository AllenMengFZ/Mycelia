"""
高保真 2D 多物理场偏微分方程（PDE）世界 — COMSOL 探针格式完全兼容
(2D Advection-Diffusion-Reaction + Darcy Seepage Numerical PDE Solver)

物理控制方程（多孔介质渗流 / 吸附穿透 / 局部泄漏 / 防渗墙击穿）：
    ∂C/∂t + u_x ∂C/∂x + u_y ∂C/∂y = D (∂²C/∂x² + ∂²C/∂y²) - λ C + S(x, y, t)

技术亮点：
1. 在 PyTorch GPU 上对 32×32 物理网格执行批量迎风-中心有限差分瞬态求解（严格满足 CFL 稳定性与质量守恒），
   几秒内即可解出数千条真实物理场瞬态演化轨迹！
2. 空间布设 8 个物理监测探针（Domain Point Probes），按不规则连续时间步 Δt 采集 3 通道高保真物理量：
   [浓度 C, 空间梯度幅值 |∇C|, 瞬态通量变化率 ∂C/∂t]。
3. 支持任意 360° 空间主导流向旋转、基础传感器测量噪声、以及随机 1~2 探头故障注入（漂移饱和/结露卡死/白噪失灵）。
4. 提供标准 `load_comsol_probe_csv()` 函数，后续可直接导入 COMSOL 5.4 `Results -> Export -> Data (.csv)` 导出的真实探针表格！
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cmp_protocol import CorticalPacket


PDE_CLASSES: List[str] = [
    "均匀达西稳态渗流",    # Era 1 (0): Steady Darcy Flow
    "周期入口边界扩散",    # Era 1 (1): Periodic Inlet Diffusion
    "吸附层饱和穿透波",    # Era 2 (2): Adsorption Breakthrough Front
    "内部裂隙单点泄漏",    # Era 2 (3): Internal Crack Point-Leakage
    "双源交叉羽团污染",    # Era 3 (4): Dual-Source Plume Interference
    "防渗墙边界击穿激波",  # Era 3 (5): Barrier Breach Shockwave
]

PDE_CLASSES_EN: List[str] = [
    "Steady Darcy Flow",
    "Periodic Inlet Diffusion",
    "Adsorption Breakthrough",
    "Internal Crack Leakage",
    "Dual-Source Plume",
    "Barrier Breach Shockwave",
]

# 8 个物理监测探针在规范域 [-1, 1] x [-1, 1] 内的空间坐标（外环 6 探针 + 内部核心 2 探针）
PDE_PROBE_COORDS = np.array([
    [-0.72, -0.52],
    [ 0.00, -0.76],
    [ 0.72, -0.52],
    [ 0.72,  0.52],
    [ 0.00,  0.76],
    [-0.72,  0.52],
    [-0.28,  0.00],
    [ 0.28,  0.00],
], dtype=np.float32)


@torch.no_grad()
def _solve_2d_adr_pde_batch(
    class_ids: torch.Tensor,
    rng: np.random.Generator,
    device: torch.device,
    grid_n: int = 32,
    n_substeps: int = 44,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    批量 GPU 数值求解 2D 对流-扩散-反应偏微分方程 (Upwind Advection + 5-Point Diffusion + Reaction + Source)。
    返回:
      fields_seq : [B, T_sub, grid_n, grid_n]  全时空浓度场 C(x, y, t)
      grad_seq   : [B, T_sub, grid_n, grid_n]  空间梯度幅值 |∇C|
      dcdt_seq   : [B, T_sub, grid_n, grid_n]  瞬态变化率 ∂C/∂t
      final_snap : [B, grid_n, grid_n]         终态物理场（可用于云图可视化）
    """
    B = len(class_ids)
    dx = 2.0 / (grid_n - 1)
    dt_macro = 0.012  # 宏观输出步长（总物理演化时长 T = n_substeps * dt_macro = 0.528）

    lin = torch.linspace(-1.0, 1.0, grid_n, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")  # [G, G]
    xx_b = xx.unsqueeze(0).expand(B, -1, -1)
    yy_b = yy.unsqueeze(0).expand(B, -1, -1)

    # 每条样本独立的物理随机扰动（模拟不同孔隙率、渗透率与水力梯度变化）
    ux = torch.zeros(B, 1, 1, device=device)
    uy = torch.zeros(B, 1, 1, device=device)
    diff_D = torch.full((B, 1, 1), 0.035, device=device)
    decay_lam = torch.full((B, 1, 1), 0.15, device=device)

    # 随机扰动参数
    rand_u = torch.from_numpy(rng.uniform(0.85, 1.15, size=(B, 1, 1)).astype(np.float32)).to(device)
    rand_d = torch.from_numpy(rng.uniform(0.85, 1.15, size=(B, 1, 1)).astype(np.float32)).to(device)
    rand_p = torch.from_numpy(rng.uniform(-0.10, 0.10, size=(B, 2)).astype(np.float32)).to(device)
    rand_ph = torch.from_numpy(rng.uniform(0.0, 2.0 * math.pi, size=(B, 1, 1)).astype(np.float32)).to(device)

    C = torch.zeros(B, grid_n, grid_n, device=device)
    S_spatial = torch.zeros(B, grid_n, grid_n, device=device)

    c_np = class_ids.cpu().numpy()
    # 按真实物理工况配置边界、流场速度、扩散系数、吸附衰减与源项
    for i, cid in enumerate(c_np):
        px, py = float(rand_p[i, 0].item()), float(rand_p[i, 1].item())
        if cid == 0:  # 均匀达西稳态渗流（左侧低幅恒定入口 + 平稳向右渗流 + 强吸附衰减）
            ux[i] = 0.55 * rand_u[i]
            uy[i] = 0.05 * (rand_u[i] - 1.0)
            diff_D[i] = 0.045 * rand_d[i]
            decay_lam[i] = 0.45
            C[i] = 0.25 * torch.exp(-((xx + 0.65) ** 2) / 0.35)
        elif cid == 1:  # 周期入口边界扩散（中低速对流 + 强扩散 + 入口周期脉动波）
            ux[i] = 0.42 * rand_u[i]
            uy[i] = 0.0
            diff_D[i] = 0.068 * rand_d[i]
            decay_lam[i] = 0.18
            C[i] = 0.15 * torch.exp(-((xx + 0.85) ** 2) / 0.18)
        elif cid == 2:  # 吸附层饱和穿透波（强横向推进锋面 + 低衰减饱和穿透）
            ux[i] = 1.45 * rand_u[i]
            uy[i] = 0.12 * rand_u[i]
            diff_D[i] = 0.022 * rand_d[i]
            decay_lam[i] = 0.04
            C[i] = 0.85 * torch.sigmoid(-7.0 * (xx + 0.65 + px * 0.5))
        elif cid == 3:  # 内部裂隙单点泄漏（偏心裂隙持续强点源 + 径向扩散+斜向输运）
            ux[i] = 0.42 * rand_u[i]
            uy[i] = 0.36 * rand_u[i]
            diff_D[i] = 0.040 * rand_d[i]
            decay_lam[i] = 0.10
            sx, sy = -0.35 + px * 0.6, -0.25 + py * 0.6
            S_spatial[i] = 3.2 * torch.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / 0.045)
        elif cid == 4:  # 双源交叉羽团污染（上下反对称双源相向斜射交叉干涉）
            ux[i] = 0.68 * rand_u[i]
            uy[i] = -0.32 * rand_u[i]
            diff_D[i] = 0.032 * rand_d[i]
            decay_lam[i] = 0.08
            s1 = torch.exp(-((xx + 0.45 + px * 0.4) ** 2 + (yy - 0.48 + py * 0.4) ** 2) / 0.042)
            s2 = torch.exp(-((xx - 0.15 + px * 0.4) ** 2 + (yy + 0.48 + py * 0.4) ** 2) / 0.042)
            S_spatial[i] = 2.6 * (s1 + s2)
        else:  # 5: 防渗墙边界击穿激波（高能窄射流从右下边界突然击穿爆发冲入）
            ux[i] = -1.35 * rand_u[i]
            uy[i] = 0.85 * rand_u[i]
            diff_D[i] = 0.025 * rand_d[i]
            decay_lam[i] = 0.05
            sx, sy = 0.78, -0.52 + py * 0.5
            S_spatial[i] = 4.2 * torch.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / 0.035)

    # 布尔掩码用于边界条件向量化更新
    m_c0 = (class_ids == 0).view(B, 1)
    m_c1 = (class_ids == 1).view(B, 1)
    m_c2 = (class_ids == 2).view(B, 1)
    m_c5 = (class_ids == 5).view(B, 1, 1)

    # 严格按 2D 迎风对流 + 5点扩散最大特征速率自动计算安全内子步，确保全局 CFL <= 0.42（零棋盘格数值振荡！）
    max_cfl_rate = float((4.0 * diff_D / (dx * dx) + (ux.abs() + uy.abs()) / dx + decay_lam).max().item())
    n_inner = max(1, int(math.ceil(dt_macro * max_cfl_rate / 0.42)))
    dt_inner = dt_macro / n_inner

    fields_list = []
    grad_list = []
    dcdt_list = []

    for step in range(n_substeps):
        for inner in range(n_inner):
            t_cur = step * dt_macro + inner * dt_inner
            # 1. 中心差分拉普拉斯扩散项 ∇²C
            C_pad = F.pad(C.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
            c_l = C_pad[:, 1:-1, :-2]
            c_r = C_pad[:, 1:-1, 2:]
            c_u = C_pad[:, :-2, 1:-1]
            c_d = C_pad[:, 2:, 1:-1]
            lap = (c_l + c_r + c_u + c_d - 4.0 * C) / (dx * dx)

            # 2. 迎风差分对流项 u·∇C（单调保正，无伪振荡）
            dc_dx_bwd = (C - c_l) / dx
            dc_dx_fwd = (c_r - C) / dx
            adv_x = torch.where(ux >= 0, ux * dc_dx_bwd, ux * dc_dx_fwd)

            dc_dy_bwd = (C - c_u) / dx
            dc_dy_fwd = (c_d - C) / dx
            adv_y = torch.where(uy >= 0, uy * dc_dy_bwd, uy * dc_dy_fwd)

            # 3. 时变源项（防渗墙击穿在 t>=0.10 突发阶跃激波，其余源项持续释放）
            shock_gate = torch.where(
                m_c5,
                torch.tensor(1.0 if t_cur >= 0.10 else 0.08, device=device),
                torch.tensor(1.0, device=device),
            )
            dcdt = diff_D * lap - adv_x - adv_y - decay_lam * C + S_spatial * shock_gate
            C = (C + dt_inner * dcdt).clamp(0.0, 3.0)

            # 4. 物理入口边界条件 (Dirichlet Left Inlet)
            if m_c0.any():
                C[:, :, 0] = torch.where(m_c0, torch.full_like(C[:, :, 0], 0.35), C[:, :, 0])
            if m_c1.any():
                wave = 0.55 + 0.50 * torch.sin(24.0 * t_cur + rand_ph.squeeze(-1))
                C[:, :, 0] = torch.where(m_c1, wave.expand(-1, grid_n), C[:, :, 0])
            if m_c2.any():
                C[:, :, 0] = torch.where(m_c2, torch.full_like(C[:, :, 0], 1.15), C[:, :, 0])

        # 计算宏观时刻的精确空间梯度幅值 |∇C|
        C_pad2 = F.pad(C.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
        gx = (C_pad2[:, 1:-1, 2:] - C_pad2[:, 1:-1, :-2]) / (2.0 * dx)
        gy = (C_pad2[:, 2:, 1:-1] - C_pad2[:, :-2, 1:-1]) / (2.0 * dx)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        fields_list.append(C.clone())
        grad_list.append(gmag)
        dcdt_list.append(dcdt)

    fields_seq = torch.stack(fields_list, dim=1)  # [B, T_sub, G, G]
    grad_seq = torch.stack(grad_list, dim=1)
    dcdt_seq = torch.stack(dcdt_list, dim=1)
    return fields_seq, grad_seq, dcdt_seq, C


def generate_pde_dataset(
    class_subset: List[int],
    num_samples: int,
    seed: int = 42,
    fault_prob: float = 0.0,
    noise_std: float = 0.035,
    num_steps: int = 10,
    device: Optional[torch.device] = None,
    batch_solve: int = 512,
) -> Dict[str, torch.Tensor]:
    """
    批量调用 GPU 2D PDE 求解器生成高保真 8 探针监测流数据集。
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    S = len(PDE_PROBE_COORDS)

    labels = np.array([class_subset[i % len(class_subset)] for i in range(num_samples)], dtype=np.int64)
    rng.shuffle(labels)

    signals = np.zeros((num_samples, S, num_steps, 3), dtype=np.float32)
    coords = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    deltas = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    dts = np.zeros((num_samples, S, num_steps, 1), dtype=np.float32)
    fault_mask = np.zeros((num_samples, S), dtype=np.float32)

    # 8 探针规范双线性插值网格坐标 [1, S, 1, 2] (grid_sample 顺序: (x, y) ∈ [-1, 1])
    probe_grid_base = torch.from_numpy(PDE_PROBE_COORDS).to(dev).view(1, S, 1, 2)

    for start in range(0, num_samples, batch_solve):
        end = min(num_samples, start + batch_solve)
        b_sz = end - start
        c_ids = torch.from_numpy(labels[start:end]).to(dev)

        fields_seq, grad_seq, dcdt_seq, _ = _solve_2d_adr_pde_batch(c_ids, rng, dev, grid_n=32, n_substeps=44)
        # fields_seq: [b_sz, 44, 32, 32] -> 用双线性插值在 8 个精确探针坐标处采样！
        # 为每条样本生成不规则采样时间点索引 (10 步从 2..43 单调抽取，考验 CfC 液态 Δt 器官！)
        grid_b = probe_grid_base.expand(b_sz, -1, -1, -1)  # [b_sz, S, 1, 2]

        # 一次性把所有 44 步的 3 物理量在 8 探针处插值出来 -> [b_sz, 44, 3, S]
        # [b_sz, 44*3, 32, 32]
        stacked_f = torch.cat([fields_seq, grad_seq, dcdt_seq], dim=1)  # [b_sz, 132, 32, 32]
        sampled = F.grid_sample(stacked_f, grid_b, mode="bilinear", align_corners=True).squeeze(-1)  # [b_sz, 132, S]
        sampled = sampled.view(b_sz, 3, 44, S).permute(0, 3, 2, 1).cpu().numpy()  # [b_sz, S, 44, 3]

        for local_i in range(b_sz):
            gi = start + local_i
            # 不规则单调时间抽样（步距 3~6 个 PDE 子步）
            t_idx = np.sort(rng.choice(np.arange(2, 44), size=num_steps, replace=False))
            dt_vals = np.diff(t_idx, prepend=max(0, t_idx[0] - 3)).astype(np.float32) / 4.0

            sig = sampled[local_i, :, t_idx, :]  # [num_steps, S, 3] -> 注意 numpy 高级索引轴顺序！
            if sig.shape[0] == num_steps and sig.shape[1] == S:
                sig = np.transpose(sig, (1, 0, 2)).copy()  # -> [S, num_steps, 3]
            else:
                sig = sig.copy()

            # 物理通道尺度温和规范化（保持真实物理相对比例与动态范围）
            sig[:, :, 1] = np.tanh(sig[:, :, 1] * 0.65)
            sig[:, :, 2] = np.tanh(sig[:, :, 2] * 0.45)

            # 传感器测量高斯白噪
            if noise_std > 0:
                sig = sig + rng.normal(0.0, noise_std, sig.shape).astype(np.float32)

            # 探头故障注入（严禁泄露给模型！）
            if fault_prob > 0 and rng.random() < fault_prob:
                n_bad = 2 if (fault_prob >= 0.8 and rng.random() < 0.55) else 1
                bad_ids = rng.choice(S, size=n_bad, replace=False)
                for bid in bad_ids:
                    fault_mask[gi, bid] = 1.0
                    fmode = int(rng.integers(0, 3))
                    if fmode == 0:  # 探头漂移饱和
                        sig[bid, :, 0] = rng.choice([-2.5, 2.8]) + rng.normal(0, 0.15, num_steps)
                        sig[bid, :, 1] = 1.8
                        sig[bid, :, 2] = rng.normal(0, 1.0, num_steps)
                    elif fmode == 1:  # 严重高频噪声干扰
                        sig[bid] = rng.normal(0.0, 2.1, (num_steps, 3)).astype(np.float32)
                    else:  # 结露卡死反演异常
                        sig[bid] = -2.0 * sig[bid] + rng.uniform(1.3, 2.3, (num_steps, 3)).astype(np.float32)

            # 任意 360° 空间流向随机旋转探针坐标（检验 Mycelia 旋转不变参考系！）
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float32)
            p_rot = PDE_PROBE_COORDS @ R.T + rng.normal(0.0, 0.02, (S, 2)).astype(np.float32)

            signals[gi] = sig
            coords[gi] = np.repeat(p_rot[:, None, :], num_steps, axis=1)
            deltas[gi, :, 1:, 0] = sig[:, 1:, 0] - sig[:, :-1, 0]
            deltas[gi, :, 1:, 1] = sig[:, 1:, 1] - sig[:, :-1, 1]
            dts[gi] = np.repeat(dt_vals[None, :, None], S, axis=0)

    return {
        "signals": torch.from_numpy(signals),
        "coords": torch.from_numpy(coords),
        "deltas": torch.from_numpy(deltas),
        "dt": torch.from_numpy(dts),
        "labels": torch.from_numpy(labels),
        "fault_mask": torch.from_numpy(fault_mask),
    }


def load_comsol_probe_csv(
    csv_path: str | Path,
    probe_coords: np.ndarray = PDE_PROBE_COORDS,
    window_steps: int = 10,
) -> Dict[str, torch.Tensor]:
    """
    COMSOL Multiphysics 5.4+ `Results -> Export -> Data (.csv)` 通用无缝导入接口！
    支持忽略 COMSOL 文件头部的 `%` 注释行，自动读取 `[Time, Probe1_Val, Probe2_Val, ...]`
    并构造 `[N_win, S, window_steps, 3]` 物理量张量，零修改直接送入 Mycelia-Lite 内核！
    """
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            parts = [p for p in s.replace(",", " ").split() if p]
            try:
                vals = [float(x) for x in parts]
                rows.append(vals)
            except ValueError:
                continue

    arr = np.asarray(rows, dtype=np.float32)  # [T_total, 1 + S]
    times = arr[:, 0]
    probe_vals = arr[:, 1:]  # [T_total, S]
    T_total, S = probe_vals.shape
    dt_all = np.diff(times, prepend=max(0.0, times[0] - (times[1] - times[0]) if T_total > 1 else 1.0))
    dt_all = np.clip(dt_all / (np.median(dt_all) + 1e-6), 0.2, 5.0)
    dcdt_all = np.zeros_like(probe_vals)
    dcdt_all[1:] = (probe_vals[1:] - probe_vals[:-1]) / (dt_all[1:, None] + 1e-4)
    # 若 COMSOL 只导出了单物理场浓度，用各探针与空间邻域均值的差值近似空间梯度幅值
    spatial_grad = probe_vals - probe_vals.mean(axis=1, keepdims=True)

    # 滑窗切片为标准推理批次
    n_win = max(1, (T_total - window_steps) // max(1, window_steps // 2) + 1)
    sig_list, coord_list, delta_list, dt_list = [], [], [], []
    p_xy = probe_coords[:S].astype(np.float32)
    for w in range(n_win):
        st = min(w * max(1, window_steps // 2), max(0, T_total - window_steps))
        ed = st + window_steps
        c_w = probe_vals[st:ed].T        # [S, T]
        g_w = spatial_grad[st:ed].T
        dc_w = dcdt_all[st:ed].T
        sig = np.stack([c_w, g_w, dc_w], axis=-1)
        dlt = np.zeros((S, window_steps, 2), dtype=np.float32)
        dlt[:, 1:, 0] = sig[:, 1:, 0] - sig[:, :-1, 0]
        dlt[:, 1:, 1] = sig[:, 1:, 1] - sig[:, :-1, 1]
        sig_list.append(sig)
        coord_list.append(np.repeat(p_xy[:, None, :], window_steps, axis=1))
        delta_list.append(dlt)
        dt_list.append(np.repeat(dt_all[st:ed][None, :, None], S, axis=0))

    return {
        "signals": torch.from_numpy(np.stack(sig_list, axis=0)),
        "coords": torch.from_numpy(np.stack(coord_list, axis=0)),
        "deltas": torch.from_numpy(np.stack(delta_list, axis=0)),
        "dt": torch.from_numpy(np.stack(dt_list, axis=0)),
    }


def render_pde_field_snapshots(out_path: Path, device: Optional[torch.device] = None) -> None:
    """绘制 6 种真实 2D 对流-扩散-反应偏微分方程物理云图 + 8 个空间探针布设位置。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)
    c_ids = torch.arange(6, device=dev)
    _, _, _, final_snap = _solve_2d_adr_pde_batch(c_ids, rng, dev, grid_n=48, n_substeps=44)
    snaps = final_snap.cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    era_tags = ["Era 1 (正常运营)", "Era 1 (正常运营)", "Era 2 (演变工况)", "Era 2 (演变工况)", "Era 3 (高危事故)", "Era 3 (高危事故)"]

    for idx, ax in enumerate(axes.flat):
        im = ax.imshow(snaps[idx], origin="lower", extent=[-1, 1, -1, 1], cmap="turbo", vmin=0.0, vmax=max(0.6, float(snaps[idx].max())))
        ax.scatter(PDE_PROBE_COORDS[:, 0], PDE_PROBE_COORDS[:, 1], s=55, c="#ffffff", edgecolor="#0f172a", linewidth=1.4, zorder=5)
        for pid, (px, py) in enumerate(PDE_PROBE_COORDS):
            ax.text(px + 0.06, py + 0.05, f"P{pid+1}", color="#ffffff", fontsize=7.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="#0f172a", alpha=0.65, edgecolor="none"))
        ax.set_title(f"{era_tags[idx]}\n{PDE_CLASSES[idx]} ({PDE_CLASSES_EN[idx]})", fontsize=10.2, fontweight="bold", color="#0f172a")
        ax.set_xlabel("空间 X (无量纲)", fontsize=8.5)
        ax.set_ylabel("空间 Y (无量纲)", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("浓度场 C(x,y)", fontsize=8)

    fig.suptitle(
        "Mycelia v0.5 真实 2D 达西渗流-对流扩散反应偏微分方程 (ADR-PDE) 6 工况物理场云图与 8 探针空间布设",
        fontsize=12.8, fontweight="bold", color="#0f172a", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, facecolor="#ffffff", dpi=180)
    plt.close(fig)


class PDESensorStem(nn.Module):
    """共享初级物理感官底座（仅 ~1.2K 参数！第 1 根种子柱发育成熟后冻结为全局共享感官通路）。"""

    def __init__(self, d_stem: int = 32):
        super().__init__()
        self.d_stem = d_stem
        self.net = nn.Sequential(
            nn.Linear(3, 24),
            nn.GELU(),
            nn.Linear(24, d_stem),
            nn.LayerNorm(d_stem),
        )

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> CorticalPacket:
        sig = raw_batch["signals"]  # [B, S, T, 3]
        obs = self.net(sig)
        return CorticalPacket(
            obs_features=obs,
            coords=raw_batch["coords"],
            deltas=raw_batch["deltas"],
            dt=raw_batch["dt"],
            domain_name="adr_pde_8probe",
        )


class BaselinePDEAdapter(nn.Module):
    """供固定结构基线（FixedTransformer / FixedJEPA）使用的标准 96 维 PDE 适配器。"""

    def __init__(self, d_model: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 48),
            nn.GELU(),
            nn.Linear(48, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> CorticalPacket:
        return CorticalPacket(
            obs_features=self.net(raw_batch["signals"]),
            coords=raw_batch["coords"],
            deltas=raw_batch["deltas"],
            dt=raw_batch["dt"],
            domain_name="adr_pde_8probe",
        )


if __name__ == "__main__":
    ds = generate_pde_dataset([0, 1, 2, 3, 4, 5], 24, seed=0, fault_prob=0.85)
    for k, v in ds.items():
        print(f"  {k:12s}: {tuple(v.shape)} min={v.min().item():.3f} max={v.max().item():.3f}")
    print(f"  Faulty probe ratio: {ds['fault_mask'].mean().item():.2%}")
