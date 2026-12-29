r"""
Mycelia v0.6 双真实数据源接口：
1. COMSOL Multiphysics 5.4 离线有限元（FEM）真实仿真数据加载与采样器 (`comsol_sim/`)
2. GitHub 开源水循环 8 传感器真实工业基准集 `waico/SKAB` 只读加载器（通过环境变量 `SKAB_DATA_DIR` 或 `--skab-dir` 指定本地克隆目录）

严格遵循科研防泄露准则：
- COMSOL FEM：30 组独立有限元参数化求解轨迹按 Run 级别严格划分（前 20 组训练 / 后 10 组未见测试，绝不交叉！）
- SKAB 实测数据：按独立实验 CSV 文件严格划分训练/测试集（`anomaly-free` 按时间前后 65%/30% 切分并留 150 秒隔离带），
  且所有 8 路物理传感器仅按固定工程满量程物理单位缩放（零硬截断失真、零未来数据统计泄露！）
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from pde_world import PDE_CLASSES, PDE_CLASSES_EN, PDE_PROBE_COORDS


# ==============================================================================
# 1. 本机 COMSOL Multiphysics 5.4 真实有限元 (FEM) 探针数据加载器
# ==============================================================================

COMSOL_TIMESTAMPS = np.linspace(0.02, 0.52, 21, dtype=np.float32)

REGIME_FILE_STEMS = [
    "regime0_steady_darcy",
    "regime1_periodic_inlet",
    "regime2_adsorption_breakthrough",
    "regime3_internal_crack_leak",
    "regime4_dual_source_plume",
    "regime5_barrier_breach_shock",
]


def load_comsol_fem_pools(
    probe_csv: Path,
    train_runs_per_regime: int = 20,
) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, List[np.ndarray]]]:
    """
    解析 COMSOL 5.4 导出的 `comsol_fem_180runs_probes.csv`。
    每条 COMSOL Run 张量形状为 `[S=8, T=21, C=3]`（[u, |grad u|, du/dt]）。
    严格按 Run 序号划分为 train_pool (前 train_runs_per_regime 组) 与 test_pool (剩余未见有限元轨迹)。
    """
    runs: Dict[int, Dict] = {}
    with open(probe_csv, "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            parts = s.split(",")
            if len(parts) < 7 + 21 * 3:
                continue
            run_id = int(parts[0])
            reg_id = int(parts[1])
            probe_id = int(parts[2])
            vals = np.array([float(x) for x in parts[7 : 7 + 21 * 3]], dtype=np.float32)
            # COMSOL Data export orders: u@t0, gmag@t0, ut@t0, u@t1, gmag@t1, ut@t1, ...
            vals = vals.reshape(21, 3)
            if run_id not in runs:
                runs[run_id] = {"regime": reg_id, "arr": np.zeros((8, 21, 3), dtype=np.float32)}
            if 0 <= probe_id < 8:
                runs[run_id]["arr"][probe_id] = vals

    by_reg: Dict[int, List[np.ndarray]] = {r: [] for r in range(6)}
    for rid in sorted(runs.keys()):
        reg = runs[rid]["regime"]
        arr = runs[rid]["arr"]
        if np.isfinite(arr).all():
            by_reg[reg].append(arr)

    train_pool: Dict[int, List[np.ndarray]] = {}
    test_pool: Dict[int, List[np.ndarray]] = {}
    for reg, arr_list in by_reg.items():
        n_tr = min(train_runs_per_regime, max(1, len(arr_list) - 2))
        train_pool[reg] = arr_list[:n_tr]
        test_pool[reg] = arr_list[n_tr:]
    return train_pool, test_pool


def sample_comsol_batch(
    pool: Dict[int, List[np.ndarray]],
    class_subset: List[int],
    num_samples: int,
    rng: np.random.Generator,
    fault_prob: float = 0.0,
    noise_std: float = 0.025,
    num_steps: int = 10,
) -> Dict[str, torch.Tensor]:
    """
    从真实 COMSOL 5.4 FEM 轨迹池中采样不规则连续时间窗口（10 步 / 21 步），
    施加 360° 空间流向随机旋转与可选 1~2 坏探头故障注入。
    """
    S = 8
    labels = np.array([class_subset[i % len(class_subset)] for i in range(num_samples)], dtype=np.int64)
    rng.shuffle(labels)

    signals = np.zeros((num_samples, S, num_steps, 3), dtype=np.float32)
    coords = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    deltas = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    dts = np.zeros((num_samples, S, num_steps, 1), dtype=np.float32)
    fault_mask = np.zeros((num_samples, S), dtype=np.float32)

    for i in range(num_samples):
        cls = int(labels[i])
        arr_list = pool[cls]
        base = arr_list[int(rng.integers(0, len(arr_list)))]  # [8, 21, 3]

        # 不规则单调抽取 10 个真实 COMSOL 瞬态时间戳，考验 CfC 连续时间器官
        t_idx = np.sort(rng.choice(np.arange(0, 21), size=num_steps, replace=False))
        dt_vals = np.diff(COMSOL_TIMESTAMPS[t_idx], prepend=max(0.0, COMSOL_TIMESTAMPS[t_idx[0]] - 0.025))
        dt_norm = np.clip(dt_vals / 0.05, 0.25, 4.0).astype(np.float32)

        sig = base[:, t_idx, :].copy()  # [8, 10, 3]
        sig[:, :, 0] = np.clip(sig[:, :, 0], -0.2, 3.0)
        sig[:, :, 1] = np.tanh(sig[:, :, 1] * 0.65)
        sig[:, :, 2] = np.tanh(sig[:, :, 2] * 0.45)

        if noise_std > 0:
            sig = sig + rng.normal(0.0, noise_std, sig.shape).astype(np.float32)

        if fault_prob > 0 and rng.random() < fault_prob:
            n_bad = 2 if (fault_prob >= 0.8 and rng.random() < 0.55) else 1
            bad_ids = rng.choice(S, size=n_bad, replace=False)
            for bid in bad_ids:
                fault_mask[i, bid] = 1.0
                fmode = int(rng.integers(0, 3))
                if fmode == 0:
                    sig[bid, :, 0] = rng.choice([-2.5, 2.8]) + rng.normal(0, 0.15, num_steps)
                    sig[bid, :, 1] = 1.8
                    sig[bid, :, 2] = rng.normal(0, 1.0, num_steps)
                elif fmode == 1:
                    sig[bid] = rng.normal(0.0, 2.1, (num_steps, 3)).astype(np.float32)
                else:
                    sig[bid] = -2.0 * sig[bid] + rng.uniform(1.3, 2.3, (num_steps, 3)).astype(np.float32)

        # 任意 360° 空间流向随机旋转探针参考系
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float32)
        p_rot = PDE_PROBE_COORDS @ R.T + rng.normal(0.0, 0.018, (S, 2)).astype(np.float32)

        signals[i] = sig
        coords[i] = np.repeat(p_rot[:, None, :], num_steps, axis=1)
        deltas[i, :, 1:, 0] = sig[:, 1:, 0] - sig[:, :-1, 0]
        deltas[i, :, 1:, 1] = sig[:, 1:, 1] - sig[:, :-1, 1]
        dts[i] = np.repeat(dt_norm[None, :, None], S, axis=0)

    return {
        "signals": torch.from_numpy(signals),
        "coords": torch.from_numpy(coords),
        "deltas": torch.from_numpy(deltas),
        "dt": torch.from_numpy(dts),
        "labels": torch.from_numpy(labels),
        "fault_mask": torch.from_numpy(fault_mask),
    }


def render_comsol_fem_snapshots(comsol_dir: Path, out_png: Path) -> None:
    """直接读取 COMSOL 5.4 导出的 6 张 33x33 真实有限元网格 CSV 并渲染物理云图 + 8 探针位置。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    era_tags = [
        "Era 1 (正常运营)", "Era 1 (正常运营)",
        "Era 2 (演变工况)", "Era 2 (演变工况)",
        "Era 3 (高危事故)", "Era 3 (高危事故)",
    ]

    for idx, ax in enumerate(axes.flat):
        csv_fp = comsol_dir / f"comsol_grid_{REGIME_FILE_STEMS[idx]}.csv"
        xs, ys, us = [], [], []
        with open(csv_fp, "r", encoding="utf-8-sig") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("%"):
                    continue
                parts = s.split(",")
                if len(parts) >= 3:
                    xs.append(float(parts[0]))
                    ys.append(float(parts[1]))
                    us.append(float(parts[2]))
        ux = np.sort(np.unique(np.round(xs, 6)))
        uy = np.sort(np.unique(np.round(ys, 6)))
        grid = np.zeros((len(uy), len(ux)), dtype=np.float32)
        ix_map = {v: k for k, v in enumerate(ux)}
        iy_map = {v: k for k, v in enumerate(uy)}
        for x, y, u in zip(xs, ys, us):
            grid[iy_map[round(y, 6)], ix_map[round(x, 6)]] = max(0.0, u)

        vmax = max(0.55, float(np.percentile(grid, 99.8)))
        im = ax.imshow(grid, origin="lower", extent=[-1, 1, -1, 1], cmap="turbo", vmin=0.0, vmax=vmax, interpolation="bilinear")
        ax.scatter(PDE_PROBE_COORDS[:, 0], PDE_PROBE_COORDS[:, 1], s=55, c="#ffffff", edgecolor="#0f172a", linewidth=1.4, zorder=5)
        for pid, (px, py) in enumerate(PDE_PROBE_COORDS):
            ax.text(
                px + 0.06, py + 0.05, f"P{pid+1}", color="#ffffff", fontsize=7.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="#0f172a", alpha=0.68, edgecolor="none"),
            )
        ax.set_title(f"{era_tags[idx]}\n{PDE_CLASSES[idx]} ({PDE_CLASSES_EN[idx]})", fontsize=10.0, fontweight="bold", color="#0f172a")
        ax.set_xlabel("COMSOL X (m)", fontsize=8.5)
        ax.set_ylabel("COMSOL Y (m)", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("FEM 解场 u(x,y)", fontsize=8)

    fig.suptitle(
        "Mycelia v0.6 本机 COMSOL Multiphysics 5.4 真实有限元 (FEM) 6 工况稳态/瞬态场与 8 探针实景",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, facecolor="#ffffff", dpi=180)
    plt.close(fig)


# ==============================================================================
# 2. GitHub 开源水循环 8 传感器真实工业基准集 `waico/SKAB` 只读加载器
# ==============================================================================

SKAB_SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]

SKAB_CLASSES = [
    "高流量正常稳态 (Normal Loop)",          # Era 1 (0)
    "泵体转子与流体异常 (Pump/Rotor Other)",  # Era 1 (1)
    "出口阀节流堵塞 (Valve-1 Outlet)",        # Era 2 (2)
    "入口阀空化受限 (Valve-2 Inlet)",         # Era 2 (3)
]

# 8 路物理传感器固定工程标称中心与量程（g, g, A, Bar, °C, °C, V, L/min），无未来泄露、无平顶截断失真
SKAB_PHYS_CENTER = np.array([0.15, 0.15, 1.80, 0.10, 80.0, 26.5, 229.0, 80.0], dtype=np.float32)
SKAB_PHYS_SCALE  = np.array([0.15, 0.15, 1.00, 0.30, 12.0,  2.5,  15.0, 50.0], dtype=np.float32)

# 8 传感器沿水循环管路拓扑排布坐标（单位圆环，保留真实物理相邻顺序）
SKAB_RING_COORDS = np.array([
    [math.cos(2.0 * math.pi * k / 8.0), math.sin(2.0 * math.pi * k / 8.0)]
    for k in range(8)
], dtype=np.float32)


def _extract_contiguous_segments(df: pd.DataFrame, anomaly_only: bool) -> List[np.ndarray]:
    mat = df[SKAB_SENSORS].to_numpy(dtype=np.float32)
    if not anomaly_only:
        return [mat]
    mask = df["anomaly"].to_numpy(dtype=np.int32) == 1
    segs = []
    start = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif (not flag) and start is not None:
            if idx - start >= 24:
                segs.append(mat[start:idx])
            start = None
    if start is not None and len(mask) - start >= 24:
        segs.append(mat[start:])
    return segs


def load_skab_hydraulic_pools(
    skab_data_dir: Path | None = None,
) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, List[np.ndarray]], np.ndarray, np.ndarray]:
    """
    只读加载 `waico/SKAB`（GPL-3.0，本仓库不附带该数据集，需用户单独克隆）。
    严格按独立实验 CSV 文件划分训练集与未见测试集；传感器采用物理满量程归一化（保留真实物理量差，无平顶截断）。
    纪元划分（符合真实水力物理机制）：
      Era 1（高流量泵循环运行）: Class 0 = Normal (anomaly-free), Class 1 = Pump/Rotor/Fluid Fault (other)
      Era 2（阀门节流突变工况）: Class 2 = Valve-1 Outlet (valve1), Class 3 = Valve-2 Inlet (valve2)
    """
    if skab_data_dir is None:
        skab_data_dir = Path(os.environ.get("SKAB_DATA_DIR", "./external_data/SKAB/data"))
    skab_data_dir = Path(skab_data_dir)
    if not (skab_data_dir / "anomaly-free").exists():
        raise FileNotFoundError(
            f"SKAB dataset directory not found: {skab_data_dir}\n"
            "Please clone https://github.com/waico/SKAB into ./external_data/SKAB "
            "or pass --skab-dir /path/to/SKAB/data"
        )
    def _phys_scale(arr: np.ndarray) -> np.ndarray:
        return ((arr - SKAB_PHYS_CENTER[None, :]) / SKAB_PHYS_SCALE[None, :]).astype(np.float32)

    # Class 0: anomaly-free (前 65% 训练，留 150s 隔离带，后 30% 未见测试)
    df_norm = pd.read_csv(skab_data_dir / "anomaly-free" / "anomaly-free.csv", sep=";")
    mat_norm = df_norm[SKAB_SENSORS].to_numpy(dtype=np.float32)
    n0 = len(mat_norm)
    tr_end = int(n0 * 0.65)
    te_start = tr_end + 150

    train_pool: Dict[int, List[np.ndarray]] = {0: [_phys_scale(mat_norm[:tr_end])], 1: [], 2: [], 3: []}
    test_pool: Dict[int, List[np.ndarray]] = {0: [_phys_scale(mat_norm[te_start:])], 1: [], 2: [], 3: []}

    # Class 1 (other: 14 个独立实验文件 -> 严格按文件隔三留一划分：10 训练 / 4 未见测试)
    oth_files = sorted((skab_data_dir / "other").glob("*.csv"), key=lambda p: int(p.stem))
    for idx, fp in enumerate(oth_files):
        segs = [_phys_scale(s) for s in _extract_contiguous_segments(pd.read_csv(fp, sep=";"), anomaly_only=True)]
        if idx % 3 == 2:
            test_pool[1].extend(segs)
        else:
            train_pool[1].extend(segs)

    # Class 2 (valve1: 16 个独立实验文件 -> 严格按文件隔三留一划分：11 训练 / 5 未见测试)
    v1_files = sorted((skab_data_dir / "valve1").glob("*.csv"), key=lambda p: int(p.stem))
    for idx, fp in enumerate(v1_files):
        segs = [_phys_scale(s) for s in _extract_contiguous_segments(pd.read_csv(fp, sep=";"), anomaly_only=True)]
        if idx % 3 == 2:
            test_pool[2].extend(segs)
        else:
            train_pool[2].extend(segs)

    # Class 3 (valve2: 4 个独立实验文件 -> 3 训练 / 1 未见测试)
    v2_files = sorted((skab_data_dir / "valve2").glob("*.csv"), key=lambda p: int(p.stem))
    for idx, fp in enumerate(v2_files):
        segs = [_phys_scale(s) for s in _extract_contiguous_segments(pd.read_csv(fp, sep=";"), anomaly_only=True)]
        if idx == 2:
            test_pool[3].extend(segs)
        else:
            train_pool[3].extend(segs)

    return train_pool, test_pool, SKAB_PHYS_CENTER, SKAB_PHYS_SCALE


def sample_skab_batch(
    pool: Dict[int, List[np.ndarray]],
    class_subset: List[int],
    num_samples: int,
    rng: np.random.Generator,
    fault_prob: float = 0.0,
    num_steps: int = 10,
) -> Dict[str, torch.Tensor]:
    """
    从真实 `waico/SKAB` 水循环台架连续段抽取 8 传感器动态时窗（带不规则步长 1~2s 抽样）。
    每个传感器打包 3 通道：[标准化实时值, 一阶时间差分, 相对窗口起点漂移]。
    """
    S = 8
    labels = np.array([class_subset[i % len(class_subset)] for i in range(num_samples)], dtype=np.int64)
    rng.shuffle(labels)

    signals = np.zeros((num_samples, S, num_steps, 3), dtype=np.float32)
    coords = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    deltas = np.zeros((num_samples, S, num_steps, 2), dtype=np.float32)
    dts = np.zeros((num_samples, S, num_steps, 1), dtype=np.float32)
    fault_mask = np.zeros((num_samples, S), dtype=np.float32)

    for i in range(num_samples):
        cls = int(labels[i])
        segs = pool[cls]
        seg = segs[int(rng.integers(0, len(segs)))]  # [L, 8]
        L = len(seg)
        span = min(L - 1, num_steps * 2)
        st = int(rng.integers(0, max(1, L - span)))
        rel_idx = np.sort(rng.choice(np.arange(0, span), size=num_steps, replace=False))
        t_idx = st + rel_idx
        dt_vals = np.diff(t_idx, prepend=max(0, t_idx[0] - 1)).astype(np.float32)

        raw_w = seg[t_idx].T  # [8, 10]
        diff_w = np.zeros_like(raw_w)
        diff_w[:, 1:] = (raw_w[:, 1:] - raw_w[:, :-1]) / np.maximum(dt_vals[1:], 1.0)[None, :]
        drift_w = raw_w - raw_w[:, :1]

        # 软对数压缩保留完整高/低流量物理对比度与细微温差/压差（绝不截断平顶！）
        val_c = np.sign(raw_w) * np.log1p(np.abs(raw_w))
        sig = np.stack([val_c, np.tanh(diff_w * 1.5), np.tanh(drift_w * 1.2)], axis=-1).astype(np.float32)

        if fault_prob > 0 and rng.random() < fault_prob:
            n_bad = 2 if (fault_prob >= 0.8 and rng.random() < 0.45) else 1
            bad_ids = rng.choice(S, size=n_bad, replace=False)
            for bid in bad_ids:
                fault_mask[i, bid] = 1.0
                sig[bid] = rng.normal(0.0, 2.2, (num_steps, 3)).astype(np.float32)

        signals[i] = sig
        coords[i] = np.repeat(SKAB_RING_COORDS[:, None, :], num_steps, axis=1)
        deltas[i, :, 1:, 0] = sig[:, 1:, 0] - sig[:, :-1, 0]
        deltas[i, :, 1:, 1] = sig[:, 1:, 1] - sig[:, :-1, 1]
        dts[i] = np.repeat((dt_vals / 2.0)[None, :, None], S, axis=0)

    return {
        "signals": torch.from_numpy(signals),
        "coords": torch.from_numpy(coords),
        "deltas": torch.from_numpy(deltas),
        "dt": torch.from_numpy(dts),
        "labels": torch.from_numpy(labels),
        "fault_mask": torch.from_numpy(fault_mask),
    }
