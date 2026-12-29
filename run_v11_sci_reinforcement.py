"""
Mycelia-Lite v1.1 — Top-Tier SCI Q1 Statistical Reinforcement Suite.

Runs three reviewer-critical validations on RTX 5060 GPU (or CPU):
  1. 5-Seed Statistical Benchmark (mean ± std across seeds 2026..2030) on BOTH:
     - Track A: Genuine COMSOL Multiphysics 5.4 FEM (60 held-out unseen runs, 3 eras, 200 steps)
     - Track B: GitHub waico/SKAB Real Water-Circulation 8-Sensor Testbed (held-out CSVs, 2 eras, 140 steps)
     Comparing 5 replay-free models head-to-head on identical streams:
       * Mycelia-Lite (Ours — 100% boundary-free, 100% task-ID-free, 100% replay-free)
       * EWC-Transformer (Kirkpatrick et al., PNAS 2017 — granted oracle era boundaries for Fisher snapshot!)
       * LwF-Transformer (Li & Hoiem, IEEE TPAMI 2018 — granted oracle era boundaries for teacher distillation!)
       * FixedTransformer (Naive fine-tuning)
       * FixedJEPA (Naive fine-tuning)
  2. Hyperparameter Sensitivity Analysis on COMSOL 5.4 FEM: surprise_base ∈ {0.95, 1.15, 1.35}
  3. Edge Inference Latency Benchmark (GPU & CPU, B=1 single-sample & B=32 batch, median/p95 ms/sample)

Exports:
  - v11_sci_reinforcement_summary.json
  - v11_comsol_5seed_curves.csv  (mean ± std trajectories across 5 seeds)
  - v11_skab_5seed_curves.csv    (mean ± std trajectories across 5 seeds)
  - v11_model_comparison_bars.csv (summary table for Origin 2024 grouped bar + error-bar chart)
  - origin_v11_spec.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mycelia_brain import FixedJEPABaseline, FixedTransformerBaseline
from mycelia_lite import MyceliaLiteBrain
from pde_world import BaselinePDEAdapter, PDESensorStem
from v06_real_worlds import (
    load_comsol_fem_pools,
    load_skab_hydraulic_pools,
    sample_comsol_batch,
    sample_skab_batch,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_dev(batch: Dict[str, torch.Tensor], dev: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(dev) for k, v in batch.items()}


@torch.no_grad()
def eval_acc(model: nn.Module, test_ds: Dict[str, torch.Tensor], dev: torch.device) -> float:
    model.eval()
    inp = {k: v.to(dev) for k, v in test_ds.items() if k not in ("labels", "fault_mask")}
    y = test_ds["labels"].to(dev)
    out = model(inp)
    preds = out["preds"] if "preds" in out else out["logits"].argmax(dim=-1)
    return float((preds == y).float().mean().item()) * 100.0


class EWCWrapper:
    """
    Elastic Weight Consolidation (Kirkpatrick et al., PNAS 2017) on FixedTransformerBaseline.
    Granted oracle era-boundary notifications to consolidate diagonal empirical Fisher weights
    from the departing era's stream (100% replay-free).
    """

    def __init__(self, model: nn.Module, lr: float = 2.2e-3, ewc_lambda: float = 250.0):
        self.model = model
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        self.ewc_lambda = ewc_lambda
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor: Dict[str, torch.Tensor] = {}

    def consolidate(self, batches_gpu: List[Dict[str, torch.Tensor]]) -> None:
        self.model.eval()
        cur_f = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}
        n_total = 0
        for b in batches_gpu:
            self.model.zero_grad(set_to_none=True)
            inp = {k: v for k, v in b.items() if k not in ("labels", "fault_mask")}
            logits = self.model(inp)["logits"]
            loss = F.cross_entropy(logits, b["labels"])
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    cur_f[n] += p.grad.detach().pow(2)
            n_total += 1
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                f_avg = cur_f[n] / max(1, n_total)
                if n in self.fisher:
                    self.fisher[n] = self.fisher[n] + f_avg
                else:
                    self.fisher[n] = f_avg
                self.anchor[n] = p.detach().clone()

    def train_step(self, batch_gpu: Dict[str, torch.Tensor], inner_steps: int = 5) -> None:
        self.model.train()
        inp = {k: v for k, v in batch_gpu.items() if k not in ("labels", "fault_mask")}
        y = batch_gpu["labels"]
        for _ in range(inner_steps):
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(inp)["logits"], y, label_smoothing=0.04)
            if self.fisher:
                pen = torch.tensor(0.0, device=y.device)
                for n, p in self.model.named_parameters():
                    if n in self.fisher:
                        pen = pen + (self.fisher[n] * (p - self.anchor[n]).pow(2)).sum()
                loss = loss + 0.5 * self.ewc_lambda * pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()


class LwFWrapper:
    """
    Learning without Forgetting (Li & Hoiem, IEEE TPAMI 2018) on FixedTransformerBaseline.
    Granted oracle era-boundary notifications to snapshot a frozen teacher model and distill
    prior-era soft logits on incoming data (100% replay-free).
    """

    def __init__(self, model: nn.Module, lr: float = 2.2e-3, distill_lambda: float = 2.0, temp: float = 2.0):
        self.model = model
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        self.distill_lambda = distill_lambda
        self.temp = temp
        self.teacher: Optional[nn.Module] = None
        self.old_classes: List[int] = []

    def snapshot_teacher(self, seen_classes: List[int]) -> None:
        self.teacher = copy.deepcopy(self.model)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.old_classes = sorted(set(seen_classes))

    def train_step(self, batch_gpu: Dict[str, torch.Tensor], inner_steps: int = 5) -> None:
        self.model.train()
        inp = {k: v for k, v in batch_gpu.items() if k not in ("labels", "fault_mask")}
        y = batch_gpu["labels"]
        for _ in range(inner_steps):
            self.opt.zero_grad(set_to_none=True)
            logits = self.model(inp)["logits"]
            loss = F.cross_entropy(logits, y, label_smoothing=0.04)
            if self.teacher is not None and self.old_classes:
                with torch.no_grad():
                    t_logits = self.teacher(inp)["logits"][:, self.old_classes]
                s_logits = logits[:, self.old_classes]
                T = self.temp
                kd = F.kl_div(
                    F.log_softmax(s_logits / T, dim=-1),
                    F.softmax(t_logits / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
                loss = loss + self.distill_lambda * kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()


def train_naive_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    batch_gpu: Dict[str, torch.Tensor],
    inner_steps: int = 5,
    is_jepa: bool = False,
) -> None:
    model.train()
    inp = {k: v for k, v in batch_gpu.items() if k not in ("labels", "fault_mask")}
    y = batch_gpu["labels"]
    for _ in range(inner_steps):
        opt.zero_grad(set_to_none=True)
        out = model(inp)
        loss = F.cross_entropy(out["logits"], y, label_smoothing=0.04)
        if is_jepa:
            loss = loss + 0.35 * model.jepa_loss(inp)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if is_jepa:
            model.update_target(0.985)


def run_comsol_one_seed(
    seed: int,
    train_pool: Dict,
    test_pool: Dict,
    dev: torch.device,
    eval_steps: List[int],
    surprise_base: float = 1.15,
    run_baselines: bool = True,
) -> Dict:
    set_seed(seed)
    rng_tr = np.random.default_rng(seed)
    rng_te = np.random.default_rng(seed + 7000)

    te_e1 = sample_comsol_batch(test_pool, [0, 1], 240, rng_te, fault_prob=0.0)
    te_e2 = sample_comsol_batch(test_pool, [2, 3], 240, rng_te, fault_prob=0.0)
    te_e3 = sample_comsol_batch(test_pool, [4, 5], 240, rng_te, fault_prob=0.0)
    te_flt = sample_comsol_batch(test_pool, [0, 1, 2, 3, 4, 5], 480, rng_te, fault_prob=0.90)

    mycelia = MyceliaLiteBrain(
        shared_stem=PDESensorStem(d_stem=32),
        d_stem=32,
        d_model=48,
        num_total_classes=6,
        device=dev,
        surprise_base=surprise_base,
        mitosis_overflow=1.35,
        min_dev_age=14,
        competence_thresh=0.80,
        mitosis_cooldown=14,
        max_columns=8,
    )

    models_base = {}
    if run_baselines:
        tf_m = FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(dev)
        jp_m = FixedJEPABaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(dev)
        ewc_m = EWCWrapper(FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(dev))
        lwf_m = LwFWrapper(FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(dev))
        models_base = {
            "tf": (tf_m, torch.optim.AdamW(tf_m.parameters(), lr=2.2e-3, weight_decay=1e-2)),
            "jepa": (jp_m, torch.optim.AdamW(jp_m.parameters(), lr=2.2e-3, weight_decay=1e-2)),
            "ewc": ewc_m,
            "lwf": lwf_m,
        }

    eval_set = set(eval_steps)
    curve: Dict[int, Dict[str, float]] = {}
    recent_era_batches: List[Dict[str, torch.Tensor]] = []
    prev_era = 1

    for step in range(1, 201):
        era, cls = (1, [0, 1]) if step <= 66 else ((2, [2, 3]) if step <= 133 else (3, [4, 5]))

        # Oracle era boundary notification granted ONLY to EWC & LwF (Mycelia gets ZERO boundary signals!)
        if run_baselines and era != prev_era:
            models_base["ewc"].consolidate(recent_era_batches[-8:])
            seen_prev = [0, 1] if prev_era == 1 else [0, 1, 2, 3]
            models_base["lwf"].snapshot_teacher(seen_prev)
            recent_era_batches.clear()
            prev_era = era

        b_tr = to_dev(sample_comsol_batch(train_pool, cls, 48, rng_tr, fault_prob=0.0), dev)
        b_u = to_dev(sample_comsol_batch(train_pool, cls, 48, rng_tr, fault_prob=0.0), dev)
        if run_baselines:
            recent_era_batches.append(b_tr)
            if len(recent_era_batches) > 8:
                recent_era_batches.pop(0)

        inp_l = {k: v for k, v in b_tr.items() if k not in ("labels", "fault_mask")}
        inp_u = {k: v for k, v in b_u.items() if k not in ("labels", "fault_mask")}

        info = mycelia.live_one_step(step, inp_u, inp_l, b_tr["labels"], inner_steps=5)
        if run_baselines:
            train_naive_step(models_base["tf"][0], models_base["tf"][1], b_tr, 5, is_jepa=False)
            train_naive_step(models_base["jepa"][0], models_base["jepa"][1], b_tr, 5, is_jepa=True)
            models_base["ewc"].train_step(b_tr, 5)
            models_base["lwf"].train_step(b_tr, 5)

        if step in eval_set:
            seen_ds = [te_e1] if era == 1 else ([te_e1, te_e2] if era == 2 else [te_e1, te_e2, te_e3])
            m_e1 = eval_acc(mycelia, te_e1, dev)
            m_e2 = eval_acc(mycelia, te_e2, dev) if era >= 2 else 0.0
            m_e3 = eval_acc(mycelia, te_e3, dev) if era >= 3 else 0.0
            rec = {
                "mycelia_avg": float(np.mean([m_e1, m_e2, m_e3][:era])),
                "mycelia_e1": m_e1,
                "mycelia_e2": m_e2,
                "mycelia_e3": m_e3,
                "mycelia_flt": eval_acc(mycelia, te_flt, dev),
                "num_cols": info["num_columns"],
                "params": info["total_params"],
            }
            if run_baselines:
                rec["tf_avg"] = float(np.mean([eval_acc(models_base["tf"][0], d, dev) for d in seen_ds]))
                rec["jepa_avg"] = float(np.mean([eval_acc(models_base["jepa"][0], d, dev) for d in seen_ds]))
                rec["ewc_avg"] = float(np.mean([eval_acc(models_base["ewc"].model, d, dev) for d in seen_ds]))
                rec["lwf_avg"] = float(np.mean([eval_acc(models_base["lwf"].model, d, dev) for d in seen_ds]))
                if step == 200:
                    rec["tf_flt"] = eval_acc(models_base["tf"][0], te_flt, dev)
                    rec["jepa_flt"] = eval_acc(models_base["jepa"][0], te_flt, dev)
                    rec["ewc_flt"] = eval_acc(models_base["ewc"].model, te_flt, dev)
                    rec["lwf_flt"] = eval_acc(models_base["lwf"].model, te_flt, dev)
                    rec["ewc_e1"] = eval_acc(models_base["ewc"].model, te_e1, dev)
                    rec["ewc_e2"] = eval_acc(models_base["ewc"].model, te_e2, dev)
                    rec["ewc_e3"] = eval_acc(models_base["ewc"].model, te_e3, dev)
                    rec["lwf_e1"] = eval_acc(models_base["lwf"].model, te_e1, dev)
                    rec["lwf_e2"] = eval_acc(models_base["lwf"].model, te_e2, dev)
                    rec["lwf_e3"] = eval_acc(models_base["lwf"].model, te_e3, dev)
            curve[step] = rec

    return {
        "seed": seed,
        "mitosis_steps": [e["step"] for e in mycelia.mitosis_events],
        "final": curve[200],
        "curve": curve,
    }


def run_skab_one_seed(
    seed: int,
    train_pool: Dict,
    test_pool: Dict,
    dev: torch.device,
    eval_steps: List[int],
) -> Dict:
    set_seed(seed)
    rng_tr = np.random.default_rng(seed)
    rng_te = np.random.default_rng(seed + 5000)

    te_e1 = sample_skab_batch(test_pool, [0, 1], 320, rng_te, fault_prob=0.0)
    te_e2 = sample_skab_batch(test_pool, [2, 3], 320, rng_te, fault_prob=0.0)
    te_flt = sample_skab_batch(test_pool, [0, 1, 2, 3], 400, rng_te, fault_prob=0.85)

    mycelia = MyceliaLiteBrain(
        shared_stem=PDESensorStem(d_stem=32),
        d_stem=32,
        d_model=48,
        num_total_classes=4,
        device=dev,
        surprise_base=1.45,
        mitosis_overflow=1.65,
        min_dev_age=18,
        competence_thresh=0.76,
        mitosis_cooldown=18,
        max_columns=6,
    )
    tf_m = FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=4).to(dev)
    jp_m = FixedJEPABaseline(BaselinePDEAdapter(96), d_model=96, num_classes=4).to(dev)
    opt_tf = torch.optim.AdamW(tf_m.parameters(), lr=2.2e-3, weight_decay=1e-2)
    opt_jp = torch.optim.AdamW(jp_m.parameters(), lr=2.2e-3, weight_decay=1e-2)
    ewc_m = EWCWrapper(FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=4).to(dev))
    lwf_m = LwFWrapper(FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=4).to(dev))

    eval_set = set(eval_steps)
    curve: Dict[int, Dict[str, float]] = {}
    recent_era_batches: List[Dict[str, torch.Tensor]] = []
    e1_pre_split = 0.0

    for step in range(1, 141):
        era, cls = (1, [0, 1]) if step <= 70 else (2, [2, 3])
        if step == 71:
            e1_pre_split = eval_acc(mycelia, te_e1, dev)
            ewc_m.consolidate(recent_era_batches[-8:])
            lwf_m.snapshot_teacher([0, 1])
            recent_era_batches.clear()

        b_tr = to_dev(sample_skab_batch(train_pool, cls, 48, rng_tr, fault_prob=0.0), dev)
        b_u = to_dev(sample_skab_batch(train_pool, cls, 48, rng_tr, fault_prob=0.0), dev)
        recent_era_batches.append(b_tr)
        if len(recent_era_batches) > 8:
            recent_era_batches.pop(0)

        inp_l = {k: v for k, v in b_tr.items() if k not in ("labels", "fault_mask")}
        inp_u = {k: v for k, v in b_u.items() if k not in ("labels", "fault_mask")}

        info = mycelia.live_one_step(step, inp_u, inp_l, b_tr["labels"], inner_steps=5)
        train_naive_step(tf_m, opt_tf, b_tr, 5, is_jepa=False)
        train_naive_step(jp_m, opt_jp, b_tr, 5, is_jepa=True)
        ewc_m.train_step(b_tr, 5)
        lwf_m.train_step(b_tr, 5)

        if step in eval_set:
            seen_ds = [te_e1] if era == 1 else [te_e1, te_e2]
            m_e1 = eval_acc(mycelia, te_e1, dev)
            m_e2 = eval_acc(mycelia, te_e2, dev) if era >= 2 else 0.0
            rec = {
                "mycelia_avg": m_e1 if era == 1 else 0.5 * (m_e1 + m_e2),
                "mycelia_e1": m_e1,
                "mycelia_e2": m_e2,
                "mycelia_flt": eval_acc(mycelia, te_flt, dev),
                "tf_avg": float(np.mean([eval_acc(tf_m, d, dev) for d in seen_ds])),
                "jepa_avg": float(np.mean([eval_acc(jp_m, d, dev) for d in seen_ds])),
                "ewc_avg": float(np.mean([eval_acc(ewc_m.model, d, dev) for d in seen_ds])),
                "lwf_avg": float(np.mean([eval_acc(lwf_m.model, d, dev) for d in seen_ds])),
                "num_cols": info["num_columns"],
                "params": info["total_params"],
            }
            if step == 140:
                rec["e1_forgetting"] = max(0.0, e1_pre_split - m_e1)
                rec["tf_flt"] = eval_acc(tf_m, te_flt, dev)
                rec["jepa_flt"] = eval_acc(jp_m, te_flt, dev)
                rec["ewc_flt"] = eval_acc(ewc_m.model, te_flt, dev)
                rec["lwf_flt"] = eval_acc(lwf_m.model, te_flt, dev)
                rec["ewc_e1"] = eval_acc(ewc_m.model, te_e1, dev)
                rec["ewc_e2"] = eval_acc(ewc_m.model, te_e2, dev)
                rec["lwf_e1"] = eval_acc(lwf_m.model, te_e1, dev)
                rec["lwf_e2"] = eval_acc(lwf_m.model, te_e2, dev)
            curve[step] = rec

    return {
        "seed": seed,
        "mitosis_steps": [e["step"] for e in mycelia.mitosis_events],
        "final": curve[140],
        "curve": curve,
    }


@torch.no_grad()
def benchmark_latency(dev: torch.device) -> Dict:
    """Measure real-time edge inference latency (ms/sample) on both GPU and CPU."""
    results: Dict[str, Dict] = {}

    # Build 3-column grown Mycelia-Lite + FixedTransformer + FixedJEPA
    def _make_models(target_dev: torch.device):
        my = MyceliaLiteBrain(PDESensorStem(32), d_stem=32, d_model=48, num_total_classes=6, device=target_dev)
        # Grow to 3 columns to measure full grown deployment latency!
        for _ in range(2):
            my._spontaneous_mitosis(step=1, trigger_s=5.0)
        my.eval()
        tf = FixedTransformerBaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(target_dev).eval()
        jp = FixedJEPABaseline(BaselinePDEAdapter(96), d_model=96, num_classes=6).to(target_dev).eval()
        return {"Mycelia-Lite (3 cols, 202K)": my, "FixedTransformer (231K)": tf, "FixedJEPA (620K)": jp}

    for dev_name, target_dev in ([("GPU", dev)] if dev.type == "cuda" else []) + [("CPU", torch.device("cpu"))]:
        models = _make_models(target_dev)
        results[dev_name] = {}
        for batch_sz in (1, 32):
            dummy = {
                "signals": torch.randn(batch_sz, 8, 10, 3, device=target_dev),
                "coords": torch.randn(batch_sz, 8, 10, 2, device=target_dev),
                "deltas": torch.randn(batch_sz, 8, 10, 2, device=target_dev),
                "dt": torch.ones(batch_sz, 8, 10, 1, device=target_dev),
            }
            results[dev_name][f"B={batch_sz}"] = {}
            n_iters = 120 if dev_name == "GPU" else 60
            for m_name, model in models.items():
                for _ in range(15):
                    _ = model(dummy)
                if target_dev.type == "cuda":
                    torch.cuda.synchronize()
                times_ms = []
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    _ = model(dummy)
                    if target_dev.type == "cuda":
                        torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                arr = np.array(times_ms)
                results[dev_name][f"B={batch_sz}"][m_name] = {
                    "median_batch_ms": round(float(np.median(arr)), 3),
                    "p95_batch_ms": round(float(np.percentile(arr, 95)), 3),
                    "per_sample_ms": round(float(np.median(arr)) / batch_sz, 4),
                    "params": sum(p.numel() for p in model.parameters()),
                }
    return results


def agg_stats(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 2), "std": round(float(a.std(ddof=0)), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Mycelia v1.1 SCI Q1 5-Seed + EWC/LwF + Sensitivity + Latency Suite")
    parser.add_argument("--skab-dir", type=str, default=None, help="Path to cloned waico/SKAB/data directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    args = parser.parse_args()

    t_global = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent
    seeds = args.seeds

    print("=" * 80)
    print(f"Mycelia-Lite v1.1 SCI Q1 Statistical Suite | GPU: {torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU'}")
    print(f"Seeds: {seeds} | Baselines: Mycelia-Lite vs EWC (Oracle Boundary) vs LwF (Oracle Boundary) vs FixedTF vs FixedJEPA")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # 1. Track A: COMSOL 5.4 FEM 5-Seed Benchmark
    # --------------------------------------------------------------------------
    comsol_csv = root / "comsol_sim" / "comsol_fem_180runs_probes.csv"
    c_tr, c_te = load_comsol_fem_pools(comsol_csv, train_runs_per_regime=20)
    comsol_eval_steps = sorted(set(list(range(1, 201, 10)) + [66, 67, 68, 133, 134, 135, 200]))

    print("\n[1/4] Track A — Genuine COMSOL 5.4 FEM (5 Seeds × 200 Steps × 5 Models)")
    comsol_runs = []
    for sd in seeds:
        ts = time.time()
        res = run_comsol_one_seed(sd, c_tr, c_te, dev, comsol_eval_steps, surprise_base=1.15, run_baselines=True)
        comsol_runs.append(res)
        f = res["final"]
        print(
            f"  Seed {sd} ({time.time()-ts:4.1f}s) | Mitosis={res['mitosis_steps']} ({f['params']//1000}K) | "
            f"Mycelia={f['mycelia_avg']:5.1f}% (Flt={f['mycelia_flt']:5.1f}%) | "
            f"EWC={f['ewc_avg']:5.1f}% | LwF={f['lwf_avg']:5.1f}% | TF={f['tf_avg']:5.1f}% | JEPA={f['jepa_avg']:5.1f}%"
        )

    # Write 5-seed mean±std curves for COMSOL
    with open(root / "v11_comsol_5seed_curves.csv", "w", newline="", encoding="utf-8") as fp:
        fields = [
            "Step", "Mycelia_Mean", "Mycelia_Std", "EWC_Mean", "EWC_Std",
            "LwF_Mean", "LwF_Std", "FixedTF_Mean", "FixedTF_Std",
            "FixedJEPA_Mean", "FixedJEPA_Std", "Mycelia_Fault_Mean", "Mycelia_Fault_Std",
        ]
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for st in comsol_eval_steps:
            row = {"Step": st}
            for col_prefix, key in [
                ("Mycelia", "mycelia_avg"), ("EWC", "ewc_avg"), ("LwF", "lwf_avg"),
                ("FixedTF", "tf_avg"), ("FixedJEPA", "jepa_avg"), ("Mycelia_Fault", "mycelia_flt"),
            ]:
                s = agg_stats([r["curve"][st][key] for r in comsol_runs])
                row[f"{col_prefix}_Mean"] = s["mean"]
                row[f"{col_prefix}_Std"] = s["std"]
            w.writerow(row)

    # --------------------------------------------------------------------------
    # 2. Track B: waico/SKAB 5-Seed Benchmark
    # --------------------------------------------------------------------------
    skab_cand = Path(args.skab_dir) if args.skab_dir else Path(os.environ.get("SKAB_DATA_DIR", str(root / "external_data" / "SKAB" / "data")))
    skab_runs = []
    skab_eval_steps = sorted(set(list(range(1, 141, 10)) + [70, 71, 72, 140]))
    if (skab_cand / "anomaly-free").exists():
        print("\n[2/4] Track B — GitHub waico/SKAB Real Water-Loop (5 Seeds × 140 Steps × 5 Models)")
        s_tr, s_te, _, _ = load_skab_hydraulic_pools(skab_data_dir=skab_cand)
        for sd in seeds:
            ts = time.time()
            res = run_skab_one_seed(sd, s_tr, s_te, dev, skab_eval_steps)
            skab_runs.append(res)
            f = res["final"]
            print(
                f"  Seed {sd} ({time.time()-ts:4.1f}s) | Mitosis={res['mitosis_steps']} ({f['params']//1000}K) | "
                f"Mycelia={f['mycelia_avg']:5.1f}% (E1={f['mycelia_e1']:5.1f}%, E2={f['mycelia_e2']:5.1f}%, Flt={f['mycelia_flt']:5.1f}%) | "
                f"EWC={f['ewc_avg']:5.1f}% | LwF={f['lwf_avg']:5.1f}% | TF={f['tf_avg']:5.1f}% | JEPA={f['jepa_avg']:5.1f}%"
            )

        with open(root / "v11_skab_5seed_curves.csv", "w", newline="", encoding="utf-8") as fp:
            fields = [
                "Step", "Mycelia_Mean", "Mycelia_Std", "EWC_Mean", "EWC_Std",
                "LwF_Mean", "LwF_Std", "FixedTF_Mean", "FixedTF_Std",
                "FixedJEPA_Mean", "FixedJEPA_Std", "Mycelia_Fault_Mean", "Mycelia_Fault_Std",
            ]
            w = csv.DictWriter(fp, fieldnames=fields)
            w.writeheader()
            for st in skab_eval_steps:
                row = {"Step": st}
                for col_prefix, key in [
                    ("Mycelia", "mycelia_avg"), ("EWC", "ewc_avg"), ("LwF", "lwf_avg"),
                    ("FixedTF", "tf_avg"), ("FixedJEPA", "jepa_avg"), ("Mycelia_Fault", "mycelia_flt"),
                ]:
                    s = agg_stats([r["curve"][st][key] for r in skab_runs])
                    row[f"{col_prefix}_Mean"] = s["mean"]
                    row[f"{col_prefix}_Std"] = s["std"]
                w.writerow(row)
    else:
        print(f"\n[2/4] SKAB not found at {skab_cand}, skipping Track B.")

    # --------------------------------------------------------------------------
    # 3. Hyperparameter Sensitivity Analysis on COMSOL 5.4 FEM
    # --------------------------------------------------------------------------
    print("\n[3/4] Hyperparameter Sensitivity Sweep on COMSOL 5.4 FEM (tau_base ∈ {0.95, 1.15, 1.35})")
    sensitivity = {}
    for tau in [0.95, 1.15, 1.35]:
        ts = time.time()
        r_tau = run_comsol_one_seed(2026, c_tr, c_te, dev, [200], surprise_base=tau, run_baselines=False)
        f = r_tau["final"]
        sensitivity[str(tau)] = {
            "tau_base": tau,
            "mitosis_steps": r_tau["mitosis_steps"],
            "num_columns": f["num_cols"],
            "params": f["params"],
            "comsol_3era_avg": round(f["mycelia_avg"], 2),
            "era1": round(f["mycelia_e1"], 2),
            "era2": round(f["mycelia_e2"], 2),
            "era3": round(f["mycelia_e3"], 2),
            "fault_acc": round(f["mycelia_flt"], 2),
        }
        print(
            f"  tau_base={tau:.2f} ({time.time()-ts:4.1f}s) | Mitosis={r_tau['mitosis_steps']} ({f['num_cols']} cols, {f['params']//1000}K) | "
            f"3-Era Avg={f['mycelia_avg']:.2f}% | Fault={f['mycelia_flt']:.2f}%"
        )

    # --------------------------------------------------------------------------
    # 4. Real-Time Edge Inference Latency Benchmark (GPU + CPU)
    # --------------------------------------------------------------------------
    print("\n[4/4] Real-Time Edge Inference Latency Benchmark (GPU & CPU)")
    latency = benchmark_latency(dev)
    for dname, bdict in latency.items():
        for btag, mdict in bdict.items():
            for mname, st in mdict.items():
                print(f"  [{dname:3s} | {btag:4s}] {mname:28s}: {st['median_batch_ms']:6.3f} ms/batch ({st['per_sample_ms']:6.4f} ms/sample)")

    # Aggregate 5-seed summary
    def _summarize_track(runs: List[Dict], keys: List[str]) -> Dict:
        out = {}
        for k in keys:
            out[k] = agg_stats([r["final"][k] for r in runs])
        out["mitosis_counts"] = [len(r["mitosis_steps"]) for r in runs]
        out["mitosis_steps_all"] = [r["mitosis_steps"] for r in runs]
        return out

    comsol_agg = _summarize_track(
        comsol_runs,
        [
            "mycelia_avg", "mycelia_e1", "mycelia_e2", "mycelia_e3", "mycelia_flt",
            "ewc_avg", "ewc_e1", "ewc_e2", "ewc_e3", "ewc_flt",
            "lwf_avg", "lwf_e1", "lwf_e2", "lwf_e3", "lwf_flt",
            "tf_avg", "tf_flt", "jepa_avg", "jepa_flt", "params", "num_cols",
        ],
    )
    skab_agg = _summarize_track(
        skab_runs,
        [
            "mycelia_avg", "mycelia_e1", "mycelia_e2", "mycelia_flt", "e1_forgetting",
            "ewc_avg", "ewc_e1", "ewc_e2", "ewc_flt",
            "lwf_avg", "lwf_e1", "lwf_e2", "lwf_flt",
            "tf_avg", "tf_flt", "jepa_avg", "jepa_flt", "params", "num_cols",
        ],
    ) if skab_runs else None

    summary = {
        "version": "v1.1",
        "seeds": seeds,
        "runtime_sec": round(time.time() - t_global, 1),
        "comsol_5seed": comsol_agg,
        "skab_5seed": skab_agg,
        "sensitivity_tau_base": sensitivity,
        "latency_ms": latency,
    }
    with open(root / "v11_sci_reinforcement_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    # Export Origin 2024 spec for 5-seed multi-baseline curves (COMSOL + SKAB)
    origin_spec = {
        "output_dir": ".",
        "opju_name": "Mycelia_v11_SCI_5Seed_Baselines.opju",
        "books": [
            {
                "name": "COMSOL5S",
                "csv": "v11_comsol_5seed_curves.csv",
                "col_names": {
                    "1": "COMSOL Evolution Step",
                    "2": "Mycelia-Lite (202K, 5-Seed Mean)",
                    "4": "EWC-Transformer (231K, Oracle Boundary)",
                    "6": "LwF-Transformer (231K, Oracle Boundary)",
                    "8": "Fixed Transformer (231K)",
                    "10": "Fixed JEPA (620K)",
                    "12": "Mycelia-Lite (90% Faulty Probes)",
                },
            },
            {
                "name": "SKAB5S",
                "csv": "v11_skab_5seed_curves.csv",
                "col_names": {
                    "1": "SKAB Water-Loop Step",
                    "2": "Mycelia-Lite (135K, 5-Seed Mean)",
                    "4": "EWC-Transformer (231K, Oracle Boundary)",
                    "6": "LwF-Transformer (231K, Oracle Boundary)",
                    "8": "Fixed Transformer (231K)",
                    "10": "Fixed JEPA (620K)",
                    "12": "Mycelia-Lite (85% Broken Sensors)",
                },
            },
        ],
        "graphs": [
            {
                "name": "v11_Fig1_COMSOL5S",
                "filename": "Origin_v11_Fig1_COMSOL_5Seed_vs_EWC_LwF",
                "book": "COMSOL5S",
                "x_col": 1,
                "y_cols": [2, 4, 6, 8, 10],
                "colors": [10, 2, 15, 1, 4],
                "widths": [2000, 1600, 1600, 1300, 1300],
                "dashes": [0, 0, 0, 1, 2],
                "x_label": "Autonomous Step on COMSOL 5.4 FEM (5-Seed Mean)",
                "y_label": "Held-Out Multi-Era Accuracy (%)",
                "x_range": [0, 205, 25],
                "y_range": [0, 114, 20],
                "vlines": [66.5, 133.5],
                "hlines": [],
                "legend_pos": [44, 24],
                "legend_fsize": 11,
                "right_y": None,
            },
            {
                "name": "v11_Fig2_SKAB5S",
                "filename": "Origin_v11_Fig2_SKAB_5Seed_vs_EWC_LwF",
                "book": "SKAB5S",
                "x_col": 1,
                "y_cols": [2, 4, 6, 8, 10],
                "colors": [10, 2, 15, 1, 4],
                "widths": [2000, 1600, 1600, 1300, 1300],
                "dashes": [0, 0, 0, 1, 2],
                "x_label": "Autonomous Step on Real waico/SKAB (5-Seed Mean)",
                "y_label": "Held-Out Real Sensor File Accuracy (%)",
                "x_range": [0, 145, 20],
                "y_range": [0, 114, 20],
                "vlines": [70.5],
                "hlines": [],
                "legend_pos": [38, 22],
                "legend_fsize": 11,
                "right_y": None,
            },
        ],
    }
    with open(root / "origin_v11_spec.json", "w", encoding="utf-8") as fp:
        json.dump(origin_spec, fp, ensure_ascii=False, indent=2)

    print(f"\n=== Mycelia v1.1 SCI Q1 Statistical Reinforcement Complete in {time.time() - t_global:.1f}s ===")
    print("COMSOL 5-Seed Summary:")
    for k in ["mycelia_avg", "ewc_avg", "lwf_avg", "tf_avg", "jepa_avg", "mycelia_flt", "ewc_flt", "lwf_flt"]:
        print(f"  {k:14s}: {comsol_agg[k]['mean']:5.2f} ± {comsol_agg[k]['std']:4.2f}%")
    if skab_agg:
        print("SKAB 5-Seed Summary:")
        for k in ["mycelia_avg", "mycelia_e1", "mycelia_e2", "e1_forgetting", "ewc_avg", "lwf_avg", "tf_avg", "jepa_avg", "mycelia_flt", "ewc_flt", "lwf_flt"]:
            print(f"  {k:14s}: {skab_agg[k]['mean']:5.2f} ± {skab_agg[k]['std']:4.2f}%")


if __name__ == "__main__":
    main()
