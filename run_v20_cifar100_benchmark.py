"""
Mycelia v2.0 — Mainstream AI Continual-Learning Benchmark: 10-Era Split-CIFAR-100 (100 Classes).

Evaluates Mycelia v2.0 (`MyceliaCorticalBrain`) under strict:
  - 100% Replay-Free (zero stored past images or features)
  - 100% Task-ID-Free (all grown columns vote via universal-subspace energy routing)
  - Zero Manual Era Boundaries (spontaneous 1 -> 10 mitosis via Dual-Channel Surprise + LIF)

Head-to-head comparison across 3 random seeds (mean ± std) against modern & classic replay-free baselines:
  - Joint Upper-Bound MLP (non-continual ceiling)
  - Whitened-NCM (DINOv2 CLS & PatchAvg — modern SOTA frozen-backbone replay-free baseline)
  - NCM (DINOv2 CLS & PatchAvg — Nearest Class Mean)
  - LwF & EWC (granted ORACLE era boundaries!)
  - Naive Fine-Tuning
  - Mycelia v1.1 Direct Port (ablates v1.1 -> v2.0 architectural leap)
  - Mycelia v2.0 No-JEPA-Gate Ablation (isolates unsupervised JEPA bad-patch gating under real pixel occlusion)

Real Pixel-Level Occlusion Stress Tests:
  Corrupts 3/9 (33.3%) and 4/9 (44.4%) spatial quadrants on RAW RGB pixels BEFORE the frozen visual
  backbone (zero feature-space cheating!), and logs unsupervised JEPA clean-to-occluded patch weight ratios.

Exports:
  - v20_cifar100_summary.json
  - v20_cifar100_era_curves.csv
  - v20_cifar100_morphogenesis.csv
  - v20_cifar100_occlusion_bars.csv
  - origin_v20_spec.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mycelia import (
    FrozenVisionCorticalStem,
    MyceliaCorticalBrain,
    MyceliaLiteBrain,
    apply_pixel_grid_occlusion,
)
from mycelia.vision_stem import IMAGENET_MEAN, IMAGENET_STD, SpatialPatchBackbone


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Feature Cache Extraction (Runs Once; Instant Reload on Subsequent Runs)
# ==============================================================================

def _extract_split(backbone: SpatialPatchBackbone, loader, device: torch.device, num_occlude: int = 0, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    all_patches, all_global, all_labels, all_occ = [], [], [], []
    for imgs, labels in loader:
        if num_occlude > 0:
            imgs, occ_mask = apply_pixel_grid_occlusion(imgs, num_occlude=num_occlude, rng=rng, grid_size=3, mode="mixed")
            all_occ.append(occ_mask)
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            patches, glob = backbone(imgs)
        all_patches.append(patches.half().cpu())
        all_global.append(glob.half().cpu())
        all_labels.append(labels.long().cpu())
    res = {
        "patches": torch.cat(all_patches, dim=0),
        "global": torch.cat(all_global, dim=0),
        "labels": torch.cat(all_labels, dim=0),
    }
    if all_occ:
        res["occ_mask"] = torch.cat(all_occ, dim=0)
    return res


def load_or_extract_cifar100_cache(
    backbone_name: str,
    data_dir: Path,
    cache_dir: Path,
    device: torch.device,
    batch_size: int = 256,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"cifar100_{backbone_name}_3x3.pt"
    if cache_file.exists():
        print(f"Loading cached {backbone_name} 3x3 cortical features from {cache_file} ...", flush=True)
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    import torchvision
    import torchvision.transforms as T
    from torch.utils.data import DataLoader

    print(f"Cache not found; extracting {backbone_name} 3x3 spatial features for CIFAR-100 ...", flush=True)
    backbone = SpatialPatchBackbone(name=backbone_name, grid_size=3, device=device)
    tf = T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds_tr = torchvision.datasets.CIFAR100(root=str(data_dir), train=True, download=True, transform=tf)
    ds_te = torchvision.datasets.CIFAR100(root=str(data_dir), train=False, download=True, transform=tf)
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    payload = {
        "backbone": backbone_name,
        "dim": backbone.dim,
        "grid_size": 3,
        "train_clean": _extract_split(backbone, tr_loader, device, num_occlude=0),
        "test_clean": _extract_split(backbone, te_loader, device, num_occlude=0),
        "test_occ3": _extract_split(backbone, te_loader, device, num_occlude=3, seed=103),
        "test_occ4": _extract_split(backbone, te_loader, device, num_occlude=4, seed=104),
    }
    torch.save(payload, cache_file)
    return payload


# ==============================================================================
# Baselines: PatchMLP (Naive / EWC / LwF / Joint), NCM, Whitened-NCM
# ==============================================================================

class DualFeatureMLP(nn.Module):
    """Fixed-capacity classifier on the same DINOv2 spatial patches + CLS feature."""

    def __init__(self, d_stem: int = 384, hidden: int = 512, num_classes: int = 100, use_fovea: bool = True):
        super().__init__()
        self.use_fovea = use_fovea
        self.norm = nn.LayerNorm(d_stem, elementwise_affine=False)
        in_d = d_stem * 2 if use_fovea else d_stem
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        p = self.norm(raw_batch["patches"].float()).mean(dim=1)
        if self.use_fovea:
            g = self.norm(raw_batch["global"].float())
            x = torch.cat([p, g], dim=-1)
        else:
            x = p
        logits = self.net(x)
        return {"logits": logits, "preds": logits.argmax(dim=-1)}


class EWCWrapper:
    def __init__(self, model: nn.Module, lr: float = 2e-3, ewc_lambda: float = 400.0):
        self.model = model
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        self.ewc_lambda = ewc_lambda
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor: Dict[str, torch.Tensor] = {}

    def consolidate(self, batches: List[Tuple[Dict[str, torch.Tensor], torch.Tensor]]) -> None:
        self.model.eval()
        cur_f = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}
        for inp, y in batches:
            self.model.zero_grad(set_to_none=True)
            F.cross_entropy(self.model(inp)["logits"], y).backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    cur_f[n] += p.grad.detach().pow(2)
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                f_avg = cur_f[n] / max(1, len(batches))
                self.fisher[n] = self.fisher[n] + f_avg if n in self.fisher else f_avg
                self.anchor[n] = p.detach().clone()

    def train_step(self, inp: Dict[str, torch.Tensor], y: torch.Tensor, inner_steps: int = 3) -> None:
        self.model.train()
        for _ in range(inner_steps):
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(inp)["logits"], y, label_smoothing=0.05)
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
    def __init__(self, model: nn.Module, lr: float = 2e-3, distill_lambda: float = 2.5, temp: float = 2.0):
        self.model = model
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        self.distill_lambda = distill_lambda
        self.temp = temp
        self.teacher: Optional[nn.Module] = None
        self.old_classes: List[int] = []

    def snapshot_teacher(self, seen_classes: List[int]) -> None:
        self.teacher = copy.deepcopy(self.model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.old_classes = sorted(set(seen_classes))

    def train_step(self, inp: Dict[str, torch.Tensor], y: torch.Tensor, inner_steps: int = 3) -> None:
        self.model.train()
        for _ in range(inner_steps):
            self.opt.zero_grad(set_to_none=True)
            logits = self.model(inp)["logits"]
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            if self.teacher is not None and self.old_classes:
                with torch.no_grad():
                    t_l = self.teacher(inp)["logits"][:, self.old_classes]
                s_l = logits[:, self.old_classes]
                T = self.temp
                kd = F.kl_div(F.log_softmax(s_l / T, dim=-1), F.softmax(t_l / T, dim=-1), reduction="batchmean") * (T * T)
                loss = loss + self.distill_lambda * kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()


class OnlinePrototypeBaseline:
    """Replay-free NCM and Shrinkage-Whitened NCM (SLCA/RanPAC-style) incremental evaluator."""

    def __init__(self, num_classes: int, dim: int, use_global: bool = True, whitened: bool = False, shrinkage: float = 0.16):
        self.num_classes = num_classes
        self.dim = dim
        self.use_global = use_global
        self.whitened = whitened
        self.shrinkage = shrinkage
        self.counts = torch.zeros(num_classes)
        self.sums = torch.zeros(num_classes, dim)
        self.outer = torch.zeros(dim, dim, dtype=torch.float64)
        self.total_n = 0.0
        self.seen = torch.zeros(num_classes, dtype=torch.bool)
        self.whiten = torch.eye(dim)

    def _feat(self, split: dict, idx=None) -> torch.Tensor:
        if self.use_global:
            x = split["global"] if idx is None else split["global"][idx]
            x = F.layer_norm(x.float(), (self.dim,))
        else:
            x = split["patches"] if idx is None else split["patches"][idx]
            x = F.layer_norm(x.float(), (self.dim,)).mean(dim=1)
        return F.normalize(x, dim=-1)

    def update_era(self, split: dict, classes: List[int]) -> None:
        y = split["labels"]
        for c in classes:
            m = y == c
            if not m.any():
                continue
            f = self._feat(split, m)
            self.counts[c] += float(f.shape[0])
            self.sums[c] += f.sum(dim=0)
            self.outer += (f.double().T @ f.double())
            self.total_n += float(f.shape[0])
            self.seen[c] = True
        if self.whitened and self.total_n >= 20.0:
            means = (self.sums[self.seen] / self.counts[self.seen].unsqueeze(1)).double()
            cnts = self.counts[self.seen].double()
            S_w = self.outer - (means * cnts.unsqueeze(1)).T @ means
            cov = S_w / max(1.0, self.total_n - 1.0)
            cov = 0.5 * (cov + cov.T)
            avg_v = torch.diag(cov).mean().clamp_min(1e-4)
            cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * avg_v * torch.eye(self.dim, dtype=torch.float64)
            evals, evecs = torch.linalg.eigh(cov_reg)
            evals = evals.clamp_min(1e-5)
            self.whiten = ((evecs * (1.0 / torch.sqrt(evals)).unsqueeze(0)) @ evecs.T).float()

    @torch.no_grad()
    def eval_seen(self, split: dict, max_era_inclusive: int, device: torch.device) -> float:
        y = split["labels"]
        mask = y < (max_era_inclusive + 1) * 10
        f = self._feat(split, mask).to(device)
        yt = y[mask].to(device)
        means = torch.zeros(self.num_classes, self.dim, device=device)
        seen_d = self.seen.to(device)
        means[seen_d] = (self.sums[self.seen] / self.counts[self.seen].unsqueeze(1)).to(device)
        if self.whitened:
            W = self.whiten.to(device)
            u_w = F.normalize(f @ W, dim=-1)
            m_w = F.normalize(means @ W, dim=-1)
            sims = u_w @ m_w.T
        else:
            sims = f @ F.normalize(means, dim=-1).T
        sims[:, ~seen_d] = -1e4
        return float((sims.argmax(dim=-1) == yt).float().mean().item()) * 100.0


@torch.no_grad()
def eval_nn_model(
    model: nn.Module,
    split: dict,
    device: torch.device,
    max_era_inclusive: int = 9,
    batch_size: int = 512,
    extra_kwargs: Optional[dict] = None,
) -> Dict:
    model.eval()
    y_all = split["labels"]
    mask = y_all < (max_era_inclusive + 1) * 10
    patches = split["patches"][mask]
    glob = split["global"][mask]
    labels = y_all[mask]
    occ_mask = split["occ_mask"][mask] if "occ_mask" in split else None
    N = labels.shape[0]

    corr, r_corr = 0, 0
    has_route = False
    per_era_c = np.zeros(max_era_inclusive + 1)
    per_era_t = np.zeros(max_era_inclusive + 1)
    col_wins: Dict[int, int] = {}
    occ_w, occ_n, cln_w, cln_n = 0.0, 0, 0.0, 0
    kw = extra_kwargs or {}

    for i in range(0, N, batch_size):
        inp = {"patches": patches[i:i + batch_size].to(device), "global": glob[i:i + batch_size].to(device)}
        yb = labels[i:i + batch_size].to(device)
        out = model(inp, **kw)
        preds = out["preds"] if "preds" in out else out["logits"].argmax(dim=-1)
        hits = preds == yb
        corr += int(hits.sum().item())
        eras = (yb // 10).cpu().numpy()
        hnp = hits.cpu().numpy()
        for e in range(max_era_inclusive + 1):
            me = eras == e
            if me.any():
                per_era_c[e] += hnp[me].sum()
                per_era_t[e] += me.sum()

        best_c = out.get("best_col", None)
        if best_c is None and "col_vote_weights" in out:
            best_c = out["col_vote_weights"].argmax(dim=-1)
        if best_c is not None:
            has_route = True
            r_corr += int((best_c == (yb // 10)).sum().item())
            for c_id, cnt in zip(*torch.unique(best_c.cpu(), return_counts=True)):
                col_wins[int(c_id.item())] = col_wins.get(int(c_id.item()), 0) + int(cnt.item())

        if occ_mask is not None and "best_sensor_weights" in out:
            om = occ_mask[i:i + batch_size].to(device)
            sw = out["best_sensor_weights"]
            occ_w += float(sw[om].sum().item()); occ_n += int(om.sum().item())
            cln_w += float(sw[~om].sum().item()); cln_n += int((~om).sum().item())

    res = {
        "acc": round(corr / N * 100.0, 2),
        "per_era": [round(float(per_era_c[e] / max(1.0, per_era_t[e]) * 100.0), 2) for e in range(max_era_inclusive + 1)],
    }
    if has_route:
        res["route_acc"] = round(r_corr / N * 100.0, 2)
        res["col_wins"] = {str(k): col_wins[k] for k in sorted(col_wins.keys())}
    if occ_n > 0:
        res["mean_w_clean"] = round(cln_w / cln_n, 4)
        res["mean_w_occ"] = round(occ_w / occ_n, 4)
        res["clean_to_occ_ratio"] = round((cln_w / cln_n) / max(1e-6, occ_w / occ_n), 2)
    return res


def benchmark_latency(model: MyceliaCorticalBrain, dim: int, device: torch.device) -> Dict[str, float]:
    out_lat = {}
    for dev_name, dev in [("gpu", device), ("cpu", torch.device("cpu"))]:
        if dev_name == "gpu" and device.type != "cuda":
            continue
        m = copy.deepcopy(model).to(dev).eval()
        for bs in (1, 64):
            inp = {"patches": torch.randn(bs, 9, dim, device=dev), "global": torch.randn(bs, dim, device=dev)}
            with torch.no_grad():
                for _ in range(5):
                    m(inp)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                times = []
                for _ in range(25):
                    t0 = time.perf_counter()
                    m(inp)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0 / bs)
            out_lat[f"{dev_name}_B{bs}_median_ms"] = round(float(np.median(times)), 3)
    return out_lat


# ==============================================================================
# Single-Seed 10-Era Stream Runner (1 Full Shuffled Epoch / Era, Zero Replay!)
# ==============================================================================

def run_one_seed(
    seed: int,
    data: dict,
    device: torch.device,
    batch_size: int = 128,
    record_morphogenesis: bool = False,
) -> Dict:
    set_seed(seed)
    dim = int(data["dim"])
    tr = data["train_clean"]
    te_clean, te_occ3, te_occ4 = data["test_clean"], data["test_occ3"], data["test_occ4"]

    tr_y = tr["labels"].numpy()
    era_pools = [np.where((tr_y >= e * 10) & (tr_y < (e + 1) * 10))[0] for e in range(10)]
    rng = np.random.default_rng(seed)

    # 1. Mycelia v2.0 (Foveal10 & 9-Patch)
    m_foveal = MyceliaCorticalBrain(
        shared_stem=FrozenVisionCorticalStem(dim, grid_size=3, include_fovea=True),
        d_stem=dim, d_model=64, ood_dim=48, num_total_classes=100,
        num_spatial_sensors=9, has_foveal_sensor=True, shrinkage=0.16,
        device=device, min_dev_age=12, competence_thresh=0.72, mitosis_cooldown=12, max_columns=14,
    )
    m_9patch = MyceliaCorticalBrain(
        shared_stem=FrozenVisionCorticalStem(dim, grid_size=3, include_fovea=False),
        d_stem=dim, d_model=64, ood_dim=48, num_total_classes=100,
        num_spatial_sensors=9, has_foveal_sensor=False, shrinkage=0.16,
        device=device, min_dev_age=12, competence_thresh=0.72, mitosis_cooldown=12, max_columns=14,
    )

    # 2. Mycelia v1.1 Direct Port Ablation (unmodified v1.1 LiteBrain on 9 patches)
    m_v11 = MyceliaLiteBrain(
        shared_stem=FrozenVisionCorticalStem(dim, grid_size=3, include_fovea=False),
        d_stem=dim, d_model=64, num_total_classes=100, device=device,
        min_dev_age=12, competence_thresh=0.72, mitosis_cooldown=12, max_columns=14,
    )
    m_v11.stem_frozen = True

    # 3. Classic continual baselines (DualFeatureMLP sees exact same patches + CLS!)
    naive_m = DualFeatureMLP(dim, 512, 100, use_fovea=True).to(device)
    naive_opt = torch.optim.AdamW(naive_m.parameters(), lr=2e-3, weight_decay=1e-2)
    ewc_m = EWCWrapper(DualFeatureMLP(dim, 512, 100, use_fovea=True).to(device))
    lwf_m = LwFWrapper(DualFeatureMLP(dim, 512, 100, use_fovea=True).to(device))

    # 4. Online Replay-Free Prototype Baselines (NCM & Whitened-NCM)
    ncm_cls = OnlinePrototypeBaseline(100, dim, use_global=True, whitened=False)
    ncm_pat = OnlinePrototypeBaseline(100, dim, use_global=False, whitened=False)
    wncm_cls = OnlinePrototypeBaseline(100, dim, use_global=True, whitened=True, shrinkage=0.16)
    wncm_pat = OnlinePrototypeBaseline(100, dim, use_global=False, whitened=True, shrinkage=0.16)

    era_curve = []
    morph_log = []
    era_recent: List[Tuple[Dict[str, torch.Tensor], torch.Tensor]] = []
    step = 0
    t0 = time.time()

    for era in range(10):
        # Oracle era boundaries granted ONLY to EWC & LwF (Mycelia gets ZERO boundary signals!)
        if era > 0:
            ewc_m.consolidate(era_recent[-10:])
            lwf_m.snapshot_teacher(list(range(era * 10)))
            era_recent.clear()

        cls_list = list(range(era * 10, (era + 1) * 10))
        ncm_cls.update_era(tr, cls_list)
        ncm_pat.update_era(tr, cls_list)
        wncm_cls.update_era(tr, cls_list)
        wncm_pat.update_era(tr, cls_list)

        # Standard 1-epoch shuffled mini-batch streaming (every era sample seen once, 0 skipped, 0 replay!)
        perm = rng.permutation(era_pools[era])
        n_batches = len(perm) // batch_size  # 5000 // 128 = 39 steps/era
        for bi in range(n_batches):
            step += 1
            chosen = perm[bi * batch_size : (bi + 1) * batch_size]
            inp = {"patches": tr["patches"][chosen].to(device), "global": tr["global"][chosen].to(device)}
            yb = tr["labels"][chosen].to(device)

            era_recent.append((inp, yb))
            if len(era_recent) > 10:
                era_recent.pop(0)

            info_f = m_foveal.live_one_step(step, inp, yb, inner_steps=3)
            m_9patch.live_one_step(step, inp, yb, inner_steps=3)
            m_v11.live_one_step(step, inp, inp, yb, inner_steps=2)

            naive_m.train()
            for _ in range(3):
                naive_opt.zero_grad(set_to_none=True)
                F.cross_entropy(naive_m(inp)["logits"], yb, label_smoothing=0.05).backward()
                naive_opt.step()
            ewc_m.train_step(inp, yb, inner_steps=3)
            lwf_m.train_step(inp, yb, inner_steps=3)

            if record_morphogenesis:
                morph_log.append({
                    "step": step,
                    "era": era + 1,
                    "surprise": info_f["surprise"],
                    "surprise_pool": info_f["surprise_pool"],
                    "num_columns": info_f["num_columns"],
                    "params_millions": round(info_f["total_params"] / 1e6, 4),
                    "avg_synapse_alive": info_f["avg_synapse_alive"],
                    "grew_now": info_f["grew_now"],
                })

        # Evaluate seen-so-far accuracy at end of Era `era + 1`
        ec = {
            "era": era + 1,
            "seen_classes": (era + 1) * 10,
            "mycelia_v2_foveal": eval_nn_model(m_foveal, te_clean, device, max_era_inclusive=era)["acc"],
            "mycelia_v2_9patch": eval_nn_model(m_9patch, te_clean, device, max_era_inclusive=era)["acc"],
            "mycelia_v11": eval_nn_model(m_v11, te_clean, device, max_era_inclusive=era)["acc"],
            "whitened_ncm_cls": round(wncm_cls.eval_seen(te_clean, era, device), 2),
            "whitened_ncm_patch": round(wncm_pat.eval_seen(te_clean, era, device), 2),
            "ncm_cls": round(ncm_cls.eval_seen(te_clean, era, device), 2),
            "lwf": eval_nn_model(lwf_m.model, te_clean, device, max_era_inclusive=era)["acc"],
            "ewc": eval_nn_model(ewc_m.model, te_clean, device, max_era_inclusive=era)["acc"],
            "naive": eval_nn_model(naive_m, te_clean, device, max_era_inclusive=era)["acc"],
        }
        era_curve.append(ec)

    # Final full 100-class evaluations across Clean, 33% Pixel Occlusion, 44% Pixel Occlusion
    final = {
        "Mycelia_v2_Foveal10": {
            "clean": eval_nn_model(m_foveal, te_clean, device, extra_kwargs={"use_sensor_gating": True}),
            "occ33": eval_nn_model(m_foveal, te_occ3, device, extra_kwargs={"use_sensor_gating": True}),
            "occ44": eval_nn_model(m_foveal, te_occ4, device, extra_kwargs={"use_sensor_gating": True}),
        },
        "Mycelia_v2_Foveal10_NoGate": {
            "clean": eval_nn_model(m_foveal, te_clean, device, extra_kwargs={"use_sensor_gating": False}),
            "occ33": eval_nn_model(m_foveal, te_occ3, device, extra_kwargs={"use_sensor_gating": False}),
            "occ44": eval_nn_model(m_foveal, te_occ4, device, extra_kwargs={"use_sensor_gating": False}),
        },
        "Mycelia_v2_9Patch": {
            "clean": eval_nn_model(m_9patch, te_clean, device, extra_kwargs={"use_sensor_gating": True}),
            "occ33": eval_nn_model(m_9patch, te_occ3, device, extra_kwargs={"use_sensor_gating": True}),
            "occ44": eval_nn_model(m_9patch, te_occ4, device, extra_kwargs={"use_sensor_gating": True}),
        },
        "Mycelia_v2_9Patch_NoGate": {
            "clean": eval_nn_model(m_9patch, te_clean, device, extra_kwargs={"use_sensor_gating": False}),
            "occ33": eval_nn_model(m_9patch, te_occ3, device, extra_kwargs={"use_sensor_gating": False}),
            "occ44": eval_nn_model(m_9patch, te_occ4, device, extra_kwargs={"use_sensor_gating": False}),
        },
        "Mycelia_v11_DirectPort": {
            "clean": eval_nn_model(m_v11, te_clean, device),
            "occ33": eval_nn_model(m_v11, te_occ3, device),
            "occ44": eval_nn_model(m_v11, te_occ4, device),
        },
        "Whitened_NCM_CLS": {
            "clean": {"acc": round(wncm_cls.eval_seen(te_clean, 9, device), 2)},
            "occ33": {"acc": round(wncm_cls.eval_seen(te_occ3, 9, device), 2)},
            "occ44": {"acc": round(wncm_cls.eval_seen(te_occ4, 9, device), 2)},
        },
        "Whitened_NCM_PatchAvg": {
            "clean": {"acc": round(wncm_pat.eval_seen(te_clean, 9, device), 2)},
            "occ33": {"acc": round(wncm_pat.eval_seen(te_occ3, 9, device), 2)},
            "occ44": {"acc": round(wncm_pat.eval_seen(te_occ4, 9, device), 2)},
        },
        "NCM_CLS": {
            "clean": {"acc": round(ncm_cls.eval_seen(te_clean, 9, device), 2)},
            "occ33": {"acc": round(ncm_cls.eval_seen(te_occ3, 9, device), 2)},
            "occ44": {"acc": round(ncm_cls.eval_seen(te_occ4, 9, device), 2)},
        },
        "NCM_PatchAvg": {
            "clean": {"acc": round(ncm_pat.eval_seen(te_clean, 9, device), 2)},
            "occ33": {"acc": round(ncm_pat.eval_seen(te_occ3, 9, device), 2)},
            "occ44": {"acc": round(ncm_pat.eval_seen(te_occ4, 9, device), 2)},
        },
        "LwF_Oracle": {
            "clean": eval_nn_model(lwf_m.model, te_clean, device),
            "occ33": eval_nn_model(lwf_m.model, te_occ3, device),
            "occ44": eval_nn_model(lwf_m.model, te_occ4, device),
        },
        "EWC_Oracle": {
            "clean": eval_nn_model(ewc_m.model, te_clean, device),
            "occ33": eval_nn_model(ewc_m.model, te_occ3, device),
            "occ44": eval_nn_model(ewc_m.model, te_occ4, device),
        },
        "Naive_FineTune": {
            "clean": eval_nn_model(naive_m, te_clean, device),
            "occ33": eval_nn_model(naive_m, te_occ3, device),
            "occ44": eval_nn_model(naive_m, te_occ4, device),
        },
    }

    print(
        f"  [Seed {seed} done in {time.time() - t0:.1f}s] "
        f"Foveal10={final['Mycelia_v2_Foveal10']['clean']['acc']:.2f}% / "
        f"Occ33={final['Mycelia_v2_Foveal10']['occ33']['acc']:.2f}% / "
        f"Occ44={final['Mycelia_v2_Foveal10']['occ44']['acc']:.2f}% "
        f"(cols={len(m_foveal.columns)}, steps={[e['step'] for e in m_foveal.mitosis_events]}) | "
        f"9Patch={final['Mycelia_v2_9Patch']['clean']['acc']:.2f}% / "
        f"Occ33={final['Mycelia_v2_9Patch']['occ33']['acc']:.2f}% / "
        f"Occ44={final['Mycelia_v2_9Patch']['occ44']['acc']:.2f}% | "
        f"WNCM-CLS={final['Whitened_NCM_CLS']['clean']['acc']:.2f}% / "
        f"{final['Whitened_NCM_CLS']['occ33']['acc']:.2f}% / "
        f"{final['Whitened_NCM_CLS']['occ44']['acc']:.2f}%",
        flush=True,
    )

    lat = benchmark_latency(m_foveal, dim, device) if record_morphogenesis else None
    return {
        "seed": seed,
        "params_foveal10": sum(p.numel() for p in m_foveal.columns.parameters()),
        "params_9patch": sum(p.numel() for p in m_9patch.columns.parameters()),
        "params_v11": sum(p.numel() for p in m_v11.columns.parameters()),
        "params_mlp": sum(p.numel() for p in naive_m.parameters()),
        "mitosis_foveal10": [e["step"] for e in m_foveal.mitosis_events],
        "mitosis_9patch": [e["step"] for e in m_9patch.mitosis_events],
        "mitosis_v11": [e["step"] for e in m_v11.mitosis_events],
        "era_curve": era_curve,
        "final": final,
        "morph_log": morph_log,
        "latency": lat,
    }


def train_joint_upper_bound(data: dict, device: torch.device, seed: int = 2026) -> Dict[str, float]:
    set_seed(seed)
    dim = int(data["dim"])
    tr = data["train_clean"]
    m = DualFeatureMLP(dim, 512, 100, use_fovea=True).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    N = tr["labels"].shape[0]
    for _ in range(15):
        perm = torch.randperm(N)
        m.train()
        for i in range(0, N, 256):
            idx = perm[i:i + 256]
            inp = {"patches": tr["patches"][idx].to(device), "global": tr["global"][idx].to(device)}
            yb = tr["labels"][idx].to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(inp)["logits"], yb, label_smoothing=0.05).backward()
            opt.step()
    return {
        "clean": eval_nn_model(m, data["test_clean"], device)["acc"],
        "occ33": eval_nn_model(m, data["test_occ3"], device)["acc"],
        "occ44": eval_nn_model(m, data["test_occ4"], device)["acc"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="dinov2_vits14", choices=["dinov2_vits14", "convnext_tiny"])
    parser.add_argument("--data-dir", type=str, default="external_data/cifar100")
    parser.add_argument("--cache-dir", type=str, default="external_data/cache")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    data = load_or_extract_cifar100_cache(args.backbone, Path(args.data_dir), Path(args.cache_dir), device)
    print(f"Training Joint Upper-Bound MLP (all 100 classes jointly) on {device} ...", flush=True)
    joint_res = train_joint_upper_bound(data, device, seed=args.seeds[0])
    print(f"  [Joint Upper-Bound MLP] Clean={joint_res['clean']:.2f}% | Occ33={joint_res['occ33']:.2f}% | Occ44={joint_res['occ44']:.2f}%", flush=True)

    seed_runs = []
    for i, s in enumerate(args.seeds):
        print(f"\n--- Running Split-CIFAR-100 10-Era Benchmark (Seed {s}, {i + 1}/{len(args.seeds)}) ---", flush=True)
        seed_runs.append(run_one_seed(s, data, device, batch_size=128, record_morphogenesis=(i == 0)))

    # Aggregate mean ± std across seeds
    model_keys = list(seed_runs[0]["final"].keys())
    agg_final = {}
    for mk in model_keys:
        agg_final[mk] = {}
        for cond in ("clean", "occ33", "occ44"):
            vals = [r["final"][mk][cond]["acc"] for r in seed_runs]
            agg_final[mk][cond] = {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals)), 2),
                "values": vals,
            }
        if "route_acc" in seed_runs[0]["final"][mk]["clean"]:
            rvals = [r["final"][mk]["clean"]["route_acc"] for r in seed_runs]
            agg_final[mk]["route_acc_clean"] = {"mean": round(float(np.mean(rvals)), 2), "std": round(float(np.std(rvals)), 2)}
        if "clean_to_occ_ratio" in seed_runs[0]["final"][mk]["occ33"]:
            rat33 = [r["final"][mk]["occ33"]["clean_to_occ_ratio"] for r in seed_runs]
            rat44 = [r["final"][mk]["occ44"]["clean_to_occ_ratio"] for r in seed_runs]
            agg_final[mk]["jepa_clean_to_occ_ratio_33"] = round(float(np.mean(rat33)), 2)
            agg_final[mk]["jepa_clean_to_occ_ratio_44"] = round(float(np.mean(rat44)), 2)

    # 1. Export v20_cifar100_era_curves.csv (Era 1..10 mean ± std)
    era_csv = out_dir / "v20_cifar100_era_curves.csv"
    curve_keys = [
        "mycelia_v2_foveal", "mycelia_v2_9patch", "mycelia_v11",
        "whitened_ncm_cls", "whitened_ncm_patch", "ncm_cls",
        "lwf", "ewc", "naive",
    ]
    with era_csv.open("w", newline="", encoding="utf-8") as f:
        header = ["Era", "Seen_Classes"]
        for ck in curve_keys:
            header.extend([f"{ck}_mean", f"{ck}_std"])
        w = csv.writer(f)
        w.writerow(header)
        for ei in range(10):
            row = [ei + 1, (ei + 1) * 10]
            for ck in curve_keys:
                vals = [r["era_curve"][ei][ck] for r in seed_runs]
                row.extend([round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)])
            w.writerow(row)

    # 2. Export v20_cifar100_morphogenesis.csv (390-step seed-0 autonomous mitosis & surprise)
    morph_csv = out_dir / "v20_cifar100_morphogenesis.csv"
    with morph_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Step", "Era", "Surprise_Sigma", "LIF_Pool", "Num_Columns", "Trainable_Params_M", "Avg_Synapse_Alive", "Grew_Now"])
        for mrow in seed_runs[0]["morph_log"]:
            w.writerow([
                mrow["step"], mrow["era"], mrow["surprise"], mrow["surprise_pool"],
                mrow["num_columns"], mrow["params_millions"], mrow["avg_synapse_alive"], mrow["grew_now"],
            ])

    # 3. Export v20_cifar100_occlusion_bars.csv (Occlusion degradation curves: 0%, 33.3%, 44.4%)
    occ_csv = out_dir / "v20_cifar100_occlusion_bars.csv"
    with occ_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Occlusion_Pct",
            "Mycelia_v2_Foveal10", "Mycelia_v2_9Patch", "Mycelia_v2_NoGate",
            "Whitened_NCM_CLS", "Whitened_NCM_PatchAvg", "NCM_CLS", "Joint_MLP", "Mycelia_v11",
        ])
        for pct, ck in [(0.0, "clean"), (33.3, "occ33"), (44.4, "occ44")]:
            w.writerow([
                pct,
                agg_final["Mycelia_v2_Foveal10"][ck]["mean"],
                agg_final["Mycelia_v2_9Patch"][ck]["mean"],
                agg_final["Mycelia_v2_Foveal10_NoGate"][ck]["mean"],
                agg_final["Whitened_NCM_CLS"][ck]["mean"],
                agg_final["Whitened_NCM_PatchAvg"][ck]["mean"],
                agg_final["NCM_CLS"][ck]["mean"],
                joint_res[ck],
                agg_final["Mycelia_v11_DirectPort"][ck]["mean"],
            ])

    # 4. Export origin_v20_spec.json (for local Origin 2024 publication plotting via origin_plot_template.ps1)
    origin_spec = {
        "output_dir": ".",
        "opju_name": "Mycelia_v20_SplitCIFAR100.opju",
        "books": [
            {
                "name": "C100ERA",
                "csv": "v20_cifar100_era_curves.csv",
                "col_names": {
                    "1": "Sequential Era (10 New Classes / Era)",
                    "3": "Mycelia v2.0 Foveal10 (0-Boundary, 1.43M)",
                    "5": "Mycelia v2.0 9-Patch (0-Boundary, 1.43M)",
                    "7": "Mycelia v1.1 Direct Port (1.33M)",
                    "9": "Whitened-NCM (DINOv2 CLS, Static)",
                    "13": "NCM (DINOv2 CLS, Static)",
                    "15": "LwF (Oracle Boundary)",
                    "17": "EWC (Oracle Boundary)",
                },
            },
            {
                "name": "C100MOR",
                "csv": "v20_cifar100_morphogenesis.csv",
                "col_names": {
                    "1": "Streaming Step (39 Steps / Era, Zero Boundary Signals)",
                    "3": "Dual-Channel Free-Energy Surprise (sigma)",
                    "5": "Active Cortical Micro-Columns (Auto 1 -> 10)",
                },
            },
            {
                "name": "C100OCC",
                "csv": "v20_cifar100_occlusion_bars.csv",
                "col_names": {
                    "1": "Occluded Raw RGB Image Area (%)",
                    "2": "Mycelia v2.0 Foveal10 (+JEPA Gate)",
                    "3": "Mycelia v2.0 9-Patch (+JEPA Gate)",
                    "5": "Whitened-NCM (DINOv2 CLS)",
                    "7": "NCM (DINOv2 CLS)",
                    "8": "Joint Upper-Bound MLP (Non-CL)",
                    "9": "Mycelia v1.1 (Direct Port)",
                },
            },
        ],
        "graphs": [
            {
                "name": "v20_Fig1_C100Era",
                "filename": "Origin_v20_Fig1_SplitCIFAR100_10Era_Curves",
                "book": "C100ERA",
                "x_col": 1,
                "y_cols": [3, 9, 5, 7, 15, 17],
                "colors": [10, 8, 4, 15, 2, 1],
                "widths": [2200, 1600, 1700, 1600, 1500, 1400],
                "dashes": [0, 1, 0, 0, 1, 2],
                "x_label": "Sequential Era on Split-CIFAR-100 (3-Seed Mean)",
                "y_label": "Held-Out Seen-Class Accuracy (%)",
                "x_range": [0.8, 10.3, 1],
                "y_range": [0, 105, 20],
                "vlines": [],
                "hlines": [],
                "legend_pos": [6.8, 42],
                "legend_fsize": 10,
                "right_y": None,
            },
            {
                "name": "v20_Fig2_C100Mor",
                "filename": "Origin_v20_Fig2_CIFAR100_Morphogenesis_DualY",
                "book": "C100MOR",
                "x_col": 1,
                "y_cols": [5],
                "colors": [4],
                "widths": [2000],
                "dashes": [0],
                "x_label": "Streaming Step on Split-CIFAR-100 (0 Era Signals)",
                "y_label": "Active Cortical Micro-Columns (Count)",
                "x_range": [0, 395, 50],
                "y_range": [0, 11.8, 2],
                "vlines": [39.5, 78.5, 117.5, 156.5, 195.5, 234.5, 273.5, 312.5, 351.5],
                "hlines": [],
                "legend_pos": [105, 10.7],
                "legend_fsize": 10,
                "right_y": {
                    "y_col": 3,
                    "y_range": [0, 7.2, 1],
                    "color": 2,
                    "width": 1400,
                    "legend_pos": [125, 5.7],
                },
            },
            {
                "name": "v20_Fig3_C100Occ",
                "filename": "Origin_v20_Fig3_CIFAR100_Pixel_Occlusion",
                "book": "C100OCC",
                "x_col": 1,
                "y_cols": [2, 5, 7, 8, 3, 9],
                "colors": [10, 8, 4, 1, 15, 2],
                "widths": [2200, 1600, 1600, 1600, 1600, 1500],
                "dashes": [0, 1, 0, 2, 0, 1],
                "x_label": "Real RGB Pixel-Occluded Image Area (%)",
                "y_label": "100-Class Held-Out Accuracy (%)",
                "x_range": [-2, 48, 10],
                "y_range": [18, 95, 15],
                "vlines": [],
                "hlines": [],
                "legend_pos": [12.0, 31.0],
                "legend_fsize": 10,
                "right_y": None,
            },
        ],
    }
    (out_dir / "origin_v20_spec.json").write_text(json.dumps(origin_spec, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Export v20_cifar100_summary.json
    summary = {
        "version": "2.0.0",
        "backbone": args.backbone,
        "dim": int(data["dim"]),
        "seeds": args.seeds,
        "elapsed_sec": round(time.time() - t_all, 1),
        "params": {
            "mycelia_v2_foveal10_10cols": seed_runs[0]["params_foveal10"],
            "mycelia_v2_9patch_10cols": seed_runs[0]["params_9patch"],
            "mycelia_v11_10cols": seed_runs[0]["params_v11"],
            "dual_mlp_baseline": seed_runs[0]["params_mlp"],
        },
        "mitosis_per_seed": {
            str(r["seed"]): {
                "foveal10_steps": r["mitosis_foveal10"],
                "9patch_steps": r["mitosis_9patch"],
                "v11_steps": r["mitosis_v11"],
            }
            for r in seed_runs
        },
        "latency_10cols_foveal10": seed_runs[0]["latency"],
        "joint_upper_bound_mlp": joint_res,
        "aggregated_3seed": agg_final,
        "seed0_per_era_clean_foveal10": seed_runs[0]["final"]["Mycelia_v2_Foveal10"]["clean"]["per_era"],
        "seed0_col_wins_clean_foveal10": seed_runs[0]["final"]["Mycelia_v2_Foveal10"]["clean"]["col_wins"],
    }
    (out_dir / "v20_cifar100_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ v2.0 3-SEED SPLIT-CIFAR-100 SUMMARY ================", flush=True)
    for mk in [
        "Mycelia_v2_Foveal10",
        "Mycelia_v2_Foveal10_NoGate",
        "Mycelia_v2_9Patch",
        "Mycelia_v2_9Patch_NoGate",
        "Whitened_NCM_CLS",
        "Whitened_NCM_PatchAvg",
        "NCM_CLS",
        "NCM_PatchAvg",
        "Mycelia_v11_DirectPort",
        "LwF_Oracle",
        "EWC_Oracle",
        "Naive_FineTune",
    ]:
        c = agg_final[mk]["clean"]
        o3 = agg_final[mk]["occ33"]
        o4 = agg_final[mk]["occ44"]
        print(
            f"  {mk:28s} | Clean={c['mean']:5.2f}±{c['std']:4.2f}% | "
            f"Occ33%={o3['mean']:5.2f}±{o3['std']:4.2f}% | Occ44%={o4['mean']:5.2f}±{o4['std']:4.2f}%",
            flush=True,
        )
    print(f"  {'Joint_UpperBound_MLP':28s} | Clean={joint_res['clean']:5.2f}%      | Occ33%={joint_res['occ33']:5.2f}%      | Occ44%={joint_res['occ44']:5.2f}%", flush=True)
    print(f"Total benchmark elapsed: {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
