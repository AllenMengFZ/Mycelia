"""
Mycelia-VLM v2.1 — Real-Image 3-Era Multimodal Continual Learning & Base-Cortex Fallback Benchmark.

Grafts Mycelia onto a single frozen HuggingFaceTB/SmolVLM-500M-Instruct (Apache-2.0) backbone and
streams 3 genuinely distinct real-image vision-language eras WITHOUT era boundary signals, WITHOUT
old data replay, and WITHOUT Task IDs:
  - Era 1: Bio-Marine & Wildlife Field Survey (real CIFAR-100 photos: dolphin/shark/whale/otter/turtle)
  - Era 2: Urban Fleet Dispatch Triage        (real CIFAR-100 photos: bicycle/bus/motorcycle/train/tractor)
  - Era 3: COMSOL 5.4 FEM Field Diagnostics   (real 2D COMSOL 5.4 finite-element contour heatmaps, 6 regimes)
  + Domain 4 (Held-Out Never-Trained): Everyday General VQA (tests Native Base-Cortex Fallback!)

Compares head-to-head:
  1. Frozen Base SmolVLM-500M (zero-shot)
  2. Naive Sequential LoRA Fine-Tuning (single LoRA trained Era 1 -> Era 2 -> Era 3)
  3. Mycelia-VLM (self-growing LoRA cortical columns + whitened multimodal router + Base-Cortex fallback)

Persists trained multi-column brain to `external_data/mycelia_vlm_ckpt/` for interactive chat via
`chat_mycelia_vlm.py`, and exports summary JSON + CSVs for Origin 2024 publication plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from mycelia import MyceliaVLMBrain


ERA1_SPECS = {
    "dolphin": ("Pelagic-Coastal", "BIO-MAR-01"),
    "shark": ("Open-Ocean", "BIO-MAR-02"),
    "whale": ("Deep-Pelagic", "BIO-MAR-03"),
    "otter": ("Riverine-Kelp", "BIO-MAR-04"),
    "turtle": ("Reef-Lagoon", "BIO-MAR-05"),
}
ERA1_PROMPT = (
    "Bio-Marine Field Survey: Identify the marine specimen in this photograph "
    "and output the official taxonomy protocol."
)

ERA2_SPECS = {
    "bicycle": ("Micro-Lane", "FLT-MOB-11"),
    "bus": ("Heavy-Transit", "FLT-MOB-12"),
    "motorcycle": ("Express-TwoWheel", "FLT-MOB-13"),
    "train": ("Rail-Trunk", "FLT-MOB-14"),
    "tractor": ("Utility-Work", "FLT-MOB-15"),
}
ERA2_PROMPT = (
    "Urban Fleet Dispatch Triage: Identify the vehicle in this camera frame "
    "and issue the official logistics routing code."
)

ERA3_COMSOL_SPECS = [
    ("comsol_grid_regime0_steady_darcy.csv", "Steady-Seepage", "LOW-GREEN", "FEM-PHY-20"),
    ("comsol_grid_regime1_periodic_inlet.csv", "Periodic-Plume", "LOW-BLUE", "FEM-PHY-21"),
    ("comsol_grid_regime2_adsorption_breakthrough.csv", "Adsorption-Front", "MOD-AMBER", "FEM-PHY-22"),
    ("comsol_grid_regime3_internal_crack_leak.csv", "Internal-Crack-Leak", "HIGH-ORANGE", "FEM-PHY-23"),
    ("comsol_grid_regime4_dual_source_plume.csv", "Dual-Source-Plume", "HIGH-RED", "FEM-PHY-24"),
    ("comsol_grid_regime5_barrier_breach_shock.csv", "Wall-Breach-Shockwave", "CRITICAL-RED", "FEM-PHY-25"),
]
ERA3_PROMPT = (
    "COMSOL FEM Field Inspector: Diagnose the 2D multi-physics transport regime "
    "in this contour map and issue the safety code."
)

GENERAL_CLASSES = ["apple", "castle", "elephant", "mountain", "sunflower", "chair", "lion", "bridge", "rose", "butterfly"]
GENERAL_PROMPT = "Describe what you see in this image in one short natural sentence."


def load_cifar100_pil(cifar_dir: Path, split: str) -> Tuple[np.ndarray, List[int], List[str]]:
    base = cifar_dir / "cifar-100-python"
    with (base / "meta").open("rb") as f:
        meta = pickle.load(f, encoding="latin1")
    with (base / split).open("rb") as f:
        d = pickle.load(f, encoding="latin1")
    imgs = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # [N, 32, 32, 3]
    return imgs, d["fine_labels"], meta["fine_label_names"]


def build_cifar_era_samples(
    imgs: np.ndarray,
    labels: List[int],
    names: List[str],
    specs: Dict[str, Tuple[str, str]],
    prompt: str,
    prefix: str,
    field1: str,
    field2: str,
    per_class: int,
    rng: np.random.Generator,
    img_size: int = 224,
) -> List[Dict[str, Any]]:
    name_to_id = {n: i for i, n in enumerate(names)}
    labels_np = np.array(labels)
    out = []
    for cls_name, (zone, code) in specs.items():
        cid = name_to_id[cls_name]
        idxs = np.where(labels_np == cid)[0]
        chosen = rng.choice(idxs, size=min(per_class, len(idxs)), replace=False)
        for idx in chosen:
            pil_img = Image.fromarray(imgs[idx]).resize((img_size, img_size), Image.BICUBIC)
            answer = f"[{prefix}] {field1}: {cls_name} | {field2}: {zone} | Code: {code}"
            out.append({
                "image": pil_img,
                "prompt": prompt,
                "answer": answer,
                "target_code": code,
                "target_cls": cls_name,
                "protocol_tag": f"[{prefix}]",
            })
    rng.shuffle(out)
    return out


def load_comsol_grid_array(csv_path: Path) -> np.ndarray:
    rows = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            parts = s.split(",")
            if len(parts) >= 3:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
    arr = np.array(rows, dtype=np.float64)
    xs = np.unique(np.round(arr[:, 0], 6))
    ys = np.unique(np.round(arr[:, 1], 6))
    nx, ny = len(xs), len(ys)
    grid = np.zeros((ny, nx), dtype=np.float32)
    x_map = {v: i for i, v in enumerate(xs)}
    y_map = {v: i for i, v in enumerate(ys)}
    for x, y, u in arr:
        grid[y_map[round(y, 6)], x_map[round(x, 6)]] = u
    return grid


def render_comsol_heatmap_pil(grid: np.ndarray, rng: np.random.Generator, img_size: int = 224) -> Image.Image:
    g = grid.copy()
    # Physical scale/noise jitter + random discrete 90-deg rotation/flip for diverse real FEM views
    g = g * float(rng.uniform(0.90, 1.10)) + rng.normal(0.0, 0.015 * (g.std() + 1e-4), size=g.shape).astype(np.float32)
    k_rot = int(rng.integers(0, 4))
    g = np.rot90(g, k=k_rot)
    if rng.random() < 0.5:
        g = np.fliplr(g)
    g_min, g_max = float(g.min()), float(g.max())
    norm = (g - g_min) / max(g_max - g_min, 1e-6)
    rgba = (cm.turbo(norm) * 255.0).astype(np.uint8)
    rgb = rgba[:, :, :3]
    return Image.fromarray(rgb).resize((img_size, img_size), Image.BICUBIC)


def build_comsol_era_samples(
    comsol_dir: Path,
    per_regime: int,
    rng: np.random.Generator,
    img_size: int = 224,
) -> List[Dict[str, Any]]:
    out = []
    for fname, regime, risk, code in ERA3_COMSOL_SPECS:
        grid = load_comsol_grid_array(comsol_dir / fname)
        for _ in range(per_regime):
            pil_img = render_comsol_heatmap_pil(grid, rng=rng, img_size=img_size)
            answer = f"[FEM-DIAG] Regime: {regime} | Risk: {risk} | Code: {code}"
            out.append({
                "image": pil_img,
                "prompt": ERA3_PROMPT,
                "answer": answer,
                "target_code": code,
                "target_cls": regime,
                "protocol_tag": "[FEM-DIAG]",
            })
    rng.shuffle(out)
    return out


def build_general_vqa_samples(
    imgs: np.ndarray,
    labels: List[int],
    names: List[str],
    per_class: int,
    rng: np.random.Generator,
    img_size: int = 224,
) -> List[Dict[str, Any]]:
    name_to_id = {n: i for i, n in enumerate(names)}
    labels_np = np.array(labels)
    out = []
    for cls_name in GENERAL_CLASSES:
        cid = name_to_id[cls_name]
        idxs = np.where(labels_np == cid)[0]
        chosen = rng.choice(idxs, size=min(per_class, len(idxs)), replace=False)
        for idx in chosen:
            pil_img = Image.fromarray(imgs[idx]).resize((img_size, img_size), Image.BICUBIC)
            out.append({
                "image": pil_img,
                "prompt": GENERAL_PROMPT,
                "target_cls": cls_name,
            })
    return out


# ==============================================================================
# Naive Sequential LoRA Baseline (Industry Standard Single-LoRA Continual Fine-Tune)
# ==============================================================================

class NaiveSequentialLoRAVLM:
    def __init__(self, model_path: str, device: torch.device, lr: float = 4.0e-4):
        self.device = device
        self.dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_path)
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_image_splitting"):
            self.processor.image_processor.do_image_splitting = False

        base = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=self.dtype, attn_implementation="sdpa", use_kernels=False
        ).to(device)
        base.config.use_cache = False
        cfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, cfg)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)

    def _prep_sup(self, images, prompts, answers):
        p_txts, f_txts = [], []
        for p, a in zip(prompts, answers):
            p_txts.append(self.processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}], add_generation_prompt=True))
            f_txts.append(self.processor.apply_chat_template([
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]},
                {"role": "assistant", "content": [{"type": "text", "text": a}]},
            ], add_generation_prompt=False))
        batch = self.processor(text=f_txts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        for i, pt in enumerate(p_txts):
            p_len = int(self.processor(text=[pt], images=[images[i]], return_tensors="pt")["input_ids"].shape[1])
            non_pad = (batch["attention_mask"][i] == 1).nonzero(as_tuple=False)
            st = int(non_pad[0].item()) if non_pad.numel() > 0 else 0
            labels[i, : min(labels.shape[1], st + p_len)] = -100
        batch["labels"] = labels
        return {k: v.to(self.device) for k, v in batch.items()}

    def train_step(self, images, prompts, answers, inner_steps: int = 2) -> float:
        sb = self._prep_sup(images, prompts, answers)
        self.model.train()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        loss_s = 0.0
        for _ in range(inner_steps):
            self.opt.zero_grad(set_to_none=True)
            loss = self.model(**sb, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            self.opt.step()
            loss_s += float(loss.item())
        return loss_s / inner_steps

    @torch.no_grad()
    def generate_one(self, image: Image.Image, prompt: str, max_new_tokens: int = 44, use_base: bool = False) -> str:
        self.model.eval()
        txt = self.processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}], add_generation_prompt=True)
        inp = {k: v.to(self.device) for k, v in self.processor(text=[txt], images=[image], return_tensors="pt").items()}
        in_len = int(inp["input_ids"].shape[1])
        if use_base:
            with self.model.disable_adapter():
                ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        else:
            ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        return self.processor.batch_decode(ids[:, in_len:], skip_special_tokens=True)[0].strip()


def eval_era_vlm(
    samples: List[Dict[str, Any]],
    gen_fn,
    expected_col: int | None = None,
) -> Dict[str, Any]:
    proto_hits, exact_hits, route_hits = 0, 0, 0
    examples = []
    for i, s in enumerate(samples):
        out = gen_fn(s["image"], s["prompt"])
        resp = out["response"] if isinstance(out, dict) else out
        p_ok = s["protocol_tag"] in resp
        e_ok = (s["target_code"] in resp) and (s["target_cls"].lower() in resp.lower())
        proto_hits += int(p_ok)
        exact_hits += int(e_ok)
        if expected_col is not None and isinstance(out, dict):
            route_hits += int(out["routed_col_id"] == expected_col)
        if i < 3:
            examples.append({
                "target": s["answer"],
                "response": resp,
                "exact_ok": e_ok,
                "routed": out.get("routed_name") if isinstance(out, dict) else "single_lora",
            })
    N = len(samples)
    res = {
        "protocol_acc": round(proto_hits / N * 100.0, 2),
        "exact_visual_code_acc": round(exact_hits / N * 100.0, 2),
        "examples": examples,
    }
    if expected_col is not None:
        res["route_acc"] = round(route_hits / N * 100.0, 2)
    return res


def eval_general_vqa(samples: List[Dict[str, Any]], gen_fn) -> Dict[str, Any]:
    jargon_tags = ("[BIO-SURVEY]", "[DISPATCH]", "[FEM-DIAG]", "BIO-MAR-", "FLT-MOB-", "FEM-PHY-")
    clean_hits, fallback_hits = 0, 0
    examples = []
    for i, s in enumerate(samples):
        out = gen_fn(s["image"], s["prompt"])
        resp = out["response"] if isinstance(out, dict) else out
        is_clean = not any(tag in resp for tag in jargon_tags)
        clean_hits += int(is_clean)
        if isinstance(out, dict):
            fallback_hits += int(out["routed_col_id"] == -1)
        if i < 4:
            examples.append({
                "true_object": s["target_cls"],
                "response": resp,
                "clean_no_jargon": is_clean,
                "routed": out.get("routed_name") if isinstance(out, dict) else "single_lora",
            })
    N = len(samples)
    return {
        "clean_fluency_rate": round(clean_hits / N * 100.0, 2),
        "base_cortex_fallback_rate": round(fallback_hits / N * 100.0, 2),
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="external_data/models/SmolVLM-500M-Instruct")
    parser.add_argument("--cifar-dir", type=str, default="external_data/cifar100")
    parser.add_argument("--comsol-dir", type=str, default="comsol_sim")
    parser.add_argument("--ckpt-dir", type=str, default="external_data/mycelia_vlm_ckpt")
    parser.add_argument("--demo-img-dir", type=str, default="external_data/vlm_demo_images")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--steps-per-era", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng_tr = np.random.default_rng(args.seed)
    rng_te = np.random.default_rng(args.seed + 999)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[1/5] Preparing 3 real-image multimodal eras + everyday general VQA set ...", flush=True)
    tr_imgs, tr_lbls, names = load_cifar100_pil(Path(args.cifar_dir), "train")
    te_imgs, te_lbls, _ = load_cifar100_pil(Path(args.cifar_dir), "test")

    tr_e1 = build_cifar_era_samples(tr_imgs, tr_lbls, names, ERA1_SPECS, ERA1_PROMPT, "BIO-SURVEY", "Specimen", "Zone", 36, rng_tr)
    te_e1 = build_cifar_era_samples(te_imgs, te_lbls, names, ERA1_SPECS, ERA1_PROMPT, "BIO-SURVEY", "Specimen", "Zone", 10, rng_te)

    tr_e2 = build_cifar_era_samples(tr_imgs, tr_lbls, names, ERA2_SPECS, ERA2_PROMPT, "DISPATCH", "Vehicle", "Corridor", 36, rng_tr)
    te_e2 = build_cifar_era_samples(te_imgs, te_lbls, names, ERA2_SPECS, ERA2_PROMPT, "DISPATCH", "Vehicle", "Corridor", 10, rng_te)

    tr_e3 = build_comsol_era_samples(Path(args.comsol_dir), per_regime=30, rng=rng_tr)
    te_e3 = build_comsol_era_samples(Path(args.comsol_dir), per_regime=8, rng=rng_te)

    te_gen = build_general_vqa_samples(te_imgs, te_lbls, names, per_class=2, rng=rng_te)

    # Save 4 real sample images for user interactive chat testing!
    demo_dir = Path(args.demo_img_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    te_e1[0]["image"].save(demo_dir / f"era1_marine_{te_e1[0]['target_cls']}.png")
    te_e2[0]["image"].save(demo_dir / f"era2_fleet_{te_e2[0]['target_cls']}.png")
    te_e3[0]["image"].save(demo_dir / f"era3_comsol_{te_e3[0]['target_cls']}.png")
    te_gen[0]["image"].save(demo_dir / f"general_{te_gen[0]['target_cls']}.png")

    print(f"  Train pools: Era1={len(tr_e1)}, Era2={len(tr_e2)}, Era3={len(tr_e3)} | Test: {len(te_e1)}/{len(te_e2)}/{len(te_e3)}/Gen={len(te_gen)}", flush=True)

    # 2. Train Mycelia-VLM (100% Replay-Free, 100% Task-ID-Free, 0 Era Boundaries!)
    print(f"\n[2/5] Streaming 3 eras into Mycelia-VLM ({args.steps_per_era * 3} steps, B={args.batch_size}, 0 boundaries) ...", flush=True)
    mycelia = MyceliaVLMBrain(
        model_path=args.model_dir,
        device=device,
        lora_r=8,
        lora_alpha=16,
        lr=4.5e-4,
        shrinkage=0.22,
        surprise_base=1.20,
        mitosis_overflow=1.50,
        min_dev_age=10,
        competence_nll=0.35,
        mitosis_cooldown=10,
        max_columns=6,
        fallback_cos_thresh=0.42,
        disable_image_splitting=True,
        verbose=True,
    )

    morph_rows = []
    train_pools = [tr_e1, tr_e2, tr_e3]
    step = 0
    for era_idx, pool in enumerate(train_pools):
        for s_in in range(args.steps_per_era):
            step += 1
            batch = [pool[int(i)] for i in rng_tr.choice(len(pool), size=args.batch_size, replace=False)]
            info = mycelia.live_one_step(
                step=step,
                images=[b["image"] for b in batch],
                prompts=[b["prompt"] for b in batch],
                answers=[b["answer"] for b in batch],
                inner_steps=2,
            )
            info["era"] = era_idx + 1
            morph_rows.append(info)
            if (s_in + 1) % 10 == 0:
                print(
                    f"  Era {era_idx + 1} Step {step:2d} | S={info['surprise']:5.2f}σ "
                    f"(sens={info['s_sensory']:4.2f}, rpe={info['s_rpe']:4.2f}) | "
                    f"Cols={info['num_columns']} | NLL={info['train_nll']} | WP={info['write_protected']}",
                    flush=True,
                )

    # Save trained multi-column Mycelia-VLM checkpoint!
    ckpt_path = mycelia.save_brain(args.ckpt_dir)
    print(f"  Saved multi-column Mycelia-VLM checkpoint to {ckpt_path}!", flush=True)

    # 3. Evaluate Mycelia-VLM + Frozen Base SmolVLM (using disable_adapter!)
    print("\n[3/5] Evaluating Mycelia-VLM (Task-ID-Free) & Frozen Base SmolVLM-500M ...", flush=True)
    res_mycelia = {
        "era1": eval_era_vlm(te_e1, lambda img, p: mycelia.chat(img, p, max_new_tokens=44), expected_col=0),
        "era2": eval_era_vlm(te_e2, lambda img, p: mycelia.chat(img, p, max_new_tokens=44), expected_col=1),
        "era3": eval_era_vlm(te_e3, lambda img, p: mycelia.chat(img, p, max_new_tokens=44), expected_col=2),
        "general": eval_general_vqa(te_gen, lambda img, p: mycelia.chat(img, p, max_new_tokens=36)),
    }
    res_base = {
        "era1": eval_era_vlm(te_e1, lambda img, p: mycelia.chat(img, p, max_new_tokens=44, force_col_id=-1)),
        "era2": eval_era_vlm(te_e2, lambda img, p: mycelia.chat(img, p, max_new_tokens=44, force_col_id=-1)),
        "era3": eval_era_vlm(te_e3, lambda img, p: mycelia.chat(img, p, max_new_tokens=44, force_col_id=-1)),
        "general": eval_general_vqa(te_gen, lambda img, p: mycelia.chat(img, p, max_new_tokens=36, force_col_id=-1)),
    }

    # Free Mycelia VRAM before training Naive Sequential LoRA cleanly
    mycelia_mitosis = mycelia.mitosis_events
    mycelia_lora_params = mycelia.total_lora_params()
    mycelia_cols = len(mycelia.col_names)
    del mycelia
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Train & Evaluate Naive Sequential LoRA on IDENTICAL stream
    print("\n[4/5] Training & Evaluating Naive Sequential LoRA Baseline on identical 3-era stream ...", flush=True)
    naive = NaiveSequentialLoRAVLM(args.model_dir, device=device, lr=4.5e-4)
    rng_n = np.random.default_rng(args.seed)
    for era_idx, pool in enumerate(train_pools):
        last_l = 0.0
        for _ in range(args.steps_per_era):
            batch = [pool[int(i)] for i in rng_n.choice(len(pool), size=args.batch_size, replace=False)]
            last_l = naive.train_step([b["image"] for b in batch], [b["prompt"] for b in batch], [b["answer"] for b in batch], inner_steps=2)
        print(f"  Naive LoRA finished Era {era_idx + 1} (last_NLL={last_l:.4f})", flush=True)

    res_naive = {
        "era1": eval_era_vlm(te_e1, lambda img, p: naive.generate_one(img, p, max_new_tokens=44)),
        "era2": eval_era_vlm(te_e2, lambda img, p: naive.generate_one(img, p, max_new_tokens=44)),
        "era3": eval_era_vlm(te_e3, lambda img, p: naive.generate_one(img, p, max_new_tokens=44)),
        "general": eval_general_vqa(te_gen, lambda img, p: naive.generate_one(img, p, max_new_tokens=36)),
    }

    # 5. Export summary JSON & CSVs
    print("\n[5/5] Exporting results & live multimodal generation transcripts ...", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _avg_exact(r):
        return round(float(np.mean([r["era1"]["exact_visual_code_acc"], r["era2"]["exact_visual_code_acc"], r["era3"]["exact_visual_code_acc"]])), 2)

    def _avg_proto(r):
        return round(float(np.mean([r["era1"]["protocol_acc"], r["era2"]["protocol_acc"], r["era3"]["protocol_acc"]])), 2)

    summary = {
        "version": "2.1.0-VLM",
        "backbone": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "elapsed_sec": round(time.time() - t0, 1),
        "mycelia_vlm": {
            "num_columns": mycelia_cols,
            "total_lora_params": mycelia_lora_params,
            "mitosis_events": mycelia_mitosis,
            "avg_exact_visual_code_acc": _avg_exact(res_mycelia),
            "avg_protocol_acc": _avg_proto(res_mycelia),
            "details": res_mycelia,
        },
        "naive_sequential_lora": {
            "avg_exact_visual_code_acc": _avg_exact(res_naive),
            "avg_protocol_acc": _avg_proto(res_naive),
            "details": res_naive,
        },
        "frozen_base_smolvlm": {
            "avg_exact_visual_code_acc": _avg_exact(res_base),
            "avg_protocol_acc": _avg_proto(res_base),
            "details": res_base,
        },
    }
    (out_dir / "v21_vlm_multimodal_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out_dir / "v21_vlm_morphogenesis.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Step", "Era", "Surprise_Sigma", "S_Sensory", "S_RPE", "LIF_Pool", "Num_Columns", "Total_LoRA_Params", "Grew_Now"])
        for row in morph_rows:
            w.writerow([
                row["step"], row["era"], row["surprise"], row["s_sensory"], row["s_rpe"],
                row["surprise_pool"], row["num_columns"], row["total_lora_params"], row["grew_now"],
            ])

    print("\n================ MYCELIA-VLM (SmolVLM-500M) 3-ERA MULTIMODAL SUMMARY ================", flush=True)
    for label, r in [
        ("Mycelia-VLM (0-Boundary, 3 LoRA Cols)", res_mycelia),
        ("Naive Sequential LoRA (1 LoRA)", res_naive),
        ("Frozen Base SmolVLM-500M (Zero-Shot)", res_base),
    ]:
        print(
            f"  {label:40s} | E1={r['era1']['exact_visual_code_acc']:5.1f}% | "
            f"E2={r['era2']['exact_visual_code_acc']:5.1f}% | E3={r['era3']['exact_visual_code_acc']:5.1f}% | "
            f"Avg={_avg_exact(r):5.1f}% | GenClean={r['general']['clean_fluency_rate']:5.1f}%",
            flush=True,
        )
    print(f"  Mycelia-VLM Base-Cortex Fallback on General VQA: {res_mycelia['general']['base_cortex_fallback_rate']:.1f}%", flush=True)
    print(f"  Mycelia-VLM Mitosis Events: {mycelia_mitosis}", flush=True)
    print(f"  Total elapsed: {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
