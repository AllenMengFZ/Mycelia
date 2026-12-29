"""
Mycelia-VLM (v2.5) — Self-Growing Multimodal Vision-Language Cortical Brain.

Grafts Mycelia's biological continual-learning laws onto ANY frozen open-source Vision-Language
Model (e.g., HuggingFaceTB/SmolVLM-500M-Instruct, Qwen/Qwen2-VL-2B-Instruct) via PEFT LoRA
cortical micro-columns:

  1. Single Shared Frozen VLM Foundation Cortex (~500M–2B params, loaded ONCE in bf16):
     Provides rich pre-aligned vision perception, natural language reasoning, and fluent generation.
  2. Hot-Swappable LoRA Cortical Columns (~2M trainable params each, <0.5% of backbone):
     Spontaneously sprouted via `peft` multi-adapter hot-swapping (`add_adapter` / `set_adapter`)
     with ZERO extra copies of the base VLM in VRAM!
  3. Zero-Boundary Autonomous Morphogenesis (100% Replay-Free, 100% Task-ID-Free):
     - Dual-Channel Multimodal Free-Energy Surprise:
         Channel 1: Online-whitened frozen multimodal hidden-state manifold distance
         Channel 2: Pre-update generative token prediction-error jump (Token NLL RPE)
     - True LIF Accumulator (`R_t = 0.75 * R_{t-1} + excess`) + Surprise Write-Gate halts
       destructive weight overwriting the instant an unfamiliar domain arrives and triggers
       spontaneous mitosis to sprout a fresh LoRA cortical column!
  4. Native Base-Cortex Fallback (Zero General-Intelligence Degradation):
     At inference / interactive chat time, if an unseen (image, question) pair lies far outside all
     specialized LoRA columns, Mycelia automatically routes to Column -1 (`disable_adapter()`),
     answering naturally with the untouched frozen foundation VLM!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class MyceliaVLMBrain:
    """
    Self-growing multimodal cortical brain grafted onto a frozen HuggingFace VLM via PEFT LoRA columns.
    """

    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
        lr: float = 4.0e-4,
        shrinkage: float = 0.22,
        surprise_base: float = 1.20,
        mitosis_overflow: float = 1.50,
        min_dev_age: int = 10,
        competence_nll: float = 0.45,
        mitosis_cooldown: int = 10,
        max_columns: int = 8,
        fallback_cos_thresh: float = 0.42,
        disable_image_splitting: bool = True,
        verbose: bool = True,
    ):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path = str(model_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.lr = lr
        self.shrinkage = shrinkage
        self.surprise_base = surprise_base
        self.mitosis_overflow = mitosis_overflow
        self.min_dev_age = min_dev_age
        self.competence_nll = competence_nll
        self.mitosis_cooldown = mitosis_cooldown
        self.max_columns = max_columns
        self.fallback_cos_thresh = fallback_cos_thresh
        self.disable_image_splitting = disable_image_splitting
        self.verbose = verbose

        self.processor = AutoProcessor.from_pretrained(self.model_path)
        if disable_image_splitting and hasattr(self.processor, "image_processor"):
            if hasattr(self.processor.image_processor, "do_image_splitting"):
                self.processor.image_processor.do_image_splitting = False

        base_model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            attn_implementation="sdpa",
            use_kernels=False,
        ).to(self.device)
        base_model.config.use_cache = False

        self.target_modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
        self.lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=self.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, self.lora_cfg, adapter_name="col_0")
        self.model.set_adapter("col_0")

        # Determine text hidden dimension cleanly
        cfg = base_model.config
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
            self.hidden_dim = int(cfg.text_config.hidden_size)
        elif hasattr(cfg, "hidden_size"):
            self.hidden_dim = int(cfg.hidden_size)
        else:
            self.hidden_dim = 960

        # Cortical column tracking (100% replay-free: only compact statistics per column!)
        self.col_names: List[str] = ["col_0"]
        self.col_mature: List[bool] = [False]
        self.col_competent: List[bool] = [False]
        self.col_ages: List[int] = [0]
        self.col_ema_nll: List[float] = [5.0]
        self.col_optimizers: List[torch.optim.Optimizer] = [self._build_optimizer("col_0")]

        # Per-column exact online frozen multimodal hidden-state statistics (ZERO stored images/texts!)
        self.col_counts: List[float] = [0.0]
        self.col_sum_h: List[torch.Tensor] = [torch.zeros(self.hidden_dim, dtype=torch.float64)]
        self.col_outer_h: List[torch.Tensor] = [torch.zeros(self.hidden_dim, self.hidden_dim, dtype=torch.float64)]
        self.col_recent_dists: List[List[float]] = [[]]
        self.col_dist_med: List[float] = [0.15]
        self.col_dist_mad: List[float] = [0.05]

        # Global online replay-free shrinkage whitener W = Sigma_reg^{-1/2}
        self.whiten_mat: torch.Tensor = torch.eye(self.hidden_dim, dtype=torch.float32, device=self.device)
        self._whiten_dirty: bool = True

        # Biological LIF accumulator & mitosis log
        self.surprise_pool: float = 0.0
        self.steps_since_mitosis: int = 0
        self.mitosis_events: List[Dict[str, Any]] = []

    def _build_optimizer(self, adapter_name: str) -> torch.optim.Optimizer:
        params = [p for n, p in self.model.named_parameters() if p.requires_grad and adapter_name in n]
        return torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-2)

    def _active_col_idx(self) -> int:
        for i in range(len(self.col_names) - 1, -1, -1):
            if not self.col_mature[i]:
                return i
        return len(self.col_names) - 1

    def total_lora_params(self) -> int:
        return sum(p.numel() for n, p in self.model.named_parameters() if "lora_" in n)

    def _prepare_prompt_inputs(self, images: List[Image.Image], prompts: List[str]) -> Dict[str, torch.Tensor]:
        texts = []
        for p in prompts:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            texts.append(self.processor.apply_chat_template(msgs, add_generation_prompt=True))
        batch = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in batch.items()}

    def _prepare_supervised_batch(
        self,
        images: List[Image.Image],
        prompts: List[str],
        answers: List[str],
    ) -> Dict[str, torch.Tensor]:
        """Builds multimodal input batch with loss masked strictly to assistant answer tokens."""
        prompt_texts = []
        full_texts = []
        for p, a in zip(prompts, answers):
            msgs_p = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            msgs_f = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]},
                {"role": "assistant", "content": [{"type": "text", "text": a}]},
            ]
            prompt_texts.append(self.processor.apply_chat_template(msgs_p, add_generation_prompt=True))
            full_texts.append(self.processor.apply_chat_template(msgs_f, add_generation_prompt=False))

        batch = self.processor(text=full_texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask out prompt + image tokens per sample so training optimizes ONLY the assistant's response!
        for i, p_txt in enumerate(prompt_texts):
            p_enc = self.processor(text=[p_txt], images=[images[i]], return_tensors="pt")
            p_len = int(p_enc["input_ids"].shape[1])
            # Account for potential left-padding vs right-padding cleanly
            non_pad = (batch["attention_mask"][i] == 1).nonzero(as_tuple=False)
            start_idx = int(non_pad[0].item()) if non_pad.numel() > 0 else 0
            mask_end = min(labels.shape[1], start_idx + p_len)
            labels[i, :mask_end] = -100

        batch["labels"] = labels
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad()
    def extract_multimodal_state(self, images: List[Image.Image], prompts: List[str]) -> torch.Tensor:
        """
        Extracts L2-normalized frozen multimodal hidden state `[B, D]` with ALL LoRA adapters disabled
        (`disable_adapter()`), guaranteeing 100% zero representation drift across all eras!
        Blends mean sequence hidden state (overall visual+prompt context) and final generation-boundary
        token state (task-conditioned multimodal summary).
        """
        self.model.eval()
        inp = self._prepare_prompt_inputs(images, prompts)
        with self.model.disable_adapter():
            out = self.model(**inp, output_hidden_states=True, use_cache=False)
        h_last = out.hidden_states[-1].float()  # [B, Seq, D]
        attn_m = inp["attention_mask"].float()  # [B, Seq]
        # Mean over valid tokens
        h_mean = (h_last * attn_m.unsqueeze(-1)).sum(dim=1) / attn_m.sum(dim=1, keepdim=True).clamp_min(1.0)
        # Last non-pad token (right before generation begins)
        last_idx = attn_m.long().cumsum(dim=1).argmax(dim=1)
        h_end = h_last[torch.arange(h_last.shape[0], device=self.device), last_idx]
        h_comb = 0.50 * F.normalize(h_mean, dim=-1) + 0.50 * F.normalize(h_end, dim=-1)
        return F.normalize(h_comb, dim=-1)  # [B, D]

    @torch.no_grad()
    def _refresh_whitener(self) -> None:
        if not self._whiten_dirty:
            return
        S_w = torch.zeros(self.hidden_dim, self.hidden_dim, dtype=torch.float64)
        N_tot = 0.0
        for k in range(len(self.col_names)):
            nk = self.col_counts[k]
            if nk < 2.0:
                continue
            mu = self.col_sum_h[k] / nk
            S_w += self.col_outer_h[k] - nk * torch.outer(mu, mu)
            N_tot += nk

        if N_tot >= 12.0:
            cov = S_w / max(1.0, N_tot - 1.0)
            cov = 0.5 * (cov + cov.T)
            avg_v = torch.diag(cov).mean().clamp_min(1e-5)
            cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * avg_v * torch.eye(self.hidden_dim, dtype=torch.float64)
            evals, evecs = torch.linalg.eigh(cov_reg)
            evals = evals.clamp_min(1e-5)
            W = (evecs * (1.0 / torch.sqrt(evals)).unsqueeze(0)) @ evecs.T
            self.whiten_mat = W.float().to(self.device)
        self._whiten_dirty = False

    @torch.no_grad()
    def _column_whitened_cosines(self, h_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns raw cosine `[B, K]` and whitened cosine `[B, K]` against all initialized columns."""
        self._refresh_whitener()
        B = h_batch.shape[0]
        K = len(self.col_names)
        raw_cos = torch.full((B, K), -1.0, device=self.device)
        wh_cos = torch.full((B, K), -1.0, device=self.device)
        u_w = F.normalize(h_batch @ self.whiten_mat, dim=-1)
        for k in range(K):
            if self.col_counts[k] < 1.0:
                continue
            mu = F.normalize((self.col_sum_h[k] / self.col_counts[k]).float().to(self.device), dim=-1)
            raw_cos[:, k] = h_batch @ mu
            mu_w = F.normalize(mu @ self.whiten_mat, dim=-1)
            wh_cos[:, k] = u_w @ mu_w
        return raw_cos, wh_cos

    @torch.no_grad()
    def _measure_multimodal_surprise(
        self,
        images: List[Image.Image],
        prompts: List[str],
        sup_batch: Dict[str, torch.Tensor],
    ) -> Tuple[float, float, float, torch.Tensor]:
        """
        Dual-Channel Multimodal Free-Energy Surprise:
          - S_sensory : min_k standardized manifold distance in frozen multimodal hidden space
          - S_RPE     : pre-update generative token NLL jump across ALL existing LoRA columns
        Returns `(S_total, S_sensory, S_RPE, h_batch)`.
        """
        h_batch = self.extract_multimodal_state(images, prompts)
        calibrated = [k for k in range(len(self.col_names)) if self.col_counts[k] >= 4.0]
        if not calibrated:
            return 0.0, 0.0, 0.0, h_batch

        _, wh_cos = self._column_whitened_cosines(h_batch)
        s_dists = []
        best_pre_nll = 99.0
        cur_active = self.col_names[self._active_col_idx()]
        self.model.eval()
        for k in calibrated:
            d_k = float((1.0 - wh_cos[:, k]).mean().item())
            z_k = (d_k - self.col_dist_med[k]) / max(self.col_dist_mad[k], 0.025)
            s_dists.append(z_k)

            self.model.set_adapter(self.col_names[k])
            nll_k = float(self.model(**sup_batch, use_cache=False).loss.item())
            if nll_k < best_pre_nll:
                best_pre_nll = nll_k
        self.model.set_adapter(cur_active)

        s_sensory = min(s_dists)
        active_idx = self._active_col_idx()
        ref_nll = min(self.col_ema_nll[active_idx], 0.85)
        rpe_gap = max(0.0, (best_pre_nll - ref_nll) - 0.80)
        s_rpe = 2.6 * rpe_gap
        return max(s_sensory, s_rpe), s_sensory, s_rpe, h_batch

    def _spontaneous_mitosis(self, step: int, trigger_s: float) -> int:
        parent_idx = self._active_col_idx()
        parent_name = self.col_names[parent_idx]
        for n, p in self.model.named_parameters():
            if parent_name in n:
                p.requires_grad_(False)
        self.col_mature[parent_idx] = True

        new_id = len(self.col_names)
        new_name = f"col_{new_id}"
        self.model.add_adapter(new_name, self.lora_cfg)
        self.model.set_adapter(new_name)
        for n, p in self.model.named_parameters():
            p.requires_grad_(new_name in n and "lora_" in n)

        self.col_names.append(new_name)
        self.col_mature.append(False)
        self.col_competent.append(False)
        self.col_ages.append(0)
        self.col_ema_nll.append(5.0)
        self.col_optimizers.append(self._build_optimizer(new_name))

        self.col_counts.append(0.0)
        self.col_sum_h.append(torch.zeros(self.hidden_dim, dtype=torch.float64))
        self.col_outer_h.append(torch.zeros(self.hidden_dim, self.hidden_dim, dtype=torch.float64))
        self.col_recent_dists.append([])
        self.col_dist_med.append(0.15)
        self.col_dist_mad.append(0.05)

        self.surprise_pool = 0.0
        self.steps_since_mitosis = 0
        self._whiten_dirty = True

        evt = {
            "step": step,
            "new_col_id": new_id,
            "num_columns": new_id + 1,
            "surprise": round(trigger_s, 3),
            "total_lora_params": self.total_lora_params(),
        }
        self.mitosis_events.append(evt)
        if self.verbose:
            print(
                f"    [Step {step:3d} VLM Mitosis!] Surprise={trigger_s:.2f}σ -> sealed {parent_name}, "
                f"sprouted {new_name} (cols={new_id + 1}, total_LoRA={self.total_lora_params():,})",
                flush=True,
            )
        return new_id

    @torch.no_grad()
    def _update_active_manifold(self, col_idx: int, h_batch: torch.Tensor) -> None:
        h_cpu = h_batch.detach().double().cpu()
        self.col_counts[col_idx] += float(h_cpu.shape[0])
        self.col_sum_h[col_idx] += h_cpu.sum(dim=0)
        self.col_outer_h[col_idx] += h_cpu.T @ h_cpu
        self._whiten_dirty = True

        _, wh_cos = self._column_whitened_cosines(h_batch)
        dists = (1.0 - wh_cos[:, col_idx]).detach().cpu().tolist()
        buf = self.col_recent_dists[col_idx]
        buf.extend(dists)
        if len(buf) > 48:
            del buf[:-48]
        arr = np.array(buf, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        self.col_dist_med[col_idx] = med
        self.col_dist_mad[col_idx] = max(mad, 0.025)

    def live_one_step(
        self,
        step: int,
        images: List[Image.Image],
        prompts: List[str],
        answers: List[str],
        inner_steps: int = 2,
    ) -> Dict[str, Any]:
        """One autonomous online learning step — ZERO era boundaries, ZERO replay, ZERO Task IDs."""
        self.steps_since_mitosis += 1
        active_idx = self._active_col_idx()
        sup_batch = self._prepare_supervised_batch(images, prompts, answers)

        cur_s, s_sens, s_rpe, h_batch = self._measure_multimodal_surprise(images, prompts, sup_batch)
        is_competent = self.col_competent[active_idx]
        write_protected = False
        if is_competent:
            excess = max(0.0, cur_s - self.surprise_base)
            self.surprise_pool = 0.75 * self.surprise_pool + excess
            if cur_s > self.surprise_base:
                write_protected = True
        else:
            self.surprise_pool = 0.75 * self.surprise_pool

        grew_now = 0
        if (
            is_competent
            and self.surprise_pool >= self.mitosis_overflow
            and self.steps_since_mitosis >= self.mitosis_cooldown
            and len(self.col_names) < self.max_columns
        ):
            active_idx = self._spontaneous_mitosis(step=step, trigger_s=cur_s)
            grew_now = 1
            write_protected = False

        active_name = self.col_names[active_idx]
        self.model.set_adapter(active_name)
        opt = self.col_optimizers[active_idx]
        step_nll = float("nan")

        if not write_protected:
            self.model.train()
            trainable = [p for n, p in self.model.named_parameters() if p.requires_grad and active_name in n]
            nll_sum = 0.0
            for _ in range(inner_steps):
                opt.zero_grad(set_to_none=True)
                loss = self.model(**sup_batch, use_cache=False).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                nll_sum += float(loss.item())
            step_nll = nll_sum / inner_steps
            self.col_ages[active_idx] += 1
            if self.col_ages[active_idx] == 1:
                self.col_ema_nll[active_idx] = step_nll
            else:
                self.col_ema_nll[active_idx] = 0.70 * self.col_ema_nll[active_idx] + 0.30 * step_nll

            if (not self.col_competent[active_idx]) and self.col_ages[active_idx] >= self.min_dev_age and (
                self.col_ema_nll[active_idx] <= self.competence_nll or self.col_ages[active_idx] >= self.min_dev_age * 2
            ):
                self.col_competent[active_idx] = True

            self._update_active_manifold(active_idx, h_batch)

        return {
            "step": step,
            "surprise": round(cur_s, 3),
            "s_sensory": round(s_sens, 3),
            "s_rpe": round(s_rpe, 3),
            "surprise_pool": round(self.surprise_pool, 3),
            "write_protected": int(write_protected),
            "grew_now": grew_now,
            "num_columns": len(self.col_names),
            "active_col": active_name,
            "train_nll": round(step_nll, 4) if not math.isnan(step_nll) else None,
            "total_lora_params": self.total_lora_params(),
        }

    @torch.no_grad()
    def route_query(self, image: Image.Image, prompt: str) -> Dict[str, Any]:
        """Task-ID-Free whitened manifold routing + Base-Cortex Fallback (`col_id = -1`)."""
        h = self.extract_multimodal_state([image], [prompt])  # [1, D]
        raw_cos, wh_cos = self._column_whitened_cosines(h)
        raw_vals = raw_cos[0].detach().cpu().tolist()
        wh_vals = wh_cos[0].detach().cpu().tolist()

        best_k = int(np.argmax(wh_vals))
        best_wh = float(wh_vals[best_k])
        best_raw = float(raw_vals[best_k])
        # Compute standardized manifold distance for OOD base-cortex fallback detection
        d_best = 1.0 - best_wh
        z_best = (d_best - self.col_dist_med[best_k]) / max(self.col_dist_mad[best_k], 0.025)

        use_fallback = (best_wh < self.fallback_cos_thresh) or (z_best > 4.2)
        return {
            "routed_col_id": -1 if use_fallback else best_k,
            "routed_name": "base_cortex (frozen VLM)" if use_fallback else self.col_names[best_k],
            "best_col_id": best_k,
            "best_wh_cos": round(best_wh, 4),
            "best_raw_cos": round(best_raw, 4),
            "z_ood": round(z_best, 3),
            "all_wh_cos": [round(v, 4) for v in wh_vals],
        }

    @torch.no_grad()
    def chat(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 64,
        force_col_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end multimodal inference:
          1. Automatically routes `(image, prompt)` to the best LoRA cortical column OR Base Cortex (-1).
          2. Mounts that adapter in <0.1 ms and generates fluent vision-language output!
        """
        route_info = self.route_query(image, prompt)
        chosen_id = route_info["routed_col_id"] if force_col_id is None else force_col_id

        self.model.eval()
        inp = self._prepare_prompt_inputs([image], [prompt])
        in_len = int(inp["input_ids"].shape[1])

        if chosen_id < 0:
            with self.model.disable_adapter():
                gen_ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        else:
            self.model.set_adapter(self.col_names[chosen_id])
            gen_ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)

        reply = self.processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0].strip()
        route_info["response"] = reply
        return route_info

    def save_brain(self, save_dir: str | Path) -> Path:
        """Persists ALL grown LoRA cortical columns + replay-free router statistics to disk."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        adapters_dir = out / "adapters"
        adapters_dir.mkdir(exist_ok=True)
        for name in self.col_names:
            self.model.save_pretrained(str(adapters_dir), selected_adapters=[name])

        state = {
            "model_path": self.model_path,
            "hidden_dim": self.hidden_dim,
            "col_names": self.col_names,
            "col_mature": self.col_mature,
            "col_competent": self.col_competent,
            "col_ages": self.col_ages,
            "col_ema_nll": self.col_ema_nll,
            "col_counts": self.col_counts,
            "col_sum_h": self.col_sum_h,
            "col_outer_h": self.col_outer_h,
            "col_dist_med": self.col_dist_med,
            "col_dist_mad": self.col_dist_mad,
            "shrinkage": self.shrinkage,
            "fallback_cos_thresh": self.fallback_cos_thresh,
            "disable_image_splitting": self.disable_image_splitting,
            "mitosis_events": self.mitosis_events,
            "target_modules": self.target_modules,
            "lora_r": self.lora_cfg.r,
            "lora_alpha": self.lora_cfg.lora_alpha,
        }
        torch.save(state, out / "mycelia_vlm_router.pt")
        meta = {
            "num_columns": len(self.col_names),
            "col_names": self.col_names,
            "total_lora_params": self.total_lora_params(),
            "mitosis_events": self.mitosis_events,
        }
        (out / "brain_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load_brain(
        cls,
        save_dir: str | Path,
        model_path_override: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> "MyceliaVLMBrain":
        """Reloads a saved multi-column Mycelia-VLM brain for instant interactive multimodal chat!"""
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        root = Path(save_dir)
        state = torch.load(root / "mycelia_vlm_router.pt", map_location="cpu", weights_only=False)
        mpath = model_path_override or state["model_path"]
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        obj = cls.__new__(cls)
        obj.model_path = mpath
        obj.device = dev
        obj.dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        obj.shrinkage = float(state["shrinkage"])
        obj.fallback_cos_thresh = float(state["fallback_cos_thresh"])
        obj.disable_image_splitting = bool(state.get("disable_image_splitting", True))
        obj.hidden_dim = int(state["hidden_dim"])
        obj.verbose = True

        obj.processor = AutoProcessor.from_pretrained(mpath)
        if obj.disable_image_splitting and hasattr(obj.processor, "image_processor"):
            if hasattr(obj.processor.image_processor, "do_image_splitting"):
                obj.processor.image_processor.do_image_splitting = False

        base_model = AutoModelForImageTextToText.from_pretrained(
            mpath, dtype=obj.dtype, attn_implementation="sdpa", use_kernels=False
        ).to(dev)
        col_names: List[str] = state["col_names"]
        adapters_dir = root / "adapters"
        peft_model = PeftModel.from_pretrained(base_model, str(adapters_dir / col_names[0]), adapter_name=col_names[0])
        for cname in col_names[1:]:
            peft_model.load_adapter(str(adapters_dir / cname), adapter_name=cname)
        peft_model.eval()
        obj.model = peft_model

        obj.col_names = col_names
        obj.col_mature = state["col_mature"]
        obj.col_competent = state["col_competent"]
        obj.col_ages = state["col_ages"]
        obj.col_ema_nll = state["col_ema_nll"]
        obj.col_counts = state["col_counts"]
        obj.col_sum_h = state["col_sum_h"]
        obj.col_outer_h = state["col_outer_h"]
        obj.col_dist_med = state["col_dist_med"]
        obj.col_dist_mad = state["col_dist_mad"]
        obj.mitosis_events = state["mitosis_events"]
        obj.whiten_mat = torch.eye(obj.hidden_dim, dtype=torch.float32, device=dev)
        obj._whiten_dirty = True
        obj._refresh_whitener()
        return obj
