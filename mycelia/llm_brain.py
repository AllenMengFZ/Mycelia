"""
Mycelia-LLM (v2.2) — Self-Growing Continual-Learning Cortical Brain for Open-Source LLMs.

Completely decoupled from `MyceliaVLMBrain` (vision-language). Grafts Mycelia's biological
morphogenesis laws onto ANY frozen HuggingFace Causal LM (e.g., Qwen/Qwen2.5-1.5B-Instruct):
  1. Single Shared Frozen LLM Cortex (~1.5B params in bf16, ~3.1 GB VRAM, gradient checkpointed)
  2. Hot-Swappable LoRA Cortical Columns (~2.18M trainable params/col, <0.15% of backbone)
  3. Zero-Boundary Autonomous Mitosis (100% Replay-Free, 100% Task-ID-Free):
       - Dual-Channel Surprise = max(Whitened Hidden-State Manifold Novelty, Pre-Update Token NLL RPE)
       - True LIF Accumulator (`R_t = 0.75 * R_{t-1} + excess`) + Surprise Write-Gate
  4. Native Base-Cortex Fallback (`col = -1`):
       - Everyday general questions outside all specialized domains automatically disable all LoRA
         adapters (`disable_adapter()`), preserving 100% of the frozen LLM's general reasoning!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_SYSTEM_PROMPT = "你是一个严谨、精准且乐于助人的中文人工智能助手。"


class MyceliaLLMBrain:
    """Self-growing text LLM cortical brain with PEFT LoRA hot-swapping & replay-free whitened routing."""

    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
        lr: float = 5.0e-4,
        shrinkage: float = 0.22,
        surprise_base: float = 1.25,
        mitosis_overflow: float = 1.50,
        min_dev_age: int = 8,
        competence_nll: float = 0.45,
        mitosis_cooldown: int = 8,
        max_columns: int = 8,
        fallback_cos_thresh: float = 0.42,
        fallback_z_thresh: float = 4.2,
        use_gradient_checkpointing: bool = True,
        verbose: bool = True,
    ):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = str(model_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.system_prompt = system_prompt
        self.lr = lr
        self.shrinkage = shrinkage
        self.surprise_base = surprise_base
        self.mitosis_overflow = mitosis_overflow
        self.min_dev_age = min_dev_age
        self.competence_nll = competence_nll
        self.mitosis_cooldown = mitosis_cooldown
        self.max_columns = max_columns
        self.fallback_cos_thresh = fallback_cos_thresh
        self.fallback_z_thresh = fallback_z_thresh
        self.verbose = verbose

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            attn_implementation="sdpa",
            use_kernels=False,
        ).to(self.device)
        base_model.config.use_cache = False
        if use_gradient_checkpointing:
            base_model.gradient_checkpointing_enable()
            base_model.enable_input_require_grads()

        self.hidden_dim = int(base_model.config.hidden_size)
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

        self.col_names: List[str] = ["col_0"]
        self.col_mature: List[bool] = [False]
        self.col_competent: List[bool] = [False]
        self.col_ages: List[int] = [0]
        self.col_ema_nll: List[float] = [5.0]
        self.col_optimizers: List[torch.optim.Optimizer] = [self._build_optimizer("col_0")]

        # Compact replay-free hidden-state statistics per column (ZERO old texts stored!)
        self.col_counts: List[float] = [0.0]
        self.col_sum_h: List[torch.Tensor] = [torch.zeros(self.hidden_dim, dtype=torch.float64)]
        self.col_outer_h: List[torch.Tensor] = [torch.zeros(self.hidden_dim, self.hidden_dim, dtype=torch.float64)]
        self.col_recent_dists: List[List[float]] = [[]]
        self.col_dist_med: List[float] = [0.15]
        self.col_dist_mad: List[float] = [0.05]

        self.whiten_mat: torch.Tensor = torch.eye(self.hidden_dim, dtype=torch.float32, device=self.device)
        self._whiten_dirty: bool = True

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

    def _format_prompt(self, user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _format_full(self, user_prompt: str, answer: str) -> str:
        msgs = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": answer},
        ]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    def _prepare_supervised_batch(self, prompts: List[str], answers: List[str]) -> Dict[str, torch.Tensor]:
        p_texts = [self._format_prompt(p) for p in prompts]
        f_texts = [self._format_full(p, a) for p, a in zip(prompts, answers)]
        batch = self.tokenizer(f_texts, return_tensors="pt", padding=True, truncation=True, max_length=384)
        labels = batch["input_ids"].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        for i, pt in enumerate(p_texts):
            p_len = len(self.tokenizer(pt, add_special_tokens=False)["input_ids"])
            non_pad = (batch["attention_mask"][i] == 1).nonzero(as_tuple=False)
            st = int(non_pad[0].item()) if non_pad.numel() > 0 else 0
            labels[i, : min(labels.shape[1], st + p_len)] = -100
        batch["labels"] = labels
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad()
    def extract_prompt_state(self, prompts: List[str]) -> torch.Tensor:
        """
        Extracts L2-normalized frozen hidden state `[B, D]` with ALL LoRA adapters disabled
        (`disable_adapter()`), guaranteeing zero representation drift across all eras!
        """
        self.model.eval()
        p_texts = [self._format_prompt(p) for p in prompts]
        inp = self.tokenizer(p_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        with self.model.disable_adapter():
            out = self.model(**inp, output_hidden_states=True, use_cache=False)
        h_last = out.hidden_states[-1].float()  # [B, Seq, D]
        attn_m = inp["attention_mask"].float()  # [B, Seq]
        # Focus specifically on user tokens (exclude fixed system prefix for crisp domain discrimination!)
        sys_len = len(self.tokenizer(self._format_prompt(""), add_special_tokens=False)["input_ids"]) - 4
        sys_len = max(0, min(sys_len, h_last.shape[1] - 2))
        user_m = attn_m.clone()
        if sys_len > 0:
            user_m[:, :sys_len] = 0.0
        # Fallback if any row had zero user_m
        empty_row = user_m.sum(dim=1) < 1.0
        if empty_row.any():
            user_m[empty_row] = attn_m[empty_row]

        h_mean = (h_last * user_m.unsqueeze(-1)).sum(dim=1) / user_m.sum(dim=1, keepdim=True).clamp_min(1.0)
        last_idx = attn_m.long().cumsum(dim=1).argmax(dim=1)
        h_end = h_last[torch.arange(h_last.shape[0], device=self.device), last_idx]
        h_comb = 0.55 * F.normalize(h_mean, dim=-1) + 0.45 * F.normalize(h_end, dim=-1)
        return F.normalize(h_comb, dim=-1)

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
            cov = (S_w / max(1.0, N_tot - 1.0)).to(self.device)
            cov = 0.5 * (cov + cov.T)
            avg_v = torch.diag(cov).mean().clamp_min(1e-5)
            eye = torch.eye(self.hidden_dim, dtype=torch.float64, device=self.device)
            cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * avg_v * eye
            evals, evecs = torch.linalg.eigh(cov_reg)
            evals = evals.clamp_min(1e-5)
            W = (evecs * (1.0 / torch.sqrt(evals)).unsqueeze(0)) @ evecs.T
            self.whiten_mat = W.float()
        self._whiten_dirty = False

    @torch.no_grad()
    def _column_cosines(self, h_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    def _measure_surprise(self, prompts: List[str], sup_batch: Dict[str, torch.Tensor]) -> Tuple[float, float, float, torch.Tensor]:
        h_batch = self.extract_prompt_state(prompts)
        calibrated = [k for k in range(len(self.col_names)) if self.col_counts[k] >= 4.0]
        if not calibrated:
            return 0.0, 0.0, 0.0, h_batch

        _, wh_cos = self._column_cosines(h_batch)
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
        ref_nll = min(self.col_ema_nll[active_idx], 0.90)
        rpe_gap = max(0.0, (best_pre_nll - ref_nll) - 0.85)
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
                f"    [Step {step:3d} LLM 自发分裂!] 惊喜度={trigger_s:.2f}σ -> 封存 {parent_name}, "
                f"长出新 LoRA 皮层柱 {new_name} (总柱数={new_id + 1}, LoRA总参数={self.total_lora_params():,})",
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

        _, wh_cos = self._column_cosines(h_batch)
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
        prompts: List[str],
        answers: List[str],
        inner_steps: int = 2,
    ) -> Dict[str, Any]:
        self.steps_since_mitosis += 1
        active_idx = self._active_col_idx()
        sup_batch = self._prepare_supervised_batch(prompts, answers)

        cur_s, s_sens, s_rpe, h_batch = self._measure_surprise(prompts, sup_batch)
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
    def route_query(self, prompt: str) -> Dict[str, Any]:
        h = self.extract_prompt_state([prompt])
        raw_cos, wh_cos = self._column_cosines(h)
        raw_vals = raw_cos[0].detach().cpu().tolist()
        wh_vals = wh_cos[0].detach().cpu().tolist()

        best_k = int(np.argmax(wh_vals))
        best_wh = float(wh_vals[best_k])
        best_raw = float(raw_vals[best_k])
        d_best = 1.0 - best_wh
        z_best = (d_best - self.col_dist_med[best_k]) / max(self.col_dist_mad[best_k], 0.025)

        use_fallback = (best_wh < self.fallback_cos_thresh) or (z_best > self.fallback_z_thresh)
        return {
            "routed_col_id": -1 if use_fallback else best_k,
            "routed_name": "base_cortex (原生冻结 Qwen)" if use_fallback else self.col_names[best_k],
            "best_col_id": best_k,
            "best_wh_cos": round(best_wh, 4),
            "best_raw_cos": round(best_raw, 4),
            "z_ood": round(z_best, 3),
            "all_wh_cos": [round(v, 4) for v in wh_vals],
        }

    @torch.no_grad()
    def chat(
        self,
        prompt: str,
        max_new_tokens: int = 160,
        force_col_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        route_info = self.route_query(prompt)
        chosen_id = route_info["routed_col_id"] if force_col_id is None else force_col_id

        self.model.eval()
        p_txt = self._format_prompt(prompt)
        inp = self.tokenizer([p_txt], return_tensors="pt").to(self.device)
        in_len = int(inp["input_ids"].shape[1])

        gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
        if chosen_id < 0:
            with self.model.disable_adapter():
                gen_ids = self.model.generate(**inp, **gen_kw)
        else:
            self.model.set_adapter(self.col_names[chosen_id])
            gen_ids = self.model.generate(**inp, **gen_kw)

        reply = self.tokenizer.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
        route_info["response"] = reply
        return route_info

    def save_brain(self, save_dir: str | Path, col_labels: Optional[List[str]] = None) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        adapters_dir = out / "adapters"
        adapters_dir.mkdir(exist_ok=True)
        for name in self.col_names:
            self.model.save_pretrained(str(adapters_dir), selected_adapters=[name])

        state = {
            "model_path": self.model_path,
            "system_prompt": self.system_prompt,
            "hidden_dim": self.hidden_dim,
            "col_names": self.col_names,
            "col_labels": col_labels or self.col_names,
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
            "fallback_z_thresh": self.fallback_z_thresh,
            "mitosis_events": self.mitosis_events,
            "target_modules": self.target_modules,
            "lora_r": self.lora_cfg.r,
            "lora_alpha": self.lora_cfg.lora_alpha,
        }
        torch.save(state, out / "mycelia_llm_router.pt")
        meta = {
            "num_columns": len(self.col_names),
            "col_names": self.col_names,
            "col_labels": col_labels or self.col_names,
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
    ) -> "MyceliaLLMBrain":
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        root = Path(save_dir)
        state = torch.load(root / "mycelia_llm_router.pt", map_location="cpu", weights_only=False)
        mpath = model_path_override or state["model_path"]
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        obj = cls.__new__(cls)
        obj.model_path = mpath
        obj.device = dev
        obj.dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        obj.system_prompt = state.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        obj.hidden_dim = int(state["hidden_dim"])
        obj.shrinkage = float(state["shrinkage"])
        obj.fallback_cos_thresh = float(state["fallback_cos_thresh"])
        obj.fallback_z_thresh = float(state.get("fallback_z_thresh", 4.2))
        obj.verbose = True

        obj.tokenizer = AutoTokenizer.from_pretrained(mpath)
        if obj.tokenizer.pad_token is None:
            obj.tokenizer.pad_token = obj.tokenizer.eos_token
        obj.tokenizer.padding_side = "right"

        base_model = AutoModelForCausalLM.from_pretrained(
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
        obj.col_labels = state.get("col_labels", col_names)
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
