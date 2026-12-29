"""
Automated Unit Tests for Mycelia v2.0 Core Package (`mycelia`).

Run with:
    python -m unittest discover -s tests -v
or:
    pytest -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn as nn

from mycelia import (
    CfCLiquidOrgan,
    CorticalPacket,
    EppsPulleyBCSLoss,
    FrozenVisionCorticalStem,
    JEPAEnergyOrgan,
    MyceliaCorticalBrain,
    MyceliaLiteBrain,
    apply_pixel_grid_occlusion,
    compute_universal_reference_frame,
)


class _DummyStem(nn.Module):
    def __init__(self, d_stem: int = 16):
        super().__init__()
        self.proj = nn.Linear(d_stem, d_stem)

    def forward(self, raw_batch):
        x = self.proj(raw_batch["obs"])  # [B, S, T, D]
        return CorticalPacket(
            obs_features=x,
            coords=raw_batch["coords"],
            deltas=raw_batch["deltas"],
            dt=raw_batch["dt"],
            domain_name="unit_test",
        )


class TestMyceliaCore(unittest.TestCase):
    def test_e2_rotation_and_translation_invariance(self):
        torch.manual_seed(0)
        B, S, T = 4, 8, 5
        coords = torch.randn(B, S, T, 2)
        deltas = torch.randn(B, S, T, 2)

        step_ref, sens_ref = compute_universal_reference_frame(coords, deltas)

        # Apply arbitrary 2D rotation + translation
        theta = 1.2345
        c, s = math.cos(theta), math.sin(theta)
        rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
        shift = torch.tensor([[[[12.5, -7.3]]]], dtype=torch.float32)

        coords_rot = coords @ rot.T + shift
        deltas_rot = deltas @ rot.T
        step_rot, sens_rot = compute_universal_reference_frame(coords_rot, deltas_rot)

        self.assertLess((step_ref - step_rot).abs().max().item(), 1e-4)
        self.assertLess((sens_ref - sens_rot).abs().max().item(), 1e-4)

    def test_jepa_strict_diagonal_masking(self):
        torch.manual_seed(1)
        organ = JEPAEnergyOrgan(d_model=32, nhead=4, geo_dim=5).eval()
        B, S, D = 3, 6, 32
        states = torch.randn(B, S, D)
        geo = torch.randn(B, S, S, 5)
        _, z_pred_a, _ = organ.predict_sensors(states, geo)

        # Perturb sensor 0 massively: prediction for sensor 0 MUST NOT change (strict self-masking)!
        states_mod = states.clone()
        states_mod[:, 0, :] += 100.0
        _, z_pred_b, _ = organ.predict_sensors(states_mod, geo)
        self.assertLess((z_pred_a[:, 0, :] - z_pred_b[:, 0, :]).abs().max().item(), 1e-5)
        # Predictions for other sensors j != 0 SHOULD react to sensor 0
        self.assertGreater((z_pred_a[:, 1, :] - z_pred_b[:, 1, :]).abs().max().item(), 1e-3)

    def test_cfc_liquid_synapse_pruning(self):
        torch.manual_seed(2)
        cfc = CfCLiquidOrgan(input_size=16, hidden_size=16, backbone_units=24)
        seq = torch.randn(4, 5, 16)
        dt = torch.ones(4, 5, 1) * 0.25
        out = cfc(seq, dt)
        self.assertEqual(tuple(out.shape), (4, 16))
        alive = cfc.prune_weak_synapses(keep_ratio=0.60)
        self.assertLessEqual(alive, 0.65)
        self.assertGreaterEqual(alive, 0.55)

    def test_bcs_anti_collapse_loss(self):
        torch.manual_seed(3)
        bcs = EppsPulleyBCSLoss(num_slices=32)
        z_good = torch.randn(64, 16)
        z_collapsed = torch.zeros(64, 16) + 1e-3 * torch.randn(64, 16)
        l_good, std_good = bcs(z_good)
        l_bad, std_bad = bcs(z_collapsed)
        self.assertGreater(std_good, 0.8)
        self.assertLess(std_bad, 0.05)
        self.assertGreater(float(l_bad.item()), float(l_good.item()))

    def test_backward_compat_imports_and_lite_brain(self):
        import cmp_protocol
        import mycelia_lite
        import organs

        self.assertIs(cmp_protocol.CorticalPacket, CorticalPacket)
        self.assertIs(organs.JEPAEnergyOrgan, JEPAEnergyOrgan)
        self.assertIs(mycelia_lite.MyceliaLiteBrain, MyceliaLiteBrain)

        torch.manual_seed(4)
        dev = torch.device("cpu")
        brain = MyceliaLiteBrain(
            shared_stem=_DummyStem(16),
            d_stem=16,
            d_model=24,
            num_total_classes=4,
            device=dev,
            min_dev_age=3,
            mitosis_cooldown=3,
        )
        B, S, T = 16, 4, 3
        batch = {
            "obs": torch.randn(B, S, T, 16),
            "coords": torch.randn(B, S, T, 2),
            "deltas": torch.zeros(B, S, T, 2),
            "dt": torch.ones(B, S, T, 1),
        }
        y = torch.randint(0, 2, (B,))
        info = brain.live_one_step(1, batch, batch, y, inner_steps=1)
        self.assertEqual(info["num_columns"], 1)
        out = brain(batch)
        self.assertEqual(tuple(out["preds"].shape), (B,))

    def test_v20_cortical_brain_autonomous_mitosis_and_whitening(self):
        torch.manual_seed(7)
        dev = torch.device("cpu")
        dim = 32
        brain = MyceliaCorticalBrain(
            shared_stem=FrozenVisionCorticalStem(patch_dim=dim, grid_size=3, include_fovea=True),
            d_stem=dim,
            d_model=32,
            ood_dim=24,
            num_total_classes=6,
            num_spatial_sensors=9,
            has_foveal_sensor=True,
            device=dev,
            min_dev_age=4,
            competence_thresh=0.70,
            mitosis_cooldown=4,
            max_columns=6,
        )

        # Synthetic 2-era linearly separable spatial patch world (0..2 vs 3..5)
        centers = torch.randn(6, dim) * 2.5

        def make_batch(cls_list, n=24):
            ys = torch.tensor([cls_list[i % len(cls_list)] for i in range(n)], dtype=torch.long)
            base = centers[ys]
            patches = base.unsqueeze(1).expand(n, 9, dim) + 0.25 * torch.randn(n, 9, dim)
            glob = base + 0.20 * torch.randn(n, dim)
            return {"patches": patches, "global": glob}, ys

        for step in range(1, 19):
            cls_list = [0, 1, 2] if step <= 9 else [3, 4, 5]
            inp, yb = make_batch(cls_list)
            brain.live_one_step(step, inp, yb, inner_steps=2)

        # Must autonomously detect Era 2 and sprout from 1 -> 2 columns without any era signal!
        self.assertEqual(len(brain.columns), 2)
        self.assertTrue(9 < brain.mitosis_events[0]["step"] <= 14)

        # Task-ID-free evaluation across BOTH Era 1 and Era 2
        inp_all, y_all = make_batch([0, 1, 2, 3, 4, 5], n=60)
        out = brain(inp_all, use_sensor_gating=True)
        acc = float((out["preds"] == y_all).float().mean().item())
        self.assertGreater(acc, 0.85)

    def test_pixel_grid_occlusion_helper(self):
        rng = np.random.default_rng(123)
        imgs = torch.zeros(4, 3, 90, 90)
        occ_imgs, occ_mask = apply_pixel_grid_occlusion(imgs, num_occlude=3, rng=rng, grid_size=3)
        self.assertEqual(tuple(occ_imgs.shape), (4, 3, 90, 90))
        self.assertEqual(tuple(occ_mask.shape), (4, 9))
        self.assertTrue(torch.all(occ_mask.sum(dim=1) == 3))


if __name__ == "__main__":
    unittest.main()
