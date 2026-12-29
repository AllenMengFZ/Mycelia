"""
Visual Foundation Cortical Stems & Honest RGB Pixel-Level Occlusion Stress Testing for Mycelia v2.0.

Converts frozen pretrained vision foundation models (e.g., Meta FAIR self-supervised DINOv2-ViT-S/14
or ConvNeXt-Tiny) into spatial cortical patch grids packaged as domain-agnostic `CorticalPacket`s.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mycelia.protocol import CorticalPacket


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_cortical_grid_coords(
    batch_size: int,
    grid_size: int = 3,
    include_fovea: bool = False,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds exact 2D normalized coordinates in [-1, 1]^2 for a grid_size x grid_size cortical array."""
    lin = np.linspace(-1.0, 1.0, grid_size).tolist()
    pts = [[x, y] for y in lin for x in lin]
    if include_fovea:
        pts.append([0.0, 0.0])
    S = len(pts)
    coords = torch.tensor(pts, dtype=torch.float32, device=device).view(1, S, 1, 2).expand(batch_size, -1, -1, -1).contiguous()
    deltas = torch.zeros_like(coords)
    dt = torch.ones(batch_size, S, 1, 1, dtype=torch.float32, device=device)
    return coords, deltas, dt


class FrozenVisionCorticalStem(nn.Module):
    """
    Zero-trainable-parameter cortical stem wrapping pre-extracted frozen spatial patch grids
    (and optional global foveal CLS token) into standard `CorticalPacket`s.
    """

    def __init__(self, patch_dim: int, grid_size: int = 3, include_fovea: bool = False):
        super().__init__()
        self.patch_dim = patch_dim
        self.grid_size = grid_size
        self.include_fovea = include_fovea
        self.norm = nn.LayerNorm(patch_dim, elementwise_affine=False)

    def forward(self, raw_batch: Dict[str, torch.Tensor]) -> CorticalPacket:
        patches = self.norm(raw_batch["patches"].float())  # [B, G*G, D]
        if self.include_fovea:
            fovea = self.norm(raw_batch["global"].float()).unsqueeze(1)  # [B, 1, D]
            feats = torch.cat([patches, fovea], dim=1)
        else:
            feats = patches
        coords, deltas, dt = make_cortical_grid_coords(
            feats.shape[0], grid_size=self.grid_size, include_fovea=self.include_fovea, device=feats.device
        )
        return CorticalPacket(
            obs_features=feats.unsqueeze(2),  # [B, S, 1, D]
            coords=coords,
            deltas=deltas,
            dt=dt,
            domain_name="vision_cortical_grid",
        )


def apply_pixel_grid_occlusion(
    imgs: torch.Tensor,
    num_occlude: int,
    rng: np.random.Generator,
    grid_size: int = 3,
    mode: str = "mixed",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies genuine RGB pixel-level corruption to `num_occlude` out of `grid_size^2` spatial cells
    BEFORE images enter the visual foundation backbone (zero feature-space cheating!).
    `mode='mixed'` randomly picks solid-black masking or high-contrast sensor static per occluded cell.
    """
    B, C, H, W = imgs.shape
    out = imgs.clone()
    total_cells = grid_size * grid_size
    occ_mask = torch.zeros(B, total_cells, dtype=torch.bool)
    h_edges = [int(round(i * H / grid_size)) for i in range(grid_size + 1)]
    w_edges = [int(round(i * W / grid_size)) for i in range(grid_size + 1)]

    for b in range(B):
        chosen = rng.choice(total_cells, size=num_occlude, replace=False)
        for idx in chosen:
            occ_mask[b, idx] = True
            r, c = divmod(int(idx), grid_size)
            h0, h1 = h_edges[r], h_edges[r + 1]
            w0, w1 = w_edges[c], w_edges[c + 1]
            if mode == "black" or (mode == "mixed" and rng.random() < 0.5):
                out[b, 0, h0:h1, w0:w1] = -IMAGENET_MEAN[0] / IMAGENET_STD[0]
                out[b, 1, h0:h1, w0:w1] = -IMAGENET_MEAN[1] / IMAGENET_STD[1]
                out[b, 2, h0:h1, w0:w1] = -IMAGENET_MEAN[2] / IMAGENET_STD[2]
            else:
                noise = torch.from_numpy(rng.normal(0.0, 2.2, size=(C, h1 - h0, w1 - w0)).astype(np.float32))
                out[b, :, h0:h1, w0:w1] = noise
    return out, occ_mask


class SpatialPatchBackbone(nn.Module):
    """
    Wraps a frozen visual foundation backbone (`dinov2_vits14` or `convnext_tiny`) to output
    spatial `grid_size x grid_size` cortical patch embeddings + global pooled/CLS token.
    Requires `torchvision` (install via `pip install -e .[vision]`).
    """

    def __init__(self, name: str = "dinov2_vits14", grid_size: int = 3, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.name = name
        self.grid_size = grid_size
        if name == "dinov2_vits14":
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            self.dim = 384
        elif name == "convnext_tiny":
            import torchvision

            weights = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            m = torchvision.models.convnext_tiny(weights=weights)
            self.model = m.features
            self.dim = 768
        else:
            raise ValueError(f"Unsupported backbone: {name}. Choose 'dinov2_vits14' or 'convnext_tiny'.")
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.name == "dinov2_vits14":
            out = self.model.forward_features(x)
            cls_tok = out["x_norm_clstoken"]
            patch_toks = out["x_norm_patchtokens"]
            B, N, D = patch_toks.shape
            g = int(round(N ** 0.5))
            fmap = patch_toks.transpose(1, 2).reshape(B, D, g, g)
            grid = F.adaptive_avg_pool2d(fmap, (self.grid_size, self.grid_size))
            patches = grid.flatten(2).transpose(1, 2)
            return patches, cls_tok
        else:
            fmap = self.model(x)
            global_feat = fmap.mean(dim=(-2, -1))
            grid = F.adaptive_avg_pool2d(fmap, (self.grid_size, self.grid_size))
            patches = grid.flatten(2).transpose(1, 2)
            return patches, global_feat
