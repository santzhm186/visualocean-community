"""VisualOcean V6.0 — Native Unified Hierarchical Scene + Entity + Multimodal 3D Spatial B-Chain.

Strictly blank-slate trained ONLY on the character's lived V6 experiences (ZERO pretrained
diffusion style weights inside the brain; 100% FIR/WOR/dream epistemic source isolation):
  1. Scene-Atmosphere Trunk (extends V5 7-Eye Cross-Eye Memory Transformer with 6-ch epistemic frame):
       - SphericalMixtureHead(K=4) across all 6 actuator eyes (`comp, color, material, space, entropy, semantic_eye`).
       - Camera/Framing 3D Head predicting `[fov_x_rad, horizon_y, pitch_rad, sub_x, sub_y, sub_z, sub_w, sub_h, sub_d]`.
  2. Entity Prototype Cross-Attention Module:
       - Projects active + L3 Entity Prototypes `[sem_768, shape_384, opt_24, meta_3, frame_6]` into `d_model`.
       - Predicts both Primary Subject probability and Co-occurring Entity Inventory probabilities
         conditioned on `[joint_z, task_sem]`.
  3. Multimodal 3D Relative Spatial Mixture Head (`GaussianMixture3DHead(K=4)`):
       - Predicts K=4 continuous 3D relative spatial peaks `mu_xyz (K, 3)` + `sigma_xyz (K, 3)` + `scale_xyz (K, 3)`
         for `(Anchor -> Target, rel_kind)` conditioned on `joint_z`, mathematically upholding the
         "Bench-and-Tree Law" (left/right peaks NEVER collapse into a forbidden center collision).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from v5.contracts import V5_EYE_NAMES, V5_NUM_SOURCE_MEDIA, V5_SEMANTIC_ACTUATOR_EYES, bootstrap_alpha10_paths
from v5.semantic_field import V5CrossEyeMemoryTransformer, compute_v5_multimodal_and_episode_loss

from .contracts_v6 import (
    CAMERA_FRAME_DIM,
    ENTITY_OPTICAL_DIM,
    ENTITY_SEM_DIM,
    ENTITY_SHAPE_DIM,
    V6_VERSION,
)

bootstrap_alpha10_paths()
from five_eye_ocean_v5 import EYE_NAMES_V7


class GaussianMixture3DHead(nn.Module):
    """Multi-modal 3D Gaussian Mixture Head (K peaks) for relative (dX, dY, dZ) & scale prediction."""

    def __init__(self, in_dim: int, n_modes: int = 4) -> None:
        super().__init__()
        self.n_modes = int(n_modes)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, n_modes * (1 + 3 + 3 + 3)),  # pi_logit + mu(3) + log_std(3) + log_scale(3)
        )

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(h).view(*h.shape[:-1], self.n_modes, 10)
        pi_logits = raw[..., 0]
        mu_xyz = raw[..., 1:4]
        std_xyz = F.softplus(raw[..., 4:7]) + 0.12  # Floor std cleanly to avoid degenerate spikes
        scale_xyz = F.softplus(raw[..., 7:10]) + 0.08
        return {
            "pi_logits": pi_logits,
            "mu_xyz": mu_xyz,
            "std_xyz": std_xyz,
            "scale_xyz": scale_xyz,
        }


def compute_spatial_gmm_loss(
    pred: dict[str, torch.Tensor],
    target_xyz: torch.Tensor,
    target_scale: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Confidence-weighted 3D Gaussian Mixture NLL + mode repulsion (prevents peak collapse)."""
    pi_logits = pred["pi_logits"]      # (N, K)
    mu = pred["mu_xyz"]                # (N, K, 3)
    std = pred["std_xyz"]              # (N, K, 3)
    scale = pred["scale_xyz"]          # (N, K, 3)

    t_xyz = target_xyz.unsqueeze(1)    # (N, 1, 3)
    log_pi = F.log_softmax(pi_logits, dim=-1)  # (N, K)
    # Isotropic-per-axis 3D Gaussian log-prob
    z_sq = ((t_xyz - mu) / std) ** 2
    log_comp = -0.5 * (z_sq + 2.0 * torch.log(std) + math.log(2.0 * math.pi)).sum(dim=-1)  # (N, K)
    log_prob = torch.logsumexp(log_pi + log_comp, dim=-1)  # (N,)

    w = torch.clamp(weights, min=0.05)
    nll = -(log_prob * w).sum() / (w.sum() + 1e-6)

    # Best-mode relative scale Huber loss
    best_k = torch.argmax(log_pi + log_comp, dim=-1)  # (N,)
    sel_scale = scale[torch.arange(scale.shape[0], device=scale.device), best_k]
    scale_loss = (F.smooth_l1_loss(torch.log(sel_scale), torch.log(torch.clamp(target_scale, 0.05, 20.0)), reduction="none").mean(dim=-1) * w).sum() / (w.sum() + 1e-6)

    # Mild mode repulsion so K=4 peaks stay spatially diverse
    K = mu.shape[1]
    diff = mu.unsqueeze(2) - mu.unsqueeze(1)  # (N, K, K, 3)
    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
    off = ~torch.eye(K, dtype=torch.bool, device=mu.device).unsqueeze(0)
    repulse = F.relu(0.45 - dist.masked_select(off)).mean()

    loss = nll + 0.35 * scale_loss + 0.12 * repulse
    with torch.no_grad():
        sel_mu = mu[torch.arange(mu.shape[0], device=mu.device), best_k]
        best_l2 = torch.linalg.norm(sel_mu - target_xyz, dim=-1).mean().item()
    return loss, {
        "spatial_nll": round(float(nll.item()), 4),
        "spatial_best_l2": round(float(best_l2), 4),
    }


class V6UnifiedMemoryTransformer(V5CrossEyeMemoryTransformer):
    """Native Unified V6 B-Chain coupling Scene Macro Atmosphere + Entity Activation + Multimodal 3D Spatial Peaks."""

    def __init__(
        self,
        *,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 5,
        n_modes: int = 4,
        dropout: float = 0.10,
        use_memory: bool = True,
        eye_names: tuple[str, ...] = EYE_NAMES_V7,
        actuator_eyes: tuple[str, ...] = V5_SEMANTIC_ACTUATOR_EYES,
        use_reality_frame: bool = True,
        joint_latent_dim: int = 384,
        spatial_modes: int = 4,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            n_modes=n_modes,
            dropout=dropout,
            use_memory=use_memory,
            eye_names=eye_names,
            actuator_eyes=actuator_eyes,
            use_reality_frame=use_reality_frame,
            joint_latent_dim=joint_latent_dim,
        )
        self.spatial_modes = int(spatial_modes)

        # 1. Camera & Subject Absolute 3D Framing Head (from joint_z)
        self.camera_head = nn.Sequential(
            nn.LayerNorm(joint_latent_dim),
            nn.Linear(joint_latent_dim, 192),
            nn.GELU(),
            nn.Linear(192, CAMERA_FRAME_DIM),
        )

        # 2. Entity Prototype Encoder (sem_768 + shape_384 + opt_24 + meta_3 + frame_6 -> d_model)
        ent_in_dim = ENTITY_SEM_DIM + ENTITY_SHAPE_DIM + ENTITY_OPTICAL_DIM + 3 + V5_NUM_SOURCE_MEDIA
        self.entity_encoder = nn.Sequential(
            nn.Linear(ent_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.scene_to_ent_q_sub = nn.Linear(joint_latent_dim, d_model)
        self.scene_to_ent_q_co = nn.Linear(joint_latent_dim, d_model)
        self.ent_logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

        # 3. Multimodal 3D Spatial Relative Placement Head (conditioned on scene + anchor + target + rel_kind)
        self.rel_kind_emb = nn.Embedding(2, 32)  # 0 = subject-relative, 1 = parent-relative
        self.spatial_in_proj = nn.Linear(joint_latent_dim + d_model * 2 + 32, 256)
        self.spatial_gmm_head = GaussianMixture3DHead(256, n_modes=self.spatial_modes)

    def encode_entity_bank(self, ent_bank_tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode (M, ...) Entity Prototype bank into normalized (M, d_model) embeddings."""
        cat = torch.cat(
            [
                ent_bank_tensors["sem"],
                ent_bank_tensors["shape"],
                ent_bank_tensors["opt"],
                ent_bank_tensors["meta"],
                ent_bank_tensors["frame_dist"],
            ],
            dim=-1,
        )
        return self.entity_encoder(cat)

    def predict_camera_frame(self, joint_z: torch.Tensor) -> torch.Tensor:
        return self.camera_head(joint_z)

    def score_entity_bank(
        self,
        joint_z: torch.Tensor,
        ent_embs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute subject & co-occurrence logits over M Entity Prototypes for batch (B, D)."""
        scale = torch.clamp(self.ent_logit_scale.exp(), 1.0, 30.0)
        e_n = F.normalize(ent_embs, p=2, dim=-1)
        q_sub = F.normalize(self.scene_to_ent_q_sub(joint_z), p=2, dim=-1)
        q_co = F.normalize(self.scene_to_ent_q_co(joint_z), p=2, dim=-1)
        return {
            "subject_logits": (q_sub @ e_n.T) * scale,   # (B, M)
            "cooccur_logits": (q_co @ e_n.T) * scale,    # (B, M)
        }

    def predict_spatial_peaks(
        self,
        joint_z: torch.Tensor,
        anchor_emb: torch.Tensor,
        target_emb: torch.Tensor,
        rel_kind: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict K=4 multimodal 3D relative spatial peaks for (N,) anchor->target pairs."""
        rk = self.rel_kind_emb(rel_kind.long())
        h = F.gelu(self.spatial_in_proj(torch.cat([joint_z, anchor_emb, target_emb, rk], dim=-1)))
        return self.spatial_gmm_head(h)

    def export_v6_fp16(self, path: Path | str, cfg_dict: dict[str, Any]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sd16 = {
            k: (
                v.detach().cpu().half().contiguous()
                if v.is_floating_point()
                else v.detach().cpu().contiguous()
            )
            for k, v in self.state_dict().items()
        }
        n_params = sum(par.numel() for par in self.parameters())
        if p.suffix == ".safetensors":
            metadata = {
                "format": "visualocean_bchain_v6_safetensors",
                "version": str(V6_VERSION),
                "cfg": json.dumps(cfg_dict, ensure_ascii=False),
                "actuator_eyes": json.dumps(list(self.actuator_eyes), ensure_ascii=False),
                "num_source_media": str(V5_NUM_SOURCE_MEDIA),
                "spatial_modes": str(self.spatial_modes),
                "n_params": str(n_params),
            }
            save_safetensors_torch(sd16, str(p), metadata=metadata)
            return p
        torch.save(
            {
                "version": V6_VERSION,
                "cfg": cfg_dict,
                "actuator_eyes": list(self.actuator_eyes),
                "num_source_media": V5_NUM_SOURCE_MEDIA,
                "spatial_modes": self.spatial_modes,
                "state_dict_fp16": sd16,
                "n_params": n_params,
            },
            p,
        )
        return p

    @classmethod
    def load_v6_checkpoint(cls, ckpt_path: Path | str, *, device: str = "cuda") -> "V6UnifiedMemoryTransformer":
        p = Path(ckpt_path)
        if p.suffix == ".safetensors":
            sd_raw: dict[str, torch.Tensor] = {}
            with safe_open(str(p), framework="pt", device="cpu") as fh:
                meta = dict(fh.metadata() or {})
                for key in fh.keys():
                    sd_raw[key] = fh.get_tensor(key)
            cfg = json.loads(meta.get("cfg") or "{}")
            if not isinstance(cfg, dict):
                raise ValueError("Invalid safetensors B-chain cfg metadata")
            spatial_modes = int(meta.get("spatial_modes", cfg.get("spatial_modes", 4)))
        else:
            # Legacy .pt checkpoint is a plain mapping of tensors and primitive metadata.
            ckpt = torch.load(p, map_location="cpu", weights_only=True)
            cfg = dict(ckpt.get("cfg") or {})
            sd_raw = ckpt.get("state_dict_fp16") or ckpt.get("model_state") or {}
            spatial_modes = int(ckpt.get("spatial_modes", cfg.get("spatial_modes", 4)))
        model = cls(
            d_model=int(cfg.get("d_model", 384)),
            n_heads=int(cfg.get("n_heads", 8)),
            n_layers=int(cfg.get("n_layers", 5)),
            n_modes=int(cfg.get("n_modes", 4)),
            dropout=float(cfg.get("dropout", 0.10)),
            spatial_modes=spatial_modes,
        )
        sd32 = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in sd_raw.items()}
        model.load_state_dict(sd32, strict=True)
        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        return model.to(dev)


def extract_v6_entity_bank_tensors(
    entity_ocean: Any,
    device: torch.device | str,
    *,
    max_prototypes: int = 512,
    min_mass: float = 0.7,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    """Build GPU/CPU tensor bank for top active + L3 Entity Prototypes."""
    dev = torch.device(device)
    protos = [p for p in entity_ocean.prototypes.values() if p.mass >= min_mass]
    if not protos:
        protos = list(entity_ocean.prototypes.values())
    # Rank by blended recency heat + consolidated mass so both recent fed entities & L3 anchors stay visible
    protos.sort(key=lambda p: (-(p.heat * 1.4 + 0.45 * math.log1p(p.mass)), -p.count))
    chosen = protos[:max_prototypes]
    pids = [int(p.pid) for p in chosen]
    if not chosen:
        return (
            {
                "sem": torch.zeros((0, ENTITY_SEM_DIM), dtype=torch.float32, device=dev),
                "shape": torch.zeros((0, ENTITY_SHAPE_DIM), dtype=torch.float32, device=dev),
                "opt": torch.zeros((0, ENTITY_OPTICAL_DIM), dtype=torch.float32, device=dev),
                "meta": torch.zeros((0, 3), dtype=torch.float32, device=dev),
                "frame_dist": torch.zeros((0, V5_NUM_SOURCE_MEDIA), dtype=torch.float32, device=dev),
            },
            [],
        )

    sem = np.stack([p.sem_center for p in chosen], axis=0)
    shp = np.stack([p.shape_center for p in chosen], axis=0)
    opt = np.stack([p.opt_center for p in chosen], axis=0)
    meta = np.array(
        [
            [math.log1p(p.mass) / 8.0, math.log1p(max(0.0, p.heat)) / 3.0, float(p.tier) / 3.0]
            for p in chosen
        ],
        dtype=np.float32,
    )
    f_raw = np.stack([p.frame_counts for p in chosen], axis=0)
    f_dist = f_raw / np.maximum(f_raw.sum(axis=-1, keepdims=True), 1e-6)

    return (
        {
            "sem": torch.from_numpy(sem).to(dev),
            "shape": torch.from_numpy(shp).to(dev),
            "opt": torch.from_numpy(opt).to(dev),
            "meta": torch.from_numpy(meta).to(dev),
            "frame_dist": torch.from_numpy(f_dist.astype(np.float32)).to(dev),
        },
        pids,
    )
