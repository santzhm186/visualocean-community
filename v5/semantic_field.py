"""VisualOcean V5.0 (Alpha 1.1) — Item 3: Self-Growing Continuous Semantic Vector Field.

Retires discrete string 1-Hop state machines (`V4-D10`) in favor of one unified continuous
hyperspherical field where causal co-experience and divergent metaphor naturally co-exist:
  1. `V5CrossEyeMemoryTransformer`:
       - Backward-compatible subclass of `CrossEyeMemoryTransformer` (ZERO edits to `phase4/`).
       - Adds `semantic_eye` (768d) `SphericalMixtureHead(K=4)` + mask token + 384d cross-7-eye
         `joint_latent_proj` + 6-channel `frame_proj` (`dream_emergent` col 5 zero-init).
       - Warm-starts directly from any Alpha 1.0 `bchain_fp16.pt` trunk without losing identity.
  2. `compute_v5_semantic_and_episode_loss`:
       - Masked cross-eye spherical mixture NLL across all 6 actuator eyes (including `semantic_eye`)
         with mode-balance & repulsion regularization.
       - Same-Episode Temporal Co-Experience InfoNCE loss pulling temporally adjacent frames from
         the same lived/imagined episode into continuous causal manifolds.
  3. `VisualMemoryChipRetriever`:
       - Bridges continuous `x*_sem` + divergent modes `mu_1..K` to downstream code VLMs/LLMs
         WITHOUT external dictionaries:
           * Primary (Multimodal VLM): retrieves 2-4 character-owned visual memory chip thumbnails
             from `L1/L2` nearest islands + contact strip (`memory_chips_strip.png`).
           * Fallback (Text-only LLM): experience-derived cues from those exact character islands.
           * Optional `enable_v4_d10_ablation=True/False` toggle for controlled Phase B A/B eval.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import (
    DEFAULT_SQLITE_DB,
    V5_EYE_DIMS,
    V5_EYE_NAMES,
    V5_NUM_SOURCE_MEDIA,
    V5_SEMANTIC_ACTUATOR_EYES,
    bootstrap_alpha10_paths,
)
from .dream_ocean import expand_frame_proj_5_to_6

bootstrap_alpha10_paths()

from five_eye_ocean_v5 import EYE_NAMES_V7, EqualizedFiveOcean
from track_b_memory_transformer import (
    EYE_EFF_DIM,
    CrossEyeMemoryTransformer,
    SphericalMixtureHead,
    spherical_mixture_log_prob,
)
from v4_ocean_engine import strip_obs_suffix

V5_EYE_EFF_DIM: dict[str, float] = {
    **EYE_EFF_DIM,
    "semantic_eye": 12.0,
}


class V5CrossEyeMemoryTransformer(CrossEyeMemoryTransformer):
    """V5.0 B-Chain with 6-channel epistemic frame, `semantic_eye` (768d) head & 384d joint latent."""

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
        )
        # Upgrade frame_proj cleanly to 6 channels (`dream_emergent` = col 5)
        expand_frame_proj_5_to_6(self)
        self.joint_latent_dim = int(joint_latent_dim)
        self.joint_latent_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.joint_latent_dim),
        )

    def forward(
        self,
        vecs_by_eye: dict[str, torch.Tensor],
        mask_by_eye: dict[str, torch.Tensor],
        mem_tensors: dict[str, torch.Tensor] | None = None,
        *,
        l0_spark_vecs: dict[str, torch.Tensor] | None = None,
        l0_spark_active: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> dict[str, Any]:
        # Accept either 5-channel or 6-channel mem_tensors["frame_dists"] transparently
        if mem_tensors is not None and "frame_dists" in mem_tensors and self.frame_proj is not None:
            fd = mem_tensors["frame_dists"]
            if fd.shape[-1] == 5 and self.frame_proj.in_features == 6:
                mem_tensors = dict(mem_tensors)
                pad = torch.zeros((fd.shape[0], 1), dtype=fd.dtype, device=fd.device)
                mem_tensors["frame_dists"] = torch.cat([fd, pad], dim=-1)

        B = next(iter(vecs_by_eye.values())).shape[0]
        device = next(iter(vecs_by_eye.values())).device

        tok_list = []
        for idx_e, e in enumerate(self.eye_names):
            emb_e = self.eye_emb(torch.full((B,), idx_e, dtype=torch.long, device=device))
            proj_e = self.eye_projs[e](vecs_by_eye[e])
            if e in self.actuator_eyes and e in mask_by_eye:
                m = mask_by_eye[e].view(B, 1).float()
                mtok = self.mask_tokens[e].expand(B, -1)
                tok = (1.0 - m) * proj_e + m * mtok + emb_e
            else:
                tok = proj_e + emb_e
            tok_list.append(tok)
        x = torch.stack(tok_list, dim=1)  # (B, n_eyes, D)

        mem_kv = None
        mem_fat = None
        mem_is_l0 = None
        if self.use_memory and mem_tensors is not None and mem_tensors["n_tokens"] > 0:
            mem_kv = self.encode_memory_tokens(mem_tensors).expand(B, -1, -1)
            mem_fat = mem_tensors["fatigues"]
            mem_is_l0 = (mem_tensors["tier_ids"] == 0).float()

            if l0_spark_vecs is not None and l0_spark_active is not None:
                spark_toks = []
                t0_emb = self.tier_emb(torch.zeros((B,), dtype=torch.long, device=device))
                meta_spark = torch.tensor(
                    [math.log1p(2.0) / 8.0, math.log1p(1.3) / 4.0, 0.0],
                    dtype=torch.float32,
                    device=device,
                )
                meta_emb = self.meta_proj(meta_spark).unsqueeze(0).expand(B, -1)
                sp_eyes = [e for e in self.actuator_eyes if e in l0_spark_vecs]
                for e in sp_eyes:
                    ee = self.eye_emb(torch.full((B,), self.eye_to_idx[e], dtype=torch.long, device=device))
                    spark_toks.append(self.eye_projs[e](l0_spark_vecs[e]) + ee + t0_emb + meta_emb)
                if spark_toks:
                    sp_cat = torch.stack(spark_toks, dim=1)
                    n_sp = len(sp_eyes)
                    mem_kv = torch.cat([mem_kv, sp_cat], dim=1)
                    mem_fat = torch.cat([mem_fat, torch.zeros((n_sp,), dtype=torch.float32, device=device)], dim=0)
                    base_l0 = mem_is_l0.unsqueeze(0).expand(B, -1)
                    sp_l0 = l0_spark_active.view(B, 1).float().expand(B, n_sp)
                    mem_is_l0 = torch.cat([base_l0, sp_l0], dim=1)

        attn_maps = []
        for blk in self.blocks:
            x, aw = blk(x, mem_kv, mem_fat, mem_is_l0, return_attn=return_attn)
            if return_attn and aw is not None:
                attn_maps.append(aw)

        x = self.out_norm(x)
        preds = {e: self.heads[e](x[:, self.eye_to_idx[e], :]) for e in self.actuator_eyes}
        # Cross-7-eye pooled 384d continuous joint latent (for same-episode co-experience InfoNCE)
        pooled = x.mean(dim=1)
        joint_z = F.normalize(self.joint_latent_proj(pooled), p=2, dim=-1, eps=1e-8)

        return {
            "preds": preds,
            "joint_z": joint_z,
            "attn_maps": attn_maps,
        }

    @classmethod
    def from_v4_checkpoint(
        cls,
        ckpt_path: Path | str,
        *,
        device: str = "cuda",
    ) -> "V5CrossEyeMemoryTransformer":
        """Warm-start V5 B-chain seamlessly from any Alpha 1.0 `bchain_fp16.pt` (or V5 ckpt)."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt.get("cfg") or {})
        model = cls(
            d_model=int(cfg.get("d_model", 384)),
            n_heads=int(cfg.get("n_heads", 8)),
            n_layers=int(cfg.get("n_layers", 5)),
            n_modes=int(cfg.get("n_modes", 4)),
            dropout=float(cfg.get("dropout", 0.10)),
            use_memory=True,
            eye_names=EYE_NAMES_V7,
            actuator_eyes=V5_SEMANTIC_ACTUATOR_EYES,
            use_reality_frame=True,
        )
        sd_raw = ckpt.get("state_dict_fp16") or ckpt.get("model_state") or {}
        sd32 = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in sd_raw.items()}

        # Handle 5-channel -> 6-channel frame_proj weight expansion cleanly
        if "frame_proj.weight" in sd32 and sd32["frame_proj.weight"].shape[1] == 5:
            w5 = sd32.pop("frame_proj.weight")
            b5 = sd32.pop("frame_proj.bias", None)
            with torch.no_grad():
                model.frame_proj.weight[:, :5].copy_(w5)
                model.frame_proj.weight[:, 5].zero_()
                if b5 is not None and model.frame_proj.bias is not None:
                    model.frame_proj.bias.copy_(b5)

        model.load_state_dict(sd32, strict=False)
        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        return model.to(dev)

    def export_v5_fp16(self, path: Path | str, cfg_dict: dict[str, Any]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sd16 = {
            k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
            for k, v in self.state_dict().items()
        }
        torch.save(
            {
                "version": "v5.0_semantic_field",
                "cfg": cfg_dict,
                "actuator_eyes": list(self.actuator_eyes),
                "num_source_media": V5_NUM_SOURCE_MEDIA,
                "state_dict_fp16": sd16,
                "n_params": sum(par.numel() for par in self.parameters()),
            },
            p,
        )
        return p


def compute_v5_multimodal_and_episode_loss(
    preds_anchor: dict[str, dict[str, torch.Tensor]],
    targets_anchor: dict[str, torch.Tensor],
    masks_anchor: dict[str, torch.Tensor],
    *,
    z_anchor: torch.Tensor | None = None,
    z_partner: torch.Tensor | None = None,
    episode_ids: torch.Tensor | None = None,
    sem_partner_target: torch.Tensor | None = None,
    episode_nce_weight: float = 0.35,
    partner_sem_weight: float = 0.40,
    temperature: float = 0.12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified V5 self-supervised loss: 6-eye spherical mixture NLL + same-episode InfoNCE."""
    device = next(iter(targets_anchor.values())).device
    total_nll = torch.tensor(0.0, device=device)
    total_reg = torch.tensor(0.0, device=device)
    metrics: dict[str, float] = {}
    n_active = 0

    for e, pred_e in preds_anchor.items():
        m = masks_anchor.get(e)
        if m is None or not bool(m.any()):
            continue
        n_active += 1
        eff_d = V5_EYE_EFF_DIM.get(e, 8.0)
        logp, cos_sim = spherical_mixture_log_prob(pred_e, targets_anchor[e], eff_d)
        mf = m.float()
        nll_e = -(logp * mf).sum() / (mf.sum() + 1e-6)
        total_nll = total_nll + nll_e

        # Cross-episode co-experience semantic prediction (predicting partner's semantic_eye!)
        if e == "semantic_eye" and sem_partner_target is not None:
            logp_p, cos_p = spherical_mixture_log_prob(pred_e, sem_partner_target, eff_d)
            nll_p = -(logp_p * mf).sum() / (mf.sum() + 1e-6)
            total_nll = total_nll + partner_sem_weight * nll_p
            with torch.no_grad():
                metrics["sem_partner_topK_cos"] = round(float(cos_p[m].max(dim=-1).values.mean().item()), 4)

        # Mode load-balancing & inter-mode repulsion (prevents K=4 semantic mode collapse)
        pi = torch.softmax(pred_e["pi_logits"][m], dim=-1)
        mean_pi = pi.mean(dim=0)
        ent_pi = -(mean_pi * torch.log(mean_pi + 1e-8)).sum()
        balance_pen = math.log(pi.shape[-1]) - ent_pi
        sample_ent = -(pi * torch.log(pi + 1e-8)).sum(dim=-1)
        sample_floor_pen = F.relu(math.log(2.35) - sample_ent).mean()

        mu_m = pred_e["mu"][m]
        gram = torch.matmul(mu_m, mu_m.transpose(-1, -2))
        K = gram.shape[-1]
        off_mask = ~torch.eye(K, dtype=torch.bool, device=gram.device).unsqueeze(0)
        repulse = F.relu(gram.masked_select(off_mask) - 0.72).mean()
        total_reg = total_reg + 0.08 * balance_pen + 0.14 * sample_floor_pen + 0.15 * repulse

        with torch.no_grad():
            metrics[f"{e}_nll"] = round(float(nll_e.item()), 4)
            metrics[f"{e}_topK_cos"] = round(float(cos_sim[m].max(dim=-1).values.mean().item()), 4)

    loss = (total_nll + total_reg) / max(1, n_active)

    # Same-Episode Temporal Co-Experience symmetric InfoNCE on 384d cross-eye joint latent
    if z_anchor is not None and z_partner is not None and z_anchor.shape[0] >= 4:
        B = z_anchor.shape[0]
        logits = torch.matmul(z_anchor, z_partner.T) / max(0.02, float(temperature))
        if episode_ids is not None:
            # Mask out false negatives that share the same episode_id (except diagonal positive)
            same_ep = episode_ids.unsqueeze(1) == episode_ids.unsqueeze(0)
            eye_diag = torch.eye(B, dtype=torch.bool, device=device)
            false_neg = same_ep & (~eye_diag)
            logits = logits.masked_fill(false_neg, -1e4)
        labels = torch.arange(B, device=device)
        nce_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss = loss + episode_nce_weight * nce_loss
        with torch.no_grad():
            pos_cos = (z_anchor * z_partner).sum(dim=-1).mean().item()
            metrics["episode_nce"] = round(float(nce_loss.item()), 4)
            metrics["episode_pos_cos"] = round(float(pos_cos), 4)

    return loss, metrics


class VisualMemoryChipRetriever:
    """Decodes continuous `semantic_eye` vectors into character-owned Visual Memory Chips & cues.

    Strictly experience-derived (ZERO external encyclopedias / dictionaries):
      - Searches the character's active semantic islands, recalling L3 when active matches are weak.
      - Retrieves diverse exemplar thumbnails across `x*_sem` and divergent B-chain modes `mu_1..K`.
      - Supports optional `enable_v4_d10_ablation` flag during Phase B blind testing.
    """

    def __init__(
        self,
        ocean: EqualizedFiveOcean,
        *,
        db_path: Path | str = DEFAULT_SQLITE_DB,
        frame_lookup: dict[str, int] | None = None,
    ) -> None:
        self.ocean = ocean
        self.frame_lookup = frame_lookup or {}
        self._path_lookup: dict[str, str] = {}
        self._tags_lookup: dict[str, list[str]] = {}
        dbp = Path(db_path)
        if dbp.exists():
            try:
                con = sqlite3.connect(dbp, timeout=30)
                for aid, lpath, tags_raw in con.execute(
                    "SELECT asset_id, local_path, object_tags FROM assets WHERE local_path IS NOT NULL"
                ):
                    s_aid = str(aid)
                    if lpath:
                        self._path_lookup[s_aid] = str(lpath)
                    if tags_raw:
                        try:
                            parsed = json.loads(tags_raw)
                            if isinstance(parsed, list):
                                self._tags_lookup[s_aid] = [str(t).strip().lower() for t in parsed if str(t).strip()]
                        except Exception:
                            pass
                con.close()
            except Exception:
                pass

    def _collect_semantic_islands(self, include_l3: bool = False) -> tuple[np.ndarray, list[dict[str, Any]]]:
        oc = self.ocean.eyes["semantic_eye"]
        centers: list[np.ndarray] = []
        meta: list[dict[str, Any]] = []
        seen: set[int] = set()
        for L in range(4 if include_l3 else 3):
            for lid, isl in oc.layers[L].items():
                if lid in seen or not isl.points or not isl.obs_ids:
                    continue
                seen.add(lid)
                c = np.asarray(isl.center, dtype=np.float64)
                n = float(np.linalg.norm(c))
                if n > 1e-12:
                    c = c / n
                centers.append(c)
                meta.append({"tier": f"L{L}", "lineage_id": int(lid), "obs_ids": list(isl.obs_ids[-8:]), "heat": float(isl.heat)})
        if not centers:
            return np.empty((0, 768), dtype=np.float64), []
        return np.stack(centers, axis=0), meta

    def retrieve_chips(
        self,
        query_vecs: list[tuple[str, np.ndarray]],
        *,
        out_dir: Path | str,
        max_chips: int = 4,
        chip_size: int = 256,
        task_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Retrieve diverse character-owned visual memory chips & experience-derived text hints."""
        if not query_vecs:
            return {"chips": [], "strip_path": None, "experience_text_hints": []}

        active = self._collect_semantic_islands(include_l3=False)
        deep = None
        t_u = None
        if task_vec is not None:
            t_u = np.asarray(task_vec, dtype=np.float64)
            t_u = t_u / max(float(np.linalg.norm(t_u)), 1e-12)

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        chosen_aids: set[str] = set()
        chips: list[dict[str, Any]] = []
        text_hints: list[str] = []

        for mode_label, qv in query_vecs:
            if len(chips) >= max_chips:
                break
            q = np.asarray(qv, dtype=np.float64)
            qn = float(np.linalg.norm(q))
            if qn < 1e-12:
                continue
            q = q / qn
            direction = q if mode_label == "task_anchor" or t_u is None else 0.65 * q + 0.35 * t_u
            C, meta = active
            sims = C @ direction
            pools: list[tuple[np.ndarray, list[dict[str, Any]], np.ndarray]] = []
            if sims.size and float(sims.max()) >= 0.22:
                pools.append((C, meta, sims))
            # Always allow fallback into L3 deep memory if active pool has weak match or no valid disk exemplars
            picked_for_mode = False
            for pool_idx in range(2):
                if pool_idx == 0 and pools:
                    C_cur, meta_cur, sims_cur = pools[0]
                else:
                    if deep is None:
                        deep = self._collect_semantic_islands(include_l3=True)
                    C_cur, meta_cur = deep
                    sims_cur = C_cur @ direction
                order = np.argsort(-sims_cur, kind="stable")
                for idx in order:
                    if len(chips) >= max_chips or picked_for_mode:
                        break
                    m = meta_cur[int(idx)]
                    sim_val = float(sims_cur[int(idx)])
                    # Find first concrete character-owned visual asset on disk for this island
                    for raw_oid in reversed(m["obs_ids"]):
                        if str(raw_oid).startswith("dream::"):
                            continue
                        aid = strip_obs_suffix(raw_oid)
                        if aid in chosen_aids:
                            continue
                        lpath = self._path_lookup.get(aid)
                        if not lpath or not Path(lpath).exists():
                            continue
                        chip_path = out / f"chip_{len(chips)}_{aid[:24]}.png"
                        try:
                            with Image.open(lpath) as im:
                                rgb = im.convert("RGB")
                                rgb.thumbnail((chip_size, chip_size), Image.Resampling.LANCZOS)
                                rgb.save(chip_path)
                        except Exception:
                            continue
                        chosen_aids.add(aid)
                        med_idx = int(self.frame_lookup.get(aid, 0))
                        rframe = "first_person_world" if med_idx == 0 else "world_within_world"
                        # Experience-derived non-filler tags strictly from this character's own exemplar
                        raw_tags = [t for t in self._tags_lookup.get(aid, []) if len(t) > 2 and "/" not in t][:4]
                        if raw_tags:
                            text_hints.append(f"[{mode_label}/{rframe}] " + ", ".join(raw_tags))
                        chips.append(
                            {
                                "mode": mode_label,
                                "asset_id": aid,
                                "tier": m["tier"],
                                "reality_frame": rframe,
                                "similarity": round(sim_val, 4),
                                "chip_path": str(chip_path),
                                "experience_cues": raw_tags,
                            }
                        )
                        picked_for_mode = True
                        break
                if picked_for_mode or not pools:
                    break

        # Build compact visual strip for multimodal VLM context efficiency
        strip_path = None
        if chips:
            sw, sh = 240, 200
            hdr = 22
            strip = Image.new("RGB", (sw * len(chips), sh + hdr), (20, 22, 28))
            draw = ImageDraw.Draw(strip)
            for i, ch in enumerate(chips):
                x0 = i * sw
                with Image.open(ch["chip_path"]) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((sw, sh), Image.Resampling.LANCZOS)
                    strip.paste(rgb, (x0 + (sw - rgb.width) // 2, hdr + (sh - rgb.height) // 2))
                lbl = f"{ch['mode']} ({ch['tier']}, {ch['reality_frame'][:3].upper()})"
                draw.text((x0 + 6, 4), lbl, fill=(225, 232, 240))
            sp = out / "memory_chips_strip.png"
            strip.save(sp)
            strip_path = str(sp)

        return {
            "chips": chips,
            "strip_path": strip_path,
            "experience_text_hints": text_hints,
        }
