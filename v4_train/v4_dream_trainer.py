"""VisualOcean V4.0 — Four-Stage Neuro-Developmental B-Chain Sleep Replay Trainer & Product Agent.

Implements `V4-D1`, `V4-D2`, `V4-D3`, `V4-D4`, `V4-D7`, `V4-D8`:
  - B-chain capacity: `CrossEyeMemoryTransformer(d_model=384, n_layers=5, n_heads=8, n_modes=4)`
    (~15.0M params, ~30 MB fp16 — user-approved center of `V4-D7` 12M-20M band, ZERO edits to `phase4/`).
  - 4-tier KV memory bank (`L0`, `L1`, `L2`, + `L3` cold-pool ballast) with 5-channel `reality_frame` tags.
  - Four-stage developmental Sleep Replay schedule:
      * Stage 1-3 (`cold_pool_L3`): 0 dreams
      * Stage 4-5 (`wake_only`):    0 dreams
      * Stage 6-7 (`shallow_dream`): 1x every 2 months, `LR = 0.25x`, `steps = 0.30x`
      * Stage 8-10 (`full_dream`):  monthly full replay (`45% L0/L1 + 35% L1/L2 + 20% L3 ballast`)
  - Post-10yo product-state `ProductCharacterAgent`: zero new inputs = zero forgetting (`Δt = 0`),
    experience-bucket `ΔN = 500` triggers fast local light sleep with L3 ballast.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
V4_TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = V4_TRAIN_DIR.parent
PHASE4_DIR = ROOT_DIR / "phase4"
PHASE2_DIR = ROOT_DIR / "phase2"
for _p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR, V4_TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from five_eye_ocean_v5 import EYE_NAMES_V7, EqualizedFiveOcean
from reality_frame_tags import SOURCE_MEDIUM_TO_IDX, island_reality_frame_dist
from track_b_memory_transformer import (
    ACTUATOR_EYES_V7,
    EYE_TO_IDX,
    CrossEyeMemoryTransformer,
    compute_multimodal_loss,
    extract_ocean_memory_bank,
    memory_bank_to_tensors,
)
from v4_ocean_engine import FeatureCache, V4DevelopmentalOcean, strip_obs_suffix


@dataclass
class V4DreamConfig:
    # B-chain architecture (~15.0M params, ~30 MB fp16)
    d_model: int = 384
    n_layers: int = 5
    n_heads: int = 8
    n_modes: int = 4
    dropout: float = 0.10
    # Sleep replay optimization
    base_lr: float = 6e-4
    min_lr_mult: float = 0.35
    weight_decay: float = 2e-2
    batch_size: int = 128
    full_dream_steps: int = 40
    # Stage 6-7 shallow dream (user-approved defaults)
    shallow_dream_every_n_months: int = 2
    shallow_lr_mult: float = 0.25
    shallow_steps_mult: float = 0.30
    # Stratified replay mix: (L0/L1 active, L1/L2 consolidated, L3 cold ballast)
    replay_mix: tuple[float, float, float] = (0.45, 0.35, 0.20)
    # Product-state post-10yo light sleep (user-approved ΔN = 500)
    product_delta_n: int = 500
    product_light_sleep_steps: int = 12
    product_lr_mult: float = 0.20


def build_v4_bchain_model(cfg: V4DreamConfig | None = None) -> CrossEyeMemoryTransformer:
    c = cfg or V4DreamConfig()
    return CrossEyeMemoryTransformer(
        d_model=c.d_model,
        n_heads=c.n_heads,
        n_layers=c.n_layers,
        n_modes=c.n_modes,
        dropout=c.dropout,
        use_memory=True,
        eye_names=EYE_NAMES_V7,
        actuator_eyes=ACTUATOR_EYES_V7,
        use_reality_frame=True,
    )


def _strip_frame_lookup(obs_ids: list[str], frame_lookup: dict[str, int] | None) -> np.ndarray:
    if frame_lookup is None:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cleaned = [strip_obs_suffix(oid) for oid in obs_ids]
    return island_reality_frame_dist(cleaned, frame_lookup)


def extract_v4_memory_bank(
    ocean: EqualizedFiveOcean,
    *,
    frame_lookup: dict[str, int] | None = None,
    include_l3_ballast: bool = True,
    max_per_eye: dict[str, int] | None = None,
    max_l3_per_eye: int = 16,
) -> dict[str, Any]:
    """Extract 4-tier KV memory bank (`L0`, `L1`, `L2`, + `L3` cold-pool ballast) for V4 B-chain."""
    # Wrap lookup so `#m{month}` obs_ids resolve to their base asset_id cleanly
    class _StrippedLookup(dict):
        def get(self, k, default=None):
            v = super().get(k, None)
            if v is not None:
                return v
            return super().get(strip_obs_suffix(k), default)

    wrapped_lookup = _StrippedLookup(frame_lookup) if frame_lookup is not None else None
    bank = extract_ocean_memory_bank(ocean, max_per_eye=max_per_eye, frame_lookup=wrapped_lookup)
    tokens = list(bank["tokens"])
    seen_eye_lid = {(t["eye"], int(t["lineage_id"])) for t in tokens}

    if include_l3_ballast:
        for e in EYE_NAMES_V7:
            if e not in ocean.eyes:
                continue
            oc = ocean.eyes[e]
            p = oc.params
            l3_rows: list[tuple[float, dict]] = []
            for lid, depth in oc._depth[3].items():
                if depth <= 0:
                    continue
                isl = oc.layers[3].get(lid)
                if isl is None or not isl.points:
                    continue
                vec = np.asarray(isl.center, dtype=np.float32)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-10:
                    vec = vec / nrm
                cold_h = float(p.cold_heat * math.log1p(depth))
                f_dist = _strip_frame_lookup(isl.obs_ids, frame_lookup)
                l3_rows.append((
                    float(depth),
                    {
                        "eye": e,
                        "eye_id": EYE_TO_IDX[e],
                        "tier_id": 3,
                        "lineage_id": int(lid),
                        "vec": vec,
                        "meta": np.array([
                            math.log1p(max(1, depth)) / 8.0,
                            math.log1p(max(0.0, cold_h)) / 4.0,
                            min(3.0, max(0.0, float(isl.fatigue))),
                        ], dtype=np.float32),
                        "frame_dist": f_dist,
                        "obs_ids": list(isl.obs_ids[-8:]),
                    },
                ))
            l3_rows.sort(key=lambda r: -r[0])
            for _, row in l3_rows[:max_l3_per_eye]:
                tokens.append(row)

    tier_counts = Counter(t["tier_id"] for t in tokens)
    return {
        "eye_names": bank["eye_names"],
        "tokens": tokens,
        "n_tokens": len(tokens),
        "tier_counts": {f"L{k}": int(tier_counts.get(k, 0)) for k in (0, 1, 2, 3)},
    }


def _sample_weighted_ids(
    weight_map: dict[str, float],
    fallback_ids: list[str],
    n: int,
    rng: np.random.Generator,
) -> list[str]:
    if n <= 0:
        return []
    if weight_map:
        ids = list(weight_map.keys())
        w = np.array([max(1e-6, float(weight_map[a])) for a in ids], dtype=np.float64)
        w /= w.sum()
        chosen = rng.choice(len(ids), size=n, replace=True, p=w)
        return [ids[int(i)] for i in chosen]
    if not fallback_ids:
        return []
    chosen = rng.integers(0, len(fallback_ids), size=n)
    return [fallback_ids[int(i)] for i in chosen]


class V4DreamTrainer:
    """Manages B-chain weights, AdamW state, and 4-stage neuro-developmental Sleep Replay."""

    def __init__(
        self,
        cfg: V4DreamConfig | None = None,
        *,
        device: str = "cuda",
        seed: int = 20261207,
    ) -> None:
        self.cfg = cfg or V4DreamConfig()
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        torch.manual_seed(seed)
        self.model = build_v4_bchain_model(self.cfg).to(self.device)
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.base_lr,
            weight_decay=self.cfg.weight_decay,
        )
        self.total_sleep_steps = 0
        self.sleep_logs: list[dict[str, Any]] = []

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def should_dream(self, stage: int, month_in_stage: int) -> tuple[bool, str, float, int]:
        """Exact 4-stage neuro-developmental Sleep Replay policy (V4-D4 + user-approved defaults)."""
        c = self.cfg
        if stage <= 3:
            return False, "none_cold_pool", 0.0, 0
        if stage <= 5:
            return False, "none_island_building", 0.0, 0
        if stage <= 7:
            if month_in_stage % c.shallow_dream_every_n_months == 0:
                lr = c.base_lr * c.shallow_lr_mult
                steps = max(8, int(round(c.full_dream_steps * c.shallow_steps_mult)))
                return True, "shallow_dream", lr, steps
            return False, "shallow_rest_month", 0.0, 0
        # Stage 8-10: full monthly dream with gentle cosine LR schedule across 36 months (8-1..10-12)
        idx_m = max(0, min(35, (stage - 8) * 12 + (month_in_stage - 1)))
        cos_t = 0.5 * (1.0 + math.cos(math.pi * idx_m / 35.0))
        lr = c.base_lr * (c.min_lr_mult + (1.0 - c.min_lr_mult) * cos_t)
        return True, "full_dream", lr, c.full_dream_steps

    def sleep_replay(
        self,
        v4_ocean: V4DevelopmentalOcean,
        cache: FeatureCache,
        frame_lookup: dict[str, int],
        *,
        lr: float,
        steps: int,
        tag: str = "sleep",
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Run B-chain Sleep Replay directly sculpted by post-decay A-chain island activities."""
        t0 = perf_counter()
        if rng is None:
            rng = np.random.default_rng(20261207 + self.total_sleep_steps)

        bank = extract_v4_memory_bank(v4_ocean.ocean, frame_lookup=frame_lookup, include_l3_ballast=True)
        if bank["n_tokens"] == 0:
            return {"tag": tag, "steps": 0, "skipped": True}
        mem_t = memory_bank_to_tensors(bank, self.device)

        weights = v4_ocean.compute_live_asset_weights()
        all_seen_vis = [a for a, _, _, _ in v4_ocean.visual_history if cache.has_visual(a)]
        cold_vis = [a for a, _, _, is_c in v4_ocean.visual_history if is_c and cache.has_visual(a)]
        if not all_seen_vis:
            return {"tag": tag, "steps": 0, "skipped": True}

        # Filter weight maps to assets available in FeatureCache
        w_l01 = {a: w for a, w in weights["l01"].items() if cache.has_visual(a)}
        w_l12 = {a: w for a, w in weights["l12"].items() if cache.has_visual(a)}
        w_l3 = {a: w for a, w in weights["l3"].items() if cache.has_visual(a)}

        B = min(self.cfg.batch_size, max(16, len(all_seen_vis)))
        f01, f12, f3 = self.cfg.replay_mix
        n01 = max(1, int(round(B * f01)))
        n12 = max(1, int(round(B * f12)))
        n3 = max(1, B - n01 - n12)

        for pg in self.opt.param_groups:
            pg["lr"] = float(lr)

        use_amp = self.device.type == "cuda"
        self.model.train()
        losses: list[float] = []

        for _ in range(steps):
            batch_ids = (
                _sample_weighted_ids(w_l01, all_seen_vis, n01, rng)
                + _sample_weighted_ids(w_l12, all_seen_vis, n12, rng)
                + _sample_weighted_ids(w_l3, cold_vis or all_seen_vis, n3, rng)
            )
            np_vecs = cache.get_visual_batch(batch_ids)
            vecs_b = {e: torch.from_numpy(np_vecs[e]).to(self.device, non_blocking=True) for e in EYE_NAMES_V7}
            cur_B = len(batch_ids)

            masks_b: dict[str, torch.Tensor] = {}
            r_mode = torch.rand((cur_B,), device=self.device)
            loo_choice = torch.randint(0, len(ACTUATOR_EYES_V7), (cur_B,), device=self.device)
            for idx_e, e in enumerate(ACTUATOR_EYES_V7):
                m_full = r_mode < 0.35
                m_rand = (r_mode >= 0.35) & (r_mode < 0.70) & (torch.rand((cur_B,), device=self.device) < 0.55)
                m_loo = (r_mode >= 0.70) & (loo_choice == idx_e)
                masks_b[e] = m_full | m_rand | m_loo
            any_m = torch.zeros((cur_B,), dtype=torch.bool, device=self.device)
            for e in ACTUATOR_EYES_V7:
                any_m = any_m | masks_b[e]
            masks_b["entropy"] = masks_b["entropy"] | (~any_m)

            spark_active = (torch.rand((cur_B,), device=self.device) < 0.35).float()
            spark_vecs = {
                e: F.normalize(vecs_b[e] + torch.randn_like(vecs_b[e]) * 0.14, p=2, dim=-1)
                for e in ACTUATOR_EYES_V7
            }

            self.opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = self.model(vecs_b, masks_b, mem_t, l0_spark_vecs=spark_vecs, l0_spark_active=spark_active)
                loss, _ = compute_multimodal_loss(out["preds"], vecs_b, masks_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
            self.opt.step()
            losses.append(float(loss.item()))
            self.total_sleep_steps += 1

        self.model.eval()
        rec = {
            "tag": tag,
            "branch_id": v4_ocean.branch_id,
            "stage_month": v4_ocean.stage_month,
            "steps": steps,
            "lr": round(float(lr), 6),
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
            "loss_mean": round(float(np.mean(losses)), 4),
            "kv_tokens": bank["n_tokens"],
            "kv_tiers": bank["tier_counts"],
            "sec": round(perf_counter() - t0, 2),
        }
        self.sleep_logs.append(rec)
        return rec

    def save_state(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "cfg": asdict(self.cfg),
                "model_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "opt_state": self.opt.state_dict(),
                "total_sleep_steps": self.total_sleep_steps,
                "sleep_logs": self.sleep_logs,
            },
            p,
        )
        return p

    @classmethod
    def load_state(cls, path: Path | str, *, device: str = "cuda") -> "V4DreamTrainer":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg_d = dict(ckpt["cfg"])
        if "replay_mix" in cfg_d:
            cfg_d["replay_mix"] = tuple(cfg_d["replay_mix"])
        trainer = cls(V4DreamConfig(**cfg_d), device=device)
        trainer.model.load_state_dict(ckpt["model_state"])
        trainer.model.to(trainer.device)
        trainer.opt.load_state_dict(ckpt["opt_state"])
        # Move optimizer state tensors to active device
        for st in trainer.opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(trainer.device)
        trainer.total_sleep_steps = int(ckpt.get("total_sleep_steps", 0))
        trainer.sleep_logs = list(ckpt.get("sleep_logs", []))
        return trainer

    def export_fp16_weights(self, path: Path | str) -> Path:
        """Export lightweight ~30 MB fp16 weights for product-state character bundle."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sd16 = {
            k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
            for k, v in self.model.state_dict().items()
        }
        torch.save({"cfg": asdict(self.cfg), "state_dict_fp16": sd16, "n_params": self.n_params}, p)
        return p


# ---------------------------------------------------------------------------
# Product-State Post-10yo Character Agent (V4-D1 / V4-D3: ΔN = 500 Light Sleep)
# ---------------------------------------------------------------------------
class ProductCharacterAgent:
    """Lightweight product-ready character agent: 0 new inputs = 0 decay; every ΔN=500 triggers light sleep."""

    def __init__(
        self,
        char_id: str,
        v4_ocean: V4DevelopmentalOcean,
        trainer: V4DreamTrainer,
        frame_lookup: dict[str, int] | None = None,
        *,
        delta_n_threshold: int = 500,
    ) -> None:
        self.char_id = char_id
        self.v4_ocean = v4_ocean
        self.trainer = trainer
        self.frame_lookup: dict[str, int] = dict(frame_lookup or {})
        self.delta_n_threshold = int(delta_n_threshold)
        self.pending_delta_n = 0
        self.recent_buffer: dict[str, dict[str, np.ndarray]] = {}
        self.light_sleeps_run = 0

    @classmethod
    def load_bundle(cls, bundle_dir: Path | str, *, device: str = "cuda") -> "ProductCharacterAgent":
        bdir = Path(bundle_dir)
        meta = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        v4_ocean = V4DevelopmentalOcean.load(bdir / "ocean.pkl")
        ckpt = torch.load(bdir / "bchain_fp16.pt", map_location="cpu", weights_only=False)
        cfg_d = dict(ckpt["cfg"])
        if "replay_mix" in cfg_d:
            cfg_d["replay_mix"] = tuple(cfg_d["replay_mix"])
        cfg = V4DreamConfig(**cfg_d)
        trainer = V4DreamTrainer(cfg, device=device)
        sd32 = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in ckpt["state_dict_fp16"].items()
        }
        trainer.model.load_state_dict(sd32)
        trainer.model.to(trainer.device).eval()
        frame_lookup = meta.get("frame_lookup_subset", {})
        return cls(
            meta["char_id"],
            v4_ocean,
            trainer,
            frame_lookup=frame_lookup,
            delta_n_threshold=int(cfg.product_delta_n),
        )

    def record_experience(
        self,
        vecs: dict[str, np.ndarray],
        obs_id: str,
        *,
        medium: str = "lived_reality",
        cache: FeatureCache | None = None,
    ) -> dict[str, Any] | None:
        """Record one live post-10yo visual experience. Zero calls = zero forgetting (cryogenic rest)."""
        uid = self.v4_ocean._unique_obs_id(obs_id, self.v4_ocean.global_month + 1)
        med_idx = int(SOURCE_MEDIUM_TO_IDX.get(medium, 0))
        self.frame_lookup[strip_obs_suffix(uid)] = med_idx
        self.v4_ocean.ocean.observe_multimodal(
            vecs,
            [vecs["semantic_eye"]],
            obs_id=uid,
            sem_labels=[f"live/{medium}"],
            vis_label="live",
        )
        base_id = strip_obs_suffix(uid)
        self.v4_ocean.visual_history.append((base_id, self.v4_ocean.global_month + 1, med_idx, False))
        self.recent_buffer[base_id] = {e: np.asarray(vecs[e], dtype=np.float32) for e in EYE_NAMES_V7}
        self.v4_ocean.total_impressions += 1
        self.pending_delta_n += 1

        if self.pending_delta_n >= self.delta_n_threshold:
            return self.run_light_sleep(cache=cache)
        return None

    def run_light_sleep(self, *, cache: FeatureCache | None = None) -> dict[str, Any]:
        """Event-driven local light sleep when ΔN > 0 (V4-D1: zero new input = zero decay)."""
        if self.pending_delta_n <= 0:
            return {"skipped": True, "reason": "zero_new_input", "steps": 0}
        rest_steps = max(12, int(round(0.15 * self.pending_delta_n)))
        self.v4_ocean.ocean.advance(int(self.v4_ocean.ocean.step) + rest_steps)
        self.v4_ocean.compact_ocean()

        if cache is None:
            replay_cache = FeatureCache(cache_dir=None, synthetic_visuals=self.recent_buffer)
        else:
            replay_cache = cache

        res = self.trainer.sleep_replay(
            self.v4_ocean,
            replay_cache,
            self.frame_lookup,
            lr=self.trainer.cfg.base_lr * self.trainer.cfg.product_lr_mult,
            steps=self.trainer.cfg.product_light_sleep_steps,
            tag=f"product_light_sleep_{self.light_sleeps_run + 1}",
        )
        self.pending_delta_n = 0
        self.light_sleeps_run += 1
        return res
