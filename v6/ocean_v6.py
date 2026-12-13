"""VisualOcean V6.0 — Pillar 2: Dual-Level Living Memory Ocean (Zero-SQLite, Write-Once).

Couples two synchronized living memory levels under the exact same Ebbinghaus + 6-channel
`FIR / WOR / dream` epistemic source monitoring + hard L3 dream firewall laws:

  1. Level 1 — Scene Macro Ocean:
       - Preserves Alpha 1.0 frozen `ocean_kernel.py` + `V5MultiEyeAdaptiveOcean` across all 7 eyes.
       - Embeds online sufficient physical & camera 3D stats directly on scene islands
         (`IslandSceneStatsBank`), permanently eliminating `v4_assets.sqlite` & `obs_ids[-8:]` bias.
  2. Level 2 — Entity Prototype Ocean (`EntityPrototypeOcean`):
       - Confidence-weighted ingestion (`Tier-H = 1.0`, `Tier-Part = 0.75`, `Tier-L = 0.35..0.45`):
         random over-segmentation noise cools out in L1, while recurring OOV objects naturally
         accumulate mass and graduate into L2/L3 prototypes.
       - Stores full 5D decoupled entity distributions (SigLIP2 768d, DINOv2 384d, CIELAB,
         Marigold PBR Albedo/Roughness/Metallic/Emissive/Translucent, 3D physical size & contact).
  3. Multimodal 3D Spatial Density Field (`MultimodalSpatialField`):
       - Unfragmented loose pairs `(Subject -> Entity)` and `(Parent -> Child)` with up to K=8
         continuous 3D Spatial Islands weighted by `entity_conf * z_confidence`.
  4. Cross-Level Hebbian Bridge (`scene_to_entity`):
       - Connects Level 1 `semantic_eye` islands <-> Level 2 Entity Prototypes.
"""

from __future__ import annotations

from collections import Counter
import gzip
import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from v5.contracts import (
    DREAM_EMERGENT_IDX,
    V5_EYE_NAMES,
    V5_NUM_SOURCE_MEDIA,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)
from v5.dream_ocean import assert_zero_l3_dream_pollution, upgrade_ocean_v5
from v5.export_lightweight import pack_lightweight_ocean

from .bundle_io import (
    BUNDLE_FORMAT_V1,
    has_legacy_pickle_bundle,
    has_safe_ocean_files,
    load_entity_spatial_safe,
    load_scene_ocean_safe,
    save_entity_spatial_safe,
    save_scene_ocean_safe,
)
from .security import sanitize_label, sanitize_palette

from .contracts_v6 import (
    ENTITY_OPTICAL_DIM,
    ENTITY_SEM_DIM,
    ENTITY_SHAPE_DIM,
    TIER_H,
    TIER_L_GEO,
    TIER_L_SEM,
    TIER_PART,
    V6_VERSION,
)
from .spatial_field import MultimodalSpatialField, project_scene_ctx

bootstrap_alpha10_paths()
from five_eye_ocean_v5 import EYE_NAMES_V7
from v4_ocean_engine import V4DevelopmentalOcean

_TIER_TO_IDX = {TIER_H: 0, TIER_PART: 1, TIER_L_SEM: 2, TIER_L_GEO: 3}
_CONTACT_TO_IDX = {"on_ground": 0, "elevated": 1, "far_bg": 2}
PORTABLE_PAIR_LIMIT = 24_000


def _hex_to_bin(hx: str) -> int | None:
    if not isinstance(hx, str) or not hx.startswith("#") or len(hx) != 7:
        return None
    try:
        r = int(hx[1:3], 16) // 24
        g = int(hx[3:5], 16) // 24
        b = int(hx[5:7], 16) // 24
        return (r << 10) | (g << 5) | b
    except Exception:
        return None


def _bin_to_hex(code: int) -> str:
    r = min(255, ((code >> 10) & 31) * 24 + 12)
    g = min(255, ((code >> 5) & 31) * 24 + 12)
    b = min(255, (code & 31) * 24 + 12)
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_luma_100(hx: str) -> float | None:
    if not isinstance(hx, str) or not hx.startswith("#") or len(hx) != 7:
        return None
    try:
        r = int(hx[1:3], 16) / 255.0
        g = int(hx[3:5], 16) / 255.0
        b = int(hx[5:7], 16) / 255.0
        return (0.2126 * r + 0.7152 * g + 0.0722 * b) * 100.0
    except Exception:
        return None


def derive_luma_p02_p99(
    luma_p10_p50_p90: list[float] | tuple[float, float, float],
    emissive_share: float = 0.0,
    palette_hexes: list[str] | None = None,
) -> list[float]:
    """Derive physically grounded [p02, p99] extreme luminance bounds for legacy V6 bundles."""
    p10, p50, p90 = [float(v) for v in (luma_p10_p50_p90 or [18.0, 48.0, 78.0])[:3]]
    low_tail = max(2.0, (p50 - p10) * 0.42)
    hi_tail = max(3.0, (p90 - p50) * 0.42)
    p02 = max(0.5, p10 - low_tail)
    p99 = min(99.5, p90 + hi_tail + float(max(0.0, emissive_share)) * 18.0)

    pal_lumas = [v for hx in (palette_hexes or []) if (v := _hex_luma_100(hx)) is not None]
    if pal_lumas:
        p02 = min(p02, max(0.5, min(pal_lumas) * 0.72))
        p99 = max(p99, min(99.5, max(pal_lumas) + float(max(0.0, emissive_share)) * 12.0))

    p02 = round(float(np.clip(p02, 0.5, p10)), 1)
    p99 = round(float(np.clip(p99, p90, 99.5)), 1)
    return [p02, p99]


# ---------------------------------------------------------------------------
# Level 1 Embedded Island Stats (Eliminates SQLite & obs_ids[-8:] recency bias)
# ---------------------------------------------------------------------------
class IslandSceneStats:
    """Online Welford/EMA scene optical + 3D camera statistics embedded directly on Level-1 islands."""

    __slots__ = (
        "weight",
        "z_weight",
        "count",
        "opt_mean",      # [mean_luma, p10, p50, p90, chroma, warm_cool, rough, metal, emis_share, edge, grain, p02, p99]
        "cam_mean",      # [fov_x_deg, horizon_y, pitch_deg, roll_deg, sub_x, sub_y, sub_z, sub_w, sub_h, sub_d]
        "cam_m2",
        "frame_counts",
        "palette_bins",
    )

    def __init__(self) -> None:
        self.weight: float = 0.0
        self.z_weight: float = 0.0
        self.count: int = 0
        self.opt_mean = np.zeros(13, dtype=np.float32)
        self.cam_mean = np.zeros(10, dtype=np.float32)
        self.cam_m2 = np.zeros(10, dtype=np.float32)
        self.frame_counts = np.zeros(V5_NUM_SOURCE_MEDIA, dtype=np.float32)
        self.palette_bins: dict[int, float] = {}

    def update(
        self,
        scene_summary: dict[str, Any],
        camera: dict[str, Any],
        sub_pos: list[float],
        sub_size: list[float],
        palette_hexes: list[str],
        *,
        medium_idx: int = 0,
        weight: float = 1.0,
    ) -> None:
        w = float(max(weight, 1e-4))
        self.weight += w
        self.count += 1
        a = w / self.weight

        if self.opt_mean.shape[0] < 13:
            ext = np.zeros(13, dtype=np.float32)
            ext[: self.opt_mean.shape[0]] = self.opt_mean
            d_p02, d_p99 = derive_luma_p02_p99(
                [float(ext[1]), float(ext[2]), float(ext[3])],
                float(ext[8]),
                [_bin_to_hex(b) for b, _ in sorted(self.palette_bins.items(), key=lambda kv: -kv[1])[:5]],
            )
            ext[11], ext[12] = d_p02, d_p99
            self.opt_mean = ext

        l3 = scene_summary.get("luma_p10_p50_p90") or [20.0, 50.0, 80.0]
        l2 = scene_summary.get("luma_p02_p99") or derive_luma_p02_p99(
            l3, float(scene_summary.get("emissive_share", 0.02)), palette_hexes
        )
        opt_v = np.array(
            [
                float(scene_summary.get("mean_luminance", 50.0)),
                float(l3[0]), float(l3[1]), float(l3[2]),
                float(scene_summary.get("mean_chroma", 15.0)),
                float(scene_summary.get("warm_cool_index", 0.0)),
                float(scene_summary.get("roughness_mean", 0.5)),
                float(scene_summary.get("metallic_mean", 0.05)),
                float(scene_summary.get("emissive_share", 0.02)),
                float(scene_summary.get("edge_sharpness", 0.05)),
                float(scene_summary.get("fine_grain_rms", 0.02)),
                float(l2[0]), float(l2[1]),
            ],
            dtype=np.float32,
        )
        self.opt_mean = self.opt_mean + a * (opt_v - self.opt_mean)

        # Camera & subject absolute 3D pose weighted by z_confidence
        zw = w * float(np.clip(camera.get("z_confidence", 0.4), 0.15, 1.0))
        self.z_weight += zw
        az = zw / self.z_weight
        cam_v = np.array(
            [
                float(camera.get("fov_x_deg", 50.0)),
                float(camera.get("horizon_y_norm", 0.45)),
                float(camera.get("pitch_deg", 0.0)),
                float(camera.get("roll_deg", 0.0)),
                float(sub_pos[0]), float(sub_pos[1]), float(sub_pos[2]),
                float(sub_size[0]), float(sub_size[1]), float(sub_size[2]),
            ],
            dtype=np.float32,
        )
        d1 = cam_v - self.cam_mean
        self.cam_mean = self.cam_mean + az * d1
        self.cam_m2 = self.cam_m2 + zw * d1 * (cam_v - self.cam_mean)

        if 0 <= medium_idx < V5_NUM_SOURCE_MEDIA:
            self.frame_counts[medium_idx] += w

        for rank, hx in enumerate(palette_hexes[:4]):
            b = _hex_to_bin(hx)
            if b is not None:
                self.palette_bins[b] = self.palette_bins.get(b, 0.0) + w * (4 - rank)
        if len(self.palette_bins) > 16:
            top = sorted(self.palette_bins.items(), key=lambda kv: -kv[1])[:10]
            self.palette_bins = dict(top)

    def to_dict(self) -> dict[str, Any]:
        top_bins = sorted(self.palette_bins.items(), key=lambda kv: -kv[1])[:5]
        palette = [_bin_to_hex(b) for b, _ in top_bins]
        l3 = [round(float(self.opt_mean[1]), 1), round(float(self.opt_mean[2]), 1), round(float(self.opt_mean[3]), 1)]
        if self.opt_mean.shape[0] >= 13 and (float(self.opt_mean[12]) > float(self.opt_mean[11])):
            l2 = [round(float(self.opt_mean[11]), 1), round(float(self.opt_mean[12]), 1)]
        else:
            l2 = derive_luma_p02_p99(l3, float(self.opt_mean[8]), palette)
        return {
            "count": self.count,
            "mean_luminance": round(float(self.opt_mean[0]), 1),
            "luma_p10_p50_p90": l3,
            "luma_p02_p99": l2,
            "luma_p02_p10_p50_p90_p99": [l2[0], l3[0], l3[1], l3[2], l2[1]],
            "dynamic_span": round(float(l2[1] - l2[0]), 1),
            "mean_chroma": round(float(self.opt_mean[4]), 1),
            "warm_cool_index": round(float(self.opt_mean[5]), 3),
            "roughness_mean": round(float(self.opt_mean[6]), 3),
            "metallic_mean": round(float(self.opt_mean[7]), 3),
            "emissive_share": round(float(self.opt_mean[8]), 4),
            "edge_sharpness": round(float(self.opt_mean[9]), 4),
            "fine_grain_rms": round(float(self.opt_mean[10]), 4),
            "fov_x_deg": round(float(self.cam_mean[0]), 2),
            "horizon_y_norm": round(float(self.cam_mean[1]), 3),
            "pitch_deg": round(float(self.cam_mean[2]), 2),
            "roll_deg": round(float(self.cam_mean[3]), 2),
            "subject_pos_3d": [round(float(self.cam_mean[4]), 3), round(float(self.cam_mean[5]), 3), round(float(self.cam_mean[6]), 3)],
            "subject_size_3d": [round(float(self.cam_mean[7]), 3), round(float(self.cam_mean[8]), 3), round(float(self.cam_mean[9]), 3)],
            "chromatic_palette": palette,
            "frame_counts": [round(float(v), 2) for v in self.frame_counts],
        }

    def pack(self) -> tuple:
        top_bins = sorted(self.palette_bins.items(), key=lambda kv: -kv[1])[:8]
        return (
            np.float32(self.weight),
            np.float32(self.z_weight),
            int(self.count),
            self.opt_mean.astype(np.float16),
            self.cam_mean.astype(np.float16),
            self.cam_m2.astype(np.float32),
            self.frame_counts.astype(np.float16),
            top_bins,
        )

    @classmethod
    def unpack(cls, tup: tuple) -> "IslandSceneStats":
        s = cls()
        s.weight = float(tup[0])
        s.z_weight = float(tup[1])
        s.count = int(tup[2])
        s.opt_mean = np.asarray(tup[3], dtype=np.float32)
        s.cam_mean = np.asarray(tup[4], dtype=np.float32)
        s.cam_m2 = np.asarray(tup[5], dtype=np.float32)
        s.frame_counts = np.asarray(tup[6], dtype=np.float32)
        s.palette_bins = {int(k): float(v) for k, v in tup[7]}
        return s


# ---------------------------------------------------------------------------
# Level 2 Entity Prototype Ocean (Vectorized L0-L3 + Ebbinghaus + L3 Firewall)
# ---------------------------------------------------------------------------
class EntityPrototype:
    """One living Entity Prototype Island aggregating 5D attributes & epistemic provenance."""

    __slots__ = (
        "pid",
        "tier",              # 0=L0, 1=L1, 2=L2, 3=L3
        "l3_sealed",
        "is_dream",
        "dream_hits",
        "sem_center",        # float32[768] unit
        "shape_center",      # float32[384] unit
        "opt_center",        # float32[24]
        "mass",              # sum of confidence weights (Tier-H ~1.0, Tier-L ~0.35)
        "z_mass",            # sum of entity_conf * z_conf
        "heat",
        "fatigue",
        "count",
        "last_month",
        "tier_counts",       # int32[4]: [H, Part, L_sem, L_geo]
        "frame_counts",      # float32[6]: 6-ch FIR/WOR/dream
        "size_3d_mean",      # float32[3]
        "size_3d_m2",        # float32[3]
        "pbr_mean",          # float32[7]: [alb_r, alb_g, alb_b, rough, metal, emis, trans]
        "luma_mean",         # float32[3]: [p10, p50, p90]
        "chroma_mean",
        "warm_cool_mean",
        "contact_counts",    # float32[3]: [on_ground, elevated, far_bg]
        "stuff_weight",
        "label_counts",      # dict[str, float]
        "palette_bins",      # dict[int, float]
    )

    def __init__(
        self,
        pid: int,
        sem_v: np.ndarray,
        shape_v: np.ndarray,
        opt_v: np.ndarray,
        rec: dict[str, Any],
        *,
        weight: float,
        z_conf: float,
        medium_idx: int,
        month: int,
        tier: int = 1,
        is_dream: bool = False,
    ) -> None:
        self.pid = int(pid)
        self.tier = int(tier)
        self.l3_sealed = False
        self.is_dream = bool(is_dream)
        self.dream_hits = 0

        self.sem_center = _unit_f32(sem_v)
        self.shape_center = _unit_f32(shape_v)
        self.opt_center = np.asarray(opt_v, dtype=np.float32).copy()

        w = float(max(weight, 1e-3))
        zw = w * float(np.clip(z_conf, 0.15, 1.0))
        self.mass = w
        self.z_mass = zw
        self.heat = min(2.0, 0.45 + 0.65 * w)
        self.fatigue = 0.0
        self.count = 1
        self.last_month = int(month)

        self.tier_counts = np.zeros(4, dtype=np.int32)
        ti = _TIER_TO_IDX.get(str(rec.get("tier", TIER_L_GEO)), 3)
        self.tier_counts[ti] = 1

        self.frame_counts = np.zeros(V5_NUM_SOURCE_MEDIA, dtype=np.float32)
        if is_dream:
            self.frame_counts[DREAM_EMERGENT_IDX] = w
        elif 0 <= medium_idx < V5_NUM_SOURCE_MEDIA:
            self.frame_counts[medium_idx] = w

        self.size_3d_mean = np.asarray(rec.get("size_3d", [0.5, 0.5, 0.5]), dtype=np.float32).copy()
        self.size_3d_m2 = np.full(3, 0.04 * zw, dtype=np.float32)

        alb = rec.get("albedo_rgb", [0.5, 0.5, 0.5])
        self.pbr_mean = np.array(
            [
                float(alb[0]), float(alb[1]), float(alb[2]),
                float(rec.get("roughness", 0.5)),
                float(rec.get("metallic", 0.0)),
                float(rec.get("emissive", 0.0)),
                float(rec.get("translucent", 0.0)),
            ],
            dtype=np.float32,
        )
        l3 = rec.get("luma_p10_p50_p90", [20.0, 50.0, 80.0])
        self.luma_mean = np.asarray(l3, dtype=np.float32).copy()
        self.chroma_mean = float(rec.get("mean_chroma", 10.0))
        self.warm_cool_mean = float(rec.get("warm_cool_index", 0.0))

        self.contact_counts = np.zeros(3, dtype=np.float32)
        ci = _CONTACT_TO_IDX.get(str(rec.get("contact_state", "elevated")), 1)
        self.contact_counts[ci] = w
        self.stuff_weight = w if rec.get("is_stuff") else 0.0

        self.label_counts: dict[str, float] = {}
        lbl = rec.get("panoptic_label")
        if lbl:
            self.label_counts[str(lbl)] = w

        self.palette_bins: dict[int, float] = {}
        for rank, hx in enumerate((rec.get("chromatic_palette") or [])[:3]):
            b = _hex_to_bin(hx)
            if b is not None:
                self.palette_bins[b] = w * (3 - rank)

    def update(
        self,
        sem_v: np.ndarray,
        shape_v: np.ndarray,
        opt_v: np.ndarray,
        rec: dict[str, Any],
        *,
        weight: float,
        z_conf: float,
        medium_idx: int,
        month: int,
    ) -> None:
        w = float(max(weight, 1e-3))
        old_m = self.mass
        self.mass = old_m + w
        # Bounded EMA floor (0.015) lets mature L2/L3 prototypes adapt gently during recent feeding
        alpha = max(w / self.mass, 0.012 if self.tier < 3 else 0.004)

        self.sem_center = _unit_f32((1.0 - alpha) * self.sem_center + alpha * _unit_f32(sem_v))
        self.shape_center = _unit_f32((1.0 - alpha) * self.shape_center + alpha * _unit_f32(shape_v))
        self.opt_center = (1.0 - alpha) * self.opt_center + alpha * np.asarray(opt_v, dtype=np.float32)

        self.heat = min(3.0, self.heat + 0.35 * w)
        self.count += 1
        self.last_month = int(month)

        ti = _TIER_TO_IDX.get(str(rec.get("tier", TIER_L_GEO)), 3)
        self.tier_counts[ti] += 1

        if 0 <= medium_idx < V5_NUM_SOURCE_MEDIA:
            self.frame_counts[medium_idx] += w

        zw = w * float(np.clip(z_conf, 0.15, 1.0))
        self.z_mass += zw
        az = max(zw / self.z_mass, 0.010 if self.tier < 3 else 0.003)
        sz = np.asarray(rec.get("size_3d", [0.5, 0.5, 0.5]), dtype=np.float32)
        d1 = sz - self.size_3d_mean
        self.size_3d_mean = self.size_3d_mean + az * d1
        self.size_3d_m2 = self.size_3d_m2 + zw * d1 * (sz - self.size_3d_mean)

        alb = rec.get("albedo_rgb", [0.5, 0.5, 0.5])
        pbr_v = np.array(
            [
                float(alb[0]), float(alb[1]), float(alb[2]),
                float(rec.get("roughness", 0.5)),
                float(rec.get("metallic", 0.0)),
                float(rec.get("emissive", 0.0)),
                float(rec.get("translucent", 0.0)),
            ],
            dtype=np.float32,
        )
        self.pbr_mean = (1.0 - alpha) * self.pbr_mean + alpha * pbr_v
        self.luma_mean = (1.0 - alpha) * self.luma_mean + alpha * np.asarray(rec.get("luma_p10_p50_p90", [20.0, 50.0, 80.0]), dtype=np.float32)
        self.chroma_mean = (1.0 - alpha) * self.chroma_mean + alpha * float(rec.get("mean_chroma", 10.0))
        self.warm_cool_mean = (1.0 - alpha) * self.warm_cool_mean + alpha * float(rec.get("warm_cool_index", 0.0))

        ci = _CONTACT_TO_IDX.get(str(rec.get("contact_state", "elevated")), 1)
        self.contact_counts[ci] += w
        if rec.get("is_stuff"):
            self.stuff_weight += w

        lbl = rec.get("panoptic_label")
        if lbl:
            s_lbl = str(lbl)
            self.label_counts[s_lbl] = self.label_counts.get(s_lbl, 0.0) + w
            if len(self.label_counts) > 8:
                self.label_counts = dict(sorted(self.label_counts.items(), key=lambda kv: -kv[1])[:5])

        for rank, hx in enumerate((rec.get("chromatic_palette") or [])[:3]):
            b = _hex_to_bin(hx)
            if b is not None:
                self.palette_bins[b] = self.palette_bins.get(b, 0.0) + w * (3 - rank)
        if len(self.palette_bins) > 12:
            self.palette_bins = dict(sorted(self.palette_bins.items(), key=lambda kv: -kv[1])[:8])

    def dominant_label(self) -> str | None:
        if not self.label_counts:
            return None
        return max(self.label_counts.items(), key=lambda kv: kv[1])[0]

    def summary_dict(self) -> dict[str, Any]:
        f_tot = float(self.frame_counts.sum()) or 1.0
        top_pal = sorted(self.palette_bins.items(), key=lambda kv: -kv[1])[:3]
        c_idx = int(np.argmax(self.contact_counts))
        c_name = ("on_ground", "elevated", "far_bg")[c_idx]
        return {
            "pid": self.pid,
            "tier": f"L{self.tier}",
            "label": sanitize_label(self.dominant_label(), max_len=48, fallback=f"emergent_proto_{self.pid}"),
            "is_emergent_oov": bool(not self.label_counts),
            "is_stuff": bool(self.stuff_weight > 0.5 * self.mass),
            "mass": round(float(self.mass), 2),
            "count": int(self.count),
            "tier_h_ratio": round(float(self.tier_counts[0] / max(1, self.count)), 3),
            "fir_share": round(float(self.frame_counts[0] / f_tot), 3),
            "size_3d": [round(float(v), 3) for v in self.size_3d_mean],
            "contact_state": c_name,
            "chromatic_palette": sanitize_palette([_bin_to_hex(b) for b, _ in top_pal], max_items=3),
            "luma_p10_p50_p90": [round(float(v), 1) for v in self.luma_mean],
            "mean_chroma": round(float(self.chroma_mean), 1),
            "warm_cool_index": round(float(self.warm_cool_mean), 3),
            "albedo_rgb": [round(float(v), 3) for v in self.pbr_mean[:3]],
            "roughness": round(float(self.pbr_mean[3]), 3),
            "metallic": round(float(self.pbr_mean[4]), 3),
            "emissive": round(float(self.pbr_mean[5]), 3),
            "translucent": round(float(self.pbr_mean[6]), 3),
        }

    def pack(self) -> tuple:
        return (
            self.pid, self.tier, self.l3_sealed, self.is_dream, self.dream_hits,
            self.sem_center.astype(np.float16),
            self.shape_center.astype(np.float16),
            self.opt_center.astype(np.float16),
            np.float32(self.mass), np.float32(self.z_mass),
            np.float32(self.heat), np.float32(self.fatigue),
            int(self.count), int(self.last_month),
            self.tier_counts.astype(np.int32),
            self.frame_counts.astype(np.float16),
            self.size_3d_mean.astype(np.float16),
            self.size_3d_m2.astype(np.float32),
            self.pbr_mean.astype(np.float16),
            self.luma_mean.astype(np.float16),
            np.float16(self.chroma_mean),
            np.float16(self.warm_cool_mean),
            self.contact_counts.astype(np.float16),
            np.float32(self.stuff_weight),
            dict(self.label_counts),
            dict(self.palette_bins),
        )

    @classmethod
    def unpack(cls, t: tuple) -> "EntityPrototype":
        p = cls.__new__(cls)
        (
            p.pid, p.tier, p.l3_sealed, p.is_dream, p.dream_hits,
            sem16, shp16, opt16,
            mass, z_mass, heat, fatigue,
            count, last_month,
            tc, fc, szm, szm2, pbr, lm, cm, wcm, cc, sw, lc, pb,
        ) = t
        p.sem_center = _unit_f32(np.asarray(sem16, dtype=np.float32))
        p.shape_center = _unit_f32(np.asarray(shp16, dtype=np.float32))
        p.opt_center = np.asarray(opt16, dtype=np.float32)
        p.mass = float(mass)
        p.z_mass = float(z_mass)
        p.heat = float(heat)
        p.fatigue = float(fatigue)
        p.count = int(count)
        p.last_month = int(last_month)
        p.tier_counts = np.asarray(tc, dtype=np.int32)
        p.frame_counts = np.asarray(fc, dtype=np.float32)
        p.size_3d_mean = np.asarray(szm, dtype=np.float32)
        p.size_3d_m2 = np.asarray(szm2, dtype=np.float32)
        p.pbr_mean = np.asarray(pbr, dtype=np.float32)
        p.luma_mean = np.asarray(lm, dtype=np.float32)
        p.chroma_mean = float(cm)
        p.warm_cool_mean = float(wcm)
        p.contact_counts = np.asarray(cc, dtype=np.float32)
        p.stuff_weight = float(sw)
        p.label_counts = dict(lc)
        p.palette_bins = {int(k): float(v) for k, v in pb.items()}
        return p


def _unit_f32(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(a))
    return (a / n).astype(np.float32) if n > 1e-8 else np.zeros_like(a, dtype=np.float32)


class EntityPrototypeOcean:
    """Fast vectorized Level-2 Living Entity Prototype Ocean with L0-L3 Ebbinghaus & L3 Dream Firewall."""

    def __init__(
        self,
        *,
        merge_cos_threshold: float = 0.79,
        max_prototypes: int = 2400,
        l3_seal_min_mass: float = 2.8,
        l2_promote_min_mass: float = 2.2,
    ) -> None:
        self.merge_cos_threshold = float(merge_cos_threshold)
        self.max_prototypes = int(max_prototypes)
        self.l3_seal_min_mass = float(l3_seal_min_mass)
        self.l2_promote_min_mass = float(l2_promote_min_mass)

        self.prototypes: dict[int, EntityPrototype] = {}
        self._next_pid: int = 1
        self.cold_pool_sealed: bool = False
        self.l3_sealed_pids: set[int] = set()
        self.total_entity_impressions: int = 0
        self.dream_total_writes: int = 0
        self.dream_total_promoted_l2: int = 0
        self.dream_total_dropped: int = 0

        # Vectorized contiguous matrix cache for ultra-fast matching (rebuilt lazily)
        self._mat_dirty: bool = True
        self._pid_arr: np.ndarray = np.empty((0,), dtype=np.int32)
        self._sem_mat: np.ndarray = np.empty((0, ENTITY_SEM_DIM), dtype=np.float32)
        self._shp_mat: np.ndarray = np.empty((0, ENTITY_SHAPE_DIM), dtype=np.float32)
        self._is_dream_arr: np.ndarray = np.empty((0,), dtype=bool)
        # Incremental buffer of newly created prototypes before next matrix rebuild
        self._buf_pids: list[int] = []
        self._buf_sem: list[np.ndarray] = []
        self._buf_shp: list[np.ndarray] = []
        self._buf_dream: list[bool] = []

    def _rebuild_mats(self) -> None:
        if not self.prototypes:
            self._pid_arr = np.empty((0,), dtype=np.int32)
            self._sem_mat = np.empty((0, ENTITY_SEM_DIM), dtype=np.float32)
            self._shp_mat = np.empty((0, ENTITY_SHAPE_DIM), dtype=np.float32)
            self._is_dream_arr = np.empty((0,), dtype=bool)
        else:
            plist = list(self.prototypes.values())
            self._pid_arr = np.array([p.pid for p in plist], dtype=np.int32)
            self._sem_mat = np.stack([p.sem_center for p in plist], axis=0).astype(np.float32)
            self._shp_mat = np.stack([p.shape_center for p in plist], axis=0).astype(np.float32)
            self._is_dream_arr = np.array([p.is_dream for p in plist], dtype=bool)
        self._buf_pids.clear()
        self._buf_sem.clear()
        self._buf_shp.clear()
        self._buf_dream.clear()
        self._mat_dirty = False

    def _ensure_mats(self) -> None:
        if self._mat_dirty or len(self._buf_pids) >= 64:
            self._rebuild_mats()

    def observe_entity(
        self,
        sem_v: np.ndarray,
        shape_v: np.ndarray,
        opt_v: np.ndarray,
        rec: dict[str, Any],
        *,
        z_conf: float,
        medium_idx: int,
        month: int,
        is_cold_stage: bool = False,
    ) -> int:
        """Ingest one entity observation into the Living Entity Ocean; returns matched/created `pid`."""
        self._ensure_mats()
        self.total_entity_impressions += 1

        sv = _unit_f32(sem_v)
        shv = _unit_f32(shape_v)
        w = float(np.clip(rec.get("confidence", 0.4), 0.15, 1.0))

        # Fast vectorized similarity against existing real prototypes (real obs NEVER merge into dream!)
        best_pid: int | None = None
        best_sim = -1.0

        if self._sem_mat.shape[0] > 0:
            sims = 0.74 * (self._sem_mat @ sv) + 0.26 * (self._shp_mat @ shv)
            # Passive resonance reinforcement on L1 dreams (same law as V5MultiEyeAdaptiveOcean)
            if self._is_dream_arr.any():
                d_idx = np.flatnonzero(self._is_dream_arr & (sims >= 0.86))
                for di in d_idx:
                    dp = self.prototypes.get(int(self._pid_arr[di]))
                    if dp is not None and dp.tier == 1:
                        dp.dream_hits += 1
                        dp.heat = min(2.2, dp.heat + 0.35)
                        dp.last_month = int(month)
                sims = np.where(self._is_dream_arr, -2.0, sims)
            i_max = int(np.argmax(sims))
            if float(sims[i_max]) > best_sim:
                best_sim = float(sims[i_max])
                best_pid = int(self._pid_arr[i_max])

        if self._buf_pids:
            for bp, bs, bsh, bd in zip(self._buf_pids, self._buf_sem, self._buf_shp, self._buf_dream):
                if bd:
                    continue
                s = 0.74 * float(np.dot(bs, sv)) + 0.26 * float(np.dot(bsh, shv))
                if s > best_sim:
                    best_sim = s
                    best_pid = bp

        # Slightly tighter threshold if labels disagree explicitly, looser if labels match!
        thr = self.merge_cos_threshold
        if best_pid is not None:
            cand = self.prototypes[best_pid]
            lbl = rec.get("panoptic_label")
            dom = cand.dominant_label()
            if lbl and dom:
                if lbl == dom:
                    thr -= 0.05
                else:
                    thr += 0.05

        if best_pid is not None and best_sim >= thr:
            p = self.prototypes[best_pid]
            p.update(sv, shv, opt_v, rec, weight=w, z_conf=z_conf, medium_idx=medium_idx, month=month)
            if is_cold_stage and p.mass >= self.l3_seal_min_mass:
                p.tier = 3
            return best_pid

        # Spawn new prototype (if at hard cap, merge into closest if close enough, else prune weakest L1)
        if len(self.prototypes) >= self.max_prototypes:
            if best_pid is not None and best_sim >= thr - 0.08:
                p = self.prototypes[best_pid]
                p.update(sv, shv, opt_v, rec, weight=w, z_conf=z_conf, medium_idx=medium_idx, month=month)
                return best_pid
            self._evict_weakest_non_l3(count=64)

        pid = self._next_pid
        self._next_pid += 1
        init_tier = 3 if (is_cold_stage and w >= 0.85) else 1
        proto = EntityPrototype(
            pid, sv, shv, opt_v, rec,
            weight=w, z_conf=z_conf, medium_idx=medium_idx, month=month, tier=init_tier,
        )
        self.prototypes[pid] = proto
        self._buf_pids.append(pid)
        self._buf_sem.append(proto.sem_center)
        self._buf_shp.append(proto.shape_center)
        self._buf_dream.append(False)
        return pid

    def seal_cold_pool(self) -> dict[str, Any]:
        """Seal Stage 1-3 childhood prototypes into immutable L3 cold pool (100% retention)."""
        self.l3_sealed_pids.clear()
        dropped = 0
        for pid in list(self.prototypes.keys()):
            p = self.prototypes[pid]
            if p.is_dream:
                continue
            if p.mass >= self.l3_seal_min_mass:
                p.tier = 3
                p.l3_sealed = True
                self.l3_sealed_pids.add(pid)
            elif p.mass < 0.9:
                del self.prototypes[pid]
                dropped += 1
            else:
                p.tier = 2
        self.cold_pool_sealed = True
        self._mat_dirty = True
        return {"l3_sealed_count": len(self.l3_sealed_pids), "pruned_noise": dropped}

    def end_of_month_consolidate(self, month: int) -> dict[str, int]:
        """Ebbinghaus monthly decay, L1->L2 promotion, noise pruning, and strict L2->L3 dream firewall."""
        promoted = 0
        pruned = 0
        for pid in list(self.prototypes.keys()):
            p = self.prototypes[pid]
            if p.l3_sealed:
                # L3 cold pool NEVER drops; gently cools heat
                p.heat = max(0.30, p.heat * 0.92)
                continue

            age = max(0, int(month) - p.last_month)
            p.heat *= 0.86 if p.tier == 1 else 0.93

            if p.is_dream:
                # Strict L2->L3 firewall: dream prototypes NEVER reach tier 3!
                if p.tier == 1 and p.dream_hits >= 2 and p.heat >= 0.70:
                    p.tier = 2
                    self.dream_total_promoted_l2 += 1
                elif age >= 2 and p.heat < 0.28:
                    del self.prototypes[pid]
                    self.dream_total_dropped += 1
                continue

            # Natural promotion: Tier-L recurring OOV objects graduate once mass crosses threshold!
            if p.tier == 1 and p.mass >= self.l2_promote_min_mass and p.count >= 3:
                p.tier = 2
                promoted += 1
            # Prune transient single-image noise (low mass Tier-L fragments that never repeated)
            elif p.tier == 1 and age >= 2 and p.mass < 1.1 and p.heat < 0.30:
                del self.prototypes[pid]
                pruned += 1
            elif p.tier == 2 and len(self.prototypes) > int(self.max_prototypes * 0.92) and age >= 12 and p.mass < 2.8:
                del self.prototypes[pid]
                pruned += 1

        self._mat_dirty = True
        return {"promoted_l2": promoted, "pruned": pruned, "total": len(self.prototypes)}

    def _evict_weakest_non_l3(self, count: int = 64) -> int:
        cands = [p for p in self.prototypes.values() if not p.l3_sealed and p.tier < 3]
        cands.sort(key=lambda p: (p.tier, p.mass * 0.6 + p.heat * 0.4))
        removed = 0
        for p in cands[:count]:
            if p.is_dream:
                self.dream_total_dropped += 1
            del self.prototypes[p.pid]
            removed += 1
        self._mat_dirty = True
        return removed

    def observe_dream_prototype(
        self,
        sem_v: np.ndarray,
        shape_v: np.ndarray,
        opt_v: np.ndarray,
        *,
        month: int,
        novelty_min: float = 0.08,
        novelty_max: float = 0.36,
        max_dream_ratio: float = 0.05,
    ) -> dict[str, Any]:
        """Inject a B-chain emergent entity prototype strictly into L1 (NEVER L3)."""
        self._ensure_mats()
        sv = _unit_f32(sem_v)
        shv = _unit_f32(shape_v)

        real_mask = ~self._is_dream_arr if self._sem_mat.shape[0] > 0 else np.zeros((0,), dtype=bool)
        if real_mask.any():
            sims = 0.74 * (self._sem_mat[real_mask] @ sv) + 0.26 * (self._shp_mat[real_mask] @ shv)
            nov_dist = 1.0 - float(np.clip(sims.max(), -1.0, 1.0))
        else:
            nov_dist = 0.20

        if nov_dist < novelty_min:
            return {"accepted": False, "reason": "too_close_to_real_memory", "novelty_dist": round(nov_dist, 4)}
        if nov_dist > novelty_max:
            return {"accepted": False, "reason": "too_far_hallucination_risk", "novelty_dist": round(nov_dist, 4)}

        active_dreams = sum(1 for p in self.prototypes.values() if p.is_dream and p.tier == 1)
        allowed = max(2, int(math.floor(max_dream_ratio * (len(self.prototypes) + 1))))
        if active_dreams >= allowed:
            return {"accepted": False, "reason": "l1_dream_quota_full", "novelty_dist": round(nov_dist, 4)}

        pid = self._next_pid
        self._next_pid += 1
        rec = {
            "tier": TIER_L_GEO,
            "size_3d": [0.6, 0.6, 0.6],
            "albedo_rgb": [float(opt_v[0]), float(opt_v[1]), float(opt_v[2])],
            "roughness": float(opt_v[8]),
            "metallic": float(opt_v[9]),
            "emissive": float(opt_v[10]),
            "translucent": float(opt_v[11]),
            "luma_p10_p50_p90": [float(opt_v[3] * 100), float(opt_v[4] * 100), float(opt_v[5] * 100)],
            "mean_chroma": float(opt_v[6] * 60.0),
            "warm_cool_index": float((opt_v[7] - 0.5) * 2.0),
        }
        proto = EntityPrototype(
            pid, sv, shv, opt_v, rec,
            weight=0.55, z_conf=0.5, medium_idx=DREAM_EMERGENT_IDX, month=month, tier=1, is_dream=True,
        )
        self.prototypes[pid] = proto
        self.dream_total_writes += 1
        self._mat_dirty = True
        return {"accepted": True, "pid": pid, "novelty_dist": round(nov_dist, 4)}

    def audit_l3(self) -> dict[str, Any]:
        violations = []
        l1_d = 0
        l2_d = 0
        for pid, p in self.prototypes.items():
            if p.is_dream:
                if p.tier >= 3 or p.l3_sealed:
                    violations.append(f"entity_dream_{pid}_in_L3")
                elif p.tier == 1:
                    l1_d += 1
                elif p.tier == 2:
                    l2_d += 1
        retained = sum(1 for pid in self.l3_sealed_pids if pid in self.prototypes)
        retention = float(retained / len(self.l3_sealed_pids)) if self.l3_sealed_pids else 1.0
        if violations:
            raise AssertionError(f"V6 ENTITY L3 DREAM POLLUTION: {violations[:10]}")
        return {
            "ok": True,
            "l3_sealed_count": len(self.l3_sealed_pids),
            "l3_retention": round(retention, 4),
            "l1_dream_entities": l1_d,
            "l2_dream_entities": l2_d,
            "total_prototypes": len(self.prototypes),
            "violations": [],
        }

    def query_by_semantic(
        self,
        sem_vec_768: np.ndarray,
        *,
        top_k: int = 12,
        min_mass: float = 0.8,
        include_l3: bool = True,
    ) -> list[tuple[int, float]]:
        self._ensure_mats()
        if self._sem_mat.shape[0] == 0:
            return []
        q = _unit_f32(sem_vec_768)
        sims = self._sem_mat @ q
        out = []
        for idx in np.argsort(-sims)[: top_k * 4]:
            pid = int(self._pid_arr[idx])
            p = self.prototypes.get(pid)
            if p is None or p.mass < min_mass:
                continue
            if not include_l3 and p.tier == 3:
                continue
            out.append((pid, float(sims[idx])))
            if len(out) >= top_k:
                break
        return out

    def pack_compact(self) -> dict[str, Any]:
        return {
            "merge_cos_threshold": self.merge_cos_threshold,
            "max_prototypes": self.max_prototypes,
            "l3_seal_min_mass": self.l3_seal_min_mass,
            "l2_promote_min_mass": self.l2_promote_min_mass,
            "next_pid": self._next_pid,
            "cold_pool_sealed": self.cold_pool_sealed,
            "l3_sealed_pids": sorted(self.l3_sealed_pids),
            "total_entity_impressions": self.total_entity_impressions,
            "dream_total_writes": self.dream_total_writes,
            "dream_total_promoted_l2": self.dream_total_promoted_l2,
            "dream_total_dropped": self.dream_total_dropped,
            "prototypes": [p.pack() for p in self.prototypes.values()],
        }

    @classmethod
    def unpack_compact(cls, blob: dict[str, Any]) -> "EntityPrototypeOcean":
        eo = cls(
            merge_cos_threshold=float(blob.get("merge_cos_threshold", 0.79)),
            max_prototypes=int(blob.get("max_prototypes", 2400)),
            l3_seal_min_mass=float(blob.get("l3_seal_min_mass", 2.8)),
            l2_promote_min_mass=float(blob.get("l2_promote_min_mass", 2.2)),
        )
        eo._next_pid = int(blob.get("next_pid", 1))
        eo.cold_pool_sealed = bool(blob.get("cold_pool_sealed", False))
        eo.l3_sealed_pids = set(int(x) for x in (blob.get("l3_sealed_pids") or []))
        eo.total_entity_impressions = int(blob.get("total_entity_impressions", 0))
        eo.dream_total_writes = int(blob.get("dream_total_writes", 0))
        eo.dream_total_promoted_l2 = int(blob.get("dream_total_promoted_l2", 0))
        eo.dream_total_dropped = int(blob.get("dream_total_dropped", 0))
        for tup in blob.get("prototypes") or []:
            p = EntityPrototype.unpack(tup)
            eo.prototypes[p.pid] = p
        eo._mat_dirty = True
        return eo


# ---------------------------------------------------------------------------
# Unified VisualOcean V6 Dual-Level Memory Container
# ---------------------------------------------------------------------------
class VisualOceanV6:
    """Complete Zero-SQLite Dual-Level Living Memory Ocean (Level 1 Scene + Level 2 Entity + 3D Spatial Field)."""

    def __init__(self, v4_scene_ocean: V4DevelopmentalOcean) -> None:
        upgrade_ocean_v5(v4_scene_ocean.ocean)
        self.scene_ocean = v4_scene_ocean
        self.entity_ocean = EntityPrototypeOcean()
        self.spatial_field = MultimodalSpatialField(max_modes_per_pair=8, max_pairs=24000)
        # Embedded Level-1 island physical & camera stats: (eye_name, lineage_id) -> IslandSceneStats
        self.island_stats: dict[tuple[str, int], IslandSceneStats] = {}
        # Cross-level Hebbian bridge: scene_sem_lineage_id -> dict[entity_pid, float_weight]
        self.scene_to_entity: dict[int, dict[int, float]] = {}
        # Epistemic medium lookup strictly kept in memory (never points to raw disk paths!)
        self.frame_lookup: dict[str, int] = {}

    def _active_lineage_for_eye(self, eye: str, vec: np.ndarray) -> int | None:
        oc = self.scene_ocean.ocean.eyes.get(eye)
        if oc is None:
            return None
        v = _unit_f32(vec).astype(np.float64)
        best_lid = None
        best_cos = -2.0
        for L in (0, 1, 2, 3):
            for lid, isl in oc.layers[L].items():
                if not isl.points:
                    continue
                c = float(np.dot(v, isl.center))
                if c > best_cos:
                    best_cos = c
                    best_lid = int(lid)
            if best_lid is not None and best_cos >= 0.80:
                break
        return best_lid

    def observe_v6_experience(
        self,
        obs_id: str,
        vecs_7eye: dict[str, np.ndarray],
        v6_packet: dict[str, Any],
        *,
        medium_idx: int,
        month: int,
        is_cold_stage: bool = False,
        update_scene_ocean: bool = True,
    ) -> dict[str, Any]:
        """Write-Once ingestion: updates Level 1 Scene, Level 2 Entity Prototypes, and Multimodal 3D Spatial Field."""
        uid = self.scene_ocean._unique_obs_id(obs_id, month) if update_scene_ocean else obs_id
        self.frame_lookup[obs_id] = int(medium_idx)
        self.frame_lookup[uid] = int(medium_idx)

        if update_scene_ocean:
            v64 = {e: np.asarray(vecs_7eye[e], dtype=np.float64) for e in EYE_NAMES_V7}
            self.scene_ocean.ocean.observe_multimodal(
                v64,
                [v64["semantic_eye"]],
                obs_id=uid,
                sem_labels=[f"v6/{medium_idx}"],
                vis_label="v6",
            )
            self.scene_ocean.total_impressions += 1
            self.scene_ocean.visual_history.append((obs_id, int(month), int(medium_idx), bool(is_cold_stage)))

        # Update island-embedded Level-1 scene & camera 3D stats (ZERO SQLite needed at decode time!)
        cam = v6_packet["camera"]
        summary = v6_packet["scene_summary"]
        sub_pos = v6_packet["subject_pos_3d"]
        sub_size = v6_packet["subject_size_3d"]
        ents = v6_packet["entities"]
        pal_scene: list[str] = []
        for e in ents[:4]:
            pal_scene.extend((e.get("chromatic_palette") or [])[:1])

        sem_lid: int | None = None
        for eye in ("color", "space", "semantic_eye"):
            lid = self._active_lineage_for_eye(eye, vecs_7eye[eye])
            if lid is not None:
                st = self.island_stats.get((eye, lid))
                if st is None:
                    st = IslandSceneStats()
                    self.island_stats[(eye, lid)] = st
                st.update(summary, cam, sub_pos, sub_size, pal_scene, medium_idx=medium_idx, weight=1.0)
                if eye == "semantic_eye":
                    sem_lid = lid

        # Level 2: Ingest all entities with confidence weighting
        z_conf = float(cam.get("z_confidence", 0.45))
        scene_ctx = project_scene_ctx(vecs_7eye.get("semantic_eye"))
        sem_arr = np.asarray(v6_packet["entity_sem_fp16"], dtype=np.float32)
        shp_arr = np.asarray(v6_packet["entity_shape_fp16"], dtype=np.float32)
        opt_arr = np.asarray(v6_packet["entity_optical_fp16"], dtype=np.float32)

        eid_to_pid: dict[int, int] = {}
        sub_pid: int | None = None
        for idx, rec in enumerate(ents):
            pid = self.entity_ocean.observe_entity(
                sem_arr[idx], shp_arr[idx], opt_arr[idx], rec,
                z_conf=z_conf, medium_idx=medium_idx, month=month, is_cold_stage=is_cold_stage,
            )
            eid_to_pid[int(rec["entity_id"])] = pid
            if rec.get("is_subject"):
                sub_pid = pid
            if sem_lid is not None:
                bridge = self.scene_to_entity.setdefault(sem_lid, {})
                bridge[pid] = bridge.get(pid, 0.0) + float(rec.get("confidence", 0.4))

        # Multimodal 3D Spatial Field updates (Subject-Relative backbone + Parent-Attachment supplement)
        for rec in ents:
            eid = int(rec["entity_id"])
            pid = eid_to_pid.get(eid)
            if pid is None:
                continue
            w_sp = float(rec.get("confidence", 0.4)) * z_conf
            # 1. Subject-relative 3D spatial peak
            if sub_pid is not None and pid != sub_pid and not rec.get("is_subject"):
                self.spatial_field.observe(
                    sub_pid, pid,
                    rec["rel_to_subject"], rec["scale_to_subject"],
                    rel_kind=0, weight=w_sp, medium_idx=medium_idx, scene_ctx=scene_ctx,
                )
            # 2. Local structural parent-attachment 3D peak
            par_eid = rec.get("parent_entity_id")
            if par_eid is not None and rec.get("rel_to_parent") is not None:
                par_pid = eid_to_pid.get(int(par_eid))
                if par_pid is not None and par_pid != pid:
                    self.spatial_field.observe(
                        par_pid, pid,
                        rec["rel_to_parent"], rec["scale_to_parent"],
                        rel_kind=1, weight=w_sp, medium_idx=medium_idx, scene_ctx=scene_ctx,
                    )

        # Keep cross-level bridge compact per scene island
        if sem_lid is not None and len(self.scene_to_entity[sem_lid]) > 48:
            top_b = sorted(self.scene_to_entity[sem_lid].items(), key=lambda kv: -kv[1])[:32]
            self.scene_to_entity[sem_lid] = dict(top_b)

        return {"uid": uid, "n_entities": len(ents), "subject_pid": sub_pid, "pids": list(eid_to_pid.values())}

    def audit_all_integrity(self) -> dict[str, Any]:
        frozen = assert_frozen_core_intact()
        l1_audit = assert_zero_l3_dream_pollution(self.scene_ocean.ocean)
        l2_audit = self.entity_ocean.audit_l3()
        return {
            "ok": bool(frozen["ok"] and l1_audit["ok"] and l2_audit["ok"]),
            "frozen_core_ok": bool(frozen["ok"]),
            "level1_l3_audit": l1_audit,
            "level2_entity_audit": l2_audit,
            "spatial_pairs": len(self.spatial_field.pairs),
            "spatial_observations": self.spatial_field.total_observations,
            "embedded_island_stats": len(self.island_stats),
        }

    def save_portable_bundle(self, bundle_dir: Path | str) -> dict[str, Any]:
        """Save 100% zero-image, zero-SQLite, pickle-free portable V6 ocean (`safetensors` + `json.gz`)."""
        bdir = Path(bundle_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        audit = self.audit_all_integrity()

        # Compact Level 1 Scene Ocean into pickle-free safetensors + json.gz (zero raw image refs)
        l1_res = save_scene_ocean_safe(self.scene_ocean, bdir, max_l3_points=2, max_l012_points=4)

        # Compact Level 2 Entity Ocean + Multimodal Spatial Field + Embedded Island Stats
        self.spatial_field.prune(PORTABLE_PAIR_LIMIT)
        audit["training_spatial_pairs"] = audit["spatial_pairs"]
        audit["spatial_pairs"] = len(self.spatial_field.pairs)
        l2_mb = save_entity_spatial_safe(self, bdir)
        l1_mb = round(float(l1_res["ocean_mb"]), 2)
        return {
            "bundle_format": BUNDLE_FORMAT_V1,
            "l1_scene_mb": l1_mb,
            "l2_entity_spatial_mb": l2_mb,
            "ocean_total_mb": round(l1_mb + l2_mb, 2),
            "audit": audit,
        }

    @classmethod
    def load_portable_bundle(
        cls,
        bundle_dir: Path | str,
        *,
        allow_legacy_pickle: bool = False,
    ) -> "VisualOceanV6":
        """Load a portable V6 bundle.

        Loads pickle-free `safetensors` + `json.gz` bundles by default. Legacy `.pkl.gz` bundles
        are refused unless `allow_legacy_pickle=True` is explicitly requested (e.g. for local migration).
        """
        bdir = Path(bundle_dir)
        if has_safe_ocean_files(bdir):
            v4_oc = load_scene_ocean_safe(bdir)
            v6 = cls(v4_oc)
            l2 = load_entity_spatial_safe(bdir)
            v6.entity_ocean = l2["entity_ocean"]
            v6.spatial_field = l2["spatial_field"]
            v6.island_stats = l2["island_stats"]
            v6.scene_to_entity = l2["scene_to_entity"]
            return v6

        if has_legacy_pickle_bundle(bdir):
            if not allow_legacy_pickle:
                raise ValueError(
                    f"Legacy pickle bundle detected at '{bdir}'. Refusing to unpickle by default for safety. "
                    f"If you trust this local bundle, migrate it to the pickle-free safetensors format once via:\n"
                    f"  python -m v6.convert_bundle \"{bdir}\" --out-dir \"{bdir}_safe\" --allow-legacy-pickle"
                )
            from v5.export_lightweight import load_v5_ocean

            v4_oc = load_v5_ocean(bdir / "v6_scene_ocean.pkl.gz")
            v6 = cls(v4_oc)
            with gzip.open(bdir / "v6_entity_spatial.pkl.gz", "rb") as f:
                l2_legacy = pickle.load(f)
            v6.entity_ocean = EntityPrototypeOcean.unpack_compact(l2_legacy["entity_ocean"])
            v6.spatial_field = MultimodalSpatialField.unpack_compact(l2_legacy["spatial_field"])
            v6.island_stats = {tuple(k): IslandSceneStats.unpack(v) for k, v in (l2_legacy.get("island_stats") or {}).items()}
            v6.scene_to_entity = {int(k): dict(d) for k, d in (l2_legacy.get("scene_to_entity") or {}).items()}
            return v6

        raise FileNotFoundError(f"Incomplete or missing V6 ocean files in {bdir}")
