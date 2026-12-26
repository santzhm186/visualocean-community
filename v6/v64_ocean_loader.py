"""VisualOcean V6.4 — Standalone Pure-Data Loader for Seven-Eye Entity Ocean & P7/P9 Scene Extensions.

Design Guarantees:
  1. 100% pickle-free (`safetensors` + UTF-8 JSON/gzip), zero raw images, zero SQLite.
  2. Zero edits to Alpha 1.0 frozen core (5/5 SHA-256 untouched) and zero external runtime
     dependency on Colab training directories.
  3. Policy-consistent lossless indexing: under a fixed `index_policy` (`"full"` or
     `"consolidated_l1_plus"`), raw load, cache hit, and cache-disabled load produce the
     exact same logical index, preserving exact source tensor dtypes (no forced F32->F16
     downcast) and zero spatial peak truncation.
  4. Explicit 3D coordinate frame metadata on every spatial peak (`"world_absolute_delta"`
     for `kind=2`, `"subject_normalized"` for `kind=0`, `"parent_part_normalized"` for `kind=1`),
     searched strictly by ascending ancestor hop distance so exact matches always beat ancestors.
  5. Supports both V6.4 (`v63_scene_extensions.*`) and V6.3 (`v63_extensions.*`) P7/P9 extensions.
  6. Zero weak-label blacklist interception & zero frontend keyword/rule medium routing.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file

from .security import sanitize_finite_float, sanitize_hex_color, sanitize_label, sanitize_palette

SEVEN_EYE_NAMES: tuple[str, ...] = (
    "semantic_eye",
    "subject",
    "color",
    "material",
    "space",
    "comp",
    "entropy",
)

# Active populated media channels (indices 0..3 of the 6-channel V5_SOURCE_MEDIA contract;
# channels 4..5 literary_imagined / dream_emergent are 0 in current bundles).
SOURCE_MEDIA_ACTIVE: tuple[str, ...] = (
    "lived_reality",       # idx 0: first_person_world
    "print_art_magazine",  # idx 1: world_within_world
    "film_tv",             # idx 2: world_within_world
    "game_virtual",        # idx 3: world_within_world
)

VALID_INDEX_POLICIES: tuple[str, ...] = ("full", "consolidated_l1_plus")

COORD_FRAME_BY_KIND: dict[int, str] = {
    0: "subject_normalized",      # rel_to_subject normalized by anchor scale max(W, H)
    1: "parent_part_normalized",  # physical child part relative to parent (Step 5 only)
    2: "world_absolute_delta",    # same-image neighbor world-space delta (pos_b - pos_a)
}

_EYE_THRESHOLDS: dict[str, tuple[float, ...]] = {
    "semantic_eye": (0.42, 0.56, 0.72, 0.84, 0.92),
    "subject": (0.38, 0.52, 0.68, 0.80, 0.90),
    "color": (58.0, 30.0, 16.0, 9.0, 5.0),
    "material": (0.65, 0.42, 0.26, 0.16, 0.10),
    "space": (1.40, 0.90, 0.58, 0.36, 0.22),
    "comp": (0.78, 0.50, 0.32, 0.20, 0.12),
    "entropy": (0.55, 0.36, 0.22, 0.14, 0.08),
}

_CACHE_SCHEMA = "visualocean_v64_lossless_index_cache_v2"
_SLICE_ZONES: tuple[str, ...] = (
    "bottom_base",
    "lower_body",
    "lower_mid",
    "upper_mid",
    "upper_body",
    "top_crown",
)


# ---------------------------------------------------------------------------
# Pure Color, Lighting-Conditioned Apparent Lab, & Vector Math Helpers
# ---------------------------------------------------------------------------
def unit_f32(v: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(np.asarray(v, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = float(np.linalg.norm(a))
    return (a / n).astype(np.float32) if n > 1e-8 else np.zeros_like(a, dtype=np.float32)


def rgb01_to_hex(rgb: np.ndarray | list[float]) -> str:
    r, g, b = [int(round(float(np.clip(c, 0.0, 1.0)) * 255.0)) for c in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_lab(hx: str) -> np.ndarray:
    s = sanitize_hex_color(hx) or "#808080"
    rgb = np.array([int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)], dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    x = (0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]) / 0.95047
    y = (0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]) / 1.00000
    z = (0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]) / 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = x ** (1.0 / 3.0) if x > eps else (kappa * x + 16.0) / 116.0
    fy = y ** (1.0 / 3.0) if y > eps else (kappa * y + 16.0) / 116.0
    fz = z ** (1.0 / 3.0) if z > eps else (kappa * z + 16.0) / 116.0
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.array([L, a, b], dtype=np.float32)


def lab_to_hex(lab: np.ndarray | list[float]) -> str:
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    eps = 0.008856
    kappa = 903.3
    xr = fx ** 3 if (fx ** 3) > eps else (116.0 * fx - 16.0) / kappa
    yr = ((L + 16.0) / 116.0) ** 3 if L > kappa * eps else L / kappa
    zr = fz ** 3 if (fz ** 3) > eps else (116.0 * fz - 16.0) / kappa
    x, y, z = xr * 0.95047, yr * 1.00000, zr * 1.08883
    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    lin = np.clip(np.array([r, g, bl], dtype=np.float64), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return rgb01_to_hex(srgb)


def delta_e_lab(lab1: np.ndarray | list[float], lab2: np.ndarray | list[float]) -> float:
    a = np.asarray(lab1[:3], dtype=np.float32)
    b = np.asarray(lab2[:3], dtype=np.float32)
    return float(np.linalg.norm(a - b))


def apply_lighting_to_albedo_lab(
    albedo_lab: np.ndarray | list[float],
    lighting_mode: dict[str, Any] | None,
) -> list[float]:
    """Synthesize estimated apparent lit CIELAB from intrinsic albedo + selected P7 lighting mode.

    Shared by BOTH Step `06b_color` and `ScopeCritiqueEngine` so separation metrics are 100%
    consistent and respond genuinely when Step `06a_lighting` switches modes.
    Note: this is an analytical scene-prior estimate (no 3D path-traced render).
    """
    L0, a0, b0 = float(albedo_lab[0]), float(albedo_lab[1]), float(albedo_lab[2])
    if not lighting_mode:
        return [round(L0, 1), round(a0, 1), round(b0, 1)]

    mean_luma = float(lighting_mode.get("mean_luma", 42.0))
    lb = lighting_mode.get("luma_p02_p10_p50_p90_p99") or [8.0, 18.0, mean_luma, min(95.0, mean_luma + 25.0), min(98.0, mean_luma + 35.0)]
    p02 = float(lb[0]) if len(lb) >= 1 else 6.0
    p99 = float(lb[4]) if len(lb) >= 5 else min(98.0, mean_luma + 35.0)
    warm_cool = float(lighting_mode.get("warm_cool_index", 0.0))

    # Smooth exposure gain & shadow floor/highlight ceiling from the selected P7 lighting peak
    exp_gain = float(np.clip(mean_luma / 45.0, 0.30, 1.35))
    L_lit = p02 * 0.30 + L0 * exp_gain
    L_lit = float(np.clip(L_lit, max(0.0, p02 * 0.25), min(100.0, max(p99, p02 + 12.0))))

    # Chromatic compression in low light + subtle ambient sky/ground color cast + warm/cool shift
    chroma_scale = float(np.clip(0.45 + 0.55 * exp_gain, 0.45, 1.10))
    amb_hexes = (lighting_mode.get("sky_palette") or [])[:1] + (lighting_mode.get("ground_palette") or [])[:1]
    amb_a, amb_b = 0.0, 0.0
    if amb_hexes:
        amb_labs = [hex_to_lab(h) for h in amb_hexes if sanitize_hex_color(h)]
        if amb_labs:
            amb_a = float(np.mean([x[1] for x in amb_labs]))
            amb_b = float(np.mean([x[2] for x in amb_labs]))

    a_lit = float(np.clip(a0 * chroma_scale + 0.14 * amb_a + warm_cool * 4.5, -110.0, 110.0))
    b_lit = float(np.clip(b0 * chroma_scale + 0.14 * amb_b + warm_cool * 9.0, -110.0, 110.0))
    return [round(L_lit, 1), round(a_lit, 1), round(b_lit, 1)]


def bin_to_hex(code: int) -> str:
    r = min(255, ((int(code) >> 10) & 31) * 24 + 12)
    g = min(255, ((int(code) >> 5) & 31) * 24 + 12)
    b = min(255, (int(code) & 31) * 24 + 12)
    return f"#{r:02x}{g:02x}{b:02x}"


def _directions_from_delta(d_xyz: np.ndarray) -> list[str]:
    dirs: list[str] = []
    dx, dy, dz = float(d_xyz[0]), float(d_xyz[1]), float(d_xyz[2])
    if abs(dx) > 0.15:
        dirs.append("right" if dx > 0 else "left")
    if abs(dy) > 0.12:
        dirs.append("above" if dy > 0 else "below")
    if abs(dz) > 0.18:
        dirs.append("behind" if dz > 0 else "in_front")
    return dirs or ["adjacent"]


def _file_quick_digest(path: Path, chunk_bytes: int = 512 * 1024) -> str:
    """Fast, content-bound fingerprint covering size + head & tail chunks of large bundle binaries."""
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    with path.open("rb") as fh:
        head = fh.read(chunk_bytes)
        h.update(head)
        if st.st_size > chunk_bytes:
            fh.seek(max(0, st.st_size - chunk_bytes))
            h.update(fh.read(chunk_bytes))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# P7 (Continuous Illumination) & P9 (Native 2D Layout Skeleton) Loader
# Supports BOTH V6.4 (`v63_scene_extensions.*`) and V6.3 (`v63_extensions.*`)!
# ---------------------------------------------------------------------------
class V64SceneExtensions:
    """Read-only pure-data view of P7 illumination & P9 layout extensions (V6.4 & V6.3 compatible)."""

    def __init__(self) -> None:
        self.available: bool = False
        self.source_format: str = "none"
        self.illum_modes: dict[int, list[dict[str, Any]]] = {}
        self.illum_sem_ctx: np.ndarray = np.zeros((0, 32), dtype=np.float32)
        self.layouts: dict[int, dict[str, Any]] = {}

    @classmethod
    def load(cls, bundle_dir: Path | str) -> "V64SceneExtensions":
        bdir = Path(bundle_dir)
        obj = cls()

        # Prefer V6.4 zero-orphan scene-only extensions; fall back to V6.3 combined extensions
        candidates = (
            ("v64_scene_only", bdir / "v63_scene_extensions.safetensors", bdir / "v63_scene_extensions.json.gz"),
            ("v63_combined", bdir / "v63_extensions.safetensors", bdir / "v63_extensions.json.gz"),
        )
        chosen = None
        for fmt, st_p, js_p in candidates:
            if st_p.is_file() and js_p.is_file():
                chosen = (fmt, st_p, js_p)
                break
        if chosen is None:
            return obj

        fmt, st_p, js_p = chosen
        # Use safe_open to read ONLY `illum_sem_ctx` (avoids loading 554 MB of unused V6.3 anatomy tensors!)
        with safe_open(str(st_p), framework="numpy") as f_st:
            if "illum_sem_ctx" in f_st.keys():
                obj.illum_sem_ctx = f_st.get_tensor("illum_sem_ctx").astype(np.float32)

        with gzip.open(js_p, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)

        for lid_s, items in (payload.get("illum") or {}).items():
            obj.illum_modes[int(lid_s)] = list(items)
        for lid_s, sk in (payload.get("layout") or {}).items():
            obj.layouts[int(lid_s)] = dict(sk)
        obj.available = bool(obj.illum_modes or obj.layouts)
        obj.source_format = fmt if obj.available else "none"
        return obj

    def island_illum_weight(self, sem_lid: int) -> float:
        ms = self.illum_modes.get(int(sem_lid)) or []
        return float(sum(float(m.get("weight", 0.0)) for m in ms))

    def island_layout_weight(self, sem_lid: int) -> float:
        sk = self.layouts.get(int(sem_lid))
        return float(sk.get("weight", 0.0)) if sk else 0.0

    def recall_illumination(
        self,
        sem_lid: int,
        query_sem_ctx: np.ndarray | None = None,
        *,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        modes = self.illum_modes.get(int(sem_lid)) or []
        if not modes:
            return []
        q_ctx = unit_f32(query_sem_ctx) if query_sem_ctx is not None else None
        scored: list[tuple[float, dict[str, Any]]] = []
        for m in modes:
            w = float(m.get("weight", 0.0))
            s_idx = int(m.get("sem_idx", -1))
            ctx_s = 0.0
            if q_ctx is not None and 0 <= s_idx < self.illum_sem_ctx.shape[0]:
                ctx_s = float(np.dot(q_ctx, self.illum_sem_ctx[s_idx]))
            score = 0.25 * math.log1p(max(0.0, w)) + 1.50 * ctx_s
            scored.append((score, m))
        scored.sort(key=lambda r: -r[0])

        out: list[dict[str, Any]] = []
        for sc, m in scored[:top_k]:
            lv = m.get("light_vec") or [0.4, 0.35, 0.0, 0.05]
            lb = m.get("luma_bounds") or [8.0, 18.0, 42.0, 68.0, 82.0]
            top_h = lambda bins, k: sanitize_palette(
                [bin_to_hex(int(b)) for b, _ in sorted((bins or {}).items(), key=lambda kv: -float(kv[1]))[:k]],
                max_items=k,
            )
            out.append({
                "source_island_lid": int(sem_lid),
                "mean_luma": sanitize_finite_float(float(lv[0]) * 100.0, default=40.0, lo=0.0, hi=100.0, digits=1),
                "contrast_iqr": sanitize_finite_float(float(lv[1]) * 100.0, default=35.0, lo=0.0, hi=100.0, digits=1),
                "warm_cool_index": sanitize_finite_float(float(lv[2]), default=0.0, lo=-1.0, hi=1.0, digits=3),
                "emissive_share": sanitize_finite_float(float(lv[3]), default=0.05, lo=0.0, hi=1.0, digits=3),
                "luma_p02_p10_p50_p90_p99": [
                    sanitize_finite_float(float(x), default=40.0, lo=0.0, hi=100.0, digits=1) for x in lb[:5]
                ],
                "sky_palette": top_h(m.get("sky_bins"), 3),
                "ground_palette": top_h(m.get("ground_bins"), 3),
                "scene_palette": top_h(m.get("scene_bins"), 5),
                "weight": round(float(m.get("weight", 0.0)), 2),
                "count": int(m.get("count", 0)),
                "resonance_score": round(float(sc), 3),
            })
        return out

    def recall_layout(self, sem_lid: int, *, max_strips: int = 8) -> dict[str, Any] | None:
        sk = self.layouts.get(int(sem_lid))
        if not sk:
            return None
        strips_raw = sk.get("stuff_strips") or {}
        strips = [
            {
                "label": sanitize_label(lbl, max_len=32, fallback="surface"),
                "band_y": [round(float(v[0]), 3), round(float(v[1]), 3)],
                "span_x": [round(float(v[2]), 3), round(float(v[3]), 3)],
                "area_share": round(float(v[4]), 3),
                "weight": round(float(v[5]), 2),
                "layer_role": "stuff_strip",
            }
            for lbl, v in sorted(strips_raw.items(), key=lambda kv: -float(kv[1][5]))[:max_strips]
            if len(v) >= 6
        ]
        return {
            "source_island_lid": int(sem_lid),
            "weight": round(float(sk.get("weight", 0.0)), 2),
            "horizon_y": sanitize_finite_float(sk.get("horizon_y", 0.45), default=0.45, lo=0.05, hi=0.95, digits=3),
            "sky_band_y": [0.0, sanitize_finite_float(sk.get("sky_y1", 0.40), default=0.40, lo=0.05, hi=0.95, digits=3)],
            "ground_band_y": [sanitize_finite_float(sk.get("ground_y0", 0.58), default=0.58, lo=0.05, hi=0.95, digits=3), 1.0],
            "stuff_strips": strips,
        }


# ---------------------------------------------------------------------------
# Spontaneous Medium Resonance (4 Active Populated Channels, Zero Keywords)
# ---------------------------------------------------------------------------
class SpontaneousMediumField:
    """Computes natural medium centroids strictly from Level-1 `island_stats.frame_counts[:4]`."""

    def __init__(self, v6_ocean: Any) -> None:
        self.islands: dict[int, dict[str, Any]] = {}
        self.medium_centroids = np.zeros((len(SOURCE_MEDIA_ACTIVE), 768), dtype=np.float32)
        self.medium_totals = np.zeros(len(SOURCE_MEDIA_ACTIVE), dtype=np.float64)

        sem_oc = v6_ocean.scene_ocean.ocean.eyes.get("semantic_eye")
        if sem_oc is None:
            return

        accum = np.zeros((len(SOURCE_MEDIA_ACTIVE), 768), dtype=np.float64)
        for L in (3, 2, 1, 0):
            for lid, isl in sem_oc.layers[L].items():
                ilid = int(lid)
                if not isl.points or ilid in self.islands:
                    continue
                c = unit_f32(np.asarray(isl.center, dtype=np.float32))
                if float(np.linalg.norm(c)) < 1e-6:
                    continue
                st = v6_ocean.island_stats.get(("semantic_eye", ilid))
                fc = np.asarray(st.frame_counts[:4], dtype=np.float64) if st is not None else np.zeros(4, dtype=np.float64)
                fc = np.maximum(0.0, np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0))
                self.medium_totals += fc
                s_fc = float(fc.sum())
                p_m = (fc / s_fc) if s_fc > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                self.islands[ilid] = {
                    "lid": ilid,
                    "tier": int(L),
                    "center": c,
                    "frame_counts": fc,
                    "medium_dist": p_m,
                    "total_weight": s_fc,
                }
                if s_fc > 1e-6:
                    for m in range(len(SOURCE_MEDIA_ACTIVE)):
                        if fc[m] > 0.0:
                            w = math.log1p(fc[m]) * (float(p_m[m]) ** 1.5)
                            accum[m] += w * c.astype(np.float64)

        for m in range(len(SOURCE_MEDIA_ACTIVE)):
            self.medium_centroids[m] = unit_f32(accum[m].astype(np.float32))

    def resonate(self, query_vec: np.ndarray, *, temperature: float = 0.05) -> dict[str, Any]:
        q = unit_f32(query_vec)
        sims = (self.medium_centroids @ q).astype(np.float64)
        max_sim = float(np.max(sims)) if sims.size else 0.0
        is_neutral = max_sim <= 0.025
        if is_neutral:
            probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
            dominant = "neutral_unified"
            strength = 0.0
        else:
            ex = np.exp((sims - max_sim) / max(0.01, temperature))
            probs = ex / float(np.sum(ex))
            dom_idx = int(np.argmax(sims))
            dominant = SOURCE_MEDIA_ACTIVE[dom_idx]
            margin = max(0.0, max_sim - float(np.median(sims)))
            strength = float(np.clip(margin * 1.25, 0.0, 0.10))

        return {
            "active_media_channels": list(SOURCE_MEDIA_ACTIVE),
            "dominant_spontaneous_medium": dominant,
            "is_neutral": is_neutral,
            "modulation_strength": round(strength, 4),
            "centroid_cosines": {SOURCE_MEDIA_ACTIVE[i]: round(float(sims[i]), 4) for i in range(4)},
            "emergent_weights": {SOURCE_MEDIA_ACTIVE[i]: round(float(probs[i]), 3) for i in range(4)},
            "weights_vec": probs,
        }

    def rank_scene_islands(
        self,
        query_vec: np.ndarray,
        *,
        scene_ext: V64SceneExtensions | None = None,
        top_k: int = 6,
        confidence_k: float = 120.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Rank Level-1 islands with spontaneous medium alignment + Bayesian data-confidence score."""
        q = unit_f32(query_vec)
        res = self.resonate(q)
        w_vec = res["weights_vec"]
        alpha = float(res["modulation_strength"])

        scored: list[tuple[float, dict[str, Any]]] = []
        for ilid, info in self.islands.items():
            raw_cos = float(np.dot(q, info["center"]))
            med_align = float(np.dot(w_vec, info["medium_dist"]))
            score = raw_cos + alpha * med_align
            p7_w = scene_ext.island_illum_weight(ilid) if scene_ext is not None else 0.0
            p9_w = scene_ext.island_layout_weight(ilid) if scene_ext is not None else 0.0
            conf_p7 = p7_w / (p7_w + confidence_k) if p7_w > 0.0 else 0.0
            conf_p9 = p9_w / (p9_w + confidence_k) if p9_w > 0.0 else 0.0
            scored.append((
                score,
                {
                    "lid": ilid,
                    "tier": f"L{info['tier']}",
                    "raw_cosine": round(raw_cos, 4),
                    "medium_alignment": round(med_align, 3),
                    "combined_score": round(score, 4),
                    "medium_distribution": {
                        SOURCE_MEDIA_ACTIVE[i]: round(float(info["medium_dist"][i]), 3) for i in range(4)
                    },
                    "p7_weight": round(p7_w, 1),
                    "p7_confidence": round(conf_p7, 3),
                    "p9_weight": round(p9_w, 1),
                    "p9_confidence": round(conf_p9, 3),
                },
            ))
        scored.sort(key=lambda r: -r[0])
        res_clean = {k: v for k, v in res.items() if k != "weights_vec"}
        return res_clean, [item for _, item in scored[:top_k]]

    def build_confidence_fallback_weights(
        self,
        ranked_islands: list[dict[str, Any]],
        *,
        channel: str = "p7",
    ) -> dict[str, Any]:
        """Compute explicit Bayesian fallback weights consumed directly by Steps 03 and 06a.

        When the top spontaneous island has confidence `c < 1.0`, the remaining uncertainty
        `(1 - c)` is explicitly distributed across high-confidence fallback islands (preferring
        reality-grounded bedrock islands with strong `lived_reality` share and high channel support).
        """
        conf_key = "p7_confidence" if channel == "p7" else "p9_confidence"
        if not ranked_islands:
            return {"primary_lid": None, "primary_confidence": 0.0, "fallback_lids": [], "effective_weights": {}}

        primary = ranked_islands[0]
        p_lid = int(primary["lid"])
        c_prim = float(primary.get(conf_key, 0.0))

        # Rank fallback candidates by combined relevance * channel confidence * reality grounding boost
        fb_scored: list[tuple[float, int, float]] = []
        for isl in ranked_islands[1:]:
            c_i = float(isl.get(conf_key, 0.0))
            if c_i <= 0.0:
                continue
            real_share = float((isl.get("medium_distribution") or {}).get("lived_reality", 0.0))
            rel_s = max(0.05, float(isl.get("combined_score", 0.0)) + 0.35)
            fb_score = rel_s * c_i * (0.75 + 0.50 * real_share)
            fb_scored.append((fb_score, int(isl["lid"]), c_i))
        fb_scored.sort(key=lambda x: -x[0])

        eff_w: dict[int, float] = {}
        if c_prim > 0.0:
            eff_w[p_lid] = c_prim

        rem = max(0.0, 1.0 - c_prim)
        fb_lids: list[int] = []
        if rem > 1e-6 and fb_scored:
            top_fb = fb_scored[:3]
            denom = sum(s for s, _, _ in top_fb) + 1e-9
            for s, lid, _ in top_fb:
                eff_w[lid] = eff_w.get(lid, 0.0) + rem * (s / denom)
                fb_lids.append(lid)

        # Normalize to sum to 1.0 when non-empty
        tot = sum(eff_w.values())
        if tot > 1e-9:
            eff_w = {lid: round(w / tot, 4) for lid, w in sorted(eff_w.items(), key=lambda kv: -kv[1])}

        return {
            "channel": channel,
            "primary_lid": p_lid,
            "primary_confidence": round(c_prim, 3),
            "fallback_lids": fb_lids,
            "effective_weights": {str(k): v for k, v in eff_w.items()},
        }


# ---------------------------------------------------------------------------
# Policy-Consistent, Precision-Preserving V6.4 Seven-Eye Entity Ocean Reader
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class CompactNodeMeta:
    nid: int
    row: int
    parent_id: int
    depth: int
    tier: int
    l3_sealed: bool
    is_dream: bool
    mass: float
    heat: float
    count: int
    children: list[int]
    label_counts: dict[str, float]
    slice_idx: int = -1
    blob_start: int = 0
    blob_end: int = 0
    blob_weights: tuple[float, ...] = ()


class V64SevenEyeIndex:
    """Policy-consistent read-only query index for `v64_seven_eye_entities.{safetensors,json.gz}`."""

    def __init__(self, *, index_policy: str = "full") -> None:
        if index_policy not in VALID_INDEX_POLICIES:
            raise ValueError(f"Unsupported index_policy {index_policy!r}; expected {VALID_INDEX_POLICIES}")
        self.available: bool = False
        self.index_policy: str = index_policy
        self.from_disk_cache: bool = False
        self.cache_warnings: list[str] = []
        self.source_fingerprint: str = ""
        self.source_dtypes: dict[str, str] = {}
        self.nodes: dict[str, dict[int, CompactNodeMeta]] = {e: {} for e in SEVEN_EYE_NAMES}
        self.roots: dict[str, list[int]] = {e: [] for e in SEVEN_EYE_NAMES}
        self.centers: dict[str, np.ndarray] = {}
        self.anatomy_slices: np.ndarray = np.zeros((0, 6, 8), dtype=np.float32)
        self.anatomy_blobs: np.ndarray = np.zeros((0, 9), dtype=np.float32)
        self.overlay: dict[tuple[str, int, str], dict[int, float]] = {}
        self.spatial_pairs: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
        self._children_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        self._metallic_sorted_ref: np.ndarray = np.zeros(0, dtype=np.float32)

    @property
    def from_compact_cache(self) -> bool:
        """Backward-compatible alias for `from_disk_cache`."""
        return self.from_disk_cache

    @staticmethod
    def compute_bundle_fingerprint(bundle_dir: Path, *, index_policy: str) -> str:
        """Fingerprint covering manifest + actual binary safetensors/json.gz bodies + policy + schema."""
        h = hashlib.sha256()
        h.update(f"{_CACHE_SCHEMA}:{index_policy}".encode("utf-8"))
        for fname in ("v6_manifest.json", "v64_seven_eye_entities.safetensors", "v64_seven_eye_entities.json.gz"):
            fp = bundle_dir / fname
            if fp.is_file():
                h.update(_file_quick_digest(fp).encode("utf-8"))
        return h.hexdigest()[:24]

    @classmethod
    def load(
        cls,
        bundle_dir: Path | str,
        *,
        index_policy: str = "full",
        cache_root: Path | str | None = None,
        use_disk_cache: bool | None = None,
    ) -> "V64SevenEyeIndex":
        """Load V6.4 seven-eye index with guaranteed policy parity across raw and cached reads.

        Default `index_policy="full"` preserves 100% of nodes and exact source dtypes.
        When `index_policy="consolidated_l1_plus"`, pruning is applied identically on cold raw
        load AND on disk cache hit so retrieval semantics NEVER depend on cache presence.
        If `use_disk_cache` is omitted (`None`), disk caching is enabled automatically when
        `cache_root` is explicitly supplied and disabled otherwise.
        """
        if index_policy not in VALID_INDEX_POLICIES:
            raise ValueError(f"Unsupported index_policy {index_policy!r}; expected {VALID_INDEX_POLICIES}")

        bdir = Path(bundle_dir)
        st_path = bdir / "v64_seven_eye_entities.safetensors"
        js_path = bdir / "v64_seven_eye_entities.json.gz"
        if not (st_path.is_file() and js_path.is_file()):
            return cls(index_policy=index_policy)

        enable_cache = (cache_root is not None) if use_disk_cache is None else bool(use_disk_cache)
        fp = cls.compute_bundle_fingerprint(bdir, index_policy=index_policy)
        cache_dir = None
        warnings: list[str] = []
        if enable_cache:
            base_c = Path(cache_root) if cache_root is not None else (Path.home() / ".visualocean" / "v64_cache")
            cache_dir = base_c / f"{bdir.name}_{index_policy}_{fp}"
            c_st = cache_dir / "index_v64.safetensors"
            c_js = cache_dir / "index_v64.json.gz"
            if c_st.is_file() and c_js.is_file():
                try:
                    cached_obj = cls._load_disk_cache(c_st, c_js, expected_policy=index_policy, expected_fp=fp)
                    return cached_obj
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    warnings.append(f"cache_load_failed:{type(exc).__name__}:{exc}")

        obj = cls._load_raw_bundle(st_path, js_path, index_policy=index_policy, fingerprint=fp)
        obj.cache_warnings.extend(warnings)

        if index_policy == "consolidated_l1_plus":
            obj._apply_consolidated_pruning_inplace()

        if cache_dir is not None:
            try:
                obj._write_disk_cache(cache_dir)
            except OSError as exc:
                obj.cache_warnings.append(f"cache_write_failed:{type(exc).__name__}:{exc}")
        return obj

    @classmethod
    def _load_raw_bundle(
        cls,
        st_path: Path,
        js_path: Path,
        *,
        index_policy: str,
        fingerprint: str,
    ) -> "V64SevenEyeIndex":
        tensors = st_load_file(str(st_path))
        with gzip.open(js_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("schema") != "visualocean_v64_seven_eye_entities_v1":
            raise ValueError(f"Unsupported V6.4 entity schema: {payload.get('schema')!r}")

        obj = cls(index_policy=index_policy)
        obj.source_fingerprint = fingerprint
        obj.anatomy_slices = tensors["comp.anatomy_slices"].astype(np.float32)
        obj.anatomy_blobs = tensors["comp.anatomy_blobs"].astype(np.float32)

        for eye in SEVEN_EYE_NAMES:
            em = payload["eyes"][eye]
            obj.roots[eye] = [int(x) for x in em["root_ids"]]
            raw_t = tensors[f"eye.{eye}.centers"]
            obj.source_dtypes[eye] = str(raw_t.dtype)
            obj.centers[eye] = np.ascontiguousarray(raw_t, dtype=np.float32)
            nmap = obj.nodes[eye]
            for i, row in enumerate(em["rows"]):
                (
                    nid, pid, depth, tier, l3s, isd, _dh, _vare, mass, heat, cnt,
                    _fm, _lm, _am, ch, lc, s_idx, _aw, b0, b1, bw, _bc, _lpid,
                ) = row
                nmap[int(nid)] = CompactNodeMeta(
                    nid=int(nid),
                    row=i,
                    parent_id=int(pid),
                    depth=int(depth),
                    tier=int(tier),
                    l3_sealed=bool(l3s),
                    is_dream=bool(isd),
                    mass=float(mass),
                    heat=float(heat),
                    count=int(cnt),
                    children=[int(x) for x in ch],
                    label_counts={str(k): float(v) for k, v in lc.items()} if lc else {},
                    slice_idx=int(s_idx),
                    blob_start=int(b0),
                    blob_end=int(b1),
                    blob_weights=tuple(float(x) for x in (bw or ())),
                )

        ov_m = payload["overlay"]
        for ea_i, na, eb_i, pairs_l in ov_m["rows"]:
            obj.overlay[(SEVEN_EYE_NAMES[int(ea_i)], int(na), SEVEN_EYE_NAMES[int(eb_i)])] = {
                int(nb): float(wv) for nb, wv in pairs_l
            }

        sp_m = payload["spatial"]
        sp_d = tensors["sp.delta_xyz"].astype(np.float32)
        sp_m2 = tensors["sp.m2_xyz"].astype(np.float32)
        sp_s = tensors["sp.scale_xyz"].astype(np.float32)
        sp_wc = tensors["sp.wc"].astype(np.float32)
        for na, nb, rk, s0, s1 in sp_m["keys"]:
            rk_i = int(rk)
            cframe = COORD_FRAME_BY_KIND.get(rk_i, "unknown")
            peaks: list[dict[str, Any]] = []
            for idx in range(int(s0), int(s1)):
                cnt_i = max(1, int(round(float(sp_wc[idx, 1]))))
                d_xyz = sp_d[idx]
                std_xyz = np.sqrt(np.maximum(sp_m2[idx] / max(1, cnt_i - 1), 1e-4))
                peaks.append({
                    "delta_xyz": [float(x) for x in d_xyz],
                    "std_xyz": [float(x) for x in std_xyz],
                    "scale_xyz": [float(x) for x in sp_s[idx]],
                    "directions": _directions_from_delta(d_xyz),
                    "coord_frame": cframe,
                    "rel_kind": rk_i,
                    "weight": float(sp_wc[idx, 0]),
                    "count": cnt_i,
                })
            peaks.sort(key=lambda p: -p["weight"])
            obj.spatial_pairs[(int(na), int(nb), rk_i)] = peaks

        obj._build_metallic_ref()
        obj.available = True
        return obj

    def _apply_consolidated_pruning_inplace(self) -> None:
        """Apply explicit `consolidated_l1_plus` pruning in-place so raw & cached views are 100% identical."""
        keep_ids: dict[str, set[int]] = {}
        for eye in SEVEN_EYE_NAMES:
            nmap = self.nodes[eye]
            kept = {
                nid for nid, m in nmap.items()
                if (m.tier >= 1) or m.l3_sealed or (m.depth == 0) or (m.count >= 2)
            }
            for nid in list(kept):
                cur = nmap[nid].parent_id
                while cur != 0 and cur in nmap and cur not in kept:
                    kept.add(cur)
                    cur = nmap[cur].parent_id
            keep_ids[eye] = kept

        for eye in SEVEN_EYE_NAMES:
            nmap = self.nodes[eye]
            kept = keep_ids[eye]
            ordered = sorted(kept)
            rows_idx = [nmap[nid].row for nid in ordered]
            self.centers[eye] = np.ascontiguousarray(self.centers[eye][rows_idx], dtype=np.float32)
            new_map: dict[int, CompactNodeMeta] = {}
            for new_r, nid in enumerate(ordered):
                m = nmap[nid]
                m.row = new_r
                m.children = [c for c in m.children if c in kept]
                new_map[nid] = m
            self.nodes[eye] = new_map
            self.roots[eye] = [r for r in self.roots[eye] if r in kept]

        new_ov: dict[tuple[str, int, str], dict[int, float]] = {}
        for (ea, na, eb), mp in self.overlay.items():
            if na not in keep_ids[ea]:
                continue
            kb = keep_ids[eb]
            filt = {nb: w for nb, w in mp.items() if nb in kb}
            if filt:
                new_ov[(ea, na, eb)] = filt
        self.overlay = new_ov

        sem_keep = keep_ids["semantic_eye"]
        self.spatial_pairs = {
            k: pks for k, pks in self.spatial_pairs.items()
            if k[0] in sem_keep and k[1] in sem_keep
        }
        self._children_cache.clear()
        self._build_metallic_ref()

    def _write_disk_cache(self, cache_dir: Path) -> None:
        """Persist a precision-preserving, zero-truncation pickle-free cache matching source dtypes."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, np.ndarray] = {}
        eyes_json: dict[str, Any] = {}

        for eye in SEVEN_EYE_NAMES:
            nmap = self.nodes[eye]
            ordered = sorted(nmap.keys(), key=lambda nid: nmap[nid].row)
            # Preserve exact source dtype (float32 stays float32, float16 stays float16!)
            src_dt = np.dtype(self.source_dtypes.get(eye, "float32"))
            tensors[f"eye.{eye}.centers"] = np.ascontiguousarray(self.centers[eye], dtype=src_dt)
            rows_j = []
            for nid in ordered:
                m = nmap[nid]
                rows_j.append([
                    m.nid, m.parent_id, m.depth, m.tier, int(m.l3_sealed), int(m.is_dream),
                    m.mass, m.heat, m.count, m.children, m.label_counts,
                    m.slice_idx, m.blob_start, m.blob_end, list(m.blob_weights),
                ])
            eyes_json[eye] = {
                "roots": list(self.roots[eye]),
                "source_dtype": str(src_dt),
                "rows": rows_j,
            }

        tensors["comp.anatomy_slices"] = np.ascontiguousarray(self.anatomy_slices, dtype=np.float32)
        tensors["comp.anatomy_blobs"] = np.ascontiguousarray(self.anatomy_blobs, dtype=np.float32)

        eye_to_i = {e: i for i, e in enumerate(SEVEN_EYE_NAMES)}
        ov_rows = [
            [eye_to_i[ea], na, eye_to_i[eb], [[nb, w] for nb, w in mp.items()]]
            for (ea, na, eb), mp in self.overlay.items()
        ]
        # Store ALL spatial peaks without truncation!
        sp_rows = [[na, nb, rk, pks] for (na, nb, rk), pks in self.spatial_pairs.items()]

        st_tmp = cache_dir / "index_v64.safetensors.tmp"
        js_tmp = cache_dir / "index_v64.json.gz.tmp"
        st_save_file(tensors, str(st_tmp))
        payload_bytes = json.dumps(
            {
                "schema": _CACHE_SCHEMA,
                "index_policy": self.index_policy,
                "source_fingerprint": self.source_fingerprint,
                "eyes": eyes_json,
                "overlay": ov_rows,
                "spatial": sp_rows,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        js_tmp.write_bytes(gzip.compress(payload_bytes, compresslevel=1))
        del payload_bytes
        st_tmp.replace(cache_dir / "index_v64.safetensors")
        js_tmp.replace(cache_dir / "index_v64.json.gz")

    @classmethod
    def _load_disk_cache(
        cls,
        st_path: Path,
        js_path: Path,
        *,
        expected_policy: str,
        expected_fp: str,
    ) -> "V64SevenEyeIndex":
        tensors = st_load_file(str(st_path))
        payload = json.loads(gzip.decompress(js_path.read_bytes()).decode("utf-8"))
        if payload.get("schema") != _CACHE_SCHEMA:
            raise ValueError(f"Cache schema mismatch: {payload.get('schema')!r}")
        if payload.get("index_policy") != expected_policy:
            raise ValueError(f"Cache policy mismatch: {payload.get('index_policy')!r} != {expected_policy!r}")
        if payload.get("source_fingerprint") != expected_fp:
            raise ValueError("Cache source fingerprint mismatch")

        obj = cls(index_policy=expected_policy)
        obj.from_disk_cache = True
        obj.source_fingerprint = expected_fp
        obj.anatomy_slices = tensors["comp.anatomy_slices"].astype(np.float32)
        obj.anatomy_blobs = tensors["comp.anatomy_blobs"].astype(np.float32)

        for eye in SEVEN_EYE_NAMES:
            em = payload["eyes"][eye]
            obj.roots[eye] = [int(x) for x in em["roots"]]
            raw_t = tensors[f"eye.{eye}.centers"]
            obj.source_dtypes[eye] = str(em.get("source_dtype", raw_t.dtype))
            obj.centers[eye] = np.ascontiguousarray(raw_t, dtype=np.float32)
            nmap = obj.nodes[eye]
            for i, row in enumerate(em["rows"]):
                nid, pid, depth, tier, l3s, isd, mass, heat, cnt, ch, lc, s_idx, b0, b1, bw = row
                nmap[int(nid)] = CompactNodeMeta(
                    nid=int(nid),
                    row=i,
                    parent_id=int(pid),
                    depth=int(depth),
                    tier=int(tier),
                    l3_sealed=bool(l3s),
                    is_dream=bool(isd),
                    mass=float(mass),
                    heat=float(heat),
                    count=int(cnt),
                    children=[int(x) for x in ch],
                    label_counts={str(k): float(v) for k, v in lc.items()} if lc else {},
                    slice_idx=int(s_idx),
                    blob_start=int(b0),
                    blob_end=int(b1),
                    blob_weights=tuple(float(x) for x in (bw or ())),
                )

        for ea_i, na, eb_i, pairs_l in payload["overlay"]:
            obj.overlay[(SEVEN_EYE_NAMES[int(ea_i)], int(na), SEVEN_EYE_NAMES[int(eb_i)])] = {
                int(nb): float(w) for nb, w in pairs_l
            }
        for na, nb, rk, pks in payload["spatial"]:
            obj.spatial_pairs[(int(na), int(nb), int(rk))] = pks

        obj._build_metallic_ref()
        obj.available = True
        return obj

    def _build_metallic_ref(self) -> None:
        mat_nodes = self.nodes["material"]
        if not mat_nodes:
            return
        rows = [m.row for m in mat_nodes.values() if m.tier >= 2]
        if not rows:
            rows = [m.row for m in mat_nodes.values()]
        vals = self.centers["material"][rows, 1]
        self._metallic_sorted_ref = np.sort(vals.astype(np.float32))

    def _get_children_matrix(self, eye: str, parent_id: int) -> tuple[np.ndarray, np.ndarray]:
        key = (eye, parent_id)
        cached = self._children_cache.get(key)
        if cached is not None:
            return cached
        nmap = self.nodes[eye]
        cids = self.roots[eye] if parent_id == 0 else (nmap[parent_id].children if parent_id in nmap else [])
        valid = [c for c in cids if c in nmap]
        if not valid:
            out = (np.zeros(0, dtype=np.int64), np.zeros((0, self.centers[eye].shape[1]), dtype=np.float32))
        else:
            rows = [nmap[c].row for c in valid]
            out = (np.asarray(valid, dtype=np.int64), self.centers[eye][rows])
        self._children_cache[key] = out
        return out

    def node_center(self, eye: str, nid: int) -> np.ndarray:
        return self.centers[eye][self.nodes[eye][nid].row]

    def honest_label_info(self, nid: int) -> tuple[str, str | None, float]:
        """Never filter by weak label; expose honest label dominance and mark low-dominance nodes `emergent`."""
        m = self.nodes["semantic_eye"][nid]
        if not m.label_counts:
            return ("emergent", None, 0.0)
        top_lbl, top_w = max(m.label_counts.items(), key=lambda kv: kv[1])
        clean_lbl = sanitize_label(top_lbl, max_len=36, fallback="emergent")
        dominance = float(top_w / max(float(m.count), float(sum(m.label_counts.values())), 1.0))
        if dominance < 0.25:
            return ("emergent", clean_lbl, round(dominance, 3))
        return (clean_lbl, clean_lbl, round(dominance, 3))

    def query_semantic_beam(self, vec: np.ndarray, *, top_k_roots: int = 12) -> list[dict[str, Any]]:
        """Wide beam tree traversal in `semantic_eye` with ZERO weak-label blacklist interception."""
        if not self.available:
            return []
        v = unit_f32(vec)
        r_nids, r_mat = self._get_children_matrix("semantic_eye", 0)
        if r_nids.size == 0:
            return []

        r_scores = r_mat @ v
        order = np.argsort(-r_scores)[: min(top_k_roots, r_nids.size)]
        thrs = _EYE_THRESHOLDS["semantic_eye"]
        sem_nodes = self.nodes["semantic_eye"]

        results: list[dict[str, Any]] = []
        for idx in order:
            cur_id = int(r_nids[int(idx)])
            cur_score = float(r_scores[int(idx)])
            path = [cur_id]
            scores = [round(cur_score, 4)]

            while sem_nodes[cur_id].children:
                next_d = sem_nodes[cur_id].depth + 1
                c_nids, c_mat = self._get_children_matrix("semantic_eye", cur_id)
                if c_nids.size == 0:
                    break
                c_scores = c_mat @ v
                bi = int(np.argmax(c_scores))
                c_val = float(c_scores[bi])
                thr = thrs[min(next_d, len(thrs) - 1)]
                if c_val >= thr or c_val > cur_score:
                    cur_id = int(c_nids[bi])
                    cur_score = c_val
                    path.append(cur_id)
                    scores.append(round(cur_score, 4))
                else:
                    break

            leaf = sem_nodes[cur_id]
            disp_lbl, weak_lbl, dom = self.honest_label_info(cur_id)
            space_niche = self.recall_space_niche(path)
            results.append({
                "leaf_id": cur_id,
                "path": path,
                "scores": scores,
                "leaf_score": round(cur_score, 4),
                "depth": leaf.depth,
                "tier": f"L{leaf.tier}",
                "tier_int": leaf.tier,
                "count": leaf.count,
                "mass": round(leaf.mass, 2),
                "l3_sealed": leaf.l3_sealed,
                "display_label": disp_lbl,
                "raw_weak_label": weak_lbl,
                "label_dominance": dom,
                "physical_space": space_niche,
            })

        results.sort(key=lambda r: -r["leaf_score"])
        return results

    def recall_overlay(self, src_eye: str, src_path: list[int], dst_eye: str, *, top_k: int = 4) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        dst_nodes = self.nodes[dst_eye]
        for hop, nid in enumerate(reversed(src_path)):
            decay = 0.65 ** hop
            mp = self.overlay.get((src_eye, int(nid), dst_eye))
            if not mp:
                continue
            tot = sum(mp.values()) + 1e-6
            for dst_nid, w in mp.items():
                if dst_nid in dst_nodes:
                    scores[dst_nid] = scores.get(dst_nid, 0.0) + decay * (w / tot)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return ranked[:top_k]

    def recall_subject_form(self, sem_path: list[int]) -> dict[str, Any]:
        """Recall macro DINOv2 form node(s) from the `subject` eye for Step 05."""
        rel = self.recall_overlay("semantic_eye", sem_path, "subject", top_k=2)
        if not rel:
            return {"subject_node_id": None, "tier": None, "depth": None, "count": 0, "overlay_weight": 0.0}
        snid, sw = rel[0]
        m = self.nodes["subject"][snid]
        return {
            "subject_node_id": int(snid),
            "tier": f"L{m.tier}",
            "depth": int(m.depth),
            "count": int(m.count),
            "mass": round(float(m.mass), 2),
            "overlay_weight": round(float(sw), 3),
        }

    def recall_space_niche(self, sem_path: list[int]) -> dict[str, Any]:
        rel = self.recall_overlay("semantic_eye", sem_path, "space", top_k=2)
        if not rel:
            return {
                "pos_approx_xyz": [0.0, 0.0, 3.0],
                "size_approx_whd": [1.0, 1.0, 1.0],
                "ground_y_norm": 0.75,
                "is_sky_prob": 0.0,
                "is_ground_prob": 0.0,
                "physical_role": "independent_object",
            }
        c = self.node_center("space", rel[0][0])
        is_sky = float(np.clip(c[8], 0.0, 1.0))
        is_gnd = float(np.clip(c[9], 0.0, 1.0))
        if is_sky >= 0.5:
            phys_role = "sky_shell"
        elif is_gnd >= 0.5:
            phys_role = "ground_shell"
        else:
            phys_role = "independent_object"
        return {
            "space_node_id": int(rel[0][0]),
            "pos_approx_xyz": [
                round(float(c[0] * 8.0), 2),
                round(float(c[1] * 4.0), 2),
                round(math.expm1(max(0.0, float(c[2] * 3.0))), 2),
            ],
            "size_approx_whd": [
                round(math.expm1(max(0.0, float(c[3]))), 2),
                round(math.expm1(max(0.0, float(c[4]))), 2),
                round(math.expm1(max(0.0, float(c[5]))), 2),
            ],
            "ground_y_norm": round(float(np.clip(c[6], 0.0, 1.0)), 3),
            "is_sky_prob": round(is_sky, 2),
            "is_ground_prob": round(is_gnd, 2),
            "physical_role": phys_role,
        }

    def recall_comp_geometry(self, sem_path: list[int]) -> dict[str, Any]:
        """Pure geometric silhouette & internal sub-blob layout (NO color hue — color belongs strictly to Step 6B)."""
        rel = self.recall_overlay("semantic_eye", sem_path, "comp", top_k=4)
        if not rel:
            return {"aspect_wh": 1.0, "canvas_area_share": 0.10, "has_sam2_anatomy": False, "vertical_6slices": [], "sub_blobs": []}

        chosen_nid = rel[0][0]
        for nid, _ in rel:
            if self.nodes["comp"][nid].slice_idx >= 0:
                chosen_nid = nid
                break

        m = self.nodes["comp"][chosen_nid]
        c = self.node_center("comp", chosen_nid)
        out: dict[str, Any] = {
            "comp_node_id": int(chosen_nid),
            "aspect_wh": round(math.exp(float(np.clip(c[4] * 2.0, -2.5, 2.5))), 2),
            "canvas_area_share": round(float(np.clip(c[5] ** 2, 0.0, 1.0)), 3),
            "has_sam2_anatomy": bool(m.slice_idx >= 0 and m.slice_idx < self.anatomy_slices.shape[0]),
            "vertical_6slices": [],
            "sub_blobs": [],
        }
        if out["has_sam2_anatomy"]:
            sl = self.anatomy_slices[m.slice_idx]
            for zi, zname in enumerate(_SLICE_ZONES):
                row = sl[zi]
                out["vertical_6slices"].append({
                    "zone": zname,
                    "width_ratio": round(float(np.clip(row[2], 0.0, 1.0)), 3),
                    "fill_ratio": round(float(np.clip(row[3], 0.0, 1.0)), 3),
                    "rel_luma_profile": round(float(np.clip(row[4] / 100.0 if row[4] > 1.5 else row[4], 0.0, 1.0)), 3),
                })
        if m.blob_end > m.blob_start and m.blob_end <= self.anatomy_blobs.shape[0]:
            bws = m.blob_weights if len(m.blob_weights) == (m.blob_end - m.blob_start) else tuple(1.0 for _ in range(m.blob_end - m.blob_start))
            ranked_b = sorted(zip(bws, range(m.blob_start, m.blob_end)), key=lambda x: -x[0])[:4]
            for _bw, bi in ranked_b:
                f = self.anatomy_blobs[bi]
                out["sub_blobs"].append({
                    "uv_center": [round(float(np.clip(f[0], 0.0, 1.0)), 2), round(float(np.clip(f[1], 0.0, 1.0)), 2)],
                    "uv_span": [round(float(np.clip(f[2], 0.0, 1.0)), 2), round(float(np.clip(f[3], 0.0, 1.0)), 2)],
                    "rel_luma_contrast": round(float(np.clip(f[4], -1.0, 1.0)), 2),
                    "area_ratio": round(float(np.clip(f[8], 0.0, 1.0)), 3),
                })
        return out

    def calibrate_metallic(self, raw_metallic: float) -> float:
        ref = self._metallic_sorted_ref
        if ref.size == 0:
            return round(float(np.clip(raw_metallic, 0.0, 1.0)), 3)
        pct = float(np.searchsorted(ref, float(raw_metallic)) / ref.size)
        return round(float(np.clip((pct ** 2.2) * 0.92, 0.02, 0.95)), 3)

    def recall_material_pbr(self, sem_path: list[int]) -> dict[str, Any]:
        rel = self.recall_overlay("semantic_eye", sem_path, "material", top_k=2)
        if not rel:
            return {"roughness": 0.55, "metallic_raw": 0.25, "metallic_calibrated": 0.15, "emissive": 0.01, "translucent": 0.05}
        c = self.node_center("material", rel[0][0])
        raw_m = float(np.clip(c[1], 0.0, 1.0))
        return {
            "material_node_id": int(rel[0][0]),
            "roughness": round(float(np.clip(c[0], 0.0, 1.0)), 3),
            "metallic_raw": round(raw_m, 3),
            "metallic_calibrated": self.calibrate_metallic(raw_m),
            "emissive": round(float(np.clip(c[2], 0.0, 1.0)), 3),
            "translucent": round(float(np.clip(c[3], 0.0, 1.0)), 3),
        }

    def recall_entropy_density(self, sem_path: list[int], *, top_k: int = 3) -> list[dict[str, Any]]:
        rel = self.recall_overlay("semantic_eye", sem_path, "entropy", top_k=top_k)
        out: list[dict[str, Any]] = []
        for nid, w in rel:
            c = self.node_center("entropy", nid)
            es = float(max(0.0, c[0] / 4.0))
            gr = float(max(0.0, c[1] / 6.0))
            density = "high" if es >= 0.09 else ("medium" if es >= 0.055 else "clean_broad_planes")
            out.append({
                "entropy_node_id": int(nid),
                "weight": round(float(w), 3),
                "edge_sharpness": round(es, 4),
                "fine_grain_rms": round(gr, 4),
                "detail_density": density,
            })
        return out or [{"entropy_node_id": -1, "weight": 0.0, "edge_sharpness": 0.06, "fine_grain_rms": 0.025, "detail_density": "medium"}]

    def recall_p6_attached_parts(self, sem_path: list[int], *, max_parts: int = 4) -> list[dict[str, Any]]:
        """Query `kind=1` physical child parts directly on `sem_path` (Step 5 ONLY; excludes sky/ground shells)."""
        parts: list[tuple[float, int, str]] = []
        path_set = set(int(x) for x in sem_path)
        for (na, nb, rk), pks in self.spatial_pairs.items():
            if rk != 1 or na not in path_set or nb not in self.nodes["semantic_eye"]:
                continue
            sp = self.recall_space_niche([nb])
            if sp["physical_role"] != "independent_object":
                continue
            disp, _, _ = self.honest_label_info(nb)
            tw = sum(float(pk["weight"]) for pk in pks)
            parts.append((tw, nb, disp))
        parts.sort(key=lambda x: -x[0])
        seen: set[int] = set()
        out: list[dict[str, Any]] = []
        for tw, nb, disp in parts:
            if nb in seen:
                continue
            seen.add(nb)
            out.append({"part_node_id": nb, "label": disp, "weight": round(tw, 2)})
            if len(out) >= max_parts:
                break
        return out

    def recall_color_branches(self, sem_path: list[int], *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return lighting-invariant CIELAB intrinsic color branches from the character's `color` ocean."""
        rel = self.recall_overlay("semantic_eye", sem_path, "color", top_k=top_k)
        swatches: list[dict[str, Any]] = []
        seen_hex: set[str] = set()
        for cnid, w in rel:
            c = self.node_center("color", cnid)
            lab = [round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1)]
            hx = lab_to_hex(lab)
            if hx in seen_hex:
                continue
            seen_hex.add(hx)
            swatches.append({
                "color_node_id": int(cnid),
                "hex": hx,
                "lab": lab,
                "weight": round(float(w), 3),
                "source": "direct_overlay",
            })
        if swatches:
            primary_cid = swatches[0]["color_node_id"]
            par_id = self.nodes["color"][primary_cid].parent_id
            if par_id != 0 and par_id in self.nodes["color"]:
                sibs = [
                    cid for cid in self.nodes["color"][par_id].children
                    if cid != primary_cid and cid in self.nodes["color"] and self.nodes["color"][cid].tier >= 2
                ]
                sibs.sort(key=lambda cid: -self.nodes["color"][cid].mass)
                for cid in sibs[:3]:
                    c = self.node_center("color", cid)
                    lab = [round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1)]
                    hx = lab_to_hex(lab)
                    if hx in seen_hex:
                        continue
                    seen_hex.add(hx)
                    swatches.append({
                        "color_node_id": int(cid),
                        "hex": hx,
                        "lab": lab,
                        "weight": 0.05,
                        "source": "color_ocean_sibling",
                    })
        return swatches

    def query_spatial_relation(
        self,
        path_a: list[int],
        path_b: list[int],
        *,
        rel_kinds: tuple[int, ...] = (2, 0),
    ) -> dict[str, Any]:
        """Exact-first, ascending-hop ancestor lookup in `HierarchicalSpatialTopology`.

        Default `rel_kinds=(2, 0)` strictly excludes `kind=1` (physical parent-part attachment,
        reserved for Step 5). Searches by total `hops = i_a + i_b` ascending FIRST so an exact
        match in any allowed kind always beats a distant ancestor match.
        """
        rev_a = list(reversed(path_a))
        rev_b = list(reversed(path_b))
        if not rev_a or not rev_b:
            return {"found": False, "rel_kind": None, "coord_frame": None, "peaks": []}

        max_hops = (len(rev_a) - 1) + (len(rev_b) - 1)
        for target_hops in range(max_hops + 1):
            for i_a in range(min(len(rev_a), target_hops + 1)):
                i_b = target_hops - i_a
                if i_b < 0 or i_b >= len(rev_b):
                    continue
                na = int(rev_a[i_a])
                nb = int(rev_b[i_b])
                for rk in rel_kinds:
                    rk_i = int(rk)
                    pks = self.spatial_pairs.get((na, nb, rk_i))
                    if pks:
                        cframe = COORD_FRAME_BY_KIND.get(rk_i, "unknown")
                        norm_pks = []
                        for pk in pks[:4]:
                            pk_c = dict(pk)
                            pk_c.setdefault("coord_frame", cframe)
                            pk_c.setdefault("rel_kind", rk_i)
                            norm_pks.append(pk_c)
                        return {
                            "found": True,
                            "rel_kind": rk_i,
                            "coord_frame": cframe,
                            "matched_pair": [na, nb],
                            "inherited_hops": target_hops,
                            "peaks": norm_pks,
                        }
        return {"found": False, "rel_kind": None, "coord_frame": None, "peaks": []}
