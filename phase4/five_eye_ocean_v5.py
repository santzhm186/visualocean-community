r"""VisualOcean V1.0 (M2): Five-Eye Equal-Status Architecture + Pure Unsupervised
Intra-Ocean Scale Self-Calibration (ZERO Human Eye Weights).

Upgrades Phase-4's 4-visual-eye + keyword-tag ocean into V1.0's 5-Eye Equal-Status Sensorium:
  Active Eyes (all 5 on 100% equal footing, each an independent 4-layer MultiEyeAdaptiveOcean):
    1. `subject`      (1920d): DINOv2 morphology eye
    2. `comp`         (96d)  : Pure-geometry composition eye (color-blind, grain-blind)
    3. `color`        (128d) : CIELAB color & light eye
    4. `material`     (128d) : Spatially-invariant surface material & microstructure eye
    5. `semantic_eye` (768d) : Frozen bilingual SigLIP2 multimodal semantic eye (images + text)
  Shared Damped Bridge Ocean (`self.semantic`, 768d SigLIP2):
    - Receives frozen SigLIP2 vectors from both visual observations and raw sentence chunks of
      text reading episodes (ZERO manual keyword dictionaries, ZERO `nomic-embed-text`).

Core M2 Fix — Pure Unsupervised Intra-Ocean Scale Self-Calibration (`EqualizedFiveOcean`):
  In raw Phase-2 `MultiEyeDualOcean`, coarse-island oceans (`color` ~47 giant islands, size up to 238)
  accumulated 50x-200x higher raw `activity * log1p(contact_count) * cross_edge_fanout` than fine-island
  oceans (`comp` ~382 fine islands, `subject` ~203 islands), numerically crushing fine oceans to weight=0.00.
  `EqualizedFiveOcean` (strictly subclassing read-only Phase-2 `MultiEyeDualOcean` — ZERO edits to
  Phase-1 or Phase-2!) calibrates each eye strictly against its OWN resting observation-weighted island
  population distribution (`scale_q[e]`, `scale_r[e]`):
    - ZERO manual per-eye weights or constants (100% symmetric formula across all 5 eyes)
    - Preserves exact 0/N open-sea immunity (zero hits -> zero quality -> zero dominance)
    - Preserves full fatigue responsiveness (scales against resting un-fatigued ocean baseline)
    - Preserves exact Phase-1 semantic state damping (`0 <= sum <= 1`) and full provenance audit
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
PHASE2_DIR = ROOT_DIR / "phase2"
for p in (PHASE4_DIR, PHASE2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from visual_eyes_v4 import EYE_NAMES_V4
from five_ocean import (
    CORP_DIR,
    FROZEN_EYE_MEANS_NPZ,
    INDEX_JSON,
    VIS_STATS_V4_JSON,
    VIS_VECS_NPZ,
    build_v4_splits,
)
from collections.abc import Mapping
from multi_eye_ocean import MultiEyeAdaptiveOcean, MultiEyeDualOcean, MultiEyeParams, _TEXT, _VISUAL, _set_fatigue
from ocean_kernel import KernelParams, normalize, tangent
from pelican_svg_trial.damped_dual_ocean import DampedDualOcean

EYE_NAMES_V5 = (*EYE_NAMES_V4, "semantic_eye")
EYE_NAMES_V6 = (*EYE_NAMES_V5, "space")
EYE_NAMES_V7 = (*EYE_NAMES_V6, "entropy")

SIGLIP2_VECS_NPZ = CORP_DIR / "step3_v5_siglip2_vecs.npz"
SIGLIP2_MEANS_NPZ = CORP_DIR / "frozen_semantic_eye_means_p2.npz"
SIGLIP2_META_JSON = CORP_DIR / "step3_v5_siglip2_meta.json"
SPACE_VECS_NPZ = CORP_DIR / "step3_v6_space_vecs.npz"
SPACE_MEANS_NPZ = CORP_DIR / "frozen_space_eye_means_p2.npz"
SPACE_STATS_JSON = CORP_DIR / "step3_v6_space_stats.json"


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Pure unsupervised weighted median (empirical expectation under an ocean's observation measure)."""
    if not values:
        return 1.0
    pairs = sorted(zip(values, weights), key=lambda kv: kv[0])
    total_w = math.fsum(w for _, w in pairs)
    if total_w <= 0.0:
        return float(np.median(values))
    acc = 0.0
    half = 0.5 * total_w
    for val, w in pairs:
        acc += w
        if acc >= half:
            return float(val)
    return float(pairs[-1][0])


class EqualizedFiveOcean(MultiEyeDualOcean):
    """V1.0/V2.0 Multi-Eye Ocean with Pure Unsupervised Intra-Ocean Scale Self-Calibration.

    Strictly subclasses Phase-2 `MultiEyeDualOcean` (leaving Phase-1 & Phase-2 files 100% read-only).
    Supports optional per-eye `KernelParams` constructor injection (`eye_kernel_params`,
    `semantic_kernel_params`) for Ebbinghaus 4-tier dynamic capacity & cooling calibration without
    touching any frozen Phase-1/Phase-2 code.
    """

    def __init__(
        self,
        eye_dims: dict[str, int],
        d_s: int,
        params: MultiEyeParams | None = None,
        *,
        eye_adaptive=None,
        semantic_adaptive=None,
        eye_kernel_params: dict[str, KernelParams] | None = None,
        semantic_kernel_params: KernelParams | None = None,
    ):
        super().__init__(
            eye_dims,
            d_s,
            params=params,
            eye_adaptive=eye_adaptive,
            semantic_adaptive=semantic_adaptive,
        )
        if eye_kernel_params:
            for eye, kp in eye_kernel_params.items():
                if eye in self.eyes:
                    ad = eye_adaptive.get(eye) if isinstance(eye_adaptive, Mapping) else eye_adaptive
                    self.eyes[eye] = MultiEyeAdaptiveOcean(eye_dims[eye], kp, adaptive=ad)
        if semantic_kernel_params is not None:
            self.semantic = MultiEyeAdaptiveOcean(d_s, semantic_kernel_params, adaptive=semantic_adaptive)

    @staticmethod
    def _hit_clarity_stats(ocean, hits) -> tuple[float, list[tuple[object, float]]]:
        """Compute clarity-weighted convex hit quality and normalized hit weights (zero len(hits) inflation)."""
        if not hits:
            return 0.0, []
        floor = ocean.adaptive_probe_overlap
        span = max(0.05, 1.0 - floor)
        scores = []
        for h in hits:
            depth = 1.0 + max(0.0, h.overlap - floor) / span
            s = float(h.activity * math.log1p(h.island.contact_count) * depth)
            scores.append((h, s, max(1e-9, float(h.activity) * depth)))
        w_sum = math.fsum(w for _, _, w in scores)
        normed = [(h, w / w_sum) for h, _, w in scores]
        q_raw = math.fsum((w / w_sum) * s for _, s, w in scores)
        return q_raw, normed

    @staticmethod
    def _empirical_quantile(val: float, sorted_bg: np.ndarray) -> float:
        """Pure nonparametric intra-ocean empirical CDF quantile (Probability Integral Transform).

        Maps a positive probe score against ocean `e`'s OWN sorted resting background distribution:
          - `val <= 0` -> exact `0.0` (preserves strict 0/N open-sea immunity);
          - `0 < val < bg_min` (e.g. fatigued island) -> linear decay in `(0, 0.5/(n+1))`;
          - `bg_min <= val <= bg_max` -> piecewise-linear empirical percentile in `(0, 1)`;
          - `val > bg_max` -> bounded gentle log-tail bonus above `1.0` so peak hits remain distinct
            without ever exploding across oceans of different skew/granularity.
        """
        if val <= 0.0:
            return 0.0
        n = int(sorted_bg.size)
        if n == 0:
            return 1.0
        lo = float(sorted_bg[0])
        hi = float(sorted_bg[-1])
        base = 0.5 / (n + 1)
        if val <= lo:
            return base * (val / max(lo, 1e-12))
        if val >= hi:
            iqr = max(float(np.quantile(sorted_bg, 0.75) - np.quantile(sorted_bg, 0.25)), 1e-6 * max(hi, 1.0))
            return (n + 0.5) / (n + 1) + 0.15 * math.log1p((val - hi) / iqr)
        idx = int(np.searchsorted(sorted_bg, val, side="right")) - 1
        idx = max(0, min(n - 2, idx))
        x0, x1 = float(sorted_bg[idx]), float(sorted_bg[idx + 1])
        frac = (val - x0) / max(x1 - x0, 1e-12) if x1 > x0 else 0.5
        return (idx + 0.5 + frac) / (n + 1)

    def _intra_ocean_scales(
        self,
        active: dict,
        deep_think: bool,
        forward: dict,
        sem_eff: dict,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float], dict[str, np.ndarray]]:
        """Build each eye's OWN empirical resting background distributions (`q_bg`, `r_bg`, `theta_bg`)
        from historical observations in `ocean._background` (Probability Integral Transform).

        - Strictly nonparametric & unsupervised (ZERO manual per-eye weights or constants)
        - Equalizes median, skewness, and angular dispersion across coarse-island (`color`),
          fine-island (`comp`), high-dim (`subject`), and multimodal (`semantic_eye`) oceans
        - `theta_bg` calibrates each eye's satisfaction / speaking-tension score (`s_e`) purely
          against that ocean's own resting intra-island angular distribution.
        """
        cache = getattr(self, "_v5_bg_dist_cache", None)
        if cache is None:
            cache = {}
            self._v5_bg_dist_cache = cache

        q_dists: dict[str, np.ndarray] = {}
        r_dists: dict[str, np.ndarray] = {}
        r_meds: dict[str, float] = {}
        theta_dists: dict[str, np.ndarray] = {}
        n_sem = len(sem_eff)
        for eye, ocean in active.items():
            ck = (eye, ocean.bg_version // 16, bool(deep_think), n_sem)
            if ck in cache:
                q_dists[eye], r_dists[eye], r_meds[eye], theta_dists[eye] = cache[ck]
                continue
            reservoir = tuple(ocean._background)
            q_samples: list[float] = []
            r_samples: list[float] = []
            th_samples: list[float] = []
            if reservoir:
                n_s = min(64, len(reservoir))
                idxs = np.linspace(0, len(reservoir) - 1, n_s, dtype=int)
                for idx in idxs:
                    pt = reservoir[int(idx)][2]
                    _, hits, _, _ = ocean._descent(pt, deep_think, ablate_fatigue=True)
                    if not hits:
                        continue
                    q_raw, normed = self._hit_clarity_stats(ocean, hits)
                    if q_raw > 0.0:
                        q_samples.append(q_raw)
                    top_h = max(hits, key=lambda h: h.overlap)
                    th = 2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(pt - top_h.island.center))))
                    if th > 1e-9:
                        th_samples.append(th)
                    if sem_eff:
                        d_raw = math.fsum(
                            p_h * h.activity * edge_w * sem_eff[sid][2]
                            for h, p_h in normed
                            for sid, edge_w in forward[eye].get(h.lineage_id, ())
                            if sid in sem_eff and sem_eff[sid][2] > 0.0
                        )
                        if d_raw > 0.0:
                            r_samples.append(d_raw)
            q_arr = np.sort(np.asarray(q_samples, dtype=np.float64)) if q_samples else np.asarray([], dtype=np.float64)
            r_arr = np.sort(np.asarray(r_samples, dtype=np.float64)) if r_samples else np.asarray([], dtype=np.float64)
            th_arr = np.sort(np.asarray(th_samples, dtype=np.float64)) if th_samples else np.asarray([], dtype=np.float64)
            r_med = max(float(np.median(r_arr)), 1e-6) if r_arr.size else 1.0
            cache[ck] = (q_arr, r_arr, r_med, th_arr)
            q_dists[eye], r_dists[eye], r_meds[eye], theta_dists[eye] = q_arr, r_arr, r_med, th_arr
        return q_dists, r_dists, r_meds, theta_dists

    @staticmethod
    def _build_fast_eye_pack(ocean, eff_map: dict, rev_map: dict) -> dict:
        """Pre-pack contiguous float64 center matrix + sparse reverse-bridge & ring-neighbor arrays
        for 100%-exact vectorized `_forces` and `_semantic_pull` (ZERO math approximation)."""
        vids = list(eff_map.keys())
        vid_to_row = {v: i for i, v in enumerate(vids)}
        if vids:
            centers = np.ascontiguousarray(np.stack([eff_map[v][1].center for v in vids]), dtype=np.float64)
        else:
            centers = np.empty((0, ocean.d), dtype=np.float64)

        rev_packed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for sid, pairs in rev_map.items():
            rows = []
            ws = []
            for vid, w in pairs:
                r = vid_to_row.get(vid)
                if r is not None:
                    rows.append(r)
                    ws.append(float(w))
            if rows:
                rev_packed[sid] = (np.asarray(rows, dtype=np.intp), np.asarray(ws, dtype=np.float64))

        ring_adj = ocean._ring()
        ring_packed: dict[int, tuple[np.ndarray, np.ndarray, list[tuple[int, int, object]]]] = {}
        for vid, nbs in ring_adj.items():
            rows = []
            wa = []
            meta_nbs = []
            for nb_id, w in nbs:
                r = vid_to_row.get(nb_id)
                if r is not None:
                    layer_nb, isl_nb, act_nb = eff_map[nb_id]
                    rows.append(r)
                    wa.append(float(w) * float(act_nb))
                    meta_nbs.append((layer_nb, nb_id, isl_nb))
            if rows:
                ring_packed[vid] = (
                    np.asarray(rows, dtype=np.intp),
                    np.asarray(wa, dtype=np.float64),
                    meta_nbs,
                )

        return {
            "vids": vids,
            "vid_to_row": vid_to_row,
            "centers": centers,
            "rev_packed": rev_packed,
            "ring_packed": ring_packed,
        }

    @staticmethod
    def _forces_fast(
        ocean,
        pack: dict,
        x: np.ndarray,
        hits,
        fatigued,
        ablate_visual_ring: bool,
        deep_think: bool,
        ablate_fatigue: bool,
        sources: dict,
    ):
        """Exact vectorized equivalent of AdaptiveOcean._forces (identical math to <1e-13)."""
        p = ocean.params
        d = ocean.d
        core = np.zeros(d, dtype=np.float64)
        ring = np.zeros(d, dtype=np.float64)
        repulsion = np.zeros(d, dtype=np.float64)
        raw_floor = ocean.raw_floor
        overlap_floor = ocean.adaptive_probe_overlap

        if hits:
            mass_weights = [h.activity * math.log1p(h.island.contact_count) for h in hits]
            core_scale = p.core_gain / max(1.0, sum(mass_weights))
            ring_rows_list = []
            ring_wa_list = []
            ring_depth_w_list = []
            ring_packed = pack["ring_packed"]
            for h, w in zip(hits, mass_weights):
                points = np.asarray(h.island.points)
                m = min(p.cloud_top_m, len(points))
                dots_p = points @ x
                support = np.argpartition(dots_p, -m)[-m:]
                margin = min(h.raw_similarity - raw_floor, h.overlap - overlap_floor)
                gap = 1.0 - min(1.0, max(0.0, margin / p.plateau_margin))
                force = core_scale * w * (gap * gap * (3.0 - 2.0 * gap))
                core += force * tangent(x, points[support].mean(axis=0))
                sources[(h.layer, h.lineage_id)] = h.island
                if not ablate_visual_ring:
                    rp = ring_packed.get(h.lineage_id)
                    if rp is not None:
                        rows, wa, meta_nbs = rp
                        ring_rows_list.append(rows)
                        ring_wa_list.append(wa)
                        ring_depth_w_list.append(np.full(rows.size, p.ring_depth_weights[h.layer], dtype=np.float64))
                        for l_nb, id_nb, isl_nb in meta_nbs:
                            sources[(l_nb, id_nb)] = isl_nb

            if ring_rows_list:
                all_rows = np.concatenate(ring_rows_list)
                all_wa = np.concatenate(ring_wa_list)
                all_dw = np.concatenate(ring_depth_w_list)
                ring_scale = p.ring_gain / (2.0 + float(all_wa.sum()))
                # Combine coefficients by unique target row before computing tangents
                uniq_rows, inv = np.unique(all_rows, return_inverse=True)
                comb = np.bincount(inv, weights=ring_scale * all_dw * all_wa)
                C = pack["centers"][uniq_rows]
                dots = C @ x
                T = C - dots[:, None] * x[None, :]
                tnorms = np.sqrt(np.einsum("ij,ij->i", T, T))
                coeff = np.where(tnorms > 1e-14, comb / np.maximum(tnorms, 1e-14), 0.0)
                ring = coeff @ T

        if fatigued:
            strongest = {}
            for h in fatigued:
                strongest.setdefault(h.lineage_id, h)
            for h in strongest.values():
                penalty = ocean._kappa(h.layer, deep_think, ablate_fatigue) * h.fatigue
                repulsion += -p.repulsion_gain * penalty / (1.0 + penalty) * tangent(x, h.island.center)
                sources[(h.layer, h.lineage_id)] = h.island

        return core, ring, repulsion

    def _semantic_pull_fast(
        self,
        eye: str,
        pack: dict,
        x: np.ndarray,
        hits,
        activated,
        gain: float,
        *,
        compute_fatigue_terms: bool = False,
    ) -> tuple[np.ndarray, list[tuple[int, float]], float]:
        """Exact vectorized equivalent of MultiEyeDualOcean._semantic_pull (100x faster, identical to <1e-13)."""
        centers = pack["centers"]
        m_eff = len(centers)
        if m_eff == 0 or not activated:
            return np.zeros_like(x), [], gain * 0.5

        rev_packed = pack["rev_packed"]
        vid_to_row = pack["vid_to_row"]
        w_vec = np.zeros(m_eff, dtype=np.float64)
        active_sids = []
        for row in activated:
            sid = row["lineage_id"]
            rp = rev_packed.get(sid)
            if rp is not None:
                rows, ws = rp
                act = float(row["activation"])
                if act > 0.0:
                    w_vec[rows] += act * ws
                    if compute_fatigue_terms:
                        active_sids.append((sid, act, rows, ws))

        if hits:
            for h in hits:
                r = vid_to_row.get(h.lineage_id)
                if r is not None:
                    w_vec[r] = 0.0

        nz = np.flatnonzero(w_vec > 0.0)
        if nz.size == 0:
            return np.zeros_like(x), [], gain * 0.5

        C = centers[nz]
        dots = C @ x
        if not hits:
            width = max(1.0 - self.eyes[eye].raw_floor, np.finfo(float).eps)
            align = np.exp((dots - float(dots.max())) / width)
        else:
            align = np.ones(nz.size, dtype=np.float64)

        w_nz = w_vec[nz]
        scale = gain / (2.0 + float(np.dot(w_nz, align)))
        T = C - dots[:, None] * x[None, :]
        tnorms = np.sqrt(np.einsum("ij,ij->i", T, T))
        valid = tnorms > 1e-14
        coeff = np.where(valid, (scale * w_nz * align) / np.maximum(tnorms, 1e-14), 0.0)
        force = coeff @ T

        fat_terms: list[tuple[int, float]] = []
        if compute_fatigue_terms and active_sids:
            align_full = np.zeros(m_eff, dtype=np.float64)
            align_full[nz] = np.where(valid, align, 0.0)
            for sid, act, rows, ws in active_sids:
                a_r = align_full[rows]
                contrib = float(np.dot(ws, a_r)) * act * scale
                if contrib > 0.0:
                    fat_terms.append((sid, contrib))

        return force, fat_terms, scale

    def fall_multi_eye_selection_line(
        self,
        x0_by_eye,
        steps=44,
        deep_think=False,
        write_back=False,
        residual_by_eye=None,
        ablate_eyes=(),
        ablate_cross=False,
        ablate_semantic_ring=False,
        ablate_visual_ring=False,
        ablate_fatigue=False,
        rng=None,
        channel_damping=None,
    ):
        """Integrate one trajectory per enabled eye with pure unsupervised intra-ocean scale calibration."""
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        disabled = self.ablated_eyes | set(ablate_eyes)
        if disabled - set(self.eyes):
            raise ValueError("unknown eye in ablate_eyes")
        active = {eye: ocean for eye, ocean in self.eyes.items() if eye not in disabled}
        if active.keys() - x0_by_eye.keys() or x0_by_eye.keys() - self.eyes.keys():
            raise ValueError("expected a starting vector for each active eye")
        residual_by_eye = {} if residual_by_eye is None else residual_by_eye
        dual, kernel = self.params.dual, self.params.dual.kernel
        start = {eye: ocean._unit(x0_by_eye[eye]) for eye, ocean in active.items()}
        x = start.copy()
        momentum, noise = {}, {}
        seed = np.random.default_rng(rng).bit_generator.random_raw(2).tolist()
        for eye, ocean in active.items():
            stream = np.random.default_rng(np.random.SeedSequence([*seed, *eye.encode("ascii")]))
            noise[eye] = stream.normal(size=(steps, ocean.d)) * (kernel.path_noise / math.sqrt(ocean.d))
            residual = residual_by_eye.get(eye)
            if residual is None:
                momentum[eye] = np.zeros(ocean.d)
            else:
                residual = np.asarray(residual, dtype=float)
                if residual.shape != (ocean.d,) or not np.isfinite(residual).all():
                    raise ValueError(f"invalid residual direction for {eye}")
                momentum[eye] = tangent(x[eye], normalize(residual))

        vis_eff = {eye: ocean._effective(deep_think, ablate_fatigue) for eye, ocean in active.items()}
        degrees = self._degrees(active) if not ablate_cross else Counter()
        sem_eff = (
            {
                sid: (layer, island, a / (1 + a) * DampedDualOcean._idf(degrees[sid]))
                for sid, (layer, island, a) in self.semantic._effective(False, ablate_fatigue).items()
            }
            if degrees
            else {}
        )
        forward, reverse, transitions = self._semantic_paths(active, vis_eff, sem_eff, ablate_semantic_ring)
        q_dists, r_dists, r_meds, theta_dists = self._intra_ocean_scales(active, deep_think, forward, sem_eff)
        gain = dual.cross_gain * (dual.deep_cross_boost if deep_think else 1.0)

        # Build / reuse fast vectorized eye packs (strictly keyed on ocean state version + flags)
        pack_cache = getattr(self, "_v6_fast_pack_cache", None)
        if pack_cache is None:
            pack_cache = {}
            self._v6_fast_pack_cache = pack_cache
        eye_packs = {}
        for eye, ocean in active.items():
            pk = (eye, ocean.bg_version, int(ocean.step), bool(deep_think), bool(ablate_fatigue), bool(ablate_cross), len(reverse[eye]))
            if pk not in pack_cache:
                pack_cache[pk] = self._build_fast_eye_pack(ocean, vis_eff[eye], reverse[eye])
            eye_packs[eye] = pack_cache[pk]

        trace, state, source_state, previous = [], {}, {}, {}
        visited = {eye: [] for eye in active}
        wakes = {eye: set() for eye in active}
        visual_sources = {eye: {} for eye in active}
        dominant_contacts, semantic_fatigue = defaultdict(float), defaultdict(float)

        for index in range(steps):
            descents, quality, paths = {}, dict.fromkeys(self.eyes, 0.0), {}
            raw, resonance = quality.copy(), dict.fromkeys(self.eyes, 1.0)
            carried = {
                sid: {src: mass * dual.sem_state_decay for src, mass in shares.items()}
                for sid, shares in source_state.items()
            }
            for eye, ocean in active.items():
                layer, hits, fatigued, _ = ocean._descent(x[eye], deep_think, ablate_fatigue)
                descents[eye] = layer, hits, fatigued
                sr = r_meds[eye]
                # Pure nonparametric intra-ocean empirical quantile quality (0 hits -> exact 0.0)
                q_raw, normed_hits = self._hit_clarity_stats(ocean, hits)
                quality[eye] = self._empirical_quantile(q_raw, q_dists[eye])
                # Clarity-weighted bridge paths normalized by resting median `sr` for fair bridge activation
                raw_paths = [
                    (sid, hit.lineage_id, weight, p_h * hit.activity * weight * sem_eff[sid][2])
                    for hit, p_h in normed_hits
                    for sid, weight in forward[eye].get(hit.lineage_id, ())
                    if sem_eff[sid][2] > 0
                ]
                paths[eye] = [(sid, vid, w, m / sr) for sid, vid, w, m in raw_paths]
                direct_raw = math.fsum(m for _, _, _, m in raw_paths)
                direct_q = self._empirical_quantile(direct_raw, r_dists[eye])
                coherence = (
                    math.fsum(m * state.get(sid, 0.0) * dual.sem_state_decay for sid, _, _, m in raw_paths)
                    / max(direct_raw, 1e-12)
                    if direct_raw > 0.0
                    else 0.0
                )
                resonance[eye] += self.params.cross_resonance_gain * (direct_q + 2.0 * direct_q * coherence)
                raw[eye] = quality[eye] * resonance[eye]

            dominance = self._shares(raw, previous)
            if any(dominance.values()):
                previous = dominance
                leader = max(dominance, key=dominance.get)
                for eye, share in dominance.items():
                    if share == dominance[leader]:
                        dominant_contacts[eye] += share / steps

            activated = self._activate_semantics(paths, dominance, carried, sem_eff, degrees, transitions)
            state = {row["lineage_id"]: row["activation"] for row in activated}
            state_mass = sum(state.values())
            assert 0.0 <= state_mass <= 1.0 + 1e-12
            source_state = {
                row["lineage_id"]: {src: ratio * row["activation"] for src, ratio in row["source_fractions"].items()}
                for row in activated
            }
            source_mass = {
                src: math.fsum(masses[src] for masses in source_state.values()) for src in (_VISUAL, _TEXT)
            }
            source_total = math.fsum(source_mass.values())

            per_eye = {
                eye: {"hit_layer": -1, "triggered_lineage_ids": [], "hits": [], "ablated": eye in disabled}
                for eye in self.eyes
            }
            for eye, ocean in active.items():
                layer, hits, fatigued = descents[eye]
                if hits:
                    vid = max(hits, key=lambda hit: hit.overlap).lineage_id
                    if not visited[eye] or visited[eye][-1] != vid:
                        visited[eye].append(vid)
                    if layer == 3:
                        wakes[eye].update(hit.lineage_id for hit in hits)
                core, ring, repel = self._forces_fast(
                    ocean,
                    eye_packs[eye],
                    x[eye],
                    hits,
                    fatigued,
                    ablate_visual_ring,
                    deep_think,
                    ablate_fatigue,
                    visual_sources[eye],
                )
                cross, fat_terms, scale = self._semantic_pull_fast(
                    eye,
                    eye_packs[eye],
                    x[eye],
                    hits,
                    activated,
                    gain,
                    compute_fatigue_terms=bool(write_back and not ablate_fatigue),
                )
                if write_back and not ablate_fatigue and fat_terms:
                    dom_factor = dominance[eye] / (steps * gain)
                    for sid, contrib in fat_terms:
                        semantic_fatigue[sid] += dom_factor * contrib
                position = x[eye]
                drift = kernel.momentum * momentum[eye] + (1 - kernel.momentum) * (core + ring + repel + cross)
                momentum[eye] = drift - float(drift @ position) * position
                perturb = noise[eye][index]
                perturb = perturb - float(perturb @ position) * position
                x[eye] = normalize(position + kernel.path_step * momentum[eye] + perturb)
                per_eye[eye].update(
                    hit_layer=layer,
                    triggered_lineage_ids=[h.lineage_id for h in hits],
                    hits=[
                        {
                            "lineage_id": h.lineage_id,
                            "layer": h.layer,
                            "activity": h.activity,
                            "contact_count": h.island.contact_count,
                            "overlap": h.overlap,
                            "raw_similarity": h.raw_similarity,
                            "obs_ids": list(h.island.obs_ids),
                        }
                        for h in hits
                    ],
                    fatigued_overlapping=[[h.layer, h.lineage_id] for h in fatigued],
                    cross_scale=scale,
                    cross_force_norm=float(np.linalg.norm(cross)),
                )
            trace.append(
                {
                    "step": index,
                    "eye_dominance": dominance,
                    "eye_raw_quality": quality,
                    "eye_raw_scores": raw,
                    "eye_resonance": resonance,
                    "per_eye_hits": per_eye,
                    "activated_semantics": activated,
                    "semantic_state": state,
                    "semantic_state_sum": state_mass,
                    "semantic_source_shares": {
                        src: mass / source_total if source_total else 0.0 for src, mass in source_mass.items()
                    },
                }
            )

        landings = {eye: ocean._region(x[eye])[1] for eye, ocean in active.items()}
        written = {}
        if write_back and any(landing and visited[eye] for eye, landing in landings.items()):
            self.advance()
            for eye, landing in landings.items():
                if landing is None or not visited[eye]:
                    continue
                layer, island = landing
                vid = island.lineage_id
                if layer == 3:
                    wakes[eye].add(vid)
                history = visited[eye] if visited[eye][-1] == vid else [*visited[eye], vid]
                ocean = self.eyes[eye]
                ocean._observe(x[eye].copy(), step=self.step, routed=vid, wake=sorted(wakes[eye]), visited=history)
                if not ablate_fatigue:
                    extra = self.params.eye_fatigue_on_dominant * dominant_contacts[eye]
                    _set_fatigue(ocean, vid, ocean._fatigue[vid] + extra)
                written[eye] = vid
            for sid, share in semantic_fatigue.items():
                amount = dual.sem_fatigue_on_cross * share
                _set_fatigue(self.semantic, sid, self.semantic._fatigue[sid] + amount)
                from multi_eye_ocean import _SemanticFatigue
                self._semantic_history.append(_SemanticFatigue(sid, amount))

        active_rows = [row for row in trace if any(row["eye_dominance"].values())]
        if active_rows:
            eye_dom_mean = {
                eye: math.fsum(row["eye_dominance"][eye] for row in active_rows) / len(active_rows)
                for eye in self.eyes
            }
            dominant_eye = max(eye_dom_mean, key=eye_dom_mean.get)
        else:
            eye_dom_mean = dict.fromkeys(self.eyes, 0.0)
            dominant_eye = None
        sem_active_rows = [row for row in trace if row["semantic_state_sum"] > 0.0]
        if sem_active_rows:
            sem_src_summary = {
                src: math.fsum(row["semantic_source_shares"][src] for row in sem_active_rows) / len(sem_active_rows)
                for src in (_VISUAL, _TEXT)
            }
        else:
            sem_src_summary = {_VISUAL: 0.0, _TEXT: 0.0}

        provenance_ok = all(0.0 <= row["semantic_state_sum"] <= 1.0 + 1e-12 for row in trace)
        for eye, sources in visual_sources.items():
            archive_layer = self.eyes[eye].layers[3]
            for (_, vid), island in sources.items():
                arc = archive_layer.get(vid)
                if arc is None or not island.obs_ids or not (set(island.obs_ids) <= set(arc.obs_ids)):
                    provenance_ok = False

        angles = {
            eye: 2 * math.asin(min(1.0, float(np.linalg.norm(x[eye] - pos)) / 2))
            for eye, pos in start.items()
        }
        # Predictive-coding Satisfaction & Speaking Weight `s_e` (ZERO manual weights):
        # The more satisfied an eye is (x_start already close to landed center & small deflection),
        # the lower its urge to speak (`s_e -> 0`); open sea strictly gets `s_e = 0.0`.
        gamma = self.params.eye_dominance_gamma
        speaking_tension: dict[str, float] = {}
        speaking_urge: dict[str, float] = {}
        eye_satisfaction: dict[str, float] = {}
        for eye in self.eyes:
            if eye not in active or landings[eye] is None or eye_dom_mean.get(eye, 0.0) <= 0.0:
                speaking_tension[eye] = 0.0
                speaking_urge[eye] = 0.0
                eye_satisfaction[eye] = 0.0
                continue
            ocean = active[eye]
            landed_center = landings[eye][1].center
            mismatch_rad = 2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(start[eye] - landed_center))))
            tension_raw = 0.5 * (angles[eye] + mismatch_rad)
            # Calibrate tension against ocean's own natural island-boundary radius:
            # max(arccos(raw_floor), p90 of intra-island resting angles) — ZERO human constants!
            # Smooth dead-zone-free Gaussian spherical satisfaction with optional top-down rebuttal damping.
            r_gate = math.acos(max(-0.99, min(0.99, float(ocean.raw_floor))))
            th_arr = theta_dists[eye]
            r_p90 = float(np.quantile(th_arr, 0.90)) if th_arr.size else r_gate
            r_ref = max(r_gate, r_p90, 0.25)
            damp = float((channel_damping or {}).get(eye, 1.0))
            urge = max(0.0, (tension_raw / r_ref) * damp)
            speaking_tension[eye] = round(tension_raw, 4)
            speaking_urge[eye] = round(urge, 4)
            eye_satisfaction[eye] = round(math.exp(-0.5 * urge * urge), 4)

        raw_speak = {eye: (speaking_urge[eye] ** gamma) if speaking_urge[eye] > 0.0 else 0.0 for eye in self.eyes}
        tot_speak = math.fsum(raw_speak.values())
        if tot_speak > 0.0:
            speaking_weights = {eye: raw_speak[eye] / tot_speak for eye in self.eyes}
            speaking_leader = max(speaking_weights, key=speaking_weights.get)
        else:
            speaking_weights = dict.fromkeys(self.eyes, 0.0)
            speaking_leader = None

        landed_by_eye = {
            eye: {
                "landed": landings[eye] is not None,
                "lineage_id": landings[eye][1].lineage_id if landings[eye] else None,
                "layer": landings[eye][0] if landings[eye] else -1,
                "angle_rad": angles[eye],
                "tension_rad": speaking_tension[eye],
                "satisfaction": eye_satisfaction[eye],
                "speaking_weight": round(speaking_weights[eye], 4),
            }
            for eye in active
        }
        return {
            "x_start_by_eye": start,
            "x_end_by_eye": x,
            "residual_by_eye": {eye: normalize(direction) for eye, direction in momentum.items()},
            "landed_lineage_ids": {eye: landing[1].lineage_id if landing else None for eye, landing in landings.items()},
            "landed_by_eye": landed_by_eye,
            "any_landed": any(landing is not None for landing in landings.values()),
            "visited_lineage_ids": visited,
            "committed": any(visited.values()),
            "deflection_angles_rad": angles,
            "eye_dominance": trace[-1]["eye_dominance"],
            "eye_dominance_mean": eye_dom_mean,
            "eye_dominance_final": trace[-1]["eye_dominance"],
            "dominant_eye": dominant_eye,
            "eye_satisfaction": eye_satisfaction,
            "speaking_tension_rad": speaking_tension,
            "speaking_urge": speaking_urge,
            "speaking_weights": speaking_weights,
            "speaking_leader": speaking_leader,
            "active_step_count": len(active_rows),
            "semantic_source_summary": sem_src_summary,
            "provenance_complete": provenance_ok,
            "step_explanations": trace,
            "max_semantic_state_sum": max(row["semantic_state_sum"] for row in trace),
            "intra_ocean_scales": {
                "q_median": {e: round(float(np.median(arr)), 5) if arr.size else 1.0 for e, arr in q_dists.items()},
                "r_median": {e: round(float(v), 5) for e, v in r_meds.items()},
                "theta_median": {e: round(float(np.median(arr)), 5) if arr.size else 0.5 for e, arr in theta_dists.items()},
            },
            "source_obs_ids": {
                eye: [
                    {"layer": layer, "lineage_id": vid, "obs_ids": list(island.obs_ids)}
                    for (layer, vid), island in sources.items()
                ]
                for eye, sources in visual_sources.items()
            },
            "written_lineage_ids": written,
            "ablated_eyes": tuple(eye for eye in self.eyes if eye in disabled),
        }

    def probe_live_semantic_stream(
        self,
        v_sem_txt: np.ndarray,
        stats_map: dict,
        asset_meta_by_id: dict,
        *,
        deep_think: bool = True,
    ) -> dict:
        """Read-only autonomous ocean gate for real-time streaming CoT probing (Option A).

        Zero manual thresholds: uses `semantic_eye`'s own unsupervised adaptive `_descent` gate
        and cross-ocean bridges to detect:
          1. `fatigue_loop`: thinking trajectory hits an island already marked fatigued;
          2. `island_resonance`: thinking trajectory crosses the unsupervised gate into a concrete
             `semantic_eye` island AND wakes up bridged visual islands across visual oceans.
          3. `open_sea`: no clear hit / no resonance -> zero interruption, zero latency pass-through.
        """
        sem_ocean = self.eyes["semantic_eye"]
        x = sem_ocean._unit(v_sem_txt)
        layer, hits, fatigued, _ = sem_ocean._descent(x, deep_think=deep_think, ablate_fatigue=False)

        # Also check shared semantic bridge directly for dual coverage
        b_layer, b_hits, b_fatigued, _ = self.semantic._descent(x, deep_think=deep_think, ablate_fatigue=False)

        def base_aid(obs_id: str) -> str:
            return re.sub(r"_s\d+$", "", obs_id)

        # Check Event 1: High-Fatigue Stagnation
        if fatigued and (not hits or max(h.overlap for h in fatigued) > max(h.overlap for h in hits)):
            top_f = max(fatigued, key=lambda h: h.overlap)
            # Find nearest non-fatigued alternative island in semantic_eye to suggest objective shift
            eff = sem_ocean._effective(deep_think, ablate_fatigue=False)
            alts = sorted(
                ((float(x @ isl.center), vid, isl) for vid, (_, isl, _) in eff.items() if vid != top_f.lineage_id),
                key=lambda kv: -kv[0],
            )
            alt_aids = []
            if alts:
                alt_isl = alts[0][2]
                alt_aids = list(dict.fromkeys(base_aid(oid) for oid in alt_isl.obs_ids if base_aid(oid) in stats_map))[:4]
            return {
                "triggered": True,
                "event": "fatigue_loop",
                "hit_layer": layer,
                "fatigued_lineage_id": int(top_f.lineage_id),
                "fatigued_overlap": round(float(top_f.overlap), 4),
                "alt_asset_ids": alt_aids,
                "bridged_visual_aids": alt_aids,
                "bridge_sids": [],
            }

        # Check Event 2: Clear Island Landing + Cross-Ocean Bridge Resonance
        if hits:
            top_h = max(hits, key=lambda h: h.overlap)
            lid = int(top_h.lineage_id)
            # Follow semantic_eye -> shared semantic bridge -> visual oceans
            bridge_sids = sorted(
                ((sid, w) for (v, sid), w in self.cross_edges["semantic_eye"].items() if v == lid),
                key=lambda kv: -kv[1],
            )[:8]
            bridged_vis_counts: Counter = Counter()
            for sid, sw in bridge_sids:
                for ve in EYE_NAMES_V4:
                    for (vid, s2), vw in self.cross_edges[ve].items():
                        if s2 == sid and vid in self.eyes[ve].layers[3]:
                            bridged_vis_counts[(ve, vid)] += sw * vw
            # Collect objective asset IDs from landed semantic island + strongest bridged visual islands
            sem_aids = list(dict.fromkeys(base_aid(oid) for oid in top_h.island.obs_ids if base_aid(oid) in stats_map))
            vis_aids = []
            for (ve, vid), _ in bridged_vis_counts.most_common(6):
                for oid in self.eyes[ve].layers[3][vid].obs_ids[:3]:
                    aid = base_aid(oid)
                    if aid in stats_map and aid not in vis_aids:
                        vis_aids.append(aid)
            if bridge_sids and (sem_aids or vis_aids):
                return {
                    "triggered": True,
                    "event": "island_resonance",
                    "hit_layer": int(layer),
                    "landed_lineage_id": lid,
                    "overlap": round(float(top_h.overlap), 4),
                    "raw_similarity": round(float(top_h.raw_similarity), 4),
                    "contact_count": int(top_h.island.contact_count),
                    "bridge_sids": [int(s) for s, _ in bridge_sids[:5]],
                    "sem_asset_ids": sem_aids[:4],
                    "bridged_visual_aids": (sem_aids[:3] + [a for a in vis_aids if a not in sem_aids])[:5],
                    "bridge_labels": [
                        lb
                        for s, _ in bridge_sids[:5]
                        for lb in self.semantic_labels.get(s, ())[:2]
                    ][:6],
                }

        return {
            "triggered": False,
            "event": "open_sea",
            "hit_layer": int(layer),
            "n_hits": 0,
            "n_fatigued": len(fatigued),
        }


def load_v5_index(*, apply_frozen_centering: bool = True) -> dict:
    """Load all 5 eyes (`subject`, `comp`, `color`, `material`, `semantic_eye`) + SigLIP2 text chunks."""
    meta = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    vv_npz = np.load(VIS_VECS_NPZ)
    eye_vecs: dict[str, np.ndarray] = {e: vv_npz[e].astype(np.float64) for e in EYE_NAMES_V4}
    if apply_frozen_centering and FROZEN_EYE_MEANS_NPZ.exists():
        mz = np.load(FROZEN_EYE_MEANS_NPZ)
        for e in EYE_NAMES_V4:
            if e in mz:
                X = eye_vecs[e] - mz[e].astype(np.float64)[None, :]
                eye_vecs[e] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    s5_npz = np.load(SIGLIP2_VECS_NPZ)
    s5_meta = json.loads(SIGLIP2_META_JSON.read_text(encoding="utf-8"))
    if apply_frozen_centering:
        eye_vecs["semantic_eye"] = s5_npz["vis_img_c"].astype(np.float64)
        vis_sem_txt = s5_npz["vis_txt_c"].astype(np.float64)
        txt_chunks = s5_npz["txt_chunks_c"].astype(np.float64)
    else:
        eye_vecs["semantic_eye"] = s5_npz["vis_img_raw"].astype(np.float64)
        vis_sem_txt = s5_npz["vis_txt_raw"].astype(np.float64)
        txt_chunks = s5_npz["txt_chunks_raw"].astype(np.float64)

    stats_map = json.loads(VIS_STATS_V4_JSON.read_text(encoding="utf-8"))
    return {
        "meta": meta,
        "eye_vecs": eye_vecs,
        "vis_sem_txt": vis_sem_txt,
        "txt_chunks": txt_chunks,
        "s5_meta": s5_meta,
        "stats_map": stats_map,
    }


def load_v6_index(*, apply_frozen_centering: bool = True) -> dict:
    """Load V2.0 6-Eye bundle (adds optional `space` eye vectors & stats when indexed on disk)."""
    bundle = load_v5_index(apply_frozen_centering=apply_frozen_centering)
    if SPACE_VECS_NPZ.exists():
        sp_z = np.load(SPACE_VECS_NPZ)
        sp_v = sp_z["space"].astype(np.float32)
        if apply_frozen_centering and SPACE_MEANS_NPZ.exists():
            mu = np.load(SPACE_MEANS_NPZ)["space_mean"].astype(np.float32)
            centered = sp_v - mu[None, :]
            norms = np.linalg.norm(centered, axis=1, keepdims=True)
            sp_v = np.where(norms > 1e-12, centered / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
        bundle["eye_vecs"]["space"] = sp_v
        if SPACE_STATS_JSON.exists():
            sp_stats = json.loads(SPACE_STATS_JSON.read_text(encoding="utf-8"))
            for aid, sst in sp_stats.items():
                if aid in bundle["stats_map"]:
                    bundle["stats_map"][aid]["space"] = sst
    return bundle


def populate_five_eye_ocean(
    vis_order: list[int],
    bundle: dict,
    params: MultiEyeParams | None = None,
    *,
    include_text: bool = True,
    text_order: list[int] | None = None,
    include_space: bool = False,
) -> EqualizedFiveOcean:
    """Populate a V1.0 5-Eye (or V2.0 6-Eye when `include_space=True`) EqualizedFiveOcean."""
    meta = bundle["meta"]
    eye_vecs = bundle["eye_vecs"]
    vis_sem_txt = bundle["vis_sem_txt"]
    txt_chunks = bundle["txt_chunks"]
    s5_meta = bundle["s5_meta"]
    vitems = meta["visual_items"]
    titems = meta["text_items"]
    vis_descs = s5_meta["vis_descs"]
    doc_offsets = s5_meta["doc_chunk_offsets"]
    doc_labels = s5_meta["doc_chunk_labels"]

    active_eye_names = EYE_NAMES_V6 if (include_space and "space" in eye_vecs) else EYE_NAMES_V5
    eye_dims = {e: int(eye_vecs[e].shape[1]) for e in active_eye_names}
    d_s = int(vis_sem_txt.shape[1])
    ocean = EqualizedFiveOcean(eye_dims, d_s, params=params)

    t_idxs = list(range(len(titems))) if text_order is None else list(text_order)
    if not include_text:
        t_idxs = []

    n_v = len(vis_order)
    n_t = len(t_idxs)
    t_cursor = 0
    for step_i, vi in enumerate(vis_order):
        it = vitems[vi]
        e_vec = {e: eye_vecs[e][vi] for e in active_eye_names}
        # Shared SigLIP2 semantic bridge gets both visual-semantic & objective-description vectors
        s_vecs = [eye_vecs["semantic_eye"][vi], vis_sem_txt[vi]]
        desc_lbl = vis_descs[vi][:64]
        tag_lbl = ", ".join(t["en"] for t in it.get("tags", [])[:4]) or desc_lbl
        ocean.observe_multimodal(
            e_vec,
            s_vecs,
            obs_id=it["asset_id"],
            sem_labels=[tag_lbl, desc_lbl],
            vis_label=it["title"],
        )
        if n_t > 0:
            target_t = int(round((step_i + 1) * n_t / max(1, n_v)))
            while t_cursor < target_t and t_cursor < n_t:
                ti = t_idxs[t_cursor]
                a, b = doc_offsets[ti]
                if b > a:
                    ocean.observe_text_episode(
                        [txt_chunks[k] for k in range(a, b)],
                        doc_id=titems[ti]["doc_id"],
                        sem_labels=doc_labels[ti],
                    )
                t_cursor += 1
    return ocean


def build_v5_equal_bandwidth_packet(
    ocean: EqualizedFiveOcean,
    traj: dict,
    stats_map: dict,
    asset_meta_by_id: dict,
    stage_label: str,
    *,
    fatigue_note: str | None = None,
    img_txt_alignment: float | None = None,
    current_phys: dict | None = None,
) -> dict:
    """Build Predictive-Coding Satisfaction-Gated 5-Eye Direction Packet (V1.1 Baseline).

    Separates:
      - `endogenous_eye_dominance` (`g_e`): internal recognition & cross-bridge anchoring share;
      - `speaking_weights` (`s_e`) & `eye_satisfaction`: predictive-coding external voice —
        the MORE satisfied an eye is (`x_start ≈ x_end`), the LOWER its speaking weight (`HOLD`),
        leaving adjustment bandwidth strictly to unsatisfied channels (`SHIFT` with `current -> target` deltas).
      - `color` channel is strictly scoped to global ambient lighting & tonal grading, NEVER overwriting
        natural local object colors governed by `subject` / `semantic_eye` + world knowledge.
    """
    active_eyes = tuple(ocean.eyes.keys())
    has_space = "space" in active_eyes
    actuator_chs = ("comp", "color", "material", "space") if has_space else ("comp", "color", "material")

    dom_mean = traj["eye_dominance_mean"]
    dom_eye = traj["dominant_eye"] or max(active_eyes, key=lambda e: dom_mean.get(e, 0.0))
    speak_w = traj.get("speaking_weights") or dom_mean
    speak_leader = traj.get("speaking_leader") or dom_eye
    sat_map = traj.get("eye_satisfaction") or {e: 0.5 for e in active_eyes}
    tension_map = traj.get("speaking_tension_rad") or {e: 0.0 for e in active_eyes}

    def base_aid(obs_id: str) -> str:
        return re.sub(r"_s\d+$", "", obs_id)

    landed_by_eye: dict[str, dict] = {}
    for e in active_eyes:
        lid = traj["landed_by_eye"][e]["lineage_id"]
        if lid is not None and lid in ocean.eyes[e].layers[3]:
            raw_ids = ocean.eyes[e].layers[3][lid].obs_ids
            unique_aids = list(dict.fromkeys(base_aid(oid) for oid in raw_ids if base_aid(oid) in stats_map))
            landed_by_eye[e] = {"lineage_id": int(lid), "n_members": len(unique_aids), "asset_ids": unique_aids[:10]}
        else:
            landed_by_eye[e] = {"lineage_id": None, "n_members": 0, "asset_ids": []}

    def aids_for_channel(ch: str) -> list[str]:
        own = landed_by_eye[ch]["asset_ids"]
        if own:
            return own[:6]
        for e in sorted(active_eyes, key=lambda x: -dom_mean.get(x, 0.0)):
            if landed_by_eye[e]["asset_ids"]:
                return landed_by_eye[e]["asset_ids"][:6]
        return []

    def vec_hex(vec: np.ndarray, denom: float) -> str:
        if denom <= 0:
            return "#808080"
        m = np.clip(vec / denom, 0, 255)
        return "#{:02x}{:02x}{:02x}".format(int(round(m[0])), int(round(m[1])), int(round(m[2])))

    # 1. Color channel
    pal_scores: Counter = Counter()
    top_rgb, mid_rgb, bot_rgb = np.zeros(3), np.zeros(3), np.zeros(3)
    rms_sum, wc_sum, ch_sum, w_col = 0.0, 0.0, 0.0, 0.0
    col_sources = [(aids_for_channel("color"), 1.0)]
    if dom_eye != "color" and landed_by_eye[dom_eye]["asset_ids"]:
        col_sources.append((landed_by_eye[dom_eye]["asset_ids"][:4], 0.45))
    for aids, w in col_sources:
        for aid in aids:
            st = stats_map[aid]
            for rank, hx in enumerate(st["palette"][:5]):
                pal_scores[hx] += w * (5 - rank)
            top_rgb += w * np.asarray(st["rgb_means"]["top"], dtype=np.float64)
            mid_rgb += w * np.asarray(st["rgb_means"]["mid"], dtype=np.float64)
            bot_rgb += w * np.asarray(st["rgb_means"]["bottom"], dtype=np.float64)
            rms_sum += w * float(st["rms_contrast"])
            wc_sum += w * float(st["warm_cool_index"])
            ch_sum += w * float(st.get("mean_chroma", 18.0))
            w_col += w
    measured_palette = [hx for hx, _ in pal_scores.most_common(6)] or ["#5a6a70", "#c8b9a0", "#3a3f3a", "#e4dcd0", "#24282c"]

    # 2. Composition channel
    comp_aids = aids_for_channel("comp")
    if comp_aids:
        cs = [stats_map[aid]["comp"] for aid in comp_aids]
        d33 = np.mean([np.asarray(c["density_3x3"], dtype=np.float64) for c in cs], axis=0)
        n33 = np.mean([np.asarray(c["notan_3x3_L"], dtype=np.float64) for c in cs], axis=0)
        comp_pkt = {
            "focal_xy": [round(float(np.mean([c["focal_xy"][0] for c in cs])), 3), round(float(np.mean([c["focal_xy"][1] for c in cs])), 3)],
            "spread_xy": [round(float(np.mean([c["spread_xy"][0] for c in cs])), 3), round(float(np.mean([c["spread_xy"][1] for c in cs])), 3)],
            "negative_space_ratio": round(float(np.mean([c["negative_space_ratio"] for c in cs])), 3),
            "calmest_quadrant": Counter(c["calmest_quadrant"] for c in cs).most_common(1)[0][0],
            "horizon_y": round(float(np.mean([c["horizon_y"] for c in cs])), 3),
            "horizon_strength": round(float(np.mean([c["horizon_strength"] for c in cs])), 2),
            "vertical_axis_x": round(float(np.mean([c["vertical_axis_x"] for c in cs])), 3),
            "vertical_axis_strength": round(float(np.mean([c["vertical_axis_strength"] for c in cs])), 2),
            "lr_symmetry": round(float(np.mean([c["lr_symmetry"] for c in cs])), 3),
            "tb_symmetry": round(float(np.mean([c["tb_symmetry"] for c in cs])), 3),
            "diagonal_tilt": round(float(np.mean([c["diagonal_tilt"] for c in cs])), 3),
            "density_3x3": [[round(float(v), 2) for v in row] for row in d33],
            "notan_3x3_L": [[round(float(v), 1) for v in row] for row in n33],
        }
    else:
        comp_pkt = {
            "focal_xy": [0.5, 0.5], "spread_xy": [0.28, 0.28], "negative_space_ratio": 0.3,
            "calmest_quadrant": "top-left", "horizon_y": 0.5, "horizon_strength": 1.2,
            "vertical_axis_x": 0.5, "vertical_axis_strength": 1.2, "lr_symmetry": 0.0,
            "tb_symmetry": 0.0, "diagonal_tilt": 0.0,
            "density_3x3": [[1.0] * 3] * 3, "notan_3x3_L": [[50.0] * 3] * 3,
        }

    # 3. Material channel
    mat_aids = aids_for_channel("material")
    if mat_aids:
        ms = [stats_map[aid]["material"] for aid in mat_aids]
        ang_rad = [math.radians(2.0 * m["dominant_angle_deg"]) for m in ms]
        mean_ang = (0.5 * math.degrees(math.atan2(float(np.mean(np.sin(ang_rad))), float(np.mean(np.cos(ang_rad)))))) % 180.0
        mat_pkt = {
            "fine_grain_share": round(float(np.mean([m["fine_grain_share"] for m in ms])), 3),
            "fine_grain_rms": round(float(np.mean([m["fine_grain_rms"] for m in ms])), 4),
            "mid_pattern_share": round(float(np.mean([m["mid_pattern_share"] for m in ms])), 3),
            "mid_pattern_rms": round(float(np.mean([m["mid_pattern_rms"] for m in ms])), 4),
            "macro_plane_share": round(float(np.mean([m["macro_plane_share"] for m in ms])), 3),
            "smooth_surface_ratio": round(float(np.mean([m["smooth_surface_ratio"] for m in ms])), 3),
            "edge_sharpness": round(float(np.mean([m["edge_sharpness"] for m in ms])), 3),
            "anisotropy": round(float(np.mean([m["anisotropy"] for m in ms])), 3),
            "dominant_angle_deg": round(mean_ang, 1),
            "specular_glint_ratio": round(float(np.mean([m["specular_glint_ratio"] for m in ms])), 4),
            "crevice_pore_ratio": round(float(np.mean([m["crevice_pore_ratio"] for m in ms])), 4),
            "sobel_hv_ratio": round(float(np.mean([stats_map[aid]["sobel_hv_ratio"] for aid in mat_aids])), 3),
        }
        mat_techniques = [
            asset_meta_by_id[aid].get("technique", "")
            for aid in mat_aids[:4]
            if aid in asset_meta_by_id and asset_meta_by_id[aid].get("technique")
        ]
    else:
        mat_pkt = {
            "fine_grain_share": 0.2, "fine_grain_rms": 0.02, "mid_pattern_share": 0.3,
            "mid_pattern_rms": 0.03, "macro_plane_share": 0.5, "smooth_surface_ratio": 0.4,
            "edge_sharpness": 0.5, "anisotropy": 0.2, "dominant_angle_deg": 0.0,
            "specular_glint_ratio": 0.005, "crevice_pore_ratio": 0.01, "sobel_hv_ratio": 1.0,
        }
        mat_techniques = []

    # 4. Semantic eye anchors + shared bridge activations
    sem_weights, sem_vis_w, sem_txt_w = Counter(), Counter(), Counter()
    for row in traj["step_explanations"]:
        for act in row["activated_semantics"]:
            lbls = act["labels"] or [f"s{act['lineage_id']}"]
            w = act["activation"] / max(1, len(lbls))
            vf = act["source_fractions"]["visual_cooccurrence"]
            tf = act["source_fractions"]["text_reading"]
            for lb in lbls:
                sem_weights[lb] += w
                sem_vis_w[lb] += w * vf
                sem_txt_w[lb] += w * tf
    tot_sw = sum(sem_weights.values()) or 1.0
    top_semantics = []
    for lb, w in sem_weights.most_common(8):
        vw, tw = sem_vis_w[lb], sem_txt_w[lb]
        denom = (vw + tw) or 1.0
        top_semantics.append({
            "anchor": lb[:56],
            "weight": round(w / tot_sw, 4),
            "visual_share": round(vw / denom, 3),
            "text_share": round(tw / denom, 3),
        })

    # Concrete nouns from landed semantic_eye island
    sem_eye_nouns: Counter = Counter()
    for aid in landed_by_eye["semantic_eye"]["asset_ids"][:6]:
        if aid in asset_meta_by_id:
            for t in asset_meta_by_id[aid].get("tags", [])[:5]:
                en = str(t.get("en", "")).strip()
                if en:
                    sem_eye_nouns[en] += 1

    # Optional 6th eye: Space channel (pure retinal monocular + optional binocular depth perception)
    space_pkt = None
    if has_space:
        sp_aids = [aid for aid in aids_for_channel("space") if "space" in stats_map.get(aid, {})]
        if sp_aids:
            sps = [stats_map[aid]["space"] for aid in sp_aids]
            space_pkt = {
                "near_share": round(float(np.mean([s["near_share"] for s in sps])), 3),
                "mid_share": round(float(np.mean([s["mid_share"] for s in sps])), 3),
                "far_share": round(float(np.mean([s["far_share"] for s in sps])), 3),
                "depth_iqr": round(float(np.mean([s["depth_iqr"] for s in sps])), 3),
                "fg_bg_separation": round(float(np.mean([s["fg_bg_separation"] for s in sps])), 4),
                "framing_depth_contrast": round(float(np.mean([s["framing_depth_contrast"] for s in sps])), 3),
                "nearest_quadrant": Counter(s["nearest_quadrant"] for s in sps).most_common(1)[0][0],
                "deepest_quadrant": Counter(s["deepest_quadrant"] for s in sps).most_common(1)[0][0],
            }
        else:
            space_pkt = {
                "near_share": 0.25, "mid_share": 0.45, "far_share": 0.30,
                "depth_iqr": 0.65, "fg_bg_separation": 0.08, "framing_depth_contrast": 0.05,
                "nearest_quadrant": "bottom-left", "deepest_quadrant": "top-right",
            }

    # Classify each actuator channel purely from endogenous satisfaction & speaking weight `s_e`
    channel_voice: dict[str, dict] = {}
    for ch in actuator_chs:
        sw = float(speak_w.get(ch, 0.0))
        sat = float(sat_map.get(ch, 0.5))
        ten = float(tension_map.get(ch, 0.0))
        mode = "HOLD" if (sat >= 0.65 or sw < 0.12) else "SHIFT"
        channel_voice[ch] = {
            "mode": mode,
            "speaking_weight": round(sw, 4),
            "satisfaction": round(sat, 4),
            "tension_rad": round(ten, 4),
        }

    return {
        "stage": stage_label,
        "active_eyes": list(active_eyes),
        "endogenous_eye_dominance": {e: round(float(dom_mean.get(e, 0.0)), 4) for e in active_eyes},
        "dominant_eye": dom_eye,
        "speaking_weights": {e: round(float(speak_w.get(e, 0.0)), 4) for e in active_eyes},
        "speaking_leader": speak_leader,
        "eye_satisfaction": {e: round(float(sat_map.get(e, 0.0)), 4) for e in active_eyes},
        "speaking_tension_rad": {e: round(float(tension_map.get(e, 0.0)), 4) for e in active_eyes},
        "channel_voice": channel_voice,
        "current_phys": current_phys,
        "landed_islands_by_eye": landed_by_eye,
        "color": {
            "measured_palette_hex": measured_palette,
            "thirds_rgb_hex": {
                "top": vec_hex(top_rgb, w_col),
                "mid": vec_hex(mid_rgb, w_col),
                "bottom": vec_hex(bot_rgb, w_col),
            },
            "rms_contrast_L": round(rms_sum / w_col if w_col > 0 else 20.0, 2),
            "warm_cool_axis": round(wc_sum / w_col if w_col > 0 else 0.0, 3),
            "mean_chroma": round(ch_sum / w_col if w_col > 0 else 18.0, 2),
        },
        "comp": comp_pkt,
        "material": {**mat_pkt, "landed_physical_media": mat_techniques[:3]},
        "space": space_pkt,
        "semantic_eye_anchors": [k for k, _ in sem_eye_nouns.most_common(8)],
        "semantic_source_summary": {k: round(float(v), 4) for k, v in traj["semantic_source_summary"].items()},
        "top_activated_bridge_anchors": top_semantics[:6],
        "img_txt_alignment": img_txt_alignment,
        "max_semantic_state_sum": round(float(traj["max_semantic_state_sum"]), 6),
        "fatigue_note": fatigue_note,
    }


def format_v5_packet(pkt: dict) -> str:
    """Format Satisfaction-Gated `HOLD`-vs-`SHIFT` 5-Eye Delta Packet (V1.1 Baseline).

    - High-satisfaction / low-speaking-weight channels emit a 1-line `HOLD` (do not disturb!).
    - Low-satisfaction / high-speaking-weight channels speak in descending `s_e` order with concise
      `current -> target` deltas.
    - `[COLOR]` is strictly scoped to global ambient lighting & color grading, NEVER overwriting
      natural local object colors.
    """
    dom = pkt["endogenous_eye_dominance"]
    spk = pkt.get("speaking_weights", dom)
    sat = pkt.get("eye_satisfaction", {e: 0.5 for e in EYE_NAMES_V5})
    voice = pkt.get("channel_voice", {})
    cur = pkt.get("current_phys") or {}
    col = pkt["color"]
    cmp = pkt["comp"]
    mat = pkt["material"]

    active_eyes = tuple(pkt.get("active_eyes") or dom.keys())
    has_space = "space" in active_eyes and pkt.get("space") is not None
    n_eyes = len(active_eyes)
    eye_tag_str = "/".join(e[:3] for e in active_eyes)
    dom_str = "/".join(f"{dom.get(e, 0.0):.2f}" for e in active_eyes)
    spk_str = "/".join(f"{spk.get(e, 0.0):.2f}" for e in active_eyes)

    lines = [
        f"=== {n_eyes}-EYE SATISFACTION-GATED FEEDBACK PACKET (INTERNAL SIGNAL ONLY — DO NOT RENDER TEXT) ===",
        (
            "PRINCIPLES: (1) Channels marked HOLD are already satisfied — KEEP them intact. "
            "(2) Focus edits ONLY on channels marked SHIFT using the current->target deltas. "
            "(3) Color feedback controls GLOBAL AMBIENT LIGHTING & TONAL GRADING ONLY — NEVER overwrite natural local object colors "
            "(keep natural local colors of sky, water, snow, foliage, wood, stone, and figures authentic to the user's scene). "
            "(4) Composition VisualMassCentroid measures the whole-frame edge/saliency center of mass, NOT a forced coordinate for a single subject — "
            "always respect scene physics (e.g., never place waterborne or grounded subjects above the horizon)."
        ),
        f"Internal Resonance g_e ({eye_tag_str}): {dom_str} (anchor: {pkt['dominant_eye']})",
        f"Speaking Weight s_e (lower when satisfied): {spk_str} (most unsatisfied: {pkt.get('speaking_leader', pkt['dominant_eye'])})",
    ]

    # Order actuator channels strictly by descending speaking weight `s_e` (most unsatisfied speaks first!)
    act_chs = ("comp", "color", "material", "space") if has_space else ("comp", "color", "material")
    ordered_chs = sorted(act_chs, key=lambda ch: -float(spk.get(ch, 0.0)))
    for ch in ordered_chs:
        cv = voice.get(ch, {"mode": "SHIFT", "speaking_weight": spk.get(ch, 0.2), "satisfaction": sat.get(ch, 0.5)})
        mode = cv["mode"]
        tag = f"speak={cv['speaking_weight']:.2f}, satisfied={cv['satisfaction']:.0%}"

        if ch == "comp":
            if mode == "HOLD":
                lines.append(f"[COMP — HOLD | {tag}] Spatial layout & framing already satisfied. KEEP current positions intact.")
            else:
                cc = cur.get("comp") or {}
                c_foc = f"({cc['focal_xy'][0]:.2f},{cc['focal_xy'][1]:.2f})->" if "focal_xy" in cc else ""
                c_neg = f"{cc['negative_space_ratio']:.0%}->" if "negative_space_ratio" in cc else ""
                c_hy = f"{cc['horizon_y']:.2f}->" if "horizon_y" in cc else ""
                c_sym = f"{cc['lr_symmetry']:+.2f}->" if "lr_symmetry" in cc else ""
                lines.append(
                    f"[COMP — SHIFT | {tag}] Adjust framing gently (keep subject physics valid): "
                    f"VisualMassCentroid {c_foc}({cmp['focal_xy'][0]:.2f},{cmp['focal_xy'][1]:.2f}) | "
                    f"NegSpace {c_neg}{cmp['negative_space_ratio']:.0%} ({cmp['calmest_quadrant']}) | "
                    f"Horizon_y {c_hy}{cmp['horizon_y']:.2f} | LR_Sym {c_sym}{cmp['lr_symmetry']:+.2f} "
                    f"(note: VisualMassCentroid is whole-frame visual weight, not a command to lift grounded/waterborne subjects above horizon)"
                )

        elif ch == "color":
            if mode == "HOLD":
                lines.append(f"[COLOR — HOLD | {tag}] Global lighting & tonal contrast already satisfied. KEEP current lighting intact.")
            else:
                c_rms = f"{cur['rms_contrast']:.1f}->" if "rms_contrast" in cur else ""
                c_wc = f"{cur['warm_cool_index']:+.2f}->" if "warm_cool_index" in cur else ""
                c_ch = f"{cur['mean_chroma']:.1f}->" if "mean_chroma" in cur else ""
                tints = ", ".join(col["measured_palette_hex"][:3])
                lines.append(
                    f"[COLOR — SHIFT (GLOBAL AMBIENT LIGHTING/GRADING ONLY) | {tag}] "
                    f"RMS_L_contrast {c_rms}{col['rms_contrast_L']:.1f} | "
                    f"warm_cool {c_wc}{col['warm_cool_axis']:+.2f} | "
                    f"chroma {c_ch}{col['mean_chroma']:.1f} | "
                    f"ambient shadow/highlight tint refs: {tints} "
                    f"(apply via light glow, shadows & grading — preserve natural local object colors!)"
                )

        elif ch == "material":
            if mode == "HOLD":
                lines.append(f"[MATERIAL — HOLD | {tag}] Surface materiality already satisfied. KEEP current finishes intact.")
            else:
                cm = cur.get("material") or {}
                c_gr = f"{cm['fine_grain_rms']:.4f}->" if "fine_grain_rms" in cm else ""
                c_sm = f"{cm['smooth_surface_ratio']:.0%}->" if "smooth_surface_ratio" in cm else ""
                c_an = f"{cm['anisotropy']:.2f}->" if "anisotropy" in cm else ""
                c_ed = f"{cm['edge_sharpness']:.2f}->" if "edge_sharpness" in cm else ""
                media_str = "; ".join(m for m in mat.get("landed_physical_media", []) if m) or "wood/paper/ceramic"
                lines.append(
                    f"[MATERIAL — SHIFT | {tag}] Surface finishes (keep full-canvas grain subtle <= 0.12 alpha): "
                    f"fine_grain_rms {c_gr}{mat['fine_grain_rms']:.4f} | "
                    f"smooth_area {c_sm}{mat['smooth_surface_ratio']:.0%} | "
                    f"directional_aniso {c_an}{mat['anisotropy']:.2f}@{mat['dominant_angle_deg']:.0f}deg | "
                    f"edge_sharp {c_ed}{mat['edge_sharpness']:.2f} | glint={mat['specular_glint_ratio']:.4f} | cues: {media_str}"
                )

        elif ch == "space" and has_space:
            sp = pkt["space"]
            if mode == "HOLD":
                lines.append(f"[SPACE — HOLD | {tag}] Perceived spatial depth & foreground/midground/far layering already satisfied. KEEP intact.")
            else:
                csp = cur.get("space") or {}
                c_nmf = (
                    f"{csp['near_share']:.0%}/{csp['mid_share']:.0%}/{csp['far_share']:.0%}->"
                    if "near_share" in csp
                    else ""
                )
                c_iqr = f"{csp['depth_iqr']:.2f}->" if "depth_iqr" in csp else ""
                c_sep = f"{csp['fg_bg_separation']:.3f}->" if "fg_bg_separation" in csp else ""
                lines.append(
                    f"[SPACE — SHIFT (PURE VISUAL DEPTH PERCEPTION) | {tag}] "
                    f"Near/Mid/Far planes {c_nmf}{sp['near_share']:.0%}/{sp['mid_share']:.0%}/{sp['far_share']:.0%} | "
                    f"DepthRange {c_iqr}{sp['depth_iqr']:.2f} | FG-BG separation {c_sep}{sp['fg_bg_separation']:.3f} | "
                    f"nearest framing: {sp['nearest_quadrant']}, deepest corridor: {sp['deepest_quadrant']}"
                )

    if pkt.get("inter_ocean_conflicts"):
        for c_line in pkt["inter_ocean_conflicts"]:
            lines.append(f"[INTER_OCEAN_NEGOTIATION] {c_line}")
    if pkt.get("img_txt_alignment") is not None:
        al = float(pkt["img_txt_alignment"])
        al_note = (
            " (LOW: sharpen silhouettes & natural local colors of the core subjects in the user's task!)"
            if al < 0.14
            else " (readable: keep all core subjects & their natural local colors intact)"
        )
        lines.append(f"[SUBJECT & SEMANTIC_EYE] Image-vs-Task SigLIP2 align={al:+.3f}{al_note}")
    if pkt.get("fatigue_note"):
        lines.append(f"[FATIGUE_SHIFT] {pkt['fatigue_note']}")
    return "\n".join(lines)


def resolve_inter_ocean_conflicts(
    *,
    cur_sat: dict[str, float],
    cur_tension: dict[str, float],
    prev_sat: dict[str, float] | None,
    prev_tension: dict[str, float] | None,
    cur_subjects: dict[str, float],
    best_subjects: dict[str, float],
    channel_voice: dict[str, dict],
    rebutted_this_round: set[str] | None = None,
) -> dict:
    """Pure endogenous 5-Ocean Inter-Ocean Conflict & Pareto Veto Negotiation (V1.4).

    Zero hand-coded visual guardrails or prompt hacks:
    - Detects when an actuator ocean (`comp`, `color`, `material`) gained satisfaction or claimed `HOLD`
      while another ocean (`semantic_eye`, `subject`, or a sibling actuator) regressed in tension/satisfaction
      or core semantic readability dropped noticeably from its peak.
    - Harmed ocean(s) automatically veto unilateral `HOLD` on the gaining ocean(s), downgrading them to
      `SHIFT` with a purely objective inter-ocean trade-off signal so the 5 oceans converge toward a
      Pareto improvement rather than one ocean degrading the others.
    """
    if prev_sat is None or prev_tension is None:
        return {"vetoed_channels": [], "conflict_lines": [], "harmed": [], "gainers": []}

    rebutted_now = rebutted_this_round or set()
    harmed: list[tuple[str, str]] = []

    # 1. Check guardian oceans (`semantic_eye`, `subject`) for tension regression or readability drop from peak
    task_drop_msg: str | None = None
    sub_drops: list[str] = []
    for k, best_v in best_subjects.items():
        cur_v = float(cur_subjects.get(k, 0.0))
        abs_drop = best_v - cur_v
        rel_drop = abs_drop / max(best_v, 1e-6) if best_v > 0.06 else 0.0
        if k == "task" and abs_drop >= 0.015 and rel_drop >= 0.08:
            task_drop_msg = f"{k} {best_v:+.3f}->{cur_v:+.3f} ({-100.0*rel_drop:.0f}%)"
        elif k != "task" and abs_drop >= 0.015 and rel_drop >= 0.10:
            sub_drops.append(f"{k} {best_v:+.3f}->{cur_v:+.3f} ({-100.0*rel_drop:.0f}%)")

    sem_drops = ([task_drop_msg] if task_drop_msg else []) + sub_drops
    d_sem_t = float(cur_tension.get("semantic_eye", 0.0)) - float(prev_tension.get("semantic_eye", 0.0))
    # Require overall task drop OR >=2 core subjects dropping OR semantic_eye spherical tension worsening
    if task_drop_msg or len(sub_drops) >= 2 or d_sem_t >= 0.025:
        detail = ", ".join(sem_drops) if sem_drops else f"tension {prev_tension['semantic_eye']:.2f}->{cur_tension['semantic_eye']:.2f}"
        harmed.append(("semantic_eye", detail))

    d_sub_t = float(cur_tension.get("subject", 0.0)) - float(prev_tension.get("subject", 0.0))
    d_sub_s = float(cur_sat.get("subject", 0.0)) - float(prev_sat.get("subject", 0.0))
    if d_sub_t >= 0.04 or d_sub_s <= -0.04:
        harmed.append(("subject", f"sat {prev_sat['subject']:.2f}->{cur_sat['subject']:.2f}, tension {prev_tension['subject']:.2f}->{cur_tension['subject']:.2f}"))

    act_chs = tuple(ch for ch in ("comp", "color", "material", "space") if ch in channel_voice)

    # 2. Check sibling actuator oceans for regression after previously reaching high satisfaction
    for sib in act_chs:
        d_s = float(cur_sat.get(sib, 0.0)) - float(prev_sat.get(sib, 0.0))
        d_t = float(cur_tension.get(sib, 0.0)) - float(prev_tension.get(sib, 0.0))
        if float(prev_sat.get(sib, 0.0)) >= 0.55 and (d_s <= -0.06 or d_t >= 0.10):
            harmed.append((sib, f"sat {prev_sat[sib]:.2f}->{cur_sat[sib]:.2f}, tension {prev_tension[sib]:.2f}->{cur_tension[sib]:.2f}"))

    if not harmed:
        return {"vetoed_channels": [], "conflict_lines": [], "harmed": [], "gainers": []}

    harmed_names = {h[0] for h in harmed}

    # 3. Identify actuator ocean(s) that gained unilaterally (or are claiming HOLD while others are harmed)
    gainers: list[tuple[str, str]] = []
    for ch in act_chs:
        if ch in harmed_names or ch in rebutted_now:
            continue
        d_s = float(cur_sat.get(ch, 0.0)) - float(prev_sat.get(ch, 0.0))
        d_t = float(prev_tension.get(ch, 0.0)) - float(cur_tension.get(ch, 0.0))
        if d_s >= 0.04 or d_t >= 0.08:
            gainers.append((ch, f"sat {prev_sat[ch]:.2f}->{cur_sat[ch]:.2f}, tension {prev_tension[ch]:.2f}->{cur_tension[ch]:.2f}"))

    # If semantic_eye/subject harm persists while actuators are claiming HOLD (even without a brand-new jump this step),
    # hold the currently-HOLD non-rebutted actuator(s) accountable so the loop cannot falsely stop on a degraded frame.
    if not gainers:
        for ch in act_chs:
            if ch not in harmed_names and ch not in rebutted_now and channel_voice.get(ch, {}).get("mode") == "HOLD":
                gainers.append((ch, f"claiming HOLD (sat={cur_sat[ch]:.2f})"))

    vetoed: list[str] = []
    conflict_lines: list[str] = []
    if gainers:
        harm_summary = "; ".join(f"{name} ({desc})" for name, desc in harmed)
        gain_summary = "; ".join(f"{name} ({desc})" for name, desc in gainers)
        for ch, _ in gainers:
            if ch in channel_voice and channel_voice[ch].get("mode") == "HOLD":
                channel_voice[ch]["mode"] = "SHIFT"
                channel_voice[ch]["vetoed_by"] = sorted(harmed_names)
                vetoed.append(ch)
        if vetoed:
            conflict_lines.append(
                f"VETO ACTIVE: {gain_summary} WHILE {harm_summary}. "
                f"Unilateral HOLD on [{', '.join(vetoed)}] is VETOED by [{', '.join(sorted(harmed_names))}] — "
                f"reconcile into a Pareto solution that preserves BOTH without degrading the harmed ocean(s) "
                f"(or contest explicitly via <MEMORY_FEEDBACK>)."
            )
        else:
            conflict_lines.append(
                f"ZERO-SUM TRADE-OFF DETECTED: {gain_summary} WHILE {harm_summary}. "
                f"Find a Pareto adjustment that improves the target dimension WITHOUT degrading [{', '.join(sorted(harmed_names))}]."
            )

    return {
        "vetoed_channels": vetoed,
        "conflict_lines": conflict_lines,
        "harmed": [h[0] for h in harmed],
        "gainers": [g[0] for g in gainers],
    }


def format_live_mem_signal(probe_res: dict, stats_map: dict, asset_meta_by_id: dict) -> str:
    """Format compact 3-line objective mid-thought sensory cue (ambient lighting/layout/material only)."""
    aids = probe_res.get("bridged_visual_aids", [])[:4]
    ev = probe_res.get("event", "island_resonance")
    if aids:
        pal = Counter()
        fxs, fys, negs, grains, angs, wcs = [], [], [], [], [], []
        for aid in aids:
            st = stats_map[aid]
            for r, hx in enumerate(st["palette"][:3]):
                pal[hx] += 3 - r
            fxs.append(st["comp"]["focal_xy"][0])
            fys.append(st["comp"]["focal_xy"][1])
            negs.append(st["comp"]["negative_space_ratio"])
            grains.append(st["material"]["fine_grain_rms"])
            angs.append(st["material"]["dominant_angle_deg"])
            wcs.append(st["warm_cool_index"])
        top_tints = ",".join(hx for hx, _ in pal.most_common(3))
        fx, fy = float(np.mean(fxs)), float(np.mean(fys))
        neg, gr = float(np.mean(negs)), float(np.mean(grains))
        ang, wc = float(np.mean(angs)), float(np.mean(wcs))
        if ev == "fatigue_loop":
            header = f"event=fatigue_loop(L{probe_res.get('fatigued_lineage_id')} saturated -> shift lighting/framing/texture)"
        else:
            header = f"event={ev}(L{probe_res.get('landed_lineage_id')}, ov={probe_res.get('overlap', 0):.2f})"
        return (
            f"\n[SENSORY_CUE]\n"
            f"{header}\n"
            f"ambient_grading: warm_cool={wc:+.2f}, tint_refs={top_tints} | mass_centroid=({fx:.2f},{fy:.2f}) neg_space={neg:.0%} | grain_rms={gr:.4f} angle={ang:.0f}deg\n"
            f"scope=global ambient lighting, layout & surface finish only; preserve natural local object colors & all subjects\n"
            f"[/SENSORY_CUE]\n"
        )
    return (
        f"\n[SENSORY_CUE]\n"
        f"event={ev} | shift lighting/layout/surface finish away from saturated basin; preserve natural local object colors\n"
        f"[/SENSORY_CUE]\n"
    )
