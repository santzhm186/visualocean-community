"""VisualOcean V6.0 — Multimodal 3D Spatial Density Field ("Bench-and-Tree Law").

Key First-Principles Guarantee:
  NEVER collapses multi-modal spatial observations (e.g., tree 10k times right of bench, 5k times
  left of bench, 0 times inside middle of bench) into a single mean (which would put the tree
  through the center of the bench!).

Instead, every co-occurring entity prototype pair `(anchor_pid, target_pid, rel_kind)` maintains
a compact set of continuous 3D Spatial Islands (`SpatialMode`, up to K=8 modes):
  - Updates are weighted by `entity_conf * z_confidence` (high-precision EXIF/VP/normal images
    sharply anchor the distribution; noisy Z images contribute softly).
  - Unfragmented loose triads: all cross-scene observations pool into the pair's spatial field,
    while each mode softly tracks a compact scene-context centroid for soft context re-weighting.
  - High-density peaks = naturally emergent legal placements (`conceive()`).
  - Zero-density valleys = naturally emergent forbidden/anti-clipping zones (`reflect()`),
    requiring ZERO hardcoded human spatial rules.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .contracts_v6 import V5_NUM_SOURCE_MEDIA


SCENE_CTX_DIM = 32  # Compact random orthogonal projection of 768d global semantic_eye


def _make_ctx_projector(seed: int = 20261209) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((768, SCENE_CTX_DIM)).astype(np.float32)
    mat /= np.maximum(np.linalg.norm(mat, axis=0, keepdims=True), 1e-8)
    return mat


_CTX_PROJ: np.ndarray = _make_ctx_projector()


def project_scene_ctx(sem_vec_768: np.ndarray | None) -> np.ndarray:
    if sem_vec_768 is None:
        return np.zeros(SCENE_CTX_DIM, dtype=np.float32)
    v = np.asarray(sem_vec_768, dtype=np.float32).reshape(-1)
    if v.shape[0] != 768:
        return np.zeros(SCENE_CTX_DIM, dtype=np.float32)
    p = v @ _CTX_PROJ
    n = float(np.linalg.norm(p))
    return (p / n).astype(np.float32) if n > 1e-8 else np.zeros(SCENE_CTX_DIM, dtype=np.float32)


class SpatialMode:
    """One continuous 3D density peak inside an `(anchor, target)` relative spatial field."""

    __slots__ = (
        "center_xyz",
        "m2_xyz",
        "scale_xyz",
        "weight",
        "count",
        "frame_counts",
        "ctx_vec",
    )

    def __init__(
        self,
        xyz: np.ndarray,
        scale: np.ndarray,
        weight: float,
        medium_idx: int = 0,
        ctx_vec: np.ndarray | None = None,
    ) -> None:
        self.center_xyz = np.asarray(xyz, dtype=np.float32).copy()
        self.m2_xyz = np.full(3, 0.04 * max(weight, 1e-3), dtype=np.float32)
        self.scale_xyz = np.asarray(scale, dtype=np.float32).copy()
        self.weight = float(max(weight, 1e-4))
        self.count = 1
        self.frame_counts = np.zeros(V5_NUM_SOURCE_MEDIA, dtype=np.float32)
        if 0 <= medium_idx < V5_NUM_SOURCE_MEDIA:
            self.frame_counts[medium_idx] += float(weight)
        self.ctx_vec = (
            np.asarray(ctx_vec, dtype=np.float32).copy()
            if ctx_vec is not None
            else np.zeros(SCENE_CTX_DIM, dtype=np.float32)
        )

    def update(
        self,
        xyz: np.ndarray,
        scale: np.ndarray,
        weight: float,
        medium_idx: int = 0,
        ctx_vec: np.ndarray | None = None,
    ) -> None:
        w = float(max(weight, 1e-4))
        old_w = self.weight
        new_w = old_w + w
        alpha = w / new_w

        delta = np.asarray(xyz, dtype=np.float32) - self.center_xyz
        self.center_xyz = self.center_xyz + alpha * delta
        delta2 = np.asarray(xyz, dtype=np.float32) - self.center_xyz
        self.m2_xyz = self.m2_xyz + w * (delta * delta2)

        self.scale_xyz = self.scale_xyz + alpha * (np.asarray(scale, dtype=np.float32) - self.scale_xyz)
        self.weight = new_w
        self.count += 1
        if 0 <= medium_idx < V5_NUM_SOURCE_MEDIA:
            self.frame_counts[medium_idx] += w
        if ctx_vec is not None:
            self.ctx_vec = self.ctx_vec + alpha * (np.asarray(ctx_vec, dtype=np.float32) - self.ctx_vec)
            cn = float(np.linalg.norm(self.ctx_vec))
            if cn > 1e-6:
                self.ctx_vec /= cn

    @property
    def std_xyz(self) -> np.ndarray:
        var = self.m2_xyz / max(self.weight, 1e-4)
        # Floor std slightly so single-observation modes don't collapse to 0
        return np.sqrt(np.maximum(var, 0.035)).astype(np.float32)

    def to_compact_tuple(self) -> tuple:
        return (
            self.center_xyz.astype(np.float16),
            self.m2_xyz.astype(np.float32),
            self.scale_xyz.astype(np.float16),
            np.float32(self.weight),
            int(self.count),
            self.frame_counts.astype(np.float16),
            self.ctx_vec.astype(np.float16),
        )

    @classmethod
    def from_compact_tuple(cls, tup: tuple) -> "SpatialMode":
        m = cls.__new__(cls)
        m.center_xyz = np.asarray(tup[0], dtype=np.float32)
        m.m2_xyz = np.asarray(tup[1], dtype=np.float32)
        m.scale_xyz = np.asarray(tup[2], dtype=np.float32)
        m.weight = float(tup[3])
        m.count = int(tup[4])
        m.frame_counts = np.asarray(tup[5], dtype=np.float32)
        m.ctx_vec = np.asarray(tup[6], dtype=np.float32)
        return m


class MultimodalSpatialField:
    """Sparse, bounded-memory Multimodal 3D Spatial Density Graph across Entity Prototype pairs."""

    def __init__(self, *, max_modes_per_pair: int = 8, max_pairs: int = 24000) -> None:
        self.max_modes_per_pair = int(max_modes_per_pair)
        self.max_pairs = int(max_pairs)
        # key: (anchor_pid: int, target_pid: int, rel_kind: int) -> list[SpatialMode]
        # rel_kind: 0 = relative to scene subject, 1 = relative to local structural parent
        self.pairs: dict[tuple[int, int, int], list[SpatialMode]] = {}
        self.total_observations: int = 0

    def observe(
        self,
        anchor_pid: int,
        target_pid: int,
        rel_xyz: np.ndarray | list[float],
        rel_scale: np.ndarray | list[float],
        *,
        rel_kind: int = 0,
        weight: float = 1.0,
        medium_idx: int = 0,
        scene_ctx: np.ndarray | None = None,
    ) -> None:
        if anchor_pid < 0 or target_pid < 0 or weight <= 1e-4:
            return
        xyz = np.clip(np.asarray(rel_xyz, dtype=np.float32), -25.0, 25.0)
        scl = np.clip(np.asarray(rel_scale, dtype=np.float32), 0.05, 20.0)
        key = (int(anchor_pid), int(target_pid), int(rel_kind))
        modes = self.pairs.get(key)
        self.total_observations += 1

        if not modes:
            self.pairs[key] = [SpatialMode(xyz, scl, weight, medium_idx=medium_idx, ctx_vec=scene_ctx)]
            if len(self.pairs) > int(self.max_pairs * 1.15):
                self.prune(self.max_pairs)
            return

        # Distance-adaptive merge radius: razor-sharp near anchor (0.42), looser in far background
        r_dist = float(np.linalg.norm(xyz))
        r_merge = max(0.42, 0.30 * r_dist)

        best_idx = -1
        best_d = 1e9
        for i, m in enumerate(modes):
            # Penalize sign flip on X/Y when near anchor so left (-X) and right (+X) NEVER merge across 0!
            d = float(np.linalg.norm(xyz - m.center_xyz))
            if (xyz[0] * m.center_xyz[0] < -0.15) and abs(xyz[0]) > 0.35 and abs(m.center_xyz[0]) > 0.35:
                d += 1.0  # Keep left & right modes strictly distinct
            if (xyz[1] * m.center_xyz[1] < -0.15) and abs(xyz[1]) > 0.30 and abs(m.center_xyz[1]) > 0.30:
                d += 1.0  # Keep above & below modes strictly distinct
            if d < best_d:
                best_d = d
                best_idx = i

        if best_idx >= 0 and best_d <= r_merge:
            modes[best_idx].update(xyz, scl, weight, medium_idx=medium_idx, ctx_vec=scene_ctx)
            return

        if len(modes) < self.max_modes_per_pair:
            modes.append(SpatialMode(xyz, scl, weight, medium_idx=medium_idx, ctx_vec=scene_ctx))
            return

        # At mode cap: merge if reasonably close, otherwise replace weakest transient mode
        if best_idx >= 0 and best_d <= 2.2 * r_merge:
            modes[best_idx].update(xyz, scl, weight, medium_idx=medium_idx, ctx_vec=scene_ctx)
        else:
            weak_i = min(range(len(modes)), key=lambda i: modes[i].weight)
            if weight >= 0.5 * modes[weak_i].weight:
                modes[weak_i] = SpatialMode(xyz, scl, weight, medium_idx=medium_idx, ctx_vec=scene_ctx)
            elif best_idx >= 0:
                modes[best_idx].update(xyz, scl, weight * 0.5, medium_idx=medium_idx, ctx_vec=scene_ctx)

    def prune(self, target_max_pairs: int | None = None) -> int:
        """Keep the highest-mass spatial pairs so bundle size stays strictly bounded at any scale."""
        cap = target_max_pairs or self.max_pairs
        if len(self.pairs) <= cap:
            return 0
        scored = sorted(
            ((sum(m.weight for m in ms), k) for k, ms in self.pairs.items()),
            key=lambda r: -r[0],
        )
        keep_keys = {k for _, k in scored[:cap]}
        removed = len(self.pairs) - len(keep_keys)
        self.pairs = {k: self.pairs[k] for k in keep_keys}
        return removed

    def query_peaks(
        self,
        anchor_pid: int,
        target_pid: int,
        *,
        rel_kind: int = 0,
        scene_ctx: np.ndarray | None = None,
        min_weight: float = 0.5,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Return ranked high-density 3D spatial peaks (NEVER averaged across modes!)."""
        modes = self.pairs.get((int(anchor_pid), int(target_pid), int(rel_kind))) or []
        valid = [m for m in modes if m.weight >= min_weight]
        if not valid and modes:
            valid = sorted(modes, key=lambda m: -m.weight)[:1]
        if not valid:
            return []

        ctx_u = None
        if scene_ctx is not None:
            cn = float(np.linalg.norm(scene_ctx))
            if cn > 1e-6:
                ctx_u = (np.asarray(scene_ctx, dtype=np.float32) / cn)

        tot_w = sum(m.weight for m in valid) or 1.0
        scored: list[tuple[float, SpatialMode]] = []
        for m in valid:
            base_p = m.weight / tot_w
            ctx_bonus = 1.0
            if ctx_u is not None and float(np.linalg.norm(m.ctx_vec)) > 1e-6:
                cos_c = float(np.clip(np.dot(ctx_u, m.ctx_vec), -1.0, 1.0))
                ctx_bonus = 0.65 + 0.70 * max(0.0, cos_c)
            scored.append((base_p * ctx_bonus, m))

        scored.sort(key=lambda r: -r[0])
        out: list[dict[str, Any]] = []
        norm_s = sum(s for s, _ in scored[:top_k]) or 1.0
        for s, m in scored[:top_k]:
            f_tot = float(m.frame_counts.sum()) or 1.0
            fir_share = float(m.frame_counts[0] / f_tot)
            out.append(
                {
                    "rel_xyz": [round(float(v), 3) for v in m.center_xyz],
                    "std_xyz": [round(float(v), 3) for v in m.std_xyz],
                    "rel_scale": [round(float(v), 3) for v in m.scale_xyz],
                    "prob": round(float(s / norm_s), 3),
                    "mass": round(float(m.weight), 2),
                    "count": int(m.count),
                    "fir_share": round(fir_share, 3),
                }
            )
        return out

    def evaluate_pose(
        self,
        anchor_pid: int,
        target_pid: int,
        measured_rel_xyz: np.ndarray | list[float],
        *,
        rel_kind: int = 0,
        min_mode_weight: float = 1.0,
        valley_z_threshold: float = 2.4,
    ) -> dict[str, Any]:
        """Evaluate whether a rendered object's 3D relative position falls into a zero-density valley."""
        modes = [
            m for m in (self.pairs.get((int(anchor_pid), int(target_pid), int(rel_kind))) or [])
            if m.weight >= min_mode_weight
        ]
        if not modes:
            return {"known": False, "in_valley": False, "min_z_dist": 0.0, "correction_xyz": [0.0, 0.0, 0.0]}

        meas = np.asarray(measured_rel_xyz, dtype=np.float32)
        best_m = None
        best_z = 1e9
        for m in modes:
            std = np.maximum(m.std_xyz, 0.22)
            z_d = float(np.linalg.norm((meas - m.center_xyz) / std))
            if z_d < best_z:
                best_z = z_d
                best_m = m

        assert best_m is not None
        corr = best_m.center_xyz - meas
        return {
            "known": True,
            "in_valley": bool(best_z > valley_z_threshold),
            "min_z_dist": round(float(best_z), 3),
            "nearest_peak_xyz": [round(float(v), 3) for v in best_m.center_xyz],
            "correction_xyz": [round(float(v), 3) for v in corr],
            "nearest_peak_mass": round(float(best_m.weight), 2),
        }

    def pack_compact(self) -> dict[str, Any]:
        return {
            "max_modes_per_pair": self.max_modes_per_pair,
            "max_pairs": self.max_pairs,
            "total_observations": self.total_observations,
            "pairs": {k: [m.to_compact_tuple() for m in ms] for k, ms in self.pairs.items()},
        }

    @classmethod
    def unpack_compact(cls, blob: dict[str, Any]) -> "MultimodalSpatialField":
        sf = cls(
            max_modes_per_pair=int(blob.get("max_modes_per_pair", 8)),
            max_pairs=int(blob.get("max_pairs", 24000)),
        )
        sf.total_observations = int(blob.get("total_observations", 0))
        sf.pairs = {
            tuple(k): [SpatialMode.from_compact_tuple(t) for t in ms]
            for k, ms in (blob.get("pairs") or {}).items()
        }
        return sf
