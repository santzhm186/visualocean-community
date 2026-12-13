"""Portable V5 ocean snapshots with full-precision runtime vectors."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import gzip
from itertools import islice
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from .contracts import bootstrap_alpha10_paths
from .dream_ocean import assert_zero_l3_dream_pollution, upgrade_ocean_v5

bootstrap_alpha10_paths()

from v4_ocean_engine import V4DevelopmentalOcean


def _eye_oceans(v4_ocean):
    return {**v4_ocean.ocean.eyes, "semantic": v4_ocean.ocean.semantic}


def _clear_caches(oc):
    oc._invalidate()
    oc._bg_quantiles = None
    oc._clear_fast_caches()


class _ScaledCenter:
    """Pickle a collinear accumulator by magnitude and reconstruct an independent ndarray on read."""

    def __init__(self, center, scale):
        self.center = center
        self.scale = np.float32(scale)

    def __reduce__(self):
        return np.multiply, (self.center, self.scale)


def pack_lightweight_ocean(
    v4_ocean: V4DevelopmentalOcean, out_path: Path | str, *, max_l3_points: int = 3, max_l012_points: int | None = None
) -> dict[str, Any]:
    """Keep lineage state and provenance, compressing vectors to fp16 on a private copy.

    Active tiers (L0-L2) retain all points and obs_ids by default (`max_l012_points=None`) so
    frozen `Island._append` rolling sums remain 100% consistent. Archived L3 islands trim
    `points` and `obs_ids` together with identical indices to preserve 1-to-1 alignment.
    """
    if max_l3_points < 1 or (max_l012_points is not None and max_l012_points < 1):
        raise ValueError("Point caps must be positive.")
    assert_zero_l3_dream_pollution(v4_ocean.ocean)
    packed = deepcopy(v4_ocean)
    upgrade_ocean_v5(packed.ocean)
    # Repeated observations occur across tiers, pending queues and the background reservoir.
    # Pickle can reference identical vectors once. The loader gives mutable sums their own storage.
    pool = {}

    def intern(vector, dtype):
        array = np.asarray(vector, dtype=dtype)
        return pool.setdefault((array.shape, array.dtype, array.tobytes()), array)

    for oc in _eye_oceans(packed).values():
        _clear_caches(oc)
        for tier, layer in enumerate(oc.layers):
            cap = max_l3_points if tier == 3 else max_l012_points
            for isl in layer.values():
                center = np.asarray(isl.center, dtype=np.float64)
                isl.center = intern(center, np.float32)
                points = isl.points
                obs_ids = isl.obs_ids
                trimmed = False
                if cap is not None and len(points) > cap:
                    points = list(points[-cap:])
                    if len(obs_ids) == len(isl.points):
                        obs_ids = list(obs_ids[-cap:])
                    trimmed = True
                isl.points = [intern(p, np.float16) for p in points]
                isl.obs_ids = list(obs_ids)
                if isl._sum is not None:
                    if trimmed:
                        if tier == 3:
                            isl._sum = _ScaledCenter(isl.center, float(len(isl.points)))
                        else:
                            isl._sum = np.sum([np.asarray(p, dtype=np.float32) for p in isl.points], axis=0)
                    else:
                        magnitude = float(np.linalg.norm(isl._sum))
                        if np.allclose(isl._sum, center * magnitude, rtol=1e-7, atol=1e-12):
                            isl._sum = _ScaledCenter(isl.center, magnitude)
                        else:
                            isl._sum = intern(isl._sum, np.float32)
                isl._pending = [(oid, intern(p, np.float16)) for oid, p in isl._pending]
        recent = islice(oc._background, max(0, len(oc._background) - 512), None)
        oc._background = deque(
            ((oid, lid, intern(p, np.float16)) for oid, lid, p in recent),
            maxlen=oc._background.maxlen,
        )
    if hasattr(packed.ocean, "_v5_bg_dist_cache"):
        packed.ocean._v5_bg_dist_cache.clear()
    packed._v5_compact_fp16 = packed.ocean._v5_compact_fp16 = True
    audit = assert_zero_l3_dream_pollution(packed.ocean)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wb") as stream:
        pickle.dump(packed, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return {"ocean_mb": path.stat().st_size / 1_000_000, "l3_audit": audit}


def load_v5_ocean(path: Path | str) -> V4DevelopmentalOcean:
    """Open a full or compact snapshot and restore frozen-kernel arithmetic and the dream firewall."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            loaded = pickle.load(stream)
    else:
        loaded = V4DevelopmentalOcean.load(path)
    upgrade_ocean_v5(loaded.ocean)
    for oc in _eye_oceans(loaded).values():
        _clear_caches(oc)
        for layer in oc.layers:
            for isl in layer.values():
                isl.center = np.asarray(isl.center, dtype=np.float64)
                if isl._sum is not None:
                    isl._sum = np.asarray(isl._sum, dtype=np.float64)
                isl.points = [np.asarray(p, dtype=np.float64) for p in isl.points]
                isl._pending = [(oid, np.asarray(p, dtype=np.float64)) for oid, p in isl._pending]
        oc._background = deque(
            ((oid, lid, np.asarray(p, dtype=np.float64)) for oid, lid, p in oc._background),
            maxlen=oc._background.maxlen,
        )
    return loaded


def verify_lightweight_equivalence(
    orig_ocean: V4DevelopmentalOcean, loaded_ocean: V4DevelopmentalOcean
) -> dict[str, Any]:
    """Check every lineage and center in all visual eyes and the auxiliary semantic ocean."""
    assert_zero_l3_dream_pollution(orig_ocean.ocean)
    audit = assert_zero_l3_dream_pollution(loaded_ocean.ocean)
    before, after = _eye_oceans(orig_ocean), _eye_oceans(loaded_ocean)
    if before.keys() != after.keys():
        raise ValueError("Eye names differ after reload.")
    max_error = 0.0
    counts = {}
    for name, src in before.items():
        dst = after[name]
        if src._depth[3] != dst._depth[3]:
            raise ValueError(f"{name} L3 depth changed")
        counts[name] = []
        for tier in range(4):
            left, right = src.layers[tier], dst.layers[tier]
            if left.keys() != right.keys():
                raise ValueError(f"{name} L{tier} lineage IDs changed")
            counts[name].append(len(left))
            for lid, isl in left.items():
                dst_isl = right[lid]
                n_pts = len(dst_isl.points)
                if len(dst_isl.obs_ids) < n_pts:
                    raise ValueError(f"{name} L{tier} lineage {lid} fewer obs_ids than points")
                if len(isl.obs_ids) == len(isl.points) and len(dst_isl.obs_ids) != n_pts:
                    raise ValueError(f"{name} L{tier} lineage {lid} 1-to-1 points/obs_ids alignment broken")
                if n_pts > 0 and dst_isl.obs_ids[-n_pts:] != isl.obs_ids[-n_pts:]:
                    raise ValueError(f"{name} L{tier} lineage {lid} tail obs_ids alignment mismatch")
                a, b = (np.asarray(v, dtype=np.float64) for v in (isl.center, dst_isl.center))
                if np.array_equal(a, b):
                    continue
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                error = abs(1.0 - np.dot(a, b) / norm) if norm else 1.0
                if not error < 1e-4:
                    raise ValueError(f"{name} L{tier} lineage {lid} center cosine error {error}")
                max_error = max(max_error, float(error))
    return {"ok": True, "l3_depth_equal": True, "lineage_counts": counts,
            "max_center_cosine_error": max_error, "l3_audit": audit}
