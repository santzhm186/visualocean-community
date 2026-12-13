"""VisualOcean V6.2.2 — 100% Pickle-Free Pure-Data Bundle Serialization (`safetensors` + `json.gz`).

Replaces Python `pickle` in portable character bundles without touching any of the five
SHA-256 frozen core files (`ocean_kernel.py`, `dual_ocean.py`, `memory_v4.py`,
`pelican_svg_trial/damped_dual_ocean.py`, `phase2/multi_eye_ocean.py`).

Every persisted file in a safe V6 bundle is either:
  - UTF-8 JSON (gzip-compressed with a strict decompressed-size cap), or
  - `safetensors` binary tensor storage (zero arbitrary code execution).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
import gzip
from itertools import islice
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_np

from v5.contracts import bootstrap_alpha10_paths
from v5.dream_ocean import V5MultiEyeAdaptiveOcean, assert_zero_l3_dream_pollution, upgrade_ocean_v5

bootstrap_alpha10_paths()

from dual_ocean import AdaptiveParams, DualParams
from five_eye_ocean_v5 import EqualizedFiveOcean
from multi_eye_ocean import MultiEyeParams, _SemanticFatigue, _SemanticObservation
from ocean_kernel import Island, KernelParams
from v4_ocean_engine import V4DevelopmentalOcean

from .contracts_v6 import V6_VERSION

BUNDLE_FORMAT_V1 = "v6_safetensors_v1"

SAFE_SCENE_JSON = "v6_scene_ocean.json.gz"
SAFE_SCENE_TENSORS = "v6_scene_ocean.safetensors"
SAFE_ENTITY_JSON = "v6_entity_spatial.json.gz"
SAFE_ENTITY_TENSORS = "v6_entity_spatial.safetensors"
SAFE_BCHAIN_TENSORS = "v6_bchain_fp16.safetensors"

SAFE_OCEAN_FILES: tuple[str, ...] = (
    SAFE_SCENE_JSON,
    SAFE_SCENE_TENSORS,
    SAFE_ENTITY_JSON,
    SAFE_ENTITY_TENSORS,
)
SAFE_BUNDLE_FILES: tuple[str, ...] = SAFE_OCEAN_FILES + (SAFE_BCHAIN_TENSORS,)

LEGACY_OCEAN_FILES: tuple[str, ...] = (
    "v6_scene_ocean.pkl.gz",
    "v6_entity_spatial.pkl.gz",
)
LEGACY_BUNDLE_FILES: tuple[str, ...] = LEGACY_OCEAN_FILES + ("v6_bchain_fp16.pt",)

MAX_DECOMPRESSED_JSON_BYTES: int = 256 * 1024 * 1024


def has_safe_ocean_files(bundle_dir: Path | str) -> bool:
    bdir = Path(bundle_dir)
    return all((bdir / name).is_file() for name in SAFE_OCEAN_FILES)


def has_safe_bundle(bundle_dir: Path | str) -> bool:
    bdir = Path(bundle_dir)
    return all((bdir / name).is_file() for name in SAFE_BUNDLE_FILES)


def has_legacy_pickle_bundle(bundle_dir: Path | str) -> bool:
    bdir = Path(bundle_dir)
    return any((bdir / name).is_file() for name in LEGACY_OCEAN_FILES)


def _write_json_gz(path: Path, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=5) as fh:
        fh.write(raw)


def _read_json_gz(path: Path, *, max_bytes: int = MAX_DECOMPRESSED_JSON_BYTES) -> dict[str, Any]:
    chunks: list[bytes] = []
    total = 0
    with gzip.open(path, "rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise ValueError(f"Decompressed JSON exceeds {max_bytes} byte safety limit: {path.name}")
            chunks.append(block)
    obj = json.loads(b"".join(chunks).decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return obj


def _load_safetensors_np(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="numpy") as fh:
        meta = dict(fh.metadata() or {})
        for key in fh.keys():
            tensors[key] = fh.get_tensor(key)
    return tensors, meta


class _StringTable:
    """Compact string interning table for deduplicating observation IDs across eyes."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self._index: dict[str, int] = {}

    def intern(self, text: str) -> int:
        idx = self._index.get(text)
        if idx is None:
            idx = len(self.items)
            self.items.append(text)
            self._index[text] = idx
        return idx


class _VectorPool:
    """Deduplicated contiguous tensor pool for a single vector dimension and dtype."""

    def __init__(self, dim: int, dtype: np.dtype) -> None:
        self.dim = int(dim)
        self.dtype = np.dtype(dtype)
        self._rows: list[np.ndarray] = []
        self._index: dict[bytes, int] = {}

    def intern(self, vec: Any) -> int:
        arr = np.ascontiguousarray(vec, dtype=self.dtype).reshape(self.dim)
        key = arr.tobytes()
        idx = self._index.get(key)
        if idx is None:
            idx = len(self._rows)
            self._rows.append(arr)
            self._index[key] = idx
        return idx

    def to_array(self) -> np.ndarray | None:
        if not self._rows:
            return None
        return np.ascontiguousarray(np.stack(self._rows, axis=0), dtype=self.dtype)


def _kernel_params_to_dict(kp: KernelParams) -> dict[str, Any]:
    raw = asdict(kp)
    for k in ("caps", "mass_thresholds", "activity_thresholds", "fatigue_kappa", "ring_depth_weights"):
        raw[k] = list(raw[k])
    return raw


def _kernel_params_from_dict(raw: dict[str, Any]) -> KernelParams:
    data = dict(raw)
    for k in ("caps", "mass_thresholds", "activity_thresholds", "fatigue_kappa", "ring_depth_weights"):
        if k in data:
            data[k] = tuple(data[k])
    return KernelParams(**data)


def _adaptive_params_from_dict(raw: dict[str, Any]) -> AdaptiveParams:
    return AdaptiveParams(**dict(raw))


def _multi_eye_params_to_dict(mp: MultiEyeParams) -> dict[str, Any]:
    return {
        "dual": {
            "kernel": _kernel_params_to_dict(mp.dual.kernel),
            "cross_gain": float(mp.dual.cross_gain),
            "deep_cross_boost": float(mp.dual.deep_cross_boost),
            "cross_decay": float(mp.dual.cross_decay),
            "sem_ring_hop_gain": float(mp.dual.sem_ring_hop_gain),
            "cross_edge_increment": float(mp.dual.cross_edge_increment),
            "sem_fatigue_on_cross": float(mp.dual.sem_fatigue_on_cross),
            "sem_state_decay": float(mp.dual.sem_state_decay),
        },
        "eye_dominance_gamma": float(mp.eye_dominance_gamma),
        "eye_dominance_inertia": float(mp.eye_dominance_inertia),
        "cross_resonance_gain": float(mp.cross_resonance_gain),
        "eye_fatigue_on_dominant": float(mp.eye_fatigue_on_dominant),
        "text_prior_alpha": float(mp.text_prior_alpha),
    }


def _multi_eye_params_from_dict(raw: dict[str, Any]) -> MultiEyeParams:
    d_raw = dict(raw["dual"])
    kp = _kernel_params_from_dict(d_raw.pop("kernel"))
    dp = DualParams(kernel=kp, **d_raw)
    return MultiEyeParams(
        dual=dp,
        eye_dominance_gamma=float(raw["eye_dominance_gamma"]),
        eye_dominance_inertia=float(raw["eye_dominance_inertia"]),
        cross_resonance_gain=float(raw["cross_resonance_gain"]),
        eye_fatigue_on_dominant=float(raw["eye_fatigue_on_dominant"]),
        text_prior_alpha=float(raw["text_prior_alpha"]),
    )


# ---------------------------------------------------------------------------
# Level 1 Scene Ocean (`V4DevelopmentalOcean` + `EqualizedFiveOcean`)
# ---------------------------------------------------------------------------
def save_scene_ocean_safe(
    v4_ocean: V4DevelopmentalOcean,
    bundle_dir: Path | str,
    *,
    max_l3_points: int = 2,
    max_l012_points: int = 4,
) -> dict[str, Any]:
    """Serialize `V4DevelopmentalOcean` into `v6_scene_ocean.json.gz` + `v6_scene_ocean.safetensors`."""
    if max_l3_points < 1 or (max_l012_points is not None and max_l012_points < 1):
        raise ValueError("Point caps must be positive.")
    upgrade_ocean_v5(v4_ocean.ocean)
    audit = assert_zero_l3_dream_pollution(v4_ocean.ocean)

    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    strings = _StringTable()
    tensors: dict[str, np.ndarray] = {}

    oc_root = v4_ocean.ocean
    all_eyes = {**oc_root.eyes, "semantic": oc_root.semantic}
    eyes_meta: dict[str, Any] = {}

    for eye_name, eye in all_eyes.items():
        pool32 = _VectorPool(eye.d, np.float32)
        pool16 = _VectorPool(eye.d, np.float16)
        layers_json: list[list[Any]] = []
        for tier, layer in enumerate(eye.layers):
            cap = max_l3_points if tier == 3 else max_l012_points
            layer_rows: list[Any] = []
            for lid, isl in layer.items():
                center64 = np.asarray(isl.center, dtype=np.float64)
                c_idx = pool32.intern(center64)
                pts = isl.points
                oids = isl.obs_ids
                trimmed = False
                if cap is not None and len(pts) > cap:
                    pts = list(pts[-cap:])
                    if len(oids) == len(isl.points):
                        oids = list(oids[-cap:])
                    trimmed = True
                pt_idxs = [pool16.intern(p) for p in pts]
                oid_idxs = [strings.intern(str(o)) for o in oids]
                pend_rows = [[strings.intern(str(o)), pool16.intern(p)] for o, p in isl._pending]

                sum_spec: Any = None
                if isl._sum is not None:
                    if trimmed:
                        if tier == 3:
                            sum_spec = ["scaled", c_idx, float(len(pts))]
                        else:
                            s_vec = np.sum([np.asarray(p, dtype=np.float32) for p in pts], axis=0)
                            sum_spec = ["vec", pool32.intern(s_vec)]
                    else:
                        s64 = np.asarray(isl._sum, dtype=np.float64)
                        mag = float(np.linalg.norm(s64))
                        if np.allclose(s64, center64 * mag, rtol=1e-7, atol=1e-12):
                            sum_spec = ["scaled", c_idx, mag]
                        else:
                            sum_spec = ["vec", pool32.intern(s64)]

                layer_rows.append(
                    [
                        int(lid),
                        int(isl.island_id),
                        c_idx,
                        sum_spec,
                        pt_idxs,
                        oid_idxs,
                        pend_rows,
                        int(isl.contact_count),
                        float(isl.heat),
                        float(isl.fatigue),
                        int(isl.last_step),
                        int(isl.created_step),
                    ]
                )
            layers_json.append(layer_rows)

        recent_bg = list(islice(eye._background, max(0, len(eye._background) - 512), None))
        bg_rows = [[strings.intern(str(oid)), int(lid), pool16.intern(vec)] for oid, lid, vec in recent_bg]

        arr32 = pool32.to_array()
        if arr32 is not None:
            tensors[f"eye.{eye_name}.f32"] = arr32
        arr16 = pool16.to_array()
        if arr16 is not None:
            tensors[f"eye.{eye_name}.f16"] = arr16

        eyes_meta[eye_name] = {
            "d": int(eye.d),
            "params": _kernel_params_to_dict(eye.params),
            "adaptive": asdict(eye.adaptive),
            "use_local_scale": bool(eye.use_local_scale),
            "step": int(eye.step),
            "bg_version": int(eye.bg_version),
            "next_lineage": int(eye._next_lineage),
            "next_obs": int(eye._next_obs),
            "obs_ids": sorted(strings.intern(str(o)) for o in eye._obs_ids),
            "fatigue": [[int(k), float(v)] for k, v in eye._fatigue.items()],
            "depth": [[[int(k), int(v)] for k, v in d.items()] for d in eye._depth],
            "ring_edges": [[int(a), int(b), float(w)] for (a, b), w in eye.ring_edges.items()],
            "recent": [int(x) for x in eye._recent],
            "background": bg_rows,
            "layers": layers_json,
            "dream_lineages": sorted(int(x) for x in getattr(eye, "_dream_lineages", ())),
            "dream_resonance_hits": [[int(k), int(v)] for k, v in getattr(eye, "_dream_resonance_hits", {}).items()],
            "dream_total_writes": int(getattr(eye, "_dream_total_writes", 0)),
            "dream_total_promoted_l2": int(getattr(eye, "_dream_total_promoted_l2", 0)),
            "dream_total_dropped": int(getattr(eye, "_dream_total_dropped", 0)),
        }

    sem_dim = int(oc_root.semantic.d)
    hist_pool = _VectorPool(sem_dim, np.float16)
    sem_hist_json: list[Any] = []
    for ev in oc_root._semantic_history:
        if isinstance(ev, int):
            sem_hist_json.append(["step", int(ev)])
        elif isinstance(ev, _SemanticObservation):
            sem_hist_json.append(
                [
                    "obs",
                    int(ev.step),
                    int(ev.lineage),
                    strings.intern(str(ev.obs_id)),
                    hist_pool.intern(ev.vector),
                    ev.label,
                    str(ev.source),
                ]
            )
        elif isinstance(ev, _SemanticFatigue):
            sem_hist_json.append(["fat", int(ev.lineage), float(ev.increment)])
    hist_arr = hist_pool.to_array()
    if hist_arr is not None:
        tensors["sem_history.f16"] = hist_arr

    text_records_json: dict[str, Any] = {}
    for doc_id, rec in oc_root.text_records.items():
        text_records_json[str(doc_id)] = {
            "doc_id": str(rec["doc_id"]),
            "source": str(rec["source"]),
            "step": int(rec["step"]),
            "alpha": float(rec["alpha"]),
            "sem_ids": [int(x) for x in rec["sem_ids"]],
            "obs_ids": [strings.intern(str(o)) for o in rec["obs_ids"]],
            "edge_increments": [[int(a), int(b), float(w)] for (a, b), w in rec["edge_increments"].items()],
        }

    # Ensure safetensors always has at least one tensor (even for a brand-new empty ocean)
    if not tensors:
        tensors["_empty"] = np.zeros((1,), dtype=np.uint8)

    payload = {
        "format": BUNDLE_FORMAT_V1,
        "version": V6_VERSION,
        "v4": {
            "branch_id": str(v4_ocean.branch_id),
            "global_month": int(v4_ocean.global_month),
            "stage_month": str(v4_ocean.stage_month),
            "total_impressions": int(v4_ocean.total_impressions),
            "delta_n_counter": int(v4_ocean.delta_n_counter),
            "cold_pool_sealed": bool(v4_ocean.cold_pool_sealed),
            "visual_history": [
                [strings.intern(str(aid)), int(gm), int(med), bool(is_cold)]
                for aid, gm, med, is_cold in v4_ocean.visual_history
            ],
            "cold_pool_lineages": {
                str(k): sorted(int(x) for x in v) for k, v in v4_ocean.cold_pool_lineages.items()
            },
            "month_logs": list(v4_ocean.month_logs),
        },
        "ocean": {
            "params": _multi_eye_params_to_dict(oc_root.params),
            "eye_names": list(oc_root.eye_names),
            "cross_edges": {
                str(eye): [[int(v), int(s), float(w)] for (v, s), w in edges.items()]
                for eye, edges in oc_root.cross_edges.items()
            },
            "visual_labels": {
                str(eye): [[int(lid), list(lbls)] for lid, lbls in m.items()]
                for eye, m in oc_root.visual_labels.items()
            },
            "semantic_labels": [[int(lid), list(lbls)] for lid, lbls in oc_root.semantic_labels.items()],
            "semantic_edge_sources": [
                [int(a), int(b), {str(sk): float(sv) for sk, sv in sdict.items()}]
                for (a, b), sdict in oc_root.semantic_edge_sources.items()
            ],
            "semantic_node_sources": [
                [int(lid), {str(sk): int(sv) for sk, sv in sdict.items()}]
                for lid, sdict in oc_root.semantic_node_sources.items()
            ],
            "text_records": text_records_json,
            "ablated_eyes": sorted(str(e) for e in oc_root.ablated_eyes),
            "visual_ring": [[int(a), int(b), float(w)] for (a, b), w in oc_root._visual_ring.items()],
            "text_ring": [[int(a), int(b), list(docs)] for (a, b), docs in oc_root._text_ring.items()],
            "semantic_history": sem_hist_json,
            "step": int(oc_root._step),
            "next_obs": int(oc_root._next_obs),
            "next_doc": int(oc_root._next_doc),
            "image_ids": sorted(strings.intern(str(o)) for o in oc_root._image_ids),
            "eyes": eyes_meta,
        },
        "strings": strings.items,
    }

    json_path = bdir / SAFE_SCENE_JSON
    st_path = bdir / SAFE_SCENE_TENSORS
    _write_json_gz(json_path, payload)
    save_safetensors_np(tensors, str(st_path), metadata={"format": BUNDLE_FORMAT_V1, "version": V6_VERSION})
    total_mb = (json_path.stat().st_size + st_path.stat().st_size) / 1_000_000
    return {"ocean_mb": round(total_mb, 2), "l3_audit": audit}


def load_scene_ocean_safe(bundle_dir: Path | str) -> V4DevelopmentalOcean:
    """Reconstruct `V4DevelopmentalOcean` cleanly from `v6_scene_ocean.json.gz` + `.safetensors`."""
    bdir = Path(bundle_dir)
    payload = _read_json_gz(bdir / SAFE_SCENE_JSON)
    if payload.get("format") != BUNDLE_FORMAT_V1:
        raise ValueError(f"Unsupported scene ocean format: {payload.get('format')!r}")
    tensors, _ = _load_safetensors_np(bdir / SAFE_SCENE_TENSORS)
    strings: list[str] = payload["strings"]
    oc_meta = payload["ocean"]
    eyes_meta = oc_meta["eyes"]

    eye_names = list(oc_meta["eye_names"])
    eye_dims = {e: int(eyes_meta[e]["d"]) for e in eye_names}
    d_s = int(eyes_meta["semantic"]["d"])
    mp = _multi_eye_params_from_dict(oc_meta["params"])
    eye_kps = {e: _kernel_params_from_dict(eyes_meta[e]["params"]) for e in eye_names}
    eye_ads = {e: _adaptive_params_from_dict(eyes_meta[e]["adaptive"]) for e in eye_names}
    sem_kp = _kernel_params_from_dict(eyes_meta["semantic"]["params"])
    sem_ad = _adaptive_params_from_dict(eyes_meta["semantic"]["adaptive"])

    ocean = EqualizedFiveOcean(
        eye_dims,
        d_s,
        params=mp,
        eye_adaptive=eye_ads,
        semantic_adaptive=sem_ad,
        eye_kernel_params=eye_kps,
        semantic_kernel_params=sem_kp,
    )
    upgrade_ocean_v5(ocean)

    all_eyes: dict[str, V5MultiEyeAdaptiveOcean] = {**ocean.eyes, "semantic": ocean.semantic}
    for eye_name, eye in all_eyes.items():
        em = eyes_meta[eye_name]
        f32_pool = tensors.get(f"eye.{eye_name}.f32")
        f16_pool = tensors.get(f"eye.{eye_name}.f16")
        f32_f64 = f32_pool.astype(np.float64) if f32_pool is not None else None
        f16_f64 = f16_pool.astype(np.float64) if f16_pool is not None else None

        eye.use_local_scale = bool(em["use_local_scale"])
        eye.step = int(em["step"])
        eye.bg_version = int(em["bg_version"])
        eye._next_lineage = int(em["next_lineage"])
        eye._next_obs = int(em["next_obs"])
        eye._obs_ids = {strings[i] for i in em["obs_ids"]}
        eye._fatigue = {int(k): float(v) for k, v in em["fatigue"]}
        eye._depth = tuple({int(k): int(v) for k, v in d} for d in em["depth"])
        eye.ring_edges = {(int(a), int(b)): float(w) for a, b, w in em["ring_edges"]}
        eye._recent = deque((int(x) for x in em["recent"]), maxlen=max(0, eye.params.ring_window - 1))
        eye._background = deque(
            (
                (strings[oid_i], int(lid), f16_f64[vec_i].copy())
                for oid_i, lid, vec_i in em["background"]
            ),
            maxlen=eye.params.background_cap,
        )

        layers_list: list[dict[int, Island]] = []
        for tier_rows in em["layers"]:
            lmap: dict[int, Island] = {}
            for row in tier_rows:
                lid, island_id, c_idx, sum_spec, pt_idxs, oid_idxs, pend_rows, cc, heat, fat, last_s, cre_s = row
                center = f32_f64[c_idx].copy()
                if sum_spec is None:
                    sum_arr = None
                elif sum_spec[0] == "scaled":
                    sum_arr = (f32_f64[int(sum_spec[1])] * float(sum_spec[2])).astype(np.float64, copy=True)
                else:
                    sum_arr = f32_f64[int(sum_spec[1])].copy()
                pts = [f16_f64[i].copy() for i in pt_idxs]
                oids = [strings[i] for i in oid_idxs]
                pend = [(strings[o_i], f16_f64[v_i].copy()) for o_i, v_i in pend_rows]
                isl = Island(
                    island_id=int(island_id),
                    points=pts,
                    obs_ids=oids,
                    center=center,
                    contact_count=int(cc),
                    heat=float(heat),
                    fatigue=float(fat),
                    last_step=int(last_s),
                    created_step=int(cre_s),
                    _pending=pend,
                    _sum=sum_arr,
                )
                lmap[int(lid)] = isl
            layers_list.append(lmap)
        eye.layers = tuple(layers_list)

        eye._dream_lineages = {int(x) for x in em.get("dream_lineages", ())}
        eye._dream_resonance_hits = {int(k): int(v) for k, v in em.get("dream_resonance_hits", ())}
        eye._dream_total_writes = int(em.get("dream_total_writes", 0))
        eye._dream_total_promoted_l2 = int(em.get("dream_total_promoted_l2", 0))
        eye._dream_total_dropped = int(em.get("dream_total_dropped", 0))
        eye._invalidate()
        eye._bg_quantiles = None
        eye._clear_fast_caches()

    ocean.cross_edges = {
        str(eye): {(int(v), int(s)): float(w) for v, s, w in rows}
        for eye, rows in oc_meta["cross_edges"].items()
    }
    ocean.visual_labels = {
        str(eye): {int(lid): list(lbls) for lid, lbls in rows}
        for eye, rows in oc_meta["visual_labels"].items()
    }
    ocean.semantic_labels = {int(lid): list(lbls) for lid, lbls in oc_meta["semantic_labels"]}
    ocean.semantic_edge_sources = {
        (int(a), int(b)): {str(sk): float(sv) for sk, sv in sdict.items()}
        for a, b, sdict in oc_meta["semantic_edge_sources"]
    }
    ocean.semantic_node_sources = {
        int(lid): {str(sk): int(sv) for sk, sv in sdict.items()}
        for lid, sdict in oc_meta["semantic_node_sources"]
    }
    ocean.text_records = {}
    for doc_id, rec in oc_meta["text_records"].items():
        ocean.text_records[str(doc_id)] = {
            "doc_id": str(rec["doc_id"]),
            "source": str(rec["source"]),
            "step": int(rec["step"]),
            "alpha": float(rec["alpha"]),
            "sem_ids": [int(x) for x in rec["sem_ids"]],
            "obs_ids": [strings[i] for i in rec["obs_ids"]],
            "edge_increments": {(int(a), int(b)): float(w) for a, b, w in rec["edge_increments"]},
        }
    ocean.ablated_eyes = {str(e) for e in oc_meta["ablated_eyes"]}
    ocean._visual_ring = {(int(a), int(b)): float(w) for a, b, w in oc_meta["visual_ring"]}
    ocean._text_ring = {(int(a), int(b)): list(docs) for a, b, docs in oc_meta["text_ring"]}

    hist_pool = tensors.get("sem_history.f16")
    hist_f64 = hist_pool.astype(np.float64) if hist_pool is not None else None
    sem_hist: list[Any] = []
    for item in oc_meta["semantic_history"]:
        kind = item[0]
        if kind == "step":
            sem_hist.append(int(item[1]))
        elif kind == "obs":
            sem_hist.append(
                _SemanticObservation(
                    step=int(item[1]),
                    lineage=int(item[2]),
                    obs_id=strings[int(item[3])],
                    vector=hist_f64[int(item[4])].copy(),
                    label=item[5],
                    source=str(item[6]),
                )
            )
        elif kind == "fat":
            sem_hist.append(_SemanticFatigue(lineage=int(item[1]), increment=float(item[2])))
    ocean._semantic_history = sem_hist
    ocean._step = int(oc_meta["step"])
    ocean._next_obs = int(oc_meta["next_obs"])
    ocean._next_doc = int(oc_meta["next_doc"])
    ocean._image_ids = {strings[i] for i in oc_meta["image_ids"]}
    ocean._v5_compact_fp16 = True

    v4_meta = payload["v4"]
    v4 = V4DevelopmentalOcean(
        ocean,
        branch_id=str(v4_meta["branch_id"]),
        global_month=int(v4_meta["global_month"]),
        stage_month=str(v4_meta["stage_month"]),
    )
    v4.total_impressions = int(v4_meta["total_impressions"])
    v4.delta_n_counter = int(v4_meta["delta_n_counter"])
    v4.cold_pool_sealed = bool(v4_meta["cold_pool_sealed"])
    v4.visual_history = [
        (strings[int(aid_i)], int(gm), int(med), bool(is_cold))
        for aid_i, gm, med, is_cold in v4_meta["visual_history"]
    ]
    v4.cold_pool_lineages = {
        str(k): {int(x) for x in v} for k, v in v4_meta["cold_pool_lineages"].items()
    }
    v4.month_logs = list(v4_meta["month_logs"])
    v4._v5_compact_fp16 = True
    return v4


# ---------------------------------------------------------------------------
# Level 2 Entity Prototype Ocean + Spatial Field + Island Stats
# ---------------------------------------------------------------------------
def save_entity_spatial_safe(v6_ocean: Any, bundle_dir: Path | str) -> float:
    """Serialize Level 2 entity prototypes, 3D spatial field, and island stats to safetensors + json.gz."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}

    # 1. EntityPrototypeOcean
    eo = v6_ocean.entity_ocean
    plist = list(eo.prototypes.values())
    ent_meta: dict[str, Any] = {
        "merge_cos_threshold": float(eo.merge_cos_threshold),
        "max_prototypes": int(eo.max_prototypes),
        "l3_seal_min_mass": float(eo.l3_seal_min_mass),
        "l2_promote_min_mass": float(eo.l2_promote_min_mass),
        "next_pid": int(eo._next_pid),
        "cold_pool_sealed": bool(eo.cold_pool_sealed),
        "l3_sealed_pids": sorted(int(x) for x in eo.l3_sealed_pids),
        "total_entity_impressions": int(eo.total_entity_impressions),
        "dream_total_writes": int(eo.dream_total_writes),
        "dream_total_promoted_l2": int(eo.dream_total_promoted_l2),
        "dream_total_dropped": int(eo.dream_total_dropped),
        "count": len(plist),
        "meta_rows": [
            [
                int(p.pid),
                int(p.tier),
                bool(p.l3_sealed),
                bool(p.is_dream),
                int(p.dream_hits),
                int(p.count),
                int(p.last_month),
                {str(k): float(v) for k, v in p.label_counts.items()},
                [[int(k), float(v)] for k, v in p.palette_bins.items()],
            ]
            for p in plist
        ],
    }
    if plist:
        tensors["ent.sem"] = np.ascontiguousarray(np.stack([p.sem_center for p in plist], axis=0), dtype=np.float16)
        tensors["ent.shape"] = np.ascontiguousarray(np.stack([p.shape_center for p in plist], axis=0), dtype=np.float16)
        tensors["ent.opt"] = np.ascontiguousarray(np.stack([p.opt_center for p in plist], axis=0), dtype=np.float16)
        tensors["ent.scalars"] = np.ascontiguousarray(
            np.array(
                [[p.mass, p.z_mass, p.heat, p.fatigue, p.chroma_mean, p.warm_cool_mean, p.stuff_weight] for p in plist],
                dtype=np.float32,
            )
        )
        tensors["ent.tier_counts"] = np.ascontiguousarray(np.stack([p.tier_counts for p in plist], axis=0), dtype=np.int32)
        tensors["ent.frame_counts"] = np.ascontiguousarray(np.stack([p.frame_counts for p in plist], axis=0), dtype=np.float16)
        tensors["ent.size_3d_mean"] = np.ascontiguousarray(np.stack([p.size_3d_mean for p in plist], axis=0), dtype=np.float16)
        tensors["ent.size_3d_m2"] = np.ascontiguousarray(np.stack([p.size_3d_m2 for p in plist], axis=0), dtype=np.float32)
        tensors["ent.pbr_mean"] = np.ascontiguousarray(np.stack([p.pbr_mean for p in plist], axis=0), dtype=np.float16)
        tensors["ent.luma_mean"] = np.ascontiguousarray(np.stack([p.luma_mean for p in plist], axis=0), dtype=np.float16)
        tensors["ent.contact_counts"] = np.ascontiguousarray(np.stack([p.contact_counts for p in plist], axis=0), dtype=np.float16)

    # 2. MultimodalSpatialField (CSR packed contiguous tensors)
    sf = v6_ocean.spatial_field
    pair_items = list(sf.pairs.items())
    sp_meta = {
        "max_modes_per_pair": int(sf.max_modes_per_pair),
        "max_pairs": int(sf.max_pairs),
        "total_observations": int(sf.total_observations),
        "num_pairs": len(pair_items),
    }
    if pair_items:
        pair_keys = np.empty((len(pair_items), 3), dtype=np.int32)
        offsets = np.empty((len(pair_items) + 1,), dtype=np.int32)
        all_modes = []
        cursor = 0
        for idx, ((a_pid, t_pid, rk), modes) in enumerate(pair_items):
            pair_keys[idx] = (int(a_pid), int(t_pid), int(rk))
            offsets[idx] = cursor
            all_modes.extend(modes)
            cursor += len(modes)
        offsets[len(pair_items)] = cursor
        tensors["sp.pair_keys"] = pair_keys
        tensors["sp.pair_offsets"] = offsets
        if all_modes:
            tensors["sp.center_xyz"] = np.ascontiguousarray(np.stack([m.center_xyz for m in all_modes], axis=0), dtype=np.float16)
            tensors["sp.m2_xyz"] = np.ascontiguousarray(np.stack([m.m2_xyz for m in all_modes], axis=0), dtype=np.float32)
            tensors["sp.scale_xyz"] = np.ascontiguousarray(np.stack([m.scale_xyz for m in all_modes], axis=0), dtype=np.float16)
            tensors["sp.weight"] = np.ascontiguousarray(np.array([m.weight for m in all_modes], dtype=np.float32))
            tensors["sp.count"] = np.ascontiguousarray(np.array([m.count for m in all_modes], dtype=np.int32))
            tensors["sp.frame_counts"] = np.ascontiguousarray(np.stack([m.frame_counts for m in all_modes], axis=0), dtype=np.float16)
            tensors["sp.ctx_vec"] = np.ascontiguousarray(np.stack([m.ctx_vec for m in all_modes], axis=0), dtype=np.float16)

    # 3. IslandSceneStats
    isl_items = list(v6_ocean.island_stats.items())
    isl_keys_json: list[list[Any]] = []
    isl_pals_json: list[list[list[Any]]] = []
    if isl_items:
        opt_rows = []
        for (eye_name, lid), st in isl_items:
            isl_keys_json.append([str(eye_name), int(lid)])
            top_bins = sorted(st.palette_bins.items(), key=lambda kv: -kv[1])[:8]
            isl_pals_json.append([[int(b), float(w)] for b, w in top_bins])
            if st.opt_mean.shape[0] < 13:
                ext = np.zeros(13, dtype=np.float32)
                ext[: st.opt_mean.shape[0]] = st.opt_mean
                opt_rows.append(ext)
            else:
                opt_rows.append(st.opt_mean[:13].astype(np.float32))
        tensors["isl.weights"] = np.ascontiguousarray(
            np.array([[st.weight, st.z_weight] for _, st in isl_items], dtype=np.float32)
        )
        tensors["isl.counts"] = np.ascontiguousarray(np.array([st.count for _, st in isl_items], dtype=np.int32))
        tensors["isl.opt_mean"] = np.ascontiguousarray(np.stack(opt_rows, axis=0), dtype=np.float32)
        tensors["isl.cam_mean"] = np.ascontiguousarray(np.stack([st.cam_mean for _, st in isl_items], axis=0), dtype=np.float32)
        tensors["isl.cam_m2"] = np.ascontiguousarray(np.stack([st.cam_m2 for _, st in isl_items], axis=0), dtype=np.float32)
        tensors["isl.frame_counts"] = np.ascontiguousarray(np.stack([st.frame_counts for _, st in isl_items], axis=0), dtype=np.float16)

    if not tensors:
        tensors["_empty"] = np.zeros((1,), dtype=np.uint8)

    payload = {
        "format": BUNDLE_FORMAT_V1,
        "version": V6_VERSION,
        "entity_ocean": ent_meta,
        "spatial_field": sp_meta,
        "island_stats_keys": isl_keys_json,
        "island_stats_palettes": isl_pals_json,
        "scene_to_entity": {
            str(int(k)): [[int(p), round(float(w), 3)] for p, w in d.items()]
            for k, d in v6_ocean.scene_to_entity.items()
        },
    }

    json_path = bdir / SAFE_ENTITY_JSON
    st_path = bdir / SAFE_ENTITY_TENSORS
    _write_json_gz(json_path, payload)
    save_safetensors_np(tensors, str(st_path), metadata={"format": BUNDLE_FORMAT_V1, "version": V6_VERSION})
    return round((json_path.stat().st_size + st_path.stat().st_size) / 1_000_000, 2)


def load_entity_spatial_safe(bundle_dir: Path | str) -> dict[str, Any]:
    """Reconstruct Level 2 EntityPrototypeOcean, MultimodalSpatialField, IslandSceneStats, and bridge."""
    from .ocean_v6 import EntityPrototype, EntityPrototypeOcean, IslandSceneStats, _unit_f32
    from .spatial_field import MultimodalSpatialField, SpatialMode

    bdir = Path(bundle_dir)
    payload = _read_json_gz(bdir / SAFE_ENTITY_JSON)
    if payload.get("format") != BUNDLE_FORMAT_V1:
        raise ValueError(f"Unsupported entity/spatial format: {payload.get('format')!r}")
    tensors, _ = _load_safetensors_np(bdir / SAFE_ENTITY_TENSORS)

    # 1. EntityPrototypeOcean
    em = payload["entity_ocean"]
    eo = EntityPrototypeOcean(
        merge_cos_threshold=float(em.get("merge_cos_threshold", 0.79)),
        max_prototypes=int(em.get("max_prototypes", 2400)),
        l3_seal_min_mass=float(em.get("l3_seal_min_mass", 2.8)),
        l2_promote_min_mass=float(em.get("l2_promote_min_mass", 2.2)),
    )
    eo._next_pid = int(em.get("next_pid", 1))
    eo.cold_pool_sealed = bool(em.get("cold_pool_sealed", False))
    eo.l3_sealed_pids = {int(x) for x in (em.get("l3_sealed_pids") or [])}
    eo.total_entity_impressions = int(em.get("total_entity_impressions", 0))
    eo.dream_total_writes = int(em.get("dream_total_writes", 0))
    eo.dream_total_promoted_l2 = int(em.get("dream_total_promoted_l2", 0))
    eo.dream_total_dropped = int(em.get("dream_total_dropped", 0))

    meta_rows = em.get("meta_rows") or []
    if meta_rows:
        sem_a = tensors["ent.sem"].astype(np.float32)
        shp_a = tensors["ent.shape"].astype(np.float32)
        opt_a = tensors["ent.opt"].astype(np.float32)
        sc_a = tensors["ent.scalars"]
        tc_a = tensors["ent.tier_counts"]
        fc_a = tensors["ent.frame_counts"].astype(np.float32)
        szm_a = tensors["ent.size_3d_mean"].astype(np.float32)
        szm2_a = tensors["ent.size_3d_m2"]
        pbr_a = tensors["ent.pbr_mean"].astype(np.float32)
        lm_a = tensors["ent.luma_mean"].astype(np.float32)
        cc_a = tensors["ent.contact_counts"].astype(np.float32)

        for i, row in enumerate(meta_rows):
            pid, tier, l3_sealed, is_dream, dream_hits, count, last_month, lc, pb = row
            p = EntityPrototype.__new__(EntityPrototype)
            p.pid = int(pid)
            p.tier = int(tier)
            p.l3_sealed = bool(l3_sealed)
            p.is_dream = bool(is_dream)
            p.dream_hits = int(dream_hits)
            p.sem_center = _unit_f32(sem_a[i])
            p.shape_center = _unit_f32(shp_a[i])
            p.opt_center = opt_a[i].copy()
            p.mass = float(sc_a[i, 0])
            p.z_mass = float(sc_a[i, 1])
            p.heat = float(sc_a[i, 2])
            p.fatigue = float(sc_a[i, 3])
            p.chroma_mean = float(sc_a[i, 4])
            p.warm_cool_mean = float(sc_a[i, 5])
            p.stuff_weight = float(sc_a[i, 6])
            p.count = int(count)
            p.last_month = int(last_month)
            p.tier_counts = tc_a[i].astype(np.int32, copy=True)
            p.frame_counts = fc_a[i].copy()
            p.size_3d_mean = szm_a[i].copy()
            p.size_3d_m2 = szm2_a[i].astype(np.float32, copy=True)
            p.pbr_mean = pbr_a[i].copy()
            p.luma_mean = lm_a[i].copy()
            p.contact_counts = cc_a[i].copy()
            p.label_counts = {str(k): float(v) for k, v in lc.items()}
            p.palette_bins = {int(k): float(v) for k, v in pb}
            eo.prototypes[p.pid] = p
    eo._mat_dirty = True

    # 2. MultimodalSpatialField
    spm = payload["spatial_field"]
    sf = MultimodalSpatialField(
        max_modes_per_pair=int(spm.get("max_modes_per_pair", 8)),
        max_pairs=int(spm.get("max_pairs", 24000)),
    )
    sf.total_observations = int(spm.get("total_observations", 0))
    if "sp.pair_keys" in tensors and "sp.pair_offsets" in tensors:
        pkeys = tensors["sp.pair_keys"]
        offs = tensors["sp.pair_offsets"]
        has_modes = "sp.center_xyz" in tensors
        if has_modes:
            c_xyz = tensors["sp.center_xyz"].astype(np.float32)
            m2_xyz = tensors["sp.m2_xyz"].astype(np.float32)
            s_xyz = tensors["sp.scale_xyz"].astype(np.float32)
            w_arr = tensors["sp.weight"]
            cnt_arr = tensors["sp.count"]
            fc_arr = tensors["sp.frame_counts"].astype(np.float32)
            ctx_arr = tensors["sp.ctx_vec"].astype(np.float32)
        for idx in range(pkeys.shape[0]):
            key = (int(pkeys[idx, 0]), int(pkeys[idx, 1]), int(pkeys[idx, 2]))
            st_i, ed_i = int(offs[idx]), int(offs[idx + 1])
            modes: list[SpatialMode] = []
            if has_modes:
                for mi in range(st_i, ed_i):
                    m = SpatialMode.__new__(SpatialMode)
                    m.center_xyz = c_xyz[mi].copy()
                    m.m2_xyz = m2_xyz[mi].copy()
                    m.scale_xyz = s_xyz[mi].copy()
                    m.weight = float(w_arr[mi])
                    m.count = int(cnt_arr[mi])
                    m.frame_counts = fc_arr[mi].copy()
                    m.ctx_vec = ctx_arr[mi].copy()
                    modes.append(m)
            sf.pairs[key] = modes

    # 3. IslandSceneStats
    island_stats: dict[tuple[str, int], IslandSceneStats] = {}
    isl_keys = payload.get("island_stats_keys") or []
    isl_pals = payload.get("island_stats_palettes") or []
    if isl_keys:
        w_a = tensors["isl.weights"]
        cnt_a = tensors["isl.counts"]
        opt_a = tensors["isl.opt_mean"]
        cam_a = tensors["isl.cam_mean"]
        cm2_a = tensors["isl.cam_m2"]
        fc_a = tensors["isl.frame_counts"].astype(np.float32)
        for i, (eye_name, lid) in enumerate(isl_keys):
            st = IslandSceneStats()
            st.weight = float(w_a[i, 0])
            st.z_weight = float(w_a[i, 1])
            st.count = int(cnt_a[i])
            st.opt_mean = opt_a[i].astype(np.float32, copy=True)
            st.cam_mean = cam_a[i].astype(np.float32, copy=True)
            st.cam_m2 = cm2_a[i].astype(np.float32, copy=True)
            st.frame_counts = fc_a[i].copy()
            st.palette_bins = {int(b): float(w) for b, w in isl_pals[i]}
            island_stats[(str(eye_name), int(lid))] = st

    scene_to_entity: dict[int, dict[int, float]] = {
        int(k): {int(p): float(w) for p, w in pairs}
        for k, pairs in (payload.get("scene_to_entity") or {}).items()
    }
    return {
        "entity_ocean": eo,
        "spatial_field": sf,
        "island_stats": island_stats,
        "scene_to_entity": scene_to_entity,
    }
