"""VisualOcean V4.0 — Developmental Wake-Sleep A-Chain Ocean Engine & Manifest Tree.

Strictly wraps frozen Phase-1/Phase-2 & V3.2 `EqualizedFiveOcean` (ZERO edits to frozen files):
  - `FeatureCache`: zero-copy memmap reader for NVMe 7-eye offline cache (`<CACHE_ROOT>/_v4_7eye_cache`)
  - `ManifestTree`: loads `episode_manifest.jsonl` + SQLite `pool_assignments` with 100% both-approved hard gate
  - `calibrate_v4_ocean_params`: V3.2 unsupervised Ebbinghaus 4-tier law scaled to 43,200 single-character horizon
  - `V4DevelopmentalOcean`:
      * Stage 1-3 (`1-1..3-12`): direct-to-L3 cold pool engraving (`V4-D4`)
      * Stage 4-10 (`4-1..10-12`): coherent episode slicing + end-of-month ΔN-driven Ebbinghaus consolidation (`V4-D1/D2/D11`)
      * Steady island compaction & dead-L0 pruning (`V4-D7`)
      * Live post-decay activity weights across `L0/L1`, `L1/L2`, and `L3` ballast for B-chain Sleep Replay (`V4-D2`)
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
import sqlite3
import sys
from typing import Any

import numpy as np

sys.dont_write_bytecode = True
V4_TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = V4_TRAIN_DIR.parent
PHASE4_DIR = ROOT_DIR / "phase4"
PHASE2_DIR = ROOT_DIR / "phase2"
for _p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from five_eye_ocean_v5 import EYE_NAMES_V7, EqualizedFiveOcean
from multi_eye_ocean import MultiEyeAdaptiveOcean, sample_multi_eye_params
from ocean_kernel import _CloudGroup, _LayerView
from reality_frame_tags import SOURCE_MEDIUM_TO_IDX

DEFAULT_CACHE_DIR = Path(os.environ.get("VISUALOCEAN_CACHE_ROOT") or (Path(__file__).resolve().parent.parent / "cache")) / "_v4_7eye_cache"
DEFAULT_MANIFEST_PATH = ROOT_DIR / "v4_pipeline" / "episode_manifest.jsonl"
DEFAULT_DB_PATH = ROOT_DIR / "v4_pipeline" / "v4_assets.sqlite"

PROTECTED_FROZEN_FILES: tuple[str, ...] = (
    "ocean_kernel.py",
    "dual_ocean.py",
    "memory_v4.py",
    "pelican_svg_trial/damped_dual_ocean.py",
    "phase2/multi_eye_ocean.py",
)

EYE_DIMS_V7: dict[str, int] = {
    "subject": 1920,
    "comp": 128,
    "color": 128,
    "material": 128,
    "semantic_eye": 768,
    "space": 64,
    "entropy": 96,
}

# Canonical 4-level binary branching tree (1 -> 2 -> 4 -> 8 -> 16)
LEAF_CHARACTERS: tuple[str, ...] = (
    "B1", "B2", "B3", "B4", "B5", "B8", "B6", "B7",
    "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8",
)
PATHFINDER_LEAVES: tuple[str, ...] = ("B1", "B8", "G1", "G7")


def strip_obs_suffix(obs_id: str) -> str:
    """Strip re-encounter `#m{month}` or chunk `#c{k}` suffix to recover base `asset_id`."""
    s = str(obs_id)
    idx = s.find("#")
    return s[:idx] if idx >= 0 else s


def verify_frozen_hashes(baseline_probe_json: Path | None = None) -> dict[str, Any]:
    """Compute SHA-256 of all 5 frozen Phase-1/Phase-2 files and fail-closed against baseline."""
    current = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in PROTECTED_FROZEN_FILES}
    if baseline_probe_json is None:
        baseline_probe_json = ROOT_DIR / "v4_pipeline" / "env_probe.json"
    mismatches: list[str] = []
    if not baseline_probe_json.exists():
        return {"ok": False, "mismatches": list(PROTECTED_FROZEN_FILES), "reason": "baseline_missing", "hashes": current}
    probe = json.loads(baseline_probe_json.read_text(encoding="utf-8"))
    base = (
        probe.get("frozen_files_sha256_baseline")
        or probe.get("frozen_sha256")
        or probe.get("protected_sha256")
        or {}
    )
    for rel, h in current.items():
        if rel not in base or str(base[rel]).lower() != h.lower():
            mismatches.append(rel)
    return {"ok": len(mismatches) == 0, "mismatches": mismatches, "hashes": current}


# ---------------------------------------------------------------------------
# 1. Offline 7-Eye NVMe Feature Cache (with synthetic in-memory mode for tests)
# ---------------------------------------------------------------------------
class FeatureCache:
    """Zero-copy memory-mapped accessor for V4.0 offline 7-eye visual + literary caches."""

    def __init__(
        self,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        *,
        synthetic_visuals: dict[str, dict[str, np.ndarray]] | None = None,
        synthetic_literary: dict[str, list[np.ndarray]] | None = None,
        synthetic_richness: dict[str, float] | None = None,
    ) -> None:
        self._synthetic = synthetic_visuals is not None
        if self._synthetic:
            self._syn_vis = synthetic_visuals or {}
            self._syn_lit = synthetic_literary or {}
            self._syn_rich = synthetic_richness or {}
            self.vis_ids = list(self._syn_vis.keys())
            self.vis_pos = {aid: i for i, aid in enumerate(self.vis_ids)}
            self.lit_ids = list(self._syn_lit.keys())
            self.lit_pos = {aid: i for i, aid in enumerate(self.lit_ids)}
            self._arrays = {}
            return

        cdir = Path(cache_dir)
        self.cache_dir = cdir
        self.vis_ids: list[str] = json.loads((cdir / "visual_ids.json").read_text(encoding="utf-8"))
        self.vis_pos: dict[str, int] = {aid: i for i, aid in enumerate(self.vis_ids)}
        self._arrays: dict[str, np.ndarray] = {
            e: np.load(cdir / f"{e}.npy", mmap_mode="r") for e in EYE_NAMES_V7
        }
        rich_path = cdir / "entropy_richness.npy"
        self._richness = np.load(rich_path, mmap_mode="r") if rich_path.exists() else None

        lit_ids_p = cdir / "literary_ids.json"
        if lit_ids_p.exists():
            self.lit_ids = json.loads(lit_ids_p.read_text(encoding="utf-8"))
            self.lit_pos = {aid: i for i, aid in enumerate(self.lit_ids)}
            self._lit_vecs = np.load(cdir / "literary_chunk_vecs.npy", mmap_mode="r")
            self._lit_offsets = np.load(cdir / "literary_chunk_offsets.npy", mmap_mode="r")
        else:
            self.lit_ids = []
            self.lit_pos = {}
            self._lit_vecs = None
            self._lit_offsets = None

    def has_visual(self, asset_id: str) -> bool:
        return strip_obs_suffix(asset_id) in self.vis_pos

    def has_literary(self, asset_id: str) -> bool:
        return strip_obs_suffix(asset_id) in self.lit_pos

    def get_visual_vecs(self, asset_id: str) -> dict[str, np.ndarray]:
        aid = strip_obs_suffix(asset_id)
        if self._synthetic:
            return {e: np.asarray(self._syn_vis[aid][e], dtype=np.float64) for e in EYE_NAMES_V7}
        idx = self.vis_pos[aid]
        out: dict[str, np.ndarray] = {}
        for e in EYE_NAMES_V7:
            v = self._arrays[e][idx].astype(np.float64)
            n = float(np.linalg.norm(v))
            out[e] = v / n if n > 1e-12 else v
        return out

    def get_visual_batch(self, asset_ids: list[str]) -> dict[str, np.ndarray]:
        if self._synthetic:
            return {
                e: np.stack([self._syn_vis[strip_obs_suffix(a)][e] for a in asset_ids]).astype(np.float32)
                for e in EYE_NAMES_V7
            }
        idxs = np.array([self.vis_pos[strip_obs_suffix(a)] for a in asset_ids], dtype=np.int64)
        out: dict[str, np.ndarray] = {}
        for e in EYE_NAMES_V7:
            arr = self._arrays[e][idxs].astype(np.float32)
            nrms = np.linalg.norm(arr, axis=1, keepdims=True)
            out[e] = arr / np.maximum(nrms, 1e-12)
        return out

    def get_literary_chunks(self, asset_id: str) -> list[np.ndarray]:
        aid = strip_obs_suffix(asset_id)
        if self._synthetic:
            return [np.asarray(c, dtype=np.float64) for c in self._syn_lit.get(aid, [])]
        idx = self.lit_pos.get(aid)
        if idx is None or self._lit_offsets is None or self._lit_vecs is None:
            return []
        st, ed = int(self._lit_offsets[idx, 0]), int(self._lit_offsets[idx, 1])
        chunks: list[np.ndarray] = []
        for k in range(st, ed):
            v = self._lit_vecs[k].astype(np.float64)
            n = float(np.linalg.norm(v))
            if n > 1e-12:
                chunks.append(v / n)
        return chunks

    def get_richness(self, asset_id: str) -> float:
        aid = strip_obs_suffix(asset_id)
        if self._synthetic:
            return float(self._syn_rich.get(aid, 0.5))
        if self._richness is None:
            return 0.5
        idx = self.vis_pos.get(aid)
        return float(self._richness[idx]) if idx is not None else 0.5


# ---------------------------------------------------------------------------
# 2. Manifest Tree & Hard-Gate Asset Loader
# ---------------------------------------------------------------------------
class ManifestTree:
    """Loads the 462 branch-month Episode Manifest tree and SQLite asset assignments."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        db_path: Path = DEFAULT_DB_PATH,
        *,
        strict_approved_only: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.db_path = Path(db_path)
        self.strict_approved_only = bool(strict_approved_only)

        self.episodes: list[dict] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.episodes.append(json.loads(line))

        # Group episodes by branch -> sorted global_months -> episodes
        self.branch_parent: dict[str, str | None] = {}
        self.branch_children: dict[str, list[str]] = defaultdict(list)
        self.branch_months: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))

        for ep in self.episodes:
            b = ep["branch_id"]
            p = ep.get("parent_branch_id")
            if b not in self.branch_parent:
                self.branch_parent[b] = p
            self.branch_months[b][int(ep["global_month"])].append(ep)

        for b, p in self.branch_parent.items():
            if p is not None:
                self.branch_children[p].append(b)
        for p in self.branch_children:
            self.branch_children[p].sort()

        # Sort episodes deterministically within each (branch, month)
        for b in self.branch_months:
            for gm in self.branch_months[b]:
                self.branch_months[b][gm].sort(key=lambda e: e["episode_id"])

        # Load assignments & metadata from SQLite
        con = sqlite3.connect(self.db_path, timeout=60)
        rows = con.execute(
            """
            SELECT pa.asset_pool_id, pa.asset_id, pa.source_medium, pa.rank_in_pool,
                   a.final_review_status, a.gemini_status, a.gpt_status, a.object_tags
            FROM pool_assignments pa
            JOIN assets a ON a.asset_id = pa.asset_id
            ORDER BY pa.asset_pool_id, pa.rank_in_pool
            """
        ).fetchall()
        con.close()

        non_approved = 0
        self.pool_to_assets: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.frame_lookup: dict[str, int] = {}
        self.object_tags_lookup: dict[str, list[str]] = {}
        self.status_counts: Counter = Counter()

        for pool_id, aid, medium, _rank, rev_status, g_stat, s_stat, tags_raw in rows:
            self.status_counts[(rev_status, g_stat, s_stat)] += 1
            if rev_status != "approved" or g_stat != "pass" or s_stat != "pass":
                non_approved += 1
            self.pool_to_assets[pool_id].append((aid, medium))
            self.frame_lookup[aid] = int(SOURCE_MEDIUM_TO_IDX.get(medium, 0))
            if tags_raw and aid not in self.object_tags_lookup:
                try:
                    parsed = json.loads(tags_raw)
                    if isinstance(parsed, list):
                        self.object_tags_lookup[aid] = [str(t).strip().lower() for t in parsed if str(t).strip()]
                except Exception:
                    pass

        if self.strict_approved_only and non_approved > 0:
            raise RuntimeError(
                f"STRICT HARD GATE BLOCKED: Found {non_approved} non-approved assigned assets "
                f"(status breakdown: {dict(self.status_counts)}). "
                "V4.0 training requires 100.00% both-approved (`final_review_status='approved'`)."
            )

    def ancestors_of(self, branch_id: str) -> list[str]:
        chain: list[str] = []
        cur: str | None = branch_id
        while cur is not None:
            chain.append(cur)
            cur = self.branch_parent.get(cur)
        chain.reverse()
        return chain

    def minimal_branches_for_leaves(self, leaves: tuple[str, ...] | list[str]) -> list[str]:
        needed: set[str] = set()
        for leaf in leaves:
            needed.update(self.ancestors_of(leaf))
        # Topological order (BFS from ROOT_COLD)
        order: list[str] = []
        queue = ["ROOT_COLD"]
        seen: set[str] = set()
        while queue:
            b = queue.pop(0)
            if b in seen or b not in needed:
                continue
            seen.add(b)
            order.append(b)
            for ch in self.branch_children.get(b, []):
                if ch in needed:
                    queue.append(ch)
        return order

    def all_branches_topo(self) -> list[str]:
        return self.minimal_branches_for_leaves(list(self.branch_parent.keys()))


# ---------------------------------------------------------------------------
# 3. Unsupervised V4.0 Ebbinghaus 4-Tier Parameter Calibration
# ---------------------------------------------------------------------------
def calibrate_v4_ocean_params(
    sample_eye_vecs: dict[str, np.ndarray],
    sample_sem_vecs: np.ndarray,
    *,
    total_vis_per_char: int = 43200,
    total_lit_per_char: int = 3000,
    seed: int = 20260404,
) -> tuple[Any, dict[str, Any], Any, dict[str, Any]]:
    """Exact V3.2 unsupervised Ebbinghaus 4-tier law scaled cleanly to V4.0's 43,200 single-character horizon."""
    base_mp = sample_multi_eye_params(np.random.default_rng(seed), 1)[0]
    base_dual = base_mp.dual
    base_k = base_dual.kernel

    total_steps = max(1500, int(total_vis_per_char + total_lit_per_char))
    scale_T = total_steps / 1500.0
    # Ebbinghaus decay: L0 half-life ~1-2 months (~600-900 obs), L1 ~4-8 months, L2 ~18-36 months
    eb_forgetting = math.log(1.0 / max(1e-4, base_k.sink_heat)) / max(50.0, 0.045 * total_steps)
    shared_kernel = replace(
        base_k,
        forgetting_rate=float(eb_forgetting),
        sieve_multiplier=2.85,
        background_cap=1536,
        ring_decay=float(base_k.ring_decay / scale_T),
    )
    scaled_mp = replace(
        base_mp,
        dual=replace(base_dual, kernel=shared_kernel, cross_decay=float(base_dual.cross_decay / scale_T)),
    )

    n_avail = int(sample_sem_vecs.shape[0])
    p_n = min(1000, n_avail)
    p_half = max(50, p_n // 2)
    pilot_idxs = np.linspace(0, n_avail - 1, p_n, dtype=int).tolist()
    pilot_kp = replace(shared_kernel, caps=(None, None, None, None), background_cap=512)

    r0, r1, r2 = (0.08, 0.26, 0.64)
    eye_kps: dict[str, Any] = {}
    gran: dict[str, Any] = {}
    for eye in EYE_NAMES_V7:
        X = sample_eye_vecs[eye]
        oc = MultiEyeAdaptiveOcean(int(X.shape[1]), pilot_kp)
        m_half = 1
        for k_i, vi in enumerate(pilot_idxs, 1):
            oc.observe(X[vi], obs_id=f"p_{k_i}")
            if k_i == p_half:
                m_half = max(1, len(oc.layers[3]))
        m_full = max(1, len(oc.layers[3]))
        beta = max(
            0.15,
            min(0.85, math.log(max(1.01, m_full / max(1.0, m_half))) / math.log(max(1.01, p_n / max(1.0, p_half)))),
        )
        m_hat = m_full * ((total_vis_per_char / max(1.0, p_n)) ** beta)
        # Keep island caps rich yet bounded so single-character memory remains compact & fast
        c0 = max(6, min(64, int(round(r0 * m_hat))))
        c1 = max(c0 + 8, min(160, int(round(r1 * m_hat))))
        c2 = max(c1 + 16, min(360, int(round(r2 * m_hat))))
        eye_kps[eye] = replace(shared_kernel, caps=(c0, c1, c2, None))
        gran[eye] = {"pilot_m_full": m_full, "projected_m_hat": round(m_hat, 1), "caps": [c0, c1, c2, None]}

    oc_s = MultiEyeAdaptiveOcean(int(sample_sem_vecs.shape[1]), pilot_kp)
    m_sh = 1
    for k_i, vi in enumerate(pilot_idxs, 1):
        oc_s.observe(sample_sem_vecs[vi], obs_id=f"ps_{k_i}")
        if k_i == p_half:
            m_sh = max(1, len(oc_s.layers[3]))
    m_sf = max(1, len(oc_s.layers[3]))
    beta_s = max(
        0.15,
        min(0.85, math.log(max(1.01, m_sf / max(1.0, m_sh))) / math.log(max(1.01, p_n / max(1.0, p_half)))),
    )
    m_hat_s = m_sf * ((total_steps / max(1.0, p_n)) ** beta_s)
    sc0 = max(8, min(72, int(round(r0 * m_hat_s))))
    sc1 = max(sc0 + 10, min(180, int(round(r1 * m_hat_s))))
    sc2 = max(sc1 + 20, min(400, int(round(r2 * m_hat_s))))
    sem_kp = replace(shared_kernel, caps=(sc0, sc1, sc2, None))
    gran["semantic"] = {"pilot_m_full": m_sf, "projected_m_hat": round(m_hat_s, 1), "caps": [sc0, sc1, sc2, None]}
    return scaled_mp, eye_kps, sem_kp, gran


# ---------------------------------------------------------------------------
# 3b. Mathematically-Exact Vectorized Ocean Accelerator (ZERO frozen-file edits)
# ---------------------------------------------------------------------------
class FastMultiEyeAdaptiveOcean(MultiEyeAdaptiveOcean):
    """Exact BLAS-vectorized & cached-view drop-in subclass of frozen `MultiEyeAdaptiveOcean`.

    Produces mathematically identical outputs (<1e-12 float64 precision) to frozen
    `ocean_kernel.MemoryOcean._view` / `dual_ocean.AdaptiveOcean._density` while eliminating:
      1. O(N_islands) per-step Python `np.einsum` loops in `_view` (replaced by 1 BLAS GEMM +
         per-`cal.version` density cache).
      2. Repeated ~200MB cloud array reallocations in `_view` when a layer's island clouds are unchanged.
      3. Scalar `c_einsum` overhead in `_raw_similarities` & `_density` (replaced by BLAS `@`).
    """

    def _clear_fast_caches(self) -> None:
        self._fast_density_ver = -1
        self._fast_density_cache = {}
        self._fast_groups_cache = {}

    def _density(self, x, obs_id=None):
        cal = self._background_quantiles()
        if cal is None:
            return super()._density(x, obs_id)
        cosine = cal.vectors @ x
        valid = cosine <= 0.9999
        if obs_id in cal.obs_indices:
            valid[cal.obs_indices[obs_id]] = False
        values = cosine[valid]
        k = min(self.params.background_k, len(values))
        return float(np.partition(values, -k)[-k:].mean()) if k else 0.0

    def _batch_island_densities(self, islands) -> np.ndarray:
        n = len(islands)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if not self._has_local_scale():
            return np.zeros(n, dtype=np.float64)
        cal = self._background_quantiles()
        if cal is None:
            return np.array([super(FastMultiEyeAdaptiveOcean, self)._density(i.center) for i in islands], dtype=np.float64)

        cache_ver = getattr(self, "_fast_density_ver", -1)
        dcache = getattr(self, "_fast_density_cache", None)
        if dcache is None or cache_ver != cal.version:
            dcache = {}
            self._fast_density_cache = dcache
            self._fast_density_ver = cal.version

        out = np.empty(n, dtype=np.float64)
        miss_pos: list[int] = []
        miss_keys: list[tuple[int, tuple[int, int, float]]] = []
        for idx, isl in enumerate(islands):
            iid = id(isl)
            sig = (isl.contact_count, len(isl.points), float(isl.center[0]))
            hit = dcache.get(iid)
            if hit is not None and hit[0] == sig:
                out[idx] = hit[1]
            else:
                miss_pos.append(idx)
                miss_keys.append((iid, sig))

        if miss_pos:
            centers = np.stack([islands[idx].center for idx in miss_pos], axis=0)
            cos_mat = centers @ cal.vectors.T
            valid = cos_mat <= 0.9999
            k_eff = min(self.params.background_k, cos_mat.shape[1])
            if k_eff > 0:
                masked = np.where(valid, cos_mat, -np.inf)
                top_vals = np.partition(masked, -k_eff, axis=1)[:, -k_eff:]
                finite = np.isfinite(top_vals)
                cnts = finite.sum(axis=1)
                sums = np.where(finite, top_vals, 0.0).sum(axis=1)
                dens_miss = np.where(cnts > 0, sums / np.maximum(1, cnts), 0.0)
            else:
                dens_miss = np.zeros(len(miss_pos), dtype=np.float64)
            for j, idx in enumerate(miss_pos):
                val = float(dens_miss[j])
                out[idx] = val
                iid, sig = miss_keys[j]
                dcache[iid] = (sig, val)
        return out

    def _view(self, layer):
        if layer in self._views:
            return self._views[layer]
        p = self.params
        islands = tuple(
            i for i in self.layers[layer].values()
            if i.points and (layer < 3 or self._depth[3].get(i.island_id, 0))
        )
        mass = np.array([i.contact_count if layer < 3 else self._depth[3][i.island_id] for i in islands])
        sizes = np.log1p(mass)

        gcache = getattr(self, "_fast_groups_cache", None)
        if gcache is None:
            gcache = {}
            self._fast_groups_cache = gcache

        if islands:
            sig = tuple((id(i), i.contact_count, len(i.points)) for i in islands)
            cached_g = gcache.get(layer)
            if cached_g is not None and cached_g[0] == sig:
                groups = cached_g[1]
            else:
                counts = [len(i.points) for i in islands]
                max_c = max(counts)
                buckets: dict[int, list[int]] = {}
                if max_c <= 32:
                    buckets[0] = list(range(len(islands)))
                else:
                    for index, n_pts in enumerate(counts):
                        buckets.setdefault((n_pts - 1).bit_length(), []).append(index)
                groups = []
                for indices in buckets.values():
                    lengths = np.array([counts[i] for i in indices])
                    cloud = np.zeros((len(indices), int(lengths.max()), self.d))
                    for row, i in enumerate(indices):
                        cloud[row, :counts[i]] = islands[i].points
                    groups.append(_CloudGroup(np.asarray(indices), cloud, lengths))
                gcache[layer] = (sig, groups)
        else:
            groups = []
            gcache.pop(layer, None)

        density = self._batch_island_densities(islands)
        heat = np.array([i.heat for i in islands]) if layer < 3 else p.cold_heat * sizes
        view = _LayerView(
            islands, groups, density, mass, p.size_bonus * sizes, heat,
            np.array([i.fatigue for i in islands]),
        )
        self._views[layer] = view
        return view

    def _raw_similarities(self, x, view):
        raw = np.empty(len(view.islands))
        for g in view.groups:
            dots = g.points @ x
            m = min(self.params.cloud_top_m, dots.shape[1])
            if len(dots) == 1 and g.counts[0] == dots.shape[1]:
                raw[g.indices[0]] = np.partition(dots[0], -m)[-m:].mean()
                continue
            pads = np.arange(dots.shape[1]) >= g.counts[:, None]
            dots[pads] = -np.inf
            top = np.partition(dots, -m, axis=1)[:, -m:]
            top[~np.isfinite(top)] = 0.0
            raw[g.indices] = top.sum(axis=1) / np.minimum(m, g.counts)
        return raw


def _upgrade_ocean_fast(ocean: EqualizedFiveOcean) -> None:
    for oc in list(ocean.eyes.values()) + [ocean.semantic]:
        if type(oc) is MultiEyeAdaptiveOcean:
            oc.__class__ = FastMultiEyeAdaptiveOcean
            oc._clear_fast_caches()
        elif isinstance(oc, FastMultiEyeAdaptiveOcean):
            oc._clear_fast_caches()


def _downgrade_ocean_standard(ocean: EqualizedFiveOcean) -> None:
    for oc in list(ocean.eyes.values()) + [ocean.semantic]:
        if isinstance(oc, FastMultiEyeAdaptiveOcean):
            for attr in ("_fast_density_ver", "_fast_density_cache", "_fast_groups_cache"):
                if hasattr(oc, attr):
                    delattr(oc, attr)
            oc.__class__ = MultiEyeAdaptiveOcean


# ---------------------------------------------------------------------------
# 4. V4.0 Developmental Ocean Wrapper (A-Chain)
# ---------------------------------------------------------------------------
class V4DevelopmentalOcean:
    """Developmental V4.0 wrapper around frozen `EqualizedFiveOcean` (ZERO frozen-file edits)."""

    def __init__(
        self,
        ocean: EqualizedFiveOcean,
        *,
        branch_id: str = "ROOT_COLD",
        global_month: int = 0,
        stage_month: str = "0-0",
    ) -> None:
        self.ocean = ocean
        self.branch_id = branch_id
        self.global_month = int(global_month)
        self.stage_month = stage_month
        self.total_impressions = 0
        self.delta_n_counter = 0
        self.cold_pool_sealed = False
        # (asset_id, global_month, medium_idx, is_cold_pool)
        self.visual_history: list[tuple[str, int, int, bool]] = []
        self.cold_pool_lineages: dict[str, set[int]] = {e: set() for e in EYE_NAMES_V7}
        self.cold_pool_lineages["semantic"] = set()
        self.month_logs: list[dict[str, Any]] = []

    @classmethod
    def create_fresh(
        cls,
        scaled_mp,
        eye_kps: dict[str, Any],
        sem_kp,
        *,
        branch_id: str = "ROOT_COLD",
    ) -> "V4DevelopmentalOcean":
        ocean = EqualizedFiveOcean(
            EYE_DIMS_V7,
            768,
            params=scaled_mp,
            eye_kernel_params=eye_kps,
            semantic_kernel_params=sem_kp,
        )
        _upgrade_ocean_fast(ocean)
        return cls(ocean, branch_id=branch_id)

    def _unique_obs_id(self, base_id: str, global_month: int) -> str:
        cand = base_id
        if cand in self.ocean._image_ids:
            cand = f"{base_id}#m{global_month}"
        suffix = 1
        while cand in self.ocean._image_ids:
            cand = f"{base_id}#m{global_month}_{suffix}"
            suffix += 1
        return cand

    def _unique_doc_id(self, base_id: str, global_month: int) -> str:
        cand = base_id
        if cand in self.ocean.text_records:
            cand = f"{base_id}#m{global_month}"
        suffix = 1
        while cand in self.ocean.text_records:
            cand = f"{base_id}#m{global_month}_{suffix}"
            suffix += 1
        return cand

    def feed_month(
        self,
        episodes: list[dict],
        pool_to_assets: dict[str, list[tuple[str, str]]],
        cache: FeatureCache,
        frame_lookup: dict[str, int],
        *,
        is_cold_stage: bool = False,
        advance_rest: bool = True,
    ) -> dict[str, Any]:
        """Feed one developmental month of coherent narrative episodes into the A-chain ocean."""
        if not episodes:
            return {"vis_fed": 0, "lit_fed": 0}
        gm = int(episodes[0]["global_month"])
        sm = str(episodes[0]["stage_month"])
        self.branch_id = str(episodes[0]["branch_id"])
        self.global_month = gm
        self.stage_month = sm

        vis_fed = 0
        lit_fed = 0
        for ep in episodes:
            ep_id = str(ep["episode_id"])
            pool_id = str(ep["asset_pool_id"])
            items = pool_to_assets.get(pool_id, [])
            for aid, medium in items:
                if medium == "literary_imagined":
                    chunks = cache.get_literary_chunks(aid)
                    if not chunks:
                        raise KeyError(f"Missing literary feature chunks in FeatureCache for asset_id={aid} (pool={pool_id})")
                    doc_id = self._unique_doc_id(aid, gm)
                    self.ocean.observe_text_episode(
                        chunks,
                        doc_id=doc_id,
                        sem_labels=[f"{ep_id}/literary"] * len(chunks),
                    )
                    lit_fed += 1
                    self.total_impressions += 1
                    self.delta_n_counter += 1
                else:
                    if not cache.has_visual(aid):
                        raise KeyError(f"Missing visual 7-eye vector in FeatureCache for asset_id={aid} (pool={pool_id})")
                    vecs = cache.get_visual_vecs(aid)
                    obs_id = self._unique_obs_id(aid, gm)
                    self.ocean.observe_multimodal(
                        vecs,
                        [vecs["semantic_eye"]],
                        obs_id=obs_id,
                        sem_labels=[f"{ep_id}/{medium}"],
                        vis_label=ep_id[:48],
                    )
                    med_idx = int(frame_lookup.get(aid, SOURCE_MEDIUM_TO_IDX.get(medium, 0)))
                    self.visual_history.append((aid, gm, med_idx, bool(is_cold_stage)))
                    vis_fed += 1
                    self.total_impressions += 1
                    self.delta_n_counter += 1

        month_n = vis_fed + lit_fed
        rest_steps = 0
        if not is_cold_stage and advance_rest and month_n > 0:
            # ΔN-driven end-of-month Ebbinghaus consolidation (V4-D1 / V4-D11 natural funnel)
            rest_steps = max(12, int(round(0.15 * month_n)))
            self.ocean.advance(int(self.ocean.step) + rest_steps)

        rec = {
            "branch_id": self.branch_id,
            "global_month": gm,
            "stage_month": sm,
            "vis_fed": vis_fed,
            "lit_fed": lit_fed,
            "rest_steps": rest_steps,
            "total_impressions": self.total_impressions,
        }
        self.month_logs.append(rec)
        return rec

    def seal_cold_pool_l3(self) -> dict[str, int]:
        """V4-D4 Stage 1-3 direct-to-L3 engraving: permanently anchor all Stage 1-3 lineages in L3
        and clear transient L0/L1/L2 shells so Stage 4 opens with a pure L3 physical ballast."""
        counts: dict[str, int] = {}
        all_oceans: list[tuple[str, Any]] = [(e, self.ocean.eyes[e]) for e in EYE_NAMES_V7] + [
            ("semantic", self.ocean.semantic)
        ]
        for name, oc in all_oceans:
            sealed_lids: set[int] = set()
            for lid, arch in oc.layers[3].items():
                if arch.contact_count > 0:
                    oc._depth[3][lid] = max(oc._depth[3].get(lid, 0), int(arch.contact_count))
                    sealed_lids.add(int(lid))
            # Clear transient Stage 1-3 L0/L1/L2 shells while preserving L3 archive, background & edges
            for L in (0, 1, 2):
                oc.layers[L].clear()
                oc._depth[L].clear()
            oc._invalidate()
            self.cold_pool_lineages[name] = sealed_lids
            counts[name] = len(sealed_lids)
        self.cold_pool_sealed = True
        return counts

    def compact_ocean(self, *, max_archive_points: int = 24, max_obs_ids_per_island: int = 256) -> None:
        """V4-D7 A-chain dead-L0 pruning & steady island compaction (ZERO edits to frozen kernel)."""
        all_oceans = list(self.ocean.eyes.values()) + [self.ocean.semantic]
        for oc in all_oceans:
            oc._enforce_sieves()
            for isl in oc.layers[3].values():
                if len(isl.points) > max_archive_points:
                    pts = np.stack(isl.points, axis=0)
                    center = isl.center
                    dots = pts @ center
                    half = max_archive_points // 2
                    top_idx = np.argsort(dots)[-half:].tolist()
                    recent_start = max(0, len(isl.points) - (max_archive_points - half))
                    recent_idx = list(range(recent_start, len(isl.points)))
                    keep = sorted(set(top_idx + recent_idx))[:max_archive_points]
                    new_pts = [isl.points[k] for k in keep]
                    isl.points = new_pts
                    # Preserve exact center direction while maintaining valid _sum invariant
                    isl._sum = center.astype(np.float64) * float(len(new_pts))
                if len(isl.obs_ids) > max_obs_ids_per_island:
                    isl.obs_ids = isl.obs_ids[-max_obs_ids_per_island:]
            oc._invalidate()
            if isinstance(oc, FastMultiEyeAdaptiveOcean):
                oc._clear_fast_caches()
        # Trim unbounded internal semantic history ledger (only recent events needed for ring sync)
        if hasattr(self.ocean, "_semantic_history") and len(self.ocean._semantic_history) > 512:
            self.ocean._semantic_history = self.ocean._semantic_history[-512:]
        if hasattr(self.ocean, "_v5_bg_dist_cache"):
            self.ocean._v5_bg_dist_cache.clear()

    def compute_live_asset_weights(self) -> dict[str, dict[str, float]]:
        """Map observed visual `asset_id` -> post-decay live A-chain activity weights in `l01`, `l12`, `l3`."""
        l01_w: dict[str, float] = defaultdict(float)
        l12_w: dict[str, float] = defaultdict(float)
        l3_w: dict[str, float] = defaultdict(float)

        for e in EYE_NAMES_V7:
            oc = self.ocean.eyes[e]
            p = oc.params
            # Active L0/L1 islands
            for L in (0, 1):
                kappa = p.deep_kappa if L == 0 else p.fatigue_kappa[L]
                for isl in oc.layers[L].values():
                    act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                    if act <= 1e-4 or not isl.obs_ids:
                        continue
                    w = act * math.log1p(max(1, isl.contact_count)) / max(1, len(isl.obs_ids))
                    for oid in isl.obs_ids:
                        l01_w[strip_obs_suffix(oid)] += w
            # Active L1/L2 consolidated islands
            for L in (1, 2):
                kappa = p.fatigue_kappa[L]
                for isl in oc.layers[L].values():
                    act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                    if act <= 1e-4 or not isl.obs_ids:
                        continue
                    w = act * math.log1p(max(1, isl.contact_count)) / max(1, len(isl.obs_ids))
                    for oid in isl.obs_ids:
                        l12_w[strip_obs_suffix(oid)] += w
            # L3 cold-pool & deeply settled archive
            for lid, depth in oc._depth[3].items():
                if depth <= 0:
                    continue
                isl = oc.layers[3].get(lid)
                if isl is None or not isl.obs_ids:
                    continue
                w = p.cold_heat * math.log1p(depth) / max(1, len(isl.obs_ids))
                for oid in isl.obs_ids:
                    l3_w[strip_obs_suffix(oid)] += w

        # Ensure cold-pool history items always have non-zero L3 ballast eligibility
        for aid, _gm, _med, is_cold in self.visual_history:
            if is_cold and aid not in l3_w:
                l3_w[aid] = 0.05

        return {"l01": dict(l01_w), "l12": dict(l12_w), "l3": dict(l3_w)}

    def get_health_stats(self, *, check_open_sea: bool = True) -> dict[str, Any]:
        """Measure L0/L1/L2/L3 island water levels, cold-pool retention, and open-sea immunity."""
        layers_by_eye: dict[str, list[int]] = {}
        cold_retention: dict[str, float] = {}
        for e in EYE_NAMES_V7:
            oc = self.ocean.eyes[e]
            n_l3 = sum(1 for lid, d in oc._depth[3].items() if d > 0 and lid in oc.layers[3])
            layers_by_eye[e] = [len(oc.layers[0]), len(oc.layers[1]), len(oc.layers[2]), n_l3]
            sealed = self.cold_pool_lineages.get(e, set())
            if sealed:
                kept = sum(1 for lid in sealed if oc._depth[3].get(lid, 0) > 0 and lid in oc.layers[3])
                cold_retention[e] = round(kept / len(sealed), 4)
            else:
                cold_retention[e] = 1.0

        open_sea: dict[str, int] = {}
        if check_open_sea:
            rng = np.random.default_rng(999)
            for e in EYE_NAMES_V7:
                oc = self.ocean.eyes[e]
                dim = EYE_DIMS_V7[e]
                hits = 0
                for _ in range(64):
                    rv = rng.normal(size=dim)
                    rv /= float(np.linalg.norm(rv))
                    layer_hit = oc._descent(rv, deep_think=True, ablate_fatigue=False)[0]
                    if layer_hit >= 0:
                        hits += 1
                open_sea[e] = hits

        return {
            "branch_id": self.branch_id,
            "stage_month": self.stage_month,
            "global_month": self.global_month,
            "total_impressions": self.total_impressions,
            "cold_pool_sealed": self.cold_pool_sealed,
            "layers_L0_L1_L2_L3": layers_by_eye,
            "cold_pool_retention": cold_retention,
            "open_sea_hits_of_64": open_sea,
        }

    def clone(self) -> "V4DevelopmentalOcean":
        self.compact_ocean()
        _downgrade_ocean_standard(self.ocean)
        try:
            blob = pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            _upgrade_ocean_fast(self.ocean)
        out = pickle.loads(blob)
        _upgrade_ocean_fast(out.ocean)
        return out

    def save(self, path: Path | str) -> Path:
        self.compact_ocean()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _downgrade_ocean_standard(self.ocean)
        try:
            blob = pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            _upgrade_ocean_fast(self.ocean)
        p.write_bytes(blob)
        return p

    @classmethod
    def load(cls, path: Path | str) -> "V4DevelopmentalOcean":
        out = pickle.loads(Path(path).read_bytes())
        _upgrade_ocean_fast(out.ocean)
        return out
