r"""VisualOcean V2.0 Phase 4: Ebbinghaus Dynamic 4-Tier Memory Pool Calibration +
Developmental 4-Ring 6-Ocean Builder (`V1_V6_fwd_10x`) + SHA-256 Frozen Snapshot Loader.

Strict Constitution Compliance:
- ZERO modifications to frozen Phase-1 / Phase-2 files (`ocean_kernel.py`, `dual_ocean.py`,
  `memory_v4.py`, `pelican_svg_trial/damped_dual_ocean.py`, `phase2/multi_eye_ocean.py`).
- All 4-tier pool capacities & Ebbinghaus cooling parameters are injected purely through
  `KernelParams` / `MultiEyeParams` constructors on `EqualizedFiveOcean`.
- ZERO manual per-eye weights: every eye uses the exact same unsupervised Ebbinghaus
  cooling law (`forgetting_rate ~ 1/T`, `sieve_multiplier = 2.85`, `background_cap = 1536`)
  and the exact same symmetric tier ratio `(0.08, 0.26, 0.64, None)` calibrated strictly to
  each eye's own empirical island granularity `M_hat_e` (preventing coarse-island eyes from
  crowding into L0).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
import random
import sys
from time import perf_counter

import numpy as np

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
PHASE2_DIR = ROOT_DIR / "phase2"
for p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dual_ocean import DualParams
from five_eye_ocean_v5 import EYE_NAMES_V6, EqualizedFiveOcean
from multi_eye_ocean import MultiEyeAdaptiveOcean, MultiEyeParams, sample_multi_eye_params
from ocean_kernel import KernelParams
from step4_scheme_a_probe import PROTECTED_PHASE1

ALL_PROTECTED = (*PROTECTED_PHASE1, "phase2/multi_eye_ocean.py")
RINGS = ("ring1_0_2", "ring2_2_4", "ring3_4_6", "ring4_6_8")

CORP_V6_DIR = PHASE4_DIR / "corpora_v6"
V6_VECS_NPZ = CORP_V6_DIR / "step14_v6_6eye_vecs.npz"
V6_STATS_JSON = CORP_V6_DIR / "step14_v6_physical_stats.json"
V6_INDEX_JSON = CORP_V6_DIR / "step14_v6_index.json"

OCEAN_STATES_DIR = PHASE4_DIR / "_ocean_states"
V6_SNAPSHOT_PKL = OCEAN_STATES_DIR / "V1_V6_fwd_10x.pkl"
V6_SNAPSHOT_META = OCEAN_STATES_DIR / "V1_V6_fwd_10x.meta.json"


def load_v6_10x_bundle() -> dict:
    """Load the full 10x 6-eye indexed corpus bundle (all vectors already zero-leakage p2 centered)."""
    meta = json.loads(V6_INDEX_JSON.read_text(encoding="utf-8"))
    z = np.load(V6_VECS_NPZ)
    eye_vecs = {e: z[e].astype(np.float64) for e in EYE_NAMES_V6}
    vis_sem_txt = z["vis_sem_txt_c"].astype(np.float64)
    txt_chunks = z["txt_chunks_c"].astype(np.float64)
    stats_map = json.loads(V6_STATS_JSON.read_text(encoding="utf-8"))
    return {
        "meta": meta,
        "eye_vecs": eye_vecs,
        "vis_sem_txt": vis_sem_txt,
        "txt_chunks": txt_chunks,
        "stats_map": stats_map,
    }


def _interleave_groups(groups: dict[str, list[int]], seed: int) -> list[int]:
    """Smooth proportional multi-domain interleaving (Bresenham-like) so NO domain clumps at tail."""
    rng = random.Random(seed)
    queues: dict[str, list[int]] = {}
    for k in sorted(groups.keys()):
        arr = list(groups[k])
        rng.shuffle(arr)
        queues[k] = arr
    totals = {k: len(v) for k, v in queues.items() if v}
    n_tot = sum(totals.values())
    if n_tot == 0:
        return []
    pos = {k: 0 for k in totals}
    out: list[int] = []
    for step in range(n_tot):
        # Pick domain most behind its proportional schedule
        best_k = None
        best_deficit = -1e18
        for k, tot in totals.items():
            if pos[k] >= tot:
                continue
            expected = (step + 1) * (tot / n_tot)
            deficit = expected - pos[k]
            if deficit > best_deficit:
                best_deficit = deficit
                best_k = k
        assert best_k is not None
        out.append(queues[best_k][pos[best_k]])
        pos[best_k] += 1
    return out


def build_developmental_splits(
    bundle: dict,
    *,
    holdout_per_domain: int = 12,
    seed: int = 20261210,
) -> dict:
    """Build stratified holdout set + 4-ring forward (`0->8yr`) & strict-reverse (`8->0yr`) orders.

    Inside each ring (`ring1_0_2`, `ring2_2_4`, `ring3_4_6`, `ring4_6_8`), all domains are smoothly
    interleaved so everyday/street/nature recur continuously and `classic_art_material_base` is
    uniformly spaced through `ring4_6_8` (never dumped at the tail).
    """
    meta = bundle["meta"]
    vitems = meta["visual_items"]
    titems = meta["text_items"]

    # Hold out stratified images across domains (skipping the tiny ring1 rare-animal cold-pool probes
    # so those stay in ring1_0_2 for genuine L3 cold-pool wake testing!)
    by_dom: dict[str, list[int]] = defaultdict(list)
    for it in vitems:
        if it["domain"] == "animals_stratified" and it.get("sub_bucket") == "animals_low_freq" and it["age_ring"] == "ring1_0_2":
            continue
        by_dom[it["domain"]].append(int(it["index"]))

    rng = random.Random(seed)
    holdout_set: set[int] = set()
    holdout_list: list[int] = []
    for dom in sorted(by_dom.keys()):
        pool = list(by_dom[dom])
        rng.shuffle(pool)
        k = min(holdout_per_domain, max(4, len(pool) // 25))
        chosen = pool[:k]
        holdout_list.extend(chosen)
        holdout_set.update(chosen)

    # Group remaining training visuals by age_ring -> domain and interleave smoothly inside each ring
    vis_by_ring: dict[str, list[int]] = {}
    train_fwd: list[int] = []
    for r_i, rg in enumerate(RINGS):
        dom_groups: dict[str, list[int]] = defaultdict(list)
        for it in vitems:
            idx = int(it["index"])
            if idx not in holdout_set and it["age_ring"] == rg:
                dom_groups[it["domain"]].append(idx)
        ring_seq = _interleave_groups(dom_groups, seed=seed + 100 + r_i)
        vis_by_ring[rg] = ring_seq
        train_fwd.extend(ring_seq)

    # Group texts by age_ring -> domain and interleave smoothly inside each ring
    txt_by_ring: dict[str, list[int]] = {}
    text_fwd: list[int] = []
    for r_i, rg in enumerate(RINGS):
        dom_groups_t: dict[str, list[int]] = defaultdict(list)
        for it in titems:
            if it["age_ring"] == rg:
                dom_groups_t[it["domain"]].append(int(it["index"]))
        ring_tseq = _interleave_groups(dom_groups_t, seed=seed + 200 + r_i)
        txt_by_ring[rg] = ring_tseq
        text_fwd.extend(ring_tseq)

    return {
        "train_fwd": train_fwd,
        "train_rev": list(reversed(train_fwd)),
        "text_fwd": text_fwd,
        "text_rev": list(reversed(text_fwd)),
        "holdout": holdout_list,
        "vis_by_ring": vis_by_ring,
        "txt_by_ring": txt_by_ring,
    }


def calibrate_ebbinghaus_4tier_params(
    bundle: dict,
    n_vis_total: int,
    n_txt_total: int,
    *,
    seed: int = 20260404,
    sieve_multiplier: float = 2.85,
    background_cap: int = 1536,
    l0_horizon_frac: float = 0.085,
    tier_cap_ratios: tuple[float, float, float] = (0.08, 0.26, 0.64),
    pilot_n: int = 1000,
) -> tuple[MultiEyeParams, dict[str, KernelParams], KernelParams, dict]:
    """Pure unsupervised Ebbinghaus 4-tier parameter calibration via KernelParams / MultiEyeParams.

    1. Geometric Ebbinghaus cooling cascade:
       - `sieve_multiplier` in `[2.5, 3.2]` (default 2.85)
       - `forgetting_rate = ln(1 / sink_heat) / (l0_horizon_frac * T)` where `T = N_vis + N_txt`
       - `ring_decay` & `cross_decay` scaled by `1 / (T / 1500)` so cross-ring bridges span the 8-yr arc
       - `background_cap` expanded to `1536` (`1024..2048`) for stable 10x background quantiles
    2. Unsupervised per-eye island granularity calibration (100% symmetric formula across all 6 eyes):
       - Runs a fast pilot (`pilot_n` stratified images) on each eye independently, fits Heaps'-law
         exponent `beta_e` between `pilot_n // 2` and `pilot_n`, projects `M_hat_e(N_vis)`, and maps
         `(0.08, 0.26, 0.64, None)` to per-eye `caps_e = (cap0, cap1, cap2, None)` so coarse-island
         eyes (`color`, `semantic_eye`) never crowd into L0 and fine-island eyes (`comp`, `subject`)
         never starve.
    """
    base_mp = sample_multi_eye_params(np.random.default_rng(seed), 1)[0]
    base_dual = base_mp.dual
    base_k = base_dual.kernel

    total_steps = max(1500, n_vis_total + n_txt_total)
    scale_T = total_steps / 1500.0

    # Ebbinghaus dynamic forgetting rate (fast initial L0 -> slow long-tail L1/L2 via sieve_multiplier)
    eb_forgetting = math.log(1.0 / max(1e-4, base_k.sink_heat)) / max(50.0, l0_horizon_frac * total_steps)
    eb_ring_decay = base_k.ring_decay / scale_T
    eb_cross_decay = base_dual.cross_decay / scale_T

    shared_kernel = replace(
        base_k,
        forgetting_rate=float(eb_forgetting),
        sieve_multiplier=float(sieve_multiplier),
        background_cap=int(background_cap),
        ring_decay=float(eb_ring_decay),
    )
    scaled_dual = replace(base_dual, kernel=shared_kernel, cross_decay=float(eb_cross_decay))
    scaled_mp = replace(base_mp, dual=scaled_dual)

    # Fast unsupervised pilot to measure each eye's natural island granularity `M_hat_e`
    eye_vecs = bundle["eye_vecs"]
    n_avail = len(bundle["meta"]["visual_items"])
    p_n = min(pilot_n, n_avail)
    p_half = max(100, p_n // 2)
    pilot_idxs = np.linspace(0, n_avail - 1, p_n, dtype=int).tolist()

    pilot_kp = replace(shared_kernel, caps=(None, None, None, None), background_cap=min(background_cap, 512))
    eye_kernel_params: dict[str, KernelParams] = {}
    granularity_report: dict[str, dict] = {}

    r0, r1, r2 = tier_cap_ratios
    for eye in EYE_NAMES_V6:
        X = eye_vecs[eye]
        oc = MultiEyeAdaptiveOcean(int(X.shape[1]), pilot_kp)
        m_half = 1
        for k_i, vi in enumerate(pilot_idxs, 1):
            oc.observe(X[vi], obs_id=f"p_{k_i}")
            if k_i == p_half:
                m_half = max(1, len(oc.layers[3]))
        m_full = max(1, len(oc.layers[3]))
        beta = math.log(max(1.01, m_full / max(1.0, m_half))) / math.log(max(1.01, p_n / max(1.0, p_half)))
        beta = max(0.15, min(0.88, beta))
        m_hat = m_full * ((n_vis_total / max(1.0, p_n)) ** beta)
        c0 = max(3, int(round(r0 * m_hat)))
        c1 = max(c0 + 4, int(round(r1 * m_hat)))
        c2 = max(c1 + 8, int(round(r2 * m_hat)))
        eye_kernel_params[eye] = replace(shared_kernel, caps=(c0, c1, c2, None))
        granularity_report[eye] = {
            "pilot_m_half": int(m_half),
            "pilot_m_full": int(m_full),
            "heaps_beta": round(beta, 3),
            "projected_m_hat": round(m_hat, 1),
            "calibrated_caps": [c0, c1, c2, None],
        }

    # Shared semantic bridge ocean (receives 2 visual semantic vecs + ~3.3 text chunks per step)
    X_sem = bundle["vis_sem_txt"]
    oc_s = MultiEyeAdaptiveOcean(int(X_sem.shape[1]), pilot_kp)
    m_sh = 1
    for k_i, vi in enumerate(pilot_idxs, 1):
        oc_s.observe(eye_vecs["semantic_eye"][vi], obs_id=f"ps_i_{k_i}")
        oc_s.observe(X_sem[vi], obs_id=f"ps_t_{k_i}")
        if k_i == p_half:
            m_sh = max(1, len(oc_s.layers[3]))
    m_sf = max(1, len(oc_s.layers[3]))
    beta_s = max(0.15, min(0.88, math.log(max(1.01, m_sf / max(1.0, m_sh))) / math.log(max(1.01, p_n / max(1.0, p_half)))))
    m_hat_s = m_sf * ((total_steps / max(1.0, p_n)) ** beta_s)
    sc0 = max(6, int(round(r0 * m_hat_s)))
    sc1 = max(sc0 + 8, int(round(r1 * m_hat_s)))
    sc2 = max(sc1 + 16, int(round(r2 * m_hat_s)))
    semantic_kp = replace(shared_kernel, caps=(sc0, sc1, sc2, None))
    granularity_report["_shared_semantic_bridge"] = {
        "pilot_m_half": int(m_sh),
        "pilot_m_full": int(m_sf),
        "heaps_beta": round(beta_s, 3),
        "projected_m_hat": round(m_hat_s, 1),
        "calibrated_caps": [sc0, sc1, sc2, None],
    }

    cal_info = {
        "total_steps_T": int(total_steps),
        "scale_vs_1x": round(scale_T, 2),
        "forgetting_rate": round(eb_forgetting, 6),
        "sieve_multiplier": sieve_multiplier,
        "l0_horizon_frac": l0_horizon_frac,
        "background_cap": background_cap,
        "ring_decay": round(eb_ring_decay, 6),
        "cross_decay": round(eb_cross_decay, 6),
        "symmetric_tier_cap_ratios": list(tier_cap_ratios),
        "per_eye_granularity": granularity_report,
    }
    return scaled_mp, eye_kernel_params, semantic_kp, cal_info


def measure_ocean_4tier_health(ocean: EqualizedFiveOcean, asset_meta_by_id: dict | None = None) -> dict:
    """Measure exact L0/L1/L2/L3 exclusive resident island counts, observation shares, and background health."""
    out: dict[str, dict] = {}
    all_oceans = [(e, ocean.eyes[e]) for e in ocean.eye_names] + [("_shared_semantic_bridge", ocean.semantic)]
    for name, oc in all_oceans:
        l0_ids = set(oc.layers[0].keys())
        l1_ids = set(oc.layers[1].keys())
        l2_ids = set(oc.layers[2].keys())
        l3_ids = set(oc.layers[3].keys())
        # Exclusive shallowest-resident tier assignment (matches `_descent` short-circuit priority!)
        ex_l0 = l0_ids
        ex_l1 = l1_ids - l0_ids
        ex_l2 = l2_ids - l0_ids - l1_ids
        ex_l3 = l3_ids - l0_ids - l1_ids - l2_ids
        n_tot_isl = max(1, len(l3_ids))

        obs_l0 = sum(len(oc.layers[3][lid].obs_ids) for lid in ex_l0 if lid in oc.layers[3])
        obs_l1 = sum(len(oc.layers[3][lid].obs_ids) for lid in ex_l1 if lid in oc.layers[3])
        obs_l2 = sum(len(oc.layers[3][lid].obs_ids) for lid in ex_l2 if lid in oc.layers[3])
        obs_l3 = sum(len(oc.layers[3][lid].obs_ids) for lid in ex_l3 if lid in oc.layers[3])
        obs_tot = max(1, obs_l0 + obs_l1 + obs_l2 + obs_l3)

        bg_info: dict = {
            "bg_len": len(oc._background),
            "bg_cap": oc.params.background_cap,
            "raw_floor": round(float(oc.raw_floor), 4),
            "merge_overlap": round(float(oc.adaptive_merge_overlap), 4),
            "probe_overlap": round(float(oc.adaptive_probe_overlap), 4),
        }
        if asset_meta_by_id is not None and name != "_shared_semantic_bridge":
            bg_doms = Counter(
                asset_meta_by_id[oid]["domain"]
                for oid, _, _ in oc._background
                if oid in asset_meta_by_id
            )
            bg_tot = sum(bg_doms.values()) or 1
            bg_info["bg_classic_art_share"] = round(bg_doms.get("classic_art_material_base", 0) / bg_tot, 4)
            bg_info["bg_top3_domains"] = {d: round(c / bg_tot, 3) for d, c in bg_doms.most_common(3)}

        out[name] = {
            "caps": list(oc.params.caps),
            "raw_layer_islands": [len(l0_ids), len(l1_ids), len(l2_ids), len(l3_ids)],
            "exclusive_tier_islands": {
                "L0": len(ex_l0),
                "L1": len(ex_l1),
                "L2": len(ex_l2),
                "L3_cold": len(ex_l3),
            },
            "exclusive_lineage_shares": {
                "L0": round(len(ex_l0) / n_tot_isl, 4),
                "L1": round(len(ex_l1) / n_tot_isl, 4),
                "L2": round(len(ex_l2) / n_tot_isl, 4),
                "L3_cold": round(len(ex_l3) / n_tot_isl, 4),
            },
            "exclusive_obs_shares": {
                "L0": round(obs_l0 / obs_tot, 4),
                "L1": round(obs_l1 / obs_tot, 4),
                "L2": round(obs_l2 / obs_tot, 4),
                "L3_cold": round(obs_l3 / obs_tot, 4),
            },
            "total_observations": obs_tot,
            "background_health": bg_info,
        }
    return out


def populate_6eye_ebbinghaus_ocean(
    vis_order: list[int],
    text_order: list[int],
    bundle: dict,
    params: MultiEyeParams,
    eye_kernel_params: dict[str, KernelParams],
    semantic_kernel_params: KernelParams,
    *,
    ring_boundaries: list[tuple[str, int]] | None = None,
    log_prefix: str = "V1_V6_fwd_10x",
) -> tuple[EqualizedFiveOcean, list[dict]]:
    """Populate a 6-Eye EqualizedFiveOcean with Ebbinghaus 4-tier memory pools, recording
    ring-by-ring 4-tier occupancy and background health."""
    meta = bundle["meta"]
    eye_vecs = bundle["eye_vecs"]
    vis_sem_txt = bundle["vis_sem_txt"]
    txt_chunks = bundle["txt_chunks"]
    vitems = meta["visual_items"]
    titems = meta["text_items"]
    vis_descs = meta["vis_descs"]
    doc_offsets = meta["doc_chunk_offsets"]
    doc_labels = meta["doc_chunk_labels"]
    asset_meta = {it["asset_id"]: it for it in vitems}

    eye_dims = {e: int(eye_vecs[e].shape[1]) for e in EYE_NAMES_V6}
    d_s = int(vis_sem_txt.shape[1])
    ocean = EqualizedFiveOcean(
        eye_dims,
        d_s,
        params=params,
        eye_kernel_params=eye_kernel_params,
        semantic_kernel_params=semantic_kernel_params,
    )

    boundary_map: dict[int, str] = {}
    if ring_boundaries:
        for rname, end_cnt in ring_boundaries:
            boundary_map[end_cnt] = rname

    n_v = len(vis_order)
    n_t = len(text_order)
    t_cursor = 0
    ring_logs: list[dict] = []
    t0 = perf_counter()

    for step_i, vi in enumerate(vis_order, 1):
        it = vitems[vi]
        e_vec = {e: eye_vecs[e][vi] for e in EYE_NAMES_V6}
        s_vecs = [eye_vecs["semantic_eye"][vi], vis_sem_txt[vi]]
        desc_lbl = vis_descs[vi][:64]
        dom_lbl = f"{it['domain']}/{it.get('sub_bucket', '')}"
        ocean.observe_multimodal(
            e_vec,
            s_vecs,
            obs_id=it["asset_id"],
            sem_labels=[dom_lbl, desc_lbl],
            vis_label=it["title"][:80],
        )
        if n_t > 0:
            target_t = int(round(step_i * n_t / max(1, n_v)))
            while t_cursor < target_t and t_cursor < n_t:
                ti = text_order[t_cursor]
                a, b = doc_offsets[ti]
                if b > a:
                    ocean.observe_text_episode(
                        [txt_chunks[k] for k in range(a, b)],
                        doc_id=titems[ti]["doc_id"],
                        sem_labels=doc_labels[ti],
                    )
                t_cursor += 1

        if step_i % 1500 == 0 or step_i == n_v:
            print(
                f"  [{log_prefix}] ingested {step_i}/{n_v} visuals + {t_cursor}/{n_t} texts "
                f"(clock={ocean.step}, {perf_counter() - t0:.1f}s)",
                flush=True,
            )

        if step_i in boundary_map:
            rname = boundary_map[step_i]
            health = measure_ocean_4tier_health(ocean, asset_meta)
            # Compute mean exclusive lineage & obs shares across all 6 visual eyes
            mean_lin = {
                t: round(float(np.mean([health[e]["exclusive_lineage_shares"][t] for e in EYE_NAMES_V6])), 4)
                for t in ("L0", "L1", "L2", "L3_cold")
            }
            mean_obs = {
                t: round(float(np.mean([health[e]["exclusive_obs_shares"][t] for e in EYE_NAMES_V6])), 4)
                for t in ("L0", "L1", "L2", "L3_cold")
            }
            ring_logs.append({
                "ring_completed": rname,
                "visuals_ingested": step_i,
                "texts_ingested": t_cursor,
                "ocean_clock_step": int(ocean.step),
                "elapsed_sec": round(perf_counter() - t0, 1),
                "mean_6eye_exclusive_lineage_shares": mean_lin,
                "mean_6eye_exclusive_obs_shares": mean_obs,
                "per_ocean_health": health,
            })
            print(
                f"  [{log_prefix} @ {rname}] lineage={mean_lin} | obs={mean_obs}",
                flush=True,
            )

    return ocean, ring_logs


def save_frozen_ocean_snapshot(
    ocean: EqualizedFiveOcean,
    meta_payload: dict,
    pkl_path: Path = V6_SNAPSHOT_PKL,
    meta_path: Path = V6_SNAPSHOT_META,
) -> dict:
    """Persist frozen 6-ocean state with SHA-256 checksum (clears transient view caches first)."""
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    # Clear transient rebuildable caches to minimize snapshot size & ensure clean reload
    for oc in (*ocean.eyes.values(), ocean.semantic):
        oc._invalidate()
    if hasattr(ocean, "_v5_bg_dist_cache"):
        ocean._v5_bg_dist_cache = {}
    if hasattr(ocean, "_v6_fast_pack_cache"):
        ocean._v6_fast_pack_cache = {}

    tmp = pkl_path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(ocean, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(pkl_path)

    h = sha256()
    with open(pkl_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    size_mb = round(pkl_path.stat().st_size / (1024 * 1024), 2)

    full_meta = {
        **meta_payload,
        "snapshot_file": pkl_path.name,
        "snapshot_sha256": digest,
        "snapshot_size_mb": size_mb,
    }
    meta_path.write_text(json.dumps(full_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return full_meta


def load_frozen_ocean_snapshot(
    pkl_path: Path = V6_SNAPSHOT_PKL,
    meta_path: Path = V6_SNAPSHOT_META,
) -> tuple[EqualizedFiveOcean, dict, float]:
    """Load frozen 6-ocean snapshot with strict SHA-256 verification and report reload latency."""
    t0 = perf_counter()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = meta["snapshot_sha256"]
    h = sha256()
    with open(pkl_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise RuntimeError(f"Snapshot SHA-256 mismatch: expected={expected}, actual={actual}")
    with open(pkl_path, "rb") as f:
        ocean = pickle.load(f)
    return ocean, meta, round(perf_counter() - t0, 3)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    t0 = perf_counter()
    before_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in ALL_PROTECTED}

    bundle = load_v6_10x_bundle()
    splits = build_developmental_splits(bundle, holdout_per_domain=12)
    train_fwd = splits["train_fwd"]
    text_fwd = splits["text_fwd"]
    print(
        f"=== V2.0 Phase 4: Building V1_V6_fwd_10x (train_vis={len(train_fwd)}, "
        f"train_txt={len(text_fwd)}, holdout={len(splits['holdout'])}) ===",
        flush=True,
    )

    params, eye_kps, sem_kp, cal_info = calibrate_ebbinghaus_4tier_params(
        bundle, len(train_fwd), len(text_fwd)
    )
    print("[Ebbinghaus 4-Tier Calibration]", json.dumps(cal_info, indent=2), flush=True)

    # Compute exact ring boundaries along train_fwd
    boundaries: list[tuple[str, int]] = []
    acc = 0
    for rg in RINGS:
        acc += len(splits["vis_by_ring"][rg])
        boundaries.append((rg, acc))

    ocean_fwd, ring_logs = populate_6eye_ebbinghaus_ocean(
        train_fwd,
        text_fwd,
        bundle,
        params,
        eye_kps,
        sem_kp,
        ring_boundaries=boundaries,
        log_prefix="V1_V6_fwd_10x",
    )

    snap_meta = save_frozen_ocean_snapshot(
        ocean_fwd,
        {
            "version": "V2.0_V1_V6_fwd_10x",
            "n_train_visual": len(train_fwd),
            "n_train_text": len(text_fwd),
            "n_holdout": len(splits["holdout"]),
            "calibration": cal_info,
            "ring_logs": ring_logs,
            "build_elapsed_sec": round(perf_counter() - t0, 1),
        },
    )
    # Verify instant reload + SHA-256 check!
    _, _, reload_sec = load_frozen_ocean_snapshot()
    print(
        f"=== V1_V6_fwd_10x FROZEN SNAPSHOT SAVED: {snap_meta['snapshot_size_mb']} MB, "
        f"SHA-256={snap_meta['snapshot_sha256'][:16]}..., reload={reload_sec}s ===",
        flush=True,
    )

    after_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in ALL_PROTECTED}
    assert before_sha == after_sha, "Protected Phase-1/Phase-2 file was modified!"


if __name__ == "__main__":
    main()
