"""VisualOcean V4.0 — Pathfinder & 16-Character Quantitative Evaluation Benchmark.

Evaluates packaged V4.0 character bundles in the configured character directory on:
  1. B-chain held-out full-mask & 4->1 conditional NLL, Best4 cosine, effective modes
  2. Epistemic Reality-Frame cross-attention separation (`first_person_world` vs `world_within_world`)
  3. Pairwise aesthetic divergence matrix across all evaluated characters on shared held-out probes
  4. Cold-pool (`L3`) retention, open-sea immunity (`0/64`), and lightweight bundle sizes (MB)
  5. `V4-D10` 1-hop object association divergence across fixed multi-anchor test scenes
  6. Local product-state `ΔN=500` light-sleep latency benchmark
"""

from __future__ import annotations

import os
import argparse
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

sys.dont_write_bytecode = True
V4_TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = V4_TRAIN_DIR.parent
PHASE4_DIR = ROOT_DIR / "phase4"
PHASE2_DIR = ROOT_DIR / "phase2"
for _p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR, V4_TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from reality_frame_tags import SOURCE_MEDIUM_TO_IDX
from track_b_memory_transformer import (
    ACTUATOR_EYES_V7,
    EYE_EFF_DIM,
    memory_bank_to_tensors,
    spherical_mixture_log_prob,
)
from v4_dream_trainer import ProductCharacterAgent, extract_v4_memory_bank
from v4_object_skin import V4ObjectSkin
from v4_ocean_engine import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DB_PATH,
    EYE_NAMES_V7,
    LEAF_CHARACTERS,
    PATHFINDER_LEAVES,
    FeatureCache,
)

DEFAULT_CHAR_DIR = Path(os.environ.get("VISUALOCEAN_CACHE_ROOT") or (Path(__file__).resolve().parent.parent / "cache")) / "_v4_characters"

PROBE_SCENES_D10: dict[str, list[str]] = {
    "campfire_night": ["forest", "campfire", "tent"],
    "midnight_desk": ["window", "desk", "lamp"],
    "sunny_garden": ["garden", "flower", "sunlight"],
    "urban_street": ["street", "building", "car"],
    "ocean_coast": ["ocean", "beach", "sky"],
}


def build_shared_probe_set(db_path: Path, cache: FeatureCache, n_per_medium: int = 64, seed: int = 20261205) -> tuple[list[str], list[int]]:
    """Build a stratified probe set from reserve (unassigned) kept visuals across all 4 visual media."""
    con = sqlite3.connect(db_path, timeout=60)
    rng = np.random.default_rng(seed)
    probe_ids: list[str] = []
    probe_meds: list[int] = []
    for med in ("lived_reality", "print_art_magazine", "film_tv", "game_virtual"):
        rows = con.execute(
            """
            SELECT a.asset_id FROM assets a
            LEFT JOIN pool_assignments pa ON pa.asset_id = a.asset_id
            WHERE a.prefilter_status = 'kept' AND a.source_medium = ? AND pa.asset_id IS NULL
            ORDER BY a.asset_id
            """,
            (med,),
        ).fetchall()
        cands = [r[0] for r in rows if cache.has_visual(r[0])]
        if not cands:
            raise RuntimeError(f"Zero strictly unassigned held-out reserve visuals for medium={med}")
        take = min(n_per_medium, len(cands))
        if take > 0:
            idxs = rng.choice(len(cands), size=take, replace=False)
            for idx in idxs:
                probe_ids.append(cands[int(idx)])
                probe_meds.append(int(SOURCE_MEDIUM_TO_IDX[med]))
    con.close()
    return probe_ids, probe_meds


@torch.no_grad()
def evaluate_single_character(
    char_dir: Path,
    probe_vecs: dict[str, torch.Tensor],
    probe_meds: np.ndarray,
    *,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    agent = ProductCharacterAgent.load_bundle(char_dir, device=str(dev))
    meta = json.loads((char_dir / "manifest.json").read_text(encoding="utf-8"))
    skin = V4ObjectSkin.load(char_dir / "object_skin.json")

    bank = extract_v4_memory_bank(agent.v4_ocean.ocean, frame_lookup=agent.frame_lookup, include_l3_ballast=True)
    mem_t = memory_bank_to_tensors(bank, dev)
    B = len(probe_meds)

    m_all = {e: torch.ones((B,), dtype=torch.bool, device=dev) for e in ACTUATOR_EYES_V7}
    out_all = agent.trainer.model(probe_vecs, m_all, mem_t, return_attn=True)

    full_nlls, full_b4, eff_modes = [], [], []
    top_mode_vecs: dict[str, np.ndarray] = {}
    for e in ACTUATOR_EYES_V7:
        pred = out_all["preds"][e]
        lp, cs = spherical_mixture_log_prob(pred, probe_vecs[e], EYE_EFF_DIM[e])
        full_nlls.append(float(-lp.mean().item()))
        full_b4.append(float(cs.max(dim=-1).values.mean().item()))
        pi = torch.softmax(pred["pi_logits"], dim=-1)
        h = -(pi * torch.log(pi + 1e-8)).sum(dim=-1)
        eff_modes.append(float(torch.exp(h).mean().item()))
        # Weighted mixture mean direction on sphere for inter-character divergence
        w_mu = (pi.unsqueeze(-1) * pred["mu"]).sum(dim=1)
        w_mu = w_mu / torch.clamp(w_mu.norm(dim=-1, keepdim=True), min=1e-8)
        top_mode_vecs[e] = w_mu.cpu().numpy()

    cond_nlls, cond_b4 = {}, {}
    for target_e in ACTUATOR_EYES_V7:
        m_loo = {e: torch.full((B,), e == target_e, dtype=torch.bool, device=dev) for e in ACTUATOR_EYES_V7}
        out_c = agent.trainer.model(probe_vecs, m_loo, mem_t)
        lp, cs = spherical_mixture_log_prob(out_c["preds"][target_e], probe_vecs[target_e], EYE_EFF_DIM[target_e])
        cond_nlls[target_e] = round(float(-lp.mean().item()), 4)
        cond_b4[target_e] = round(float(cs.max(dim=-1).values.mean().item()), 4)

    # Epistemic Reality-Frame attention split
    last_aw = out_all["attn_maps"][-1].mean(dim=1)  # (B, M)
    attn_by_med = torch.matmul(last_aw, mem_t["frame_dists"]).cpu().numpy()  # (B, 5)
    real_m = probe_meds == 0
    www_m = probe_meds > 0
    attn_real = attn_by_med[real_m].mean(axis=0) if np.any(real_m) else attn_by_med.mean(axis=0)
    attn_www = attn_by_med[www_m].mean(axis=0) if np.any(www_m) else attn_by_med.mean(axis=0)

    # V4-D10 1-hop object suggestions on fixed anchor scenes
    d10_samples = {}
    for sc_name, anchors in PROBE_SCENES_D10.items():
        sug = skin.suggest_complementary_objects(anchors, entropy_gap=0.65, reality_frame="first_person_world")
        d10_samples[sc_name] = [x["tag"] for x in sug]

    # Measure real local light-sleep latency (record 16 live probe observations + execute full 12-step replay)
    t_ls = perf_counter()
    agent.delta_n_threshold = 999999  # trigger explicitly after feeding 16 real experiences
    for i in range(16):
        v_dict = {e: probe_vecs[e][i].cpu().numpy().astype(np.float64) for e in EYE_NAMES_V7}
        agent.record_experience(v_dict, f"probe_ls_{i}", medium="lived_reality")
    agent.pending_delta_n = 500
    with torch.enable_grad():
        ls_res = agent.run_light_sleep(cache=None)
    assert not ls_res.get("skipped") and ls_res.get("steps", 0) > 0, f"Light sleep benchmark skipped: {ls_res}"
    ls_sec = round(perf_counter() - t_ls, 3)

    metrics = {
        "char_id": meta["char_id"],
        "bundle_mb": meta["bundle_mb"],
        "files_mb": meta["files_mb"],
        "total_impressions": meta["total_impressions"],
        "bchain_n_params": meta["bchain_n_params"],
        "kv_tiers": bank["tier_counts"],
        "full_mask_nll": round(float(np.mean(full_nlls)), 4),
        "full_mask_best4_cos": round(float(np.mean(full_b4)), 4),
        "cond_4to1_nll_mean": round(float(np.mean(list(cond_nlls.values()))), 4),
        "cond_4to1_best4_cos_mean": round(float(np.mean(list(cond_b4.values()))), 4),
        "effective_modes_mean": round(float(np.mean(eff_modes)), 2),
        "reality_frame_attn_on_real": {
            "first_person_world": round(float(attn_real[0]), 4),
            "world_within_world": round(float(attn_real[1:].sum()), 4),
        },
        "reality_frame_attn_on_www": {
            "first_person_world": round(float(attn_www[0]), 4),
            "world_within_world": round(float(attn_www[1:].sum()), 4),
        },
        "cold_pool_retention": meta["health"]["cold_pool_retention"],
        "open_sea_hits_of_64": meta["health"]["open_sea_hits_of_64"],
        "d10_samples": d10_samples,
        "local_light_sleep_sec": ls_sec,
        "local_light_sleep_loss_end": ls_res.get("loss_end"),
    }
    return metrics, top_mode_vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V4.0 character bundles (Pathfinder or Full 16).")
    parser.add_argument("--char-dir", type=Path, default=DEFAULT_CHAR_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--chars", type=str, default="auto", help="'auto', 'pathfinder', 'full', or comma-separated IDs")
    parser.add_argument("--n-per-medium", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.chars == "pathfinder":
        char_ids = list(PATHFINDER_LEAVES)
    elif args.chars == "full":
        char_ids = list(LEAF_CHARACTERS)
    elif args.chars == "auto":
        char_ids = [c for c in LEAF_CHARACTERS if (args.char_dir / c / "manifest.json").exists()]
    else:
        char_ids = [c.strip() for c in args.chars.split(",") if c.strip()]

    assert char_ids, f"No packaged characters found under {args.char_dir}"
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    cache = FeatureCache(args.cache_dir)
    probe_ids, probe_meds = build_shared_probe_set(args.db, cache, n_per_medium=args.n_per_medium)
    np_batch = cache.get_visual_batch(probe_ids)
    probe_vecs = {e: torch.from_numpy(np_batch[e]).to(dev) for e in EYE_NAMES_V7}
    probe_meds_np = np.array(probe_meds, dtype=np.int64)

    print(f"=== V4.0 Character Evaluation | {len(char_ids)} chars | {len(probe_ids)} stratified probes ===", flush=True)
    per_char: dict[str, Any] = {}
    pred_dirs: dict[str, dict[str, np.ndarray]] = {}
    for cid in char_ids:
        m, dirs = evaluate_single_character(args.char_dir / cid, probe_vecs, probe_meds_np, device=str(dev))
        per_char[cid] = m
        pred_dirs[cid] = dirs
        print(
            f"  [{cid}] bundle={m['bundle_mb']}MB | NLL={m['full_mask_nll']} | B4cos={m['full_mask_best4_cos']} | "
            f"RF(real->FPW={m['reality_frame_attn_on_real']['first_person_world']:.3f}, www->WWW={m['reality_frame_attn_on_www']['world_within_world']:.3f}) | "
            f"LS={m['local_light_sleep_sec']}s | open_sea_max={max(m['open_sea_hits_of_64'].values())}/64",
            flush=True,
        )

    # Pairwise aesthetic divergence matrix (mean 1 - cosine across all 5 actuator eyes)
    div_matrix: dict[str, dict[str, float]] = {}
    off_diag: list[float] = []
    for a in char_ids:
        div_matrix[a] = {}
        for b in char_ids:
            if a == b:
                div_matrix[a][b] = 0.0
                continue
            eye_ds = []
            for e in ACTUATOR_EYES_V7:
                cos_ab = float(np.sum(pred_dirs[a][e] * pred_dirs[b][e], axis=-1).mean())
                eye_ds.append(max(0.0, 1.0 - cos_ab))
            d_ab = round(float(np.mean(eye_ds)), 4)
            div_matrix[a][b] = d_ab
            if a < b:
                off_diag.append(d_ab)

    # V4-D10 pairwise Jaccard dissimilarity across fixed scenes
    d10_div_vals: list[float] = []
    for i, a in enumerate(char_ids):
        for b in char_ids[i + 1 :]:
            for sc in PROBE_SCENES_D10:
                sa = set(per_char[a]["d10_samples"].get(sc, []))
                sb = set(per_char[b]["d10_samples"].get(sc, []))
                if sa or sb:
                    d10_div_vals.append(1.0 - len(sa & sb) / max(1, len(sa | sb)))

    summary = {
        "n_characters": len(char_ids),
        "char_ids": char_ids,
        "n_probes": len(probe_ids),
        "pairwise_aesthetic_divergence_mean": round(float(np.mean(off_diag)), 4) if off_diag else 0.0,
        "pairwise_aesthetic_divergence_min": round(float(np.min(off_diag)), 4) if off_diag else 0.0,
        "pairwise_aesthetic_divergence_max": round(float(np.max(off_diag)), 4) if off_diag else 0.0,
        "d10_object_jaccard_divergence_mean": round(float(np.mean(d10_div_vals)), 4) if d10_div_vals else 0.0,
        "max_open_sea_hits_any_char": max(max(m["open_sea_hits_of_64"].values()) for m in per_char.values()),
        "min_cold_pool_retention_any_char": min(min(m["cold_pool_retention"].values()) for m in per_char.values()),
        "mean_bundle_mb": round(float(np.mean([m["bundle_mb"] for m in per_char.values()])), 2),
        "mean_light_sleep_sec": round(float(np.mean([m["local_light_sleep_sec"] for m in per_char.values()])), 3),
        "pairwise_divergence_matrix": div_matrix,
        "per_character": per_char,
    }

    out_p = args.out_json or (args.char_dir / f"eval_report_{len(char_ids)}chars.json")
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== EVAL COMPLETE -> {out_p} ===", flush=True)
    print(
        f"Mean pairwise aesthetic divergence: {summary['pairwise_aesthetic_divergence_mean']} "
        f"(min={summary['pairwise_aesthetic_divergence_min']}, max={summary['pairwise_aesthetic_divergence_max']}) | "
        f"D10 Jaccard div: {summary['d10_object_jaccard_divergence_mean']} | "
        f"Cold retention min: {summary['min_cold_pool_retention_any_char']} | "
        f"Open-sea max: {summary['max_open_sea_hits_any_char']}/64 | "
        f"Mean bundle: {summary['mean_bundle_mb']} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
