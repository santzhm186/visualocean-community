"""VisualOcean V4.0 — Resumable 4-Level Developmental Branching Tree Runner.

Executes the full 462 branch-month / 16-character developmental tree (or the 4-role Pathfinder Gate
`B1, B8, G1, G7` per `V4-D7`) strictly on 100.00% both-approved assets from `v4_assets.sqlite`
using the offline NVMe 7-eye feature cache (`<CACHE_ROOT>/_v4_7eye_cache`).

Checkpoints every branch boundary (`ROOT_COLD@3-12`, `M_TRUNK@8-3`, `F_TRUNK@8-3`, 4 Stage-8
branches, 8 Stage-9 branches, 16 Stage-10 leaves) so Pathfinder checkpoints are reused verbatim
when fanning out to all 16 characters!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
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

from v4_dream_trainer import V4DreamConfig, V4DreamTrainer
from v4_object_skin import V4ObjectSkin
from v4_ocean_engine import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_MANIFEST_PATH,
    EYE_NAMES_V7,
    LEAF_CHARACTERS,
    PATHFINDER_LEAVES,
    FeatureCache,
    ManifestTree,
    V4DevelopmentalOcean,
    calibrate_v4_ocean_params,
    verify_frozen_hashes,
)

DEFAULT_CKPT_DIR = Path(os.environ.get("VISUALOCEAN_CACHE_ROOT") or (Path(__file__).resolve().parent.parent / "cache")) / "_v4_checkpoints"
DEFAULT_OUT_DIR = Path(os.environ.get("VISUALOCEAN_CACHE_ROOT") or (Path(__file__).resolve().parent.parent / "cache")) / "_v4_characters"


def _branch_ckpt_paths(ckpt_dir: Path, branch_id: str) -> tuple[Path, Path, Path]:
    bdir = ckpt_dir / branch_id
    return bdir / "ocean.pkl", bdir / "trainer.pt", bdir / "meta.json"


def _package_leaf_character(
    char_id: str,
    v4_ocean: V4DevelopmentalOcean,
    trainer: V4DreamTrainer,
    tree: ManifestTree,
    out_dir: Path,
    *,
    tag_embed_fn=None,
) -> dict[str, Any]:
    """Package a completed 10-12 character into a lightweight product-ready bundle."""
    cdir = out_dir / char_id
    cdir.mkdir(parents=True, exist_ok=True)

    ocean_p = v4_ocean.save(cdir / "ocean.pkl")
    bchain_p = trainer.export_fp16_weights(cdir / "bchain_fp16.pt")

    skin = V4ObjectSkin.build_from_ocean(
        v4_ocean,
        tree.object_tags_lookup,
        tree.frame_lookup,
        char_id=char_id,
        tag_embed_fn=tag_embed_fn,
    )
    skin_p = skin.save(cdir / "object_skin.json")

    health = v4_ocean.get_health_stats(check_open_sea=True)
    # Save compact frame_lookup subset for obs_ids currently in this character's ocean
    obs_subset: dict[str, int] = {}
    for aid, _, med_idx, _ in v4_ocean.visual_history:
        obs_subset[aid] = int(med_idx)

    bundle_bytes = ocean_p.stat().st_size + bchain_p.stat().st_size + skin_p.stat().st_size
    manifest = {
        "char_id": char_id,
        "version": "v4.0",
        "stage_month": v4_ocean.stage_month,
        "global_month": v4_ocean.global_month,
        "total_impressions": v4_ocean.total_impressions,
        "bchain_n_params": trainer.n_params,
        "bchain_total_sleep_steps": trainer.total_sleep_steps,
        "dream_cfg": asdict(trainer.cfg),
        "health": health,
        "bundle_mb": round(bundle_bytes / (1024 * 1024), 2),
        "files_mb": {
            "ocean.pkl": round(ocean_p.stat().st_size / (1024 * 1024), 2),
            "bchain_fp16.pt": round(bchain_p.stat().st_size / (1024 * 1024), 2),
            "object_skin.json": round(skin_p.stat().st_size / (1024 * 1024), 2),
        },
        "sleep_summary": {
            "n_sleeps": len(trainer.sleep_logs),
            "first_loss": trainer.sleep_logs[0]["loss_start"] if trainer.sleep_logs else None,
            "last_loss": trainer.sleep_logs[-1]["loss_end"] if trainer.sleep_logs else None,
        },
        "frame_lookup_subset": obs_subset,
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run_branch(
    branch_id: str,
    tree: ManifestTree,
    cache: FeatureCache,
    ckpt_dir: Path,
    out_dir: Path,
    cfg: V4DreamConfig,
    *,
    device: str = "cuda",
    calibration_bundle: tuple | None = None,
    tag_embed_fn=None,
) -> dict[str, Any]:
    ocean_p, trainer_p, meta_p = _branch_ckpt_paths(ckpt_dir, branch_id)
    if ocean_p.exists() and trainer_p.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        # Ensure leaf bundle is also packaged if this is a leaf
        if branch_id in LEAF_CHARACTERS and not (out_dir / branch_id / "manifest.json").exists():
            oc = V4DevelopmentalOcean.load(ocean_p)
            tr = V4DreamTrainer.load_state(trainer_p, device=device)
            _package_leaf_character(branch_id, oc, tr, tree, out_dir, tag_embed_fn=tag_embed_fn)
        print(f"[SKIP cached] {branch_id} (impressions={meta.get('total_impressions')}, sleep_steps={meta.get('total_sleep_steps')})", flush=True)
        return meta

    t0 = perf_counter()
    parent_id = tree.branch_parent.get(branch_id)
    if parent_id is None:
        assert calibration_bundle is not None
        scaled_mp, eye_kps, sem_kp, _gran = calibration_bundle
        v4_ocean = V4DevelopmentalOcean.create_fresh(scaled_mp, eye_kps, sem_kp, branch_id=branch_id)
        trainer = V4DreamTrainer(cfg, device=device, seed=20261207)
    else:
        p_oc, p_tr, _ = _branch_ckpt_paths(ckpt_dir, parent_id)
        if not (p_oc.exists() and p_tr.exists()):
            raise RuntimeError(f"Missing parent checkpoint for {branch_id}: parent={parent_id}")
        v4_ocean = V4DevelopmentalOcean.load(p_oc)
        trainer = V4DreamTrainer.load_state(p_tr, device=device)

    months_map = tree.branch_months[branch_id]
    sorted_months = sorted(months_map.keys())
    seed_offset = int(sha256(branch_id.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(20261207 + seed_offset)

    is_cold_branch = branch_id == "ROOT_COLD"
    dreams_this_branch = 0

    for idx_m, gm in enumerate(sorted_months, 1):
        eps = months_map[gm]
        stage = int(eps[0]["stage"])
        month_in_stage = int(eps[0]["month_in_stage"])
        sm = str(eps[0]["stage_month"])

        m_rec = v4_ocean.feed_month(
            eps,
            tree.pool_to_assets,
            cache,
            tree.frame_lookup,
            is_cold_stage=is_cold_branch,
            advance_rest=(not is_cold_branch),
        )

        # Periodic compaction every 6 months to keep RAM & speed crisp
        if idx_m % 6 == 0:
            v4_ocean.compact_ocean()

        do_dream, dream_kind, lr, steps = trainer.should_dream(stage, month_in_stage)
        d_rec = None
        if do_dream:
            d_rec = trainer.sleep_replay(
                v4_ocean,
                cache,
                tree.frame_lookup,
                lr=lr,
                steps=steps,
                tag=f"{branch_id}@{sm}:{dream_kind}",
                rng=rng,
            )
            dreams_this_branch += 1

        if idx_m == 1 or idx_m == len(sorted_months) or idx_m % 6 == 0 or (d_rec and stage >= 8 and idx_m % 3 == 0):
            d_str = f" | dream={dream_kind} loss={d_rec['loss_start']}->{d_rec['loss_end']} ({d_rec['sec']}s)" if d_rec else ""
            print(
                f"  [{branch_id} @ {sm}] vis={m_rec['vis_fed']} lit={m_rec['lit_fed']} tot={m_rec['total_impressions']}{d_str}",
                flush=True,
            )

    if is_cold_branch:
        sealed_counts = v4_ocean.seal_cold_pool_l3()
        print(f"  [{branch_id}] SEALED Stage 1-3 Cold Pool directly into L3: {sealed_counts}", flush=True)

    v4_ocean.compact_ocean()
    v4_ocean.save(ocean_p)
    trainer.save_state(trainer_p)
    health = v4_ocean.get_health_stats(check_open_sea=(branch_id in ("ROOT_COLD", "M_TRUNK", "F_TRUNK") or branch_id in LEAF_CHARACTERS))

    meta = {
        "branch_id": branch_id,
        "parent_branch_id": parent_id,
        "months_run": len(sorted_months),
        "stage_month_end": v4_ocean.stage_month,
        "total_impressions": v4_ocean.total_impressions,
        "dreams_run": dreams_this_branch,
        "total_sleep_steps": trainer.total_sleep_steps,
        "elapsed_sec": round(perf_counter() - t0, 1),
        "health": health,
    }
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if branch_id in LEAF_CHARACTERS:
        pkg = _package_leaf_character(branch_id, v4_ocean, trainer, tree, out_dir, tag_embed_fn=tag_embed_fn)
        meta["bundle_mb"] = pkg["bundle_mb"]
        print(
            f"[PACKAGED LEAF] {branch_id} -> {out_dir / branch_id} | {pkg['bundle_mb']} MB | "
            f"impressions={v4_ocean.total_impressions} | sleep_steps={trainer.total_sleep_steps} | {meta['elapsed_sec']}s",
            flush=True,
        )
    else:
        print(
            f"[CHECKPOINT] {branch_id} @ {v4_ocean.stage_month} | impressions={v4_ocean.total_impressions} | "
            f"dreams={dreams_this_branch} | {meta['elapsed_sec']}s",
            flush=True,
        )
    return meta


_WORKER_CTX: dict[str, Any] = {}


def _init_branch_worker(
    manifest_str: str,
    db_str: str,
    cache_str: str,
    device: str,
    synonym_align: bool,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    tree = ManifestTree(Path(manifest_str), Path(db_str), strict_approved_only=True)
    cache = FeatureCache(Path(cache_str))
    tag_embed_fn = None
    if synonym_align:
        from semantic_eye_v5 import SemanticEye

        se = SemanticEye(device=device, lazy=False)
        tag_embed_fn = lambda words: se.encode_texts(words, apply_centering=False)
    _WORKER_CTX["tree"] = tree
    _WORKER_CTX["cache"] = cache
    _WORKER_CTX["tag_embed_fn"] = tag_embed_fn


def _run_branch_in_worker(
    branch_id: str,
    ckpt_dir_str: str,
    out_dir_str: str,
    cfg_dict: dict[str, Any],
    device: str,
) -> tuple[str, dict[str, Any]]:
    cfg = V4DreamConfig(**cfg_dict)
    meta = run_branch(
        branch_id,
        _WORKER_CTX["tree"],
        _WORKER_CTX["cache"],
        Path(ckpt_dir_str),
        Path(out_dir_str),
        cfg,
        device=device,
        calibration_bundle=None,
        tag_embed_fn=_WORKER_CTX["tag_embed_fn"],
    )
    return branch_id, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VisualOcean V4.0 developmental branching tree.")
    parser.add_argument("--mode", choices=["pathfinder", "full"], default="pathfinder")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--workers", type=int, default=4, help="Max parallel worker processes across sibling tree branches.")
    parser.add_argument("--synonym-align", action="store_true", help="Enable SigLIP2 soft-synonym clustering in V4-D10 skin.")
    args = parser.parse_args()

    frozen = verify_frozen_hashes()
    assert frozen["ok"], f"FROZEN FILE MISMATCH OR MISSING BASELINE: {frozen}"
    # Enforce ALL 7 V4 hard gates (including V4-D12 <=7:3 balance & 100% Gemini+GPT both-approved)
    v4_pipe_dir = ROOT_DIR / "v4_pipeline"
    if str(v4_pipe_dir) not in sys.path:
        sys.path.insert(0, str(v4_pipe_dir))
    import audit_filled_manifest

    audit_rep = audit_filled_manifest.audit(v4_pipe_dir, args.db, require_all_approved=True)
    if not audit_rep["passed"]:
        fails = {k: v["errors"][:2] for k, v in audit_rep["gates"].items() if not v["passed"]}
        raise RuntimeError(
            f"7/7 V4 HARD GATE BLOCKED ({audit_rep['passed_gates']}/{audit_rep['total_gates']}): {fails}"
        )
    print(f"=== VisualOcean V4.0 Tree Runner | mode={args.mode} | 5/5 frozen SHA-256 OK | 7/7 hard gates PASS ===", flush=True)

    t0 = perf_counter()
    tree = ManifestTree(args.manifest, args.db, strict_approved_only=True)
    cache = FeatureCache(args.cache_dir)
    cfg = V4DreamConfig()

    target_leaves = PATHFINDER_LEAVES if args.mode == "pathfinder" else LEAF_CHARACTERS
    branches_order = tree.minimal_branches_for_leaves(target_leaves)
    print(f"Target leaves: {list(target_leaves)} | Branches to execute ({len(branches_order)}): {branches_order}", flush=True)

    # Calibrate unsupervised Ebbinghaus parameters once using 1,000 stratified assets from ROOT_COLD + trunks
    cal_path = args.ckpt_dir / "calibration_params.pkl"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    if cal_path.exists():
        import pickle
        calibration_bundle = pickle.loads(cal_path.read_bytes())
        print("Loaded cached V4 unsupervised Ebbinghaus calibration.", flush=True)
    else:
        import pickle
        sample_ids = []
        for b in ("ROOT_COLD", "M_TRUNK", "F_TRUNK"):
            for gm in sorted(tree.branch_months[b].keys()):
                for ep in tree.branch_months[b][gm]:
                    for aid, med in tree.pool_to_assets.get(ep["asset_pool_id"], []):
                        if med != "literary_imagined" and cache.has_visual(aid):
                            sample_ids.append(aid)
        idxs = np.linspace(0, len(sample_ids) - 1, min(1000, len(sample_ids)), dtype=int)
        chosen = [sample_ids[int(i)] for i in idxs]
        s_batch = cache.get_visual_batch(chosen)
        s_vecs_64 = {e: s_batch[e].astype(np.float64) for e in EYE_NAMES_V7}
        calibration_bundle = calibrate_v4_ocean_params(s_vecs_64, s_vecs_64["semantic_eye"])
        cal_path.write_bytes(pickle.dumps(calibration_bundle, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"Calibrated V4 unsupervised Ebbinghaus caps: {calibration_bundle[3]}", flush=True)

    tag_embed_fn = None
    if args.synonym_align:
        from semantic_eye_v5 import SemanticEye

        se = SemanticEye(device=args.device, lazy=False)
        tag_embed_fn = lambda words: se.encode_texts(words, apply_centering=False)

    summaries: dict[str, Any] = {}
    levels: dict[int, list[str]] = {}
    for b in branches_order:
        depth = len(tree.ancestors_of(b)) - 1
        levels.setdefault(depth, []).append(b)

    cfg_dict = asdict(cfg)
    for depth in sorted(levels.keys()):
        lvl_branches = levels[depth]
        pending: list[str] = []
        for b in lvl_branches:
            op, tp, mp = _branch_ckpt_paths(args.ckpt_dir, b)
            leaf_ok = (b not in LEAF_CHARACTERS) or (args.out_dir / b / "manifest.json").exists()
            if op.exists() and tp.exists() and mp.exists() and leaf_ok:
                summaries[b] = run_branch(
                    b, tree, cache, args.ckpt_dir, args.out_dir, cfg,
                    device=args.device, calibration_bundle=calibration_bundle, tag_embed_fn=tag_embed_fn,
                )
            else:
                pending.append(b)

        if not pending:
            continue
        if args.workers <= 1 or len(pending) == 1 or depth == 0:
            for b in pending:
                summaries[b] = run_branch(
                    b,
                    tree,
                    cache,
                    args.ckpt_dir,
                    args.out_dir,
                    cfg,
                    device=args.device,
                    calibration_bundle=calibration_bundle,
                    tag_embed_fn=tag_embed_fn,
                )
        else:
            n_proc = min(int(args.workers), len(pending))
            print(f"=== Depth {depth}: running {len(pending)} sibling branches in parallel ({n_proc} workers): {pending} ===", flush=True)
            with ProcessPoolExecutor(
                max_workers=n_proc,
                initializer=_init_branch_worker,
                initargs=(str(args.manifest), str(args.db), str(args.cache_dir), args.device, bool(args.synonym_align)),
            ) as ex:
                futs = {
                    ex.submit(
                        _run_branch_in_worker,
                        b,
                        str(args.ckpt_dir),
                        str(args.out_dir),
                        cfg_dict,
                        args.device,
                    ): b
                    for b in pending
                }
                for fut in as_completed(futs):
                    bid, meta = fut.result()
                    summaries[bid] = meta

    frozen_after = verify_frozen_hashes()
    assert frozen_after["ok"] and frozen_after["hashes"] == frozen["hashes"], "Frozen hash changed during run!"

    summary_path = args.out_dir / f"run_summary_{args.mode}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "elapsed_sec": round(perf_counter() - t0, 1),
                "target_leaves": list(target_leaves),
                "branches": summaries,
                "frozen_hashes_ok": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"=== COMPLETE ({args.mode}) in {perf_counter() - t0:.1f}s -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
