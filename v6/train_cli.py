"""Train and update V6.2 character bundles from local images.

Both commands write V6.2 bundles. They do not train or update the V6.4
hierarchical seven-eye entity index.

Two ready-to-use modes:
  1. Incremental Feeding (`feed`):
     Load a V6.2-compatible base bundle (e.g. `characters_v6/B1_V6.2`), parse your own
     local image folder via 7-Eye + V6 3D Entity/Normal/PBR sensors, interleave-feed into
     L1/L2 (strictly preserving 100% L3 cold-pool retention), consolidate the V6 Unified
     B-Chain + L1 dream write-back, drop all raw pixels, and export a new zero-image bundle.

     Example:
       python -m v6.train_cli feed \\
         --base-bundle characters_v6/B1_V6.2 \\
         --images-dir ./my_reference_photos \\
         --out-name B1_custom_v6

  2. Clean-Slate Training (`train`):
     Build a brand-new zero-image V6 character bundle directly from your own image corpus
     (optionally organized in subfolders named `lived_reality`, `print_art_magazine`,
     `film_tv`, `game_virtual`, `literary_imagined`).

     Example:
       python -m v6.train_cli train \\
         --images-dir ./my_corpus \\
         --out-name MyChar_V6.2
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image
import torch

sys.dont_write_bytecode = True
REPO_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v5.contracts import (
    V5_SOURCE_MEDIA,
    V5_SOURCE_MEDIUM_TO_IDX,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)
from v5.dream_ocean import assert_zero_l3_dream_pollution
from v5.visualocean_mcp import _Lazy7EyeSuite

bootstrap_alpha10_paths()

import comp_eye_v2 as _comp_mod
import entropy_eye_v7 as _ent_mod
import five_eye_ocean_v5 as _five_mod
import visual_eyes_v4 as _vis_mod

_CORP_DIR = REPO_ROOT / "phase4" / "corpora"
if _CORP_DIR.exists():
    _vis_mod.FROZEN_EYE_MEANS_NPZ = _CORP_DIR / "frozen_eye_means_p2.npz"
    _comp_mod.COMP_V2_MEANS_NPZ = _CORP_DIR / "frozen_comp_v2_means_p2.npz"
    _ent_mod.FROZEN_ENTROPY_V7_MEANS_NPZ = _CORP_DIR / "frozen_entropy_v7_means_p2.npz"
    _five_mod.SIGLIP2_MEANS_NPZ = _CORP_DIR / "frozen_semantic_eye_means_p2.npz"
    _five_mod.SPACE_MEANS_NPZ = _CORP_DIR / "frozen_space_eye_means_p2.npz"

from five_eye_ocean_v5 import EYE_NAMES_V7
from v4_ocean_engine import V4DevelopmentalOcean, calibrate_v4_ocean_params

from v6.bchain_v6 import (
    V6UnifiedMemoryTransformer,
    extract_v6_entity_bank_tensors,
)
from v6.bundle_io import (
    BUNDLE_FORMAT_V1,
    SAFE_BCHAIN_TENSORS,
    has_legacy_pickle_bundle,
    has_safe_bundle,
)
from v6.contracts_v6 import ALPHA11_CHARS_V6_DIR, V6_VERSION
from v6.ocean_v6 import VisualOceanV6
from v6.perceptual_3d import V6Perceptual3DEngine
from v6.train_b1pro_family import _build_training_index, _train_unified_v6_bchain

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID_MEDIA = set(V5_SOURCE_MEDIA) - {"dream_emergent"}


def _snapshot_l3_depths(ocean) -> dict[str, dict[int, int]]:
    snap: dict[str, dict[int, int]] = {}
    for name, oc in list(ocean.eyes.items()) + [("semantic", ocean.semantic)]:
        snap[name] = {int(lid): int(d) for lid, d in oc._depth[3].items() if d > 0}
    return snap


class _DictPacketCache:
    """In-memory adapter matching V6FeatureCache interface (`in` and `.get(aid)`)."""

    def __init__(self, packets: dict[str, dict[str, Any]]) -> None:
        self._packets = packets

    def __contains__(self, aid: str) -> bool:
        return aid in self._packets

    def get(self, aid: str) -> dict[str, Any] | None:
        return self._packets.get(aid)


def _resolve_device(device_arg: str) -> str:
    d = (device_arg or "auto").strip().lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu or --device auto.")
    return d


def _discover_images(images_dir: Path, default_medium: str = "lived_reality") -> list[dict[str, Any]]:
    """Scan a directory recursively for images; infer source medium from parent folder if matched."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if default_medium not in VALID_MEDIA:
        raise ValueError(f"Invalid medium '{default_medium}'. Must be one of: {sorted(VALID_MEDIA)}")

    records: dict[str, dict[str, Any]] = {}
    for p in sorted(images_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = p.relative_to(images_dir)
        medium = default_medium
        for part in rel.parts[:-1]:
            low = part.strip().lower()
            if low in VALID_MEDIA:
                medium = low
                break
        # Observation IDs can persist in the exported ocean. Keep names private,
        # and do not confuse two unrelated files from different input roots.
        with p.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        oid = f"user::{digest.hexdigest()}"
        records.setdefault(oid, {"obs_id": oid, "path": p, "medium": medium})

    if not records:
        raise RuntimeError(f"No supported images ({sorted(IMAGE_EXTS)}) found in {images_dir}")
    return list(records.values())


def _split_records(
    records: list[dict[str, Any]], cold_dir: str, cold_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Only real-world inputs belong to the physical cold pool. Never replay them as development data."""
    if cold_dir:
        cold = _discover_images(Path(cold_dir))
        if any(rec["medium"] != "lived_reality" for rec in cold):
            raise ValueError("--cold-dir must only contain lived_reality images.")
    else:
        n_cold = max(1, round(len(records) * cold_ratio)) if cold_ratio else 0
        cold = [r for r in records if r["medium"] == "lived_reality"][:n_cold]
    cold_ids = {r["obs_id"] for r in cold}
    return cold, [r for r in records if r["obs_id"] not in cold_ids]


def _destination(args: argparse.Namespace) -> Path:
    path = Path(args.out_dir) if args.out_dir else ALPHA11_CHARS_V6_DIR / args.out_name
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to overwrite {path}. Choose a new or empty output directory.")
    return path


def _retention(
    ocean: VisualOceanV6, before: dict[str, dict[int, int]], sealed: set[int]
) -> float | None:
    """Reject the export if any previously sealed scene lineage or entity was lost."""
    after = _snapshot_l3_depths(ocean.scene_ocean.ocean)
    total = retained = 0
    for eye, lineages in before.items():
        total += len(lineages)
        retained += len(lineages.keys() & after.get(eye, {}).keys())
        if retained != total:
            raise RuntimeError(f"Cold-pool lineage lost in {eye}. Export aborted.")
    entity = ocean.entity_ocean
    if not sealed.issubset(entity.l3_sealed_pids) or sealed.difference(entity.prototypes):
        raise RuntimeError("Sealed entity lost. Export aborted.")
    assert_zero_l3_dream_pollution(ocean.scene_ocean.ocean)
    return retained / total if total else None


def _extract_features_for_records(
    records: list[dict[str, Any]],
    *,
    device: str,
    batch_size: int = 4,
    marigold_res: int = 384,
    sparse_grid: int = 8,
    max_entities: int = 32,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    """Extract both 7-Eye scene vectors and V6 3D entity/normal/PBR packets for local images."""
    print(f"[1/3] Extracting 7-Eye scene vectors for {len(records)} images (CPU-safe)...", flush=True)
    t0 = perf_counter()
    suite = _Lazy7EyeSuite(device="cpu")
    suite.ensure_all_visual()
    vecs_7eye: dict[str, dict[str, np.ndarray]] = {}
    valid_records: list[dict[str, Any]] = []

    for i, rec in enumerate(records, 1):
        try:
            vecs, _ = suite.encode_image_7eyes_and_layered(rec["path"])
            vecs_7eye[rec["obs_id"]] = {eye: np.asarray(vecs[eye], dtype=np.float32) for eye in EYE_NAMES_V7}
            valid_records.append(rec)
        except (OSError, Image.DecompressionBombError) as exc:
            print(f"  [WARN] skipped {rec['path'].name} during 7-eye extraction: {exc}", flush=True)
        if i % 50 == 0 or i == len(records):
            print(f"  7-Eye progress: {i}/{len(records)} ({perf_counter() - t0:.1f}s)", flush=True)

    del suite
    gc.collect()
    if not valid_records:
        raise RuntimeError("All images failed during 7-Eye extraction.")

    print(
        f"[2/3] Extracting V6 3D Entity/Normal/PBR packets for {len(valid_records)} images on {device}...",
        flush=True,
    )
    t1 = perf_counter()
    engine = V6Perceptual3DEngine(
        device=device,
        marigold_res=marigold_res,
        max_entities=max_entities,
        sparse_grid_side=sparse_grid,
    )
    packets_v6: dict[str, dict[str, Any]] = {}
    for start in range(0, len(valid_records), batch_size):
        chunk = valid_records[start : start + batch_size]
        paths = [r["path"] for r in chunk]
        try:
            pks = engine.parse_batch(paths)
            for rec, pk in zip(chunk, pks, strict=True):
                packets_v6[rec["obs_id"]] = pk
        except (RuntimeError, ValueError, OSError, Image.DecompressionBombError) as batch_exc:
            print(f"  [WARN] batch {start} failed ({batch_exc}), falling back per-image...", flush=True)
            for rec in chunk:
                try:
                    packets_v6[rec["obs_id"]] = engine.parse_batch([rec["path"]])[0]
                except (RuntimeError, ValueError, OSError, Image.DecompressionBombError) as exc:
                    print(f"  [WARN] skipped {rec['path'].name} during 3D parse: {exc}", flush=True)
        done = min(len(valid_records), start + batch_size)
        if done % 20 == 0 or done == len(valid_records):
            print(f"  3D parse progress: {done}/{len(valid_records)} ({perf_counter() - t1:.1f}s)", flush=True)

    engine.unload()
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not packets_v6:
        raise RuntimeError("All images failed during V6 3D perceptual decomposition.")
    return vecs_7eye, packets_v6


def _make_7eye_batch_fn(vecs_7eye: dict[str, dict[str, np.ndarray]]):
    def _fn(ids: list[str]) -> dict[str, np.ndarray]:
        out_b = {e: [] for e in EYE_NAMES_V7}
        for x in ids:
            v = vecs_7eye[x]
            for e in EYE_NAMES_V7:
                out_b[e].append(np.asarray(v[e], dtype=np.float32))
        return {e: np.stack(arr, axis=0) for e, arr in out_b.items()}

    return _fn


def cmd_feed(args: argparse.Namespace) -> int:
    """Incrementally feed local images into an existing sealed V6 character bundle."""
    assert_frozen_core_intact()
    t0 = perf_counter()
    device = _resolve_device(args.device)
    base_dir = Path(args.base_bundle)
    if not base_dir.exists():
        alt = ALPHA11_CHARS_V6_DIR / args.base_bundle
        if alt.exists():
            base_dir = alt
        else:
            raise FileNotFoundError(f"Base V6 bundle not found: {args.base_bundle}")

    allow_legacy = bool(getattr(args, "allow_legacy_pickle", False))
    if has_safe_bundle(base_dir):
        bchain_in = base_dir / SAFE_BCHAIN_TENSORS
    elif has_legacy_pickle_bundle(base_dir) and (base_dir / "v6_bchain_fp16.pt").is_file():
        if not allow_legacy:
            raise ValueError(
                f"Legacy pickle bundle detected at {base_dir}. Pass --allow-legacy-pickle only if you trust this local "
                f"bundle, or convert it first with: python -m v6.convert_bundle \"{base_dir}\" --out-dir ... --allow-legacy-pickle"
            )
        bchain_in = base_dir / "v6_bchain_fp16.pt"
    else:
        raise FileNotFoundError(f"Incomplete V6 bundle: {base_dir}")
    out_dir = _destination(args)
    records = _discover_images(Path(args.images_dir), default_medium=args.medium)
    print(f"[VisualOcean V6.2 Feed] base={base_dir.name} -> out={out_dir} | images={len(records)} | device={device}", flush=True)

    vecs_7eye, packets_v6 = _extract_features_for_records(
        records,
        device=device,
        batch_size=args.parse_batch_size,
        marigold_res=args.marigold_res,
        sparse_grid=args.sparse_grid,
        max_entities=args.max_entities,
    )
    valid_records = [r for r in records if r["obs_id"] in vecs_7eye and r["obs_id"] in packets_v6]

    print(f"[3/3] Feeding {len(valid_records)} images x {args.passes} passes into {base_dir.name} (L3 locked)...", flush=True)
    v6_ocean = VisualOceanV6.load_portable_bundle(base_dir, allow_legacy_pickle=allow_legacy)
    model = V6UnifiedMemoryTransformer.load_v6_checkpoint(bchain_in, device=device)
    l3_before = _snapshot_l3_depths(v6_ocean.scene_ocean.ocean)
    sealed = set(v6_ocean.entity_ocean.l3_sealed_pids)

    # Round-robin interleave across balanced episodes to eliminate recency bias
    # Each episode should have a partner whenever at least two inputs are available.
    n_eps = min(5, max(1, len(valid_records) // 2))
    episodes: list[list[dict[str, Any]]] = [valid_records[i::n_eps] for i in range(n_eps)]
    ep_seq: list[tuple[str, int, int]] = []
    for p_idx in range(args.passes):
        m_num = int(v6_ocean.scene_ocean.global_month) + 1
        for ep_i, ep_items in enumerate(episodes, 1):
            for rec in ep_items:
                oid = rec["obs_id"]
                med_idx = V5_SOURCE_MEDIUM_TO_IDX[rec["medium"]]
                v6_ocean.observe_v6_experience(
                    oid,
                    vecs_7eye[oid],
                    packets_v6[oid],
                    medium_idx=med_idx,
                    month=m_num,
                    is_cold_stage=False,
                    update_scene_ocean=True,
                )
                if p_idx == 0:
                    ep_seq.append((oid, m_num, 900_000 + ep_i))
        v6_ocean.scene_ocean.global_month = m_num
        v6_ocean.scene_ocean.ocean.advance()
        v6_ocean.entity_ocean.end_of_month_consolidate(m_num)

    _, ent_pids = extract_v6_entity_bank_tensors(v6_ocean.entity_ocean, "cpu", max_prototypes=512, min_mass=0.6)
    pid_to_bidx = {pid: i for i, pid in enumerate(ent_pids)}
    pairs, meta_new = _build_training_index(v6_ocean, ep_seq, _DictPacketCache(packets_v6), pid_to_bidx)
    if not pairs and len(valid_records) >= 1:
        a0 = valid_records[0]["obs_id"]
        pairs = [(a0, a0, 900_001)]

    train_res = (
        _train_unified_v6_bchain(
            model,
            v6_ocean,
            pairs,
            meta_new,
            get_7eye_batch_fn=_make_7eye_batch_fn(vecs_7eye),
            steps=args.steps,
            batch_size=min(args.batch_size, max(2, len(pairs))),
            lr=args.lr,
            device=device,
        )
        if args.steps > 0 and pairs
        else {"steps": 0, "skipped": True}
    )

    l1_l3_ret = _retention(v6_ocean, l3_before, sealed)

    pkg_ocean = v6_ocean.save_portable_bundle(out_dir)
    bchain_cfg = {
        "d_model": model.d_model, "n_heads": model.blocks[0].n_heads,
        "n_layers": len(model.blocks), "n_modes": model.n_modes,
        "spatial_modes": model.spatial_modes, "dropout": model.blocks[0].attn_drop.p,
    }
    bchain_p = model.export_v6_fp16(out_dir / SAFE_BCHAIN_TENSORS, bchain_cfg)
    bchain_mb = round(bchain_p.stat().st_size / 1_000_000, 2)
    total_mb = round(pkg_ocean["ocean_total_mb"] + bchain_mb, 2)

    manifest = {
        "version": V6_VERSION,
        "bundle_format": BUNDLE_FORMAT_V1,
        "char_id": out_dir.name,
        "base_char_id": base_dir.name,
        "mode": "incremental_feed",
        "zero_image_portable": True,
        "zero_sqlite": True,
        "fed_unique_images": len(valid_records),
        "global_month": int(v6_ocean.scene_ocean.global_month),
        "exposure_passes": args.passes,
        "medium_counts": dict(Counter(r["medium"] for r in valid_records)),
        "l1_l3_cold_retention": l1_l3_ret,
        "bchain_mb": bchain_mb,
        "ocean_mb": pkg_ocean["ocean_total_mb"],
        "total_bundle_mb": total_mb,
        "bundle_breakdown": pkg_ocean,
        "bchain_train": train_res,
        "elapsed_sec": round(perf_counter() - t0, 1),
    }
    (out_dir / "v6_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    retention_label = f"{l1_l3_ret:.4f}" if l1_l3_ret is not None else "n/a"
    print(f"\n[DONE] Saved zero-image V6.2 bundle -> {out_dir} ({total_mb} MB | L3 retention={retention_label})", flush=True)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train a brand-new clean-slate zero-image V6 character bundle from a local image folder."""
    assert_frozen_core_intact()
    t0 = perf_counter()
    device = _resolve_device(args.device)
    out_dir = _destination(args)

    records = _discover_images(Path(args.images_dir), default_medium=args.medium)
    cold_records, dev_records = _split_records(records, args.cold_dir, args.cold_ratio)
    all_records = cold_records + dev_records
    print(
        f"[VisualOcean V6.2 Train] out={out_dir} | cold={len(cold_records)} | dev={len(dev_records)} | device={device}",
        flush=True,
    )

    vecs_7eye, packets_v6 = _extract_features_for_records(
        all_records,
        device=device,
        batch_size=args.parse_batch_size,
        marigold_res=args.marigold_res,
        sparse_grid=args.sparse_grid,
        max_entities=args.max_entities,
    )

    print("[3/3] Growing clean-slate V6 Scene+Entity+Spatial Ocean & training B-Chain...", flush=True)
    valid_ids = [oid for oid in vecs_7eye if oid in packets_v6]
    cold_records = [r for r in cold_records if r["obs_id"] in packets_v6]
    dev_records = [r for r in dev_records if r["obs_id"] in packets_v6]
    if args.cold_dir and not cold_records:
        raise RuntimeError("No usable cold-pool images in --cold-dir.")
    calib_ids = valid_ids[: min(256, len(valid_ids))]
    sample_eye_vecs = {
        e: np.stack([np.asarray(vecs_7eye[oid][e], dtype=np.float32) for oid in calib_ids], axis=0)
        for e in EYE_NAMES_V7
    }
    scaled_mp, eye_kps, sem_kp, _gran = calibrate_v4_ocean_params(
        sample_eye_vecs,
        sample_eye_vecs["semantic_eye"],
        total_vis_per_char=max(1500, len(valid_ids)),
    )
    v4_oc = V4DevelopmentalOcean.create_fresh(scaled_mp, eye_kps, sem_kp, branch_id=out_dir.name)
    v6_ocean = VisualOceanV6(v4_oc)

    ep_seq: list[tuple[str, int, int]] = []
    # Stage 1: L3 Cold Pool engraving & sealing
    for rec in cold_records:
        oid = rec["obs_id"]
        med_idx = V5_SOURCE_MEDIUM_TO_IDX[rec["medium"]]
        v6_ocean.observe_v6_experience(
            oid,
            vecs_7eye[oid],
            packets_v6[oid],
            medium_idx=med_idx,
            month=1,
            is_cold_stage=True,
            update_scene_ocean=True,
        )
        ep_seq.append((oid, 1, 1))
    if cold_records:
        v6_ocean.scene_ocean.seal_cold_pool_l3()
        v6_ocean.entity_ocean.seal_cold_pool()
        v6_ocean.scene_ocean.global_month = 1
    l3_before = _snapshot_l3_depths(v6_ocean.scene_ocean.ocean)
    sealed = set(v6_ocean.entity_ocean.l3_sealed_pids)

    # Stage 2: Developmental L0-L2 episodes with monthly consolidation
    n_months = max(1, min(12, len(dev_records) // 10))
    chunks = [dev_records[i::n_months] for i in range(n_months)] if dev_records else []
    for m_idx, chunk in enumerate(chunks, start=1 + int(bool(cold_records))):
        for rec in chunk:
            oid = rec["obs_id"]
            med_idx = V5_SOURCE_MEDIUM_TO_IDX[rec["medium"]]
            v6_ocean.observe_v6_experience(
                oid,
                vecs_7eye[oid],
                packets_v6[oid],
                medium_idx=med_idx,
                month=m_idx,
                is_cold_stage=False,
                update_scene_ocean=True,
            )
            ep_seq.append((oid, m_idx, m_idx))
        v6_ocean.scene_ocean.global_month = m_idx
        v6_ocean.scene_ocean.ocean.advance()
        v6_ocean.entity_ocean.end_of_month_consolidate(m_idx)

    v6_ocean.scene_ocean.compact_ocean()
    bchain_cfg = {"d_model": 384, "n_heads": 8, "n_layers": 5, "n_modes": 4, "spatial_modes": 4}
    model = V6UnifiedMemoryTransformer(**bchain_cfg)
    _, ent_pids = extract_v6_entity_bank_tensors(v6_ocean.entity_ocean, "cpu", max_prototypes=512, min_mass=0.6)
    pid_to_bidx = {pid: i for i, pid in enumerate(ent_pids)}
    pairs, meta_all = _build_training_index(v6_ocean, ep_seq, _DictPacketCache(packets_v6), pid_to_bidx)
    if not pairs and valid_ids:
        pairs = [(oid, oid, ep_id) for oid, _, ep_id in ep_seq]

    train_res = (
        _train_unified_v6_bchain(
            model,
            v6_ocean,
            pairs,
            meta_all,
            get_7eye_batch_fn=_make_7eye_batch_fn(vecs_7eye),
            steps=args.steps,
            batch_size=min(args.batch_size, max(2, len(pairs))),
            lr=args.lr,
            device=device,
        )
        if args.steps > 0 and pairs
        else {"steps": 0, "skipped": True}
    )

    l1_l3_ret = _retention(v6_ocean, l3_before, sealed)
    pkg_ocean = v6_ocean.save_portable_bundle(out_dir)
    bchain_p = model.export_v6_fp16(out_dir / SAFE_BCHAIN_TENSORS, bchain_cfg)
    bchain_mb = round(bchain_p.stat().st_size / 1_000_000, 2)
    total_mb = round(pkg_ocean["ocean_total_mb"] + bchain_mb, 2)

    manifest = {
        "version": V6_VERSION,
        "bundle_format": BUNDLE_FORMAT_V1,
        "char_id": out_dir.name,
        "mode": "clean_slate_train",
        "zero_image_portable": True,
        "zero_sqlite": True,
        "fed_images": len(packets_v6),
        "cold_pool_images": len(cold_records),
        "global_month": int(v6_ocean.scene_ocean.global_month),
        "l1_l3_cold_retention": l1_l3_ret,
        "medium_counts": dict(Counter(r["medium"] for r in all_records if r["obs_id"] in packets_v6)),
        "bchain_mb": bchain_mb,
        "ocean_mb": pkg_ocean["ocean_total_mb"],
        "total_bundle_mb": total_mb,
        "bundle_breakdown": pkg_ocean,
        "bchain_train": train_res,
        "elapsed_sec": round(perf_counter() - t0, 1),
    }
    (out_dir / "v6_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Trained clean-slate zero-image V6.2 bundle -> {out_dir} ({total_mb} MB)", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m v6.train_cli",
        description=(
            "Train and update V6.2 character bundles from local images. "
            "These commands do not update the V6.4 seven-eye entity index."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp: argparse.ArgumentParser, default_steps: int, default_lr: float) -> None:
        sp.add_argument("--images-dir", required=True, help="Local folder of images (subfolders may name source media)")
        sp.add_argument("--out-name", required=True, help="Output character bundle name (saved under characters_v6/<name>)")
        sp.add_argument("--out-dir", default="", help="Optional explicit output directory override")
        sp.add_argument("--medium", default="lived_reality", choices=sorted(VALID_MEDIA), help="Default source medium")
        sp.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
        sp.add_argument("--parse-batch-size", type=int, default=4, help="GPU/CPU batch size for 3D entity parsing")
        sp.add_argument("--marigold-res", type=int, default=384, help="Marigold normal/PBR processing resolution")
        sp.add_argument("--sparse-grid", type=int, default=8, help="SAM2 sparse grid density")
        sp.add_argument("--max-entities", type=int, default=32, help="Max 3D entities kept per image")
        sp.add_argument("--steps", type=int, default=default_steps, help="B-Chain training/fine-tuning steps")
        sp.add_argument("--batch-size", type=int, default=32, help="B-Chain mini-batch size")
        sp.add_argument("--lr", type=float, default=default_lr, help="B-Chain AdamW learning rate")

    sp_feed = sub.add_parser("feed", help="Use local images and a compatible base to create a new V6.2 bundle")
    sp_feed.add_argument("--base-bundle", required=True, help="Path or name of a V6.2-compatible base (e.g. characters_v6/B1_V6.2)")
    sp_feed.add_argument("--passes", type=int, default=2, help="Round-robin exposure passes over new images")
    sp_feed.add_argument(
        "--allow-legacy-pickle",
        action="store_true",
        help="Explicitly allow reading a trusted legacy .pkl.gz base bundle (output is always pickle-free)",
    )
    _add_common(sp_feed, default_steps=80, default_lr=1.5e-4)

    sp_train = sub.add_parser("train", help="Train a new V6.2 character bundle from a local image corpus")
    sp_train.add_argument("--cold-dir", default="", help="Optional separate folder for L3 sealed physical foundation")
    sp_train.add_argument("--cold-ratio", type=float, default=0.25, help="Fraction to seal in L3, limited to lived_reality images. Use 0 to skip.")
    _add_common(sp_train, default_steps=200, default_lr=4.5e-4)

    return p


def main(argv: list[str] | None = None) -> int:
    from v6._cli import utf8_output
    utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.out_name.strip() or Path(args.out_name).name != args.out_name or args.out_name == "..":
        parser.error("--out-name must be a single folder name. Use --out-dir to specify a path.")
    for field in ("parse_batch_size", "batch_size", "sparse_grid", "max_entities", "marigold_res", "passes"):
        if getattr(args, field, 1) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive.")
    if args.steps < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--steps must be nonnegative and --lr must be positive and finite.")
    if args.command == "train" and not 0 <= args.cold_ratio <= 1:
        parser.error("--cold-ratio must be between 0 and 1.")
    torch.manual_seed(20261209)
    if args.command == "feed":
        return cmd_feed(args)
    if args.command == "train":
        return cmd_train(args)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
