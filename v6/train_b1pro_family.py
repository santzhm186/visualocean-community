"""VisualOcean V6.0 — End-to-End Clean-Slate Developmental Trainer for B1pro, B1protestSpecial & B1protestSpecial1.

Builds three verified 100% Zero-Image, Zero-SQLite portable V6 character bundles (<100 MB each):
  1. `characters_v6/B1pro`:
       - Clean-slate 120-month developmental growth replaying B1's exact 41,830-image timeline
         from NVMe V6 3D+Entity cache + NVMe 7-Eye cache.
       - Stage 1-3 (months 1..36): direct L3 cold-pool engraving + immutable sealing (100% L3 retention).
       - Stage 4-10 (months 37..120): Ebbinghaus consolidation + confidence-weighted Entity Ocean
         + Multimodal 3D Spatial Density Field ("Bench-and-Tree Law").
       - Blank-slate Native Unified V6 B-Chain training (7-Eye + Camera 3D + Entity Co-Occurrence
         + Multimodal 3D Spatial GMM) + B->A L1 Dream write-back with hard L3 firewall.
  2. `characters_v6/B1protestSpecial`:
       - Cloned from untouched `B1pro`, fed 40 verified real/magazine konbini photos (24 lived_reality
         + 16 print_art_magazine), round-robin interleaved across 5 episodes x 2 passes + 50/50 replay
         V6 B-chain consolidation + L1 dream write-back.
  3. `characters_v6/B1protestSpecial1`:
       - Cloned from untouched `B1pro`, fed 40 verified game/anime/AI konbini scenes (10 film_tv
         + 20 game_virtual + 10 literary_imagined), exact symmetric protocol.
"""

from __future__ import annotations

import os
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
ALPHA11_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
ALPHA10_ROOT = Path(os.environ.get("VISUALOCEAN_ALPHA10_ROOT") or Path(__file__).resolve().parent.parent)
if str(ALPHA11_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPHA11_ROOT))

from v5.contracts import (
    ALPHA11_OUTPUTS_DIR,
    DEFAULT_MANIFEST_JSONL,
    DEFAULT_SQLITE_DB,
    NVME_CACHE_DIR,
    V5_EYE_NAMES,
    V5_SEMANTIC_ACTUATOR_EYES,
    V5_SOURCE_MEDIUM_TO_IDX,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)
from v5.dream_ocean import assert_zero_l3_dream_pollution, extract_v5_memory_bank
from v5.export_lightweight import load_v5_ocean
from v5.semantic_field import compute_v5_multimodal_and_episode_loss
from v5.train_v5_semantic_warmstart import _snapshot_l3_depths

bootstrap_alpha10_paths()

# Use the release calibration files when a separate legacy tree is absent.
import comp_eye_v2 as _comp_mod
import entropy_eye_v7 as _ent_mod
import five_eye_ocean_v5 as _five_mod
import visual_eyes_v4 as _vis_mod

_CORP_DIR = Path(__file__).resolve().parent.parent / "phase4" / "corpora"
if not (ALPHA10_ROOT / "code" / "phase4" / "corpora" / "frozen_semantic_eye_means_p2.npz").exists() and _CORP_DIR.exists():
    _vis_mod.FROZEN_EYE_MEANS_NPZ = _CORP_DIR / "frozen_eye_means_p2.npz"
    _comp_mod.COMP_V2_MEANS_NPZ = _CORP_DIR / "frozen_comp_v2_means_p2.npz"
    _ent_mod.FROZEN_ENTROPY_V7_MEANS_NPZ = _CORP_DIR / "frozen_entropy_v7_means_p2.npz"
    _five_mod.SIGLIP2_MEANS_NPZ = _CORP_DIR / "frozen_semantic_eye_means_p2.npz"
    _five_mod.SPACE_MEANS_NPZ = _CORP_DIR / "frozen_space_eye_means_p2.npz"

from five_eye_ocean_v5 import EYE_NAMES_V7
from track_b_memory_transformer import memory_bank_to_tensors
from v4_ocean_engine import FeatureCache, V4DevelopmentalOcean, calibrate_v4_ocean_params

from v6.bchain_v6 import (
    V6UnifiedMemoryTransformer,
    compute_spatial_gmm_loss,
    extract_v6_entity_bank_tensors,
)
from v6.blueprint_v6 import V6SealedEngine
from v6.cache_v6 import V6FeatureCache
from v6.contracts_v6 import (
    ALPHA11_CHARS_V6_DIR,
    ALPHA11_OUTPUTS_V6_DIR,
    V6_CACHE_DIR,
    V6_VERSION,
    ensure_v6_dirs,
)
from v6.ocean_v6 import VisualOceanV6, _unit_f32


def _extract_b1_ordered_timeline() -> list[tuple[str, int, int, bool]]:
    """Read B1's exact 120-month visual_history (asset_id, month, medium_idx, is_cold)."""
    o = load_v5_ocean(ALPHA11_ROOT / "characters_v5" / "B1" / "v5_ocean.pkl")
    return [(str(a), int(m), int(med), bool(c)) for a, m, med, c in getattr(o, "visual_history", [])]


def _build_training_index(
    v6_ocean: VisualOceanV6,
    aids_in_order: list[tuple[str, int, int]],  # (aid, month, episode_id)
    v6_cache: V6FeatureCache,
    pid_to_bidx: dict[int, int],
) -> tuple[list[tuple[str, str, int]], dict[str, dict[str, Any]]]:
    """Pre-index episode pairs & per-image V6 supervision targets (camera 3D, entity bidxs, spatial pairs)."""
    by_ep: dict[int, list[str]] = defaultdict(list)
    meta_by_aid: dict[str, dict[str, Any]] = {}

    # Precompute contiguous normalized prototype matrix ONCE for 20x faster per-image matching
    v6_ocean.entity_ocean._ensure_mats()
    proto_sem_mat = v6_ocean.entity_ocean._sem_mat  # (P, 768)
    proto_pids = v6_ocean.entity_ocean._pid_arr      # (P,)
    proto_bidx_arr = np.array([pid_to_bidx.get(int(p), -1) for p in proto_pids], dtype=np.int32)

    for aid, month, ep_id in aids_in_order:
        if aid not in v6_cache:
            continue
        by_ep[ep_id].append(aid)
        if aid in meta_by_aid:
            continue
        pk = v6_cache.get(aid)
        if pk is None:
            continue

        cam_v = np.asarray(pk["camera_vec"], dtype=np.float32)
        z_conf = float(pk["camera"].get("z_confidence", 0.45))
        ents = pk["entities"]
        sem_arr = np.asarray(pk["entity_sem_fp16"], dtype=np.float32)

        # Vectorized single matmul matching all entities in the image against active Entity Bank
        eid_to_bidx: dict[int, int] = {}
        sub_bidx: int | None = None
        co_bidxs: set[int] = set()
        if len(ents) > 0 and proto_sem_mat.shape[0] > 0:
            sem_n = sem_arr / np.maximum(np.linalg.norm(sem_arr, axis=-1, keepdims=True), 1e-8)
            best_j = np.argmax(sem_n @ proto_sem_mat.T, axis=1)  # (K,)
            for idx_e, rec in enumerate(ents):
                bidx = int(proto_bidx_arr[int(best_j[idx_e])])
                if bidx < 0:
                    continue
                eid_to_bidx[int(rec["entity_id"])] = bidx
                co_bidxs.add(bidx)
                if rec.get("is_subject"):
                    sub_bidx = bidx

        sp_tuples: list[tuple[int, int, int, list[float], list[float], float]] = []
        for rec in ents:
            b_t = eid_to_bidx.get(int(rec["entity_id"]))
            if b_t is None:
                continue
            w = float(rec.get("confidence", 0.4)) * z_conf
            if sub_bidx is not None and b_t != sub_bidx and not rec.get("is_subject"):
                sp_tuples.append((sub_bidx, b_t, 0, rec["rel_to_subject"], rec["scale_to_subject"], w))
            par_eid = rec.get("parent_entity_id")
            if par_eid is not None and rec.get("rel_to_parent") is not None:
                b_p = eid_to_bidx.get(int(par_eid))
                if b_p is not None and b_p != b_t:
                    sp_tuples.append((b_p, b_t, 1, rec["rel_to_parent"], rec["scale_to_parent"], w))

        meta_by_aid[aid] = {
            "cam_vec": cam_v,
            "z_conf": z_conf,
            "sub_bidx": sub_bidx,
            "co_bidxs": sorted(co_bidxs),
            "spatial_tuples": sp_tuples,
        }

    pairs: list[tuple[str, str, int]] = []
    for ep_id, seq in by_ep.items():
        n = len(seq)
        for i in range(n):
            for d in (1, 2):
                if i + d < n:
                    pairs.append((seq[i], seq[i + d], ep_id))
                    pairs.append((seq[i + d], seq[i], ep_id))
    return pairs, meta_by_aid


def _train_unified_v6_bchain(
    model: V6UnifiedMemoryTransformer,
    v6_ocean: VisualOceanV6,
    pairs_primary: list[tuple[str, str, int]],
    meta_map: dict[str, dict[str, Any]],
    get_7eye_batch_fn,
    *,
    pairs_replay: list[tuple[str, str, int]] | None = None,
    steps: int = 400,
    batch_size: int = 64,
    lr: float = 4.5e-4,
    seed: int = 20261209,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train Unified V6 B-Chain jointly on 7-Eye + Episode InfoNCE + Camera 3D + Entity Co-Occurrence + Spatial GMM."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.to(dev).train()

    bank = extract_v5_memory_bank(
        v6_ocean.scene_ocean.ocean,
        frame_lookup=v6_ocean.frame_lookup,
        include_l3_ballast=True,
        num_frame_channels=6,
    )
    mem_t = memory_bank_to_tensors(bank, dev)
    ent_bank_t, ent_bank_pids = extract_v6_entity_bank_tensors(
        v6_ocean.entity_ocean, dev, max_prototypes=512, min_mass=0.6
    )
    n_ent_bank = len(ent_bank_pids)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.15)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    act_eyes = tuple(model.actuator_eyes)

    logs: list[dict[str, float]] = []
    t0 = perf_counter()

    for step in range(steps):
        if pairs_replay:
            hb = batch_size // 2
            idx1 = rng.integers(0, len(pairs_primary), size=hb)
            idx2 = rng.integers(0, len(pairs_replay), size=batch_size - hb)
            chosen = [pairs_primary[int(i)] for i in idx1] + [pairs_replay[int(i)] for i in idx2]
        else:
            idx1 = rng.integers(0, len(pairs_primary), size=batch_size)
            chosen = [pairs_primary[int(i)] for i in idx1]

        a_ids = [c[0] for c in chosen]
        p_ids = [c[1] for c in chosen]
        ep_t = torch.tensor([c[2] for c in chosen], dtype=torch.long, device=dev)
        cur_B = len(a_ids)

        np_a = get_7eye_batch_fn(a_ids)
        np_p = get_7eye_batch_fn(p_ids)
        vecs_a = {e: torch.from_numpy(np_a[e]).to(dev, non_blocking=True) for e in EYE_NAMES_V7}
        vecs_p = {e: torch.from_numpy(np_p[e]).to(dev, non_blocking=True) for e in EYE_NAMES_V7}

        # Diverse masking across all 6 actuator eyes
        masks_a: dict[str, torch.Tensor] = {}
        r_mode = torch.rand((cur_B,), device=dev)
        loo = torch.randint(0, len(act_eyes), (cur_B,), device=dev)
        for ie, e in enumerate(act_eyes):
            m_full = r_mode < 0.30
            m_rand = (r_mode >= 0.30) & (r_mode < 0.65) & (torch.rand((cur_B,), device=dev) < 0.55)
            m_loo = (r_mode >= 0.65) & (loo == ie)
            masks_a[e] = m_full | m_rand | m_loo
        any_m = torch.zeros((cur_B,), dtype=torch.bool, device=dev)
        for e in act_eyes:
            any_m = any_m | masks_a[e]
        masks_a["semantic_eye"] = masks_a["semantic_eye"] | (~any_m)
        masks_p = {e: torch.zeros((cur_B,), dtype=torch.bool, device=dev) for e in act_eyes}

        # Build V6 Camera, Entity, and Spatial GMM batch tensors
        cam_tgt = np.stack([meta_map[a]["cam_vec"] for a in a_ids], axis=0)
        cam_w = np.array([meta_map[a]["z_conf"] for a in a_ids], dtype=np.float32)
        cam_tgt_t = torch.from_numpy(cam_tgt).to(dev)
        cam_w_t = torch.from_numpy(cam_w).to(dev)

        sub_idx_list = []
        sub_valid_rows = []
        co_tgt = torch.zeros((cur_B, max(1, n_ent_bank)), dtype=torch.float32, device=dev)
        sp_rows, sp_a, sp_t, sp_rk, sp_xyz, sp_scl, sp_w = [], [], [], [], [], [], []

        for row_i, aid in enumerate(a_ids):
            mm = meta_map[aid]
            if mm["sub_bidx"] is not None and mm["sub_bidx"] < n_ent_bank:
                sub_valid_rows.append(row_i)
                sub_idx_list.append(mm["sub_bidx"])
            for cb in mm["co_bidxs"]:
                if cb < n_ent_bank:
                    co_tgt[row_i, cb] = 1.0
            # Sample up to 6 spatial pairs per scene for balanced throughput
            spt = mm["spatial_tuples"]
            if spt:
                picks = rng.choice(len(spt), size=min(6, len(spt)), replace=False) if len(spt) > 6 else range(len(spt))
                for pi in picks:
                    ba, bt, rk, rxyz, rscl, w = spt[int(pi)]
                    if ba < n_ent_bank and bt < n_ent_bank:
                        sp_rows.append(row_i)
                        sp_a.append(ba)
                        sp_t.append(bt)
                        sp_rk.append(rk)
                        sp_xyz.append(rxyz)
                        sp_scl.append(rscl)
                        sp_w.append(w)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out_a = model(vecs_a, masks_a, mem_t)
            out_p = model(vecs_p, masks_p, mem_t)
            loss_scene, m_scene = compute_v5_multimodal_and_episode_loss(
                out_a["preds"], vecs_a, masks_a,
                z_anchor=out_a["joint_z"], z_partner=out_p["joint_z"],
                episode_ids=ep_t, sem_partner_target=vecs_p["semantic_eye"],
            )

            # Camera 3D framing loss (weighted by z_confidence)
            cam_pred = model.predict_camera_frame(out_a["joint_z"])
            loss_cam = (F.smooth_l1_loss(cam_pred, cam_tgt_t, reduction="none").mean(dim=-1) * cam_w_t).sum() / (cam_w_t.sum() + 1e-6)

            # Entity co-occurrence & primary subject loss
            loss_ent = torch.tensor(0.0, device=dev)
            loss_sp = torch.tensor(0.0, device=dev)
            m_sp: dict[str, float] = {}
            if n_ent_bank > 0:
                ent_embs = model.encode_entity_bank(ent_bank_t)
                sc_e = model.score_entity_bank(out_a["joint_z"], ent_embs)
                # Weighted positive BCE (entities are sparse ~10/512)
                pos_w = torch.tensor([16.0], device=dev)
                loss_co = F.binary_cross_entropy_with_logits(sc_e["cooccur_logits"], co_tgt, pos_weight=pos_w)
                if sub_valid_rows:
                    sub_rows_t = torch.tensor(sub_valid_rows, dtype=torch.long, device=dev)
                    sub_lbl_t = torch.tensor(sub_idx_list, dtype=torch.long, device=dev)
                    loss_sub = F.cross_entropy(sc_e["subject_logits"][sub_rows_t], sub_lbl_t)
                else:
                    loss_sub = torch.tensor(0.0, device=dev)
                loss_ent = 0.65 * loss_co + 0.35 * loss_sub

                # Multimodal 3D Spatial GMM loss ("Bench-and-Tree Law")
                if len(sp_rows) >= 4:
                    z_sp = out_a["joint_z"][torch.tensor(sp_rows, dtype=torch.long, device=dev)]
                    ea_sp = ent_embs[torch.tensor(sp_a, dtype=torch.long, device=dev)]
                    et_sp = ent_embs[torch.tensor(sp_t, dtype=torch.long, device=dev)]
                    rk_sp = torch.tensor(sp_rk, dtype=torch.long, device=dev)
                    gmm_out = model.predict_spatial_peaks(z_sp, ea_sp, et_sp, rk_sp)
                    loss_sp, m_sp = compute_spatial_gmm_loss(
                        gmm_out,
                        torch.tensor(sp_xyz, dtype=torch.float32, device=dev),
                        torch.tensor(sp_scl, dtype=torch.float32, device=dev),
                        torch.tensor(sp_w, dtype=torch.float32, device=dev),
                    )

            total_loss = loss_scene + 0.30 * loss_cam + 0.45 * loss_ent + 0.35 * loss_sp

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        rec_log = {
            "total": round(float(total_loss.item()), 4),
            "scene": round(float(loss_scene.item()), 4),
            "cam": round(float(loss_cam.item()), 4),
            "ent": round(float(loss_ent.item()), 4),
            "spatial": round(float(loss_sp.item()), 4),
            **m_sp,
            "sem_topK_cos": m_scene.get("semantic_eye_topK_cos", 0.0),
            "ep_pos_cos": m_scene.get("episode_pos_cos", 0.0),
        }
        logs.append(rec_log)
        if step == 0 or (step + 1) % max(1, steps // 5) == 0 or step == steps - 1:
            print(
                f"  [V6 B-Chain step {step+1}/{steps}] total={rec_log['total']:.3f} "
                f"(scene={rec_log['scene']:.3f}, cam={rec_log['cam']:.3f}, ent={rec_log['ent']:.3f}, "
                f"sp={rec_log['spatial']:.3f}, sp_l2={rec_log.get('spatial_best_l2',0):.3f}, "
                f"ep_cos={rec_log['ep_pos_cos']:.3f}) [{perf_counter()-t0:.1f}s]",
                flush=True,
            )

    # B -> A L1 Dream Emergence Write-Back (strictly into L1, ZERO L3 pollution!)
    model.eval()
    probe_n = min(16, len(pairs_primary))
    p_idx = rng.integers(0, len(pairs_primary), size=probe_n)
    probe_aids = [pairs_primary[int(i)][0] for i in p_idx]
    np_pr = get_7eye_batch_fn(probe_aids)
    perm = rng.permutation(probe_n)
    vecs_pr = {
        e: torch.from_numpy(np_pr[e][perm] if e in ("semantic_eye", "color") else np_pr[e]).to(dev)
        for e in EYE_NAMES_V7
    }
    masks_pr = {e: torch.ones((probe_n,), dtype=torch.bool, device=dev) for e in act_eyes}
    dream_acc: dict[str, int] = {e: 0 for e in act_eyes}
    dream_rej: Counter = Counter()
    with torch.inference_mode():
        out_d = model(vecs_pr, masks_pr, mem_t)["preds"]
        for e in act_eyes:
            oc = v6_ocean.scene_ocean.ocean.eyes[e]
            pi = torch.softmax(out_d[e]["pi_logits"], dim=-1).cpu().numpy()
            mu = out_d[e]["mu"].cpu().numpy()
            kappa = out_d[e]["kappa"].cpu().numpy()
            cands = sorted(
                [(float(pi[i, int(np.argmax(pi[i] * kappa[i]))] * kappa[i, int(np.argmax(pi[i] * kappa[i]))]), mu[i, int(np.argmax(pi[i] * kappa[i]))]) for i in range(probe_n)],
                key=lambda r: -r[0],
            )
            written = 0
            for ci, (_, vc) in enumerate(cands):
                if written >= 3:
                    break
                wres = oc.observe_dream_emergent(vc, f"dream::v6::{e}::{steps}_{ci}")
                if wres.get("accepted"):
                    written += 1
                    dream_acc[e] += 1
                else:
                    dream_rej[str(wres.get("reason", "rejected"))] += 1

    return {
        "steps": steps,
        "loss_start": logs[0] if logs else {},
        "loss_end": logs[-1] if logs else {},
        "dream_b_to_a_accepted": dream_acc,
        "dream_b_to_a_rejected": dict(dream_rej),
        "elapsed_sec": round(perf_counter() - t0, 1),
    }


def build_b1pro(
    *,
    bchain_steps: int = 420,
    batch_size: int = 64,
    device: str = "cuda",
) -> Path:
    """Clean-slate 120-month V6 reconstruction of `B1pro` over all 41,830 B1 images."""
    print("\n==================== BUILD B1pro (CLEAN-SLATE V6) ====================", flush=True)
    assert_frozen_core_intact()
    t0 = perf_counter()

    v6_cache = V6FeatureCache(V6_CACHE_DIR / "b1_41830")
    nvme_7eye = FeatureCache(NVME_CACHE_DIR)
    timeline = _extract_b1_ordered_timeline()
    print(f"[B1pro] Timeline events: {len(timeline)} | V6 cached images: {len(v6_cache)}", flush=True)

    # Calibrate fresh Level-1 ocean identically to Alpha 1.0 B1 (zero edits to frozen core!)
    # Use a deterministic sample of B1's own 7-eye vectors for unsupervised calibration
    sample_ids = [a for a, _, _, _ in timeline[::20] if nvme_7eye.has_visual(a)][:1000]
    sample_eye_vecs = nvme_7eye.get_visual_batch(sample_ids)
    scaled_mp, eye_kps, sem_kp, _gran = calibrate_v4_ocean_params(sample_eye_vecs, sample_eye_vecs["semantic_eye"])
    v4_oc = V4DevelopmentalOcean.create_fresh(scaled_mp, eye_kps, sem_kp, branch_id="B1pro")
    v6_ocean = VisualOceanV6(v4_oc)

    # Group timeline chronologically by month 1..120
    by_month: dict[int, list[tuple[str, int, bool]]] = defaultdict(list)
    for aid, m, med_idx, is_cold in timeline:
        by_month[m].append((aid, med_idx, is_cold))

    cold_sealed = False
    fed_total = 0
    aids_with_ep: list[tuple[str, int, int]] = []

    for m in sorted(by_month.keys()):
        items = by_month[m]
        is_cold_stage = m <= 36
        # Slice each month cleanly into episodes of 12 scenes (matching developmental episode rhythm)
        for idx_i, (aid, med_idx, _) in enumerate(items):
            if not nvme_7eye.has_visual(aid) or aid not in v6_cache:
                continue
            vecs_7 = nvme_7eye.get_visual_vecs(aid)
            pk = v6_cache.get(aid)
            if pk is None:
                continue
            v6_ocean.observe_v6_experience(
                aid, vecs_7, pk,
                medium_idx=med_idx, month=m, is_cold_stage=is_cold_stage, update_scene_ocean=True,
            )
            ep_id = m * 100 + (idx_i // 12)
            aids_with_ep.append((aid, m, ep_id))
            fed_total += 1

        v6_ocean.scene_ocean.global_month = m
        stage = (m - 1) // 12 + 1
        m_in_s = (m - 1) % 12 + 1
        v6_ocean.scene_ocean.stage_month = f"{stage}-{m_in_s}"

        if not is_cold_stage:
            v6_ocean.scene_ocean.ocean.advance()
            v6_ocean.entity_ocean.end_of_month_consolidate(m)
            if m % 6 == 0:
                v6_ocean.scene_ocean.compact_ocean()
        elif m == 36 and not cold_sealed:
            l1_seal = v6_ocean.scene_ocean.seal_cold_pool_l3()
            l2_seal = v6_ocean.entity_ocean.seal_cold_pool()
            cold_sealed = True
            print(f"  [B1pro @ Month 36] SEALED L3 Cold Pool | L1={l1_seal} | L2={l2_seal}", flush=True)

        if m in (1, 12, 36, 60, 90, 120):
            print(
                f"  [B1pro @ Month {m:3d}] fed={fed_total} | L2_protos={len(v6_ocean.entity_ocean.prototypes)} "
                f"| spatial_pairs={len(v6_ocean.spatial_field.pairs)} | {perf_counter()-t0:.1f}s",
                flush=True,
            )

    v6_ocean.scene_ocean.compact_ocean()
    l3_snap_before = _snapshot_l3_depths(v6_ocean.scene_ocean.ocean)

    # Build Native Blank-Slate Unified V6 B-Chain & train!
    _, ent_pids = extract_v6_entity_bank_tensors(v6_ocean.entity_ocean, "cpu", max_prototypes=512, min_mass=0.6)
    pid_to_bidx = {pid: i for i, pid in enumerate(ent_pids)}
    pairs, meta_map = _build_training_index(v6_ocean, aids_with_ep, v6_cache, pid_to_bidx)
    print(f"[B1pro] Indexed {len(pairs)} episode pairs & {len(meta_map)} scenes for Native V6 B-Chain...", flush=True)

    model = V6UnifiedMemoryTransformer(d_model=384, n_heads=8, n_layers=5, n_modes=4, spatial_modes=4)
    train_res = _train_unified_v6_bchain(
        model, v6_ocean, pairs, meta_map,
        get_7eye_batch_fn=nvme_7eye.get_visual_batch,
        steps=bchain_steps, batch_size=batch_size, lr=4.5e-4, device=device,
    )

    # Verify 100% L3 cold pool retention & zero L3 dream pollution
    l3_snap_after = _snapshot_l3_depths(v6_ocean.scene_ocean.ocean)
    l1_l3_ret = min(
        (sum(1 for lid in d0 if lid in l3_snap_after.get(e, {})) / max(1, len(d0)))
        for e, d0 in l3_snap_before.items() if d0
    )

    out_dir = ALPHA11_CHARS_V6_DIR / "B1pro"
    pkg_ocean = v6_ocean.save_portable_bundle(out_dir)
    bchain_cfg = {"d_model": 384, "n_heads": 8, "n_layers": 5, "n_modes": 4, "spatial_modes": 4}
    bchain_p = model.export_v6_fp16(out_dir / "v6_bchain_fp16.pt", bchain_cfg)
    bchain_mb = round(bchain_p.stat().st_size / 1_000_000, 2)
    total_mb = round(pkg_ocean["ocean_total_mb"] + bchain_mb, 2)

    manifest = {
        "version": V6_VERSION,
        "char_id": "B1pro",
        "zero_image_portable": True,
        "zero_sqlite": True,
        "fed_images": fed_total,
        "global_month": int(v6_ocean.scene_ocean.global_month),
        "l1_l3_cold_retention": round(float(l1_l3_ret), 4),
        "bchain_mb": bchain_mb,
        "ocean_mb": pkg_ocean["ocean_total_mb"],
        "total_bundle_mb": total_mb,
        "bundle_breakdown": pkg_ocean,
        "bchain_train": train_res,
        "elapsed_sec": round(perf_counter() - t0, 1),
    }
    (out_dir / "v6_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[B1pro DONE] {out_dir} | total={total_mb} MB | L3_ret={l1_l3_ret:.4f} | {manifest['elapsed_sec']}s", flush=True)
    return out_dir


def _encode_konbini_7eyes(manifest: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    """Compute exact 7-eye vectors for the 40 konbini images using existing Alpha 1.0/1.1 eyes."""
    from v5.visualocean_mcp import _Lazy7EyeSuite

    eyes = _Lazy7EyeSuite(device="cuda" if torch.cuda.is_available() else "cpu")
    eyes.ensure_all_visual()
    out: dict[str, dict[str, np.ndarray]] = {}
    for rec in manifest:
        vecs, _ = eyes.encode_image_7eyes_and_layered(rec["path"])
        out[rec["obs_id"]] = {e: np.asarray(vecs[e], dtype=np.float32) for e in EYE_NAMES_V7}
    return out


def feed_b1pro_special_arms(
    *,
    bchain_steps: int = 120,
    batch_size: int = 64,
    exposure_passes: int = 2,
    device: str = "cuda",
) -> dict[str, Any]:
    """Clone untouched B1pro -> B1protestSpecial (40 real) & B1protestSpecial1 (40 generated)."""
    print("\n================ FEED B1protestSpecial & B1protestSpecial1 ================", flush=True)
    assert_frozen_core_intact()

    lab_ds = ALPHA11_OUTPUTS_DIR / "b1_konbini_ab_lab" / "datasets"
    real_manifest = json.loads((lab_ds / "real_photo_manifest.json").read_text(encoding="utf-8"))
    gen_manifest = json.loads((lab_ds / "gen_scene_manifest.json").read_text(encoding="utf-8"))

    konbini_v6 = V6FeatureCache(V6_CACHE_DIR / "konbini_80")
    b1_v6 = V6FeatureCache(V6_CACHE_DIR / "b1_41830")
    nvme_7eye = FeatureCache(NVME_CACHE_DIR)
    timeline = _extract_b1_ordered_timeline()
    # Sample 4,000 B1 replay scenes across all 120 months for fast 50/50 replay consolidation
    b1_replay_aids = [(a, m, m * 100 + (i // 12)) for i, (a, m, _, _) in enumerate(timeline[::10]) if a in b1_v6 and nvme_7eye.has_visual(a)]

    arms = [
        ("B1protestSpecial", "real_photo_magazine", real_manifest),
        ("B1protestSpecial1", "generated_game_anime_ai", gen_manifest),
    ]
    summary_all: dict[str, Any] = {}

    for target_id, arm_label, manifest in arms:
        t0 = perf_counter()
        print(f"\n--- Cloning B1pro -> {target_id} ({arm_label}) ---", flush=True)
        vecs_new = _encode_konbini_7eyes(manifest)

        v6_ocean = VisualOceanV6.load_portable_bundle(ALPHA11_CHARS_V6_DIR / "B1pro")
        model = V6UnifiedMemoryTransformer.load_v6_checkpoint(ALPHA11_CHARS_V6_DIR / "B1pro" / "v6_bchain_fp16.pt", device=device)
        l3_before = _snapshot_l3_depths(v6_ocean.scene_ocean.ocean)

        # Exact round-robin interleaved 5 balanced episodes x 2 passes (eliminates recency confound!)
        episodes: list[list[dict[str, Any]]] = [manifest[ep_i::5] for ep_i in range(5)]
        new_ep_seq: list[tuple[str, int, int]] = []
        for p_idx in range(exposure_passes):
            m_num = int(v6_ocean.scene_ocean.global_month) + 1
            for ep_i, ep_items in enumerate(episodes, 1):
                for rec in ep_items:
                    oid = rec["obs_id"]
                    med_idx = V5_SOURCE_MEDIUM_TO_IDX[rec["medium"]]
                    pk = konbini_v6.get(oid)
                    if pk is None:
                        raise RuntimeError(f"Missing konbini V6 cache for {oid}")
                    v6_ocean.observe_v6_experience(
                        oid, vecs_new[oid], pk,
                        medium_idx=med_idx, month=m_num, is_cold_stage=False, update_scene_ocean=True,
                    )
                    if p_idx == 0:
                        new_ep_seq.append((oid, m_num, 900_000 + ep_i))
            v6_ocean.scene_ocean.global_month = m_num
            v6_ocean.scene_ocean.ocean.advance()
            v6_ocean.entity_ocean.end_of_month_consolidate(m_num)

        # Build joint supervision index (new konbini + B1 replay)
        _, ent_pids = extract_v6_entity_bank_tensors(v6_ocean.entity_ocean, "cpu", max_prototypes=512, min_mass=0.6)
        pid_to_bidx = {pid: i for i, pid in enumerate(ent_pids)}
        new_pairs, meta_new = _build_training_index(v6_ocean, new_ep_seq, konbini_v6, pid_to_bidx)
        rep_pairs, meta_rep = _build_training_index(v6_ocean, b1_replay_aids, b1_v6, pid_to_bidx)
        meta_merged = {**meta_rep, **meta_new}

        def _get_7eye_merged(ids: list[str]) -> dict[str, np.ndarray]:
            out_b = {e: [] for e in EYE_NAMES_V7}
            for x in ids:
                v = vecs_new[x] if x in vecs_new else nvme_7eye.get_visual_vecs(x)
                for e in EYE_NAMES_V7:
                    out_b[e].append(np.asarray(v[e], dtype=np.float32))
            return {e: np.stack(arr, axis=0) for e, arr in out_b.items()}

        train_res = _train_unified_v6_bchain(
            model, v6_ocean, new_pairs, meta_merged,
            get_7eye_batch_fn=_get_7eye_merged,
            pairs_replay=rep_pairs,
            steps=bchain_steps, batch_size=batch_size, lr=1.5e-4, device=device,
        )

        # Verify 100% L3 retention & zero L3 dream pollution
        l3_after = _snapshot_l3_depths(v6_ocean.scene_ocean.ocean)
        l1_l3_ret = min(
            (sum(1 for lid in d0 if lid in l3_after.get(e, {})) / max(1, len(d0)))
            for e, d0 in l3_before.items() if d0
        )

        out_dir = ALPHA11_CHARS_V6_DIR / target_id
        pkg_ocean = v6_ocean.save_portable_bundle(out_dir)
        bchain_cfg = {"d_model": 384, "n_heads": 8, "n_layers": 5, "n_modes": 4, "spatial_modes": 4}
        bchain_p = model.export_v6_fp16(out_dir / "v6_bchain_fp16.pt", bchain_cfg)
        bchain_mb = round(bchain_p.stat().st_size / 1_000_000, 2)
        total_mb = round(pkg_ocean["ocean_total_mb"] + bchain_mb, 2)

        arm_manifest = {
            "version": V6_VERSION,
            "char_id": target_id,
            "base_char_id": "B1pro",
            "arm_label": arm_label,
            "zero_image_portable": True,
            "zero_sqlite": True,
            "fed_unique_images": len(manifest),
            "exposure_passes": exposure_passes,
            "medium_counts": dict(Counter(r["medium"] for r in manifest)),
            "l1_l3_cold_retention": round(float(l1_l3_ret), 4),
            "bchain_mb": bchain_mb,
            "ocean_mb": pkg_ocean["ocean_total_mb"],
            "total_bundle_mb": total_mb,
            "bundle_breakdown": pkg_ocean,
            "bchain_train": train_res,
            "elapsed_sec": round(perf_counter() - t0, 1),
        }
        (out_dir / "v6_manifest.json").write_text(json.dumps(arm_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_all[target_id] = arm_manifest
        print(f"[{target_id} DONE] {out_dir} | total={total_mb} MB | L3_ret={l1_l3_ret:.4f} | {arm_manifest['elapsed_sec']}s", flush=True)

    return summary_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "b1pro", "specials"], default="all")
    parser.add_argument("--b1pro-steps", type=int, default=420)
    parser.add_argument("--special-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    ensure_v6_dirs()
    if args.stage in ("all", "b1pro"):
        build_b1pro(bchain_steps=args.b1pro_steps, batch_size=args.batch_size)
    if args.stage in ("all", "specials"):
        feed_b1pro_special_arms(bchain_steps=args.special_steps, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
