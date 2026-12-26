"""Shared training helpers for the V6.2 train and feed commands in v6.train_cli."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from v5.contracts import bootstrap_alpha10_paths
from v5.dream_ocean import extract_v5_memory_bank
from v5.semantic_field import compute_v5_multimodal_and_episode_loss

bootstrap_alpha10_paths()

from five_eye_ocean_v5 import EYE_NAMES_V7
from track_b_memory_transformer import memory_bank_to_tensors

from v6.bchain_v6 import (
    V6UnifiedMemoryTransformer,
    compute_spatial_gmm_loss,
    extract_v6_entity_bank_tensors,
)
from v6.cache_v6 import V6FeatureCache
from v6.ocean_v6 import VisualOceanV6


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
