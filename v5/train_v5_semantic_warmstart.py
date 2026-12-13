"""VisualOcean V5.0 (Alpha 1.1) — RTX 4070 Ti Warm-Start Trainer for Items 2 & 3.

Upgrades existing Alpha 1.0 character bundles under characters/<char_id> into
V5.0 bundles under characters_v5/<char_id>, preserving the originals:
  1. Loads existing `ocean.pkl` (upgraded to `V5MultiEyeAdaptiveOcean`) + `bchain_fp16.pt`
     (warm-started into `V5CrossEyeMemoryTransformer` with 6-ch `frame_proj`, `semantic_eye` 768d
     `SphericalMixtureHead`, and 384d cross-eye `joint_latent_proj`).
  2. Reconstructs exact same-episode temporal co-experience pairs `(anchor_id, partner_id, ep_idx)`
     strictly from that character's own developmental ancestors in `episode_manifest.jsonl` +
     `v4_assets.sqlite` + `<CACHE_ROOT>/_v4_7eye_cache`.
  3. Runs fast RTX 4070 Ti bfloat16 warm-start:
       - Stage 1: Frozen trunk — trains `semantic_eye` head, `semantic_eye` mask token,
         `joint_latent_proj`, and `frame_proj` col 5 via 6-eye masked NLL + same-episode InfoNCE.
       - Stage 2: Gentle low-LR joint polish across full B-chain + **Item 2 B -> A dream write-back**
         (injecting emergent actuator & semantic vectors directly into A-chain `L1`).
  4. Enforces fail-closed invariants before saving:
       - 5/5 frozen Phase-1/2 file hashes intact (`assert_frozen_core_intact()`)
       - ZERO L3 dream pollution (`assert_zero_l3_dream_pollution()`)
       - 100.0% L3 physical cold-pool depth preservation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .contracts import (
    ALPHA10_CHARS_DIR,
    ALPHA11_CHARS_V5_DIR,
    DEFAULT_MANIFEST_JSONL,
    DEFAULT_SQLITE_DB,
    NVME_CACHE_DIR,
    V5_NUM_SOURCE_MEDIA,
    V5_SEMANTIC_ACTUATOR_EYES,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)
from .dream_ocean import (
    assert_zero_l3_dream_pollution,
    extract_v5_memory_bank,
    upgrade_ocean_v5,
)
from .semantic_field import (
    V5CrossEyeMemoryTransformer,
    compute_v5_multimodal_and_episode_loss,
)

bootstrap_alpha10_paths()

from five_eye_ocean_v5 import EYE_NAMES_V7
from track_b_memory_transformer import memory_bank_to_tensors
from v4_ocean_engine import FeatureCache, ManifestTree, V4DevelopmentalOcean


def build_character_episode_pairs(
    char_id: str,
    tree: ManifestTree,
    cache: FeatureCache,
) -> list[tuple[str, str, int]]:
    """Build `(anchor_asset_id, co_experienced_partner_id, episode_int_id)` pairs strictly from char's history."""
    ancestors = tree.ancestors_of(char_id)
    pairs: list[tuple[str, str, int]] = []
    ep_counter = 0
    for b in ancestors:
        for gm in sorted(tree.branch_months.get(b, {}).keys()):
            for ep in tree.branch_months[b][gm]:
                pool_id = str(ep["asset_pool_id"])
                vis_items = [
                    aid
                    for aid, med in tree.pool_to_assets.get(pool_id, [])
                    if med != "literary_imagined" and cache.has_visual(aid)
                ]
                if len(vis_items) < 2:
                    continue
                ep_counter += 1
                # Connect temporal neighbors within window +-2 in the same coherent episode
                n = len(vis_items)
                for i in range(n):
                    for delta in (1, 2):
                        j = i + delta
                        if j < n:
                            pairs.append((vis_items[i], vis_items[j], ep_counter))
                            pairs.append((vis_items[j], vis_items[i], ep_counter))
    return pairs


def _snapshot_l3_depths(ocean) -> dict[str, dict[int, int]]:
    snap: dict[str, dict[int, int]] = {}
    for name, oc in list(ocean.eyes.items()) + [("semantic", ocean.semantic)]:
        snap[name] = {int(lid): int(d) for lid, d in oc._depth[3].items() if d > 0}
    return snap


def warmstart_character_v5(
    char_id: str,
    *,
    src_chars_dir: Path = ALPHA10_CHARS_DIR,
    out_chars_dir: Path = ALPHA11_CHARS_V5_DIR,
    tree: ManifestTree | None = None,
    cache: FeatureCache | None = None,
    stage1_steps: int = 240,
    stage2_steps: int = 80,
    batch_size: int = 128,
    lr_head: float = 1.2e-3,
    lr_joint: float = 1.5e-4,
    max_dream_writes_per_eye: int = 4,
    device: str = "cuda",
    seed: int = 20261206,
) -> dict[str, Any]:
    """Warm-start one Alpha 1.0 character into a full V5.0 bundle (Items 2 + 3) on RTX 4070 Ti."""
    t0 = perf_counter()
    assert_frozen_core_intact()

    src_dir = Path(src_chars_dir) / char_id
    out_dir = Path(out_chars_dir) / char_id
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    v4_ocean = V4DevelopmentalOcean.load(src_dir / "ocean.pkl")
    upgrade_ocean_v5(v4_ocean.ocean)
    l3_before = _snapshot_l3_depths(v4_ocean.ocean)

    model = V5CrossEyeMemoryTransformer.from_v4_checkpoint(src_dir / "bchain_fp16.pt", device=device)
    dev = next(model.parameters()).device

    if tree is None:
        tree = ManifestTree(DEFAULT_MANIFEST_JSONL, DEFAULT_SQLITE_DB, strict_approved_only=True)
    if cache is None:
        cache = FeatureCache(NVME_CACHE_DIR)

    pairs = build_character_episode_pairs(char_id, tree, cache)
    if len(pairs) < 16:
        raise RuntimeError(f"Insufficient episode co-experience pairs for {char_id}: {len(pairs)}")

    frame_lookup = dict(meta.get("frame_lookup_subset") or tree.frame_lookup)
    bank = extract_v5_memory_bank(v4_ocean.ocean, frame_lookup=frame_lookup, include_l3_ballast=True)
    mem_t = memory_bank_to_tensors(bank, dev)

    rng = np.random.default_rng(seed + abs(hash(char_id)) % 10000)
    torch.manual_seed(seed)
    use_amp = dev.type == "cuda"

    def _run_steps(n_steps: int, opt: torch.optim.Optimizer) -> list[dict[str, float]]:
        model.train()
        logs: list[dict[str, float]] = []
        n_pairs = len(pairs)
        B = min(batch_size, n_pairs)
        for _ in range(n_steps):
            idxs = rng.integers(0, n_pairs, size=B)
            anc_ids = [pairs[int(i)][0] for i in idxs]
            prt_ids = [pairs[int(i)][1] for i in idxs]
            ep_ids_t = torch.tensor([pairs[int(i)][2] for i in idxs], dtype=torch.long, device=dev)

            np_a = cache.get_visual_batch(anc_ids)
            np_p = cache.get_visual_batch(prt_ids)
            vecs_a = {e: torch.from_numpy(np_a[e]).to(dev, non_blocking=True) for e in EYE_NAMES_V7}
            vecs_p = {e: torch.from_numpy(np_p[e]).to(dev, non_blocking=True) for e in EYE_NAMES_V7}

            # Masking schedule: always supervise semantic_eye on >= 75% of samples + cross-eye actuators
            masks_a: dict[str, torch.Tensor] = {}
            r_mode = torch.rand((B,), device=dev)
            for e in V5_SEMANTIC_ACTUATOR_EYES:
                if e == "semantic_eye":
                    masks_a[e] = torch.rand((B,), device=dev) < 0.80
                else:
                    masks_a[e] = (r_mode < 0.35) | ((r_mode >= 0.35) & (torch.rand((B,), device=dev) < 0.45))
            masks_a["semantic_eye"][0] = True
            masks_p = {e: torch.zeros((B,), dtype=torch.bool, device=dev) for e in V5_SEMANTIC_ACTUATOR_EYES}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out_a = model(vecs_a, masks_a, mem_t)
                out_p = model(vecs_p, masks_p, mem_t)
                loss, m_dict = compute_v5_multimodal_and_episode_loss(
                    out_a["preds"],
                    vecs_a,
                    masks_a,
                    z_anchor=out_a["joint_z"],
                    z_partner=out_p["joint_z"],
                    episode_ids=ep_ids_t,
                    sem_partner_target=vecs_p["semantic_eye"],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            m_dict["loss"] = round(float(loss.item()), 4)
            logs.append(m_dict)
        return logs

    # Stage 1: Freeze trunk, warm-start new V5 heads (`semantic_eye` + `joint_latent_proj` + `frame_proj`)
    for p in model.parameters():
        p.requires_grad_(False)
    head_params = []
    for mod in (model.heads["semantic_eye"], model.joint_latent_proj, model.frame_proj):
        for p in mod.parameters():
            p.requires_grad_(True)
            head_params.append(p)
    model.mask_tokens["semantic_eye"].requires_grad_(True)
    head_params.append(model.mask_tokens["semantic_eye"])

    opt1 = torch.optim.AdamW(head_params, lr=lr_head, weight_decay=1e-2)
    logs_s1 = _run_steps(stage1_steps, opt1)

    # Stage 2: Gentle low-LR joint calibration across all parameters
    for p in model.parameters():
        p.requires_grad_(True)
    opt2 = torch.optim.AdamW(model.parameters(), lr=lr_joint, weight_decay=2e-2)
    logs_s2 = _run_steps(stage2_steps, opt2) if stage2_steps > 0 else []

    # ------------------------------------------------------------------
    # Item 2 + Item 3 Coupling: B -> A emergent dream write-back into L1
    # (both actuator eyes AND `semantic_eye` continuous emergent vectors!)
    # ------------------------------------------------------------------
    model.eval()
    probe_n = min(32, len(pairs))
    p_idxs = rng.integers(0, len(pairs), size=probe_n)
    p_aids = [pairs[int(i)][0] for i in p_idxs]
    p_pids = [pairs[int(i)][1] for i in p_idxs]
    np_pa = cache.get_visual_batch(p_aids)
    np_pp = cache.get_visual_batch(p_pids)
    # Cross-splice partner subject with anchor color/space to elicit novel cross-domain dreams
    vecs_d = {
        e: torch.from_numpy(np_pp[e] if e in ("subject", "color") else np_pa[e]).to(dev)
        for e in EYE_NAMES_V7
    }
    masks_d = {e: torch.ones((probe_n,), dtype=torch.bool, device=dev) for e in V5_SEMANTIC_ACTUATOR_EYES}

    dream_accepted: dict[str, int] = {e: 0 for e in V5_SEMANTIC_ACTUATOR_EYES}
    dream_rejected: Counter = Counter()
    with torch.inference_mode():
        out_d = model(vecs_d, masks_d, mem_t)
        for e in V5_SEMANTIC_ACTUATOR_EYES:
            oc = v4_ocean.ocean.eyes[e]
            pi = torch.softmax(out_d["preds"][e]["pi_logits"], dim=-1).cpu().numpy()
            mu = out_d["preds"][e]["mu"].cpu().numpy()
            kappa = out_d["preds"][e]["kappa"].cpu().numpy()
            cands = sorted(
                ((float(pi[i, int(np.argmax(pi[i] * kappa[i]))] * kappa[i, int(np.argmax(pi[i] * kappa[i]))]), mu[i, int(np.argmax(pi[i] * kappa[i]))]) for i in range(probe_n)),
                key=lambda r: -r[0],
            )
            written = 0
            for idx_c, (_, vec_c) in enumerate(cands):
                if written >= max_dream_writes_per_eye:
                    break
                res = oc.observe_dream_emergent(vec_c, f"dream::v5_warmstart::{char_id}::{e}::{idx_c}")
                if res.get("accepted"):
                    written += 1
                    dream_accepted[e] += 1
                else:
                    dream_rejected[str(res.get("reason", "rejected"))] += 1

    # Fail-closed invariant verification: zero L3 pollution & 100% L3 cold-pool retention
    l3_audit = assert_zero_l3_dream_pollution(v4_ocean.ocean)
    l3_after = _snapshot_l3_depths(v4_ocean.ocean)
    assert l3_before == l3_after, f"L3 cold-pool depth changed during V5 warm-start for {char_id}!"
    assert_frozen_core_intact()

    # Save V5 bundle into isolated `characters_v5/<char_id>/`
    orig_ckpt = torch.load(src_dir / "bchain_fp16.pt", map_location="cpu", weights_only=False)
    model.export_v5_fp16(out_dir / "v5_bchain_fp16.pt", dict(orig_ckpt.get("cfg") or {}))
    with (out_dir / "v5_ocean.pkl").open("wb") as f:
        pickle.dump(v4_ocean, f, protocol=pickle.HIGHEST_PROTOCOL)

    summary = {
        "version": "v5.0_alpha1.1",
        "char_id": char_id,
        "source_bundle": str(src_dir),
        "episode_pairs": len(pairs),
        "stage1_steps": stage1_steps,
        "stage2_steps": stage2_steps,
        "stage1_loss_start": logs_s1[0]["loss"],
        "stage1_loss_end": logs_s1[-1]["loss"],
        "stage1_sem_topK_cos_end": logs_s1[-1].get("semantic_eye_topK_cos"),
        "stage1_sem_partner_cos_end": logs_s1[-1].get("sem_partner_topK_cos"),
        "stage1_episode_pos_cos_end": logs_s1[-1].get("episode_pos_cos"),
        "stage2_loss_end": logs_s2[-1]["loss"] if logs_s2 else None,
        "dream_b_to_a_accepted": dream_accepted,
        "dream_b_to_a_rejected": dict(dream_rejected),
        "l3_audit": l3_audit,
        "l3_cold_pool_retention": 1.0,
        "elapsed_sec": round(perf_counter() - t0, 2),
        "frame_lookup_subset": frame_lookup,
    }
    (out_dir / "v5_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="VisualOcean V5.0 Warm-Start Trainer (Items 2 + 3)")
    ap.add_argument("--chars", type=str, default="B1,G7", help="Comma-separated character IDs (e.g. B1,B8,G1,G7)")
    ap.add_argument("--stage1-steps", type=int, default=240)
    ap.add_argument("--stage2-steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    tree = ManifestTree(DEFAULT_MANIFEST_JSONL, DEFAULT_SQLITE_DB, strict_approved_only=True)
    cache = FeatureCache(NVME_CACHE_DIR)
    char_list = [c.strip() for c in args.chars.split(",") if c.strip()]
    results = []
    for cid in char_list:
        print(f"[V5 Warm-Start] Starting {cid}...", flush=True)
        res = warmstart_character_v5(
            cid,
            tree=tree,
            cache=cache,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            batch_size=args.batch_size,
            device=args.device,
        )
        print(
            f"[V5 Warm-Start] Done {cid} in {res['elapsed_sec']}s | "
            f"loss {res['stage1_loss_start']} -> {res['stage2_loss_end'] or res['stage1_loss_end']} | "
            f"sem_cos={res['stage1_sem_topK_cos_end']} | ep_cos={res['stage1_episode_pos_cos_end']} | "
            f"L1_dreams={sum(res['dream_b_to_a_accepted'].values())} | L3_clean={res['l3_audit']['ok']}",
            flush=True,
        )
        results.append({k: v for k, v in res.items() if k != "frame_lookup_subset"})
    out_summary = ALPHA11_CHARS_V5_DIR / "v5_warmstart_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
