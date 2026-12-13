"""VisualOcean V5.0 (Alpha 1.1) — Item 2: Bidirectional Dream Write-Back (B -> A into L1) & L3 Firewall.

Zero edits to the 5 frozen Phase-1/2 files (`verify_frozen_hashes()` stays 100% green):
  1. `V5MultiEyeAdaptiveOcean(FastMultiEyeAdaptiveOcean)`:
       - `observe_dream_emergent()` injects B-chain cross-eye emergent vectors directly into `L1`
         (bypassing frozen `observe()` which journals into `L3` and `_background`).
       - Strict `L2 -> L3` firewall in `_send()`: any `dream_lineage` reaching `layer == 3` is
         dropped cleanly without ever touching `layers[3]` or `_depth[3]`.
       - Natural Ebbinghaus ΔN selection: un-resonated dreams cool out and are dropped cleanly;
         dreams that resonate (`cos >= 0.88`) with >= 2 independent real/creation events heat up
         and organically graduate into `L2` as endogenous character style/imagery islands.
       - Anti-collapse band-pass & quota guardrails (`novelty_dist in [0.08, 0.35]`, `L1 dream <= 5%`).
  2. `expand_frame_proj_5_to_6(model)`: expands V4 `Linear(5, d_model)` -> `Linear(6, d_model)`
     by copying cols 0..4 + bias and zero-initializing col 5 (`dream_emergent`), preserving exact
     backward compatibility with all 16 Alpha 1.0 `bchain_fp16.pt` checkpoints.
  3. `BidirectionalDreamEngine`: executes `A -> B` sleep replay followed by `B -> A` emergent
     vector harvesting & L1 write-back with a fail-closed `assert_zero_l3_dream_pollution()` check.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import (
    DREAM_EMERGENT_IDX,
    V5_EYE_NAMES,
    V5_NUM_SOURCE_MEDIA,
    bootstrap_alpha10_paths,
    island_reality_frame_dist_v5,
)

bootstrap_alpha10_paths()

from five_eye_ocean_v5 import EYE_NAMES_V7, EqualizedFiveOcean
from ocean_kernel import Island, normalize
from track_b_memory_transformer import (
    ACTUATOR_EYES_V7,
    EYE_TO_IDX,
    compute_multimodal_loss,
    memory_bank_to_tensors,
)
from v4_dream_trainer import V4DreamTrainer, _sample_weighted_ids
from v4_ocean_engine import (
    FastMultiEyeAdaptiveOcean,
    FeatureCache,
    V4DevelopmentalOcean,
    strip_obs_suffix,
)


class V5MultiEyeAdaptiveOcean(FastMultiEyeAdaptiveOcean):
    """Zero-frozen-edit subclass enabling B->A L1 dream write-back with hard L3 firewall."""

    def _ensure_v5_state(self) -> None:
        if not hasattr(self, "_dream_lineages"):
            self._dream_lineages: set[int] = set()
        if not hasattr(self, "_dream_resonance_hits"):
            self._dream_resonance_hits: dict[int, int] = {}
        if not hasattr(self, "_dream_total_writes"):
            self._dream_total_writes: int = 0
        if not hasattr(self, "_dream_total_promoted_l2"):
            self._dream_total_promoted_l2: int = 0
        if not hasattr(self, "_dream_total_dropped"):
            self._dream_total_dropped: int = 0

    def _send(self, layer, lineage, items):
        self._ensure_v5_state()
        if lineage in self._dream_lineages:
            if layer >= 3:
                # Hard L2 -> L3 firewall: dream_emergent NEVER enters L3 cold pool or _depth[3]!
                self._dream_total_dropped += 1
                still_alive = any(lineage in self.layers[L] for L in (0, 1, 2))
                if not still_alive:
                    self._dream_lineages.discard(lineage)
                    self._dream_resonance_hits.pop(lineage, None)
                return
            if layer == 2:
                # Require >= 2 independent real/creation resonance events to graduate L1 -> L2
                if self._dream_resonance_hits.get(lineage, 0) < 2:
                    self._dream_total_dropped += 1
                    still_alive = any(lineage in self.layers[L] for L in (0, 1))
                    if not still_alive:
                        self._dream_lineages.discard(lineage)
                        self._dream_resonance_hits.pop(lineage, None)
                    return
                self._dream_total_promoted_l2 += 1
        return super()._send(layer, lineage, items)

    def _merge_match(self, x, calibration, layer):
        """Strict epistemic isolation: real observations never merge into a `dream_emergent` lineage.

        Prevents frozen `MemoryOcean.observe()` from journaling a `dream_lineage` into `layers[3]`.
        Resonance between real observations and L1 dreams is instead tracked cleanly in `observe()`.
        """
        self._ensure_v5_state()
        if not self._dream_lineages:
            return super()._merge_match(x, calibration, layer)
        view = self._view(layer)
        if not view.islands:
            return None
        raw, _, overlap = self._geometry(x, view, calibration)
        p = self.params
        raw_floor = self._merge_floor if self._has_local_scale() else max(self._merge_floor, p.cold_merge_raw)
        non_dream = np.array([isl.island_id not in self._dream_lineages for isl in view.islands], dtype=bool)
        eligible = np.flatnonzero(non_dream & (raw >= raw_floor) & (overlap >= p.merge_overlap))
        return view.islands[eligible[overlap[eligible].argmax()]] if eligible.size else None

    def observe(self, vector, step=None, obs_id=None, **kwargs):
        """Standard real observation + passive resonance reinforcement on active L1 dream islands."""
        self._ensure_v5_state()
        res = super().observe(vector, step=step, obs_id=obs_id, **kwargs)
        if self._dream_lineages and self.layers[1]:
            x = normalize(np.asarray(vector, dtype=np.float64))
            if x.any():
                boosted = False
                for lid in list(self._dream_lineages):
                    isl = self.layers[1].get(lid)
                    if isl is None or not isl.points:
                        continue
                    cos_sim = float(np.dot(x, isl.center))
                    if cos_sim >= 0.88:
                        self._dream_resonance_hits[lid] = self._dream_resonance_hits.get(lid, 0) + 1
                        isl.heat = min(2.2, float(isl.heat) + 0.35)
                        isl.last_step = self.step
                        boosted = True
                if boosted:
                    self._invalidate()
                    self._clear_fast_caches()
        return res

    def _min_cosine_dist_to_real_islands(self, x: np.ndarray) -> float:
        """Compute minimum cosine distance `1 - max_cos` against all non-dream islands in L1..L3."""
        centers: list[np.ndarray] = []
        seen: set[int] = set()
        for L in (1, 2, 3):
            for lid, isl in self.layers[L].items():
                if lid in seen or lid in self._dream_lineages or not isl.points:
                    continue
                if L == 3 and self._depth[3].get(lid, 0) <= 0:
                    continue
                seen.add(lid)
                centers.append(np.asarray(isl.center, dtype=np.float64))
        if not centers:
            return 0.20  # Neutral mid-band novelty when ocean has no real islands yet
        mat = np.stack(centers, axis=0)
        max_cos = float(np.clip((mat @ x).max(), -1.0, 1.0))
        return 1.0 - max_cos

    def observe_dream_emergent(
        self,
        vector: np.ndarray,
        obs_id: str,
        *,
        heat_init: float = 0.88,
        novelty_min: float = 0.08,
        novelty_max: float = 0.35,
        max_dream_l1_ratio: float = 0.05,
        min_dream_slots: int = 2,
    ) -> dict[str, Any]:
        """Inject a B-chain emergent vector directly into L1 (strictly bypassing L3 & _background)."""
        self._ensure_v5_state()
        x = self._unit(vector)
        tag_id = str(obs_id) if str(obs_id).startswith("dream::") else f"dream::{obs_id}"

        # 1. Anti-collapse novelty band-pass check against real islands
        nov_dist = self._min_cosine_dist_to_real_islands(x)
        if nov_dist < novelty_min:
            return {"accepted": False, "reason": "too_close_to_real_memory", "novelty_dist": round(nov_dist, 4)}
        if nov_dist > novelty_max:
            return {"accepted": False, "reason": "too_far_hallucination_risk", "novelty_dist": round(nov_dist, 4)}

        # 2. Check if it merges cleanly with an existing L1 dream island
        best_dlid: int | None = None
        best_dcos = -1.0
        for lid in list(self._dream_lineages):
            isl = self.layers[1].get(lid)
            if isl is None or not isl.points:
                continue
            c = float(np.dot(x, isl.center))
            if c > best_dcos:
                best_dcos = c
                best_dlid = lid

        if best_dlid is not None and best_dcos >= 0.90:
            isl = self.layers[1][best_dlid]
            isl._append([(tag_id, x)], self.params.representative_cap)
            isl._pending.append((tag_id, x))
            isl.contact_count += 1
            isl.heat = min(1.35, float(isl.heat) + 0.20)
            isl.last_step = max(0, int(self.step))
            self._depth[1][best_dlid] = self._depth[1].get(best_dlid, 0) + 1
            self._dream_total_writes += 1
            self._invalidate()
            self._clear_fast_caches()
            return {
                "accepted": True,
                "merged": True,
                "lineage_id": int(best_dlid),
                "novelty_dist": round(nov_dist, 4),
            }

        # 3. Quota guard on total dream islands inside L1
        active_dream_l1 = sum(1 for lid in self._dream_lineages if lid in self.layers[1])
        total_l1 = len(self.layers[1])
        allowed_dream_slots = max(int(min_dream_slots), int(math.floor(max_dream_l1_ratio * (total_l1 + 1))))
        if active_dream_l1 >= allowed_dream_slots:
            return {
                "accepted": False,
                "reason": "l1_dream_quota_full",
                "active_dream_l1": active_dream_l1,
                "allowed_slots": allowed_dream_slots,
                "novelty_dist": round(nov_dist, 4),
            }

        # 4. Allocate new isolated dream lineage directly in L1 (NEVER touching L3 or _background)
        lid = int(self._next_lineage)
        self._next_lineage += 1
        self._dream_lineages.add(lid)
        self._dream_resonance_hits[lid] = 0
        self._fatigue[lid] = 0.0
        cur_step = max(0, int(self.step))

        isl = Island(
            island_id=lid,
            points=[x.copy()],
            obs_ids=[tag_id],
            center=x.copy(),
            contact_count=1,
            heat=float(heat_init),
            fatigue=0.0,
            last_step=cur_step,
            created_step=cur_step,
            _pending=[(tag_id, x.copy())],
            _sum=x.copy(),
        )
        self.layers[1][lid] = isl
        self._depth[1][lid] = 1
        self._dream_total_writes += 1
        self._invalidate()
        self._clear_fast_caches()
        return {
            "accepted": True,
            "merged": False,
            "lineage_id": lid,
            "novelty_dist": round(nov_dist, 4),
        }


def upgrade_ocean_v5(ocean: EqualizedFiveOcean) -> EqualizedFiveOcean:
    """In-place zero-frozen-edit upgrade of all eyes + semantic ocean to `V5MultiEyeAdaptiveOcean`."""
    for oc in list(ocean.eyes.values()) + [ocean.semantic]:
        if not isinstance(oc, V5MultiEyeAdaptiveOcean):
            oc.__class__ = V5MultiEyeAdaptiveOcean
        oc._ensure_v5_state()
        oc._clear_fast_caches()
    return ocean


def assert_zero_l3_dream_pollution(ocean: EqualizedFiveOcean) -> dict[str, Any]:
    """Fail-closed audit verifying ZERO dream_emergent lineages or obs_ids exist in L3."""
    violations: list[str] = []
    l1_dreams = 0
    l2_dreams = 0
    for name, oc in list(ocean.eyes.items()) + [("semantic", ocean.semantic)]:
        d_lids: set[int] = getattr(oc, "_dream_lineages", set())
        for lid in d_lids:
            if lid in oc.layers[3] or oc._depth[3].get(lid, 0) > 0:
                violations.append(f"{name}:dream_lineage_{lid}_in_L3")
            if lid in oc.layers[1]:
                l1_dreams += 1
            if lid in oc.layers[2]:
                l2_dreams += 1
        for lid, isl in oc.layers[3].items():
            if any(str(oid).startswith("dream::") for oid in isl.obs_ids):
                violations.append(f"{name}:dream_obs_in_L3_island_{lid}")

    if violations:
        raise AssertionError(f"L3 DREAM POLLUTION DETECTED: {violations[:10]}")
    return {"ok": True, "l1_dream_islands": l1_dreams, "l2_dream_islands": l2_dreams, "violations": []}


def expand_frame_proj_5_to_6(model: nn.Module) -> bool:
    """Backward-compatible expansion of B-chain `frame_proj` from 5 -> 6 channels (`dream_emergent`)."""
    fp = getattr(model, "frame_proj", None)
    if fp is None or not isinstance(fp, nn.Linear):
        return False
    if fp.in_features == V5_NUM_SOURCE_MEDIA:
        return False
    if fp.in_features != 5:
        raise ValueError(f"Unexpected frame_proj in_features={fp.in_features}; expected 5 or {V5_NUM_SOURCE_MEDIA}")
    new_fp = nn.Linear(V5_NUM_SOURCE_MEDIA, fp.out_features, bias=(fp.bias is not None)).to(
        device=fp.weight.device, dtype=fp.weight.dtype
    )
    with torch.no_grad():
        new_fp.weight[:, :5].copy_(fp.weight)
        new_fp.weight[:, 5].zero_()
        if fp.bias is not None and new_fp.bias is not None:
            new_fp.bias.copy_(fp.bias)
    model.frame_proj = new_fp
    return True


def extract_v5_memory_bank(
    ocean: EqualizedFiveOcean,
    *,
    frame_lookup: dict[str, int] | None = None,
    include_l3_ballast: bool = True,
    max_per_eye: dict[str, int] | None = None,
    max_l3_per_eye: int = 16,
    num_frame_channels: int = V5_NUM_SOURCE_MEDIA,
) -> dict[str, Any]:
    """Extract 4-tier KV memory bank with 6-channel V5 source monitoring (`dream_emergent` = idx 5)."""
    active_eyes = tuple(e for e in EYE_NAMES_V7 if e in ocean.eyes)
    if max_per_eye is None:
        max_per_eye = {e: 40 for e in active_eyes}
    lookup = frame_lookup or {}

    tokens: list[dict[str, Any]] = []
    for e in active_eyes:
        oc = ocean.eyes[e]
        p = oc.params
        seen: set[int] = set()
        eye_rows: list[tuple[int, float, dict[str, Any]]] = []
        d_lids: set[int] = getattr(oc, "_dream_lineages", set())

        for L in (0, 1, 2):
            gate = p.activity_thresholds[L] + (p.deep_l0_activity_boost if L == 0 else 0.0)
            kappa = p.deep_kappa if L == 0 else p.fatigue_kappa[L]
            for lid, isl in oc.layers[L].items():
                if lid in seen or not isl.points:
                    continue
                act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                is_dream = lid in d_lids
                if act < gate and not (L == 0 and float(isl.heat) >= 1.0) and not (is_dream and float(isl.heat) >= 0.45):
                    continue
                if isl.contact_count < p.mass_thresholds[L] and not (L == 0 and float(isl.heat) >= 1.0) and not is_dream:
                    continue
                seen.add(lid)
                vec = np.asarray(isl.center, dtype=np.float32)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-10:
                    vec = vec / nrm
                f_dist = island_reality_frame_dist_v5(isl.obs_ids, lookup, num_channels=num_frame_channels)
                eye_rows.append(
                    (
                        L,
                        float(isl.heat) + 0.25 * math.log1p(max(1, isl.contact_count)),
                        {
                            "eye": e,
                            "eye_id": EYE_TO_IDX[e],
                            "tier_id": L,
                            "lineage_id": int(lid),
                            "vec": vec,
                            "meta": np.array(
                                [
                                    math.log1p(max(1, isl.contact_count)) / 8.0,
                                    math.log1p(max(0.0, float(isl.heat))) / 4.0,
                                    min(3.0, max(0.0, float(isl.fatigue))),
                                ],
                                dtype=np.float32,
                            ),
                            "frame_dist": f_dist,
                            "obs_ids": list(isl.obs_ids[-8:]),
                        },
                    )
                )
        eye_rows.sort(key=lambda r: (r[0], -r[1]))
        for _, _, row in eye_rows[: max_per_eye.get(e, 40)]:
            tokens.append(row)

        if include_l3_ballast:
            l3_rows: list[tuple[float, dict[str, Any]]] = []
            for lid, depth in oc._depth[3].items():
                if depth <= 0 or lid in d_lids:
                    continue
                isl = oc.layers[3].get(lid)
                if isl is None or not isl.points:
                    continue
                vec = np.asarray(isl.center, dtype=np.float32)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-10:
                    vec = vec / nrm
                cold_h = float(p.cold_heat * math.log1p(depth))
                f_dist = island_reality_frame_dist_v5(isl.obs_ids, lookup, num_channels=num_frame_channels)
                l3_rows.append(
                    (
                        float(depth),
                        {
                            "eye": e,
                            "eye_id": EYE_TO_IDX[e],
                            "tier_id": 3,
                            "lineage_id": int(lid),
                            "vec": vec,
                            "meta": np.array(
                                [
                                    math.log1p(max(1, depth)) / 8.0,
                                    math.log1p(max(0.0, cold_h)) / 4.0,
                                    min(3.0, max(0.0, float(isl.fatigue))),
                                ],
                                dtype=np.float32,
                            ),
                            "frame_dist": f_dist,
                            "obs_ids": list(isl.obs_ids[-8:]),
                        },
                    )
                )
            l3_rows.sort(key=lambda r: -r[0])
            for _, row in l3_rows[:max_l3_per_eye]:
                tokens.append(row)

    tier_counts = Counter(t["tier_id"] for t in tokens)
    return {
        "eye_names": active_eyes,
        "tokens": tokens,
        "n_tokens": len(tokens),
        "tier_counts": {f"L{k}": int(tier_counts.get(k, 0)) for k in (0, 1, 2, 3)},
    }


class BidirectionalDreamEngine:
    """Executes symmetric A <-> B sleep replay: A -> B weight update + B -> A L1 emergent write-back."""

    def __init__(self, trainer: V4DreamTrainer) -> None:
        self.trainer = trainer
        expand_frame_proj_5_to_6(self.trainer.model)

    def run_bidirectional_sleep(
        self,
        v4_ocean: V4DevelopmentalOcean,
        cache: FeatureCache,
        frame_lookup: dict[str, int],
        *,
        lr: float,
        steps: int,
        max_emergent_writes_per_eye: int = 3,
        tag: str = "v5_bidir_sleep",
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        upgrade_ocean_v5(v4_ocean.ocean)
        if rng is None:
            rng = np.random.default_rng(20261207 + self.trainer.total_sleep_steps)

        # --------------------------------------------------------------
        # Phase 1: A -> B (6-channel KV bank sleep replay)
        # --------------------------------------------------------------
        num_ch = int(getattr(self.trainer.model.frame_proj, "in_features", V5_NUM_SOURCE_MEDIA))
        bank = extract_v5_memory_bank(
            v4_ocean.ocean,
            frame_lookup=frame_lookup,
            include_l3_ballast=True,
            num_frame_channels=num_ch,
        )
        if bank["n_tokens"] == 0:
            return {"tag": tag, "skipped": True, "l3_audit": assert_zero_l3_dream_pollution(v4_ocean.ocean)}
        mem_t = memory_bank_to_tensors(bank, self.trainer.device)

        weights = v4_ocean.compute_live_asset_weights()
        all_seen_vis = [a for a, _, _, _ in v4_ocean.visual_history if cache.has_visual(a)]
        cold_vis = [a for a, _, _, is_c in v4_ocean.visual_history if is_c and cache.has_visual(a)]
        if not all_seen_vis:
            return {"tag": tag, "skipped": True, "l3_audit": assert_zero_l3_dream_pollution(v4_ocean.ocean)}

        w_l01 = {a: w for a, w in weights["l01"].items() if cache.has_visual(a)}
        w_l12 = {a: w for a, w in weights["l12"].items() if cache.has_visual(a)}
        w_l3 = {a: w for a, w in weights["l3"].items() if cache.has_visual(a)}

        B = min(self.trainer.cfg.batch_size, max(16, len(all_seen_vis)))
        f01, f12, _ = self.trainer.cfg.replay_mix
        n01 = max(1, int(round(B * f01)))
        n12 = max(1, int(round(B * f12)))
        n3 = max(1, B - n01 - n12)

        for pg in self.trainer.opt.param_groups:
            pg["lr"] = float(lr)

        use_amp = self.trainer.device.type == "cuda"
        self.trainer.model.train()
        losses: list[float] = []
        act_eyes = tuple(self.trainer.model.actuator_eyes)

        for _ in range(steps):
            batch_ids = (
                _sample_weighted_ids(w_l01, all_seen_vis, n01, rng)
                + _sample_weighted_ids(w_l12, all_seen_vis, n12, rng)
                + _sample_weighted_ids(w_l3, cold_vis or all_seen_vis, n3, rng)
            )
            np_vecs = cache.get_visual_batch(batch_ids)
            vecs_b = {e: torch.from_numpy(np_vecs[e]).to(self.trainer.device, non_blocking=True) for e in EYE_NAMES_V7}
            cur_B = len(batch_ids)
            masks_b: dict[str, torch.Tensor] = {}
            r_mode = torch.rand((cur_B,), device=self.trainer.device)
            loo_choice = torch.randint(0, len(act_eyes), (cur_B,), device=self.trainer.device)
            for idx_e, e in enumerate(act_eyes):
                m_full = r_mode < 0.35
                m_rand = (r_mode >= 0.35) & (r_mode < 0.70) & (torch.rand((cur_B,), device=self.trainer.device) < 0.55)
                m_loo = (r_mode >= 0.70) & (loo_choice == idx_e)
                masks_b[e] = m_full | m_rand | m_loo
            any_m = torch.zeros((cur_B,), dtype=torch.bool, device=self.trainer.device)
            for e in act_eyes:
                any_m = any_m | masks_b[e]
            masks_b["entropy"] = masks_b["entropy"] | (~any_m)

            self.trainer.opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = self.trainer.model(vecs_b, masks_b, mem_t)
                loss, _ = compute_multimodal_loss(out["preds"], vecs_b, masks_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.trainer.model.parameters(), 1.5)
            self.trainer.opt.step()
            losses.append(float(loss.item()))
            self.trainer.total_sleep_steps += 1

        # --------------------------------------------------------------
        # Phase 2: B -> A (Cross-eye dream emergence written strictly to L1)
        # --------------------------------------------------------------
        self.trainer.model.eval()
        probe_n = min(16, len(all_seen_vis))
        probe_ids = _sample_weighted_ids(w_l01 or w_l12, all_seen_vis, probe_n, rng)
        np_p = cache.get_visual_batch(probe_ids)
        # Cross-splice subject/semantic from shuffled pairs to elicit authentic cross-domain dream recombination
        perm = rng.permutation(probe_n)
        vecs_p: dict[str, torch.Tensor] = {}
        for e in EYE_NAMES_V7:
            arr = np_p[e][perm] if e in ("semantic_eye", "color") else np_p[e]
            vecs_p[e] = torch.from_numpy(arr).to(self.trainer.device)
        masks_p = {e: torch.ones((probe_n,), dtype=torch.bool, device=self.trainer.device) for e in act_eyes}

        accepted_counts: dict[str, int] = {e: 0 for e in act_eyes}
        reject_reasons: Counter = Counter()

        with torch.inference_mode():
            out_d = self.trainer.model(vecs_p, masks_p, mem_t)
            preds_d = out_d["preds"]
            for e in act_eyes:
                if e not in v4_ocean.ocean.eyes:
                    continue
                oc = v4_ocean.ocean.eyes[e]
                pi = torch.softmax(preds_d[e]["pi_logits"], dim=-1).cpu().numpy()  # (P, K)
                mu = preds_d[e]["mu"].cpu().numpy()  # (P, K, d)
                kappa = preds_d[e]["kappa"].cpu().numpy()  # (P, K)

                # Rank candidates by high mode confidence (pi * kappa)
                candidates: list[tuple[float, np.ndarray]] = []
                for i in range(probe_n):
                    k_best = int(np.argmax(pi[i] * kappa[i]))
                    score = float(pi[i, k_best] * kappa[i, k_best])
                    candidates.append((score, mu[i, k_best]))
                candidates.sort(key=lambda r: -r[0])

                written = 0
                for idx_c, (_, vec_c) in enumerate(candidates):
                    if written >= max_emergent_writes_per_eye:
                        break
                    oid = f"dream::{tag}::{e}::{self.trainer.total_sleep_steps}_{idx_c}"
                    wres = oc.observe_dream_emergent(vec_c, oid)
                    if wres.get("accepted"):
                        written += 1
                        accepted_counts[e] += 1
                    else:
                        reject_reasons[str(wres.get("reason", "rejected"))] += 1

        l3_audit = assert_zero_l3_dream_pollution(v4_ocean.ocean)
        return {
            "tag": tag,
            "steps": steps,
            "loss_start": round(losses[0], 4) if losses else 0.0,
            "loss_end": round(losses[-1], 4) if losses else 0.0,
            "b_to_a_accepted": accepted_counts,
            "b_to_a_rejected": dict(reject_reasons),
            "l3_audit": l3_audit,
        }
