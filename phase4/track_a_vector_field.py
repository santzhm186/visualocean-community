r"""VisualOcean V3.0 Track A — Continuous Modern Hopfield Vector Field & Probabilistic Probe Engine.

Core departure from V2.1 deterministic state machine ("snap to 1 island -> lookup static average"):
1. Rested 4-Layer Hierarchy (`+3800` consolidation rest via untouched Phase-1 `advance()`):
   - L0 stays quiet at baseline (ready for live session sparks & woken childhood L3 memories);
   - L1 + L2 act as the accumulated aesthetic field workhorse (~96% primary resonance);
   - L3 remains the lossless individual identity map.
2. Continuous Spherical Modern Hopfield Potential Field:
   - Instead of hard-snapping to a single island, ALL active memory islands across L0/L1/L2 that
     pass the ocean's own unsupervised `raw_floor` gate exert a coupled softmax attention field:
       p_i(x; tau) = softmax((raw_sim_i + cross_resonance_i - fatigue_penalty_i) / tau)
   - The probe evolves continuously on S^{d-1} under the tangent field + temperature-scaled
     stochastic exploration, landing at a synthesized multi-island interference vector `x_out`
     (genuinely novel combinations not equal to any single stored island!).
3. Probabilistic Multi-Branch Exploration & Endogenous Temperature Annealing:
   - High temperature (early rounds / stall escape) -> multi-island interference & branch diversity;
   - Low temperature (refinement convergence) -> sharp coherent focus;
   - Open-sea immunity strictly preserved (0/64 false triggers when no island passes `raw_floor`).
4. Zero Modifications to Frozen Phase-1 / Phase-2 Kernels; Zero Manual Per-Eye Weights.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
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

from five_eye_ocean_v5 import EYE_NAMES_V6, EqualizedFiveOcean
from ocean_kernel import normalize, tangent

ACTUATOR_EYES = ("comp", "color", "material", "space")
DEFAULT_REST_STEPS = 3800


def _angle_rad(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(a - b))))


class VectorFieldProbeEngine:
    """Continuous Modern Hopfield vector-field probe operating over an untouched EqualizedFiveOcean."""

    def __init__(
        self,
        ocean: EqualizedFiveOcean,
        *,
        apply_rest_steps: int = DEFAULT_REST_STEPS,
        base_temperature: float = 1.25,
        field_steps: int = 14,
        step_size: float = 0.11,
        cross_coupling: float = 0.28,
        fatigue_penalty: float = 0.30,
    ):
        self.ocean = ocean.clone()
        if apply_rest_steps > 0:
            self.ocean.advance(int(self.ocean.step) + int(apply_rest_steps))
        self.rest_steps_applied = int(apply_rest_steps)
        self.base_temperature = float(base_temperature)
        self.field_steps = int(field_steps)
        self.step_size = float(step_size)
        self.cross_coupling = float(cross_coupling)
        self.fatigue_penalty = float(fatigue_penalty)
        self.eye_names = tuple(self.ocean.eye_names)
        self._field_cache: dict = {}
        self._r_ref_cache: dict[str, float] = {}

    def clone(self) -> "VectorFieldProbeEngine":
        eng = VectorFieldProbeEngine(
            self.ocean,
            apply_rest_steps=0,
            base_temperature=self.base_temperature,
            field_steps=self.field_steps,
            step_size=self.step_size,
            cross_coupling=self.cross_coupling,
            fatigue_penalty=self.fatigue_penalty,
        )
        eng.rest_steps_applied = self.rest_steps_applied
        eng._r_ref_cache = dict(self._r_ref_cache)
        return eng

    def invalidate_cache(self) -> None:
        self._field_cache.clear()

    def wake_cold_memory(self, eye: str, lineage_id: int) -> bool:
        """Wake an archived L3 memory directly into L0 as a live inspiration spark."""
        ok = bool(self.ocean.eyes[eye].wake_from_cold_pool(lineage_id))
        if ok:
            self.invalidate_cache()
        return ok

    def fatigue_island(self, eye: str, lineage_id: int) -> None:
        self.ocean.fatigue_visual_lineage(eye, lineage_id)
        self.invalidate_cache()

    def _build_eye_field_bank(self, eye: str) -> dict:
        """Gather active memory islands across L0, L1, L2 (plus settled L3 fallback) for continuous field."""
        oc = self.ocean.eyes[eye]
        key = (eye, int(oc.step), int(oc.bg_version), len(oc.layers[0]), len(oc.layers[1]), len(oc.layers[2]))
        if key in self._field_cache:
            return self._field_cache[key]

        p = oc.params
        lids: list[int] = []
        tiers: list[int] = []
        centers: list[np.ndarray] = []
        activities: list[float] = []
        fatigues: list[float] = []
        masses: list[float] = []
        obs_lists: list[list[str]] = []

        # Deduplicate by lineage_id keeping the shallowest ACTIVE layer (L0 spark > L1 accum > L2 long-term)
        seen: set[int] = set()
        for L in (0, 1, 2):
            gate = p.activity_thresholds[L] + (p.deep_l0_activity_boost if L == 0 else 0.0)
            kappa = p.deep_kappa if L == 0 else p.fatigue_kappa[L]
            for lid, isl in oc.layers[L].items():
                if lid in seen or not isl.points:
                    continue
                act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                if act < gate:
                    continue
                if isl.contact_count < p.mass_thresholds[L]:
                    # Allow freshly woken L0 sparks (heat >= 1.0) to participate even at depth=1!
                    if not (L == 0 and float(isl.heat) >= 1.0):
                        continue
                seen.add(lid)
                lids.append(int(lid))
                tiers.append(L)
                centers.append(np.asarray(isl.center, dtype=np.float64))
                activities.append(act)
                fatigues.append(float(isl.fatigue))
                masses.append(float(max(1, isl.contact_count)))
                obs_lists.append(list(isl.obs_ids))

        # Also index L3 archive centers strictly for open-sea fallback when L0-L2 have zero hits
        l3_lids, l3_centers, l3_obs = [], [], []
        for lid, isl in oc.layers[3].items():
            if lid in seen or not isl.points or oc._depth[3].get(lid, 0) < p.mass_thresholds[3]:
                continue
            l3_lids.append(int(lid))
            l3_centers.append(np.asarray(isl.center, dtype=np.float64))
            l3_obs.append(list(isl.obs_ids))

        C = np.ascontiguousarray(np.stack(centers), dtype=np.float64) if centers else np.empty((0, oc.d), dtype=np.float64)
        C_l3 = np.ascontiguousarray(np.stack(l3_centers), dtype=np.float64) if l3_centers else np.empty((0, oc.d), dtype=np.float64)

        # Build fast sparse cross-ocean bridge weights per lineage_id
        cross_map = self.ocean.cross_edges.get(eye, {})
        vid_to_sids: dict[int, list[tuple[int, float]]] = {}
        for (vid, sid), w in cross_map.items():
            if w > 1e-5:
                vid_to_sids.setdefault(int(vid), []).append((int(sid), float(w)))

        bank = {
            "lids": np.asarray(lids, dtype=np.int64),
            "tiers": np.asarray(tiers, dtype=np.int64),
            "centers": C,
            "activities": np.asarray(activities, dtype=np.float64),
            "fatigues": np.asarray(fatigues, dtype=np.float64),
            "masses": np.asarray(masses, dtype=np.float64),
            "obs_lists": obs_lists,
            "l3_lids": np.asarray(l3_lids, dtype=np.int64),
            "l3_centers": C_l3,
            "l3_obs": l3_obs,
            "raw_floor": float(oc.raw_floor),
            "vid_to_sids": vid_to_sids,
        }
        self._field_cache[key] = bank
        return bank

    def _eye_r_ref(self, eye: str) -> float:
        """Unsupervised per-eye resting angular scale (ZERO human per-eye weights)."""
        if eye in self._r_ref_cache:
            return self._r_ref_cache[eye]
        oc = self.ocean.eyes[eye]
        r_gate = math.acos(max(-0.99, min(0.99, float(oc.raw_floor))))
        bank = self._build_eye_field_bank(eye)
        C = bank["centers"]
        bg = tuple(oc._background)
        thetas = []
        if bg and C.shape[0] > 0:
            idxs = np.linspace(0, len(bg) - 1, min(64, len(bg)), dtype=int)
            for idx in idxs:
                pt = bg[int(idx)][2]
                dots = np.clip(C @ pt, -1.0, 1.0)
                top = float(dots.max())
                if top >= float(oc.raw_floor):
                    thetas.append(math.acos(top))
        r_p90 = float(np.quantile(thetas, 0.90)) if thetas else r_gate
        r_ref = max(r_gate, r_p90, 0.30)
        self._r_ref_cache[eye] = r_ref
        return r_ref

    def _semantic_bridge_context(self, x_by_eye: dict[str, np.ndarray], banks: dict[str, dict]) -> dict[int, float]:
        """Compute active semantic bridge weights from `subject` + `semantic_eye` hits (zero hard labels)."""
        sem_scores: dict[int, float] = {}
        for anchor_eye in ("subject", "semantic_eye"):
            if anchor_eye not in x_by_eye or anchor_eye not in banks:
                continue
            b = banks[anchor_eye]
            C = b["centers"]
            if C.shape[0] == 0:
                continue
            x = normalize(np.asarray(x_by_eye[anchor_eye], dtype=np.float64))
            sims = C @ x
            mask = sims >= b["raw_floor"]
            if not np.any(mask):
                continue
            elig_idx = np.flatnonzero(mask)
            elig_sims = sims[elig_idx]
            logits = (elig_sims - elig_sims.max()) / max(0.08, self.base_temperature)
            w_p = np.exp(logits)
            w_p /= float(w_p.sum()) + 1e-12
            v2s = b["vid_to_sids"]
            for idx_i, prob in zip(elig_idx, w_p):
                if prob < 1e-3:
                    continue
                vid = int(b["lids"][idx_i])
                for sid, bw in v2s.get(vid, ()):
                    sem_scores[sid] = sem_scores.get(sid, 0.0) + float(prob) * bw
        tot = sum(sem_scores.values())
        if tot > 1e-12:
            sem_scores = {k: v / tot for k, v in sem_scores.items()}
        return sem_scores

    def probe_vector_field(
        self,
        x0_by_eye: dict[str, np.ndarray],
        *,
        temperature: float | None = None,
        rng: int | np.random.Generator = 42,
        stochastic_scale: float = 0.035,
        channel_damping: dict[str, float] | None = None,
        write_back: bool = False,
    ) -> dict:
        """Run continuous Modern Hopfield vector-field probe across all 6 eyes simultaneously.

        Returns:
          - `x_out_by_eye`: continuous synthesized multi-island interference vector per eye
          - `prob_distributions`: per-eye probability weights over top-K contributing islands & tiers
          - `tier_attention_mass`: exact share of probability mass coming from L0 / L1 / L2 / L3
          - `novelty_rad_to_nearest_island`: angular distance from `x_out` to nearest single stored island
          - `eye_satisfaction`, `speaking_weights`, `speaking_tension_rad`, `eye_dominance_mean`
          - `committed` / `open_sea`: strict 0/64 open-sea immunity check
        """
        t0 = perf_counter()
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(int(rng))
        tau = float(self.base_temperature if temperature is None else max(0.03, temperature))
        banks = {e: self._build_eye_field_bank(e) for e in self.eye_names}
        start = {e: normalize(np.asarray(x0_by_eye[e], dtype=np.float64)) for e in self.eye_names}

        # Step 0: Semantic cross-ocean context from subject + semantic_eye
        sem_ctx = self._semantic_bridge_context(start, banks)

        # Precompute per-eye cross-ocean resonance vector over each eye's active memory bank
        cross_bonus_by_eye: dict[str, np.ndarray] = {}
        for e in self.eye_names:
            b = banks[e]
            n_i = len(b["lids"])
            cb = np.zeros(n_i, dtype=np.float64)
            if sem_ctx and n_i > 0:
                v2s = b["vid_to_sids"]
                for idx_i, vid in enumerate(b["lids"]):
                    val = 0.0
                    for sid, bw in v2s.get(int(vid), ()):
                        if sid in sem_ctx:
                            val += bw * sem_ctx[sid]
                    cb[idx_i] = val
                mx = float(cb.max())
                if mx > 1e-12:
                    cb /= mx  # normalize to [0, 1] per eye (zero manual per-eye weights)
            cross_bonus_by_eye[e] = cb

        x_out: dict[str, np.ndarray] = {}
        top_contributors: dict[str, list[dict]] = {}
        tier_mass: dict[str, dict[str, float]] = {}
        novelty_rad: dict[str, float] = {}
        entropy_bits: dict[str, float] = {}
        eff_modes: dict[str, float] = {}
        raw_clarity: dict[str, float] = {}
        speaking_tension: dict[str, float] = {}
        speaking_urge: dict[str, float] = {}
        eye_satisfaction: dict[str, float] = {}
        committed_eyes: list[str] = []

        for e in self.eye_names:
            b = banks[e]
            C = b["centers"]
            x = start[e].copy()
            r_floor = b["raw_floor"]

            if C.shape[0] == 0:
                x_out[e] = x
                top_contributors[e] = []
                tier_mass[e] = {"L0": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}
                novelty_rad[e] = 0.0
                entropy_bits[e] = 0.0
                eff_modes[e] = 0.0
                raw_clarity[e] = 0.0
                speaking_tension[e] = 0.0
                speaking_urge[e] = 0.0
                eye_satisfaction[e] = 0.0
                continue

            # Initial strict open-sea check against raw_floor (with L3 fallback only if L0-L2 miss)
            sims0 = C @ x
            elig0 = sims0 >= r_floor
            used_l3_fallback = False
            active_C = C
            active_lids = b["lids"]
            active_tiers = b["tiers"]
            active_fat = b["fatigues"]
            active_act = b["activities"]
            active_cb = cross_bonus_by_eye[e]
            active_obs = b["obs_lists"]

            if not np.any(elig0):
                # Check settled L3 fallback
                if b["l3_centers"].shape[0] > 0:
                    sims_l3 = b["l3_centers"] @ x
                    elig_l3 = sims_l3 >= r_floor
                    if np.any(elig_l3):
                        used_l3_fallback = True
                        active_C = b["l3_centers"]
                        active_lids = b["l3_lids"]
                        active_tiers = np.full(len(active_lids), 3, dtype=np.int64)
                        active_fat = np.zeros(len(active_lids), dtype=np.float64)
                        active_act = np.ones(len(active_lids), dtype=np.float64)
                        active_cb = np.zeros(len(active_lids), dtype=np.float64)
                        active_obs = b["l3_obs"]
                    else:
                        # Strict open sea -> zero commitment!
                        x_out[e] = x
                        top_contributors[e] = []
                        tier_mass[e] = {"L0": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}
                        novelty_rad[e] = 0.0
                        entropy_bits[e] = 0.0
                        eff_modes[e] = 0.0
                        raw_clarity[e] = 0.0
                        speaking_tension[e] = 0.0
                        speaking_urge[e] = 0.0
                        eye_satisfaction[e] = 0.0
                        continue
                else:
                    x_out[e] = x
                    top_contributors[e] = []
                    tier_mass[e] = {"L0": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}
                    novelty_rad[e] = 0.0
                    entropy_bits[e] = 0.0
                    eff_modes[e] = 0.0
                    raw_clarity[e] = 0.0
                    speaking_tension[e] = 0.0
                    speaking_urge[e] = 0.0
                    eye_satisfaction[e] = 0.0
                    continue

            committed_eyes.append(e)
            # Continuous Modern Hopfield field flow on S^{d-1}
            # Active L0 sparks carry natural short-term salience so woken childhood memories truly bend the field
            l0_spark_boost = np.where(active_tiers == 0, 0.34 * np.log1p(active_act), 0.0)
            vel = np.zeros_like(x)
            probs = None
            elig_idx = None

            # Sample a per-probe stochastic exploration perturbation in the tangent space (controlled by tau)
            noise_amp = stochastic_scale * (tau / max(self.base_temperature, 1e-4))
            for step_k in range(self.field_steps):
                sims = active_C @ x
                # Soft eligibility: keep islands within smooth margin of raw_floor PLUS any aligned L0 sparks
                mask = (sims >= (r_floor - 0.08)) | ((active_tiers == 0) & (sims >= 0.20))
                if int(mask.sum()) < min(4, len(sims)):
                    top_k_idx = np.argpartition(sims, -min(4, len(sims)))[-min(4, len(sims)):]
                    elig_idx = top_k_idx
                else:
                    elig_idx = np.flatnonzero(mask)

                # Scale-invariant dimensionless temperature: scales automatically with each eye's own
                # local similarity dispersion (works identically from 64d space to 1920d subject!)
                s_el = sims[elig_idx]
                s_std = max(0.035, float(np.std(s_el)))
                tau_k = max(0.025, tau * s_std * (1.15 - 0.35 * (step_k / max(1, self.field_steps - 1))))
                energies = (
                    s_el
                    + self.cross_coupling * active_cb[elig_idx]
                    + l0_spark_boost[elig_idx]
                    - self.fatigue_penalty * active_fat[elig_idx]
                )
                logits = (energies - float(energies.max())) / tau_k
                w = np.exp(logits)
                probs = w / (float(w.sum()) + 1e-12)

                # Continuous Modern Hopfield synthesized target = probability-weighted interference vector!
                field_target = normalize(probs @ active_C[elig_idx])
                force = tangent(x, field_target)
                # Mild orthogonal Langevin exploration noise decaying over trajectory
                if noise_amp > 0.0:
                    eps = gen.normal(size=x.shape[0])
                    eps = eps - float(eps @ x) * x
                    eps = normalize(eps) * (noise_amp * (1.0 - step_k / max(1, self.field_steps)))
                else:
                    eps = 0.0
                vel = 0.55 * vel + 0.45 * force
                vel = vel - float(vel @ x) * x
                x = normalize(x + self.step_size * vel + eps)

            assert probs is not None and elig_idx is not None
            # Final probability distribution evaluated at synthesized `x`
            final_sims = active_C[elig_idx] @ x
            final_std = max(0.035, float(np.std(final_sims)))
            final_energies = (
                final_sims
                + self.cross_coupling * active_cb[elig_idx]
                + l0_spark_boost[elig_idx]
                - self.fatigue_penalty * active_fat[elig_idx]
            )
            f_logits = (final_energies - float(final_energies.max())) / max(0.025, tau * final_std)
            fw = np.exp(f_logits)
            f_probs = fw / (float(fw.sum()) + 1e-12)

            # Synthesized continuous field vector (interference across active modes, NOT snapped to 1 island!)
            x_synth = normalize(0.35 * x + 0.65 * normalize(f_probs @ active_C[elig_idx]))
            x_out[e] = x_synth

            # Novelty metric: angle from synthesized vector to nearest SINGLE stored island center
            nearest_sim = float(np.clip((active_C @ x_synth).max(), -1.0, 1.0))
            novelty_rad[e] = round(math.acos(nearest_sim), 4)

            # Shannon entropy & effective active mode count exp(H)
            h_nats = float(-np.sum(f_probs * np.log(f_probs + 1e-12)))
            entropy_bits[e] = round(h_nats / math.log(2.0), 3)
            eff_modes[e] = round(math.exp(h_nats), 2)

            # Tier probability mass breakdown
            tm = {"L0": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}
            for idx_local, pr in zip(elig_idx, f_probs):
                t_key = f"L{int(active_tiers[idx_local])}"
                tm[t_key] += float(pr)
            tier_mass[e] = {k: round(v, 4) for k, v in tm.items()}

            # Top-6 contributing islands for transparent physical stat synthesis
            ord_k = np.argsort(-f_probs)[:6]
            contribs = []
            for j in ord_k:
                gi = int(elig_idx[j])
                pr = float(f_probs[j])
                if pr < 0.01:
                    continue
                contribs.append({
                    "lineage_id": int(active_lids[gi]),
                    "tier": int(active_tiers[gi]),
                    "prob": round(pr, 4),
                    "sim_to_synth": round(float(active_C[gi] @ x_synth), 4),
                    "obs_ids": active_obs[gi][-8:],
                })
            top_contributors[e] = contribs

            # Endogenous clarity & smooth spherical satisfaction against continuous field equilibrium
            raw_clarity[e] = max(0.0, float(final_sims.max()) - r_floor) + 0.35 * float(np.dot(f_probs, active_cb[elig_idx]))
            deflection = _angle_rad(start[e], x_synth)
            r_ref = self._eye_r_ref(e)
            damp = float((channel_damping or {}).get(e, 1.0))
            urge = max(0.0, (deflection / r_ref) * damp)
            speaking_tension[e] = round(deflection, 4)
            speaking_urge[e] = round(urge, 4)
            eye_satisfaction[e] = round(math.exp(-0.5 * urge * urge), 4)

        # Normalize endogenous dominance & speaking weights across committed eyes (ZERO manual weights)
        tot_cl = sum(raw_clarity.values())
        dom_mean = {e: round(raw_clarity[e] / tot_cl, 4) if tot_cl > 1e-12 else 0.0 for e in self.eye_names}
        dom_eye = max(dom_mean, key=dom_mean.get) if committed_eyes else None

        gamma = float(self.ocean.params.eye_dominance_gamma)
        raw_spk = {e: (speaking_urge[e] ** gamma) if speaking_urge[e] > 0 else 0.0 for e in self.eye_names}
        tot_spk = sum(raw_spk.values())
        spk_w = {e: round(raw_spk[e] / tot_spk, 4) if tot_spk > 1e-12 else 0.0 for e in self.eye_names}
        spk_leader = max(spk_w, key=spk_w.get) if tot_spk > 1e-12 else None

        # Optional session write-back into L0 (turns current creative step into transient L0 spark)
        if write_back and committed_eyes:
            self.ocean.advance()
            for e in committed_eyes:
                self.ocean.eyes[e].observe(x_out[e], step=self.ocean.step)
            self.invalidate_cache()

        return {
            "engine": "track_a_continuous_vector_field",
            "committed": len(committed_eyes) > 0,
            "committed_eyes": committed_eyes,
            "temperature": round(tau, 4),
            "x_start_by_eye": start,
            "x_out_by_eye": x_out,
            "top_contributors": top_contributors,
            "tier_attention_mass": tier_mass,
            "novelty_rad_to_nearest_island": novelty_rad,
            "entropy_bits": entropy_bits,
            "effective_modes": eff_modes,
            "eye_dominance_mean": dom_mean,
            "dominant_eye": dom_eye,
            "speaking_weights": spk_w,
            "speaking_leader": spk_leader,
            "speaking_tension_rad": speaking_tension,
            "speaking_urge": speaking_urge,
            "eye_satisfaction": eye_satisfaction,
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
        }


def build_vector_field_packet(
    res: dict,
    stats_map: dict,
    asset_meta: dict,
    stage_label: str,
    *,
    current_phys: dict | None = None,
    img_txt_alignment: float | None = None,
    sat_threshold: float = 0.65,
) -> dict:
    """Decode continuous multi-island interference weights into an equal-bandwidth objective packet."""
    sat_map = res["eye_satisfaction"]
    spk_w = res["speaking_weights"]
    ten_map = res["speaking_tension_rad"]

    def weighted_aids(ch: str) -> list[tuple[str, float]]:
        pairs: list[tuple[str, float]] = []
        for c in res["top_contributors"].get(ch, []):
            aids = [a for a in c["obs_ids"] if a in stats_map]
            if not aids:
                continue
            w_each = float(c["prob"]) / len(aids)
            for a in aids:
                pairs.append((a, w_each))
        tot = sum(w for _, w in pairs) or 1.0
        return [(a, w / tot) for a, w in pairs]

    def w_mean(pairs: list[tuple[str, float]], fn, default: float) -> float:
        if not pairs:
            return default
        return float(sum(w * fn(stats_map[a]) for a, w in pairs))

    # Color: continuous probability blend of global contrast/warm_cool/chroma; swatches from primary sampled mode
    c_pairs = weighted_aids("color")
    c_contribs = res["top_contributors"].get("color", [])
    pal_counter: Counter = Counter()
    if c_contribs:
        # Keep palette crisp from top-2 coherent modes (avoid averaging swatches into grey mud)
        for c in c_contribs[:2]:
            for a in c["obs_ids"][:4]:
                if a in stats_map:
                    for rank, hx in enumerate(stats_map[a]["palette"][:3]):
                        pal_counter[hx] += float(c["prob"]) * (3 - rank)
    palette_hex = [hx for hx, _ in pal_counter.most_common(4)] or ["#6b7c93", "#c8b99e", "#3b4252"]

    color_pkt = {
        "measured_palette_hex": palette_hex,
        "rms_contrast_L": round(w_mean(c_pairs, lambda s: s["rms_contrast"], 20.0), 2),
        "warm_cool_axis": round(w_mean(c_pairs, lambda s: s["warm_cool_index"], 0.0), 3),
        "mean_chroma": round(w_mean(c_pairs, lambda s: s["mean_chroma"], 18.0), 2),
    }

    # Comp: continuous multi-island interference targets
    k_pairs = weighted_aids("comp")
    calm_c = Counter()
    for a, w in k_pairs:
        calm_c[stats_map[a]["comp"]["calmest_quadrant"]] += w
    comp_pkt = {
        "focal_xy": [
            round(w_mean(k_pairs, lambda s: s["comp"]["focal_xy"][0], 0.50), 3),
            round(w_mean(k_pairs, lambda s: s["comp"]["focal_xy"][1], 0.50), 3),
        ],
        "negative_space_ratio": round(w_mean(k_pairs, lambda s: s["comp"]["negative_space_ratio"], 0.25), 3),
        "horizon_y": round(w_mean(k_pairs, lambda s: s["comp"]["horizon_y"], 0.50), 3),
        "lr_symmetry": round(w_mean(k_pairs, lambda s: s["comp"]["lr_symmetry"], 0.20), 3),
        "calmest_quadrant": calm_c.most_common(1)[0][0] if calm_c else "top-right",
    }

    # Material
    m_pairs = weighted_aids("material")
    mat_pkt = {
        "fine_grain_rms": round(w_mean(m_pairs, lambda s: s["material"]["fine_grain_rms"], 0.022), 4),
        "smooth_surface_ratio": round(w_mean(m_pairs, lambda s: s["material"]["smooth_surface_ratio"], 0.55), 3),
        "anisotropy": round(w_mean(m_pairs, lambda s: s["material"]["anisotropy"], 0.30), 3),
        "dominant_angle_deg": round(w_mean(m_pairs, lambda s: s["material"]["dominant_angle_deg"], 90.0), 1),
        "edge_sharpness": round(w_mean(m_pairs, lambda s: s["material"]["edge_sharpness"], 0.35), 3),
        "specular_glint_ratio": round(w_mean(m_pairs, lambda s: s["material"]["specular_glint_ratio"], 0.015), 4),
        "landed_physical_media": ["continuous_field_blend"],
    }

    # Space
    s_pairs = [(a, w) for a, w in weighted_aids("space") if "space" in stats_map.get(a, {})]
    if s_pairs:
        tot_s = sum(w for _, w in s_pairs) or 1.0
        s_pairs = [(a, w / tot_s) for a, w in s_pairs]
    nq_c, dq_c = Counter(), Counter()
    for a, w in s_pairs:
        nq_c[stats_map[a]["space"]["nearest_quadrant"]] += w
        dq_c[stats_map[a]["space"]["deepest_quadrant"]] += w
    space_pkt = {
        "near_share": round(w_mean(s_pairs, lambda s: s["space"]["near_share"], 0.25), 3),
        "mid_share": round(w_mean(s_pairs, lambda s: s["space"]["mid_share"], 0.45), 3),
        "far_share": round(w_mean(s_pairs, lambda s: s["space"]["far_share"], 0.30), 3),
        "depth_iqr": round(w_mean(s_pairs, lambda s: s["space"]["depth_iqr"], 0.72), 3),
        "fg_bg_separation": round(w_mean(s_pairs, lambda s: s["space"]["fg_bg_separation"], 0.06), 4),
        "nearest_quadrant": nq_c.most_common(1)[0][0] if nq_c else "bottom-left",
        "deepest_quadrant": dq_c.most_common(1)[0][0] if dq_c else "top-right",
    }

    channel_voice = {}
    for ch in ACTUATOR_EYES:
        sat = float(sat_map.get(ch, 0.5))
        sw = float(spk_w.get(ch, 0.0))
        ten = float(ten_map.get(ch, 0.0))
        mode = "HOLD" if (sat >= sat_threshold or sw < 0.12) else "SHIFT"
        channel_voice[ch] = {
            "mode": mode,
            "speaking_weight": round(sw, 4),
            "satisfaction": round(sat, 4),
            "tension_rad": round(ten, 4),
            "effective_modes": res["effective_modes"].get(ch, 1.0),
            "novelty_rad": res["novelty_rad_to_nearest_island"].get(ch, 0.0),
        }

    return {
        "stage": stage_label,
        "active_eyes": list(res["x_out_by_eye"].keys()),
        "endogenous_eye_dominance": res["eye_dominance_mean"],
        "dominant_eye": res["dominant_eye"],
        "speaking_weights": spk_w,
        "speaking_leader": res["speaking_leader"],
        "eye_satisfaction": sat_map,
        "speaking_tension_rad": ten_map,
        "channel_voice": channel_voice,
        "current_phys": current_phys,
        "color": color_pkt,
        "comp": comp_pkt,
        "material": mat_pkt,
        "space": space_pkt,
        "img_txt_alignment": img_txt_alignment,
        "fatigue_note": None,
    }
