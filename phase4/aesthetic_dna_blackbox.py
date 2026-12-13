r"""VisualOcean V3.1 — Sealed Aesthetic DNA Double-Helix Black Box.

Design Constitution (Strictly Honored):
1. ZERO A-vs-B routing algorithm, ZERO probabilistic selector, ZERO A-first / B-first ordering.
   Strand A (Continuous Geometric Memory Field) and Strand B (Cross-Eye Memory Transformer)
   co-evolve simultaneously inside a symmetric continuous-time coupled ODE on the 6-eye hypersphere:
       dx_A/dt = Proj_{T_{x_A}}( F_A(x_A; M) + c * (x_B - x_A) )
       dx_B/dt = Proj_{T_{x_B}}( F_B(x_B; theta, M) + c * (x_A - x_B) )
2. Task-Driven First Thought (t = 0):
   Before a single pixel is drawn, the raw task command strikes both strands simultaneously
   through `semantic_eye`. Whichever strand & eye resonates sharper with the task naturally
   breaks symmetry and leads the initial helix motion — zero scheduler, zero coin flip.
3. Unobserved Sealed Black Box:
   Zero internal logging, zero mid-helix metrics, zero veto/clamping/mode-locking rules,
   zero telemetry leaked across the boundary. Only two outer-skin operations exist:
     - `conceive(task_vec)`  -> pure objective physical cues at t=0
     - `reflect(vecs_6, current_phys, task_vec)` -> `(settled: bool, cues: str)`
4. Phase-1 / Phase-2 frozen files are NEVER modified.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
for p in (ROOT_DIR, PHASE4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from five_eye_ocean_v5 import EYE_NAMES_V6, EYE_NAMES_V7, EqualizedFiveOcean
from track_a_vector_field import ACTUATOR_EYES, normalize
from track_b_memory_transformer import (
    ACTUATOR_EYES_V7,
    CrossEyeMemoryTransformer,
    extract_ocean_memory_bank,
    memory_bank_to_tensors,
)


def _proj_tangent(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Orthogonal projection of vector `v` onto the tangent plane T_x S^{d-1}."""
    return v - float(np.dot(x, v)) * x


class AestheticDNABlackBox:
    """Opaque, unobserved double-helix coupling Strand A (Ocean Field) and Strand B (Memory Transformer).

    Notice: Strand A's ocean and Strand B's neural weights may originate from the SAME biography
    OR from TWO DIFFERENT biographies (cross-lineage Aesthetic DNA hybridization).
    """

    def __init__(
        self,
        ocean_a: EqualizedFiveOcean,
        model_b: CrossEyeMemoryTransformer,
        stats_map: dict,
        *,
        entropy_stats_map: dict | None = None,
        frame_lookup: dict[str, int] | None = None,
        apply_rest_steps: int = 0,
        helix_steps: int = 10,
        dt: float = 0.22,
        coupling_c: float = 0.85,
        device: str = "cpu",
    ) -> None:
        self._ocean = ocean_a.clone()
        if apply_rest_steps > 0:
            self._ocean.advance(int(self._ocean.step) + int(apply_rest_steps))
        self._device = torch.device(device)
        self._model = model_b.to(self._device).eval()
        self._eye_names: tuple[str, ...] = tuple(self._model.eye_names)
        self._act_eyes: tuple[str, ...] = tuple(self._model.actuator_eyes)
        self._stats_map = stats_map
        self._entropy_stats_map = entropy_stats_map or {}
        self._frame_lookup = frame_lookup
        self._helix_steps = int(max(2, helix_steps))
        self._dt = float(dt)
        self._coupling_c = float(coupling_c)

        self._banks: dict[str, dict] = {}
        self._mem_tensors: dict[str, torch.Tensor] = {}
        self._decoder_banks: dict[str, tuple[np.ndarray, list[list[str]]]] = {}
        self._refresh_sealed_memory()

    # ------------------------------------------------------------------
    # Internal sealed memory indexing (never exposed outside the box)
    # ------------------------------------------------------------------
    def _refresh_sealed_memory(self) -> None:
        self._banks.clear()
        self._decoder_banks.clear()
        for eye in self._eye_names:
            oc = self._ocean.eyes[eye]
            p = oc.params
            lids, centers, acts, obs_lists = [], [], [], []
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
                    if isl.contact_count < p.mass_thresholds[L] and not (L == 0 and float(isl.heat) >= 1.0):
                        continue
                    seen.add(lid)
                    lids.append(int(lid))
                    centers.append(np.asarray(isl.center, dtype=np.float64))
                    acts.append(act)
                    obs_lists.append(list(isl.obs_ids))

            C = np.ascontiguousarray(np.stack(centers), dtype=np.float64) if centers else np.empty((0, oc.d), dtype=np.float64)
            v2s: dict[int, list[tuple[int, float]]] = {}
            s2v: dict[int, list[tuple[int, float]]] = {}
            for (vid, sid), w in self._ocean.cross_edges.get(eye, {}).items():
                if w > 1e-5:
                    v2s.setdefault(int(vid), []).append((int(sid), float(w)))
                    s2v.setdefault(int(sid), []).append((int(vid), float(w)))

            self._banks[eye] = {
                "lids": np.asarray(lids, dtype=np.int64),
                "lid_to_idx": {int(v): i for i, v in enumerate(lids)},
                "centers": C,
                "acts": np.asarray(acts, dtype=np.float64),
                "obs_lists": obs_lists,
                "raw_floor": float(oc.raw_floor),
                "v2s": v2s,
                "s2v": s2v,
            }

            # Decoder bank (L0-L3 centers strictly for translating final outer-skin vector into physical stats)
            d_centers, d_obs = [], []
            d_seen: set[int] = set()
            for L in (0, 1, 2, 3):
                for lid, isl in oc.layers[L].items():
                    if lid in d_seen or not isl.points:
                        continue
                    d_seen.add(lid)
                    d_centers.append(np.asarray(isl.center, dtype=np.float64))
                    d_obs.append(list(isl.obs_ids[-8:]))
            Cd = np.ascontiguousarray(np.stack(d_centers), dtype=np.float64) if d_centers else np.empty((0, oc.d), dtype=np.float64)
            self._decoder_banks[eye] = (Cd, d_obs)

        mem_bank = extract_ocean_memory_bank(self._ocean, frame_lookup=self._frame_lookup)
        self._mem_tensors = memory_bank_to_tensors(mem_bank, self._device)

    def _semantic_context(self, x_state: dict[str, np.ndarray]) -> dict[int, float]:
        sem_scores: dict[int, float] = {}
        for anchor in ("semantic_eye", "subject"):
            vec = x_state.get(anchor)
            if vec is None or float(np.linalg.norm(vec)) < 1e-8:
                continue
            b = self._banks[anchor]
            C = b["centers"]
            if C.shape[0] == 0:
                continue
            u = normalize(vec)
            sims = C @ u
            mask = sims >= b["raw_floor"]
            if not np.any(mask):
                # Soft fallback for pure text-only task vectors on cross-modal sphere
                top_k = np.argsort(-sims)[:6]
                elig_idx = top_k
            else:
                elig_idx = np.flatnonzero(mask)
            es = sims[elig_idx]
            scale = max(0.04, float(np.std(es)))
            w = np.exp((es - es.max()) / scale)
            w /= float(w.sum()) + 1e-12
            v2s = b["v2s"]
            for idx_i, prob in zip(elig_idx, w):
                if prob < 1e-3:
                    continue
                vid = int(b["lids"][idx_i])
                for sid, bw in v2s.get(vid, ()):
                    sem_scores[sid] = sem_scores.get(sid, 0.0) + float(prob) * bw
        tot = sum(sem_scores.values())
        if tot > 1e-12:
            sem_scores = {k: v / tot for k, v in sem_scores.items()}
        return sem_scores

    def _strand_a_force(self, x_a: dict[str, np.ndarray], sem_ctx: dict[int, float]) -> dict[str, np.ndarray]:
        """Continuous Modern Hopfield spherical gradient on Strand A (no single-island snapping)."""
        forces: dict[str, np.ndarray] = {}
        for e in self._act_eyes:
            b = self._banks[e]
            C = b["centers"]
            x = x_a[e]
            if C.shape[0] == 0:
                forces[e] = np.zeros_like(x)
                continue
            sims = C @ x
            bridge = np.zeros_like(sims)
            if sem_ctx:
                l2i = b["lid_to_idx"]
                s2v = b["s2v"]
                for sid, sw in sem_ctx.items():
                    for vid, bw in s2v.get(sid, ()):
                        j = l2i.get(vid)
                        if j is not None:
                            bridge[j] += sw * bw
            bmax = float(bridge.max())
            if bmax > 1e-12:
                bridge = 0.25 * (bridge / bmax)
            eff = sims + bridge
            scale = max(0.05, float(np.std(eff)))
            logits = (eff - eff.max()) / scale
            w = np.exp(logits) * np.maximum(b["acts"], 1e-4)
            w /= float(w.sum()) + 1e-12
            mean_pull = w @ C
            forces[e] = _proj_tangent(x, mean_pull)
        return forces

    @torch.inference_mode()
    def _strand_b_force(self, x_b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Exact batched pseudo-likelihood spherical score across all 4 actuator eyes simultaneously.

        In ONE batched forward pass (B=4), row i masks ONLY actuator eye i while observing
        the other 5 eyes at `x_b`, yielding the exact smooth multimodal gradient:
            grad_{S} log sum_k pi_k exp(kappa_k * mu_k^T x) = Proj_{T_x}( sum_k r_k * mu_k )
        Zero eye ordering, zero mode-sampling randomness, zero dead-midpoint averaging.
        """
        B = len(self._act_eyes)
        vecs_t = {
            e: torch.tensor(x_b[e], dtype=torch.float32, device=self._device).unsqueeze(0).expand(B, -1)
            for e in self._eye_names
        }
        masks_t = {}
        for idx, e in enumerate(self._act_eyes):
            m = torch.zeros(B, dtype=torch.bool, device=self._device)
            m[idx] = True
            masks_t[e] = m

        out = self._model(vecs_t, masks_t, self._mem_tensors, return_attn=False)
        preds = out["preds"]

        forces: dict[str, np.ndarray] = {}
        for idx, e in enumerate(self._act_eyes):
            p_e = preds[e]
            log_pi = F.log_softmax(p_e["pi_logits"][idx], dim=-1).cpu().numpy().astype(np.float64)  # (K,)
            mus = p_e["mu"][idx].cpu().numpy().astype(np.float64)  # (K, d)
            kappas = p_e["kappa"][idx].cpu().numpy().astype(np.float64)  # (K,)
            x = x_b[e]
            # Smooth analytical posterior responsibilities over the K=4 modes at current position x
            dots = np.clip(mus @ x, -1.0, 1.0)
            # Temper kappa mildly to match unit-sphere tangent magnitude cleanly without numerical overflow
            eff_k = np.clip(np.sqrt(np.maximum(kappas, 1.0)), 1.0, 12.0)
            resp_logits = log_pi + eff_k * dots
            resp_logits -= float(resp_logits.max())
            resp = np.exp(resp_logits)
            resp /= float(resp.sum()) + 1e-12
            target_dir = resp @ mus
            forces[e] = _proj_tangent(x, target_dir)
        return forces

    @torch.inference_mode()
    def _seed_from_task(self, task_vec: np.ndarray) -> dict[str, np.ndarray]:
        """Symmetrically ignite t=0 state directly from the task command (ZERO A/B choice or ordering).

        Both Strand A (cross-bridge memory resonance) and Strand B (cross-eye neural prior)
        are struck simultaneously by `task_vec`; whichever strand resonates stronger physically
        dominates the initial vector sum.
        """
        t_u = normalize(np.asarray(task_vec, dtype=np.float64))
        x_init: dict[str, np.ndarray] = {"semantic_eye": t_u}

        # Subject seed via Strand A semantic bridge (or unit fallback if unbridged)
        sem_ctx = self._semantic_context({"semantic_eye": t_u})
        b_sub = self._banks["subject"]
        if sem_ctx and b_sub["centers"].shape[0] > 0:
            w_s = np.zeros(b_sub["centers"].shape[0], dtype=np.float64)
            l2i = b_sub["lid_to_idx"]
            for sid, sw in sem_ctx.items():
                for vid, bw in b_sub["s2v"].get(sid, ()):
                    j = l2i.get(vid)
                    if j is not None:
                        w_s[j] += sw * bw
            if float(w_s.sum()) > 1e-12:
                x_init["subject"] = normalize(w_s @ b_sub["centers"])
            else:
                x_init["subject"] = normalize(b_sub["acts"] @ b_sub["centers"])
        else:
            x_init["subject"] = normalize(np.ones(self._ocean.eyes["subject"].d, dtype=np.float64))

        # Strand B simultaneous raw resonance (all actuator eyes masked, conditioned purely on task!)
        vecs_t = {
            e: torch.tensor(
                x_init[e] if e in x_init else np.zeros(self._ocean.eyes[e].d, dtype=np.float64),
                dtype=torch.float32,
                device=self._device,
            ).unsqueeze(0)
            for e in self._eye_names
        }
        masks_t = {e: torch.tensor([True], dtype=torch.bool, device=self._device) for e in self._act_eyes}
        preds_b0 = self._model(vecs_t, masks_t, self._mem_tensors, return_attn=False)["preds"]

        # Exact symmetric vector addition of Strand A's bridge resonance & Strand B's neural resonance
        for e in self._act_eyes:
            b = self._banks[e]
            C = b["centers"]
            # Strand A impulse: dimensionless strength in [0, 1] * unit direction
            imp_a = np.zeros(self._ocean.eyes[e].d, dtype=np.float64)
            if sem_ctx and C.shape[0] > 0:
                w_e = np.zeros(C.shape[0], dtype=np.float64)
                l2i = b["lid_to_idx"]
                for sid, sw in sem_ctx.items():
                    for vid, bw in b["s2v"].get(sid, ()):
                        j = l2i.get(vid)
                        if j is not None:
                            w_e[j] += sw * bw * max(float(b["acts"][j]), 1e-4)
                w_sum = float(w_e.sum())
                if w_sum > 1e-12:
                    p_a = w_e / w_sum
                    h_a = float(-np.sum(p_a * np.log(p_a + 1e-12)))
                    sharp_a = max(0.05, 1.0 - h_a / max(math.log(len(p_a)), 1e-6))
                    imp_a = sharp_a * normalize(p_a @ C)

            # Strand B impulse: dimensionless sharpness (1 - H/logK) in [0, 1] * dominant mode direction
            p_b = preds_b0[e]
            pi = F.softmax(p_b["pi_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
            mus = p_b["mu"][0].cpu().numpy().astype(np.float64)
            h_b = float(-np.sum(pi * np.log(pi + 1e-12)))
            sharp_b = max(0.05, 1.0 - h_b / math.log(len(pi)))
            k_dom = int(np.argmax(pi))
            imp_b = sharp_b * normalize(mus[k_dom])

            x_init[e] = normalize(imp_a + imp_b)

        return x_init

    def _run_sealed_helix(self, x0: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run the completely unobserved, permutation-symmetric coupled A<->B continuous ODE."""
        x_a = {e: normalize(np.asarray(v, dtype=np.float64)) for e, v in x0.items()}
        x_b = {e: normalize(np.asarray(v, dtype=np.float64)) for e, v in x0.items()}

        dt = self._dt
        c = self._coupling_c

        for _ in range(self._helix_steps):
            # Stage 1 (simultaneous evaluation at current (x_a, x_b))
            sem_1 = self._semantic_context(x_a)
            fa_1 = self._strand_a_force(x_a, sem_1)
            fb_1 = self._strand_b_force(x_b)

            xm_a = dict(x_a)
            xm_b = dict(x_b)
            for e in self._act_eyes:
                va_1 = fa_1[e] + c * _proj_tangent(x_a[e], x_b[e])
                vb_1 = fb_1[e] + c * _proj_tangent(x_b[e], x_a[e])
                xm_a[e] = normalize(x_a[e] + 0.5 * dt * va_1)
                xm_b[e] = normalize(x_b[e] + 0.5 * dt * vb_1)

            # Stage 2 (symmetric RK2 midpoint step — zero A-before-B bias!)
            sem_2 = self._semantic_context(xm_a)
            fa_2 = self._strand_a_force(xm_a, sem_2)
            fb_2 = self._strand_b_force(xm_b)

            for e in self._act_eyes:
                va_2 = fa_2[e] + c * _proj_tangent(xm_a[e], xm_b[e])
                vb_2 = fb_2[e] + c * _proj_tangent(xm_b[e], xm_a[e])
                x_a[e] = normalize(x_a[e] + dt * va_2)
                x_b[e] = normalize(x_b[e] + dt * vb_2)

        # Symmetric outer-skin closure
        x_star = {e: normalize(x_a[e] + x_b[e]) for e in self._eye_names}
        return x_star

    def _decode_outer_skin(self, x_star: dict[str, np.ndarray], current_phys: dict | None = None) -> str:
        """Translate ONLY the settled outer-skin vector into plain physical visual coordinates.

        Strictly zero internal helix telemetry, zero A/B info, zero style adjectives, zero scores.
        """

        def top_aids(ch: str) -> list[tuple[str, float]]:
            C_e, obs_e = self._decoder_banks[ch]
            if C_e.shape[0] == 0:
                return []
            sims = C_e @ x_star[ch]
            top_j = np.argsort(-sims)[:4]
            w = np.exp((sims[top_j] - float(sims[top_j].max())) / 0.08)
            w /= float(w.sum()) + 1e-12
            pairs: list[tuple[str, float]] = []
            for u, j in enumerate(top_j):
                aids = [a for a in obs_e[int(j)] if a in self._stats_map]
                if not aids:
                    continue
                we = float(w[u]) / len(aids)
                for a in aids:
                    pairs.append((a, we))
            tot = sum(wt for _, wt in pairs) or 1.0
            return [(a, wt / tot) for a, wt in pairs]

        def w_avg(pairs: list[tuple[str, float]], fn, default: float) -> float:
            if not pairs:
                return default
            return float(sum(wt * fn(self._stats_map[a]) for a, wt in pairs))

        # Palette & color coordinates
        c_pairs = top_aids("color")
        pal_c: Counter = Counter()
        for a, wt in c_pairs[:10]:
            for r, hx in enumerate(self._stats_map[a]["palette"][:3]):
                pal_c[hx] += wt * (3 - r)
        palette = [hx for hx, _ in pal_c.most_common(4)] or ["#6b7c93", "#c8b99e", "#3b4252"]
        wc = w_avg(c_pairs, lambda s: s["warm_cool_index"], 0.0)
        rms_l = w_avg(c_pairs, lambda s: s["rms_contrast"], 20.0)
        chroma = w_avg(c_pairs, lambda s: s["mean_chroma"], 18.0)

        # Composition coordinates
        k_pairs = top_aids("comp")
        fx = w_avg(k_pairs, lambda s: s["comp"]["focal_xy"][0], 0.50)
        fy = w_avg(k_pairs, lambda s: s["comp"]["focal_xy"][1], 0.50)
        neg = w_avg(k_pairs, lambda s: s["comp"]["negative_space_ratio"], 0.30)
        hz = w_avg(k_pairs, lambda s: s["comp"]["horizon_y"], 0.50)
        sym = w_avg(k_pairs, lambda s: s["comp"]["lr_symmetry"], 0.25)
        calm_c = Counter()
        for a, wt in k_pairs:
            calm_c[self._stats_map[a]["comp"]["calmest_quadrant"]] += wt
        calm_q = calm_c.most_common(1)[0][0] if calm_c else "top-right"

        # Surface & material coordinates
        m_pairs = top_aids("material")
        grain = w_avg(m_pairs, lambda s: s["material"]["fine_grain_rms"], 0.020)
        smooth = w_avg(m_pairs, lambda s: s["material"]["smooth_surface_ratio"], 0.55)
        edge = w_avg(m_pairs, lambda s: s["material"]["edge_sharpness"], 0.35)
        glint = w_avg(m_pairs, lambda s: s["material"]["specular_glint_ratio"], 0.015)

        # Spatial depth coordinates
        s_pairs = [(a, wt) for a, wt in top_aids("space") if "space" in self._stats_map.get(a, {})]
        if s_pairs:
            ts = sum(wt for _, wt in s_pairs) or 1.0
            s_pairs = [(a, wt / ts) for a, wt in s_pairs]
        near_s = w_avg(s_pairs, lambda s: s["space"]["near_share"], 0.25)
        mid_s = w_avg(s_pairs, lambda s: s["space"]["mid_share"], 0.45)
        far_s = w_avg(s_pairs, lambda s: s["space"]["far_share"], 0.30)
        iqr = w_avg(s_pairs, lambda s: s["space"]["depth_iqr"], 0.72)
        nq_c, dq_c = Counter(), Counter()
        for a, wt in s_pairs:
            nq_c[self._stats_map[a]["space"]["nearest_quadrant"]] += wt
            dq_c[self._stats_map[a]["space"]["deepest_quadrant"]] += wt
        near_q = nq_c.most_common(1)[0][0] if nq_c else "bottom-left"
        deep_q = dq_c.most_common(1)[0][0] if dq_c else "top-right"

        lines = [
            f"- Color field: palette={palette} | warm_cool={wc:+.2f} | luminance_contrast={rms_l:.1f} | chroma={chroma:.1f}",
            f"- Composition geometry: focal=({fx:.2f}, {fy:.2f}) | negative_space={neg:.0%} | horizon_y={hz:.2f} | lr_symmetry={sym:.2f} | quiet_region={calm_q}",
            f"- Surface texture: fine_grain={grain:.4f} | smooth_ratio={smooth:.0%} | edge_sharpness={edge:.2f} | specular_glint={glint:.4f}",
            f"- Spatial depth: near={near_s:.0%} / mid={mid_s:.0%} / far={far_s:.0%} | depth_spread={iqr:.2f} | nearest={near_q} | deepest={deep_q}",
        ]
        # 7th Eye (Visual Information Entropy / Content Richness) outer-skin coordinates
        if "entropy" in self._eye_names and "entropy" in x_star:
            e_pairs = [(a, wt) for a, wt in top_aids("entropy") if a in self._entropy_stats_map]
            if e_pairs:
                te = sum(wt for _, wt in e_pairs) or 1.0
                e_pairs = [(a, wt / te) for a, wt in e_pairs]
                rich_idx = float(sum(wt * self._entropy_stats_map[a]["richness_index"] for a, wt in e_pairs))
                mid_z = float(sum(wt * self._entropy_stats_map[a]["midscale_zlib"] for a, wt in e_pairs))
                sp_ctr = float(sum(wt * self._entropy_stats_map[a]["spatial_entropy_contrast"] for a, wt in e_pairs))
                r_area = float(sum(wt * self._entropy_stats_map[a]["rich_area_share"] for a, wt in e_pairs))
            else:
                rich_idx, mid_z, sp_ctr, r_area = 0.78, 0.34, 0.42, 0.78
            lines.append(
                f"- Information richness (entropy): richness_index={rich_idx:.2f} | "
                f"midscale_detail_complexity={mid_z:.2f} | focal_vs_calm_contrast={sp_ctr:.2f} | "
                f"active_detail_area={r_area:.0%}"
            )
        if current_phys is not None:
            sp = current_phys.get("space", {})
            en = current_phys.get("entropy", {})
            ent_str = (
                f", richness_index={en['richness_index']:.2f}, detail_area={en['rich_area_share']:.0%}"
                if en
                else ""
            )
            lines.append(
                f"- Current canvas measurement: warm_cool={current_phys['warm_cool_index']:+.2f}, "
                f"negative_space={current_phys['comp']['negative_space_ratio']:.0%}, "
                f"horizon_y={current_phys['comp']['horizon_y']:.2f}, "
                f"grain={current_phys['material']['fine_grain_rms']:.4f}, "
                f"depth_spread={sp.get('depth_iqr', 0.0):.2f}{ent_str}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # ONLY TWO PUBLIC OUTER-SKIN METHODS (Black Box Boundary)
    # ------------------------------------------------------------------
    def conceive(self, task_vec: np.ndarray) -> str:
        """Pre-brushstroke conception (t=0) directly from the user's task command."""
        x0 = self._seed_from_task(task_vec)
        x_star = self._run_sealed_helix(x0)
        return self._decode_outer_skin(x_star, current_phys=None)

    def reflect(
        self,
        canvas_vecs_6: dict[str, np.ndarray],
        current_phys: dict,
        task_vec: np.ndarray,
    ) -> tuple[bool, str]:
        """Post-render black-box reflection + living memory write-back.

        Returns ONLY `(settled, outer_skin_cues)` — zero internal state exposed.
        """
        x_in = {e: normalize(np.asarray(canvas_vecs_6[e], dtype=np.float64)) for e in self._eye_names}
        # Anchor semantic_eye softly with the original task demand so reflection stays true to command
        x_in["semantic_eye"] = normalize(x_in["semantic_eye"] + normalize(np.asarray(task_vec, dtype=np.float64)))
        x_star = self._run_sealed_helix(x_in)

        # Pure boundary settling check (mean angular distance between canvas and settled outer-skin)
        gaps = [
            math.acos(float(np.clip(np.dot(x_in[e], x_star[e]), -1.0, 1.0)))
            for e in self._act_eyes
        ]
        settled = (sum(gaps) / len(gaps)) < 0.52

        # Living self-experience write-back into Strand A ocean + sync Strand B's KV memory bank
        self._ocean.advance()
        for e in self._eye_names:
            self._ocean.eyes[e].observe(x_in[e], step=self._ocean.step)
        self._refresh_sealed_memory()

        return settled, self._decode_outer_skin(x_star, current_phys=current_phys)
