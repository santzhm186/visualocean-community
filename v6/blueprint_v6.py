"""VisualOcean V6.0 — Pillar 4: Zero-Image Sealed 3D Structural Blueprint & Spatial-Valley Reflection.

Strict Sealed-Brain Guarantees:
  1. ZERO raw images, ZERO memory_chips_strip.png, ZERO SQLite lookups at runtime.
  2. `conceive_3d()` emits a pure objective 3D Structural Blueprint:
       - Camera intrinsics & framing (`fov_x_deg, horizon_y_norm, pitch_deg`)
       - Global scene atmosphere (luma, chroma, warm/cool, roughness/emissive balance, palette)
       - Primary Subject absolute 3D pose & bounding volume (`[X, Y, Z]`, `[W, H, D]`)
       - Coherent Entity Inventory sampled from Multimodal Spatial Peaks (NEVER averaged across
         distinct peaks!), carrying 3D coordinates, local parent-attachment links, decoupled
         CIELAB palette, and Marigold PBR `albedo / roughness / metallic / emissive / translucent`.
  3. `reflect_3d()` runs the V6 Front-End on rendered frame(s) and evaluates BOTH:
       - Global 7-eye aesthetic gap (`mean_gap_rad`)
       - Entity-level 3D Spatial-Valley violations (flags any rendered object falling into an
         unseen zero-density valley relative to its Subject or Parent, returning exact 3D delta!).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from v5.contracts import V5_EYE_NAMES, V5_SEMANTIC_ACTUATOR_EYES, bootstrap_alpha10_paths
from v5.dream_ocean import extract_v5_memory_bank

from .bchain_v6 import V6UnifiedMemoryTransformer, extract_v6_entity_bank_tensors
from .contracts_v6 import V6_VERSION
from .ocean_v6 import VisualOceanV6, _unit_f32, derive_luma_p02_p99
from .spatial_field import project_scene_ctx

# Objective physical-optics scene cues (strictly light sources, darkness/time-of-day, backlit optics — zero style words!)
_HDR_POINT_LIGHT_CUES: tuple[str, ...] = (
    "campfire", "bonfire", "fire", "flame", "torch", "lantern", "candle", "neon", "glowing", "glow",
    "forge", "hearth", "fireplace", "spotlight", "streetlamp", "lighthouse", "lava", "bioluminescen",
    "ember", "firefly", "fireflies", "headlight", "lamp", "lightbulb", "braziers",
    "篝火", "火堆", "火焰", "火光", "炉火", "烛光", "灯笼", "霓虹", "灯火", "发光", "路灯",
    "探照灯", "灯塔", "星火", "萤火", "火把", "营火", "壁炉", "熔岩",
)
_HDR_LOW_KEY_CUES: tuple[str, ...] = (
    "night", "midnight", "dusk", "twilight", "sunset", "moonlight", "starry", "stars", "dark",
    "backlit", "rim light", "silhouette", "cave", "dungeon", "underwater", "rainy night", "abyss",
    "eclipse", "shadowy", "nocturnal",
    "夜晚", "深夜", "夜幕", "夜景", "雨夜", "月夜", "黑夜", "黄昏", "暮色", "日落", "夕阳",
    "月光", "星空", "逆光", "剪影", "暗调", "洞穴", "地牢", "深海", "夜空",
)
_HDR_CYCLE_CUES: tuple[str, ...] = ("昼夜", "day/night", "day-night", "day and night", "time of day")


def detect_physical_hdr_cues(task_prompt: str) -> dict[str, Any]:
    """Identify objective physical light-source and low-key dynamic-range cues in a prompt."""
    low = (task_prompt or "").lower()
    pt_hits = [k for k in _HDR_POINT_LIGHT_CUES if k in low]
    lk_hits = [k for k in _HDR_LOW_KEY_CUES if k in low]
    cy_hits = [k for k in _HDR_CYCLE_CUES if k in low]
    return {
        "has_point_light": len(pt_hits) > 0,
        "has_low_key": len(lk_hits) > 0,
        "has_day_night_cycle": len(cy_hits) > 0,
        "cues": (
            [f"point_light:{k}" for k in pt_hits[:3]]
            + [f"low_key:{k}" for k in lk_hits[:3]]
            + [f"cycle:{k}" for k in cy_hits[:2]]
        ),
    }


def build_hdr_scene_profile(
    task_prompt: str,
    emb_stats: dict[str, Any],
    *,
    hdr_mode: str = "auto",
) -> dict[str, Any]:
    """Compute objective HDR/SDR dynamic-range profile from character memory island stats + physical scene optics."""
    mode = str(hdr_mode or "auto").strip().lower()
    if mode not in ("auto", "on", "off"):
        mode = "auto"

    l3 = list(emb_stats.get("luma_p10_p50_p90") or [18.0, 46.0, 76.0])
    l2 = list(emb_stats.get("luma_p02_p99") or derive_luma_p02_p99(l3, float(emb_stats.get("emissive_share", 0.02)), emb_stats.get("chromatic_palette")))
    p02, p99 = float(l2[0]), float(l2[1])
    p10, p50, p90 = float(l3[0]), float(l3[1]), float(l3[2])
    mean_l = float(emb_stats.get("mean_luminance", p50))
    emissive = float(emb_stats.get("emissive_share", 0.02))
    span = round(max(0.0, p99 - p02), 1)

    phys = detect_physical_hdr_cues(task_prompt)
    has_pt = phys["has_point_light"]
    has_lk = phys["has_low_key"]
    has_cy = phys["has_day_night_cycle"]

    # Determine HDR activation strictly from explicit mode OR objective physical/memory dynamic range
    measured_span = p90 - p10
    mem_hdr_hit = (measured_span >= 66.0) or (p50 <= 34.0 and p90 >= 70.0) or (emissive >= 0.38 and p10 <= 14.0)
    phys_hdr_hit = has_pt or has_lk

    if mode == "off":
        active = False
        trigger_reason = "manual_off"
    elif mode == "on":
        active = True
        trigger_reason = "manual_on_dark_point" if (has_pt or has_lk or mean_l < 40.0) else "manual_on_crisp_hdr"
    else:
        if phys_hdr_hit:
            active = True
            tags = []
            if has_pt:
                tags.append("point_light")
            if has_lk:
                tags.append("low_key")
            if has_cy:
                tags.append("day_night")
            trigger_reason = "auto_physical_" + "+".join(tags)
        elif mem_hdr_hit:
            active = True
            trigger_reason = "auto_memory_high_dynamic_span"
        else:
            active = False
            trigger_reason = "auto_sdr_balanced"

    # Compute physically grounded lighting ratios (protecting against pitch-black frames via highlight anchor!)
    if active:
        is_dark_hdr = has_pt or has_lk or (p50 <= 38.0) or (mean_l <= 38.0)
        if is_dark_hdr:
            p02_eff = round(min(p02, 4.5 if (has_pt or has_lk) else 7.5), 1)
            p99_eff = round(max(p99, 92.0 if has_pt else 82.0), 1)
            amb = round(float(np.clip(0.06 + (p02_eff / 100.0) * 0.85, 0.06, 0.14)), 2)
            sun = round(float(np.clip(0.18 + (p50 / 100.0) * 0.32, 0.16, 0.38 if has_pt else 0.56)), 2)
            pt_light = round(float(np.clip(2.4 + (p99_eff - 75.0) / 22.0, 2.2, 3.4)), 2) if (has_pt or emissive >= 0.18) else 0.0
            key_eff = max(sun, pt_light * 0.42)
            ratio = round(float(np.clip(key_eff / max(amb, 0.05), 4.5, 12.0)), 1)
            exposure = round(float(np.clip(1.06 + (0.12 - amb) * 0.8, 1.02, 1.18)), 2)
            shadow_contrast = "deep_hdr"
        else:
            p02_eff = round(min(p02, 9.0), 1)
            p99_eff = round(max(p99, 90.0), 1)
            amb = round(float(np.clip(0.14 + (p10 / 100.0) * 0.18, 0.13, 0.22)), 2)
            sun = round(float(np.clip(1.02 + (p99_eff - 78.0) / 55.0, 0.98, 1.38)), 2)
            pt_light = round(float(np.clip(1.4 + emissive * 2.5, 1.2, 2.6)), 2) if emissive >= 0.22 else 0.0
            ratio = round(float(np.clip(sun / max(amb, 0.08), 5.0, 10.5)), 1)
            exposure = round(float(np.clip(1.04 + (mean_l - 45.0) / 180.0, 0.98, 1.16)), 2)
            shadow_contrast = "crisp_hdr"
        luma_5 = [p02_eff, round(min(p10, p02_eff + 9.0) if is_dark_hdr else p10, 1), round(p50, 1), round(p90, 1), p99_eff]
        dyn_span = round(p99_eff - p02_eff, 1)
    else:
        amb = round(float(np.clip(0.24 + (mean_l - 30.0) / 140.0, 0.20, 0.50)), 2)
        sun = round(float(np.clip(0.58 + (mean_l - 35.0) / 100.0, 0.48, 1.08)), 2)
        pt_light = 0.0
        ratio = round(float(np.clip(sun / max(amb, 0.10), 1.6, 4.2)), 1)
        exposure = round(float(np.clip(0.78 + (mean_l - 35.0) / 70.0, 0.74, 1.14)), 2)
        shadow_contrast = "balanced_sdr"
        luma_5 = [round(p02, 1), round(p10, 1), round(p50, 1), round(p90, 1), round(p99, 1)]
        dyn_span = span

    return {
        "mode": mode,
        "active": bool(active),
        "trigger_reason": trigger_reason,
        "physical_cues": phys["cues"],
        "luma_p02_p10_p50_p90_p99": luma_5,
        "dynamic_span": dyn_span,
        "key_fill_ratio": ratio,
        "recommended_ambient": amb,
        "recommended_key_sun": sun,
        "recommended_point_light": pt_light,
        "shadow_contrast": shadow_contrast,
        "tone_mapping_exposure": exposure,
    }

bootstrap_alpha10_paths()
from track_b_memory_transformer import memory_bank_to_tensors


class V6SealedEngine:
    """Zero-Image, Zero-SQLite V6 Character Runtime (`conceive_3d` + `reflect_3d`)."""

    def __init__(
        self,
        ocean_v6: VisualOceanV6,
        model_v6: V6UnifiedMemoryTransformer,
        *,
        device: str = "cpu",
    ) -> None:
        self.ocean = ocean_v6
        self.model = model_v6.eval()
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.model.to(self.device)
        self._refresh_banks()

    def _refresh_banks(self) -> None:
        bank = extract_v5_memory_bank(
            self.ocean.scene_ocean.ocean,
            frame_lookup=self.ocean.frame_lookup,
            include_l3_ballast=True,
            num_frame_channels=6,
        )
        self._mem_tensors = memory_bank_to_tensors(bank, self.device)
        self._ent_bank_t, self._ent_bank_pids = extract_v6_entity_bank_tensors(
            self.ocean.entity_ocean, self.device, max_prototypes=512, min_mass=0.6
        )
        with torch.inference_mode():
            self._ent_embs = (
                self.model.encode_entity_bank(self._ent_bank_t)
                if len(self._ent_bank_pids) > 0
                else torch.zeros((0, 384), device=self.device)
            )
        self._pid_to_bidx = {pid: i for i, pid in enumerate(self._ent_bank_pids)}

        # Precompute Level-1 decoder island matrices for zero-SQLite embedded stats lookup
        self._l1_centers: dict[str, tuple[np.ndarray, list[int]]] = {}
        for eye in ("color", "space", "semantic_eye"):
            oc = self.ocean.scene_ocean.ocean.eyes[eye]
            cs, lids = [], []
            seen: set[int] = set()
            for L in (0, 1, 2, 3):
                for lid, isl in oc.layers[L].items():
                    if lid in seen or not isl.points:
                        continue
                    if (eye, int(lid)) not in self.ocean.island_stats:
                        continue
                    seen.add(lid)
                    cs.append(np.asarray(isl.center, dtype=np.float32))
                    lids.append(int(lid))
            mat = np.stack(cs, axis=0) if cs else np.zeros((0, oc.d), dtype=np.float32)
            self._l1_centers[eye] = (mat, lids)

    def _aggregate_embedded_scene_stats(
        self,
        x_star: dict[str, np.ndarray],
        *,
        hdr_mode: str = "auto",
        physical_hdr_cues: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Decode global optical + 3D camera target via Scene-Aware Peak Sampling (anti-averaging, ZERO SQLite!)."""
        mode = str(hdr_mode or "auto").strip().lower()
        phys = physical_hdr_cues or {}
        want_dark_peak = (mode != "off") and (
            bool(phys.get("has_point_light")) or bool(phys.get("has_low_key"))
        )
        want_hdr_peak = (mode == "on") or want_dark_peak

        # Primary semantic peak anchoring (0.56) prevents daytime color/space islands from washing out task mood!
        eye_schedule = (
            ("semantic_eye", 0.56, 2, 0.045),
            ("color", 0.27, 3, 0.055),
            ("space", 0.17, 3, 0.060),
        )
        weighted_stats: list[tuple[dict[str, Any], float]] = []
        hdr_candidates: list[tuple[float, dict[str, Any]]] = []

        for eye, eye_w, k_pick, tau in eye_schedule:
            mat, lids = self._l1_centers.get(eye, (np.zeros((0, 1), dtype=np.float32), []))
            if mat.shape[0] == 0 or eye not in x_star:
                continue
            q = _unit_f32(x_star[eye])
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
            sims = (mat / norms) @ q

            k_scan = min(mat.shape[0], 12 if want_hdr_peak and eye in ("semantic_eye", "color") else k_pick)
            top_scan = np.argsort(-sims)[:k_scan]
            top_k = top_scan[: min(k_pick, len(top_scan))]
            w = np.exp((sims[top_k] - float(sims[top_k].max())) / tau)
            w /= float(w.sum()) + 1e-8
            for u, j in enumerate(top_k):
                st = self.ocean.island_stats.get((eye, lids[int(j)]))
                if st is not None:
                    weighted_stats.append((st.to_dict(), float(w[u]) * eye_w))

            if want_hdr_peak and eye in ("semantic_eye", "color"):
                sim_max = float(sims[top_scan[0]])
                # For dark/point-light scenes, scan deeper in semantic_eye if needed to find real low-key islands
                scan_idxs = np.argsort(-sims)[: (min(mat.shape[0], 32) if (want_dark_peak and eye == "semantic_eye") else k_scan)]
                for j in scan_idxs:
                    st = self.ocean.island_stats.get((eye, lids[int(j)]))
                    if st is None:
                        continue
                    d = st.to_dict()
                    sim_rel = float(sims[int(j)]) - sim_max
                    if sim_rel < (-0.22 if (want_dark_peak and eye == "semantic_eye") else -0.14):
                        continue
                    span = float(d.get("dynamic_span", 45.0))
                    l3_d = d.get("luma_p10_p50_p90") or [18.0, 48.0, 76.0]
                    luma = float(d.get("mean_luminance", 48.0))
                    emis = float(d.get("emissive_share", 0.0))
                    # Never select a bright daytime island as a dark/nocturnal HDR anchor
                    if want_dark_peak and (luma > 46.5 or float(l3_d[0]) > 21.0):
                        continue
                    fit = sim_rel * 3.0 + (span / 100.0) * 1.10 + (0.35 if eye == "semantic_eye" else 0.0)
                    if want_dark_peak:
                        fit += max(0.0, (46.0 - luma) / 28.0) * 1.65
                    if phys.get("has_point_light"):
                        fit += min(0.65, emis * 1.6)
                    hdr_candidates.append((fit, d))

        if want_hdr_peak and hdr_candidates:
            hdr_candidates.sort(key=lambda kv: -kv[0])
            best_hdr_island = hdr_candidates[0][1]
            weighted_stats.append((best_hdr_island, 1.45 if want_dark_peak else 0.65))

        if not weighted_stats:
            return {
                "fov_x_deg": 50.0, "horizon_y_norm": 0.45, "pitch_deg": 0.0,
                "mean_luminance": 45.0, "luma_p10_p50_p90": [15.0, 45.0, 78.0],
                "luma_p02_p99": [5.0, 88.0],
                "mean_chroma": 14.0, "warm_cool_index": 0.0,
                "roughness_mean": 0.55, "metallic_mean": 0.05, "emissive_share": 0.03,
                "subject_pos_3d": [0.0, 0.9, 3.2], "subject_size_3d": [1.0, 1.4, 0.8],
                "chromatic_palette": [],
            }

        tot_w = sum(w for _, w in weighted_stats) or 1.0
        norm = [(d, w / tot_w) for d, w in weighted_stats]

        def _wavg(key: str, default: float = 0.0) -> float:
            return round(sum(w * float(d.get(key, default)) for d, w in norm), 3)

        def _wavg_vec(key: str, n: int) -> list[float]:
            return [round(sum(w * float(d[key][i]) for d, w in norm), 3) for i in range(n)]

        pal_scores: dict[str, float] = {}
        for d, w in norm:
            for r, hx in enumerate(d.get("chromatic_palette") or []):
                pal_scores[hx] = pal_scores.get(hx, 0.0) + w * (5 - r)
        palette = [hx for hx, _ in sorted(pal_scores.items(), key=lambda kv: -kv[1])[:5]]

        l3_out = [round(v, 1) for v in _wavg_vec("luma_p10_p50_p90", 3)]
        p02_vals = [float((d.get("luma_p02_p99") or [l3_out[0], l3_out[2]])[0]) for d, _ in norm]
        p99_vals = [float((d.get("luma_p02_p99") or [l3_out[0], l3_out[2]])[1]) for d, _ in norm]
        if want_hdr_peak:
            l2_out = [round(min(p02_vals), 1), round(max(p99_vals), 1)]
        else:
            l2_out = [
                round(sum(w * p02_vals[idx] for idx, (_, w) in enumerate(norm)), 1),
                round(sum(w * p99_vals[idx] for idx, (_, w) in enumerate(norm)), 1),
            ]

        return {
            "fov_x_deg": round(_wavg("fov_x_deg", 50.0), 1),
            "horizon_y_norm": _wavg("horizon_y_norm", 0.45),
            "pitch_deg": round(_wavg("pitch_deg", 0.0), 1),
            "mean_luminance": round(_wavg("mean_luminance", 45.0), 1),
            "luma_p10_p50_p90": l3_out,
            "luma_p02_p99": l2_out,
            "mean_chroma": round(_wavg("mean_chroma", 14.0), 1),
            "warm_cool_index": _wavg("warm_cool_index", 0.0),
            "roughness_mean": _wavg("roughness_mean", 0.55),
            "metallic_mean": _wavg("metallic_mean", 0.05),
            "emissive_share": _wavg("emissive_share", 0.03),
            "edge_sharpness": _wavg("edge_sharpness", 0.05),
            "fine_grain_rms": _wavg("fine_grain_rms", 0.02),
            "subject_pos_3d": _wavg_vec("subject_pos_3d", 3),
            "subject_size_3d": _wavg_vec("subject_size_3d", 3),
            "chromatic_palette": palette,
        }

    @torch.inference_mode()
    def conceive_3d(
        self,
        task_prompt: str,
        task_vec_768: np.ndarray,
        *,
        max_entities: int = 12,
        prompt_noun_vecs: dict[str, np.ndarray] | None = None,
        hdr_mode: str = "auto",
    ) -> dict[str, Any]:
        """Zero-Image Sealed Macro+Micro 3D Blueprint with optional Prompt-Noun Dynamic Alignment."""
        t_u = _unit_f32(task_vec_768)

        # 1. Run Unified V6 B-chain conditioned on `task_vec` to obtain 7-eye atmosphere & `joint_z`
        vecs_t = {
            e: torch.zeros((1, self.ocean.scene_ocean.ocean.eyes[e].d), dtype=torch.float32, device=self.device)
            for e in V5_EYE_NAMES
        }
        vecs_t["semantic_eye"] = torch.from_numpy(t_u).unsqueeze(0).to(self.device)
        masks_t = {
            e: torch.tensor([e != "semantic_eye"], dtype=torch.bool, device=self.device)
            for e in V5_SEMANTIC_ACTUATOR_EYES
        }
        out_b = self.model(vecs_t, masks_t, self._mem_tensors)
        joint_z = out_b["joint_z"]  # (1, 384)

        x_star: dict[str, np.ndarray] = {"semantic_eye": t_u}
        for e, pred_e in out_b["preds"].items():
            if e == "semantic_eye":
                continue
            pi = torch.softmax(pred_e["pi_logits"][0], dim=-1)
            k_best = int(torch.argmax(pi).item())
            x_star[e] = _unit_f32(pred_e["mu"][0, k_best].cpu().numpy())

        # 2. Decode Level-1 Scene Atmosphere & Camera 3D Framing (Scene-Aware Peak Sampling + HDR Profile)
        phys_cues = detect_physical_hdr_cues(task_prompt)
        emb_stats = self._aggregate_embedded_scene_stats(
            x_star, hdr_mode=hdr_mode, physical_hdr_cues=phys_cues
        )
        hdr_profile = build_hdr_scene_profile(task_prompt, emb_stats, hdr_mode=hdr_mode)
        cam_pred = self.model.predict_camera_frame(joint_z)[0].cpu().numpy()
        # Blend neural camera framing prior with A-chain embedded island statistics
        fov_deg = round(float(0.55 * emb_stats["fov_x_deg"] + 0.45 * np.clip(math.degrees(cam_pred[0]), 24.0, 95.0)), 1)
        hor_y = round(float(0.55 * emb_stats["horizon_y_norm"] + 0.45 * np.clip(cam_pred[1], 0.12, 0.85)), 3)
        pitch_deg = round(float(0.55 * emb_stats["pitch_deg"] + 0.45 * np.clip(math.degrees(cam_pred[2]), -45.0, 35.0)), 1)
        sub_pos = [
            round(float(0.55 * emb_stats["subject_pos_3d"][i] + 0.45 * np.clip(cam_pred[5 + i], -8.0, 18.0)), 3)
            for i in range(3)
        ]
        sub_pos[2] = max(1.2, sub_pos[2])  # Subject strictly in front of camera
        sub_size = [
            round(float(max(0.25, 0.55 * emb_stats["subject_size_3d"][i] + 0.45 * abs(float(cam_pred[8 + i])))), 3)
            for i in range(3)
        ]

        # 3. Activate Level-2 Entity Prototypes (Jointly from B-chain cross-attention + A-chain bridge + task_vec)
        scene_ctx = project_scene_ctx(t_u)
        ent_scores: dict[int, float] = {}
        sub_scores: dict[int, float] = {}

        if len(self._ent_bank_pids) > 0:
            sc = self.model.score_entity_bank(joint_z, self._ent_embs)
            sub_p = torch.softmax(sc["subject_logits"][0], dim=-1).cpu().numpy()
            co_p = torch.sigmoid(sc["cooccur_logits"][0]).cpu().numpy()
            for i, pid in enumerate(self._ent_bank_pids):
                sub_scores[pid] = float(sub_p[i])
                ent_scores[pid] = float(co_p[i])

        # Add A-chain direct semantic retrieval & cross-level Hebbian bridge resonance!
        for pid, sim in self.ocean.entity_ocean.query_by_semantic(t_u, top_k=24, min_mass=0.6):
            boost = max(0.0, sim)
            ent_scores[pid] = ent_scores.get(pid, 0.0) + 0.85 * boost
            sub_scores[pid] = sub_scores.get(pid, 0.0) + 0.90 * boost

        # Cross-level bridge from nearest Level-1 semantic islands
        mat_sem, lids_sem = self._l1_centers.get("semantic_eye", (np.zeros((0, 768), dtype=np.float32), []))
        if mat_sem.shape[0] > 0:
            sims_s = mat_sem @ t_u
            for j in np.argsort(-sims_s)[:4]:
                sw = max(0.0, float(sims_s[int(j)]))
                bridge = self.ocean.scene_to_entity.get(lids_sem[int(j)]) or {}
                b_tot = sum(bridge.values()) or 1.0
                for pid, bw in bridge.items():
                    if pid in self.ocean.entity_ocean.prototypes:
                        ent_scores[pid] = ent_scores.get(pid, 0.0) + 0.75 * sw * (bw / b_tot) * 4.0

        # Pick primary Subject prototype (strongly prefer hero non-background entities over wall/floor/sky)
        _BG_LABELS = {"wall", "floor", "sky", "ceiling", "road", "sidewalk", "earth", "grass", "ground"}
        sub_pid = None
        if sub_scores:
            def _sub_weight(pid: int, base: float) -> float:
                pr = self.ocean.entity_ocean.prototypes.get(pid)
                if pr is None:
                    return -1.0
                lbl = (pr.dominant_label() or "").lower()
                mult = 1.0
                if lbl in _BG_LABELS:
                    mult *= 0.25
                elif pr.stuff_weight > 0.5 * pr.mass and lbl not in ("building", "house", "skyscraper"):
                    mult *= 0.45
                return base * mult

            ranked_sub = sorted(sub_scores.items(), key=lambda kv: -_sub_weight(kv[0], kv[1]))
            for pid, _ in ranked_sub:
                if pid in self.ocean.entity_ocean.prototypes:
                    sub_pid = pid
                    break

        # Pick diverse coherent Entity Inventory:
        #   (A) Prompt-Noun Aligned Entities (each explicit physical phrase in task_prompt matched directly
        #       to this character's lived EntityPrototypeOcean via SigLIP2 — zero hardcoded taxonomy!)
        #   (B) Character Endogenous Co-Occurring Entities (2-4 unconscious lived-memory companions!)
        chosen_entries: list[tuple[int, str | None, str, float]] = []  # (pid, prompt_phrase, source, sim)
        used_pids: set[int] = set()

        if prompt_noun_vecs:
            for phrase, pvec in prompt_noun_vecs.items():
                hits = self.ocean.entity_ocean.query_by_semantic(pvec, top_k=4, min_mass=0.5)
                best_hit = None
                for h_pid, h_sim in hits:
                    # SigLIP2 centered text-to-crop cosine similarity: >=0.19 avoids false hits while aligning real matches
                    if h_sim >= 0.19 and h_pid in self.ocean.entity_ocean.prototypes:
                        # Prefer distinct prototypes when scores are close
                        if h_pid not in used_pids or best_hit is None:
                            best_hit = (h_pid, h_sim)
                            if h_pid not in used_pids:
                                break
                if best_hit is not None:
                    h_pid, h_sim = best_hit
                    if h_pid not in used_pids:
                        used_pids.add(h_pid)
                        chosen_entries.append((h_pid, phrase, "prompt_aligned", round(float(h_sim), 3)))
                    # First high-confidence non-background prompt hit becomes primary subject anchor
                    if sub_pid is None or (len(chosen_entries) == 1 and h_sim >= 0.20):
                        pr_h = self.ocean.entity_ocean.prototypes.get(h_pid)
                        lbl_h = (pr_h.dominant_label() or "").lower() if pr_h else ""
                        if lbl_h not in _BG_LABELS:
                            sub_pid = h_pid

        if sub_pid is not None and sub_pid not in used_pids and sub_pid in self.ocean.entity_ocean.prototypes:
            used_pids.add(sub_pid)
            chosen_entries.insert(0, (sub_pid, None, "memory_hero", 1.0))

        # Append endogenous character co-occurring memory entities (strictly experience-derived!)
        endogenous_added = 0
        endogenous_budget = max(3, max_entities - len(chosen_entries))
        for pid, sc_val in sorted(ent_scores.items(), key=lambda kv: -kv[1]):
            if len(chosen_entries) >= max_entities or endogenous_added >= endogenous_budget:
                break
            if pid in used_pids or pid not in self.ocean.entity_ocean.prototypes:
                continue
            pr_c = self.ocean.entity_ocean.prototypes[pid]
            if (pr_c.dominant_label() or "").lower() in ("wall", "floor", "ceiling"):
                continue
            used_pids.add(pid)
            chosen_entries.append((pid, None, "character_memory_cooccur", round(float(sc_val), 3)))
            endogenous_added += 1

        chosen_pids = [e[0] for e in chosen_entries]

        # 4. Sample Multimodal 3D Spatial Peaks for each entity (NEVER average left & right peaks!)
        sub_scale = max(0.35, max(sub_size[0], sub_size[1]))
        entity_inventory: list[dict[str, Any]] = []
        for idx_e, (pid, prompt_phrase, match_src, match_score) in enumerate(chosen_entries):
            proto = self.ocean.entity_ocean.prototypes[pid]
            info = proto.summary_dict()
            info["prompt_anchor"] = prompt_phrase
            info["match_source"] = match_src
            info["match_score"] = match_score
            is_sub = pid == sub_pid

            if is_sub:
                info["role"] = "primary_subject"
                info["pos_3d_world"] = sub_pos
                info["size_3d_world"] = sub_size
                info["spatial_peaks"] = []
                info["parent_pid"] = None
            else:
                info["role"] = "environment_stuff" if info["is_stuff"] else "co_occurring_entity"
                # Query A-chain Multimodal Spatial Density Field first (exact empirical peaks!)
                peaks = (
                    self.ocean.spatial_field.query_peaks(
                        sub_pid, pid, rel_kind=0, scene_ctx=scene_ctx, min_weight=0.35, top_k=3
                    )
                    if sub_pid is not None
                    else []
                )
                # Fall back to Unified V6 B-chain Multimodal 3D GMM Head if A-chain pair is unseen!
                if not peaks and sub_pid in self._pid_to_bidx and pid in self._pid_to_bidx:
                    a_emb = self._ent_embs[self._pid_to_bidx[sub_pid]].unsqueeze(0)
                    t_emb = self._ent_embs[self._pid_to_bidx[pid]].unsqueeze(0)
                    rk = torch.zeros((1,), dtype=torch.long, device=self.device)
                    gmm = self.model.predict_spatial_peaks(joint_z, a_emb, t_emb, rk)
                    pis = torch.softmax(gmm["pi_logits"][0], dim=-1).cpu().numpy()
                    mus = gmm["mu_xyz"][0].cpu().numpy()
                    stds = gmm["std_xyz"][0].cpu().numpy()
                    scls = gmm["scale_xyz"][0].cpu().numpy()
                    for k in np.argsort(-pis)[:3]:
                        peaks.append(
                            {
                                "rel_xyz": [round(float(v), 3) for v in mus[int(k)]],
                                "std_xyz": [round(float(v), 3) for v in stds[int(k)]],
                                "rel_scale": [round(float(v), 3) for v in scls[int(k)]],
                                "prob": round(float(pis[int(k)]), 3),
                                "source": "bchain_gmm",
                            }
                        )

                if peaks:
                    p0 = peaks[0]
                    rel = p0["rel_xyz"]
                    abs_pos = [
                        round(sub_pos[0] + rel[0] * sub_scale, 3),
                        round(max(0.0, sub_pos[1] + rel[1] * sub_scale), 3),
                        round(max(0.6, sub_pos[2] + rel[2] * sub_scale), 3),
                    ]
                    info["pos_3d_world"] = abs_pos
                    info["rel_to_subject"] = rel
                    info["spatial_peaks"] = peaks
                else:
                    info["pos_3d_world"] = [round((idx_e % 3 - 1) * 1.2, 3), 0.5, round(sub_pos[2] + 1.0, 3)]
                    info["rel_to_subject"] = None
                    info["spatial_peaks"] = []

                # Check local parent-attachment peaks against any other chosen entity
                best_par = None
                best_par_peaks: list[dict[str, Any]] = []
                for cand_par in chosen_pids:
                    if cand_par == pid:
                        continue
                    pp = self.ocean.spatial_field.query_peaks(
                        cand_par, pid, rel_kind=1, scene_ctx=scene_ctx, min_weight=0.5, top_k=2
                    )
                    if pp and (not best_par_peaks or pp[0]["mass"] > best_par_peaks[0]["mass"]):
                        best_par = cand_par
                        best_par_peaks = pp
                info["parent_pid"] = best_par
                info["parent_rel_peaks"] = best_par_peaks

            entity_inventory.append(info)

        return {
            "version": V6_VERSION,
            "zero_image_sealed": True,
            "task_prompt": task_prompt,
            "camera_3d": {
                "fov_x_deg": fov_deg,
                "horizon_y_norm": hor_y,
                "pitch_deg": pitch_deg,
                "camera_height_units": 1.0,
                "coord_convention": "right_handed_gravity_aligned (+X right, +Y up, +Z forward, ground Y=0)",
            },
            "scene_atmosphere": {
                "mean_luminance": emb_stats["mean_luminance"],
                "luma_p10_p50_p90": emb_stats["luma_p10_p50_p90"],
                "luma_p02_p10_p50_p90_p99": hdr_profile["luma_p02_p10_p50_p90_p99"],
                "dynamic_span": hdr_profile["dynamic_span"],
                "mean_chroma": emb_stats["mean_chroma"],
                "warm_cool_index": emb_stats["warm_cool_index"],
                "roughness_mean": emb_stats["roughness_mean"],
                "metallic_mean": emb_stats["metallic_mean"],
                "emissive_share": emb_stats["emissive_share"],
                "chromatic_palette": emb_stats["chromatic_palette"],
                "hdr_profile": hdr_profile,
            },
            "subject_absolute_3d": {
                "pid": sub_pid,
                "pos_3d_world": sub_pos,
                "size_3d_world": sub_size,
            },
            "entity_inventory": entity_inventory,
        }

    def reflect_3d(
        self,
        rendered_packet: dict[str, Any],
        rendered_vecs_7: dict[str, np.ndarray],
        task_vec_768: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate a rendered frame against BOTH global 7-eye aesthetic target AND Multimodal 3D Spatial Valleys."""
        t_u = _unit_f32(task_vec_768)
        sem_blend = _unit_f32(_unit_f32(rendered_vecs_7["semantic_eye"]) + t_u)
        vecs_t = {
            e: torch.from_numpy(_unit_f32(rendered_vecs_7[e])).unsqueeze(0).to(self.device)
            for e in V5_EYE_NAMES
        }
        vecs_t["semantic_eye"] = torch.from_numpy(sem_blend).unsqueeze(0).to(self.device)
        # Condition on task-anchored semantic_eye & subject; predict visual actuator eyes!
        masks_t = {
            e: torch.tensor([e != "semantic_eye"], dtype=torch.bool, device=self.device)
            for e in V5_SEMANTIC_ACTUATOR_EYES
        }
        with torch.inference_mode():
            out = self.model(vecs_t, masks_t, self._mem_tensors)
        eye_gaps: dict[str, float] = {}
        for e in ("comp", "color", "material", "space", "entropy"):
            pi = torch.softmax(out["preds"][e]["pi_logits"][0], dim=-1).cpu().numpy()
            mus = out["preds"][e]["mu"][0].cpu().numpy()
            cur = _unit_f32(rendered_vecs_7[e])
            # Measure geodesic gap to the character's closest resonated mixture mode weighted by prior pi
            cos_modes = np.array([float(np.clip(np.dot(cur, _unit_f32(mus[k])), -1.0, 1.0)) for k in range(mus.shape[0])])
            k_best = int(np.argmax(cos_modes + 0.15 * np.log(np.maximum(pi, 1e-6))))
            mu = _unit_f32(mus[k_best])
            eye_gaps[e] = round(math.acos(float(np.clip(np.dot(cur, mu), -1.0, 1.0))), 4)
        mean_gap = round(sum(eye_gaps.values()) / len(eye_gaps), 4)

        # Match rendered entities to character's Entity Prototype Ocean & check Spatial-Valley anomalies!
        ents = rendered_packet["entities"]
        sem_arr = np.asarray(rendered_packet["entity_sem_fp16"], dtype=np.float32)
        eid_to_pid: dict[int, int] = {}
        sub_pid = None
        for idx, rec in enumerate(ents):
            hits = self.ocean.entity_ocean.query_by_semantic(sem_arr[idx], top_k=1, min_mass=0.8)
            if hits and hits[0][1] >= 0.62:
                pid = hits[0][0]
                eid_to_pid[int(rec["entity_id"])] = pid
                if rec.get("is_subject"):
                    sub_pid = pid

        valley_alerts: list[dict[str, Any]] = []
        for rec in ents:
            eid = int(rec["entity_id"])
            pid = eid_to_pid.get(eid)
            if pid is None:
                continue
            # Check Subject-Relative spatial valley
            if sub_pid is not None and pid != sub_pid and not rec.get("is_subject"):
                ev = self.ocean.spatial_field.evaluate_pose(sub_pid, pid, rec["rel_to_subject"], rel_kind=0)
                if ev["in_valley"]:
                    valley_alerts.append(
                        {
                            "kind": "subject_relative_valley",
                            "entity_label": rec.get("panoptic_label") or f"proto_{pid}",
                            "measured_rel_xyz": rec["rel_to_subject"],
                            **ev,
                        }
                    )
            # Check Local Parent-Attachment spatial valley (e.g., umbrella vs person!)
            par_eid = rec.get("parent_entity_id")
            if par_eid is not None and rec.get("rel_to_parent") is not None:
                par_pid = eid_to_pid.get(int(par_eid))
                if par_pid is not None and par_pid != pid:
                    ev_p = self.ocean.spatial_field.evaluate_pose(par_pid, pid, rec["rel_to_parent"], rel_kind=1)
                    if ev_p["in_valley"]:
                        valley_alerts.append(
                            {
                                "kind": "parent_attachment_valley",
                                "entity_label": rec.get("panoptic_label") or f"proto_{pid}",
                                "measured_rel_xyz": rec["rel_to_parent"],
                                **ev_p,
                            }
                        )

        settled = (mean_gap < 0.52) and (len(valley_alerts) == 0)
        return {
            "settled": settled,
            "mean_gap_rad": mean_gap,
            "eye_gaps": eye_gaps,
            "spatial_valley_alerts": valley_alerts,
            "rendered_camera_3d": rendered_packet["camera"],
            "rendered_scene_summary": rendered_packet["scene_summary"],
        }

    # ------------------------------------------------------------------
    # V6.2 Mid-Thought On-Demand Pull & Inter-Layer Incremental Recall
    # ------------------------------------------------------------------
    def recall_entity(
        self,
        phrase: str,
        phrase_vec: np.ndarray,
        *,
        top_k: int = 3,
        include_neighbors: bool = True,
        min_sim: float = 0.16,
    ) -> dict[str, Any]:
        """Fast (<15ms CPU) on-demand entity & PBR recall for MCP mid-thought pulls.

        Answers: "How does this character remember `<phrase>` (colors, PBR, proportions, and typical companions)?"
        Zero reference images, zero hardcoded taxonomy.
        """
        pvec = _unit_f32(phrase_vec)
        hits = self.ocean.entity_ocean.query_by_semantic(pvec, top_k=max(top_k, 4), min_mass=0.5)
        matched: list[dict[str, Any]] = []
        primary_pid: int | None = None
        for pid, sim in hits:
            if pid not in self.ocean.entity_ocean.prototypes:
                continue
            if matched and sim < min_sim:
                continue
            proto = self.ocean.entity_ocean.prototypes[pid]
            rec = proto.summary_dict()
            rec["similarity"] = round(float(sim), 3)
            rec["confident_match"] = bool(sim >= min_sim)
            if primary_pid is None:
                primary_pid = pid
            matched.append(rec)
            if len(matched) >= top_k:
                break

        neighbors: list[dict[str, Any]] = []
        if include_neighbors and primary_pid is not None:
            # Find the strongest co-occurring spatial neighbors in this character's 3D spatial field
            pair_mass: dict[int, tuple[float, list[dict[str, Any]]]] = {}
            for (a_pid, t_pid, rk), modes in self.ocean.spatial_field.pairs.items():
                if a_pid != primary_pid or t_pid == primary_pid or rk != 0:
                    continue
                if t_pid not in self.ocean.entity_ocean.prototypes:
                    continue
                tot_w = sum(float(m.weight) for m in modes)
                if tot_w >= 0.8:
                    peaks = self.ocean.spatial_field.query_peaks(a_pid, t_pid, rel_kind=0, min_weight=0.4, top_k=2)
                    pair_mass[t_pid] = (tot_w, peaks)
            for t_pid, (tot_w, peaks) in sorted(pair_mass.items(), key=lambda kv: -kv[1][0])[:4]:
                n_proto = self.ocean.entity_ocean.prototypes[t_pid]
                neighbors.append(
                    {
                        "pid": int(t_pid),
                        "label": n_proto.dominant_label(),
                        "cooccur_weight": round(float(tot_w), 2),
                        "spatial_peaks": peaks,
                        "palette": n_proto.summary_dict().get("chromatic_palette", [])[:3],
                    }
                )

        return {
            "query_phrase": phrase,
            "matched_entities": matched,
            "cooccurring_neighbors": neighbors,
            "zero_image_sealed": True,
        }

    def _encode_proto_emb(self, pid: int) -> torch.Tensor | None:
        """Return B-chain entity embedding for ANY prototype (cached top-512 OR on-the-fly <0.5ms)."""
        if pid in self._pid_to_bidx:
            return self._ent_embs[self._pid_to_bidx[pid]].unsqueeze(0)
        p = self.ocean.entity_ocean.prototypes.get(pid)
        if p is None:
            return None
        f_raw = np.asarray(p.frame_counts, dtype=np.float32)
        f_dist = f_raw / max(float(f_raw.sum()), 1e-6)
        single_t = {
            "sem": torch.from_numpy(np.asarray(p.sem_center, dtype=np.float32)).unsqueeze(0).to(self.device),
            "shape": torch.from_numpy(np.asarray(p.shape_center, dtype=np.float32)).unsqueeze(0).to(self.device),
            "opt": torch.from_numpy(np.asarray(p.opt_center, dtype=np.float32)).unsqueeze(0).to(self.device),
            "meta": torch.tensor(
                [[math.log1p(p.mass) / 8.0, math.log1p(max(0.0, p.heat)) / 3.0, float(p.tier) / 3.0]],
                dtype=torch.float32,
                device=self.device,
            ),
            "frame_dist": torch.from_numpy(f_dist).unsqueeze(0).to(self.device),
        }
        with torch.inference_mode():
            return self.model.encode_entity_bank(single_t)

    def query_spatial_prior(
        self,
        subject_phrase: str,
        subject_vec: np.ndarray,
        target_phrase: str,
        target_vec: np.ndarray,
        *,
        rel_kind: int = 0,
    ) -> dict[str, Any]:
        """Fast (<15ms CPU) Bench-and-Tree Law 3D spatial prior query for MCP mid-thought pulls.

        Returns multimodal empirical 3D relative peaks (NEVER averaged across left/right modes) plus
        anti-clipping valley diagnostics between ANY two concepts in this character's memory ocean.
        """
        s_hits = self.ocean.entity_ocean.query_by_semantic(_unit_f32(subject_vec), top_k=6, min_mass=0.5)
        t_hits = self.ocean.entity_ocean.query_by_semantic(_unit_f32(target_vec), top_k=6, min_mass=0.5)
        s_pid = s_hits[0][0] if s_hits else None
        t_pid = t_hits[0][0] if t_hits else None

        peaks: list[dict[str, Any]] = []
        source = "none"
        # Search top-k x top-k candidate prototype pairs in A-chain empirical density field (both directions)
        for sp, _ in s_hits:
            for tp, _ in t_hits:
                if sp == tp:
                    continue
                cand = self.ocean.spatial_field.query_peaks(sp, tp, rel_kind=rel_kind, min_weight=0.35, top_k=4)
                if cand:
                    s_pid, t_pid = sp, tp
                    peaks = cand
                    source = "a_chain_empirical_density"
                    break
                rev = self.ocean.spatial_field.query_peaks(tp, sp, rel_kind=rel_kind, min_weight=0.35, top_k=4)
                if rev:
                    s_pid, t_pid = sp, tp
                    peaks = [
                        {**pk, "rel_xyz": [round(-float(v), 3) for v in pk["rel_xyz"]], "source": "a_chain_reversed"}
                        for pk in rev
                    ]
                    source = "a_chain_empirical_density"
                    break
            if peaks:
                break

        # Fall back to Unified V6 B-Chain Multimodal 3D GMM Head for ANY prototype in the ocean
        if not peaks and s_pid is not None and t_pid is not None and s_pid != t_pid:
            a_emb = self._encode_proto_emb(s_pid)
            t_emb = self._encode_proto_emb(t_pid)
            if a_emb is not None and t_emb is not None:
                q_sem = _unit_f32(_unit_f32(subject_vec) + _unit_f32(target_vec))
                vecs_t = {
                    e: torch.zeros((1, self.ocean.scene_ocean.ocean.eyes[e].d), dtype=torch.float32, device=self.device)
                    for e in V5_EYE_NAMES
                }
                vecs_t["semantic_eye"] = torch.from_numpy(q_sem).unsqueeze(0).to(self.device)
                masks_t = {
                    e: torch.tensor([e != "semantic_eye"], dtype=torch.bool, device=self.device)
                    for e in V5_SEMANTIC_ACTUATOR_EYES
                }
                with torch.inference_mode():
                    out = self.model(vecs_t, masks_t, self._mem_tensors)
                    joint_z = out["joint_z"]
                    rk = torch.full((1,), int(rel_kind), dtype=torch.long, device=self.device)
                    gmm = self.model.predict_spatial_peaks(joint_z, a_emb, t_emb, rk)
                    pis = torch.softmax(gmm["pi_logits"][0], dim=-1).cpu().numpy()
                    mus = gmm["mu_xyz"][0].cpu().numpy()
                    stds = gmm["std_xyz"][0].cpu().numpy()
                    scls = gmm["scale_xyz"][0].cpu().numpy()
                    for k in np.argsort(-pis)[:3]:
                        peaks.append(
                            {
                                "rel_xyz": [round(float(v), 3) for v in mus[int(k)]],
                                "std_xyz": [round(float(v), 3) for v in stds[int(k)]],
                                "rel_scale": [round(float(v), 3) for v in scls[int(k)]],
                                "prob": round(float(pis[int(k)]), 3),
                                "source": "bchain_gmm",
                            }
                        )
                if peaks:
                    source = "b_chain_gmm_prior"

        s_label = self.ocean.entity_ocean.prototypes[s_pid].dominant_label() if s_pid in self.ocean.entity_ocean.prototypes else None
        t_label = self.ocean.entity_ocean.prototypes[t_pid].dominant_label() if t_pid in self.ocean.entity_ocean.prototypes else None

        overlap_check = (
            self.ocean.spatial_field.evaluate_pose(s_pid, t_pid, [0.0, 0.0, 0.0], rel_kind=rel_kind)
            if (s_pid is not None and t_pid is not None and s_pid != t_pid)
            else {"in_valley": False, "density": 0.0}
        )
        return {
            "subject_query": subject_phrase,
            "subject_matched": {"pid": s_pid, "label": s_label, "sim": round(float(s_hits[0][1]), 3) if s_hits else 0.0},
            "target_query": target_phrase,
            "target_matched": {"pid": t_pid, "label": t_label, "sim": round(float(t_hits[0][1]), 3) if t_hits else 0.0},
            "rel_kind": "parent_attachment" if rel_kind == 1 else "subject_relative",
            "source": source,
            "multimodal_peaks": peaks,
            "center_overlap_valley": overlap_check,
            "interpretation": (
                "Each peak in `multimodal_peaks` represents a distinct valid placement region observed in this character's experience "
                "(e.g., left vs right). Pick one coherent peak rather than averaging across opposite sides."
            ),
        }

    def incremental_layer_recall(
        self,
        completed_layer_output: str,
        completed_role: str,
        next_role: str,
        *,
        encode_text_fn: Any,
        already_injected_pids: list[int] | set[int] | None = None,
        max_new_entities: int = 4,
    ) -> dict[str, Any]:
        """Inter-Layer Incremental Retrieval Injection (works identically on closed-source & open-source models).

        Reads ONLY the visible output of the just-completed layer (zero `<think>` access required!),
        extracts newly emerged concrete visual concepts / anchors / comments, and streams fresh
        non-duplicate entity & spatial memories tailored to `next_role`.
        """
        import re

        seen_pids = set(int(p) for p in (already_injected_pids or []))
        # Extract meaningful visual hints from visible layer output:
        #   1. Comments (`// ...` or `/* ... */`)
        #   2. Named groups / anchors (`name = '...'`, `setAnchor('...')`, `claim('...')`, `fillText('...')`)
        raw_phrases: list[str] = []
        for pat in (
            r"//\s*([^\n]{3,72})",
            r"\.name\s*=\s*['\"]([a-zA-Z0-9_\-\s]{3,36})['\"]",
            r"anchors\.set\(\s*['\"]([a-zA-Z0-9_\-\s]{2,32})['\"]",
            r"setAnchor\(\s*['\"]([a-zA-Z0-9_\-\s]{2,32})['\"]",
            r"claim\(\s*['\"]([a-zA-Z0-9_\-\s]{2,32})['\"]",
            r"fillText\(\s*['\"]([^'\"]{2,32})['\"]",
        ):
            for m in re.findall(pat, completed_layer_output or ""):
                # Split compound descriptive comments into concrete visual noun chunks
                for sub in re.split(r"[,，、;]|(?:\b(?:beside|next to|near|with|and|on|in|under|over|around|from|to)\b)", str(m), flags=re.I):
                    cleaned = re.sub(r"[_\-/]+", " ", sub).strip(" .:*#()")
                    if len(cleaned) >= 3 and len(cleaned.split()) <= 5:
                        raw_phrases.append(cleaned)

        # Deduplicate while preserving order; combine with next_role semantic cue
        dedup_phrases: list[str] = []
        seen_txt: set[str] = set()
        for ph in raw_phrases:
            low = ph.lower()
            if low in seen_txt or any(tok in low for tok in ("todo", "fix", "helper", "const ", "return ", "function", "init", "update")):
                continue
            seen_txt.add(low)
            dedup_phrases.append(ph)
            if len(dedup_phrases) >= 10:
                break

        delta_entities: list[dict[str, Any]] = []
        newly_injected_pids: list[int] = []
        spatial_suggestions: list[dict[str, Any]] = []

        # Query newly surfaced concepts + role-contextual companions
        for ph in dedup_phrases:
            if len(delta_entities) >= max_new_entities:
                break
            vec = np.asarray(encode_text_fn(ph), dtype=np.float32)
            hits = self.ocean.entity_ocean.query_by_semantic(_unit_f32(vec), top_k=3, min_mass=0.5)
            for pid, sim in hits:
                if sim < 0.155 or pid in seen_pids or pid not in self.ocean.entity_ocean.prototypes:
                    continue
                proto = self.ocean.entity_ocean.prototypes[pid]
                lbl = (proto.dominant_label() or "").lower()
                if lbl in ("wall", "floor", "ceiling"):
                    continue
                seen_pids.add(pid)
                newly_injected_pids.append(pid)
                info = proto.summary_dict()
                info["triggered_by_layer"] = completed_role
                info["emerged_cue"] = ph
                info["similarity"] = round(float(sim), 3)
                delta_entities.append(info)
                break

        # Also pull 1-2 spatial co-occurrence relations from already-seen hero prototypes to the new delta entities
        anchor_candidates = list(already_injected_pids or [])[:3]
        for a_pid in anchor_candidates:
            for t_pid in newly_injected_pids:
                if a_pid == t_pid:
                    continue
                peaks = self.ocean.spatial_field.query_peaks(int(a_pid), int(t_pid), rel_kind=0, min_weight=0.35, top_k=2)
                if peaks and int(a_pid) in self.ocean.entity_ocean.prototypes:
                    spatial_suggestions.append(
                        {
                            "from_label": self.ocean.entity_ocean.prototypes[int(a_pid)].dominant_label(),
                            "to_label": self.ocean.entity_ocean.prototypes[int(t_pid)].dominant_label(),
                            "peaks": peaks,
                        }
                    )

        return {
            "completed_role": completed_role,
            "next_role": next_role,
            "observed_visible_cues": dedup_phrases[:8],
            "delta_entities": delta_entities,
            "spatial_suggestions": spatial_suggestions[:4],
            "newly_injected_pids": newly_injected_pids,
            "all_injected_pids": sorted(seen_pids),
        }

    @staticmethod
    def format_soft_guidance(
        reflection: dict[str, Any] | None,
        bp_v6: dict[str, Any],
        *,
        round_idx: int = 1,
        rendered_phys: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Two-Tier Soft-Buffer Aesthetic Guidance (NO hard binding, NO coercive `MUST` — user decides!).

        - Round 1 (Buffer): Gentle character memory invitation so the model retains full creative agency.
        - Round 2 (Stronger Experiential Tone): Richer, concrete sensory contrast guidance without
          commanding `MUST` wording, explicitly preserving Round 1 & Round 2 side-by-side for user choice.
        """
        atm = bp_v6.get("scene_atmosphere") or {}
        pal = atm.get("chromatic_palette") or []
        t_luma = atm.get("mean_luminance", 42.0)
        t_wc = atm.get("warm_cool_index", 0.0)
        t_rough = atm.get("roughness_mean", 0.5)

        if round_idx <= 1 or reflection is None:
            text = (
                f"Character Memory Resonance (Round 1 — Creative Buffer):\n"
                f"Feel free to draw natural inspiration from this character's lived atmosphere: "
                f"overall luminance tends around {t_luma}/100, warm-cool balance near {t_wc:+.2f}, "
                f"average surface roughness around {t_rough}, and recurring tones {pal[:5]}. "
                f"Interpret these organically in service of your own visual craft rather than treating them as rigid constraints."
            )
            return {
                "round": 1,
                "tone": "gentle_buffer",
                "hard_binding": False,
                "user_choice_note": "Round 1 preserves the model's freer creative interpretation as Candidate A.",
                "guidance_text": text,
            }

        gap = float(reflection.get("mean_gap_rad", 0.0))
        eye_gaps = reflection.get("eye_gaps") or {}
        worst_eyes = sorted(eye_gaps.items(), key=lambda kv: -float(kv[1]))[:2]
        worst_str = ", ".join(f"{k} ({v:.2f} rad)" for k, v in worst_eyes)

        phys_notes: list[str] = []
        if rendered_phys:
            lum_d = rendered_phys.get("luminance") or {}
            raw_luma = lum_d.get("mean_luminance")
            if raw_luma is None:
                raw_luma = lum_d.get("mean")
            if raw_luma is not None:
                try:
                    r_luma = float(raw_luma)
                except (TypeError, ValueError):
                    r_luma = float("nan")
                if np.isfinite(r_luma) and abs(r_luma - float(t_luma)) >= 8.0:
                    direction = "slightly darker and moodier" if r_luma > float(t_luma) else "noticeably brighter and more luminous"
                    phys_notes.append(f"the current frame reads around luminance {r_luma:.1f}/100, whereas this character's memory leans {direction} near {t_luma}/100")
            raw_wc = rendered_phys.get("warm_cool_index")
            if raw_wc is not None:
                try:
                    r_wc = float(raw_wc)
                except (TypeError, ValueError):
                    r_wc = float("nan")
                if np.isfinite(r_wc) and abs(r_wc - float(t_wc)) >= 0.08:
                    wc_dir = "warmer amber-tinted light" if float(t_wc) > r_wc else "cooler crisp light"
                    phys_notes.append(f"the color temperature ({r_wc:+.2f}) could lean gently toward {wc_dir} ({float(t_wc):+.2f})")

        detail_clause = ("; ".join(phys_notes) + ". ") if phys_notes else ""
        text = (
            f"Character Memory Resonance (Round 2 — Closer Experiential Alignment, User Chooses Final):\n"
            f"Round 1 has been saved as Candidate A (aesthetic distance {gap:.3f} rad; widest divergence in {worst_str}). "
            f"For Candidate B, lean much more clearly into this character's lived visual memory: {detail_clause}"
            f"let the palette {pal[:5]}, surface roughness (~{t_rough}), and lighting contrast speak distinctly so the viewer "
            f"can directly compare Candidate A (freer interpretation) and Candidate B (deeper character resonance) and choose their favorite."
        )
        return {
            "round": 2,
            "tone": "stronger_experiential_non_coercive",
            "hard_binding": False,
            "mean_gap_rad": round(gap, 4),
            "top_divergent_eyes": [k for k, _ in worst_eyes],
            "user_choice_note": "Both Candidate A (Round 1) and Candidate B (Round 2) are kept for the user to decide.",
            "guidance_text": text,
        }
