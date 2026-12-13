"""VisualOcean V5.0 (Alpha 1.1) — Single-Window Autonomous Runner (Scheme A Companion).

While `visualocean-mcp` stays a pure sealed Brain + Probe Tools MCP server (zero embedded API keys)
for external hosts (Antigravity, Claude Code, Cursor, Codex), this lightweight runner provides
single-window zero-friction execution ("一句话发令 -> 直接拿成品") for standalone CLI or
DeepSeek Harness using any OpenAI-compatible multimodal/text endpoint (e.g. Bailian / TokenHub).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
from typing import Any, Callable

from .contracts import ALPHA11_OUTPUTS_DIR, ModuleContract
from .multiscale_planner import (
    DeterministicAssembler,
    MacroBlueprint,
    build_macro_blueprint,
    build_micro_prompt,
    build_structural_polish_prompt,
    clean_js_factory,
    extract_module_spatial_contract,
    locate_faulty_module_ids,
    patch_scene_params,
    sanitize_scene_params_patch,
    validate_modules,
)
from .probes_cdp import compute_frame_delta_mae, probe_2d_canvas_or_svg, probe_3d_multiview, probe_pixel_game, probe_web_app
from .vision_critic import VLMVisionConfig, critique_render


def select_better_candidate(
    current_best: dict[str, Any] | None, candidate: dict[str, Any], *, min_gap_improve: float = 0.010
) -> tuple[bool, bool, str]:
    """Dual-track selection gate: visibility -> craft defects -> occlusion -> craft+identity balance."""
    if current_best is None:
        return True, True, "initial_candidate"
    visible = bool(candidate.get("probe_ok", True) and candidate.get("non_blank", True))
    best_visible = bool(current_best.get("probe_ok", True) and current_best.get("non_blank", True))
    if visible != best_visible:
        return (True, True, "recovered_visibility") if visible else (False, False, "rejected_invalid_or_blank")
    # Track 2 (Craft): critical visual/geometry defects (overlaps, clipping, crushed text, tiny/blended hero, FX halo)
    if "critical_defect_count" in candidate and "critical_defect_count" in current_best:
        c_crit = int(candidate["critical_defect_count"])
        b_crit = int(current_best["critical_defect_count"])
        if c_crit != b_crit:
            return (True, True, "cleared_craft_defect") if c_crit < b_crit else (False, False, "rejected_craft_regression")
    occluded = bool(candidate.get("occlusion_alert", False))
    if occluded != bool(current_best.get("occlusion_alert", False)):
        return (False, False, "rejected_occlusion_regression") if occluded else (True, True, "cleared_occlusion")
    best_gap = float(current_best.get("mean_gap_rad", float("inf")))
    gap = float(candidate.get("mean_gap_rad", float("inf")))
    if "craft_score" in candidate and "craft_score" in current_best:
        c_craft = float(candidate["craft_score"])
        b_craft = float(current_best["craft_score"])
        if c_craft - b_craft >= 6.0 and gap <= best_gap + 0.055:
            return True, True, "improved_craft_score"
        if b_craft - c_craft >= 10.0:
            return False, False, "rejected_craft_score_drop"
    if best_gap - gap >= min_gap_improve:
        return True, True, "improved_gap"
    if gap < best_gap:
        return True, False, "marginal_gap_improve"
    return False, False, "no_improvement"


def polish_rejection_note(reason: str, candidate: dict[str, Any], best: dict[str, Any]) -> str:
    gap = float(candidate.get("mean_gap_rad", float("inf")))
    best_gap = float(best.get("mean_gap_rad", float("inf")))
    return (f"Previous update caused {reason} (gap={gap:.4f} vs best={best_gap:.4f}, "
            f"occ={bool(candidate.get('occlusion_alert'))}); reverted to best SCENE_PARAMS.")


def diagnose_structural_polish_target(
    domain: str,
    probe_res: dict[str, Any],
    reflection_packet: dict[str, Any],
    param_delta_history: list[float],
    modules: list[ModuleContract],
    *,
    round_index: int = 0,
    gap_improvement: float | None = None,
    vision_critique: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Route measured craft & aesthetic defects to the exact owning module."""
    if not modules:
        raise ValueError("Structural diagnosis requires an assembled module")
    eye_gaps = reflection_packet.get("eye_gaps") or {}
    ground_gap = probe_res.get("ground_gap")
    probe_bounds = probe_res.get("probe_bounds") or (probe_res.get("probe_telemetry") or {}).get("subject_bounds")
    last_delta = param_delta_history[-1] if param_delta_history else None
    ground_defect = False
    if type(ground_gap) in (int, float):
        if domain == "three":
            # Detect hovering above ground (> +0.35) or shallow road/ground clipping (-1.2 .. -0.18),
            # while allowing deep submerged terrain/island foundations (< -1.2)
            size = probe_bounds.get("size") if isinstance(probe_bounds, dict) else None
            wide_terrain = isinstance(size, (list, tuple)) and len(size) >= 3 and size[0] > 6.0 and size[2] > 6.0
            ground_defect = ground_gap > 0.35 or (-1.2 < ground_gap < -0.18 and not wide_terrain)
        elif domain == "pixel":
            ground_defect = abs(ground_gap) > 24.0
    edge_clip = bool(probe_res.get("edge_clip_alert", False))
    missing_root = domain == "three" and probe_bounds is None
    hud_leak = domain == "pixel" and bool(probe_res.get("hud_text_errors"))
    sparse_pixel = domain == "pixel" and float(probe_res.get("bg_uniformity_ratio", 0.0)) > 0.90
    nan_draw = domain == "pixel" and int(probe_res.get("nan_draw_calls", 0)) > 0
    web_dom_defect = domain == "web" and (
        bool(probe_res.get("dom_text_errors"))
        or float(probe_res.get("horizontal_overflow", 0.0)) > 24.0
        or probe_res.get("root_children") == 0
        or int(probe_res.get("overlap_count", 0) or 0) > 0
        or int(probe_res.get("clipped_count", 0) or 0) > 0
        or int(probe_res.get("crushed_text_count", 0) or 0) > 0
        or bool(probe_res.get("empty_slots"))
    )
    menu_stuck = domain == "pixel" and float(probe_res.get("menu_vs_play_mae", 99.0)) < 1.5
    occluded = bool(reflection_packet.get("occlusion_alert")) and (last_delta is not None or round_index >= 1)
    noop = last_delta is not None and last_delta < 0.35 and not reflection_packet.get("settled")
    mean_gap = float(reflection_packet.get("mean_gap_rad", 0.0))
    # Web/UI has a natural domain baseline shift vs natural-photo memory oceans; avoid wasting
    # full module rewrites on clean UIs solely because flat-UI entropy != photo entropy.
    stall_hi = 0.90 if domain == "web" else 0.72
    stall_lo = 0.86 if domain == "web" else 0.68
    stalled = round_index >= 1 and (
        (mean_gap > stall_lo and last_delta is not None and last_delta < 1.5)
        or (mean_gap > stall_hi and gap_improvement is not None and gap_improvement < 0.015)
    )
    crit_defects = list((vision_critique or {}).get("defects") or [])
    v_craft_score = float((vision_critique or {}).get("craft_score", 100.0))
    has_vision_craft_defect = any(d.get("severity") == "critical" for d in crit_defects) or (
        v_craft_score < 82.0 and any(d.get("severity") == "major" for d in crit_defects)
    )
    reasons = [
        name
        for name, triggered in (
            ("vision_craft_defect", has_vision_craft_defect),
            ("persistent_occlusion", occluded),
            ("param_noop", noop),
            ("ground_gap_defect", ground_defect),
            ("edge_clip_defect", edge_clip),
            ("missing_subject_root", missing_root),
            ("pixel_menu_stuck", menu_stuck),
            ("hud_text_leak", hud_leak),
            ("sparse_pixel", sparse_pixel),
            ("canvas_nan_draw_calls", nan_draw),
            ("web_dom_defect", web_dom_defect),
            ("gap_stalled", stalled),
        )
        if triggered
    ]

    subject_gap = float(eye_gaps.get("subject", 0.0))
    comp_gap = float(eye_gaps.get("comp", 0.0))
    larger_gaps = sum(float(gap) > subject_gap for gap in eye_gaps.values())
    target: ModuleContract | None = None
    if has_vision_craft_defect and vision_critique and vision_critique.get("primary_target_module_id"):
        target = next((m for m in modules if m.id == vision_critique["primary_target_module_id"]), None)
    if target is None:
        role = modules[0].role
        if web_dom_defect:
            if probe_res.get("empty_slots") and any(m.role == "visual_core" for m in modules):
                role = "visual_core"
            else:
                role = "shell" if any(m.role == "shell" for m in modules) else "app"
        elif hud_leak:
            role = "ui_hud"
        elif sparse_pixel or nan_draw:
            role = "environment"
        elif menu_stuck:
            role = "ui_hud"
        elif missing_root or ground_defect or edge_clip:
            role = "subject"
        elif occluded:
            if domain == "pixel":
                role = "ui_hud" if subject_gap < 0.52 else "subject"
            elif subject_gap >= max(0.75, comp_gap + 0.08):
                role = "subject"
            else:
                role = "materials_fx" if any(m.role == "materials_fx" for m in modules) else "subject"
        elif noop and domain in ("svg", "canvas", "pixel"):
            role = "subject" if "subject" in eye_gaps and larger_gaps == 0 else "environment"
        elif stalled or noop:
            if domain == "web":
                role = "visual_core" if any(m.role == "visual_core" for m in modules) else modules[0].role
            else:
                role = "subject" if "subject" in eye_gaps and larger_gaps < 2 else "environment"
        target = next((m for m in modules if m.role == role), modules[0])
    sight_block = f"\n{(vision_critique or {}).get('sight_summary', '')}" if (vision_critique and vision_critique.get("sight_summary")) else ""
    summary = (
        f"reasons={','.join(reasons)}; mean_gap_rad={reflection_packet.get('mean_gap_rad')}\n"
        f"eye_gaps={json.dumps(eye_gaps)}\n"
        f"ground_gap={ground_gap}; edge_clip_alert={edge_clip}; menu_vs_play_mae={probe_res.get('menu_vs_play_mae')}\n"
        f"hud_text_errors={probe_res.get('hud_text_errors', [])}; nan_draw_calls={probe_res.get('nan_draw_calls', 0)}; "
        f"bg_uniformity_ratio={probe_res.get('bg_uniformity_ratio')}\n"
        f"param_delta_mae={last_delta}; gap_improvement={gap_improvement}\n"
        f"layered_delta={json.dumps(reflection_packet.get('layered_delta') or {})}{sight_block}"
    )
    return {
        "should_trigger": bool(reasons),
        "target_module_id": target.id,
        "target_role": target.role,
        "reasons": reasons,
        "diagnostic_summary": summary,
    }


@dataclass
class _Round:
    index: int
    html: Path
    blueprint: MacroBlueprint
    modules: list[ModuleContract]
    probe: dict[str, Any]
    reflection: dict[str, Any]
    vision_critique: dict[str, Any] | None = None

    def score(self) -> dict[str, Any]:
        out = {**self.reflection, "probe_ok": self.probe.get("ok", True),
               "non_blank": self.probe.get("non_blank", True)}
        if self.vision_critique:
            out["craft_score"] = self.vision_critique.get("craft_score", 100.0)
            out["critical_defect_count"] = self.vision_critique.get("critical_defect_count", 0)
        return out


def encode_image_data_uri(img_path: Path | str) -> str:
    b = Path(img_path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def build_vlm_polish_messages(
    blueprint: MacroBlueprint,
    reflection_packet: dict[str, Any],
    *,
    sheet_image_path: Path | str | None = None,
    multimodal: bool = True,
    probe_res: dict[str, Any] | None = None,
    param_delta_mae: float | None = None,
    rejected_feedback: str | None = None,
    vision_critique: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Construct a short-context final Whole-scene polish request (edits SCENE_PARAMS only!)."""
    prompt_txt = (
        "[VISUALOCEAN_V5_WHOLE_POLISH]\n"
        "You are refining ONLY the short `SCENE_PARAMS` JSON object of an already-assembled scene.\n"
        "Do NOT rewrite any module code. Return ONLY a valid JSON object of parameter updates.\n\n"
        "Make focused incremental adjustments to the 3–6 highest-impact parameters for this round.\n"
        f"Current SCENE_PARAMS:\n{json.dumps(blueprint.scene_params, ensure_ascii=False, indent=2)}\n\n"
        f"Layered outer-skin reflection:\n{reflection_packet.get('outer_skin_cues', '')}\n\n"
        f"Occlusion alert: {reflection_packet.get('occlusion_alert', False)}\n"
        f"Layered deltas: {json.dumps(reflection_packet.get('layered_delta', {}), ensure_ascii=False)}\n"
    )
    if blueprint.domain == "three" and blueprint.scene_params.get("cameraAutoCompose", True):
        prompt_txt += ("cameraAutoCompose is TRUE: do NOT modify cameraPos or cameraTarget; adjust framing "
                       "smoothly via cameraDistMul, cameraYawOffset, cameraPitchOffset, or cameraFov.\n")
    if blueprint.domain == "web":
        prompt_txt += (
            "Web domain CSS-bound params: adjust actual rendered colors/surfaces via "
            "`bgHex`, `midHex`, `fgHex`, `subjectHex`, `cardRadius`, `surfaceMix`, `accentStrength`, `grainAlpha` "
            "(changing only numeric targets like `bgLumaP50` or `warmCool` will not change CSS colors).\n"
        )
    if rejected_feedback:
        prompt_txt += f"{rejected_feedback} Choose a different adjustment.\n"
    if param_delta_mae is not None:
        prompt_txt += f"param_delta_mae={param_delta_mae}\n"
    if probe_res is not None:
        prompt_txt += f"ground_gap={probe_res.get('ground_gap')}; edge_clip_alert={probe_res.get('edge_clip_alert')}\n"
    if "eye_gaps" in reflection_packet:
        prompt_txt += f"eye_gaps={json.dumps(reflection_packet['eye_gaps'])}\n"
    if vision_critique and vision_critique.get("sight_summary"):
        prompt_txt += f"\nProsthetic Eye Sight Report:\n{vision_critique['sight_summary']}\n"
    if multimodal and sheet_image_path and Path(sheet_image_path).exists():
        content: Any = [
            {"type": "text", "text": prompt_txt},
            {"type": "image_url", "image_url": {"url": encode_image_data_uri(sheet_image_path)}},
        ]
    else:
        content = prompt_txt
    return [
        {"role": "system", "content": "Return ONLY a JSON object with bounded updates to SCENE_PARAMS."},
        {"role": "user", "content": content},
    ]


class StandaloneSingleWindowRunner:
    """Silently executes Macro -> Micro (2k-6k isolated) -> Assemble -> Multi-View Reflect."""

    def __init__(
        self,
        chat_fn: Callable[[list[dict[str, Any]]], str],
        *,
        multimodal: bool = True,
        out_root: Path | str = ALPHA11_OUTPUTS_DIR / "standalone_runs",
        semantic_eye: Any | None = None,
        vlm_config: VLMVisionConfig | None = None,
    ) -> None:
        self.chat_fn = chat_fn
        self.multimodal = bool(multimodal)
        self.out_root = Path(out_root)
        self.assembler = DeterministicAssembler()
        self.semantic_eye = semantic_eye
        self.vlm_config = vlm_config

    def _build_micro_messages(
        self,
        bp: MacroBlueprint,
        sub: Any,
        *,
        upstream_contracts: list[dict[str, Any]] | None = None,
        extra_fix: str = "",
    ) -> list[dict[str, Any]]:
        micro_prompt = build_micro_prompt(bp, sub, upstream_contracts=upstream_contracts or None)
        if extra_fix:
            micro_prompt += f"\n\nFIX REQUIRED:\n{extra_fix}"
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "Write clean, self-contained JS module factories strictly following the VisualOcean V5 ABI."},
            {"role": "user", "content": micro_prompt},
        ]
        if self.multimodal and bp.visual_memory_chips and not extra_fix:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": micro_prompt}]
            for chip in bp.visual_memory_chips[:3]:
                cp = chip.get("chip_path")
                if cp and Path(cp).exists():
                    blocks.append({"type": "image_url", "image_url": {"url": encode_image_data_uri(cp)}})
            msgs[1]["content"] = blocks
        return msgs

    def run(
        self,
        task_prompt: str,
        conceive_payload: dict[str, Any],
        *,
        domain: str | None = None,
        run_id: str = "run_001",
        reflect_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        max_polish_rounds: int = 2,
        max_structural_polish_rounds: int = 1,
    ) -> dict[str, Any]:
        run_dir = self.out_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # 1. Macro Pass (0-Token local blueprint)
        bp = build_macro_blueprint(
            task_prompt,
            conceive_payload,
            domain=domain,
            visual_memory_chips=conceive_payload.get("visual_memory_chips"),
            experience_text_hints=conceive_payload.get("experience_text_hints"),
        )
        ordered_subs = sorted(bp.subdomains, key=lambda s: (int(s.layer), s.id))

        # 2. Sequential Micro Pass with Spatial Contract Handoff + Static Syntax Pre-Check
        modules: list[ModuleContract] = []
        upstream_contracts: list[dict[str, Any]] = []
        for sub in ordered_subs:
            accepted: ModuleContract | None = None
            last_val: dict[str, Any] = {"ok": False, "errors": []}
            last_fix = ""
            for _att in range(3):
                msgs = self._build_micro_messages(
                    bp,
                    sub,
                    upstream_contracts=upstream_contracts,
                    extra_fix=last_fix,
                )
                code_str = clean_js_factory(self.chat_fn(msgs))
                cand = ModuleContract(
                    id=sub.id,
                    domain=sub.domain,
                    role=sub.role,
                    units=sub.units,
                    bounds=sub.bounds,
                    origin=[0.0, 0.0, 0.0],
                    pivot=sub.pivot,
                    mount=sub.mount,
                    layer=sub.layer,
                    code=code_str,
                )
                last_val = validate_modules([cand], bp.domain, check_js_syntax=True)
                if last_val["ok"]:
                    accepted = cand
                    break
                last_fix = (
                    f"Previous module failed static ABI/syntax validation: {last_val['errors']}. "
                    "Return ONE valid JS arrow factory expression implementing { init(ctx), update(dt, ctx), dispose(ctx) } with NO requestAnimationFrame."
                )
            if accepted is None:
                return {"ok": False, "stage": "micro_validation", "module_id": sub.id, "details": last_val}
            modules.append(accepted)
            upstream_contracts.append(extract_module_spatial_contract(accepted))

        # 3. Deterministic Assembly + Targeted Runtime Repair
        r0_html = run_dir / "artifact_r0.html"
        probe_res: dict[str, Any] | None = None
        for fix_try in range(1, 4):
            asm = self.assembler.assemble(bp, modules, out_html=r0_html)
            if not asm["ok"]:
                return {"ok": False, "stage": "assembly_validation", "details": asm}
            probe_res = self._probe(bp.domain, r0_html, run_dir / f"probe_r0_try{fix_try}")
            js_errs = list(probe_res.get("js_errors") or [])
            ok_probe = bool(probe_res.get("ok"))
            if ok_probe and bp.domain == "pixel" and float(probe_res.get("menu_vs_play_mae", 0.0)) < 1.5:
                ok_probe = False
                js_errs.append(f"Pixel game stayed on menu (menu_vs_play_mae={probe_res.get('menu_vs_play_mae')})")
                probe_res["ok"] = False
                probe_res["js_errors"] = js_errs
            if ok_probe or fix_try == 3:
                break

            faulty_ids = locate_faulty_module_ids(r0_html, js_errs, modules)
            err_summary = "; ".join(js_errs) if js_errs else "Rendered frame failed visibility check"
            repaired: list[ModuleContract] = []
            repaired_contracts: list[dict[str, Any]] = []
            for sub, cur_m in zip(ordered_subs, modules):
                if sub.id not in faulty_ids:
                    repaired.append(cur_m)
                    repaired_contracts.append(extract_module_spatial_contract(cur_m))
                    continue
                fix_prompt = (
                    f"Assembled scene failed headless browser probe:\n{err_summary}\n\n"
                    f"Previous `{sub.id}` factory:\n```js\n{cur_m.code[:8000]}\n```\n"
                    "Fix the exact syntax/runtime/visibility defect cleanly."
                )
                msgs = self._build_micro_messages(
                    bp,
                    sub,
                    upstream_contracts=repaired_contracts,
                    extra_fix=fix_prompt,
                )
                code_str = clean_js_factory(self.chat_fn(msgs))
                cand = replace(cur_m, code=code_str)
                val = validate_modules([cand], bp.domain, check_js_syntax=True)
                chosen = cand if val["ok"] else cur_m
                repaired.append(chosen)
                repaired_contracts.append(extract_module_spatial_contract(chosen))
            modules = repaired

        assert probe_res is not None
        out_html = run_dir / "artifact.html"
        reflections: list[dict[str, Any]] = []
        param_delta_history: list[float] = []
        structural_events: list[dict[str, Any]] = []
        best_round: _Round | None = None

        # 4. Two-Tier Polish Loop (Param-Only + Bounded Targeted Single-Module Structural Polish)
        if reflect_fn is not None and probe_res.get("ok"):
            cur_html = r0_html
            cur_probe = probe_res
            prev_main_png: str | None = None
            no_improve = 0
            last_rejection_note: str | None = None
            r0_gap: float | None = None

            for pr in range(0, max_polish_rounds + 1):
                ref = reflect_fn(cur_probe)
                reflections.append(ref)
                if r0_gap is None and "mean_gap_rad" in ref:
                    r0_gap = float(ref["mean_gap_rad"])
                cur_main_png = (cur_probe.get("view_paths") or {}).get("main_34")
                if prev_main_png and cur_main_png and Path(prev_main_png).exists() and Path(cur_main_png).exists():
                    param_delta_history.append(compute_frame_delta_mae(prev_main_png, cur_main_png))

                cur_critique: dict[str, Any] | None = None
                if cur_main_png and Path(cur_main_png).exists():
                    cur_critique = critique_render(
                        domain=bp.domain,
                        task_prompt=task_prompt,
                        probe_res=cur_probe,
                        main_image_path=cur_main_png,
                        interacted_image_path=(cur_probe.get("view_paths") or {}).get("interacted"),
                        subject_crop_path=(cur_probe.get("view_paths") or {}).get("subject_crop"),
                        layered_stats=ref.get("actual_layered"),
                        semantic_eye=self.semantic_eye,
                        module_ids=[m.id for m in modules],
                        vlm_config=self.vlm_config,
                    )
                cand_round = _Round(
                    index=pr,
                    html=cur_html,
                    blueprint=replace(bp, scene_params=dict(bp.scene_params)),
                    modules=list(modules),
                    probe=cur_probe,
                    reflection=ref,
                    vision_critique=cur_critique,
                )
                is_better, sig_prog, sel_reason = select_better_candidate(
                    best_round.score() if best_round is not None else None,
                    cand_round.score(),
                )
                if is_better:
                    best_round = cand_round
                    last_rejection_note = None
                elif best_round is not None:
                    last_rejection_note = polish_rejection_note(sel_reason, ref, best_round.reflection)
                    cur_html, cur_probe, ref = best_round.html, best_round.probe, best_round.reflection
                    bp.scene_params = dict(best_round.blueprint.scene_params)
                prev_main_png = (cur_probe.get("view_paths") or {}).get("main_34")
                if sig_prog:
                    no_improve = 0
                else:
                    no_improve += 1

                if ref.get("settled") or no_improve >= 2 or pr >= max_polish_rounds:
                    break

                sheet = cur_probe.get("sheet_path") or prev_main_png
                last_delta = param_delta_history[-1] if param_delta_history else None
                p_msgs = build_vlm_polish_messages(
                    bp,
                    ref,
                    sheet_image_path=sheet,
                    multimodal=self.multimodal,
                    probe_res=cur_probe,
                    param_delta_mae=last_delta,
                    rejected_feedback=last_rejection_note,
                    vision_critique=best_round.vision_critique if best_round is not None else cur_critique,
                )
                raw_patch = self.chat_fn(p_msgs)
                try:
                    j0 = raw_patch.find("{")
                    j1 = raw_patch.rfind("}")
                    raw_updates = json.loads(raw_patch[j0 : j1 + 1]) if (j0 >= 0 and j1 > j0) else {}
                except Exception:
                    break
                updates = sanitize_scene_params_patch(raw_updates if isinstance(raw_updates, dict) else {}, bp.domain,
                                                      current_params=bp.scene_params)
                if not updates:
                    break
                bp.scene_params.update(updates)
                next_html = run_dir / f"artifact_r{pr + 1}.html"
                html_new = patch_scene_params(cur_html.read_text(encoding="utf-8"), updates)
                next_html.write_text(html_new, encoding="utf-8")
                next_probe = self._probe(bp.domain, next_html, run_dir / f"probe_r{pr + 1}")
                if not next_probe.get("ok"):
                    break
                cur_html = next_html
                cur_probe = next_probe

            # Bounded Targeted Single-Module Surgical Repair (up to max_structural_polish_rounds)
            for sp_idx in range(max(0, int(max_structural_polish_rounds))):
                if best_round is None:
                    break
                cur_crit_cnt = int((best_round.vision_critique or {}).get("critical_defect_count", 0))
                if best_round.reflection.get("settled") and cur_crit_cnt == 0:
                    break
                best_gap_val = float(best_round.reflection.get("mean_gap_rad", 0.0))
                gap_imp = round(r0_gap - best_gap_val, 4) if r0_gap is not None else None
                diag = diagnose_structural_polish_target(
                    bp.domain,
                    best_round.probe,
                    best_round.reflection,
                    param_delta_history,
                    best_round.modules,
                    round_index=max(1, len(reflections) - 1),
                    gap_improvement=gap_imp,
                    vision_critique=best_round.vision_critique,
                )
                if not diag["should_trigger"]:
                    break
                target_id = diag["target_module_id"]
                target_sub = next((s for s in ordered_subs if s.id == target_id), ordered_subs[0])
                target_mod = next((m for m in best_round.modules if m.id == target_id), best_round.modules[0])
                up_contracts = [
                    extract_module_spatial_contract(m)
                    for m in best_round.modules
                    if int(m.layer) < int(target_mod.layer)
                ]
                sp_prompt = build_structural_polish_prompt(
                    best_round.blueprint,
                    target_sub,
                    target_mod.code,
                    diag["diagnostic_summary"],
                    upstream_contracts=up_contracts or None,
                )
                sp_msgs = [
                    {"role": "system", "content": "Return ONLY ONE valid replacement JavaScript module factory expression strictly following the VisualOcean V5 ABI."},
                    {"role": "user", "content": sp_prompt},
                ]
                new_code = clean_js_factory(self.chat_fn(sp_msgs))
                new_mod = replace(target_mod, code=new_code)
                val = validate_modules([new_mod], bp.domain, check_js_syntax=True)
                ev: dict[str, Any] = {
                    "round": sp_idx + 1,
                    "target_module_id": target_id,
                    "target_role": diag["target_role"],
                    "reasons": diag["reasons"],
                    "valid": val["ok"],
                    "accepted": False,
                }
                if val["ok"]:
                    new_modules = [new_mod if m.id == target_id else m for m in best_round.modules]
                    struct_html = run_dir / f"artifact_struct_{sp_idx + 1}.html"
                    asm_s = self.assembler.assemble(best_round.blueprint, new_modules, out_html=struct_html)
                    if asm_s["ok"]:
                        struct_probe = self._probe(bp.domain, struct_html, run_dir / f"probe_struct_{sp_idx + 1}")
                        ev["probe_ok"] = bool(struct_probe.get("ok"))
                        if struct_probe.get("ok"):
                            struct_ref = reflect_fn(struct_probe)
                            reflections.append(struct_ref)
                            sp_main_p = (struct_probe.get("view_paths") or {}).get("main_34")
                            sp_crit = (
                                critique_render(
                                    domain=bp.domain,
                                    task_prompt=task_prompt,
                                    probe_res=struct_probe,
                                    main_image_path=sp_main_p,
                                    interacted_image_path=(struct_probe.get("view_paths") or {}).get("interacted"),
                                    subject_crop_path=(struct_probe.get("view_paths") or {}).get("subject_crop"),
                                    layered_stats=struct_ref.get("actual_layered"),
                                    semantic_eye=self.semantic_eye,
                                    module_ids=[m.id for m in new_modules],
                                    vlm_config=self.vlm_config,
                                )
                                if (sp_main_p and Path(sp_main_p).exists())
                                else None
                            )
                            struct_round = _Round(
                                index=len(reflections) - 1,
                                html=struct_html,
                                blueprint=best_round.blueprint,
                                modules=new_modules,
                                probe=struct_probe,
                                reflection=struct_ref,
                                vision_critique=sp_crit,
                            )
                            is_better, _sig, sel_reason = select_better_candidate(
                                best_round.score(),
                                struct_round.score(),
                            )
                            ev["selection_reason"] = sel_reason
                            ev["new_mean_gap_rad"] = struct_ref.get("mean_gap_rad")
                            ev["new_craft_score"] = (sp_crit or {}).get("craft_score")
                            ev["new_occlusion_alert"] = struct_ref.get("occlusion_alert")
                            if is_better:
                                best_round = struct_round
                                ev["accepted"] = True
                structural_events.append(ev)
                if not ev["accepted"]:
                    break

        final_html_src = best_round.html if best_round is not None else r0_html
        final_probe = best_round.probe if best_round is not None else probe_res
        if final_html_src.exists() and final_html_src.resolve() != out_html.resolve():
            shutil.copy2(final_html_src, out_html)

        return {
            "ok": bool(final_probe.get("ok")),
            "artifact_html": str(out_html),
            "domain": bp.domain,
            "probe": final_probe,
            "reflections": reflections,
            "selected_round": best_round.index if best_round is not None else 0,
            "param_delta_history": param_delta_history,
            "structural_polish": structural_events,
        }

    @staticmethod
    def _probe(domain: str, html_path: Path, out_dir: Path) -> dict[str, Any]:
        if domain == "three":
            return probe_3d_multiview(html_path, out_dir)
        if domain == "pixel":
            return probe_pixel_game(html_path, out_dir)
        if domain == "web":
            return probe_web_app(html_path, out_dir)
        return probe_2d_canvas_or_svg(html_path, out_dir)
