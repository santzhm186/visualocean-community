"""VisualOcean V5.0 (Alpha 1.1) — Item 5: Built-in "Macro -> Micro -> Whole" Multi-Scale Visual Planner.

Implements human artist zoom-in/zoom-out creation rhythm without brittle per-task templates:
  1. Macro Pass (0-Token): Local `V5AestheticBlackBox` produces ~15 lines of 4-layer physical
     coordinates (`subject / foreground / midground / background`) + initial `SCENE_PARAMS`
     + subdomain decomposition plan (`subject`, `environment`, `materials_fx`, optional `ui_hud`).
  2. Micro Pass (Independent 2k-6k short-context calls): Each subdomain module implements a
     strict, domain-general ABI (`init(ctx)` / `update(dt, ctx)` / `dispose(ctx)`) with declared
     `units / bounds / pivot / mount / layer` and NO internal `requestAnimationFrame`. Each module
     can be rendered in an isolated zoom-in preview harness for 7-eye local inspection.
  3. Whole Assembly & Param-Only Polish: `DeterministicAssembler` validates module contracts
     statically, stitches finalized modules into ONE self-contained runnable HTML5 file (offline
     Three.js r128 UMD for 3D, zero CDN), exposes `window.__voCamera`, `window.__voProbe`, and
     `window.SCENE_PARAMS`. Final whole-scene reflection patches ONLY the short `SCENE_PARAMS`
     JSON block — never rewriting 500+ lines of settled local details.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .contracts import ALPHA10_THREE_JS, ModuleContract, inline_three_source

VALID_DOMAINS = ("three", "canvas", "svg", "pixel", "web")
VALID_UNITS = ("normalized", "pixel", "world", "tile")
VALID_ROLES = ("subject", "environment", "materials_fx", "ui_hud", "app", "shell", "visual_core", "detail_layer")
ROLE_LINE_BUDGETS = {
    "environment": "140-240",
    "subject": "170-260",
    "materials_fx": "70-130",
    "ui_hud": "70-130",
    "app": "180-340",
    "shell": "140-230",
    "visual_core": "180-280",
    "detail_layer": "120-210",
}

_SCENE_PARAMS_START = "/*__VO_SCENE_PARAMS_START__*/"
_SCENE_PARAMS_END = "/*__VO_SCENE_PARAMS_END__*/"


@dataclass
class SubdomainPlan:
    id: str
    role: str
    domain: str
    units: str
    bounds: list[float]
    pivot: list[float]
    mount: str
    layer: int
    focus_layers: list[str]
    target_lines_hint: str = "60-120"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MacroBlueprint:
    task_prompt: str
    domain: str
    width: int
    height: int
    outer_skin_cues: str
    layered_target: dict[str, Any]
    scene_params: dict[str, Any]
    subdomains: list[SubdomainPlan]
    visual_memory_chips: list[dict[str, Any]] = field(default_factory=list)
    experience_text_hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["subdomains"] = [s.to_dict() for s in self.subdomains]
        return d


def infer_domain_from_prompt(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("three.js", "threejs", "webgl", "3d", "立体", "三维")):
        return "three"
    if any(k in low for k in ("svg", "矢量", "<svg")):
        return "svg"
    if any(k in low for k in ("像素", "pixel", "恶魔城", "metroidvania", "关卡", "游戏", "platformer", "game")):
        return "pixel"
    if any(k in low for k in ("网页", "主页", "个人网", "website", "portfolio", "ppt", "幻灯片", "演示文稿",
                              "slide", "轮盘", "转盘", "wheel", "app", "应用", "页面", "dashboard")):
        return "web"
    return "canvas"


def _hex_rgb(hx: str) -> tuple[int, int, int]:
    digits = hx[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return int(digits[:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)


def _hex_luma(hx: str) -> float:
    r, g, b = _hex_rgb(hx)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) * 100.0 / 255.0


def _adjust_hex_to_luma(hx: str, target_luma: float, max_tol: float = 18.0) -> str:
    current = _hex_luma(hx)
    target = max(14.0, min(82.0, target_luma))
    if abs(current - target) <= max_tol and 14.0 <= current <= 82.0:
        return hx
    # Leave half an RGB quantization step of clearance at each display limit.
    target = max(14.2, min(81.8, target))
    endpoint = 255 if current < target else 0
    denom = endpoint * 100.0 / 255.0 - current
    if abs(denom) < 1e-6:
        return hx
    fraction = max(0.0, min(1.0, (target - current) / denom))
    return "#" + "".join(f"{max(0, min(255, round(v + fraction * (endpoint - v)))):02x}" for v in _hex_rgb(hx))


def _default_scene_params_from_layered(
    layered_target: dict[str, Any],
    domain: str,
    outer_skin_cues: str = "",
) -> dict[str, Any]:
    layers = (layered_target or {}).get("layers") or {}

    # Parse endogenous composition & spatial coordinates emitted by Yihai's comp_eye / space_eye
    cue_pal: list[str] = []
    cue_lum: float | None = None
    cue_wc: float = 0.0
    cue_focal: list[float] = [0.50, 0.46]
    cue_neg_space: float = 0.35
    cue_horizon_y: float = 0.42
    cue_lr_sym: float = 0.25
    cue_depth_spread: float = 0.55
    cue_azim_sign: float = 1.0
    if outer_skin_cues:
        m_p = re.search(r"palette=\[([^\]]+)\]", outer_skin_cues)
        if m_p:
            cue_pal = [x.strip().strip("'\"") for x in m_p.group(1).split(",") if x.strip().strip("'\"").startswith("#")]
        m_l = re.search(r"mean_luminance=([0-9.]+)/100", outer_skin_cues)
        if m_l:
            cue_lum = float(m_l.group(1))
        m_w = re.search(r"warm_cool=([+-]?[0-9.]+)", outer_skin_cues)
        if m_w:
            cue_wc = float(m_w.group(1))
        m_f = re.search(r"focal=\(([0-9.]+),\s*([0-9.]+)\)", outer_skin_cues)
        if m_f:
            cue_focal = [round(float(m_f.group(1)), 3), round(float(m_f.group(2)), 3)]
        m_ns = re.search(r"negative_space=([0-9.]+)%", outer_skin_cues)
        if m_ns:
            cue_neg_space = round(float(m_ns.group(1)) / 100.0, 3)
        m_hy = re.search(r"horizon_y=([0-9.]+)", outer_skin_cues)
        if m_hy:
            cue_horizon_y = round(float(m_hy.group(1)), 3)
        m_sym = re.search(r"lr_symmetry=([+-]?[0-9.]+)", outer_skin_cues)
        if m_sym:
            cue_lr_sym = round(float(m_sym.group(1)), 3)
        m_ds = re.search(r"depth_spread=([0-9.]+)", outer_skin_cues)
        if m_ds:
            cue_depth_spread = round(float(m_ds.group(1)), 3)
        m_nq = re.search(r"nearest=([a-z-]+)", outer_skin_cues)
        if m_nq and "right" in m_nq.group(1):
            cue_azim_sign = -1.0

    def _pick_hex(layer_key: str, target: float, pal_idx: int, fallback: str) -> str:
        pal = (layers.get(layer_key) or {}).get("chromatic_palette") or []
        candidates = [hx for hx in pal[:4] if isinstance(hx, str) and re.fullmatch(r"#(?:[0-9a-fA-F]{3}){1,2}", hx)]
        if candidates:
            hx = min(candidates, key=lambda candidate: abs(_hex_luma(candidate) - target))
        else:
            hx = cue_pal[pal_idx % len(cue_pal)] if cue_pal else fallback
            if not re.fullmatch(r"#(?:[0-9a-fA-F]{3}){1,2}", hx):
                hx = fallback
        return _adjust_hex_to_luma(hx, target)

    def _clamp_human_luma(val: float) -> float:
        # Keep perceptual luminance inside a human-eye-legible display window [14, 82]
        return round(max(14.0, min(82.0, float(val))), 1)

    def _pick_luma(layer_key: str, fallback: float) -> float:
        ld = layers.get(layer_key) or {}
        if "p50_luminance" in ld:
            return _clamp_human_luma(float(ld["p50_luminance"]))
        if cue_lum is not None:
            return _clamp_human_luma(cue_lum)
        return _clamp_human_luma(fallback)

    bg_luma = _pick_luma("background", 55.0)
    mid_luma = _pick_luma("midground", 45.0)
    fg_luma = _pick_luma("foreground", 35.0)
    sub_luma = _pick_luma("subject", 60.0)
    bg_hex = _pick_hex("background", bg_luma, 0, "#4a6fa5")
    mid_hex = _pick_hex("midground", mid_luma, 1, "#6a8e7f")
    fg_hex = _pick_hex("foreground", fg_luma, 2, "#3e4a47")
    sub_hex = _pick_hex("subject", sub_luma, 3, "#e0a96d")
    avg_luma = 0.45 * bg_luma + 0.35 * mid_luma + 0.20 * fg_luma

    # Domain-Aware Aesthetic Translator (Dual-Track Decoupling):
    # Preserve the character's luminance polarity, warmth & hue skeleton while ensuring clean
    # figure-ground separation and hero prominence across UI and vector illustration domains.
    if domain in ("web", "svg", "canvas"):
        bg_actual_l = _hex_luma(bg_hex)
        sub_actual_l = _hex_luma(sub_hex)
        if abs(sub_actual_l - bg_actual_l) < 22.0:
            sep_target = min(80.0, bg_actual_l + 32.0) if bg_actual_l < 48.0 else max(18.0, bg_actual_l - 32.0)
            sub_hex = _adjust_hex_to_luma(sub_hex, sep_target, max_tol=4.0)
            sub_luma = round(_hex_luma(sub_hex), 1)

    sub_share = float((layered_target or {}).get("subject_area_share") or 0.0)
    if sub_share <= 0.005:
        sub_share = float((layers.get("subject") or {}).get("pixel_share") or 0.14)
    if domain in ("svg", "canvas"):
        # Natural-landscape oceans often have tiny subjects (~6%); keep vector heroes prominent (24-42%)
        sub_share = max(0.24, sub_share)
    sub_share = round(max(0.06, min(0.42, sub_share)), 3)

    raw_grain = min(0.10, max(0.0, round(float((layers.get("midground") or {}).get("fine_grain_rms", 0.02)) * 2.0, 3)))
    if domain == "web":
        # Keep UI tactile without dumping photographic mud/noise onto crisp typography
        raw_grain = min(0.024, round(raw_grain * 0.40, 3))

    params: dict[str, Any] = {
        "bgHex": bg_hex,
        "midHex": mid_hex,
        "fgHex": fg_hex,
        "subjectHex": sub_hex,
        "bgLumaP50": bg_luma,
        "midLumaP50": mid_luma,
        "fgLumaP50": fg_luma,
        "subjectLumaP50": sub_luma,
        "warmCool": round(float((layers.get("midground") or {}).get("warm_cool_index", cue_wc)), 2),
        "grainAlpha": raw_grain,
        "compSubjectShare": sub_share,
        "compNegativeSpace": cue_neg_space,
        "compHorizonY": cue_horizon_y,
        "compFocal": cue_focal,
        "compSymmetry": cue_lr_sym,
        "compDepthSpread": cue_depth_spread,
        "compAzimuthSign": cue_azim_sign,
    }
    if domain == "three":
        # Map human-eye-legible luminance [14..82] smoothly onto 3D lighting & exposure
        lum_scale = max(0.0, min(1.0, (avg_luma - 14.0) / 68.0))
        fov_deg = int(round(36.0 + 14.0 * max(0.0, min(1.0, cue_depth_spread))))
        params.update(
            {
                "cameraPos": [6.5, 4.2, 8.2],
                "cameraTarget": [0.0, 1.2, 0.0],
                "cameraAutoCompose": True,
                "cameraFov": fov_deg,
                "cameraDistMul": 1.0,
                "cameraYawOffset": 0.0,
                "cameraPitchOffset": 0.0,
                "fogDensity": round(0.007 if avg_luma >= 42 else 0.010, 4),
                "ambientIntensity": round(0.18 + 0.34 * lum_scale, 2),
                "sunIntensity": round(0.45 + 0.65 * lum_scale, 2),
                "sunPos": [10.0, 16.0, 8.0],
                "exposure": round(0.62 + 0.48 * lum_scale, 2),
            }
        )
    elif domain == "pixel":
        params.update(
            {
                "tileSize": 24,
                "gravity": 980,
                "cameraLeadX": 60,
                "ambientTintAlpha": 0.14,
            }
        )
    elif domain == "web":
        params.update({"cardRadius": 14, "surfaceMix": 0.45, "accentStrength": 0.90,
                       "layoutDensity": round(max(0.20, min(0.90, 1.0 - cue_neg_space)), 2)})
    return params


def build_macro_blueprint(
    task_prompt: str,
    conceive_payload: dict[str, Any],
    *,
    domain: str | None = None,
    width: int = 960,
    height: int = 600,
    visual_memory_chips: list[dict[str, Any]] | None = None,
    experience_text_hints: list[str] | None = None,
    web_single_module: bool = False,
) -> MacroBlueprint:
    """Zero-token Macro Pass: builds 4-layer visual blueprint & subdomain ABI plan from local blackbox."""
    dom = domain if domain in VALID_DOMAINS else infer_domain_from_prompt(task_prompt)
    layered_target = conceive_payload.get("layered_target") or {}
    cues = str(conceive_payload.get("outer_skin_cues") or "")
    scene_params = _default_scene_params_from_layered(layered_target, dom, outer_skin_cues=cues)

    if dom == "three":
        subs = [
            SubdomainPlan("mod_environment", "environment", "three", "world", [-90, 0, 180, 40, 180], [0, 0, 0], "scene", 0, ["background", "midground", "foreground"]),
            SubdomainPlan("mod_subject", "subject", "three", "world", [-2.5, 0, 5.0, 4.0, 5.0], [0, 0, 0], "scene", 1, ["subject"]),
            SubdomainPlan("mod_materials_fx", "materials_fx", "three", "world", [-45, 0, 90, 24, 90], [0, 0, 0], "scene", 2, ["midground", "background"]),
        ]
    elif dom == "pixel":
        subs = [
            SubdomainPlan("mod_environment", "environment", "pixel", "tile", [0, 0, 120, 25, 0], [0, 0, 0], "stage", 0, ["background", "midground", "foreground"]),
            SubdomainPlan("mod_subject", "subject", "pixel", "pixel", [0, 0, 48, 64, 0], [24, 64, 0], "stage", 1, ["subject"]),
            SubdomainPlan("mod_ui_hud", "ui_hud", "pixel", "pixel", [0, 0, width, height, 0], [0, 0, 0], "stage", 2, ["subject", "background"]),
        ]
    elif dom == "web":
        if web_single_module:
            subs = [SubdomainPlan("mod_app", "app", "web", "pixel", [0, 0, width, height, 0], [0, 0, 0],
                                  "stage", 0, ["background", "midground", "foreground", "subject"])]
        else:
            # True 3-stage "Macro + Shell + Composable Visual Craft" decomposition so even small models
            # dedicate 100% of each module's line/attention budget to layout, centerpiece artwork, and details.
            subs = [
                SubdomainPlan("mod_shell", "shell", "web", "pixel", [0, 0, width, height, 0], [0, 0, 0],
                              "stage", 0, ["background", "midground"]),
                SubdomainPlan("mod_visual_core", "visual_core", "web", "pixel", [0, 0, width, height, 0], [0, 0, 0],
                              "stage", 1, ["subject", "foreground"]),
                SubdomainPlan("mod_detail_layer", "detail_layer", "web", "pixel", [0, 0, width, height, 0], [0, 0, 0],
                              "stage", 2, ["foreground", "subject"]),
            ]
    elif dom == "svg":
        subs = [
            SubdomainPlan("mod_environment", "environment", "svg", "pixel", [0, 0, width, height, 0], [0, 0, 0], "stage", 0, ["background", "midground", "foreground"]),
            SubdomainPlan("mod_subject", "subject", "svg", "pixel", [width * 0.25, height * 0.2, width * 0.5, height * 0.6, 0], [width * 0.5, height * 0.5, 0], "stage", 1, ["subject"]),
            SubdomainPlan("mod_materials_fx", "materials_fx", "svg", "pixel", [0, 0, width, height, 0], [0, 0, 0], "stage", 2, ["foreground"]),
        ]
    else:
        subs = [
            SubdomainPlan("mod_environment", "environment", "canvas", "pixel", [0, 0, width, height, 0], [0, 0, 0], "stage", 0, ["background", "midground", "foreground"]),
            SubdomainPlan("mod_subject", "subject", "canvas", "pixel", [width * 0.25, height * 0.2, width * 0.5, height * 0.6, 0], [width * 0.5, height * 0.5, 0], "stage", 1, ["subject"]),
            SubdomainPlan("mod_materials_fx", "materials_fx", "canvas", "pixel", [0, 0, width, height, 0], [0, 0, 0], "stage", 2, ["foreground"]),
        ]

    for sub in subs:
        sub.target_lines_hint = ROLE_LINE_BUDGETS[sub.role]

    return MacroBlueprint(
        task_prompt=task_prompt,
        domain=dom,
        width=width,
        height=height,
        outer_skin_cues=cues,
        layered_target=layered_target,
        scene_params=scene_params,
        subdomains=subs,
        visual_memory_chips=list(visual_memory_chips or []),
        experience_text_hints=list(experience_text_hints or []),
    )


def build_micro_prompt(
    blueprint: MacroBlueprint, sub: SubdomainPlan, *, upstream_contracts: list[dict[str, Any]] | None = None
) -> str:
    """Build a compact (2k-6k token budget) self-contained Micro Pass prompt for one subdomain."""
    layers = (blueprint.layered_target or {}).get("layers") or {}
    focus_lines = []
    for fk in sub.focus_layers:
        if fk in layers:
            ld = layers[fk]
            focus_lines.append(
                f"  - {fk}: palette={ld.get('chromatic_palette') or 'achromatic'}, "
                f"luma(p10/p50/p90)={ld.get('p10_luminance')}/{ld.get('p50_luminance')}/{ld.get('p90_luminance')}, "
                f"chroma={ld.get('mean_chroma')}, edge={ld.get('edge_sharpness')}, grain={ld.get('fine_grain_rms')}"
            )
    hints_str = ""
    if blueprint.experience_text_hints:
        hints_str = "\nCharacter endogenous imagery cues:\n- " + "\n- ".join(blueprint.experience_text_hints[:4])

    shared_host_rule = ("Use the host animation clock and mount widgets inside ctx.root."
                        if blueprint.domain == "web" else
                        "NEVER call `requestAnimationFrame` or create your own renderer/canvas/svg — use the shared `ctx`.")
    abi_note = (
        "Return ONLY a single JavaScript factory function expression (no markdown fences needed, or inside ```js) "
        f"that creates module `{sub.id}` implementing:\n"
        "  `{ init(ctx) {}, update(dt, ctx) {}, dispose(ctx) {} }`\n"
        "Strict ABI rules:\n"
        f"  1. {shared_host_rule}\n"
        "  2. Read palette/lighting values from `ctx.params` (`window.SCENE_PARAMS`).\n"
        "  3. Respect explicit `units=" + sub.units + "`, `bounds=" + str(sub.bounds) + "`, `pivot=" + str(sub.pivot) + "`.\n"
        f"  4. Aim for {sub.target_lines_hint} lines and derive module detail from its target layer measurements.\n"
    )
    if blueprint.domain == "three":
        abi_note += (
            "  5. For Three.js: attach meshes to `ctx.scene` inside a named `THREE.Group`; "
            "if `role === 'subject'`, assign `ctx.subjectRoot = group` so multi-view close-up & bounding-box probes lock onto it!\n"
            "  6. Host already provides `ctx.sun` (DirectionalLight) and `ctx.amb` (AmbientLight) with ACESFilmicToneMapping — "
            "tune `ctx.sun`/`ctx.amb` color & intensity instead of adding duplicate bright directional/ambient lights that blow out to white!\n"
            "  7. Host owns `ctx.camera` framing, multi-view probes, and pointer drag-orbit — NEVER mutate `ctx.camera.position` or call `ctx.camera.lookAt(...)` "
            "(reading `ctx.camera.position` e.g. to center a sky dome is allowed).\n"
        )
    elif blueprint.domain == "web":
        abi_note += (
            "  5. Mount semantic HTML into `ctx.root` (960x600, zero horizontal overflow, zero element overlap, zero hidden clipping). "
            "Each module gets its own scoped `ctx.styleEl` (never clobbers other modules; you can also call `ctx.addStyle(id, css)`).\n"
            "  6. Multi-module Web Composition Protocol: `mod_shell` creates the layout grid, controls & state, and registers named empty visual containers via "
            "`ctx.registerSlot('slotName', el)` + communicates via `ctx.bus.on/emit(event, payload)` and `ctx.state`; "
            "downstream `mod_visual_core` & `mod_detail_layer` mount high-craft SVG/Canvas artwork and rich detail components into `ctx.getSlot('slotName')`.\n"
            "  7. Bind ALL colors, surfaces, borders, radii & spacing to live host CSS variables: "
            "`var(--vo-bg)`, `var(--vo-mid)`, `var(--vo-fg)`, `var(--vo-sub)`, `var(--vo-accent)`, `var(--vo-accent-soft)`, `var(--vo-accent-ink)`, "
            "`var(--vo-surface)`, `var(--vo-surface-2)`, `var(--vo-ink)`, `var(--vo-ink-muted)`, `var(--vo-border)`, `var(--vo-radius)`, `var(--vo-shadow)`, `var(--vo-pad)`, `var(--vo-gap)`. "
            "For canvas/SVG widgets implement `onParamsChange(params, ctx)` to repaint live. Strictly offline (zero CDN/external URLs).\n"
        )
    elif blueprint.domain == "svg":
        abi_note += (
            "  5. Append SVG elements to `ctx.layerGroup` via `document.createElementNS('http://www.w3.org/2000/svg', ...)`. "
            "Put shared `<linearGradient>`, `<radialGradient>`, and `<clipPath>` elements into `ctx.defs` (always clip internal surface bands/details cleanly inside parent silhouettes!). "
            "Use `ctx.frontOverlay` (optional foreground layer above `mod_subject`) ONLY for genuine foreground depth elements that pass in front of background bodies while keeping the subject unobstructed. "
            'Use the SVG attribute transform="translate(x, y) rotate(deg) scale(s)". Never use CSS translateX() or translateY(). '
            "Use filled layered translucent vector geometry and multi-stop gradients (never bare 1px wireframes for volumetric bands/forms). "
            "Express `ctx.params` (`bgHex`, `midHex`, `fgHex`, `subjectHex`) through tonal backdrop gradients, atmospheric lighting, and palette harmony while preserving strong figure-ground contrast and natural local colors on recognizable subjects.\n"
        )
    elif blueprint.domain == "pixel":
        abi_note += (
            "  5. For Pixel Game: draw onto `ctx.g` (`imageSmoothingEnabled = false`), share state via `ctx.state` (`mode: 'menu'|'play'`, `keys`, `player`, `camera`).\n"
            "  6. Use ctx.params.bgLumaP50 and ctx.params.bgHex for the background. Draw HUD labels with ctx.g.fillText().\n"
            "  7. ctx.state.keys is ALWAYS the keyboard input map ({ ArrowRight: true, ... }). Never use it as an inventory counter. "
            "Use ctx.state.keyCount, ctx.state.hasKey, ctx.state.relicCount, ctx.state.score or ctx.state.hp. Never pass objects, undefined or NaN to fillText.\n"
            "  8. ctx.state.camera is an object { x, y }. Read cam.x / cam.y for parallax. Multiplying cam * factor yields NaN.\n"
            "  9. Give platforms, hazards and the hero a luminance difference >= 12 against bgHex or crisp lit top-edge trim, even when bgLumaP50 <= 22.\n"
        )
    else:
        abi_note += "  5. For 2D Canvas: draw onto `ctx.g` (width=`ctx.width`, height=`ctx.height`).\n"

    abi_note += (
        "Shared spatial protocol: ctx.stage starts with groundY, waterY, horizonNorm (0..1), "
        "horizonY (pixels in 2D/SVG/Pixel, normalized 0..1 in 3D), focalX/focalY (pixels in 2D/SVG/Pixel, normalized in 3D), "
        "symmetryBias, negativeSpace, safeRadius, forwardDir ([dx,0,dz] world forward travel vector), motionSpeed, "
        "surfaceOwned, subjectBounds and noDrawZones. "
        "Use ctx.anchors via ctx.registerAnchor(name, value) and ctx.getAnchor(name, fallback). "
        "Query elevation with ctx.getGroundY(x, z). In 3D, call ctx.alignForward(object3D, localForwardVec) "
        "(e.g. localForwardVec=[1,0,0] if built facing +X, or [0,0,-1] if built facing -Z) to rotate any subject/prop "
        "so its local forward axis aligns EXACTLY with ctx.stage.forwardDir (zero sideways drift or backward travel!). "
        "ctx.palette provides luma(hex) (0..1), contrastText(bgHex), mix(a, b, t) and withAlpha(hex, a). "
        "Read live ctx.params in update(dt, ctx) and optionally implement onParamsChange(params, ctx) to update cached rendering resources immediately.\n"
        "compHorizonY controls visual balance / sky-ground split. Never draw a solid floor bar when there is no floor. "
        "compFocal is the normalized focus, compSymmetry controls lateral balance and compNegativeSpace the open area.\n"
    )
    ownership = {
        "app": "Own the page layout, semantic content, controls and interaction state. Wire each control to its visible result.",
        "shell": (
            "FRAME & INTERACTION SKELETON (Layer 0): Own the 960x600 editorial grid, typography hierarchy, navigation/controls, "
            "interactive state machine (`ctx.state` + `ctx.bus`), and crisp spacing with ZERO overlapping elements, ZERO clipped cards, "
            "and ZERO narrow vertical text strips (give every tag/skill/button explicit min-width & flex-wrap). "
            "Do NOT draw crude placeholder SVGs/canvases yourself: create cleanly sized visual mount containers with explicit px dimensions "
            "and register them via `ctx.registerSlot(name, el)` (e.g., for PPT: `slide_1`..`slide_5` art slots; for wheel app: `wheelStage` + `resultSlot`; "
            "for portfolio: `heroVisual`, `cardArt_0`..`cardArt_3`, `modalVisual`) so `mod_visual_core` and `mod_detail_layer` fill them with museum-grade visuals!"
        ),
        "visual_core": (
            "CENTERPIECE VISUAL CRAFT (Layer 1): Spend 100% of your 180-280 line budget crafting bespoke, richly detailed inline SVG / Canvas artwork "
            "mounted strictly into the exact slots registered by `mod_shell` via `ctx.getSlot(...)` (inspect `el.clientWidth`/`el.clientHeight` or declared bounds so nothing overflows or collides!). "
            "Use multi-stop gradients, crisp layered vector geometry (>=30 primitives), bespoke icons/diagrams/illustrations, smooth `update(dt, ctx)` animation, "
            "and reactive `onParamsChange(params, ctx)` repainting. React to `ctx.bus` events from `mod_shell` (e.g. spin trigger, preset change, slide change, filter change)."
        ),
        "detail_layer": (
            "SECONDARY CRAFT & MICRO-INTERACTIONS (Layer 2): Populate any remaining secondary slots registered by `mod_shell` "
            "(e.g., PPT slides 4-5 custom vector diagrams/roadmaps, wheel winner celebration card + badges + particles, portfolio interactive project preview modal + skill bars + toast feedback). "
            "Polish micro-interactions, keyboard shortcuts, and state sync via `ctx.bus` without duplicating or overlapping `mod_shell` or `mod_visual_core`."
        ),
        "environment": (
            "Build a multi-part procedural environment. Set ctx.stage.groundY, waterY, safeRadius, surfaceOwned = true, "
            "and if there is a path/motion axis set ctx.stage.forwardDir = [dx, 0, dz] pointing in the FORWARD travel direction "
            "(strictly OPPOSITE to scenery scrolling velocity, e.g. if scenery scrolls +Z then forwardDir = [0, 0, -1]) and ctx.stage.motionSpeed. "
            "For variable surfaces define ctx.stage.getGroundY = (x, z) => ... . "
            "Register applicable subjectMount (in SVG/2D include { x, y, scale, rotDeg } at a cleanly separated unobstructed focal spot away from central background landmark cores, sizing the stage cleanly so the hero fills 24-38% of the 960x600 viewport!), "
            "spawnPoint, trackPath (e.g. { cx, cy, rx, ry, rotDeg } for curved paths/lanes), and noDrawZones via ctx.registerAnchor. "
            "Keep the primary subject separate. In 3D extend ground/water to radius >= 120 or merge edges into fog."
        ),
        "subject": (
            "Build articulated multi-part procedural geometry with connected parts (>=35 rich sculpted SVG primitives in SVG domain, NEVER crude plain ovals/sticks). "
            "Align spawn or mount strictly with ctx.getAnchor('spawnPoint'), ctx.getAnchor('trackPath') or ctx.getAnchor('subjectMount'). "
            "In SVG/2D, size the hero boldly so it fills 24-38% of the 960x600 canvas (approx 360-480px wide, 240-340px tall) and sits crisply on the support/ground! "
            "Preserve recognizable natural local subject colors with strong figure-ground luminance contrast (|L_subject - L_bg| >= 22 — e.g. bright sunlit ivory plumage + golden beak even against a warm dark dusk sky; NEVER paint the hero mud-brown to match a brown backdrop!). "
            "In 3D, ALWAYS call ctx.alignForward(group, localForwardVec) and rest its contact min.y cleanly on ctx.getGroundY(x, z). "
            "Use ctx.params for directional lighting, rim highlights, and atmosphere. Never duplicate environment-owned ground, water or sky."
        ),
        "materials_fx": (
            "Respect ctx.stage.subjectBounds and ctx.stage.noDrawZones. NEVER draw a full-viewport background rectangle, "
            "large centered vignette/haze ellipse/circle (area >= 25%), or semi-opaque wash over the subject! "
            "Use ONLY crisp localized particles, fine sunlight dust motes, subtle speed lines, and ground-edge foreground silhouettes that stay clear of the subject core."
        ),
        "ui_hud": (
            "Own the start menu in menu mode. Keep the play HUD compact at outer corners. Use "
            "ctx.palette.contrastText(backgroundHex) for legibility and leave the subject and spawn lane clear."
        ),
    }
    abi_note += "Role Ownership Boundaries\n" + ownership.get(sub.role, "") + "\n"
    abi_note += (
        "Design-First Reasoning Rule: In your internal thinking, NEVER restate prompt bullets or ABI rules. "
        "Spend thinking ONLY on concrete visual craft decisions: exact pixel coordinates/margins verifying zero overlap & zero clipping, "
        "hero proportions (24-38% frame area for SVG heroes), typography hierarchy, and bespoke multi-part SVG/Canvas artwork details.\n"
    )
    if upstream_contracts:
        abi_note += "UPSTREAM SPATIAL CONTRACTS (align strictly; do NOT duplicate upstream geometry):\n"
        abi_note += format_upstream_contracts(upstream_contracts)

    return (
        f"[VISUALOCEAN_V5_MICRO_PASS]\n"
        f"Task: {blueprint.task_prompt}\n"
        f"Module: id={sub.id} | role={sub.role} | domain={sub.domain} | layer={sub.layer}\n"
        f"Target layer physics:\n" + ("\n".join(focus_lines) or "  (use ctx.params)") + "\n"
        f"Shared SCENE_PARAMS keys: {json.dumps(blueprint.scene_params, ensure_ascii=False)}"
        f"{hints_str}\n\n{abi_note}"
    )


def validate_modules(
    modules: list[ModuleContract], expected_domain: str, *, check_js_syntax: bool = True
) -> dict[str, Any]:
    """Static ABI & safety validator run BEFORE programmatic assembly and rendering."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    if not modules:
        errors.append("empty_module_list")
        return {"ok": False, "errors": errors}

    for m in modules:
        error_count = len(errors)
        if not m.id or not re.match(r"^[A-Za-z_][A-Za-z0-9_.-]*$", m.id):
            errors.append(f"invalid_module_id:{m.id}")
        if m.id in seen_ids:
            errors.append(f"duplicate_module_id:{m.id}")
        seen_ids.add(m.id)

        if m.domain != expected_domain or m.domain not in VALID_DOMAINS:
            errors.append(f"domain_mismatch:{m.id}:{m.domain}!={expected_domain}")
        if m.units not in VALID_UNITS:
            errors.append(f"invalid_units:{m.id}:{m.units}")
        if not isinstance(m.bounds, list) or len(m.bounds) != 5:
            errors.append(f"invalid_bounds:{m.id}")
        if not isinstance(m.pivot, list) or len(m.pivot) != 3:
            errors.append(f"invalid_pivot:{m.id}")
        if not m.mount:
            errors.append(f"missing_mount:{m.id}")

        code = clean_js_factory(m.code or "")
        if not code:
            errors.append(f"empty_code:{m.id}")
            continue
        if "requestAnimationFrame" in code:
            errors.append(f"forbidden_local_raf:{m.id} (must use shared host clock)")
        if expected_domain == "three" and re.search(
            r"\bcamera\s*\.\s*(?:position\s*\.\s*(?:set|copy|add|sub|fromArray|lerp|[xyz]\s*[+\-*/]?=)|lookAt\s*\()",
            code,
        ):
            errors.append(f"forbidden_camera_hijack:{m.id} (host owns ctx.camera framing & orbit)")
        if "init" not in code or "update" not in code:
            errors.append(f"missing_lifecycle_hooks:{m.id} (require init & update)")
        if check_js_syntax and len(errors) == error_count:
            syn_err = check_js_expr_syntax(code)
            if syn_err:
                errors.append(f"js_syntax:{m.id}:{syn_err}")

    return {"ok": len(errors) == 0, "errors": errors, "module_count": len(modules)}


def clean_js_factory(raw: str) -> str:
    txt = raw.strip()
    m = re.search(r"```(?:javascript|js)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if m:
        txt = m.group(1).strip()
    txt = re.sub(r"(?:;\s*)+$", "", txt).rstrip()
    binding = re.match(r"(?:const|let|var)\s+([\w$]+)\s*=(?!=|>)", txt)
    if binding:
        return f"(() => {{\n{txt}\n;return {binding[1]};\n}})()"
    return txt


_extract_js_body = clean_js_factory


def check_js_expr_syntax(js_code: str) -> str | None:
    """Compile the expression without executing the supplied JavaScript."""
    node = shutil.which("node")
    if not node:
        return None
    checker = r"""
const s = require('fs').readFileSync(0, 'utf8');
try { new Function('return (\n' + s + '\n);'); }
catch (e) { process.stderr.write(e.message); process.exitCode = 1; }
"""
    try:
        result = subprocess.run([node, "-e", checker], input=js_code, capture_output=True,
                                encoding="utf-8", timeout=10, check=False)
    except OSError:
        return None
    except subprocess.TimeoutExpired:
        return "syntax check timed out"
    if result.returncode:
        return result.stderr.strip() or "Node syntax check failed"
    return None


def locate_faulty_module_ids(
    html_or_path: str | Path, js_errors: list[str], modules: list[ModuleContract]
) -> set[str]:
    ids = {m.id for m in modules}
    html = str(html_or_path)
    if isinstance(html_or_path, Path) or not any(c in html for c in ("\n", "<", "\r")):
        try:
            html = Path(html_or_path).read_text(encoding="utf-8")
        except (OSError, ValueError):
            pass
    spans = []
    active = None
    for line_no, line in enumerate(html.splitlines(), 1):
        marker = re.search(r"/\*__VO_MOD_START:([\w.-]+)__\*/", line)
        legacy = re.search(r'\bconst\s+__meta\s*=\s*\{\s*"id"\s*:\s*"([^"]+)"', line)
        if marker:
            active = (marker[1], line_no, True)
        elif legacy and (not active or not active[2]):
            active = (legacy[1], line_no, False)
        if active:
            mid, start, marked = active
            end = f"/*__VO_MOD_END:{mid}__*/" in line if marked else line.strip() == "})();"
            if end:
                spans.append((mid, start, line_no))
                active = None
    errors = "\n".join(js_errors)
    matched = {mid for mid in ids if re.search(r"(?<![\w.-])" + re.escape(mid) + r"(?![\w.-])", errors)}
    if "hud_text_leak" in errors:
        matched.update(ids & {"mod_ui_hud"})
    if "canvas_nan_draw_calls" in errors:
        matched.update(ids & {"mod_environment", "mod_subject"})
    for line_no in re.findall(r"(?:\.html|<anonymous>):([0-9]+):[0-9]+", errors, re.I):
        matched.update(mid for mid, start, end in spans if mid in ids and start <= int(line_no) <= end)
    return matched or ids


_JS_LITERAL = r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`"""
_JS_COMMENT = r"//[^\n]*|/\*[\s\S]*?\*/"
_IDENT = r"[A-Za-z_$][\w$]*"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def extract_module_spatial_contract(module: ModuleContract) -> dict[str, Any]:
    """Read common literal ABI declarations without evaluating generated code."""
    code = clean_js_factory(module.code)
    # Keep character offsets while hiding delimiters and writes inside strings/comments.
    def mask(match: re.Match) -> str:
        fill = " " if match[0].startswith("/") else "~"
        return re.sub(r"[^\n]", fill, match[0])

    masked = re.sub(_JS_LITERAL + "|" + _JS_COMMENT, mask, code)

    def expression(start: int) -> str:
        start += len(masked[start:]) - len(masked[start:].lstrip())
        depth = 0
        end = start
        while end < len(masked):
            ch = masked[end]
            if not depth and ch in ",;)}]\n":
                break
            depth += int(ch in "([{") - int(ch in ")]}")
            end += 1
        return " ".join(code[start:end].split())[:96]

    stage = {}
    anchors = {}
    ground = ""
    assignment = rf"\bctx\s*\.\s*(?:(stage|anchors)\s*\.\s*)?({_IDENT})\s*=(?![=>])"
    for match in re.finditer(assignment, masked):
        owner, key = match.groups()
        if key == "getGroundY" and owner != "anchors":
            ground = expression(match.end())
        fields = stage if owner == "stage" else anchors if owner == "anchors" else None
        if fields is not None and (key in fields or len(fields) < 12):
            fields[key] = expression(match.end())

    for match in re.finditer(r"""\bctx\s*\.\s*registerAnchor\s*\(\s*(['"])([^'"\n]+)\1\s*,""", code):
        if masked.startswith("ctx", match.start()) and (match[2] in anchors or len(anchors) < 12):
            anchors[match[2]] = expression(match.end())

    slots: list[str] = []
    for match in re.finditer(r"""\bctx\s*\.\s*registerSlot\s*\(\s*(['"])([^'"\n]+)\1""", code):
        if masked.startswith("ctx", match.start()) and match[2] not in slots and len(slots) < 16:
            slots.append(match[2])

    bus_events: list[str] = []
    for match in re.finditer(r"""\bctx\s*\.\s*bus\s*\.\s*(?:on|emit)\s*\(\s*(['"])([^'"\n]+)\1""", code):
        if masked.startswith("ctx", match.start()) and match[2] not in bus_events and len(bus_events) < 16:
            bus_events.append(match[2])

    state_ref = r"\bctx\s*\.\s*state"
    aliases = re.findall(rf"\b(?:const|let|var)\s+({_IDENT})\s*=\s*{state_ref}\b(?!\s*[.\[])", masked)
    refs = "|".join([state_ref, *(rf"(?<![\w$.]){re.escape(a)}" for a in aliases)])
    field = rf"(?:{refs})\s*\.\s*({_IDENT})"
    writes = re.findall(field + r"\s*(?:=(?![=>])|(?:[+\-*/%&|^]|\?\?|\|\||&&|\*\*)=|\+\+|--)", masked)
    writes += re.findall(r"(?:\+\+|--)\s*" + field, masked)

    constants = {}
    for match in re.finditer(rf"(?:\b(?:const|var|let)\s+|,\s*)({_IDENT})\s*=\s*({_NUMBER})(?=\s*[,;\n}}]|$)", masked):
        key, value = match.groups()
        if key.isupper() or re.search(r"ground|water|horizon|spawn|radius|width|height|tile", key, re.I):
            number = float(value)
            if math.isfinite(number):
                constants[key] = number
            if len(constants) == 12:
                break

    ids = []
    exported = r"""<\s*(?:g|defs)\b[^<>]*?\s+id\s*=\s*['"]([^'"]+)['"]|\.\s*name\s*=\s*['"]([^'"]+)['"]"""
    for match in re.finditer(exported, code):
        if (match[1] or masked[match.start()] == ".") and "$"+"{" not in match[0]:
            name = match[1] or match[2]
            if name not in ids:
                ids.append(name)
            if len(ids) == 10:
                break
    return {
        "id": module.id, "role": module.role, "domain": module.domain, "layer": module.layer,
        "line_count": len(code.splitlines()), "stage_fields": stage, "anchors": anchors,
        "slots": slots, "bus_events": bus_events,
        "defines_get_ground_y": bool(ground), "get_ground_y_snippet": ground,
        "state_keys": sorted(set(writes))[:16], "constants": constants, "exported_ids": ids,
    }


def format_upstream_contracts(contracts: list[dict[str, Any]]) -> str:
    """Summarize shared names and simple values within a small handoff budget."""
    lines = []
    budget = max(180, 1200 // max(1, len(contracts)))
    for contract in contracts:
        parts = [f"{contract['id']} ({contract['role']})"]
        if contract.get("defines_get_ground_y"):
            parts.append("use ctx.getGroundY(x,z)")
        for label, key in (("slots", "slots"), ("bus_events", "bus_events"),
                           ("anchors", "anchors"), ("stage", "stage_fields"), ("state", "state_keys"),
                           ("constants", "constants"), ("ids", "exported_ids")):
            values = contract.get(key) or []
            items = []
            for name in values:
                item = str(name)
                if isinstance(values, dict):
                    value = str(values[name])
                    if re.fullmatch(r"[\w.$+ -]+|\[[\d., +\-]+\]|\{[\w:., +'\"\-]+\}", value):
                        item += "=" + value
                items.append(item)
            if items:
                parts.append(label + ": " + ", ".join(items))
        line = " | ".join(parts)
        lines.append(line if len(line) <= budget else line[:budget - 1] + "…")
    return "\n".join(lines)


def build_structural_polish_prompt(
    blueprint: MacroBlueprint, sub: SubdomainPlan, current_code: str, diagnostic_summary: str,
    *, upstream_contracts: list[dict[str, Any]] | None = None,
) -> str:
    return (
        f"Revise only {sub.id} ({sub.role}, {blueprint.domain}) for this task: {blueprint.task_prompt}\n"
        f"Objective probe/reflection defects:\n{diagnostic_summary}\n"
        f"Upstream spatial contracts:\n{format_upstream_contracts(upstream_contracts or []) or '(none)'}\n"
        "Correct the reported defects while preserving the module ABI, shared spatial contracts and other behavior. "
        "Return only the complete replacement JavaScript factory expression.\n"
        f"Current {sub.id} factory:\n{clean_js_factory(current_code)}"
    )


def sanitize_scene_params_patch(
    updates: dict[str, Any], domain: str, *, current_params: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return recognized, finite parameter values within the host's usable range."""
    ranges = {"warmCool": (-1, 1), "grainAlpha": (0, 0.10), "compHorizonY": (0, 1),
              "compSymmetry": (-1, 1), "compNegativeSpace": (0, 1), "ambientTintAlpha": (0, 1)}
    vectors = {"compFocal": (2, 0, 1)}
    if domain == "three":
        ranges.update({"cameraFov": (15, 90), "cameraDistMul": (0.45, 2.2),
                       "cameraYawOffset": (-math.pi, math.pi), "cameraPitchOffset": (-0.56, 0.56),
                       "fogDensity": (0, 0.1), "ambientIntensity": (0.14, 0.65),
                       "sunIntensity": (0.35, 1.25), "exposure": (0.58, 1.15)})
        vectors.update(dict.fromkeys(("cameraPos", "cameraTarget", "sunPos"), (3, -500, 500)))
        if current_params is not None and current_params.get("cameraAutoCompose", True) is True and updates.get("cameraAutoCompose") is not False:
            del vectors["cameraPos"], vectors["cameraTarget"]
    elif domain == "pixel":
        ranges.update({"tileSize": (12, 48), "gravity": (300, 2000), "cameraLeadX": (0, 220)})
    elif domain == "web":
        ranges.update({"cardRadius": (0, 32), "surfaceMix": (0.05, 0.90),
                       "accentStrength": (0.30, 1.0), "layoutDensity": (0.15, 0.95),
                       "grainAlpha": (0.0, 0.03)})

    def bounded(value: Any, low: float, high: float) -> float:
        if isinstance(value, bool):
            raise ValueError
        n = float(value)
        if not math.isfinite(n):
            raise ValueError
        return max(low, min(high, n))

    clean = {}
    for key, value in updates.items():
        if not isinstance(key, str):
            continue
        try:
            if key.endswith("Hex") and re.fullmatch(r"[a-zA-Z]\w*Hex", key):
                if isinstance(value, str) and re.fullmatch(r"#(?:[\da-fA-F]{3}){1,2}", value):
                    clean[key] = value
            elif key.endswith("LumaP50") and re.fullmatch(r"[a-zA-Z]\w*LumaP50", key):
                clean[key] = bounded(value, 14, 82)
            elif key in ranges:
                clean[key] = bounded(value, *ranges[key])
            elif key in vectors:
                length, lo, hi = vectors[key]
                if isinstance(value, (list, tuple)) and len(value) == length:
                    clean[key] = [bounded(v, lo, hi) for v in value]
            elif domain == "three" and key == "cameraAutoCompose" and isinstance(value, bool):
                clean[key] = value
        except (ValueError, TypeError, OverflowError):
            continue
    return clean


def patch_scene_params(html_text: str, param_updates: dict[str, Any]) -> str:
    """Patch ONLY the short `window.SCENE_PARAMS` block during Whole-scene final reflection."""
    i0 = html_text.find(_SCENE_PARAMS_START)
    i1 = html_text.find(_SCENE_PARAMS_END)
    if i0 < 0 or i1 < 0 or i1 <= i0:
        raise ValueError("SCENE_PARAMS markers not found in assembled HTML artifact.")
    inner = html_text[i0 + len(_SCENE_PARAMS_START) : i1].strip()
    # Extract JSON object assigned to window.SCENE_PARAMS = {...};
    m = re.search(r"window\.SCENE_PARAMS\s*=\s*(\{.*\})\s*;?", inner, flags=re.S)
    if not m:
        raise ValueError("Could not parse window.SCENE_PARAMS JSON block.")
    cur = json.loads(m.group(1))
    cur.update(param_updates)
    new_block = f"\nwindow.SCENE_PARAMS = {json.dumps(cur, ensure_ascii=False, indent=2)};\n"
    return html_text[: i0 + len(_SCENE_PARAMS_START)] + new_block + html_text[i1:]


_SPATIAL_RUNTIME = """
  const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
  function rgb(hex) {
    let s = String(hex || '#808080').trim().replace(/^#/, '');
    if (s.length === 3) s = s.split('').map(c => c + c).join('');
    if (!/^[0-9a-fA-F]{6}$/.test(s)) return [128, 128, 128];
    const n = parseInt(s, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const __voPalette = {
    luma(hex) {
      const [r, g, b] = rgb(hex).map(v => {
        const c = v / 255;
        return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    },
    contrastText(bgHex) { return __voPalette.luma(bgHex) > 0.179 ? '#000000' : '#ffffff'; },
    mix(a, b, t) {
      const end = rgb(b);
      return '#' + rgb(a).map((v, i) =>
        Math.round(v + (end[i] - v) * clamp(t, 0, 1)).toString(16).padStart(2, '0')).join('');
    },
    withAlpha(hex, a) { return 'rgba(' + [...rgb(hex), clamp(a, 0, 1)].join(',') + ')'; }
  };
  const compValues = new WeakMap();
  function __voSyncStage(stage, W, H, P) {
    const is3D = Boolean(ctx.scene);
    const previous = compValues.get(stage) || {};
    const hNorm = clamp(Number(P.compHorizonY ?? 0.42), 0.05, 0.95);
    const fNormX = clamp(Number(P.compFocal?.[0] ?? 0.5), 0.05, 0.95);
    const fNormY = clamp(Number(P.compFocal?.[1] ?? 0.46), 0.05, 0.95);
    const values = {
      horizonNorm: hNorm,
      horizonY: is3D ? hNorm : Math.round(H * hNorm),
      focalX: is3D ? fNormX : Math.round(W * fNormX),
      focalY: is3D ? fNormY : Math.round(H * fNormY),
      symmetryBias: clamp(Number(P.compSymmetry ?? 0.25), -1, 1),
      negativeSpace: clamp(Number(P.compNegativeSpace ?? 0.35), 0, 1),
    };
    for (const key of Object.keys(values)) {
      if (values[key] !== previous[key]) stage[key] = values[key];
    }
    compValues.set(stage, values);
  }
  function __voCreateStage(W, H, P) {
    const is3D = Boolean(ctx.scene);
    const groundY = is3D ? 0 : Math.round(H * 0.82);
    const stage = { groundY, waterY: groundY, safeRadius: is3D ? 2.5 : Math.min(W, H) / 4,
      forwardDir: is3D ? [0, 0, -1] : [1, 0, 0], forwardAxis: is3D ? '-z' : '+x',
      headingRad: 0, motionSpeed: 0, surfaceOwned: false,
      subjectBounds: null, noDrawZones: [] };
    __voSyncStage(stage, W, H, P);
    return stage;
  }
  ctx.stage = __voCreateStage(W, H, ctx.params);
  ctx.anchors = Object.create(null);
  ctx.registerAnchor = (name, value) => {
    if (name === 'noDrawZones') ctx.stage.noDrawZones = value;
    return ctx.anchors[name] = value;
  };
  ctx.getAnchor = (name, fallback) => ctx.anchors[name] ?? fallback;
  ctx.getGroundY = (x, z = 0) => {
    try {
      const y = ctx.stage.getGroundY?.(x, z);
      if (Number.isFinite(y)) return y;
    } catch (_) {}
    return Number.isFinite(ctx.stage.groundY) ? ctx.stage.groundY : 0;
  };
  const defaultForwardDir = ctx.stage.forwardDir;
  const alignedDirections = new WeakMap();
  function parseDir(d, fallback) {
    if (Array.isArray(d) && d.length >= 3 && Number.isFinite(d[0]) && Number.isFinite(d[2])) return [d[0], d[2]];
    if (typeof d === 'string') {
      const s = d.trim().toLowerCase();
      if (s === '+x' || s === 'x') return [1, 0];
      if (s === '-x') return [-1, 0];
      if (s === '+z' || s === 'z') return [0, 1];
      if (s === '-z') return [0, -1];
    }
    return fallback;
  }
  ctx.alignForward = (obj, localForward = [1, 0, 0]) => {
    if (!obj || !obj.rotation) return 0;
    const [tx, tz] = parseDir(ctx.stage.forwardDir ?? ctx.stage.forwardAxis, [0, -1]);
    const [lx, lz] = parseDir(localForward, [1, 0]);
    if ((tx * tx + tz * tz) < 1e-8 || (lx * lx + lz * lz) < 1e-8) return 0;
    const yaw = Math.atan2(tx, tz) - Math.atan2(lx, lz);
    obj.rotation.y = yaw;
    alignedDirections.set(obj, [tx, tz]);
    if (obj === ctx.subjectRoot) {
      ctx.stage._subjectAlignedForward = true;
      ctx.stage._subjectForwardVec = [tx, tz];
    }
    return yaw;
  };
  ctx.palette = __voPalette;
  function syncParams(patch) {
    if (patch) Object.assign(window.SCENE_PARAMS, patch);
    ctx.params = window.SCENE_PARAMS;
    __voSyncStage(ctx.stage, W, H, ctx.params);
  }
  function notifyParams() {
    for (const m of __MODULES) {
      if (m.group) ctx.layerGroup = m.group;
      if (typeof m.inst?.onParamsChange === 'function') m.inst.onParamsChange(ctx.params, ctx);
    }
  }
  function spatialKeys() {
    return { stage_keys: Object.keys(ctx.stage), anchor_keys: Object.keys(ctx.anchors) };
  }
"""


# Also used by the CDP probe for standalone HTML without a host.
WEB_DOM_TELEMETRY_JS = r"""(root, W) => ({
  root_children: root.children.length,
  interactive_count: root.querySelectorAll('button,a,input,select,[role="button"],canvas,svg').length,
  horizontal_overflow: Math.max(0, document.documentElement.scrollWidth - W),
  scroll_height: document.documentElement.scrollHeight,
  dom_text_errors: (root.innerText || '').split(/\r?\n/).filter(s => /\[object Object\]|\bNaN\b|\bundefined\b/.test(s))
    .slice(0, 8).map(s => s.trim().slice(0, 160))
})"""


_PIXEL_DRAW_TELEMETRY = """
  const __voTextErrors = [];
  let __voNanDraws = 0;
  for (const name of ['fillText', 'strokeText']) {
    const draw = g[name];
    g[name] = function(text, ...args) {
      const label = String(text);
      if (__voTextErrors.length < 12 && /\\[object Object\\]|NaN|undefined/.test(label) && !__voTextErrors.includes(label))
        __voTextErrors.push(label);
      return draw.call(this, label, ...args);
    };
  }
  for (const name of ['fillRect', 'strokeRect', 'arc']) {
    const draw = g[name], count = name === 'arc' ? 5 : 4;
    g[name] = function(...args) {
      for (let i = 0; i < count; i++) {
        if (!Number.isFinite(Number(args[i]))) { __voNanDraws++; break; }
      }
      return draw.apply(this, args);
    };
  }
"""


class DeterministicAssembler:
    """Deterministically stitches validated `ModuleContract` modules into ONE runnable HTML5 file."""

    def __init__(self, *, three_js_path: Path | str = ALPHA10_THREE_JS, inline_three_js: bool = False) -> None:
        self.three_js_path = Path(three_js_path)
        self.inline_three_js = bool(inline_three_js)

    def _module_registry_js(self, modules: list[ModuleContract]) -> str:
        ordered = sorted(modules, key=lambda m: (int(m.layer), m.id))
        chunks: list[str] = []
        for m in ordered:
            body = clean_js_factory(m.code)
            meta_json = json.dumps(
                {
                    "id": m.id,
                    "role": m.role,
                    "units": m.units,
                    "bounds": m.bounds,
                    "origin": m.origin,
                    "pivot": m.pivot,
                    "mount": m.mount,
                    "layer": m.layer,
                },
                ensure_ascii=False,
            )
            chunks.append(
                f"/*__VO_MOD_START:{m.id}__*/\n"
                f"  (() => {{\n"
                f"    const __meta = {meta_json};\n"
                f"    const __mod = (\n{body}\n    );\n"
                f"    const __inst = (typeof __mod === 'function') ? __mod(__meta) : __mod;\n"
                f"    __MODULES.push({{ meta: __meta, inst: __inst }});\n"
                f"  }})();\n"
                f"/*__VO_MOD_END:{m.id}__*/"
            )
        return "\n".join(chunks)

    def assemble(
        self,
        blueprint: MacroBlueprint,
        modules: list[ModuleContract],
        *,
        out_html: Path | str | None = None,
    ) -> dict[str, Any]:
        """Validate ABI & emit a single self-contained HTML5 file with unified clock & probe hooks."""
        val = validate_modules(modules, blueprint.domain)
        if not val["ok"]:
            return {"ok": False, "validation": val, "html": ""}

        params_js = (
            f"{_SCENE_PARAMS_START}\n"
            f"window.SCENE_PARAMS = {json.dumps(blueprint.scene_params, ensure_ascii=False, indent=2)};\n"
            f"{_SCENE_PARAMS_END}"
        )
        mod_js = _SPATIAL_RUNTIME + self._module_registry_js(modules)
        w, h = int(blueprint.width), int(blueprint.height)

        if blueprint.domain == "three":
            if self.inline_three_js and self.three_js_path.exists():
                three_tag = f"<script>\n{inline_three_source(self.three_js_path)}\n</script>"
            else:
                three_uri = self.three_js_path.resolve().as_uri()
                three_tag = f'<script src="{three_uri}"></script>'

            html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>VisualOcean V5 3D Scene</title>
<style>html,body{{margin:0;padding:0;width:{w}px;height:{h}px;overflow:hidden;background:#111;}}canvas{{display:block;}}</style>
{three_tag}
</head>
<body>
<script>
{params_js}
(() => {{
  const W = {w}, H = {h};
  const P = window.SCENE_PARAMS;
  const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true }});
  renderer.setSize(W, H);
  renderer.setPixelRatio(1);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.outputEncoding = THREE.sRGBEncoding;
  // Human-eye-legible exposure window: avoids pitch-black collapse and pure-white blowout
  renderer.toneMappingExposure = Math.max(0.58, Math.min(1.15, Number(P.exposure) || 0.90));
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(P.bgHex || '#4a6fa5');
  if (P.fogDensity > 0) scene.fog = new THREE.FogExp2(P.bgHex || '#4a6fa5', P.fogDensity);

  const camera = new THREE.PerspectiveCamera(P.cameraFov || 42, W / H, 0.1, 600);
  const validVec = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  let cPos = P.cameraAutoCompose === false && validVec(P.cameraPos) ? P.cameraPos.slice() : [6.5, 4.2, 8.2];
  let cTgt = P.cameraAutoCompose === false && validVec(P.cameraTarget) ? P.cameraTarget.slice() : [0, 1.2, 0];
  camera.position.set(cPos[0], cPos[1], cPos[2]);
  camera.lookAt(cTgt[0], cTgt[1], cTgt[2]);

  const amb = new THREE.AmbientLight(0xffffff, Math.max(0.14, Math.min(0.65, Number(P.ambientIntensity) || 0.35)));
  scene.add(amb);
  const sun = new THREE.DirectionalLight(0xfff5e4, Math.max(0.35, Math.min(1.25, Number(P.sunIntensity) || 0.85)));
  const sPos = P.sunPos || [10, 16, 8];
  sun.position.set(sPos[0], sPos[1], sPos[2]);
  sun.castShadow = true;
  scene.add(sun);

  const ctx = {{ width: W, height: H, params: P, scene, camera, renderer, sun, amb, subjectRoot: null, state: {{}}, clock: {{ elapsed: 0 }} }};
  const __MODULES = [];
{mod_js}
  for (const m of __MODULES) {{
    if (!m.inst || typeof m.inst.init !== 'function') continue;
    const existing = new Set();
    scene.traverse(obj => existing.add(obj));
    m.inst.init(ctx);
    scene.traverse(obj => {{
      if (!existing.has(obj) && !obj.userData.__voRole) obj.userData.__voRole = m.meta.role;
    }});
    if (m.meta.role === 'subject') ctx.stage.subjectBounds = describeSubject();
  }}

  // Human-Eye Luminance Range Guard: keep combined scene illumination legible (neither pitch-black nor white-out)
  {{
    const lights = [];
    let totalI = 0;
    scene.traverse(obj => {{
      if (obj && (obj.isDirectionalLight || obj.isAmbientLight || obj.isHemisphereLight)) {{
        lights.push(obj);
        totalI += Math.max(0, Number(obj.intensity) || 0);
      }}
    }});
    if (totalI > 1.85) {{
      const scaleL = 1.85 / totalI;
      for (const l of lights) l.intensity *= scaleL;
    }} else if (totalI > 0.001 && totalI < 0.36) {{
      const scaleL = 0.36 / totalI;
      for (const l of lights) l.intensity *= scaleL;
    }}
  }}

  // Yihai Endogenous Composition Framing: derive 3D camera directly from comp_eye + space_eye + subject_area_share
  // Honor explicit camera overrides and exclude background-scale geometry.
  function geometryBounds(obj) {{
    if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
    if (obj.isInstancedMesh && obj.count > 0 && typeof obj.getMatrixAt === 'function') {{
      const total = new THREE.Box3();
      const instM = new THREE.Matrix4();
      const worldM = new THREE.Matrix4();
      const base = obj.geometry.boundingBox;
      for (let i = 0; i < obj.count; i++) {{
        obj.getMatrixAt(i, instM);
        worldM.multiplyMatrices(obj.matrixWorld, instM);
        total.union(base.clone().applyMatrix4(worldM));
      }}
      return total;
    }}
    return obj.geometry.boundingBox.clone().applyMatrix4(obj.matrixWorld);
  }}
  function framingBounds(obj) {{
    if (!obj.geometry || obj.userData.__voRole === 'materials_fx') return null;
    const box = geometryBounds(obj);
    if (box.isEmpty()) return null;
    const sz = box.getSize(new THREE.Vector3());
    const maxXZ = Math.max(sz.x, sz.z);
    const isFlatWidePlane = maxXZ > 24.0 && sz.y < Math.max(1.8, maxXZ * 0.08);
    return isFlatWidePlane || Math.max(maxXZ, sz.y) >= 75.0 ? null : box;
  }}
  function subjectBounds() {{
    const box = new THREE.Box3();
    if (ctx.subjectRoot) {{
      ctx.subjectRoot.updateWorldMatrix(true, true);
      ctx.subjectRoot.traverse(obj => {{
        const part = framingBounds(obj);
        if (part) box.union(part);
      }});
    }}
    return box;
  }}
  function describeSubject() {{
    const box = subjectBounds();
    if (box.isEmpty()) return null;
    const size = box.getSize(new THREE.Vector3());
    return {{ min: box.min.toArray(), max: box.max.toArray(), size: size.toArray(),
      center: box.getCenter(new THREE.Vector3()).toArray(), radius: size.length() / 2 }};
  }}
  let voFrameUseSubject = true, viewTarget, composedSubjectCenter;
  function composeCamera(P) {{
    const isDefaultPos = validVec(P.cameraPos)
      && Math.abs(P.cameraPos[0] - 6.5) < 1e-3 && Math.abs(P.cameraPos[1] - 4.2) < 1e-3 && Math.abs(P.cameraPos[2] - 8.2) < 1e-3;
    const isDefaultTgt = validVec(P.cameraTarget)
      && Math.abs(P.cameraTarget[0] - 0.0) < 1e-3 && Math.abs(P.cameraTarget[1] - 1.2) < 1e-3 && Math.abs(P.cameraTarget[2] - 0.0) < 1e-3;
    const autoCompose = P.cameraAutoCompose === true || (P.cameraAutoCompose === undefined && isDefaultPos && isDefaultTgt);
    const hasExplicitPos = !autoCompose && validVec(P.cameraPos);
    const hasExplicitTgt = !autoCompose && validVec(P.cameraTarget);
    cPos = hasExplicitPos ? P.cameraPos.slice() : [6.5, 4.2, 8.2];
    cTgt = hasExplicitTgt ? P.cameraTarget.slice() : [0, 1.2, 0];
    camera.fov = clamp(Number(P.cameraFov) || 42, 15, 90);
    voFrameUseSubject = true;
    scene.updateMatrixWorld(true);
    const heroBox = subjectBounds();
    const sceneHeroBox = new THREE.Box3();
    scene.traverse(obj => {{
      const bObj = obj.isMesh && framingBounds(obj);
      if (bObj && bObj.getSize(new THREE.Vector3()).toArray().some(v => v > 0.4)) sceneHeroBox.union(bObj);
    }});
    const subSphere = new THREE.Sphere();
    if (!heroBox.isEmpty()) heroBox.getBoundingSphere(subSphere);
    const scnSphere = new THREE.Sphere();
    if (!sceneHeroBox.isEmpty()) sceneHeroBox.getBoundingSphere(scnSphere);

    let frameSphere = subSphere;
    if (heroBox.isEmpty() || (subSphere.radius < 1.5 && scnSphere.radius > Math.max(4.5, subSphere.radius * 2.2)
        && scnSphere.radius < Math.min(24.0, subSphere.radius * 4.5))) {{
      frameSphere = scnSphere;
      voFrameUseSubject = false;
    }}

    composedSubjectCenter = subSphere.center.clone();
    // Modules often align their group before registering it as subjectRoot.
    const stage = ctx.stage;
    stage._subjectForwardVec = alignedDirections.get(ctx.subjectRoot);
    stage._subjectAlignedForward = Boolean(stage._subjectForwardVec);

    if (frameSphere.radius >= 0.35) {{
      const ctr = frameSphere.center;
      const subShare = Math.max(0.06, Math.min(0.42, Number(P.compSubjectShare) || 0.14));
      const negSpace = Math.max(0.05, Math.min(0.80, Number(P.compNegativeSpace) || 0.35));
      const horizonY = Math.max(0.15, Math.min(0.75, Number(P.compHorizonY) || 0.42));
      const sym = Math.max(-0.5, Math.min(1.0, Number(P.compSymmetry) || 0.25));
      const azSign = Number(P.compAzimuthSign) < 0 ? -1.0 : 1.0;
      const focal = Array.isArray(P.compFocal) && P.compFocal.length === 2 && P.compFocal.every(Number.isFinite) ? P.compFocal : [0.5, 0.46];
      const distMul = Math.max(0.45, Math.min(2.2, Number(P.cameraDistMul) || 1.0));
      const yawOff = clamp(Number(P.cameraYawOffset) || 0.0, -Math.PI, Math.PI);
      const pitchOff = Number(P.cameraPitchOffset) || 0.0;

      // Exact optical distance so hero fills Yihai's compSubjectShare & negativeSpace
      const fovRad = (camera.fov * Math.PI) / 180.0;
      const fillRatio = Math.max(0.38, Math.min(0.72, Math.sqrt(subShare * 1.45) * (1.18 - 0.35 * negSpace)));
      const compDist = Math.max(frameSphere.radius * 1.65, Math.min(68.0, (frameSphere.radius / (Math.tan(fovRad * 0.5) * fillRatio)) * distMul));

      // Elevation from horizon_y (low horizonY -> looking down from higher elevation; high horizonY -> lower angle)
      const elevRad = Math.max(0.14, Math.min(0.56, (0.64 - horizonY) * 0.85 + 0.12 + pitchOff));
      // Azimuth from lr_symmetry & nearest quadrant (high symmetry -> closer to frontal; low symmetry -> 3/4 diagonal)
      const baseAzim = (0.72 - 0.48 * Math.max(0, Math.min(1, sym))) * azSign;
      let azim = baseAzim + yawOff;
      const [fx, fz] = stage._subjectForwardVec || parseDir(stage.forwardDir, [0, 0]);
      const explicitDir = stage._forwardDirExplicit === true || stage.forwardDir !== defaultForwardDir || fx !== 0 || fz !== -1;
      if (voFrameUseSubject && (stage._subjectAlignedForward || stage.motionSpeed > 0.05 || explicitDir)
          && Math.hypot(fx, fz) > 1e-4) {{
        azim = Math.atan2(fx, fz) + (Math.sign(baseAzim) || azSign) * clamp(Math.abs(baseAzim), 0.45, 0.95) + yawOff;
      }}

      if (!hasExplicitTgt) {{
        // Subtle focal shift so hero aligns with Yihai's compFocal=(fx, fy)
        const shiftX = (0.5 - focal[0]) * frameSphere.radius * 0.45;
        const shiftY = (focal[1] - 0.5) * frameSphere.radius * 0.30;
        cTgt = [ctr.x + shiftX, ctr.y + shiftY, ctr.z];
      }}
      if (!hasExplicitPos) {{
        const horizD = compDist * Math.cos(elevRad);
        cPos = [
          cTgt[0] + horizD * Math.sin(azim),
          cTgt[1] + compDist * Math.sin(elevRad),
          cTgt[2] + horizD * Math.cos(azim),
        ];
      }} else {{
        // Honor explicit polish cameraPos, only preventing literal interior mesh clipping
        const curV = new THREE.Vector3(cPos[0], cPos[1], cPos[2]);
        const curD = curV.distanceTo(ctr);
        if (curD < frameSphere.radius * 1.05) {{
          const dir = curD > 1e-4 ? curV.clone().sub(ctr).normalize() : new THREE.Vector3(0.6, 0.4, 0.7).normalize();
          const safeV = ctr.clone().addScaledVector(dir, frameSphere.radius * 1.35);
          cPos = [safeV.x, safeV.y, safeV.z];
        }}
      }}
    }}
    const heroMinY = !heroBox.isEmpty() ? heroBox.min.y : (!sceneHeroBox.isEmpty() ? sceneHeroBox.min.y : 0.0);
    const camGroundY = ctx.getGroundY(cPos[0], cPos[2]);
    const midGroundY = ctx.getGroundY((cPos[0] + cTgt[0]) * 0.5, (cPos[2] + cTgt[2]) * 0.5);
    const tgtGroundY = ctx.getGroundY(cTgt[0], cTgt[2]);
    if (Number.isFinite(tgtGroundY) && tgtGroundY > cTgt[1] + 1.0 && !hasExplicitTgt) {{
      cTgt[1] = Math.max(cTgt[1], tgtGroundY * 0.72);
    }}
    const terrainClearY = Math.max(
      Number.isFinite(camGroundY) ? camGroundY + 2.2 : -Infinity,
      Number.isFinite(midGroundY) ? midGroundY + 1.6 : -Infinity
    );
    cPos[1] = Math.max(cPos[1], heroMinY + Math.max(0.75, frameSphere.radius * 0.22), terrainClearY);
    const finalDist = new THREE.Vector3(...cPos).distanceTo(new THREE.Vector3(...cTgt));
    camera.far = Math.max(800, finalDist * 18);
    camera.updateProjectionMatrix();
    if (scene.fog && scene.fog.isFogExp2) {{
      scene.fog.density = Math.min(scene.fog.density, 0.20 / Math.max(2.5, finalDist));
    }}
    camera.position.set(cPos[0], cPos[1], cPos[2]);
    camera.lookAt(cTgt[0], cTgt[1], cTgt[2]);
    viewTarget = new THREE.Vector3(...cTgt);
  }}
  composeCamera(P);

  // Standard Tier-1 V5 Multi-View Camera & BBox Probe Hook
  let camAzim = 0, camElev = 0, camDistScale = 1.0;
  function applyOrbit(azimRad, distScale, elevOffset) {{
    const tgt = new THREE.Vector3(...cTgt);
    if (voFrameUseSubject && ctx.subjectRoot) {{
      const box = subjectBounds();
      if (!box.isEmpty()) tgt.add(box.getCenter(new THREE.Vector3()).sub(composedSubjectCenter));
    }}
    const dx = cPos[0] - cTgt[0], dy = cPos[1] - cTgt[1], dz = cPos[2] - cTgt[2];
    const cosA = Math.cos(azimRad), sinA = Math.sin(azimRad);
    camera.position.set(
      tgt.x + (dx * cosA - dz * sinA) * distScale,
      tgt.y + (dy + elevOffset) * distScale,
      tgt.z + (dx * sinA + dz * cosA) * distScale
    );
    camera.lookAt(tgt);
    viewTarget = tgt;
    renderer.render(scene, camera);
  }}
  window.camera = camera;
  window.__voCamera = {{
    setView(name) {{
      if (name === 'side') applyOrbit(Math.PI * 0.42, 1.0, 0.0);
      else if (name === 'closeup') applyOrbit(0.22, 0.52, 0.0);
      else if (name === 'elevated') applyOrbit(0.35, 1.15, 3.0);
      else applyOrbit(0.0, 1.0, 0.0);
      return true;
    }}
  }};
  window.__voProbe = {{
    getTelemetry() {{
      const bounds = describeSubject();
      const y = bounds ? ctx.getGroundY(bounds.center[0], bounds.center[2]) : null;
      return {{ subject_bounds: bounds, ground_y_at_subject: y, ground_gap: bounds ? bounds.min[1] - y : null,
        camera_pos: camera.position.toArray(), camera_target: viewTarget.toArray(),
        camera_dist: camera.position.distanceTo(viewTarget), ...spatialKeys() }};
    }},
    getBounds() {{
      if (!ctx.subjectRoot) return null;
      const box = subjectBounds();
      if (box.isEmpty()) return null;
      const sz = new THREE.Vector3(), ctr = new THREE.Vector3();
      box.getSize(sz); box.getCenter(ctr);
      return {{ min: [box.min.x, box.min.y, box.min.z], max: [box.max.x, box.max.y, box.max.z], size: [sz.x, sz.y, sz.z], center: [ctr.x, ctr.y, ctr.z] }};
    }}
  }};

  window.__voApplyParams = patch => {{
    syncParams(patch);
    const p = ctx.params, bg = p.bgHex || '#4a6fa5';
    scene.background = new THREE.Color(bg);
    if (p.fogDensity > 0) {{
      if (!scene.fog?.isFogExp2) scene.fog = new THREE.FogExp2(bg, 0);
      scene.fog.color.set(bg);
      scene.fog.density = clamp(p.fogDensity, 0, 0.1);
    }} else scene.fog = null;
    renderer.toneMappingExposure = clamp(Number(p.exposure) || 0.90, 0.58, 1.15);
    amb.intensity = clamp(Number(p.ambientIntensity) || 0.35, 0.14, 0.65);
    sun.intensity = clamp(Number(p.sunIntensity) || 0.85, 0.35, 1.25);
    if (Array.isArray(p.sunPos) && p.sunPos.length === 3 && p.sunPos.every(Number.isFinite))
      sun.position.fromArray(p.sunPos);
    notifyParams();
    ctx.stage.subjectBounds = describeSubject();
    composeCamera(p);
    renderer.render(scene, camera);
    return true;
  }};

  // Pointer drag orbit for interactive viewing
  let dragging = false, lx = 0, ly = 0;
  renderer.domElement.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
  window.addEventListener('pointerup', () => {{ dragging = false; }});
  window.addEventListener('pointermove', e => {{
    if (!dragging) return;
    camAzim += (e.clientX - lx) * 0.008;
    camElev = Math.max(-2.0, Math.min(4.0, camElev + (e.clientY - ly) * 0.01));
    lx = e.clientX; ly = e.clientY;
    applyOrbit(camAzim, camDistScale, camElev);
  }});

  let lastT = performance.now();
  function tick(now) {{
    syncParams();
    const dt = Math.min(0.05, (now - lastT) / 1000.0);
    lastT = now;
    ctx.clock.elapsed += dt;
    for (const m of __MODULES) {{ if (m.inst && typeof m.inst.update === 'function') m.inst.update(dt, ctx); }}
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""
        elif blueprint.domain == "web":
            html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>VisualOcean V5 Web App</title>
<style id="vo-base-style">
*, *::before, *::after {{ box-sizing: border-box; }}
body {{ margin: 0; min-height: 100vh; display: grid; place-items: center;
  background: var(--vo-bg); color: var(--vo-ink); font-family: system-ui, sans-serif; }}
#vo-app {{ width: {w}px; max-width: 100vw; height: {h}px; overflow-x: hidden; overflow-y: auto; }}
#vo-grain {{ position: fixed; inset: 0; z-index: 2147483647; pointer-events: none; opacity: var(--vo-grain-alpha);
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='128' height='128'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Cpath fill='%23888' filter='url(%23n)' d='M0 0h128v128H0z'/%3E%3C/svg%3E"); }}
</style>
<style id="vo-app-style"></style>
</head>
<body>
<div id="vo-app"></div>
<div id="vo-grain" aria-hidden="true"></div>
<script>
{params_js}
(() => {{
  const W = {w}, H = {h};
  const root = document.getElementById('vo-app'), baseStyleEl = document.getElementById('vo-app-style');
  const __slots = window.__voSlots = Object.create(null);
  const __listeners = Object.create(null);
  const __bus = {{
    on(ev, fn) {{ (__listeners[ev] = __listeners[ev] || []).push(fn); return () => __bus.off(ev, fn); }},
    off(ev, fn) {{ if (__listeners[ev]) __listeners[ev] = __listeners[ev].filter(f => f !== fn); }},
    emit(ev, payload) {{ for (const fn of (__listeners[ev] || []).slice()) {{ try {{ fn(payload); }} catch (e) {{ console.error(e); }} }} }},
  }};
  function addStyle(id, css) {{
    const sid = 'vo-style-' + String(id || 'mod').replace(/[^a-zA-Z0-9_-]/g, '_');
    let el = document.getElementById(sid);
    if (!el) {{ el = document.createElement('style'); el.id = sid; document.head.appendChild(el); }}
    el.textContent = String(css || '');
    return el;
  }}
  const ctx = {{
    width: W, height: H, params: window.SCENE_PARAMS, root, styleEl: baseStyleEl,
    state: {{}}, clock: {{ elapsed: 0 }}, slots: __slots, bus: __bus, addStyle,
    registerSlot(name, el) {{
      if (el instanceof Element) el.setAttribute('data-vo-slot', String(name));
      return __slots[name] = el;
    }},
    getSlot(name) {{
      return __slots[name] || root.querySelector('[data-vo-slot="' + String(name).replace(/"/g, '') + '"]') || null;
    }},
    listSlots() {{ return Object.keys(__slots); }},
  }};
  const __MODULES = [];
{mod_js}
  function syncWeb(patch) {{
    syncParams(patch);
    const {{
      bgHex: bg = '#f4f6f8', midHex: mid = '#dbe2ea', fgHex: fg = '#2c3e50', subjectHex: sub = '#d97736',
      cardRadius = 14, surfaceMix = 0.45, accentStrength = 0.9, grainAlpha = 0.018, layoutDensity = 0.65,
    }} = ctx.params;
    const {{ luma, contrastText, mix, withAlpha }} = __voPalette;
    const ink = contrastText(bg), paper = ink === '#000000' ? '#ffffff' : '#000000';
    // Keep cards on the same side of the contrast threshold as the page.
    const surface = mix(bg, mix(mid, paper, 0.85), surfaceMix);
    const surface2 = mix(bg, mix(fg, paper, 0.85), surfaceMix);
    const accent = mix(fg, sub, accentStrength);
    const muted = mix(ink, bg, 0.25);
    const readable = [bg, surface, surface2].every(color =>
      (Math.max(luma(color), luma(muted)) + 0.05) / (Math.min(luma(color), luma(muted)) + 0.05) >= 4.5);
    const padPx = Math.round(14 + (1 - clamp(Number(layoutDensity) || 0.65, 0.15, 0.95)) * 18);
    const gapPx = Math.round(10 + (1 - clamp(Number(layoutDensity) || 0.65, 0.15, 0.95)) * 12);
    const vars = {{ bg, mid, fg, sub, accent, 'accent-soft': withAlpha(accent, 0.16), 'accent-ink': contrastText(accent),
      surface, 'surface-2': surface2, ink, 'ink-muted': readable ? muted : ink, border: withAlpha(ink, 0.22),
      shadow: ink === '#000000' ? '0 10px 28px rgba(20,24,32,0.09)' : '0 12px 32px rgba(0,0,0,0.34)',
      pad: padPx + 'px', gap: gapPx + 'px',
      radius: cardRadius + 'px', 'grain-alpha': Math.min(0.03, Math.max(0, Number(grainAlpha) || 0)) }};
    for (const [name, value] of Object.entries(vars)) document.documentElement.style.setProperty('--vo-' + name, value);
  }}
  syncWeb();
  for (const m of __MODULES) {{
    // Give each module its own scoped styleEl (layer 0 uses #vo-app-style, later layers get dedicated <style>)
    m.styleEl = m.meta.layer === 0 ? baseStyleEl : addStyle(m.meta.id, '');
    ctx.styleEl = m.styleEl;
    m.inst?.init?.(ctx);
  }}
  window.__voApplyParams = patch => {{ syncWeb(patch); for (const m of __MODULES) {{ ctx.styleEl = m.styleEl || baseStyleEl; m.inst?.onParamsChange?.(ctx.params, ctx); }} return true; }};
  const measureDOM = {WEB_DOM_TELEMETRY_JS};
  window.__voProbe = {{ getTelemetry() {{ return {{ ...measureDOM(root, W), ...spatialKeys() }}; }} }};
  let lastT = performance.now();
  function tick(now) {{
    const dt = Math.min(0.05, (now - lastT) / 1000);
    lastT = now;
    ctx.clock.elapsed += dt;
    for (const m of __MODULES) m.inst?.update?.(dt, ctx);
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""
        elif blueprint.domain == "svg":
            html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>VisualOcean V5 SVG Scene</title>
<style>html,body{{margin:0;padding:0;width:{w}px;height:{h}px;overflow:hidden;background:#111;}}svg{{display:block;width:{w}px;height:{h}px;}}</style>
</head>
<body>
<svg id="vo-svg" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg"></svg>
<script>
{params_js}
(() => {{
  const W = {w}, H = {h};
  const svg = document.getElementById('vo-svg');
  const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
  defs.setAttribute('id', 'vo-defs');
  svg.appendChild(defs);
  const frontOverlay = document.createElementNS('http://www.w3.org/2000/svg', 'g');
  frontOverlay.setAttribute('id', 'vo-front');
  frontOverlay.setAttribute('pointer-events', 'none');
  svg.appendChild(frontOverlay);
  const ctx = {{ width: W, height: H, params: window.SCENE_PARAMS, svg, defs, frontOverlay, state: {{}}, clock: {{ elapsed: 0 }} }};
  const __MODULES = [];
{mod_js}
  function syncSvg(patch) {{
    syncParams(patch);
    const p = ctx.params;
    svg.style.background = p.bgHex || '#111';
    for (const [name, value] of Object.entries({{ bg: p.bgHex, mid: p.midHex, fg: p.fgHex, sub: p.subjectHex }}))
      svg.style.setProperty('--vo-' + name, value || '#111');
  }}
  function measure(group) {{
    try {{
      const box = group.getBBox();
      const matrix = svg.getScreenCTM().inverse().multiply(group.getScreenCTM());
      const points = [[0,0], [1,0], [0,1], [1,1]].map(([i,j]) =>
        new DOMPoint(box.x + i * box.width, box.y + j * box.height).matrixTransform(matrix));
      const xs = points.map(p => p.x), ys = points.map(p => p.y);
      const x = Math.min(...xs), y = Math.min(...ys);
      const width = Math.max(...xs) - x, height = Math.max(...ys) - y;
      if (width > 0 && height > 0) return {{ x, y, width, height, cx: x + width/2, cy: y + height/2 }};
    }} catch (_) {{}}
    return null;
  }}
  syncSvg();
  let subjectGroup = null;
  for (const m of __MODULES) {{
    const grp = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    grp.setAttribute('id', m.meta.id);
    svg.insertBefore(grp, frontOverlay);
    m.group = grp;
    ctx.layerGroup = grp;
    if (m.inst && typeof m.inst.init === 'function') m.inst.init(ctx);
    if (m.meta.role === 'subject') {{
      subjectGroup = grp;
      ctx.stage.subjectBounds = measure(grp);
    }}
    if (m.meta.role === 'materials_fx') {{
      // Guard against accidental full-viewport opaque backdrop rects or giant radial haze ellipses in layer=2 FX
      try {{
        for (const el of grp.querySelectorAll('rect,ellipse,circle')) {{
          const box = el.getBBox();
          const areaRatio = (box.width * box.height) / Math.max(1, W * H);
          const op = el.hasAttribute('opacity') ? Number(el.getAttribute('opacity')) : (el.hasAttribute('fill-opacity') ? Number(el.getAttribute('fill-opacity')) : 1.0);
          const fill = String(el.getAttribute('fill') || '').trim().toLowerCase();
          if (areaRatio >= 0.36 && fill && fill !== 'none' && Number.isFinite(op) && op > 0.14) {{
            el.setAttribute('opacity', '0');
          }}
        }}
      }} catch (_) {{}}
    }}
  }}
  window.__voProbe = {{ getTelemetry() {{
    const b = subjectGroup && measure(subjectGroup);
    const norm = b && [b.x/W, b.y/H, (b.x+b.width)/W, (b.y+b.height)/H];
    return {{ subject_bbox_px: b, subject_bbox_norm: norm, ...spatialKeys(),
      edge_clip_alert: !!norm && (norm[0] < 0 || norm[1] < 0 || norm[2] > 1 || norm[3] > 1),
      group_element_counts: Object.fromEntries(__MODULES.map(m => [m.meta.id, m.group.querySelectorAll('*').length])) }};
  }} }};
  function render(dt) {{
    for (const m of __MODULES) {{
      ctx.layerGroup = m.group;
      if (m.inst && typeof m.inst.update === 'function') m.inst.update(dt, ctx);
    }}
  }}
  window.__voApplyParams = patch => {{
    syncSvg(patch);
    notifyParams();
    render(0.016);
    return true;
  }};
  let lastT = performance.now();
  function tick(now) {{
    const dt = Math.min(0.05, (now - lastT) / 1000.0);
    lastT = now;
    ctx.clock.elapsed += dt;
    syncSvg();
    render(dt);
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""
        else:
            # Shared 2D Canvas & Pixel Game deterministic runtime
            pixel_mode = blueprint.domain == "pixel"
            html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>VisualOcean V5 {'Pixel Game' if pixel_mode else '2D Canvas'}</title>
<style>html,body{{margin:0;padding:0;width:{w}px;height:{h}px;overflow:hidden;background:#111;}}canvas{{display:block;image-rendering:{'pixelated' if pixel_mode else 'auto'};}}</style>
</head>
<body>
<canvas id="vo-canvas" width="{w}" height="{h}"></canvas>
<script>
{params_js}
(() => {{
  const W = {w}, H = {h};
  const canvas = document.getElementById('vo-canvas');
  const g = canvas.getContext('2d');
{_PIXEL_DRAW_TELEMETRY if pixel_mode else ''}
  {'g.imageSmoothingEnabled = false;' if pixel_mode else ''}
  const state = {{ mode: '{'menu' if pixel_mode else 'play'}', keys: {{}}, camera: {{ x: 0, y: 0 }}, score: 0, hp: 5 }};
  window.startGame = () => {{ state.mode = 'play'; }};
  window.addEventListener('keydown', e => {{
    state.keys[e.code] = true;
    if (state.mode === 'menu' && (e.code === 'Enter' || e.code === 'Space')) state.mode = 'play';
  }});
  window.addEventListener('keyup', e => {{ state.keys[e.code] = false; }});
  canvas.addEventListener('click', () => {{ if (state.mode === 'menu') state.mode = 'play'; }});

  const ctx = {{ width: W, height: H, params: window.SCENE_PARAMS, canvas, g, state, clock: {{ elapsed: 0 }} }};
  const __MODULES = [];
{mod_js}
  for (const m of __MODULES) {{ if (m.inst && typeof m.inst.init === 'function') m.inst.init(ctx); }}
  window.__voProbe = {{ getTelemetry() {{
    const player = state.player;
    let pos = null, ground = null, gap = null;
    if (player && Number.isFinite(player.x) && Number.isFinite(player.y)) {{
      const {{ x, y }} = player;
      const feet = player.anchor === 'feet' || player.anchorAtFeet === true;
      const w = Math.max(0, Number(player.w ?? player.width) || 0);
      const h = Math.max(0, Number(player.h ?? player.height) || 0);
      const left = feet ? x - w / 2 : x, right = left + w;
      const bottom = feet ? y : y + h;
      pos = {{ x, y }};
      ground = ctx.getGroundY((left + right) / 2, 0);
      let support = Infinity;
      if (Array.isArray(state.platforms)) for (const p of state.platforms) {{
        if (!p) continue;
        const px = p.x ?? p.left, top = p.y ?? p.top, end = p.right ?? (px + (p.w ?? p.width));
        if (![px, top, end].every(Number.isFinite) || end <= px) continue;
        const overlap = w > 0 ? left < end && right > px : x >= px && x < end;
        if (overlap && top >= bottom - h) support = Math.min(support, top);
      }}
      if (Number.isFinite(support)) ground = support;
      gap = ground - bottom;
    }}
    return {{ mode: state.mode, player_pos: pos, ground_y_at_player: ground, ground_gap: gap,
      {'hud_text_errors: __voTextErrors.slice(), nan_draw_calls: __voNanDraws,' if pixel_mode else ''}
      ...spatialKeys() }};
  }} }};
  function render(dt) {{
    g.clearRect(0, 0, W, H);
    {'g.imageSmoothingEnabled = false;' if pixel_mode else ''}
    for (const m of __MODULES) {{ if (m.inst && typeof m.inst.update === 'function') m.inst.update(dt, ctx); }}
  }}
  window.__voApplyParams = patch => {{
    syncParams(patch);
    notifyParams();
    render(0.016);
    return true;
  }};
  let lastT = performance.now();
  function tick(now) {{
    const dt = Math.min(0.05, (now - lastT) / 1000.0);
    lastT = now;
    ctx.clock.elapsed += dt;
    syncParams();
    render(dt);
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""

        out_path_str = None
        if out_html is not None:
            p = Path(out_html)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(html, encoding="utf-8")
            out_path_str = str(p)

        return {
            "ok": True,
            "validation": val,
            "html": html,
            "out_html": out_path_str,
            "domain": blueprint.domain,
            "module_ids": [m.id for m in modules],
        }
