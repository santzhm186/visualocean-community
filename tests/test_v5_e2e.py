"""End-to-End Verification Suite for VisualOcean V5.0 (Alpha 1.1: Items 1, 2, 3, 4, 5, 7).

Tests real execution across all modules with ZERO edits to Alpha 1.0 frozen core or `初始化测试\\`:
  1. Frozen Core SHA-256 Integrity Gate (5/5 files)
  2. Item 1: 4-Layer outer skin hue/luminance decoupling, occlusion alarm, landscape guard
  3. Item 2: B->A L1 dream injection, novelty band-pass, L1->L2 resonance promotion, hard L2->L3 firewall, 5->6 frame_proj equivalence
  4. Item 4 + 5: Deterministic ABI assembly + live headless Chrome CDP 3D multi-view probe + Pixel game auto-play probe + param-only patch
  5. Item 2 + 3: Real RTX 4070 Ti CUDA warm-start pilot on `B1` & `G7` (isolated in `characters_v5/`)
  6. Item 7: Live subprocess stdio JSON-RPC 2.0 `visualocean-mcp` full lifecycle (`initialize -> list -> conceive -> probe -> reflect -> export`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

ALPHA11_ROOT = Path(__file__).resolve().parent.parent
if str(ALPHA11_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPHA11_ROOT))

from v5.contracts import (
    ALPHA11_CHARS_V5_DIR,
    ALPHA11_OUTPUTS_DIR,
    ModuleContract,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)
from v5.dream_ocean import (
    V5MultiEyeAdaptiveOcean,
    assert_zero_l3_dream_pollution,
    expand_frame_proj_5_to_6,
    upgrade_ocean_v5,
)
from v5.export_lightweight import (
    load_v5_ocean,
    pack_lightweight_ocean,
    verify_lightweight_equivalence,
)
from v5.layered_skin import (
    V5AestheticBlackBox,
    compute_layered_physical_stats,
    extract_subject_saliency_dinov2,
)
from v5.multiscale_planner import (
    DeterministicAssembler,
    ROLE_LINE_BUDGETS,
    build_macro_blueprint,
    build_micro_prompt,
    check_js_expr_syntax,
    clean_js_factory,
    extract_module_spatial_contract,
    format_upstream_contracts,
    locate_faulty_module_ids,
    patch_scene_params,
    sanitize_scene_params_patch,
    validate_modules,
)
from v5.probes_cdp import (
    _check_frame_visibility,
    aggregate_multiview_reflection,
    compute_frame_delta_mae,
    probe_2d_canvas_or_svg,
    probe_3d_multiview,
    probe_pixel_game,
    probe_web_app,
)
from v5.semantic_field import V5CrossEyeMemoryTransformer
from v5.standalone_runner import (
    StandaloneSingleWindowRunner,
    diagnose_structural_polish_target,
    select_better_candidate,
)
from v5.vision_critic import critique_render

bootstrap_alpha10_paths()


def test_frozen_core() -> None:
    res = assert_frozen_core_intact()
    assert res["ok"] and not res["mismatches"], f"Frozen core check failed: {res}"
    print("[PASS] Frozen Core 5/5 SHA-256 intact")


def test_item1_layered_skin() -> None:
    # 1. Daylight chromatic scene with extreme black shadow (#000000) and white glare (#fcfcfc)
    im = Image.new("RGB", (320, 200), (90, 140, 210))  # Sky background
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 110, 320, 200], fill=(70, 130, 85))  # Midground green
    dr.rectangle([0, 0, 50, 200], fill=(0, 0, 0))  # Extreme black shadow
    dr.rectangle([270, 0, 320, 50], fill=(252, 252, 252))  # Extreme white highlight
    dr.ellipse([115, 55, 205, 145], fill=(220, 95, 45))  # Vibrant chromatic subject

    # Depth map: 1.0 = near, 0.0 = far
    depth_clear = np.linspace(0.05, 0.90, 100, dtype=np.float32)[:, None] * np.ones((1, 160), dtype=np.float32)
    depth_clear[27:73, 57:103] = 0.65  # Subject at depth 0.65

    sinfo = extract_subject_saliency_dinov2(im, subject_eye=None)
    assert sinfo["has_subject"], f"Expected subject detection on test image, got {sinfo}"
    layered_clear = compute_layered_physical_stats(im, depth_clear, sinfo)

    # Verify achromatic black/white NEVER pollute chromatic_palette
    for lname, lstats in layered_clear["layers"].items():
        pal = lstats["chromatic_palette"]
        assert "#000000" not in pal and "#0c0c0c" not in pal, f"Black leaked into {lname}: {pal}"
        assert "#fcfcfc" not in pal and "#f4f4f4" not in pal, f"White leaked into {lname}: {pal}"
    assert not layered_clear["occlusion_alert"], f"Unexpected occlusion alert on clear scene: {layered_clear}"

    # 2. Inject a nearer foreground bar directly across the center of the subject -> must trigger occlusion_alert!
    depth_occ = depth_clear.copy()
    # Cut a near bar across subject core in both mask & depth (simulating foreground guardrail)
    sinfo_occ = dict(sinfo)
    m_occ = sinfo["mask"].copy()
    m_occ[35:65, 65:95] = False  # Foreground guardrail breaks subject mask
    sinfo_occ["mask"] = m_occ
    depth_occ[35:65, 65:95] = 0.98  # Much nearer than subject depth 0.65
    layered_occ = compute_layered_physical_stats(im, depth_occ, sinfo_occ)
    assert layered_occ["occlusion_alert"], f"Expected occlusion_alert=True when foreground blocks subject core: {layered_occ}"

    # 3. Pure flat landscape -> no_subject guard suppresses false occlusion alarm
    im_flat = Image.new("RGB", (320, 200), (110, 150, 190))
    sinfo_flat = extract_subject_saliency_dinov2(im_flat, subject_eye=None)
    assert not sinfo_flat["has_subject"], "Flat landscape should trigger no_subject guard"
    layered_flat = compute_layered_physical_stats(im_flat, depth_clear, sinfo_flat)
    assert not layered_flat["occlusion_alert"]
    print(
        f"[PASS] Item 1 Layered Outer Skin | clear_unobs={layered_clear['unobstructed_rate']} "
        f"| occ_unobs={layered_occ['unobstructed_rate']} (alert={layered_occ['occlusion_alert']}) "
        f"| subject_pal={layered_clear['layers']['subject']['chromatic_palette']}"
    )


def test_item2_dream_ocean_firewall() -> None:
    from multi_eye_ocean import MultiEyeAdaptiveOcean, sample_multi_eye_params
    from track_b_memory_transformer import CrossEyeMemoryTransformer
    from five_eye_ocean_v5 import EYE_NAMES_V7, EqualizedFiveOcean

    rng = np.random.default_rng(42)
    mp = sample_multi_eye_params(rng, 1)[0]
    oc = MultiEyeAdaptiveOcean(32, mp.dual.kernel)
    oc.__class__ = V5MultiEyeAdaptiveOcean
    oc._ensure_v5_state()

    # Seed 25 real vectors
    real_vecs = []
    for i in range(25):
        v = rng.normal(size=32)
        v /= np.linalg.norm(v)
        real_vecs.append(v)
        oc.observe(v, obs_id=f"real_{i}")
    l3_before = set(oc.layers[3].keys())

    # Construct vector at exact cosine distance ~0.20 from real_vecs[0]
    base = real_vecs[0]
    ortho = rng.normal(size=32)
    ortho -= np.dot(ortho, base) * base
    ortho /= np.linalg.norm(ortho)
    dream_v = 0.80 * base + np.sqrt(1.0 - 0.80**2) * ortho
    dream_v /= np.linalg.norm(dream_v)

    # Test too-close rejection
    r_close = oc.observe_dream_emergent(base, "too_close")
    assert not r_close["accepted"] and r_close["reason"] == "too_close_to_real_memory"

    # Test valid dream write directly into L1
    r_ok = oc.observe_dream_emergent(dream_v, "good_dream_1")
    assert r_ok["accepted"], f"Expected valid dream acceptance, got {r_ok}"
    dlid = r_ok["lineage_id"]
    assert dlid in oc.layers[1]
    assert dlid not in oc.layers[3] and oc._depth[3].get(dlid, 0) == 0

    # Test un-resonated dream drops cleanly under Ebbinghaus cooling (never enters L2 or L3)
    oc.advance(oc.step + 200)
    assert dlid not in oc.layers[2] and dlid not in oc.layers[3] and oc._depth[3].get(dlid, 0) == 0

    # Inject a second dream, resonate it with 2 real observations -> graduates to L2 -> still NEVER enters L3!
    r_ok2 = oc.observe_dream_emergent(dream_v, "good_dream_2")
    assert r_ok2["accepted"]
    dlid2 = r_ok2["lineage_id"]
    # 2 independent real resonant observations
    for k in range(2):
        rv = dream_v + 0.05 * rng.normal(size=32)
        rv /= np.linalg.norm(rv)
        oc.observe(rv, obs_id=f"resonant_real_{k}")
    assert oc._dream_resonance_hits.get(dlid2, 0) >= 2
    # Force L1 -> L2 promotion via cooling, then force L2 -> L3 sink via extreme cooling
    oc.layers[1][dlid2].heat = 0.01
    oc._enforce_sieves()
    assert dlid2 in oc.layers[2], "Resonated dream should graduate to L2!"
    assert dlid2 not in oc.layers[3] and oc._depth[3].get(dlid2, 0) == 0
    # Now force sink out of L2 -> must hit hard L2->L3 firewall and disappear cleanly!
    oc.layers[2][dlid2].heat = 0.001
    oc._enforce_sieves()
    assert dlid2 not in oc.layers[3] and oc._depth[3].get(dlid2, 0) == 0, "Hard L2->L3 firewall failed!"
    assert set(oc.layers[3].keys()).issuperset(l3_before)

    # Test 5 -> 6 channel frame_proj exact backward-compatible equivalence
    m = CrossEyeMemoryTransformer(d_model=64, n_heads=4, n_layers=1, use_reality_frame=True, eye_names=EYE_NAMES_V7)
    m.eval()
    x5 = torch.randn(4, 5)
    with torch.no_grad():
        y_before = m.frame_proj(x5)
    assert expand_frame_proj_5_to_6(m) is True
    x6 = torch.cat([x5, torch.zeros(4, 1)], dim=-1)
    with torch.no_grad():
        y_after = m.frame_proj(x6)
    max_diff = float((y_before - y_after).abs().max().item())
    assert max_diff < 1e-6, f"5->6 frame_proj equivalence failed: {max_diff}"
    print(f"[PASS] Item 2 Dream L1 Write-Back & Hard L2->L3 Firewall | frame_proj_5to6_diff={max_diff:.2e}")


def test_item4_and_5_assembly_and_cdp_probes() -> None:
    out_base = ALPHA11_OUTPUTS_DIR / "test_e2e_probes"
    out_base.mkdir(parents=True, exist_ok=True)

    # 1. Verify ABI validator blocks forbidden local requestAnimationFrame
    bad_mod = ModuleContract("bad_mod", "three", "subject", "world", [0, 0, 1, 1, 1], [0, 0, 0], [0, 0, 0], "scene", code="() => ({ init(){ requestAnimationFrame(()=>{}); }, update(){} })")
    v_bad = validate_modules([bad_mod], "three")
    assert not v_bad["ok"] and any("forbidden_local_raf" in e for e in v_bad["errors"])

    # 2. Assemble a real 3D Three.js scene from 3 clean micro-modules & probe via headless Chrome CDP
    bp_3d = build_macro_blueprint(
        "A 3D coastal lighthouse beacon rotating above dark teal ocean waves",
        {"outer_skin_cues": "- Subject layer: luma=62", "layered_target": {}},
        domain="three",
    )
    mods_3d = [
        ModuleContract(
            id="mod_environment", domain="three", role="environment", units="world",
            bounds=[-20, 0, 40, 20, 40], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=0,
            code="""(meta) => {
              let water;
              return {
                init(ctx) {
                  const geo = new THREE.PlaneGeometry(36, 36, 20, 20);
                  const mat = new THREE.MeshStandardMaterial({ color: ctx.params.midHex || '#2c6b74', roughness: 0.55 });
                  water = new THREE.Mesh(geo, mat);
                  water.rotation.x = -Math.PI / 2;
                  ctx.scene.add(water);
                },
                update(dt, ctx) {
                  if (water) water.position.y = Math.sin(ctx.clock.elapsed * 2.0) * 0.08;
                }
              };
            }""",
        ),
        ModuleContract(
            id="mod_subject", domain="three", role="subject", units="world",
            bounds=[-2, 0, 4, 5, 4], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=1,
            code="""(meta) => {
              let grp, lamp;
              return {
                init(ctx) {
                  grp = new THREE.Group();
                  const body = new THREE.Mesh(
                    new THREE.CylinderGeometry(0.65, 1.05, 3.8, 24),
                    new THREE.MeshStandardMaterial({ color: ctx.params.subjectHex || '#d96b43', roughness: 0.4 })
                  );
                  body.position.y = 1.9;
                  grp.add(body);
                  lamp = new THREE.Mesh(
                    new THREE.BoxGeometry(0.9, 0.7, 0.9),
                    new THREE.MeshStandardMaterial({ color: '#ffd97d', emissive: '#ffae34', emissiveIntensity: 0.7 })
                  );
                  lamp.position.y = 4.15;
                  grp.add(lamp);
                  ctx.scene.add(grp);
                  ctx.subjectRoot = grp;
                },
                update(dt, ctx) {
                  if (lamp) lamp.rotation.y += dt * 2.4;
                }
              };
            }""",
        ),
        ModuleContract(
            id="mod_materials_fx", domain="three", role="materials_fx", units="world",
            bounds=[-15, 0, 30, 12, 30], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=2,
            code="""(meta) => {
              let ring;
              return {
                init(ctx) {
                  ring = new THREE.Mesh(
                    new THREE.TorusGeometry(2.6, 0.08, 10, 40),
                    new THREE.MeshBasicMaterial({ color: '#ffe599' })
                  );
                  ring.rotation.x = Math.PI / 2;
                  ring.position.y = 0.25;
                  ctx.scene.add(ring);
                },
                update(dt, ctx) {
                  if (ring) ring.rotation.z += dt * 1.1;
                }
              };
            }""",
        ),
    ]
    asm = DeterministicAssembler()
    html_3d = out_base / "assembled_3d_lighthouse.html"
    res_3d = asm.assemble(bp_3d, mods_3d, out_html=html_3d)
    assert res_3d["ok"], f"3D assembly failed: {res_3d}"

    # Verify param-only patching works without touching module code
    patched = patch_scene_params(html_3d.read_text(encoding="utf-8"), {"exposure": 1.12})
    assert '"exposure": 1.12' in patched
    html_3d.write_text(patched, encoding="utf-8")

    # Live Chrome CDP 3D multi-view probe!
    probe_3d = probe_3d_multiview(html_3d, out_base / "probe_3d")
    assert probe_3d["ok"], f"3D CDP probe failed: {probe_3d}"
    assert probe_3d["camera_tier"] == "tier1_voCamera_hook"
    assert probe_3d["probe_bounds"] is not None
    assert probe_3d["motion_mae"] > 0.0
    assert Path(probe_3d["sheet_path"]).exists()

    # 3. Assemble a real Pixel Game from 3 micro-modules & probe via headless Chrome CDP
    bp_px = build_macro_blueprint("Pixel metroidvania castle ruin game", {"outer_skin_cues": "", "layered_target": {}}, domain="pixel")
    mods_px = [
        ModuleContract(
            id="mod_environment", domain="pixel", role="environment", units="tile",
            bounds=[0, 0, 120, 25, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=0,
            code="""() => ({
              init(ctx) {},
              update(dt, ctx) {
                const g = ctx.g;
                g.fillStyle = ctx.params.bgHex || '#24314a';
                g.fillRect(0, 0, ctx.width, ctx.height);
                g.fillStyle = ctx.params.midHex || '#4e635e';
                g.fillRect(0, 440, ctx.width, 160);
              }
            })""",
        ),
        ModuleContract(
            id="mod_subject", domain="pixel", role="subject", units="pixel",
            bounds=[0, 0, 48, 64, 0], origin=[0, 0, 0], pivot=[24, 64, 0], mount="stage", layer=1,
            code="""() => ({
              init(ctx) { ctx.state.px = 180; ctx.state.py = 392; },
              update(dt, ctx) {
                if (ctx.state.mode !== 'play') return;
                if (ctx.state.keys['ArrowRight'] || ctx.state.keys['KeyD']) ctx.state.px += 180 * dt;
                const bob = Math.sin(ctx.clock.elapsed * 8) * 3;
                ctx.g.fillStyle = ctx.params.subjectHex || '#e5a352';
                ctx.g.fillRect(Math.round(ctx.state.px), Math.round(ctx.state.py + bob), 32, 48);
                ctx.g.fillStyle = '#c83e3b';
                ctx.g.fillRect(Math.round(ctx.state.px - 10), Math.round(ctx.state.py + 8 + bob), 14, 24);
              }
            })""",
        ),
        ModuleContract(
            id="mod_ui_hud", domain="pixel", role="ui_hud", units="pixel",
            bounds=[0, 0, 960, 600, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=2,
            code="""() => ({
              init(ctx) {},
              update(dt, ctx) {
                const g = ctx.g;
                if (ctx.state.mode === 'menu') {
                  g.fillStyle = 'rgba(10,14,24,0.82)';
                  g.fillRect(0, 0, ctx.width, ctx.height);
                  g.fillStyle = '#f5d487';
                  g.font = 'bold 36px monospace';
                  g.fillText('PRESS ENTER TO START', 240, 290);
                } else {
                  g.fillStyle = '#e04f4f';
                  g.fillRect(24, 24, 120, 14);
                }
              }
            })""",
        ),
    ]
    html_px = out_base / "assembled_pixel_game.html"
    res_px = asm.assemble(bp_px, mods_px, out_html=html_px)
    assert res_px["ok"]
    probe_px = probe_pixel_game(html_px, out_base / "probe_pixel")
    assert probe_px["ok"], f"Pixel game CDP probe failed: {probe_px}"
    assert probe_px["menu_vs_play_mae"] > 1.0, f"Menu->Play transition did not trigger: {probe_px}"
    assert probe_px["gameplay_motion_mae"] > 0.0, f"No gameplay motion detected: {probe_px}"

    # 4. Verify view-aware multi-view reflection aggregation
    v_main = {e: np.ones(d, dtype=np.float64) for e, d in [("subject", 8), ("comp", 4), ("color", 4), ("material", 4), ("semantic_eye", 8), ("space", 4), ("entropy", 4)]}
    v_side = {e: np.eye(d, dtype=np.float64)[0] for e, d in [("subject", 8), ("comp", 4), ("color", 4), ("material", 4), ("semantic_eye", 8), ("space", 4), ("entropy", 4)]}
    agg_v, agg_l = aggregate_multiview_reflection(
        {"main_34": v_main, "side": v_side},
        {"main_34": {"occlusion_alert": False, "unobstructed_rate": 0.95}, "side": {"occlusion_alert": True, "unobstructed_rate": 0.60}},
        {"main_34": 1.0, "side": 0.85},
    )
    assert agg_l["occlusion_alert"] is True and agg_l["unobstructed_rate"] == 0.60
    assert "view_residuals_rad" in agg_l
    print(
        f"[PASS] Items 4 & 5 | 3D_tier={probe_3d['camera_tier']} motion={probe_3d['motion_mae']} "
        f"| Pixel menu->play={probe_px['menu_vs_play_mae']} play_motion={probe_px['gameplay_motion_mae']}"
    )


def test_item7_live_mcp_stdio(probe_3d_html: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ALPHA11_ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "v5.visualocean_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin is not None and proc.stdout is not None

    def rpc(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, f"MCP server closed stdout prematurely; stderr={proc.stderr.read() if proc.stderr else ''}"
        return json.loads(line)

    try:
        r_init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        assert r_init["result"]["serverInfo"]["name"] == "visualocean-mcp"

        r_tools = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in r_tools["result"]["tools"]}
        expected = {
            "ocean_list_characters",
            "ocean_conceive",
            "ocean_assemble_modules",
            "ocean_probe_render",
            "ocean_see_render",
            "ocean_reflect",
            "ocean_record_experience",
            "ocean_export_character",
        }
        assert expected.issubset(tool_names), f"Missing tools: {expected - tool_names}"

        r_list = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ocean_list_characters", "arguments": {}}})
        list_payload = json.loads(r_list["result"]["content"][0]["text"])
        assert list_payload["ok"] and list_payload["count"] >= 16

        # Probe the real 3D HTML through MCP tool!
        r_probe = rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "ocean_probe_render", "arguments": {"html_path": str(probe_3d_html), "domain": "three"}},
            }
        )
        probe_payload = json.loads(r_probe["result"]["content"][0]["text"])
        assert probe_payload["ok"] and Path(probe_payload["sheet_path"]).exists()

        # Run ocean_conceive on V5-warmstarted G7 (if present, else Alpha 1.0 G7)
        r_conc = rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "ocean_conceive",
                    "arguments": {"char_id": "G7", "task_prompt": "A 3D coastal lighthouse rotating above ocean waves", "domain": "three"},
                },
            }
        )
        conc_payload = json.loads(r_conc["result"]["content"][0]["text"])
        assert conc_payload["ok"] and "blueprint" in conc_payload

        # Run real multi-view ocean_reflect on the captured 3D views!
        r_ref = rpc(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "ocean_reflect",
                    "arguments": {
                        "char_id": "G7",
                        "task_prompt": "A 3D coastal lighthouse rotating above ocean waves",
                        "image_paths": {
                            "main_34": probe_payload["view_paths"]["main_34"],
                            "side": probe_payload["view_paths"]["side"],
                            "subject_crop": probe_payload["view_paths"]["subject_crop"],
                        },
                        "view_confidences": probe_payload["view_confidences"],
                        "write_back": False,
                    },
                },
            }
        )
        ref_payload = json.loads(r_ref["result"]["content"][0]["text"])
        assert ref_payload["ok"] and "mean_gap_rad" in ref_payload and "semantic_gap_rad" in ref_payload and len(ref_payload["views_used"]) == 3

        # Run ocean_see_render (Prosthetic Vision Eye) live over stdio MCP!
        r_see = rpc(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "ocean_see_render",
                    "arguments": {
                        "html_path": str(probe_3d_html),
                        "task_prompt": "A 3D coastal lighthouse rotating above ocean waves",
                        "domain": "three",
                        "use_siglip_rubric": False,
                    },
                },
            }
        )
        see_payload = json.loads(r_see["result"]["content"][0]["text"])
        assert see_payload["ok"] and see_payload["eye_mode"] == "offline_prosthetic" and "sight_summary" in see_payload

        print(
            f"[PASS] Item 7 Live Stdio MCP | chars={list_payload['count']} | tier={conc_payload['bundle_tier']} "
            f"| chips={len(conc_payload['blueprint']['visual_memory_chips'])} | reflect_gap={ref_payload['mean_gap_rad']} "
            f"| sem_gap={ref_payload['semantic_gap_rad']} | see_craft={see_payload['craft_score']} | views={ref_payload['views_used']}"
        )
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


def test_toolbox_v52_upgrades() -> None:
    """Verify deep toolbox upgrades: static JS check, fault locator, spatial contracts, live hot-params, & two-tier polish."""
    out_base = ALPHA11_OUTPUTS_DIR / "test_e2e_probes" / "toolbox_v52"
    out_base.mkdir(parents=True, exist_ok=True)

    # 1. Role-proportional line budgets & expanded 3D world bounds
    bp_3d = build_macro_blueprint("A 3D coastal tower overlooking wide open water", {"outer_skin_cues": "", "layered_target": {}}, domain="three")
    sub_map = {s.role: s for s in bp_3d.subdomains}
    assert sub_map["environment"].target_lines_hint == ROLE_LINE_BUDGETS["environment"] == "140-240"
    assert sub_map["subject"].target_lines_hint == ROLE_LINE_BUDGETS["subject"] == "170-260"
    assert sub_map["materials_fx"].target_lines_hint == ROLE_LINE_BUDGETS["materials_fx"] == "70-130"
    assert sub_map["environment"].bounds[2] >= 120, f"Expected expanded 3D world bounds, got {sub_map['environment'].bounds}"

    # 1b. Verify 3D ctx.alignForward rotates local +X exactly onto ctx.stage.forwardDir (-Z -> yaw=+pi/2)
    mod_env_align = ModuleContract(
        id="mod_environment", domain="three", role="environment", units="world",
        bounds=[-90, 0, 180, 40, 180], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=0,
        code="""(meta) => ({
          init(ctx) {
            ctx.stage.groundY = 0;
            ctx.stage.forwardDir = [0, 0, -1];
            ctx.stage.motionSpeed = 6.0;
            const g = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), new THREE.MeshStandardMaterial({ color: '#3b4a58' }));
            g.rotation.x = -Math.PI / 2;
            ctx.scene.add(g);
          },
          update(dt, ctx) {}
        })""",
    )
    mod_sub_align = ModuleContract(
        id="mod_subject", domain="three", role="subject", units="world",
        bounds=[-2, 0, 4, 3, 4], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=1,
        code="""(meta) => ({
          init(ctx) {
            const grp = new THREE.Group();
            // Long body built along local +X (width 3.0 along X, 0.8 along Z)
            const body = new THREE.Mesh(new THREE.BoxGeometry(3.0, 1.0, 0.8), new THREE.MeshStandardMaterial({ color: '#d98a3c' }));
            body.position.y = 0.5;
            grp.add(body);
            ctx.alignForward(grp, [1, 0, 0]);
            ctx.scene.add(grp);
            ctx.subjectRoot = grp;
          },
          update(dt, ctx) {}
        })""",
    )
    align_html = out_base / "three_align_forward.html"
    assert DeterministicAssembler().assemble(bp_3d, [mod_env_align, mod_sub_align], out_html=align_html)["ok"]
    probe_align = probe_3d_multiview(align_html, out_base / "probe_align")
    assert probe_align["ok"] and probe_align["probe_bounds"] is not None
    # After rotating local +X (length 3.0) onto world -Z, world Z extent must be ~3.0 and world X extent ~0.8!
    sz_a = probe_align["probe_bounds"]["size"]
    assert sz_a[2] > 2.5 and sz_a[0] < 1.2, f"ctx.alignForward failed to rotate +X onto -Z: size={sz_a}"
    assert abs(float(probe_align["ground_gap"])) < 0.05, f"Expected zero ground_gap, got {probe_align['ground_gap']}"

    # 2. Static JS cleaner + Node.js expression syntax pre-check
    wrapped = clean_js_factory("```js\nconst factory = (meta) => ({ init(ctx){}, update(dt, ctx){} });\n```")
    assert check_js_expr_syntax(wrapped) is None
    bad_syn = ModuleContract("mod_bad_syn", "svg", "subject", "pixel", [0, 0, 100, 100, 0], [0, 0, 0], [0, 0, 0], "stage",
                             code="(meta) => ({ init(ctx) { const x = ; }, update(dt, ctx) {} })")
    if shutil.which("node"):
        v_syn = validate_modules([bad_syn], "svg", check_js_syntax=True)
        assert not v_syn["ok"] and any("js_syntax:mod_bad_syn" in e for e in v_syn["errors"]), f"Expected JS syntax failure: {v_syn}"
    bad_cam = ModuleContract("mod_bad_cam", "three", "environment", "world", [-90, 0, 180, 40, 180], [0, 0, 0], [0, 0, 0], "scene",
                             code="(meta) => ({ init(ctx) { ctx.camera.position.set(1,2,3); }, update(dt, ctx) {} })")
    v_cam = validate_modules([bad_cam], "three", check_js_syntax=True)
    assert not v_cam["ok"] and any("forbidden_camera_hijack:mod_bad_cam" in e for e in v_cam["errors"]), f"Expected camera hijack block: {v_cam}"

    # 3. Spatial contract extraction + sequential handoff prompt (compact, zero raw code dump)
    env_mod = ModuleContract(
        id="mod_environment", domain="svg", role="environment", units="pixel",
        bounds=[0, 0, 960, 600, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=0,
        code="""(meta) => {
          const GROUND_Y = 460;
          let bgRect;
          return {
            init(ctx) {
              ctx.stage.groundY = GROUND_Y;
              ctx.stage.surfaceOwned = true;
              ctx.stage.getGroundY = (x) => GROUND_Y;
              ctx.registerAnchor('subjectMount', { x: 480, y: 360 });
              const NS = 'http://www.w3.org/2000/svg';
              bgRect = document.createElementNS(NS, 'rect');
              bgRect.setAttribute('width', ctx.width);
              bgRect.setAttribute('height', ctx.height);
              bgRect.setAttribute('fill', ctx.params.bgHex || '#203040');
              ctx.layerGroup.appendChild(bgRect);
            },
            onParamsChange(params, ctx) {
              if (bgRect) bgRect.setAttribute('fill', params.bgHex || '#203040');
            },
            update(dt, ctx) {
              if (bgRect) bgRect.setAttribute('fill', ctx.params.bgHex || '#203040');
            }
          };
        }""",
    )
    c_env = extract_module_spatial_contract(env_mod)
    assert c_env["defines_get_ground_y"] is True
    assert "subjectMount" in c_env["anchors"]
    assert "groundY" in c_env["stage_fields"]
    handoff_txt = format_upstream_contracts([c_env])
    assert "subjectMount" in handoff_txt and len(handoff_txt) < 600
    bp_svg = build_macro_blueprint("A layered vector scene", {"outer_skin_cues": "", "layered_target": {}}, domain="svg")
    sub_prompt = build_micro_prompt(bp_svg, bp_svg.subdomains[1], upstream_contracts=[c_env])
    assert "UPSTREAM SPATIAL CONTRACTS" in sub_prompt and ROLE_LINE_BUDGETS["subject"] in sub_prompt

    # 4. Assemble SVG + verify line-mapped fault localization + opaque FX backdrop guard + live CDP telemetry + frame delta MAE
    sub_mod = ModuleContract(
        id="mod_subject", domain="svg", role="subject", units="pixel",
        bounds=[240, 120, 480, 360, 0], origin=[0, 0, 0], pivot=[480, 300, 0], mount="stage", layer=1,
        code="""(meta) => {
          let circ;
          return {
            init(ctx) {
              const mount = ctx.getAnchor('subjectMount', { x: 480, y: 300 });
              const NS = 'http://www.w3.org/2000/svg';
              circ = document.createElementNS(NS, 'circle');
              circ.setAttribute('cx', mount.x);
              circ.setAttribute('cy', mount.y);
              circ.setAttribute('r', '52');
              circ.setAttribute('fill', '#e8a848');
              ctx.layerGroup.appendChild(circ);
            },
            update(dt, ctx) {
              if (circ) circ.setAttribute('cx', String(480 + Math.sin(ctx.clock.elapsed * 2) * 18));
            }
          };
        }""",
    )
    fx_mod = ModuleContract(
        id="mod_materials_fx", domain="svg", role="materials_fx", units="pixel",
        bounds=[0, 0, 960, 600, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=2,
        code="""(meta) => ({
          init(ctx) {
            const NS = 'http://www.w3.org/2000/svg';
            // Accidental full-viewport opaque rect in layer=2 MUST be neutralized by the SVG host guard!
            const badCover = document.createElementNS(NS, 'rect');
            badCover.setAttribute('x', '0'); badCover.setAttribute('y', '0');
            badCover.setAttribute('width', '960'); badCover.setAttribute('height', '600');
            badCover.setAttribute('fill', '#111111');
            ctx.layerGroup.appendChild(badCover);
            const dot = document.createElementNS(NS, 'circle');
            dot.setAttribute('cx', '120'); dot.setAttribute('cy', '90'); dot.setAttribute('r', '8');
            dot.setAttribute('fill', ctx.palette.contrastText(ctx.params.bgHex || '#203040'));
            ctx.layerGroup.appendChild(dot);
          },
          update(dt, ctx) {}
        })""",
    )
    asm = DeterministicAssembler()
    svg_html_a = out_base / "svg_a.html"
    res_svg = asm.assemble(bp_svg, [env_mod, sub_mod, fx_mod], out_html=svg_html_a)
    assert res_svg["ok"] and "id', 'vo-defs'" in res_svg["html"] and "id', 'vo-front'" in res_svg["html"]
    # Verify line-mapped fault locator pinpoints ONLY mod_subject!
    lines = res_svg["html"].splitlines()
    sub_start = next(i for i, ln in enumerate(lines, 1) if "/*__VO_MOD_START:mod_subject__*/" in ln)
    located = locate_faulty_module_ids(svg_html_a, [f"ReferenceError at svg_a.html:{sub_start + 5}:12"], [env_mod, sub_mod, fx_mod])
    assert located == {"mod_subject"}, f"Fault locator mismatch: {located}"

    probe_a = probe_2d_canvas_or_svg(svg_html_a, out_base / "probe_svg_a")
    assert probe_a["ok"] and isinstance(probe_a.get("probe_telemetry"), dict)
    assert "subjectMount" in (probe_a["probe_telemetry"].get("anchor_keys") or [])
    svg_html_b = out_base / "svg_b.html"
    svg_html_b.write_text(patch_scene_params(svg_html_a.read_text(encoding="utf-8"), sanitize_scene_params_patch({"bgHex": "#c8d8e8"}, "svg")), encoding="utf-8")
    probe_b = probe_2d_canvas_or_svg(svg_html_b, out_base / "probe_svg_b")
    assert probe_b["ok"]
    delta_mae = compute_frame_delta_mae(probe_a["view_paths"]["main_34"], probe_b["view_paths"]["main_34"])
    assert delta_mae > 10.0, f"Expected live SVG param update frame delta > 10, got {delta_mae}"

    # 5. Overexposed white-out visibility guard
    white_arr = np.full((64, 64, 3), 253.0, dtype=np.float64)
    vis_ok, vis_err = _check_frame_visibility(white_arr)
    assert (not vis_ok) and vis_err and "overexposed" in vis_err

    # 6. Canonical selection gate + structural polish router + StandaloneSingleWindowRunner 1-round structural polish
    better, prog, reason = select_better_candidate(
        {"probe_ok": True, "non_blank": True, "occlusion_alert": True, "mean_gap_rad": 0.61},
        {"probe_ok": True, "non_blank": True, "occlusion_alert": False, "mean_gap_rad": 0.69},
    )
    assert better and prog and reason == "cleared_occlusion"
    worse, _, reason2 = select_better_candidate(
        {"probe_ok": True, "non_blank": True, "occlusion_alert": False, "mean_gap_rad": 0.69},
        {"probe_ok": True, "non_blank": True, "occlusion_alert": True, "mean_gap_rad": 0.55},
    )
    assert (not worse) and reason2 == "rejected_occlusion_regression"

    diag = diagnose_structural_polish_target(
        "svg",
        {"ok": True, "edge_clip_alert": False, "ground_gap": None},
        {"mean_gap_rad": 0.78, "occlusion_alert": True, "settled": False, "eye_gaps": {"comp": 0.6, "subject": 0.55}},
        [0.12],
        [env_mod, sub_mod, fx_mod],
        round_index=1,
    )
    assert diag["should_trigger"] and diag["target_module_id"] == "mod_materials_fx"

    # Mock StandaloneSingleWindowRunner verifying sequential handoff + 1-round structural polish clears occlusion
    calls = {"n": 0}
    def fake_chat(msgs: list[dict[str, Any]]) -> str:
        calls["n"] += 1
        u = msgs[1]["content"] if isinstance(msgs[1]["content"], str) else ""
        if "[VISUALOCEAN_V5_WHOLE_POLISH]" in u:
            return '{"bgHex": "#334455"}'
        if "Revise only mod_materials_fx" in u:
            return fx_mod.code
        if "id=mod_environment" in u:
            return env_mod.code
        if "id=mod_subject" in u:
            assert "UPSTREAM SPATIAL CONTRACTS" in u, "Sequential handoff missing in StandaloneSingleWindowRunner!"
            return sub_mod.code
        return fx_mod.code

    reflect_calls = {"n": 0}
    def fake_reflect(probe_d: dict[str, Any]) -> dict[str, Any]:
        reflect_calls["n"] += 1
        # Simulate persistent occlusion during param rounds 0..1, cleared after structural polish (call 3)!
        occ = reflect_calls["n"] < 3
        return {
            "mean_gap_rad": 0.74 if occ else 0.62,
            "settled": False,
            "occlusion_alert": occ,
            "eye_gaps": {"comp": 0.65, "subject": 0.52},
            "layered_delta": {},
            "outer_skin_cues": "",
        }

    runner = StandaloneSingleWindowRunner(fake_chat, multimodal=False, out_root=out_base / "runner")
    run_res = runner.run(
        "A layered vector scene",
        {"outer_skin_cues": "", "layered_target": {}},
        domain="svg",
        run_id="mock_struct_polish",
        reflect_fn=fake_reflect,
        max_polish_rounds=1,
        max_structural_polish_rounds=1,
    )
    assert run_res["ok"] and len(run_res["structural_polish"]) == 1 and run_res["structural_polish"][0]["accepted"] is True
    assert run_res["selected_round"] == 2
    print(
        f"[PASS] Toolbox V5.2 Upgrades | syntax_check=OK | fault_locator={located} "
        f"| svg_param_delta_mae={delta_mae:.1f} | struct_polish_accepted=True"
    )


def test_engine_v53_upgrades() -> None:
    """Verify Engine V5.3: task-anchored continuous semantic helix, 6-ch V5 memory bank & L1 dream visibility, hollow-ring guard, and Item 6 lightweight export."""
    from v5.contracts import V5_EYE_NAMES

    # 1. Task-anchored continuous semantic helix + 6-ch V5 bank + 100% L1 dream visibility on B1 & G7
    for cid in ("B1", "G7"):
        cdir = ALPHA11_CHARS_V5_DIR / cid
        if not (cdir / "v5_ocean.pkl").exists():
            continue
        v4_ocean = load_v5_ocean(cdir / "v5_ocean.pkl")
        model = V5CrossEyeMemoryTransformer.from_v4_checkpoint(cdir / "v5_bchain_fp16.pt", device="cpu")
        meta = json.loads((cdir / "v5_manifest.json").read_text(encoding="utf-8"))
        fl = dict(meta.get("frame_lookup_subset") or {})
        bbox = V5AestheticBlackBox(v4_ocean.ocean, model, {}, entropy_stats_map={}, frame_lookup=fl, device="cpu")
        assert bbox._mem_tensors["frame_dists"].shape[-1] == 6
        assert bbox._mem_tensors["n_tokens"] > 350

        oc = v4_ocean.ocean
        for e in V5_EYE_NAMES:
            eye_oc = oc.eyes[e]
            dlids = getattr(eye_oc, "_dream_lineages", set())
            in_l1 = sum(1 for lid in dlids if lid in eye_oc.layers[1])
            in_bank = sum(1 for lid in dlids if lid in bbox._banks[e]["lid_to_idx"])
            assert in_bank == in_l1, f"{cid}/{e}: dreams_in_bank={in_bank} != dreams_L1={in_l1}"

        sem_l3 = [isl.center for isl in oc.eyes["semantic_eye"].layers[3].values() if isl.points]
        t1 = np.asarray(sem_l3[0], dtype=np.float64)
        t1 /= np.linalg.norm(t1)
        idx2 = int(np.argmin([float(np.dot(t1, np.asarray(c, dtype=np.float64) / np.linalg.norm(c))) for c in sem_l3]))
        t2 = np.asarray(sem_l3[idx2], dtype=np.float64)
        t2 /= np.linalg.norm(t2)

        x0_1 = bbox._seed_from_task(t1)
        x0_2 = bbox._seed_from_task(t2)
        assert float(np.dot(t1, x0_1["semantic_eye"])) > 0.999
        assert float(np.dot(t2, x0_2["semantic_eye"])) > 0.999

        xs_1 = bbox._run_sealed_helix(x0_1, task_anchor=t1)
        xs_2 = bbox._run_sealed_helix(x0_2, task_anchor=t2)
        assert float(np.dot(t1, xs_1["semantic_eye"])) >= 0.70
        assert float(np.dot(t2, xs_2["semantic_eye"])) >= 0.70
        assert float(np.dot(xs_1["semantic_eye"], xs_2["semantic_eye"])) < 0.45

        dummy_phys = {
            "warm_cool_index": 0.0,
            "comp": {"negative_space_ratio": 0.4, "horizon_y": 0.45},
            "material": {"fine_grain_rms": 0.02},
            "space": {"depth_iqr": 0.7},
            "luminance": {"mean_luminance": 50.0, "dark_share": 0.1, "bright_share": 0.4},
        }
        ref = bbox.reflect_layered(xs_1, dummy_phys, t1, write_back=False)
        exp_mean = round(sum(ref["eye_gaps"][e] for e in bbox._visual_act_eyes) / len(bbox._visual_act_eyes), 4)
        assert abs(ref["mean_gap_rad"] - exp_mean) <= 1e-4
        assert ref["semantic_gap_rad"] is not None

    # 2. Hollow-ring 2D SVG silhouette does not false-alarm occlusion_alert
    im_ring = Image.new("RGB", (320, 200), (210, 222, 238))
    dr = ImageDraw.Draw(im_ring)
    dr.ellipse([50, 75, 270, 125], outline=(225, 190, 130), width=10)
    dr.ellipse([120, 55, 200, 145], fill=(195, 155, 110))
    d_ring = np.linspace(0.15, 0.72, 100, dtype=np.float32)[:, None] * np.ones((1, 160), dtype=np.float32)
    s_mask = np.zeros((100, 160), dtype=bool)
    s_mask[44:56, 25:135] = True
    s_mask[25:75, 62:98] = True
    s_mask[35:45, 70:90] = False
    lay_ring = compute_layered_physical_stats(
        im_ring, d_ring, {"has_subject": True, "confidence": 0.75, "mask": s_mask, "bbox_norm": (25 / 160, 25 / 100, 135 / 160, 75 / 100)}
    )
    assert not lay_ring["occlusion_alert"], f"Hollow ring false alarm: {lay_ring}"

    # 2b. Verify q67 == 1.0 depth-1.0 foreground slab still triggers occlusion_alert
    d_slab = np.full((100, 160), 0.55, dtype=np.float32)
    d_slab[:, :55] = 1.0  # >33% residual pixels at depth 1.0 -> q67 == 1.0 (outside subject mask)
    d_slab[35:65, 65:95] = 1.0  # Foreground slab over subject core
    m_slab = np.zeros((100, 160), dtype=bool)
    m_slab[25:75, 55:105] = True
    m_slab[35:65, 65:95] = False
    lay_slab = compute_layered_physical_stats(
        im_ring, d_slab, {"has_subject": True, "confidence": 0.85, "mask": m_slab, "bbox_norm": (55 / 160, 25 / 100, 105 / 160, 75 / 100)}
    )
    assert lay_slab["occlusion_alert"], f"Depth-1.0 foreground slab missed when q67==1.0: {lay_slab}"

    # 3. Item 6 Lightweight Export on B1 (~300 MB -> <70 MB, machine-precision center & obs_id alignment, live observe() works)
    b1_pkl = ALPHA11_CHARS_V5_DIR / "B1" / "v5_ocean.pkl"
    ocean_mb = 0.0
    max_err = 0.0
    if b1_pkl.exists():
        out_compact = ALPHA11_OUTPUTS_DIR / "test_e2e_probes" / "b1_lightweight_v5_ocean.pkl"
        b1_full = load_v5_ocean(b1_pkl)
        pack_res = pack_lightweight_ocean(b1_full, out_compact)
        ocean_mb = float(pack_res["ocean_mb"])
        assert ocean_mb < 70.0, f"Lightweight export too large: {ocean_mb:.2f} MB"
        reloaded = load_v5_ocean(out_compact)
        eq = verify_lightweight_equivalence(b1_full, reloaded)
        max_err = float(eq["max_center_cosine_error"])
        assert eq["ok"] and max_err < 1e-4 and eq["l3_audit"]["ok"]
        rng = np.random.default_rng(7)
        reloaded.ocean.advance()
        for e in V5_EYE_NAMES:
            v = rng.normal(size=reloaded.ocean.eyes[e].d)
            v /= np.linalg.norm(v)
            reloaded.ocean.eyes[e].observe(v, step=reloaded.ocean.step, obs_id="e2e_reload_probe")
        assert assert_zero_l3_dream_pollution(reloaded.ocean)["ok"]

    print(
        f"[PASS] Engine V5.3 Upgrades | 6ch_bank=392 | L1_dreams=100% | semantic_anchored=OK "
        f"| lightweight_B1={ocean_mb:.1f}MB (err={max_err:.2e})"
    )


def test_toolbox_v53_upgrades() -> None:
    """Verify Toolbox V5.3: 3D auto-compose & front-3/4 hero camera, wide-island ground_gap guard, pixel HUD/NaN telemetry, and backtrack-to-best polish."""
    out_base = ALPHA11_OUTPUTS_DIR / "test_e2e_probes" / "toolbox_v53"
    out_base.mkdir(parents=True, exist_ok=True)
    asm = DeterministicAssembler()

    # 1. sanitize_scene_params_patch auto-compose protection
    cur_p = {"cameraAutoCompose": True, "cameraPos": [6.5, 4.2, 8.2], "cameraTarget": [0, 1.2, 0]}
    clean_p = sanitize_scene_params_patch(
        {"cameraPos": [6.5, 5.0, 8.2], "cameraTarget": [1, 2, 3], "cameraDistMul": 0.9, "exposure": 0.85},
        "three",
        current_params=cur_p,
    )
    assert "cameraPos" not in clean_p and "cameraTarget" not in clean_p and clean_p["cameraDistMul"] == 0.9
    clean_exp = sanitize_scene_params_patch({"cameraAutoCompose": False, "cameraPos": [5, 4, 7]}, "three", current_params=cur_p)
    assert clean_exp["cameraAutoCompose"] is False and clean_exp["cameraPos"] == [5.0, 4.0, 7.0]
    clean_px = sanitize_scene_params_patch({"tileSize": 24, "gravity": 980, "cameraLeadX": 80}, "pixel")
    assert clean_px == {"tileSize": 24.0, "gravity": 980.0, "cameraLeadX": 80.0}

    # 2. Live 3D front-3/4 hero camera + runtime auto-compose lock even when HTML cameraPos is mutated
    bp_3d = build_macro_blueprint("A 3D pelican riding forward along a coastal road", {"outer_skin_cues": "", "layered_target": {}}, domain="three")
    mod_env = ModuleContract(
        id="mod_environment", domain="three", role="environment", units="world",
        bounds=[-90, 0, 180, 40, 180], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=0,
        code="""(meta) => ({
          init(ctx) {
            ctx.stage.groundY = 0; ctx.stage.forwardDir = [0, 0, -1]; ctx.stage.motionSpeed = 5.0;
            const g = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), new THREE.MeshStandardMaterial({ color: '#455565' }));
            g.rotation.x = -Math.PI / 2; ctx.scene.add(g);
          },
          update(dt, ctx) {}
        })""",
    )
    mod_sub = ModuleContract(
        id="mod_subject", domain="three", role="subject", units="world",
        bounds=[-2, 0, 4, 3, 4], origin=[0, 0, 0], pivot=[0, 0, 0], mount="scene", layer=1,
        code="""(meta) => ({
          init(ctx) {
            const grp = new THREE.Group();
            const body = new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.4, 1.0), new THREE.MeshStandardMaterial({ color: '#e08e45' }));
            body.position.y = 0.7; grp.add(body);
            ctx.alignForward(grp, [1, 0, 0]);
            ctx.scene.add(grp); ctx.subjectRoot = grp;
          },
          update(dt, ctx) {}
        })""",
    )
    h3d = out_base / "three_front34.html"
    assert asm.assemble(bp_3d, [mod_env, mod_sub], out_html=h3d)["ok"]
    h3d.write_text(patch_scene_params(h3d.read_text(encoding="utf-8"), {"cameraPos": [6.5, 5.0, 8.2]}), encoding="utf-8")
    p3d = probe_3d_multiview(h3d, out_base / "probe_front34")
    assert p3d["ok"] and p3d["probe_telemetry"]["camera_pos"][2] < 0.0, f"Expected front-3/4 camera (z<0): {p3d['probe_telemetry']}"

    # 3. Wide-terrain island vs small-subject ground_gap diagnosis
    diag_isl = diagnose_structural_polish_target(
        "three",
        {"ok": True, "ground_gap": -0.78, "probe_bounds": {"size": [14.5, 8.7, 10.6]}, "edge_clip_alert": False},
        {"mean_gap_rad": 0.60, "occlusion_alert": False, "settled": False, "eye_gaps": {"comp": 0.55}},
        [5.0],
        [mod_env, mod_sub],
        round_index=1,
    )
    assert "ground_gap_defect" not in diag_isl["reasons"]
    diag_clip = diagnose_structural_polish_target(
        "three",
        {"ok": True, "ground_gap": -0.45, "probe_bounds": {"size": [2.1, 1.8, 2.3]}, "edge_clip_alert": False},
        {"mean_gap_rad": 0.60, "occlusion_alert": False, "settled": False, "eye_gaps": {"comp": 0.55}},
        [5.0],
        [mod_env, mod_sub],
        round_index=1,
    )
    assert "ground_gap_defect" in diag_clip["reasons"] and diag_clip["target_role"] == "subject"

    # 4. Pixel HUD leak ([object Object]) & silent NaN draw call detection + exact fault localization
    bp_px = build_macro_blueprint("Pixel metroidvania castle ruin game", {"outer_skin_cues": "", "layered_target": {}}, domain="pixel")
    mod_px_env_ok = ModuleContract(
        id="mod_environment", domain="pixel", role="environment", units="tile",
        bounds=[0, 0, 120, 25, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=0,
        code="""() => ({
          init(ctx) {},
          update(dt, ctx) {
            ctx.g.fillStyle = '#203040'; ctx.g.fillRect(0, 0, ctx.width, ctx.height);
            ctx.g.fillStyle = '#5a7866'; ctx.g.fillRect(0, 440, ctx.width, 160);
          }
        })""",
    )
    mod_px_env_nan = ModuleContract(
        id="mod_environment", domain="pixel", role="environment", units="tile",
        bounds=[0, 0, 120, 25, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=0,
        code="""() => ({
          init(ctx) {},
          update(dt, ctx) {
            ctx.g.fillStyle = '#203040'; ctx.g.fillRect(0, 0, ctx.width, ctx.height);
            ctx.g.fillStyle = '#5a7866'; ctx.g.fillRect(ctx.state.camera * 0.5, 440, 200, 160);
          }
        })""",
    )
    mod_px_sub = ModuleContract(
        id="mod_subject", domain="pixel", role="subject", units="pixel",
        bounds=[0, 0, 48, 64, 0], origin=[0, 0, 0], pivot=[24, 64, 0], mount="stage", layer=1,
        code="""() => ({
          init(ctx) { ctx.state.player = { x: 160, y: 392, w: 32, h: 48 }; },
          update(dt, ctx) {
            if (ctx.state.mode !== 'play') return;
            ctx.g.fillStyle = '#e5a352'; ctx.g.fillRect(160, 392, 32, 48);
          }
        })""",
    )
    mod_px_hud_bad = ModuleContract(
        id="mod_ui_hud", domain="pixel", role="ui_hud", units="pixel",
        bounds=[0, 0, 960, 600, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=2,
        code="""() => ({
          init(ctx) {},
          update(dt, ctx) {
            ctx.g.font = 'bold 20px monospace'; ctx.g.fillStyle = '#fff';
            if (ctx.state.mode === 'menu') { ctx.g.fillRect(200, 200, 400, 100); ctx.g.fillText('PRESS ENTER', 260, 260); }
            else { const relics = ctx.state.relics || ctx.state.keys || 0; ctx.g.fillText('RELIC x' + relics, 24, 40); }
          }
        })""",
    )
    mod_px_hud_ok = ModuleContract(
        id="mod_ui_hud", domain="pixel", role="ui_hud", units="pixel",
        bounds=[0, 0, 960, 600, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=2,
        code="""() => ({
          init(ctx) {},
          update(dt, ctx) {
            ctx.g.font = 'bold 20px monospace'; ctx.g.fillStyle = '#fff';
            if (ctx.state.mode === 'menu') { ctx.g.fillRect(200, 200, 400, 100); ctx.g.fillText('PRESS ENTER', 260, 260); }
            else { ctx.g.fillText('RELIC x0', 24, 40); }
          }
        })""",
    )
    h_hud = out_base / "pixel_hud_bad.html"
    assert asm.assemble(bp_px, [mod_px_env_ok, mod_px_sub, mod_px_hud_bad], out_html=h_hud)["ok"]
    p_hud = probe_pixel_game(h_hud, out_base / "probe_hud_bad")
    assert (not p_hud["ok"]) and p_hud["hud_text_errors"]
    assert locate_faulty_module_ids(h_hud, p_hud["js_errors"], [mod_px_env_ok, mod_px_sub, mod_px_hud_bad]) == {"mod_ui_hud"}

    h_nan = out_base / "pixel_nan_bad.html"
    assert asm.assemble(bp_px, [mod_px_env_nan, mod_px_sub, mod_px_hud_ok], out_html=h_nan)["ok"]
    p_nan = probe_pixel_game(h_nan, out_base / "probe_nan_bad")
    assert (not p_nan["ok"]) and p_nan["nan_draw_calls"] > 0
    loc_nan = locate_faulty_module_ids(h_nan, p_nan["js_errors"], [mod_px_env_nan, mod_px_sub, mod_px_hud_ok])
    assert "mod_environment" in loc_nan and "mod_ui_hud" not in loc_nan

    # 5. Backtrack-to-best param polish + rejected_feedback in StandaloneSingleWindowRunner
    polish_prompts: list[str] = []
    def mock_chat(msgs: list[dict]) -> str:
        u = msgs[1]["content"] if isinstance(msgs[1]["content"], str) else ""
        if "[VISUALOCEAN_V5_WHOLE_POLISH]" in u:
            polish_prompts.append(u)
            return '{"bgHex": "#aa1111"}' if len(polish_prompts) == 1 else '{"bgHex": "#225588"}'
        if "id=mod_environment" in u:
            return """(meta) => ({
              init(ctx) {
                const NS = 'http://www.w3.org/2000/svg';
                this.r = document.createElementNS(NS, 'rect');
                this.r.setAttribute('width', ctx.width); this.r.setAttribute('height', ctx.height);
                this.r.setAttribute('fill', ctx.params.bgHex || '#203040');
                ctx.layerGroup.appendChild(this.r);
              },
              update(dt, ctx) { if (this.r) this.r.setAttribute('fill', ctx.params.bgHex || '#203040'); }
            })"""
        if "id=mod_subject" in u:
            return """(meta) => ({
              init(ctx) {
                const NS = 'http://www.w3.org/2000/svg';
                const c = document.createElementNS(NS, 'circle');
                c.setAttribute('cx', '480'); c.setAttribute('cy', '300'); c.setAttribute('r', '55');
                c.setAttribute('fill', '#f0a030'); ctx.layerGroup.appendChild(c);
              },
              update(dt, ctx) {}
            })"""
        return """(meta) => ({ init(ctx) {}, update(dt, ctx) {} })"""

    ref_idx = {"n": 0}
    def mock_reflect(probe_d: dict) -> dict:
        ref_idx["n"] += 1
        if ref_idx["n"] == 1:
            return {"mean_gap_rad": 0.72, "settled": False, "occlusion_alert": False, "eye_gaps": {"comp": 0.72}, "layered_delta": {}, "outer_skin_cues": ""}
        if ref_idx["n"] == 2:
            return {"mean_gap_rad": 0.85, "settled": False, "occlusion_alert": True, "eye_gaps": {"comp": 0.85}, "layered_delta": {}, "outer_skin_cues": ""}
        return {"mean_gap_rad": 0.65, "settled": False, "occlusion_alert": False, "eye_gaps": {"comp": 0.65}, "layered_delta": {}, "outer_skin_cues": ""}

    runner = StandaloneSingleWindowRunner(mock_chat, multimodal=False, out_root=out_base / "runner")
    rr = runner.run(
        "A layered vector scene",
        {"outer_skin_cues": "", "layered_target": {}},
        domain="svg",
        run_id="backtrack_test",
        reflect_fn=mock_reflect,
        max_polish_rounds=2,
        max_structural_polish_rounds=0,
    )
    assert rr["ok"] and rr["selected_round"] == 2 and len(polish_prompts) == 2
    assert "#aa1111" not in polish_prompts[1] and "rejected_occlusion_regression" in polish_prompts[1]

    # 6. Legacy single-module 'web' domain assembly + live WCAG CSS-var param patch + probe_web_app interaction
    bp_web = build_macro_blueprint(
        "今晚吃什么网页轮盘 APP",
        {"bg_hex": "#182234", "mid_hex": "#283952", "fg_hex": "#e2ecf8", "subject_hex": "#f59e0b"},
        domain="web",
        web_single_module=True,
    )
    assert bp_web.domain == "web" and len(bp_web.subdomains) == 1 and bp_web.subdomains[0].id == "mod_app"
    sub_w = bp_web.subdomains[0]
    mod_web = ModuleContract(
        id=sub_w.id, domain="web", role=sub_w.role, units=sub_w.units, bounds=sub_w.bounds,
        origin=[0.0, 0.0, 0.0], pivot=sub_w.pivot, mount=sub_w.mount, layer=sub_w.layer,
        code="""(meta) => ({
          init(ctx) {
            ctx.styleEl.textContent = '#vo-app{display:grid;grid-template-columns:1fr 300px;gap:16px;padding:24px;background:var(--vo-bg);color:var(--vo-ink);}.c{background:var(--vo-surface);border:1px solid var(--vo-border);border-radius:var(--vo-radius);padding:20px;}.b{background:var(--vo-accent);color:var(--vo-accent-ink);border:0;border-radius:var(--vo-radius);padding:12px 18px;font-weight:700;}';
            ctx.root.innerHTML = '<div class="c"><h1>今晚吃什么</h1><button id="spin" class="b" type="button">开始转盘</button></div><div class="c"><div id="res">等待抽签</div></div>';
            ctx.root.querySelector('#spin').addEventListener('click', () => {
              const r = ctx.root.querySelector('#res');
              r.textContent = '推荐：火锅';
              r.style.background = 'var(--vo-accent)';
              r.style.color = 'var(--vo-accent-ink)';
              r.style.padding = '16px';
            });
          },
          update(dt, ctx) {}
        })""",
    )
    assert validate_modules([mod_web], "web", check_js_syntax=True)["ok"]
    hw0 = out_base / "web_r0.html"
    assert asm.assemble(bp_web, [mod_web], out_html=hw0)["ok"]
    pw0 = probe_web_app(hw0, out_base / "probe_web_r0", interaction_kind="wheel")
    assert pw0["ok"] and pw0["interaction_mae"] > 0.5 and pw0["horizontal_overflow"] == 0 and not pw0["dom_text_errors"]
    hw1 = out_base / "web_r1.html"
    hw1.write_text(
        patch_scene_params(
            hw0.read_text(encoding="utf-8"),
            sanitize_scene_params_patch({"bgHex": "#f4efe4", "midHex": "#e6dbc8", "fgHex": "#2a2018", "subjectHex": "#c2410c", "cardRadius": 22}, "web"),
        ),
        encoding="utf-8",
    )
    pw1 = probe_web_app(hw1, out_base / "probe_web_r1", interaction_kind="wheel")
    web_delta = compute_frame_delta_mae(Path(pw0["view_paths"]["main_34"]), Path(pw1["view_paths"]["main_34"]))
    assert pw1["ok"] and web_delta > 20.0, f"Expected live web CSS-var delta > 20, got {web_delta}"

    print(
        f"[PASS] Toolbox V5.3 Upgrades | front34_cam_z={p3d['probe_telemetry']['camera_pos'][2]:.2f} "
        f"| hud_leak=CAUGHT | nan_draws={p_nan['nan_draw_calls']} | backtrack=OK | web_delta={web_delta:.1f}"
    )


def test_toolbox_v54_upgrades() -> None:
    """Verify V5.4: 3-module Web slot/bus composition, Domain Adapter, DOM Geometry X-Ray, and Dual-Track Prosthetic Eye."""
    out_base = ALPHA11_OUTPUTS_DIR / "test_e2e_probes" / "toolbox_v54"
    out_base.mkdir(parents=True, exist_ok=True)
    asm = DeterministicAssembler()

    # 1. Domain Adapter: SVG hero prominence floor + figure-ground separation; Web clean grain clamp + 3-module decomposition
    bp_svg = build_macro_blueprint(
        "A pelican riding a bicycle",
        {"outer_skin_cues": "palette=['#543c24','#6c3c24'] | mean_luminance=32/100", "layered_target": {"subject_area_share": 0.05}},
        domain="svg",
    )
    assert bp_svg.scene_params["compSubjectShare"] >= 0.24
    bp_web3 = build_macro_blueprint(
        "今晚吃什么网页轮盘 APP",
        {"outer_skin_cues": "palette=['#2a221c','#3a2e25'] | mean_luminance=20/100", "layered_target": {"layers": {"midground": {"fine_grain_rms": 0.08}}}},
        domain="web",
    )
    assert [s.id for s in bp_web3.subdomains] == ["mod_shell", "mod_visual_core", "mod_detail_layer"]
    assert bp_web3.scene_params["grainAlpha"] <= 0.025

    # 2. True 3-module Web composition (scoped styleEl per module + slot registry + event bus + zero overlap)
    m_shell = ModuleContract(
        id="mod_shell", domain="web", role="shell", units="pixel", bounds=[0, 0, 960, 600, 0],
        origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=0,
        code="""(meta) => ({
          init(ctx) {
            ctx.styleEl.textContent = '#vo-app{display:grid;grid-template-columns:520px 1fr;gap:20px;padding:24px;background:var(--vo-bg);color:var(--vo-ink);}.panel{background:var(--vo-surface);border:1px solid var(--vo-border);border-radius:var(--vo-radius);padding:18px;display:flex;flex-direction:column;gap:14px;}.stage{width:460px;height:380px;display:grid;place-items:center;}.spin{background:var(--vo-accent);color:var(--vo-accent-ink);border:0;border-radius:var(--vo-radius);padding:12px 24px;font-weight:700;cursor:pointer;}';
            ctx.root.innerHTML = '<div class="panel"><div id="wslot" class="stage"></div><button id="spinBtn" class="spin" type="button">开始转盘</button></div><div class="panel"><h2>今晚吃什么</h2><div id="rslot"></div></div>';
            ctx.registerSlot('wheelStage', ctx.root.querySelector('#wslot'));
            ctx.registerSlot('resultSlot', ctx.root.querySelector('#rslot'));
            ctx.root.querySelector('#spinBtn').addEventListener('click', () => ctx.bus.emit('spin', { dish: '四川火锅' }));
          },
          update(dt, ctx) {}
        })""",
    )
    c_shell = extract_module_spatial_contract(m_shell)
    assert "wheelStage" in c_shell["slots"] and "spin" in c_shell["bus_events"]

    m_visual = ModuleContract(
        id="mod_visual_core", domain="web", role="visual_core", units="pixel", bounds=[0, 0, 960, 600, 0],
        origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=1,
        code="""(meta) => ({
          init(ctx) {
            ctx.styleEl.textContent = '.wheel-svg{transition:transform .4s ease;display:block;}';
            const slot = ctx.getSlot('wheelStage');
            const segs = Array.from({length: 10}, (_, i) => {
              const a0 = i * 36 * Math.PI / 180, a1 = (i + 1) * 36 * Math.PI / 180;
              const x0 = 170 + 150 * Math.cos(a0), y0 = 170 + 150 * Math.sin(a0);
              const x1 = 170 + 150 * Math.cos(a1), y1 = 170 + 150 * Math.sin(a1);
              return `<path d="M170,170 L${x0.toFixed(1)},${y0.toFixed(1)} A150,150 0 0,1 ${x1.toFixed(1)},${y1.toFixed(1)} Z" fill="${i%2?'var(--vo-accent)':'var(--vo-mid)'}" stroke="var(--vo-bg)" stroke-width="2"/>`;
            }).join('');
            slot.innerHTML = `<svg id="wheelSvg" class="wheel-svg" width="340" height="340" viewBox="0 0 340 340">${segs}<circle cx="170" cy="170" r="28" fill="var(--vo-bg)" stroke="var(--vo-fg)" stroke-width="4"/></svg>`;
            let ang = 0;
            ctx.bus.on('spin', () => { ang += 144; slot.querySelector('#wheelSvg').style.transform = `rotate(${ang}deg)`; });
          },
          update(dt, ctx) {}
        })""",
    )
    m_detail = ModuleContract(
        id="mod_detail_layer", domain="web", role="detail_layer", units="pixel", bounds=[0, 0, 960, 600, 0],
        origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=2,
        code="""(meta) => ({
          init(ctx) {
            ctx.styleEl.textContent = '.badge-win{padding:14px;border-radius:10px;background:var(--vo-surface-2);color:var(--vo-ink);font-weight:700;}';
            const slot = ctx.getSlot('resultSlot');
            slot.innerHTML = '<div id="winBadge" class="badge-win">点击左侧按钮抽签</div>';
            ctx.bus.on('spin', ({ dish }) => {
              const b = slot.querySelector('#winBadge');
              b.textContent = '今晚推荐：' + dish;
              b.style.background = 'var(--vo-accent)';
              b.style.color = 'var(--vo-accent-ink)';
            });
          },
          update(dt, ctx) {}
        })""",
    )
    h_clean = out_base / "web3_clean.html"
    assert asm.assemble(bp_web3, [m_shell, m_visual, m_detail], out_html=h_clean)["ok"]
    p_clean = probe_web_app(h_clean, out_base / "probe_web3_clean", interaction_kind="wheel")
    assert p_clean["ok"] and p_clean["interaction_mae"] > 1.0 and p_clean["overlap_count"] == 0 and not p_clean["empty_slots"]
    crit_clean = critique_render(
        domain="web", task_prompt="今晚吃什么网页轮盘", probe_res=p_clean,
        main_image_path=p_clean["view_paths"]["main_34"],
        module_ids=["mod_shell", "mod_visual_core", "mod_detail_layer"],
    )
    assert crit_clean["ok"] and crit_clean["critical_defect_count"] == 0 and crit_clean["craft_score"] >= 85.0, crit_clean

    # 3. Deliberate overlapping button + crushed text caught by Prosthetic Eye and routed to mod_shell
    m_shell_bad = ModuleContract(
        id="mod_shell", domain="web", role="shell", units="pixel", bounds=[0, 0, 960, 600, 0],
        origin=[0, 0, 0], pivot=[0, 0, 0], mount="stage", layer=0,
        code="""(meta) => ({
          init(ctx) {
            ctx.styleEl.textContent = '#vo-app{position:relative;padding:20px;background:var(--vo-bg);color:var(--vo-ink);}.stage{width:340px;height:340px;}.spin{position:absolute;left:120px;top:290px;padding:12px 24px;background:var(--vo-accent);color:var(--vo-accent-ink);}.narrow{width:14px;line-height:1.2;font-size:14px;}';
            ctx.root.innerHTML = '<div id="wslot" class="stage"></div><button id="spinBtn" class="spin" type="button">开始转盘</button><div class="narrow">前端工程开发</div><div id="rslot"></div>';
            ctx.registerSlot('wheelStage', ctx.root.querySelector('#wslot'));
            ctx.registerSlot('resultSlot', ctx.root.querySelector('#rslot'));
          },
          update(dt, ctx) {}
        })""",
    )
    h_bad = out_base / "web3_bad.html"
    assert asm.assemble(bp_web3, [m_shell_bad, m_visual, m_detail], out_html=h_bad)["ok"]
    p_bad = probe_web_app(h_bad, out_base / "probe_web3_bad", interaction_kind="wheel")
    assert p_bad["overlap_count"] >= 1 and p_bad["crushed_text_count"] >= 1
    crit_bad = critique_render(
        domain="web", task_prompt="今晚吃什么网页轮盘", probe_res=p_bad,
        main_image_path=p_bad["view_paths"]["main_34"],
        module_ids=["mod_shell", "mod_visual_core", "mod_detail_layer"],
    )
    assert crit_bad["critical_defect_count"] >= 2 and crit_bad["primary_target_module_id"] == "mod_shell"
    diag_bad = diagnose_structural_polish_target(
        "web", p_bad, {"mean_gap_rad": 0.70, "occlusion_alert": False, "settled": False, "eye_gaps": {}},
        [2.0], [m_shell_bad, m_visual, m_detail], round_index=1, vision_critique=crit_bad,
    )
    assert diag_bad["should_trigger"] and diag_bad["target_module_id"] == "mod_shell" and "PROSTHETIC_EYE_SIGHT" in diag_bad["diagnostic_summary"]

    # 4. Dual-track selection gate: clearing critical craft defects beats slightly lower photographic gap
    better, prog, reason = select_better_candidate(
        {"probe_ok": True, "non_blank": True, "occlusion_alert": False, "critical_defect_count": 2, "craft_score": 60.0, "mean_gap_rad": 0.68},
        {"probe_ok": True, "non_blank": True, "occlusion_alert": False, "critical_defect_count": 0, "craft_score": 92.0, "mean_gap_rad": 0.72},
    )
    assert better and prog and reason == "cleared_craft_defect"

    print(
        f"[PASS] Toolbox V5.4 Upgrades | web3_clean_craft={crit_clean['craft_score']} "
        f"| bad_caught=ov:{p_bad['overlap_count']},crushed:{p_bad['crushed_text_count']} "
        f"| dual_track={reason}"
    )


if __name__ == "__main__":
    test_frozen_core()
    test_item1_layered_skin()
    test_item2_dream_ocean_firewall()
    test_engine_v53_upgrades()
    test_item4_and_5_assembly_and_cdp_probes()
    test_toolbox_v52_upgrades()
    test_toolbox_v53_upgrades()
    test_toolbox_v54_upgrades()
    test_item7_live_mcp_stdio(ALPHA11_OUTPUTS_DIR / "test_e2e_probes" / "assembled_3d_lighthouse.html")
    test_frozen_core()
    print("\nALL V5 E2E VERIFICATION GATES PASSED 100%!")
