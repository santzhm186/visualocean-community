"""End-to-End Verification Suite for VisualOcean V6.2:
  1. Live Stdio JSON-RPC 2.0 MCP Server (`v6.visualocean_v6_mcp`) — all 9 tools
  2. Dynamic Interface Schema on a brand-new non-konbini task (zero hardcoded labels!)
  3. Mid-Thought On-Demand Pull (`vo_v6_recall_entity`, `vo_v6_spatial_prior`) + Orchestrator tool loop
  4. Inter-Layer Incremental Retrieval Injection (`vo_v6_layer_step_recall`) from visible code only
  5. Two-Tier Soft-Buffer Guidance (Round 1 buffer -> Round 2 stronger non-`MUST` tone, user chooses)
  6. Headless Chromium verification of BOTH 3D & 2D Single-Closure ABI + Dynamic `ctx.registry` + NaN light guard
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v5.contracts import ALPHA11_OUTPUTS_DIR, assert_frozen_core_intact
from v5.probes_cdp import _CDPSession, find_chromium_binary

OUT_DIR = ALPHA11_OUTPUTS_DIR / "v62_verification"
PY_BIN = sys.executable


def _rpc(proc: subprocess.Popen, req_id: int, method: str, params: dict | None = None) -> dict:
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    assert proc.stdin and proc.stdout
    proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    raw = proc.stdout.readline()
    if not raw:
        raise RuntimeError(f"MCP server closed prematurely on {method}. See stderr above.")
    resp = json.loads(raw)
    assert resp["id"] == req_id and resp["jsonrpc"] == "2.0"
    if "error" in resp:
        raise RuntimeError(f"MCP error on {method}: {resp['error']}")
    return resp["result"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full MCP + Chromium integration suite")
    parser.add_argument("--character", help="Installed bundle ID. Defaults to the first available release bundle.")
    args = parser.parse_args()
    previous = os.environ.get("VISUALOCEAN_DATA_DIR")
    with tempfile.TemporaryDirectory(prefix="vo-verify-") as state_dir:
        os.environ["VISUALOCEAN_DATA_DIR"] = state_dir
        try:
            return _verify(args.character)
        finally:
            if previous is None:
                os.environ.pop("VISUALOCEAN_DATA_DIR", None)
            else:
                os.environ["VISUALOCEAN_DATA_DIR"] = previous


def _verify(character: str | None) -> int:
    from v6.streaming_orchestrator_v62 import V62StreamingOrchestrator
    from v6.visualocean_v6_mcp import SERVER_VERSION, VisualOceanV62Service

    assert_frozen_core_intact()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] Spawning live V6.2 Stdio JSON-RPC MCP server...", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.Popen(
        [PY_BIN, "-m", "v6.visualocean_v6_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,  # Stream model diagnostics without filling an unread pipe.
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        init_res = _rpc(proc, 1, "initialize", {})
        assert init_res["serverInfo"]["name"] == "visualocean-v62-mcp"
        assert init_res["serverInfo"]["version"] == SERVER_VERSION
        proc.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        tools_res = _rpc(proc, 2, "tools/list")
        tool_names = [t["name"] for t in tools_res["tools"]]
        required = {
            "vo_v6_open_console", "vo_v6_app_control", "vo_v6_list_characters",
            "vo_v6_conceive", "vo_v6_recall_entity", "vo_v6_spatial_prior",
            "vo_v6_layer_step_recall", "vo_v6_assemble", "vo_v6_reflect",
        }
        assert required.issubset(tool_names), f"Missing MCP tools: {required.difference(tool_names)}"
        print(f"  OK: MCP server initialized with {len(tool_names)} tools: {tool_names}", flush=True)

        # Discover a real installed bundle before querying the controls.
        listing = _rpc(proc, 3, "tools/call", {"name": "vo_v6_list_characters"})["structuredContent"]
        char_ids = [c["character"] for c in listing["characters"]]
        if not char_ids:
            raise RuntimeError("Install a trusted bundle before this test. See python -m v6.install_bundle --help")
        character = character or listing["settings"]["active_character"]
        if character not in char_ids:
            raise ValueError(f"Unknown bundle {character!r}. Installed: {char_ids}")
        print(f"  OK: Discovered V6 bundles: {char_ids}, testing {character}", flush=True)
        _rpc(proc, 11, "tools/call", {"name": "vo_v6_open_console", "arguments": {"focus_character": character}})
        snap = _rpc(proc, 12, "tools/call", {"name": "vo_v6_app_control"})["structuredContent"]
        assert snap["settings"]["active_character"] == character and snap["device"] == "cpu"

        # Tool 2: conceive on a COMPLETELY NEW domain (Medieval Blacksmith Forge — zero konbini/weather hardcoding!)
        forge_prompt = (
            "Interactive 3D medieval stone blacksmith forge with glowing anvil, iron chimney hearth, "
            "floating embers, and switchable Furnace Heat (Low / Medium / Blazing) and View Angle (Forge / Hearth)."
        )
        t0 = perf_counter()
        con_res = json.loads(
            _rpc(
                proc,
                4,
                "tools/call",
                {
                    "name": "vo_v6_conceive",
                    "arguments": {"character": character, "task_prompt": forge_prompt, "modality": "three", "compact": False},
                },
            )["content"][0]["text"]
        )
        dt_con = perf_counter() - t0
        schema = con_res["interface_schema"]
        assert "furnaceHeat" in schema["state_schema"], f"Dynamic state key missing: {schema}"
        assert schema["state_schema"]["furnaceHeat"] == ["low", "medium", "blazing"]
        assert "weather" not in schema["state_schema"], "Hardcoded weather leaked into forge task!"
        assert "must" not in con_res["soft_guidance"]["guidance_text"].lower(), "Coercive MUST found in Round 1!"
        assert con_res["soft_guidance"]["hard_binding"] is False
        assert con_res["elastic_roles"][0] == "static_structures", f"Expected hero-first order: {con_res['elastic_roles']}"
        print(
            f"  OK: Dynamic Forge Conceive ({dt_con:.2f}s) | state_schema={schema['state_schema']} "
            f"| elastic_roles={con_res['elastic_roles']} | zero_hardcoded_labels=True",
            flush=True,
        )

        # Tool 3: Mid-thought entity pull (first call for this phrase)
        t1 = perf_counter()
        rec_res = json.loads(
            _rpc(
                proc,
                5,
                "tools/call",
                {
                    "name": "vo_v6_recall_entity",
                    "arguments": {"character": character, "phrase": "glowing neon signboard", "top_k": 3},
                },
            )["content"][0]["text"]
        )
        dt_rec = (perf_counter() - t1) * 1000.0
        assert len(rec_res["matched_entities"]) >= 1
        top_e = rec_res["matched_entities"][0]
        print(
            f"  OK: Mid-Thought `vo_v6_recall_entity` ({dt_rec:.1f}ms) -> `{top_e['label']}` "
            f"(sim={top_e['similarity']}, pal={top_e['chromatic_palette'][:3]}, neighbors={len(rec_res['cooccurring_neighbors'])})",
            flush=True,
        )

        # Tool 4: Mid-thought Bench-and-Tree spatial pull
        t2 = perf_counter()
        sp_res = json.loads(
            _rpc(
                proc,
                6,
                "tools/call",
                {
                    "name": "vo_v6_spatial_prior",
                    "arguments": {
                        "character": character,
                        "subject_phrase": "convenience store building",
                        "target_phrase": "signboard",
                    },
                },
            )["content"][0]["text"]
        )
        dt_sp = (perf_counter() - t2) * 1000.0
        assert len(sp_res["multimodal_peaks"]) >= 1
        print(
            f"  OK: Mid-Thought `vo_v6_spatial_prior` ({dt_sp:.1f}ms) | source={sp_res['source']} "
            f"| peaks={len(sp_res['multimodal_peaks'])} | peak0={sp_res['multimodal_peaks'][0].get('rel_xyz')}",
            flush=True,
        )

        # Tool 5: Inter-Layer Incremental Retrieval Injection (reads ONLY visible code, ZERO <think>!)
        sample_layer_code = """
        function(ctx) {
          // glowing neon beverage vending machine next to doorway
          // wooden park bench beside streetlamp
          // glowing neon signboard
          const hero = new ctx.THREE.Group(); hero.name = 'corner_store_facade';
          ctx.anchors.set('umbrella_stand', [1.5, 0.14, 2.0]);
          ctx.registry.claim('hero', hero, 'structure');
        }
        """
        def layer_recall(req_id, seen):
            args = {
                "character": character,
                "completed_role": "static_structures",
                "next_role": "world_stage",
                "completed_layer_output": sample_layer_code,
                "already_injected_pids": seen,
                "max_new_entities": 4,
            }
            result = _rpc(proc, req_id, "tools/call", {
                "name": "vo_v6_layer_step_recall", "arguments": args,
            })["structuredContent"]
            assert len(result["observed_visible_cues"]) >= 2
            fresh = set(result["newly_injected_pids"])
            assert len(fresh) == len(result["delta_entities"]) <= args["max_new_entities"]
            assert not fresh.intersection(seen)
            assert set(result["all_injected_pids"]) == set(seen).union(fresh)
            return result

        # A tiny demo can already have all matching prototypes in its initial
        # blueprint. Check recall on an empty layer, then replay with exclusion.
        first = layer_recall(7, [])
        assert first["delta_entities"], "No matching entities for the integration scene"
        seen = sorted(set(con_res["injected_pids"]).union(first["newly_injected_pids"]))
        delta_res = layer_recall(13, seen)
        print(
            f"  OK: Inter-Layer `vo_v6_layer_step_recall` | visible_cues={delta_res['observed_visible_cues'][:4]} "
            f"| recalled={[e['label'] for e in first['delta_entities']]} "
            f"| additional={len(delta_res['delta_entities'])} (0 duplicates)",
            flush=True,
        )

        # Tool 6a: Assemble 3D Single-Closure + Dynamic Registry + NaN Light Guard
        print("[2/5] Verifying 3D Single-Closure ABI + Dynamic Registry + NaN Light Guard in Chromium...", flush=True)
        mod_3d_hero = """
        function(ctx) {
          const { THREE, scene, anchors, registry } = ctx;
          const hero = new THREE.Group();
          const body = new THREE.Mesh(
            new THREE.BoxGeometry(4.0, 2.8, 3.6),
            new THREE.MeshStandardMaterial({ color: 0xd8cdb8, roughness: 0.45, metalness: 0.15 })
          );
          body.position.set(0, 1.4, 0);
          hero.add(body);
          scene.add(hero);
          registry.claim('hero', hero, 'structure');
          // Register anchor using plain Array — host MUST normalize to THREE.Vector3!
          anchors.set('forge_hearth', [0, 0.5, 2.2]);
          const glow = new THREE.PointLight(0xffaa55, 1.4, 10);
          glow.position.set(0, 2.2, 2.4);
          scene.add(glow);
          return function update(dt) {
            body.rotation.y = Math.sin(ctx.clock.elapsedSec * 0.6) * 0.08;
            glow.intensity = ctx.state.get('furnaceHeat') === 'blazing' ? 2.8 : 1.2;
          };
        }
        """
        mod_3d_stage = """
        function(ctx) {
          const { THREE, scene, anchors, registry } = ctx;
          const floor = new THREE.Mesh(
            new THREE.BoxGeometry(18, 0.2, 18),
            new THREE.MeshStandardMaterial({ color: 0x262b36, roughness: 0.6 })
          );
          floor.position.y = -0.1;
          scene.add(floor);
          // Verify anchor is a real THREE.Vector3 with .clone()
          const hearthVec = anchors.get('forge_hearth').clone();
          window.__v62Checks = {
            anchorIsVec3: !!(hearthVec && hearthVec.isVector3),
            heroBlocked: !registry.isClear(0, 0, 0.5),
            sightlineBlocked: !registry.isClear(5.0, 5.0, 0.5),
            perimeterClear: registry.isClear(-6.5, -5.0, 0.6),
          };
          // Intentionally create a broken NaN light to verify host sanitizer prevents black PBR!
          const badLight = new THREE.PointLight(0xffffff, NaN, 8);
          badLight.position.set(-4, 3, 2);
          scene.add(badLight);
          return function update(dt) {
            badLight.intensity = NaN;
          };
        }
        """
        html_3d = str(OUT_DIR / "test_v62_3d.html")
        asm_3d = json.loads(
            _rpc(
                proc,
                8,
                "tools/call",
                {
                    "name": "vo_v6_assemble",
                    "arguments": {
                        "modality": "three",
                        "task_prompt": forge_prompt,
                        "scene_params": con_res["scene_params"],
                        "interface_schema": schema,
                        "modules": [
                            {"id": "mod_static_structures", "role": "static_structures", "layer": 0, "code": mod_3d_hero},
                            {"id": "mod_world_stage", "role": "world_stage", "layer": 1, "code": mod_3d_stage},
                        ],
                        "out_html": html_3d,
                    },
                },
            )["content"][0]["text"]
        )
        assert asm_3d["ok"], f"3D assemble failed: {asm_3d}"

        browser = find_chromium_binary()
        shot_3d = OUT_DIR / "test_v62_3d.png"
        with _CDPSession(browser, is_3d=True, width=960, height=600) as cdp:
            cdp.navigate_file(Path(html_3d))
            cdp.drain_events(0.8)
            checks_3d = cdp.eval_js("window.__v62Checks")
            cdp.eval_js("window.__voHost.setState({ furnaceHeat: 'blazing' })")
            cdp.drain_events(0.4)
            st_3d = cdp.eval_js("window.__voHost.getState()")
            arr_3d = cdp.capture_png(shot_3d)
            errs_3d = list(cdp.js_errors)
        assert len(errs_3d) == 0, f"3D JS errors: {errs_3d}"
        assert checks_3d == {
            "anchorIsVec3": True,
            "heroBlocked": True,
            "sightlineBlocked": True,
            "perimeterClear": True,
        }, f"Unexpected 3D registry checks: {checks_3d}"
        assert st_3d["furnaceHeat"] == "blazing"
        assert float(arr_3d.mean()) > 12.0, f"3D PBR poisoned despite NaN guard! mean={arr_3d.mean()}"
        print(f"  OK: 3D Chromium PASS | jsErr=0 | checks={checks_3d} | meanRGB={arr_3d.mean():.1f}", flush=True)

        # Tool 6b: Assemble 2D Canvas Single-Closure + 2D Rect Occupancy Registry
        print("[3/5] Verifying 2D Canvas Single-Closure ABI + 2D Rect Registry in Chromium...", flush=True)
        schema_2d = {
            "modality": "canvas",
            "abi": "single_closure",
            "state_schema": {"paletteMode": ["twilight", "daylight"]},
            "initial_state": {"paletteMode": "twilight"},
        }
        mod_2d_hero = """
        function(ctx) {
          const { g, width, height, registry, anchors } = ctx;
          const heroRect = { x: 340, y: 160, w: 280, h: 280 };
          registry.claim('hero', heroRect, 'subject');
          anchors.set('focal', { x: 480, y: 300 });
          function draw() {
            const day = ctx.state.get('paletteMode') === 'daylight';
            g.fillStyle = day ? '#dceeff' : '#182032';
            g.fillRect(0, 0, width, height);
            g.fillStyle = day ? '#e88b54' : '#f2c672';
            g.fillRect(heroRect.x, heroRect.y, heroRect.w, heroRect.h);
          }
          ctx.state.subscribe(draw);
          draw();
        }
        """
        mod_2d_label = """
        function(ctx) {
          const { g, registry } = ctx;
          const badTitle = { x: 380, y: 200, w: 200, h: 48 };
          const goodTitle = { x: 40, y: 36, w: 260, h: 48 };
          window.__v62Checks2D = {
            overlapBlocked: !registry.isClear(badTitle),
            cornerClear: registry.isClear(goodTitle),
          };
          function draw() {
            g.fillStyle = '#ffffff';
            g.font = 'bold 24px sans-serif';
            g.fillText('V6.2 2D REGISTRY', goodTitle.x, goodTitle.y + 30);
          }
          ctx.state.subscribe(draw);
          draw();
        }
        """
        html_2d = str(OUT_DIR / "test_v62_2d.html")
        asm_2d = json.loads(
            _rpc(
                proc,
                9,
                "tools/call",
                {
                    "name": "vo_v6_assemble",
                    "arguments": {
                        "modality": "canvas",
                        "task_prompt": "2D interactive poster",
                        "interface_schema": schema_2d,
                        "modules": [
                            {"id": "mod_static_structures", "role": "static_structures", "layer": 0, "code": mod_2d_hero},
                            {"id": "mod_world_stage", "role": "world_stage", "layer": 1, "code": mod_2d_label},
                        ],
                        "out_html": html_2d,
                    },
                },
            )["content"][0]["text"]
        )
        assert asm_2d["ok"], f"2D assemble failed: {asm_2d}"
        with _CDPSession(browser, is_3d=False, width=960, height=600) as cdp:
            cdp.navigate_file(Path(html_2d))
            cdp.drain_events(0.5)
            checks_2d = cdp.eval_js("window.__v62Checks2D")
            arr_2d_a = cdp.capture_png(OUT_DIR / "test_v62_2d_a.png")
            cdp.eval_js("window.__voHost.setState({ paletteMode: 'daylight' })")
            cdp.drain_events(0.3)
            arr_2d_b = cdp.capture_png(OUT_DIR / "test_v62_2d_b.png")
            errs_2d = list(cdp.js_errors)
        assert len(errs_2d) == 0, f"2D JS errors: {errs_2d}"
        assert checks_2d == {"overlapBlocked": True, "cornerClear": True}, f"2D registry failed: {checks_2d}"
        assert float(abs(arr_2d_b - arr_2d_a).mean()) > 40.0
        print(f"  OK: 2D Chromium PASS | jsErr=0 | checks={checks_2d} | stateDiff={abs(arr_2d_b - arr_2d_a).mean():.1f}", flush=True)

        # Tool 7: Pure CPU Reflect + Round-2 Stronger Non-MUST Guidance (User Decides!)
        print("[4/5] Verifying CPU `vo_v6_reflect` Two-Tier Soft Guidance (zero MUST, user decides)...", flush=True)
        ref_res = json.loads(
            _rpc(
                proc,
                10,
                "tools/call",
                {
                    "name": "vo_v6_reflect",
                    "arguments": {
                        "character": character,
                        "image_path": str(shot_3d),
                        "task_prompt": forge_prompt,
                        "v6_blueprint": con_res["v6_blueprint"],
                        "round_idx": 1,
                    },
                },
            )["content"][0]["text"]
        )
        g_txt = ref_res["soft_guidance"]["guidance_text"]
        assert "must" not in g_txt.lower(), f"Coercive MUST leaked into Round 2 guidance: {g_txt}"
        assert ref_res["soft_guidance"]["hard_binding"] is False
        assert ref_res["decision_owner"] == "user"
        print(
            f"  OK: Reflect PASS | gap={ref_res['reflection']['mean_gap_rad']} "
            f"| tone={ref_res['soft_guidance'].get('tone', ref_res['soft_guidance']['band'])} | decision_owner={ref_res['decision_owner']} | zero_MUST=True",
            flush=True,
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # Step 5: Verify V62StreamingOrchestrator Mid-Thought Tool-Calling Loop
    print("[5/5] Verifying V62StreamingOrchestrator mid-thought tool-call loop...", flush=True)
    svc = VisualOceanV62Service(device="cpu")
    orch = V62StreamingOrchestrator(svc)
    call_idx = {"n": 0}

    def fake_closed_llm(msgs, tools):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            assert tools and len(tools) == 2
            return {
                "content": "",
                "tool_calls": [
                    {"id": "tc_1", "name": "vo_v6_recall_entity", "arguments": {"phrase": "signboard"}},
                    {"id": "tc_2", "name": "vo_v6_spatial_prior", "arguments": {"subject_phrase": "building", "target_phrase": "signboard"}},
                ],
            }
        # Verify tool results were streamed back into messages before final code output!
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        return {"content": "```js\nfunction(ctx) { return (dt) => {}; }\n```", "tool_calls": []}

    loop_out = orch.run_layer_with_mid_thought_tools(
        character=character,
        messages=[{"role": "user", "content": "Build signboard layer"}],
        llm_call_fn=fake_closed_llm,
    )
    assert len(loop_out["tool_trace"]) == 2
    assert "function(ctx)" in loop_out["content"]
    print(f"  OK: Mid-Thought Orchestrator PASS | tool_hops_executed={len(loop_out['tool_trace'])}", flush=True)
    print("\nALL V6.2 STREAMING MCP + 3D/2D SINGLE-CLOSURE + DYNAMIC REGISTRY TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
