"""VisualOcean V6.1 — Clean 3D Offline HTML5 Assembler (Fixed Lifecycle & Shared Scene State).

Fixes the two host-runtime lifecycle bugs discovered during V6 forensic audit without touching `v5/`:
  1. Initializes `window.__voCamera`, `window.camera`, `ctx.domElement = renderer.domElement`,
     `ctx.reservations`, `ctx.structures`, `ctx.actors`, `ctx.envState` (`weather/timeOfDay/season`),
     and `ctx.onEnvChange(cb)` BEFORE calling any module's `init(ctx)`!
  2. Supports universal V6.1 orthogonal roles (`world_stage`, `static_structures`, `articulated_actors`,
     `interaction_camera`, `atmosphere_fx`) with clean offline Three.js r128 UMD & Node.js syntax check.
"""

from __future__ import annotations

import html as _html
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from v5.contracts import ALPHA10_THREE_JS, ModuleContract, inline_three_source
from v5.multiscale_planner import MacroBlueprint

from .security import escape_inline_script_json, has_script_close_tag, validate_write_html_path


def _neutral_html_title(task_prompt: str | None, fallback: str) -> str:
    """Keep the prompt argument for compatibility, but never publish it in browser history."""
    return _html.escape(fallback, quote=True)


V6_VALID_ROLES = (
    "world_stage",
    "static_structures",
    "articulated_actors",
    "interaction_camera",
    "atmosphere_fx",
    "environment",
    "subject",
    "materials_fx",
    "ui_hud",
)


def validate_v6_module(mod: ModuleContract) -> tuple[bool, list[str]]:
    """Lightweight static syntax & ABI validator for one V6 Three.js module."""
    errs: list[str] = []
    if mod.role not in V6_VALID_ROLES:
        errs.append(f"invalid_role:{mod.role}")
    code = (mod.code or "").strip()
    if not code:
        errs.append("empty_code")
        return False, errs
    if "CapsuleGeometry" in code:
        errs.append("forbidden_r128_CapsuleGeometry")
    if "outputColorSpace" in code:
        errs.append("forbidden_r128_outputColorSpace")
    if "requestAnimationFrame" in code:
        errs.append("forbidden_internal_requestAnimationFrame")
    if has_script_close_tag(code):
        errs.append("forbidden_raw_script_close_tag")
    # Node.js exact syntax pre-check (if node is installed)
    node_bin = shutil.which("node")
    if node_bin:
        probe_src = f"const __f = (\n{code}\n);\nif (typeof __f !== 'function') throw new Error('not_a_factory_function');\n"
        try:
            r = subprocess.run([node_bin, "--check"], input=probe_src, text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=8)
            if r.returncode != 0:
                msg = (r.stderr or r.stdout or "syntax_error").strip().splitlines()
                errs.append("js_syntax:" + " | ".join(msg[-3:]))
        except Exception:
            pass
    return len(errs) == 0, errs


def assemble_v6_three_html(
    bp: MacroBlueprint,
    modules: list[ModuleContract],
    layout_contract: dict[str, Any],
    *,
    out_html: Path | str,
) -> dict[str, Any]:
    """Assemble all V6 orthogonal modules into ONE self-contained offline Three.js r128 HTML5 showcase."""
    all_errs: list[str] = []
    for m in modules:
        ok_m, e_m = validate_v6_module(m)
        if not ok_m:
            all_errs.extend([f"{m.id}:{e}" for e in e_m])
    if all_errs:
        return {"ok": False, "errors": all_errs}

    three_src = inline_three_source() if ALPHA10_THREE_JS.is_file() else ""
    if not three_src:
        return {"ok": False, "errors": [f"Missing offline Three.js r128 UMD at {ALPHA10_THREE_JS}"]}

    mods_js_entries = []
    for m in modules:
        meta_json = escape_inline_script_json(
            json.dumps(
                {"id": m.id, "role": m.role, "bounds": m.bounds, "pivot": m.pivot, "layer": m.layer},
                ensure_ascii=False,
            )
        )
        mods_js_entries.append(f"  {{ meta: {meta_json}, factory: (\n{m.code.strip()}\n  ) }}")
    mods_array_js = "[\n" + ",\n".join(mods_js_entries) + "\n]"

    params_json = escape_inline_script_json(json.dumps(bp.scene_params, ensure_ascii=False, indent=2))
    layout_json = escape_inline_script_json(json.dumps(layout_contract, ensure_ascii=False))
    page_title = _neutral_html_title(bp.task_prompt, "Interactive 3D Scene")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{page_title}</title>
<style>
  html, body {{ margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:#0d1018; font-family:system-ui,-apple-system,sans-serif; }}
  canvas {{ display:block; width:100vw; height:100vh; }}
</style>
</head>
<body>
<script>
{three_src}
</script>
<script>
(() => {{
  const P = window.SCENE_PARAMS = {params_json};
  const LAYOUT = window.SCENE_LAYOUT = {layout_json};
  const W = window.innerWidth || {bp.width};
  const H = window.innerHeight || {bp.height};

  const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' }});
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = Number(P.exposure || 0.92);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(P.bgHex || '#141822');
  if (P.fogDensity > 0) scene.fog = new THREE.FogExp2(P.bgHex || '#141822', P.fogDensity);

  const camera = new THREE.PerspectiveCamera(Number(P.cameraFov || 46), W / Math.max(1, H), 0.1, 220);
  camera.position.set(11.5, 7.6, 12.2);
  camera.lookAt(-0.5, 1.5, -0.5);
  window.camera = camera;

  // Base rig lights (modulated smoothly by atmosphere_fx & time/weather/season state)
  const ambientLight = new THREE.AmbientLight(0xcbd6eb, Number(P.ambientIntensity || 0.32));
  scene.add(ambientLight);
  const hemiLight = new THREE.HemisphereLight(0x88a4cc, 0x262830, 0.38);
  scene.add(hemiLight);
  const sunLight = new THREE.DirectionalLight(0xfff0d8, Number(P.sunIntensity || 0.72));
  sunLight.position.set(12, 18, 10);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(1024, 1024);
  sunLight.shadow.camera.left = -16; sunLight.shadow.camera.right = 16;
  sunLight.shadow.camera.top = 16; sunLight.shadow.camera.bottom = -16;
  scene.add(sunLight);

  // Shared environment state & subscriber bus (weather / timeOfDay / season / activeView)
  const envState = {{
    weather: 'rain',      // 'rain' | 'clear' | 'snow' | 'fog'
    timeOfDay: 'night',   // 'night' | 'dusk' | 'day' | 'dawn'
    season: 'autumn',     // 'spring' | 'summer' | 'autumn' | 'winter'
    activeView: 'corner_34',
  }};
  const envListeners = [];
  const viewPresets = {{
    corner_34: {{ pos: [11.2, 7.2, 11.8], target: [-0.8, 1.6, -0.8], label: 'Corner 3/4' }},
    storefront: {{ pos: [5.4, 2.3, 6.2], target: [-1.0, 1.7, -1.0], label: 'Storefront' }},
    interior: {{ pos: [2.2, 2.1, 1.8], target: [-1.8, 1.5, -2.0], label: 'Interior' }},
    isometric: {{ pos: [15.5, 13.5, 15.5], target: [-0.6, 1.0, -0.6], label: 'Diorama Top' }},
    street_level: {{ pos: [-6.8, 2.2, 8.8], target: [-0.6, 1.8, -0.8], label: 'Street Side' }},
  }};

  function applyPresetImmediate(name) {{
    const pr = viewPresets[name] || viewPresets.corner_34;
    envState.activeView = name in viewPresets ? name : 'corner_34';
    camera.position.set(pr.pos[0], pr.pos[1], pr.pos[2]);
    camera.lookAt(pr.target[0], pr.target[1], pr.target[2]);
  }}

  // CRITICAL V6.1 FIX: Mount window.__voCamera & window.__voShowcase BEFORE calling any module init(ctx)!
  let customViewHandler = null;
  window.__voCamera = {{
    camera,
    presets: viewPresets,
    registerPreset(name, pos, target, label) {{ viewPresets[name] = {{ pos, target, label: label || name }}; }},
    setCustomHandler(fn) {{ customViewHandler = fn; }},
    setView(name) {{
      const mapName = name === 'main_34' ? 'corner_34' : (name === 'side' ? 'street_level' : (name === 'closeup' ? 'storefront' : name));
      if (typeof customViewHandler === 'function') {{
        customViewHandler(mapName);
      }} else {{
        applyPresetImmediate(mapName);
      }}
      renderer.render(scene, camera);
    }},
  }};

  function setEnvState(patch) {{
    Object.assign(envState, patch || {{}});
    for (const fn of envListeners) {{
      try {{ fn({{ ...envState }}, ctx); }} catch (e) {{ console.error(e); }}
    }}
    renderer.render(scene, camera);
  }}

  window.__voShowcase = {{
    getState: () => ({{ ...envState, presets: Object.keys(viewPresets) }}),
    setEnv: setEnvState,
    setView: (name) => window.__voCamera.setView(name),
  }};

  const stage = {{
    groundY: 0,
    getGroundY: (x, z) => 0,
    colliders: [],
    doorway: {{ center: new THREE.Vector3(-1.2, 0.14, 1.8), openAmount: 0 }},
  }};

  const ctx = {{
    THREE,
    scene,
    camera,
    renderer,
    domElement: renderer.domElement,  // CRITICAL V6.1 FIX: direct alias prevents ctx.domElement undefined!
    params: P,
    layout: LAYOUT,
    reservations: LAYOUT.reservations || [],
    stage,
    lights: {{ ambient: ambientLight, hemi: hemiLight, sun: sunLight }},
    structures: {{}},
    actors: [],
    envState,
    setEnvState,
    onEnvChange(cb) {{ if (typeof cb === 'function') envListeners.push(cb); }},
    subjectRoot: null,
    width: W,
    height: H,
  }};

  window.__voProbe = {{
    getBounds() {{
      const root = ctx.subjectRoot || scene;
      const box = new THREE.Box3().setFromObject(root);
      if (box.isEmpty()) return null;
      const sz = new THREE.Vector3(); const ct = new THREE.Vector3();
      box.getSize(sz); box.getCenter(ct);
      return {{ min: [box.min.x, box.min.y, box.min.z], max: [box.max.x, box.max.y, box.max.z], size: [sz.x, sz.y, sz.z], center: [ct.x, ct.y, ct.z] }};
    }},
  }};

  const __MOD_SPECS = {mods_array_js};
  const __MODULES = [];
  for (const spec of __MOD_SPECS) {{
    const inst = spec.factory(spec.meta);
    __MODULES.push({{ meta: spec.meta, inst }});
  }}
  for (const m of __MODULES) {{
    if (m.inst && typeof m.inst.init === 'function') {{
      try {{ m.inst.init(ctx); }} catch (e) {{ console.error('[' + m.meta.id + '.init]', e); }}
    }}
  }}
  // Sync initial environment state to all subscribers cleanly
  setEnvState({{}});

  window.addEventListener('resize', () => {{
    const nw = window.innerWidth || W, nh = window.innerHeight || H;
    camera.aspect = nw / Math.max(1, nh);
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  }});

  let lastT = performance.now();
  function animate(now) {{
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
    lastT = now;
    for (const m of __MODULES) {{
      if (m.inst && typeof m.inst.update === 'function') {{
        try {{ m.inst.update(dt, ctx); }} catch (e) {{ console.error('[' + m.meta.id + '.update]', e); }}
      }}
    }}
    renderer.render(scene, camera);
  }}
  requestAnimationFrame(animate);
}})();
</script>
</body>
</html>
"""
    out_p = validate_write_html_path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return {"ok": True, "out_html": str(out_p), "html_length": len(html)}


# ---------------------------------------------------------------------------
# V6.2 Universal Zero-Hardcoded-Label Assemblers (3D Three.js + 2D Canvas/SVG)
#   - Single-Closure ABI: `function(ctx) { ... return (dt) => {}; }` (backward-compatible with `{init, update}`)
#   - Dynamic `ctx.state`, `ctx.anchors`, `ctx.clock`, `ctx.registry` (ZERO hardcoded business labels!)
#   - Per-module fault isolation + finite light intensity guard
# ---------------------------------------------------------------------------
def assemble_v62_three_html(
    bp: MacroBlueprint,
    modules: list[ModuleContract],
    interface_schema: dict[str, Any],
    *,
    out_html: Path | str,
) -> dict[str, Any]:
    """Assemble V6.2 Single-Closure (or legacy) 3D modules with zero hardcoded business labels."""
    all_errs: list[str] = []
    for m in modules:
        ok_m, e_m = validate_v6_module(m)
        if not ok_m:
            all_errs.extend([f"{m.id}:{e}" for e in e_m])
    if all_errs:
        return {"ok": False, "errors": all_errs}

    three_src = inline_three_source() if ALPHA10_THREE_JS.is_file() else ""
    if not three_src:
        return {"ok": False, "errors": [f"Missing offline Three.js r128 UMD at {ALPHA10_THREE_JS}"]}

    mods_js_entries = []
    for m in modules:
        meta_json = escape_inline_script_json(json.dumps({"id": m.id, "role": m.role, "layer": m.layer}, ensure_ascii=False))
        mods_js_entries.append(f"  {{ meta: {meta_json}, factory: (\n{m.code.strip()}\n  ) }}")
    mods_array_js = "[\n" + ",\n".join(mods_js_entries) + "\n]"

    params_json = escape_inline_script_json(json.dumps(bp.scene_params, ensure_ascii=False, indent=2))
    schema_json = escape_inline_script_json(json.dumps(interface_schema, ensure_ascii=False))
    page_title = _neutral_html_title(bp.task_prompt, "Interactive 3D Scene")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{page_title}</title>
<style>
  html, body {{ margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:#0d1018; font-family:system-ui,-apple-system,sans-serif; }}
  canvas {{ display:block; width:100vw; height:100vh; }}
</style>
</head>
<body>
<script>
{three_src}
</script>
<script>
(() => {{
  const P = window.SCENE_PARAMS = {params_json};
  const SCHEMA = window.INTERFACE_SCHEMA = {schema_json};
  const W = window.innerWidth || {bp.width};
  const H = window.innerHeight || {bp.height};

  const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' }});
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = Number(P.exposure || 0.92);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(P.bgHex || '#141822');
  if (P.fogDensity > 0) scene.fog = new THREE.FogExp2(P.bgHex || '#141822', P.fogDensity);

  const camera = new THREE.PerspectiveCamera(Number(P.cameraFov || 46), W / Math.max(1, H), 0.1, 260);
  camera.position.set(11.0, 7.2, 11.5);
  camera.lookAt(0, 1.4, 0);
  window.camera = camera;

  const ambientLight = new THREE.AmbientLight(0xcbd6eb, Number(P.ambientIntensity || 0.34));
  scene.add(ambientLight);
  const hemiLight = new THREE.HemisphereLight(0x88a4cc, 0x262830, 0.38);
  scene.add(hemiLight);
  const sunLight = new THREE.DirectionalLight(0xfff0d8, Number(P.sunIntensity || 0.75));
  sunLight.position.set(12, 18, 10);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(1024, 1024);
  sunLight.shadow.camera.left = -16; sunLight.shadow.camera.right = 16;
  sunLight.shadow.camera.top = 16; sunLight.shadow.camera.bottom = -16;
  scene.add(sunLight);

  // 1. Universal Dynamic State Bus (ZERO hardcoded business keys!)
  const _state = Object.assign({{}}, SCHEMA.initial_state || {{}});
  const _subs = [];
  const stateApi = {{
    schema: SCHEMA.state_schema || {{}},
    get: (k) => _state[k],
    all: () => Object.assign({{}}, _state),
    set(patch) {{
      if (patch && typeof patch === 'object') Object.assign(_state, patch);
      const snap = Object.assign({{}}, _state);
      for (const fn of _subs) {{
        try {{ fn(snap, ctx); }} catch (e) {{ console.error('[state.sub]', e); }}
      }}
      renderer.render(scene, camera);
    }},
    subscribe(fn) {{
      if (typeof fn === 'function') _subs.push(fn);
      return () => {{ const i = _subs.indexOf(fn); if (i >= 0) _subs.splice(i, 1); }};
    }},
  }};

  // 2. Universal Normalized 3D Anchors (always THREE.Vector3 — never Array vs Vector3 mismatch!)
  const _anchors = Object.create(null);
  function toVec3(v) {{
    if (v && v.isVector3) return v.clone();
    if (Array.isArray(v)) return new THREE.Vector3(Number(v[0] || 0), Number(v[1] || 0), Number(v[2] || 0));
    if (v && typeof v === 'object') return new THREE.Vector3(Number(v.x || 0), Number(v.y || 0), Number(v.z || 0));
    return new THREE.Vector3(0, 0, 0);
  }}
  const anchorsApi = {{
    set(name, v) {{ const vec = toVec3(v); _anchors[String(name)] = vec; return vec.clone(); }},
    get(name) {{ const v = _anchors[String(name)]; return v ? v.clone() : null; }},
    list: () => Object.keys(_anchors),
    all() {{
      const out = {{}};
      for (const k of Object.keys(_anchors)) out[k] = [_anchors[k].x, _anchors[k].y, _anchors[k].z];
      return out;
    }},
  }};

  // 3. Dynamic Occupancy Registry (Hero-First Free Composition — ZERO hardcoded coordinate boxes!)
  const _regions = Object.create(null);
  const registryApi = {{
    claim(id, objOrBox, kind) {{
      let box = null;
      if (objOrBox && objOrBox.isBox3) {{
        box = objOrBox.clone();
      }} else if (objOrBox && objOrBox.isObject3D) {{
        objOrBox.updateMatrixWorld(true);
        box = new THREE.Box3().setFromObject(objOrBox);
      }} else if (objOrBox && objOrBox.min && objOrBox.max) {{
        box = new THREE.Box3(toVec3(objOrBox.min), toVec3(objOrBox.max));
      }}
      if (!box || box.isEmpty()) return null;
      const center = new THREE.Vector3(); const size = new THREE.Vector3();
      box.getCenter(center); box.getSize(size);
      _regions[String(id)] = {{ id: String(id), kind: String(kind || 'solid'), box, center, size }};
      if (String(id) === 'hero' && !_anchors.hero_center) _anchors.hero_center = center.clone();
      return registryApi.getBounds(id);
    }},
    getBounds(id) {{
      const r = _regions[String(id)];
      if (!r) return null;
      return {{
        id: r.id, kind: r.kind,
        min: [r.box.min.x, r.box.min.y, r.box.min.z],
        max: [r.box.max.x, r.box.max.y, r.box.max.z],
        center: [r.center.x, r.center.y, r.center.z],
        size: [r.size.x, r.size.y, r.size.z],
      }};
    }},
    isClear(x, z, radius, opts) {{
      const rad = Math.max(0.05, Number(radius || 0.6));
      const o = opts || {{}};
      const ignore = new Set(Array.isArray(o.ignore) ? o.ignore : []);
      for (const k of Object.keys(_regions)) {{
        if (ignore.has(k)) continue;
        const b = _regions[k].box;
        if (x + rad > b.min.x && x - rad < b.max.x && z + rad > b.min.z && z - rad < b.max.z) return false;
      }}
      // Dynamic sightline guard between current camera and claimed hero center
      if (o.checkSightline !== false && _regions.hero) {{
        const ax = camera.position.x, az = camera.position.z;
        const bx = _regions.hero.center.x, bz = _regions.hero.center.z;
        const dx = bx - ax, dz = bz - az;
        const len2 = dx * dx + dz * dz;
        if (len2 > 1e-4) {{
          const t = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / len2));
          if (t > 0.08 && t < 0.92) {{
            const px = ax + dx * t, pz = az + dz * t;
            const dist = Math.hypot(x - px, z - pz);
            if (dist < rad + 1.6) return false;
          }}
        }}
      }}
      return true;
    }},
    list: () => Object.keys(_regions),
    all() {{
      const out = {{}};
      for (const k of Object.keys(_regions)) out[k] = registryApi.getBounds(k);
      return out;
    }},
  }};

  let customViewHandler = null;
  const viewPresets = {{}};
  window.__voCamera = {{
    camera,
    presets: viewPresets,
    registerPreset(name, pos, target, label) {{ viewPresets[name] = {{ pos, target, label: label || name }}; }},
    setCustomHandler(fn) {{ customViewHandler = fn; }},
    setView(name) {{
      if (typeof customViewHandler === 'function') {{
        customViewHandler(name);
      }} else if (viewPresets[name]) {{
        const pr = viewPresets[name];
        camera.position.set(pr.pos[0], pr.pos[1], pr.pos[2]);
        camera.lookAt(pr.target[0], pr.target[1], pr.target[2]);
      }}
      renderer.render(scene, camera);
    }},
  }};

  const clock = {{ elapsedSec: 0, dt: 0.016 }};
  const stage = {{ groundY: 0, getGroundY: (x, z) => 0 }};

  const ctx = {{
    THREE, scene, camera, renderer,
    domElement: renderer.domElement,
    params: P,
    schema: SCHEMA,
    clock,
    state: stateApi,
    anchors: anchorsApi,
    registry: registryApi,
    stage,
    lights: {{ ambient: ambientLight, hemi: hemiLight, sun: sunLight }},
    structures: {{}},
    actors: [],
    subjectRoot: null,
    width: W, height: H,
    // Soft backward-compatible aliases
    envState: _state,
    setEnvState: (patch) => stateApi.set(patch),
    onEnvChange: (fn) => stateApi.subscribe(fn),
  }};

  window.__voHost = {{
    getState: () => stateApi.all(),
    setState: (patch) => stateApi.set(patch),
    getAnchors: () => anchorsApi.all(),
    getRegistry: () => registryApi.all(),
    setView: (name) => window.__voCamera.setView(name),
  }};
  window.__voShowcase = {{
    getState: () => stateApi.all(),
    setEnv: (patch) => stateApi.set(patch),
    setView: (name) => window.__voCamera.setView(name),
  }};

  // Instantiate Single-Closure OR Legacy {{init, update}} modules with per-module fault isolation
  const __MOD_SPECS = {mods_array_js};
  const __UPDATERS = [];
  for (const spec of __MOD_SPECS) {{
    try {{
      const res = spec.factory(ctx, spec.meta);
      if (typeof res === 'function') {{
        __UPDATERS.push({{ id: spec.meta.id, fn: res }});
      }} else if (res && typeof res === 'object') {{
        if (typeof res.init === 'function') res.init(ctx);
        if (typeof res.update === 'function') __UPDATERS.push({{ id: spec.meta.id, fn: (dt) => res.update(dt, ctx) }});
      }}
    }} catch (e) {{
      console.error('[' + spec.meta.id + '.init]', e);
    }}
  }}
  stateApi.set({{}});

  window.addEventListener('resize', () => {{
    const nw = window.innerWidth || W, nh = window.innerHeight || H;
    camera.aspect = nw / Math.max(1, nh);
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  }});

  function sanitizeLights() {{
    scene.traverse((o) => {{
      if (o.isLight && !Number.isFinite(o.intensity)) o.intensity = 0.8;
    }});
  }}

  let lastT = performance.now();
  function animate(now) {{
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
    lastT = now;
    clock.dt = dt;
    clock.elapsedSec += dt;
    for (const u of __UPDATERS) {{
      try {{ u.fn(dt, ctx); }} catch (e) {{ console.error('[' + u.id + '.update]', e); }}
    }}
    sanitizeLights();
    renderer.render(scene, camera);
  }}
  requestAnimationFrame(animate);
}})();
</script>
</body>
</html>
"""
    out_p = validate_write_html_path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return {"ok": True, "out_html": str(out_p), "html_length": len(html)}


def assemble_v62_2d_html(
    bp: MacroBlueprint,
    modules: list[ModuleContract],
    interface_schema: dict[str, Any],
    *,
    out_html: Path | str,
) -> dict[str, Any]:
    """Assemble V6.2 Single-Closure 2D Canvas/SVG/Pixel modules with 2D Rect Occupancy Registry."""
    all_errs: list[str] = []
    for m in modules:
        ok_m, e_m = validate_v6_module(m)
        if not ok_m:
            all_errs.extend([f"{m.id}:{e}" for e in e_m])
    if all_errs:
        return {"ok": False, "errors": all_errs}

    mods_js_entries = []
    for m in modules:
        meta_json = escape_inline_script_json(json.dumps({"id": m.id, "role": m.role, "layer": m.layer}, ensure_ascii=False))
        mods_js_entries.append(f"  {{ meta: {meta_json}, factory: (\n{m.code.strip()}\n  ) }}")
    mods_array_js = "[\n" + ",\n".join(mods_js_entries) + "\n]"

    params_json = escape_inline_script_json(json.dumps(bp.scene_params, ensure_ascii=False, indent=2))
    schema_json = escape_inline_script_json(json.dumps(interface_schema, ensure_ascii=False))
    page_title = _neutral_html_title(bp.task_prompt, "Interactive 2D Canvas")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{page_title}</title>
<style>
  html, body {{ margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:#0d1018; display:flex; align-items:center; justify-content:center; font-family:system-ui,-apple-system,sans-serif; }}
  #stage-wrap {{ position:relative; width:{bp.width}px; height:{bp.height}px; }}
  canvas, svg {{ position:absolute; inset:0; width:100%; height:100%; display:block; }}
</style>
</head>
<body>
<div id="stage-wrap">
  <canvas id="vo-canvas" width="{bp.width}" height="{bp.height}"></canvas>
  <svg id="vo-svg" viewBox="0 0 {bp.width} {bp.height}" xmlns="http://www.w3.org/2000/svg" style="pointer-events:none;"></svg>
</div>
<script>
(() => {{
  const P = window.SCENE_PARAMS = {params_json};
  const SCHEMA = window.INTERFACE_SCHEMA = {schema_json};
  const W = {bp.width}, H = {bp.height};
  const canvas = document.getElementById('vo-canvas');
  const g = canvas.getContext('2d');
  const svg = document.getElementById('vo-svg');

  const _state = Object.assign({{}}, SCHEMA.initial_state || {{}});
  const _subs = [];
  const stateApi = {{
    schema: SCHEMA.state_schema || {{}},
    get: (k) => _state[k],
    all: () => Object.assign({{}}, _state),
    set(patch) {{
      if (patch && typeof patch === 'object') Object.assign(_state, patch);
      const snap = Object.assign({{}}, _state);
      for (const fn of _subs) {{ try {{ fn(snap, ctx); }} catch (e) {{ console.error('[state.sub]', e); }} }}
    }},
    subscribe(fn) {{
      if (typeof fn === 'function') _subs.push(fn);
      return () => {{ const i = _subs.indexOf(fn); if (i >= 0) _subs.splice(i, 1); }};
    }},
  }};

  const _anchors = Object.create(null);
  const anchorsApi = {{
    set(name, v) {{
      const p = Array.isArray(v) ? {{ x: Number(v[0]||0), y: Number(v[1]||0) }} : {{ x: Number((v&&v.x)||0), y: Number((v&&v.y)||0) }};
      _anchors[String(name)] = p;
      return {{ ...p }};
    }},
    get: (name) => (_anchors[String(name)] ? {{ ..._anchors[String(name)] }} : null),
    list: () => Object.keys(_anchors),
    all: () => Object.assign({{}}, _anchors),
  }};

  // 2D Rect Occupancy Registry (hero claims rect, labels/props avoid overlapping!)
  const _regions = Object.create(null);
  const registryApi = {{
    claim(id, rect, kind) {{
      if (!rect) return null;
      const r = {{ id: String(id), kind: String(kind||'solid'), x: Number(rect.x||0), y: Number(rect.y||0), w: Number(rect.w||0), h: Number(rect.h||0) }};
      _regions[r.id] = r;
      return {{ ...r }};
    }},
    getBounds: (id) => (_regions[String(id)] ? {{ ..._regions[String(id)] }} : null),
    isClear(rect, opts) {{
      if (!rect) return true;
      const pad = Number((opts && opts.pad) || 4);
      const ignore = new Set(Array.isArray(opts && opts.ignore) ? opts.ignore : []);
      const ax0 = rect.x - pad, ay0 = rect.y - pad, ax1 = rect.x + rect.w + pad, ay1 = rect.y + rect.h + pad;
      for (const k of Object.keys(_regions)) {{
        if (ignore.has(k)) continue;
        const b = _regions[k];
        if (ax0 < b.x + b.w && ax1 > b.x && ay0 < b.y + b.h && ay1 > b.y) return false;
      }}
      return true;
    }},
    list: () => Object.keys(_regions),
    all: () => Object.assign({{}}, _regions),
  }};

  const clock = {{ elapsedSec: 0, dt: 0.016 }};
  const ctx = {{
    canvas, g, svg, domElement: canvas,
    width: W, height: H,
    params: P, schema: SCHEMA,
    clock, state: stateApi, anchors: anchorsApi, registry: registryApi,
    structures: {{}}, actors: [],
  }};

  window.__voHost = {{
    getState: () => stateApi.all(),
    setState: (patch) => stateApi.set(patch),
    getAnchors: () => anchorsApi.all(),
    getRegistry: () => registryApi.all(),
  }};

  const __MOD_SPECS = {mods_array_js};
  const __UPDATERS = [];
  for (const spec of __MOD_SPECS) {{
    try {{
      const res = spec.factory(ctx, spec.meta);
      if (typeof res === 'function') __UPDATERS.push({{ id: spec.meta.id, fn: res }});
      else if (res && typeof res === 'object') {{
        if (typeof res.init === 'function') res.init(ctx);
        if (typeof res.update === 'function') __UPDATERS.push({{ id: spec.meta.id, fn: (dt) => res.update(dt, ctx) }});
      }}
    }} catch (e) {{ console.error('[' + spec.meta.id + '.init]', e); }}
  }}
  stateApi.set({{}});

  if (__UPDATERS.length > 0) {{
    let lastT = performance.now();
    function tick(now) {{
      requestAnimationFrame(tick);
      const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
      lastT = now;
      clock.dt = dt; clock.elapsedSec += dt;
      for (const u of __UPDATERS) {{ try {{ u.fn(dt, ctx); }} catch (e) {{ console.error('[' + u.id + '.update]', e); }} }}
    }}
    requestAnimationFrame(tick);
  }}
}})();
</script>
</body>
</html>
"""
    out_p = validate_write_html_path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return {"ok": True, "out_html": str(out_p), "html_length": len(html)}
