import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

const EYES = [
  { key: "comp", label: "构图" },
  { key: "color", label: "色彩" },
  { key: "material", label: "材质" },
  { key: "space", label: "空间" },
  { key: "semantic", label: "语义" },
  { key: "subject", label: "主体" },
  { key: "entropy", label: "熵律" },
];

const DEFAULT_PALETTE = ["#0b1324", "#1d3557", "#38bdf8", "#a78bfa", "#f5c27a"];

function hexToRgb(hex) {
  const s = String(hex || "#38bdf8").replace("#", "").trim();
  if (s.length === 3) {
    return [parseInt(s[0] + s[0], 16), parseInt(s[1] + s[1], 16), parseInt(s[2] + s[2], 16)];
  }
  const n = parseInt(s.padEnd(6, "0").slice(0, 6), 16);
  if (Number.isNaN(n)) return [56, 189, 248];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgba(hex, a) {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}

// Lift dark character palette hues into luminous sci-fi glow while preserving hue identity
function liftGlow(hex, fallbackHex = "#38bdf8", minLuma = 148) {
  const [r, g, b] = hexToRgb(hex);
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  if (lum >= minLuma) return hex;
  const [fr, fg, fb] = hexToRgb(fallbackHex);
  const k = Math.min(0.76, (minLuma - lum) / Math.max(1, minLuma));
  const nr = Math.round(r * (1 - k) + fr * k);
  const ng = Math.round(g * (1 - k) + fg * k);
  const nb = Math.round(b * (1 - k) + fb * k);
  return `#${nr.toString(16).padStart(2, "0")}${ng.toString(16).padStart(2, "0")}${nb.toString(16).padStart(2, "0")}`;
}

function bandInfo(strength, enabled) {
  if (!enabled) return { text: "休眠待机 · 不干涉", color: "#64748b" };
  if (strength <= 0) return { text: "0% 静默观察 · 纯模型自由发挥", color: "#94a3b8" };
  if (strength <= 35) return { text: `${strength}% 轻度缓冲 · 柔和灵感提示`, color: "#38bdf8" };
  if (strength <= 70) return { text: `${strength}% 记忆共振 · 平衡角色美学`, color: "#818cf8" };
  return { text: `${strength}% 深度沉浸 · 强风格参考（不锁死）`, color: "#f59e0b" };
}

// ---------------------------------------------------------------------------
// Sci-Fi + Artistic Thinking Graph Engine ("深海星仪 · Abyssal Astrolabe")
// ---------------------------------------------------------------------------
class ThinkingAstrolabe {
  constructor(canvas) {
    this.canvas = canvas;
    this.g = canvas.getContext("2d");
    this.t = 0;
    this.enabled = true;
    this.strength = 60;
    this.character = "AUTO";
    this.palette = [...DEFAULT_PALETTE];
    this.eyeVals = [0.72, 0.78, 0.68, 0.74, 0.82, 0.70, 0.65];
    this.targetEyeVals = [...this.eyeVals];
    this.nodes = [];
    this.links = [];
    this.shockwaves = [];
    this.stars = Array.from({ length: 48 }, (_, i) => ({
      x: ((i * 73) % 100) / 100,
      y: ((i * 41 + 17) % 100) / 100,
      r: 0.6 + (i % 3) * 0.55,
      ph: i * 0.9,
    }));
    this.lastEventTs = 0;
    this._seedDefaultNodes();
    this._raf = requestAnimationFrame((now) => this._loop(now));
    this._lastNow = performance.now();
  }

  _seedDefaultNodes() {
    const defaults = ["building", "signboard", "light", "material", "space", "horizon"];
    this.nodes = defaults.map((label, i) => ({
      label,
      color: liftGlow(this.palette[2 + (i % 3)] || "#38bdf8", DEFAULT_PALETTE[2 + (i % 3)]),
      angle: (i / defaults.length) * Math.PI * 2 + 0.35,
      radiusNorm: 0.92 + (i % 2) * 0.12,
      speed: 0.11,
      size: 3.4 + (i % 3) * 0.9,
      pulse: 0.45,
    }));
  }

  ingestSnapshot(snap) {
    if (!snap || !snap.settings) return;
    this.enabled = Boolean(snap.settings.enabled);
    this.strength = Number(snap.settings.interference_strength ?? 60);
    this.character = String(snap.settings.active_character || "AUTO");

    const evs = Array.isArray(snap.recent_events) ? snap.recent_events : [];
    const latest = evs.length ? evs[evs.length - 1] : null;

    // Extract latest real palette & nodes from recent events
    for (let i = evs.length - 1; i >= 0; i--) {
      const e = evs[i];
      if (Array.isArray(e.palette) && e.palette.length >= 3) {
        this.palette = [...e.palette, ...DEFAULT_PALETTE].slice(0, 5);
        break;
      }
    }

    if (latest && Number(latest.ts || 0) > this.lastEventTs) {
      this.lastEventTs = Number(latest.ts || Date.now() / 1000);
      this.triggerShockwave(this.palette[2] || "#38bdf8");
      if (Array.isArray(latest.nodes) && latest.nodes.length > 0) {
        const picked = latest.nodes.slice(0, 7);
        this.nodes = picked.map((n, idx) => ({
          label: String(n.label || "entity"),
          color: liftGlow(n.color || this.palette[2 + (idx % 3)] || "#38bdf8", DEFAULT_PALETTE[2 + (idx % 3)]),
          angle: (idx / Math.max(1, picked.length)) * Math.PI * 2 + 0.25,
          radiusNorm: 0.92 + (idx % 2) * 0.13,
          speed: 0.11,
          size: 3.5 + Math.min(2.8, Number(n.sim || 0.35) * 5),
          pulse: 1.0,
        }));
      }
      if (latest.eye_gaps && typeof latest.eye_gaps === "object") {
        const g = latest.eye_gaps;
        this.targetEyeVals = [
          Math.max(0.25, 1 - Number(g.comp || 0.5) * 0.5),
          Math.max(0.25, 1 - Number(g.color || 0.5) * 0.5),
          Math.max(0.25, 1 - Number(g.material || 0.5) * 0.5),
          Math.max(0.25, 1 - Number(g.space || 0.5) * 0.5),
          0.84,
          0.78,
          Math.max(0.25, 1 - Number(g.entropy || 0.5) * 0.5),
        ];
      } else {
        const s = 0.48 + (this.strength / 100) * 0.42;
        this.targetEyeVals = EYES.map((_, idx) => Math.min(0.95, s + Math.sin(this.t + idx * 1.1) * 0.1));
      }
    }
  }

  triggerShockwave(color) {
    this.shockwaves.push({ r: 0.08, alpha: 0.95, color: color || "#38bdf8" });
    if (this.shockwaves.length > 6) this.shockwaves.shift();
  }

  _resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(260, Math.round(rect.width * dpr));
    const h = Math.max(190, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    return { w, h, dpr };
  }

  _loop(now) {
    this._raf = requestAnimationFrame((ts) => this._loop(ts));
    const dt = Math.min(0.05, Math.max(0.004, (now - this._lastNow) / 1000));
    this._lastNow = now;

    const activity = this.enabled ? 0.22 + (this.strength / 100) * 0.95 : 0.08;
    this.t += dt * (0.65 + activity * 1.15);

    const { w, h, dpr } = this._resize();
    const g = this.g;
    const cx = w * 0.5;
    const cy = h * 0.49;
    const R = Math.min(w, h) * 0.38;

    const cPrimary = liftGlow(this.palette[2] || "#38bdf8", "#38bdf8", 162);
    const cAccent = liftGlow(this.palette[3] || "#a78bfa", "#a78bfa", 156);
    const cWarm = liftGlow(this.palette[4] || "#f5c27a", "#f5c27a", 168);
    const cDeep = this.palette[0] || "#070c18";

    // 1. Deep Abyssal Nebula Background
    g.clearRect(0, 0, w, h);
    const bgGrad = g.createRadialGradient(cx, cy, R * 0.06, cx, cy, Math.max(w, h) * 0.72);
    bgGrad.addColorStop(0, this.enabled ? rgba(cPrimary, 0.16 + activity * 0.08) : "rgba(30,41,59,0.16)");
    bgGrad.addColorStop(0.45, rgba(cDeep, 0.92));
    bgGrad.addColorStop(1, "#040711");
    g.fillStyle = bgGrad;
    g.fillRect(0, 0, w, h);

    // Star dust
    for (const st of this.stars) {
      const tw = 0.22 + 0.55 * (0.5 + 0.5 * Math.sin(this.t * 1.4 + st.ph));
      g.fillStyle = `rgba(210,232,255,${tw * (this.enabled ? 0.65 : 0.25)})`;
      g.beginPath();
      g.arc(st.x * w, st.y * h, st.r * dpr, 0, Math.PI * 2);
      g.fill();
    }

    // 2. Bioluminescent Flowing Memory Ocean Ribbons (Amplitude governed by Rheostat!)
    const waveAmp = (4 + (this.strength / 100) * 18) * dpr * (this.enabled ? 1 : 0.25);
    for (let layer = 0; layer < 4; layer++) {
      g.beginPath();
      const baseY = h * (0.64 + layer * 0.085);
      const col = layer % 2 === 0 ? cPrimary : cAccent;
      for (let x = 0; x <= w; x += Math.max(8, Math.floor(w / 44))) {
        const u = x / w;
        const y =
          baseY +
          Math.sin(u * Math.PI * (2.6 + layer * 0.55) + this.t * (0.9 + layer * 0.22)) * waveAmp * (1 - layer * 0.16) +
          Math.cos(u * Math.PI * 5.2 - this.t * 0.65 + layer) * waveAmp * 0.32;
        if (x === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.strokeStyle = rgba(col, this.enabled ? 0.24 - layer * 0.04 : 0.08);
      g.lineWidth = (1.5 - layer * 0.2) * dpr;
      g.stroke();
    }

    // 3. Precision Sci-Fi Astrolabe Rings & Telemetry Ticks
    const ringCols = [rgba(cPrimary, 0.34), rgba(cAccent, 0.26), rgba(cWarm, 0.22)];
    [1.02, 0.78, 0.52].forEach((mul, idx) => {
      g.save();
      g.translate(cx, cy);
      g.rotate(this.t * (idx % 2 === 0 ? 0.12 : -0.18) * (idx + 1) * 0.5);
      g.beginPath();
      g.arc(0, 0, R * mul, 0, Math.PI * 2);
      g.strokeStyle = this.enabled ? ringCols[idx] : "rgba(148,163,184,0.16)";
      g.lineWidth = (idx === 0 ? 1.15 : 0.9) * dpr;
      if (idx === 1) g.setLineDash([5 * dpr, 7 * dpr]);
      g.stroke();
      g.setLineDash([]);

      // Degree ticks on outer astrolabe ring
      if (idx === 0) {
        const ticks = 36;
        for (let k = 0; k < ticks; k++) {
          const a = (k / ticks) * Math.PI * 2;
          const major = k % 3 === 0;
          const r0 = R * (major ? 0.95 : 0.985);
          const r1 = R * (major ? 1.08 : 1.045);
          g.beginPath();
          g.moveTo(Math.cos(a) * r0, Math.sin(a) * r0);
          g.lineTo(Math.cos(a) * r1, Math.sin(a) * r1);
          g.strokeStyle = rgba(major ? cWarm : cPrimary, this.enabled ? (major ? 0.55 : 0.25) : 0.12);
          g.lineWidth = (major ? 1.3 : 0.8) * dpr;
          g.stroke();
        }
      }
      g.restore();
    });

    // 4. 7-Eye Harmonic Resonance Polygon
    const pts = [];
    for (let i = 0; i < 7; i++) {
      this.eyeVals[i] += (this.targetEyeVals[i] - this.eyeVals[i]) * Math.min(1, dt * 3.5);
      const breath = Math.sin(this.t * 1.8 + i * 0.95) * (0.04 + activity * 0.04);
      const val = Math.max(0.2, Math.min(0.96, this.eyeVals[i] * (0.55 + activity * 0.45) + breath));
      const ang = -Math.PI / 2 + (i / 7) * Math.PI * 2 + Math.sin(this.t * 0.35) * 0.05;
      pts.push({
        x: cx + Math.cos(ang) * R * 0.72 * val,
        y: cy + Math.sin(ang) * R * 0.72 * val,
        ax: cx + Math.cos(ang) * R * 0.86,
        ay: cy + Math.sin(ang) * R * 0.86,
        label: EYES[i].label,
      });
    }

    // Radial spokes
    for (const p of pts) {
      g.beginPath();
      g.moveTo(cx, cy);
      g.lineTo(p.ax, p.ay);
      g.strokeStyle = rgba(cPrimary, 0.11);
      g.lineWidth = 0.8 * dpr;
      g.stroke();
    }

    // Glowing 7-eye filled manifold
    g.beginPath();
    pts.forEach((p, i) => (i === 0 ? g.moveTo(p.x, p.y) : g.lineTo(p.x, p.y)));
    g.closePath();
    const polyGrad = g.createRadialGradient(cx, cy, R * 0.05, cx, cy, R * 0.76);
    polyGrad.addColorStop(0, rgba(cWarm, this.enabled ? 0.34 : 0.08));
    polyGrad.addColorStop(0.55, rgba(cPrimary, this.enabled ? 0.24 : 0.06));
    polyGrad.addColorStop(1, rgba(cAccent, this.enabled ? 0.14 : 0.04));
    g.fillStyle = polyGrad;
    g.fill();
    g.strokeStyle = this.enabled ? rgba(cPrimary, 0.82) : "rgba(148,163,184,0.32)";
    g.lineWidth = 1.5 * dpr;
    g.stroke();

    // 7-Eye vertices & crisp labels
    g.font = `${Math.round(9.5 * dpr)}px system-ui, sans-serif`;
    g.textAlign = "center";
    g.textBaseline = "middle";
    for (const p of pts) {
      g.fillStyle = this.enabled ? cWarm : "#64748b";
      g.beginPath();
      g.arc(p.x, p.y, 2.5 * dpr, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = "rgba(214,228,255,0.68)";
      g.fillText(p.label, p.ax, p.ay);
    }

    // 5. Orbiting Recalled Entity Constellation & Curved Filaments
    const nodePos = [];
    for (let i = 0; i < this.nodes.length; i++) {
      const nd = this.nodes[i];
      nd.angle += dt * nd.speed * (0.4 + activity);
      nd.pulse = Math.max(0.25, nd.pulse - dt * 0.35);
      const rad = R * (nd.radiusNorm + 0.28);
      const nx = cx + Math.cos(nd.angle) * rad * 1.24;
      const ny = cy + Math.sin(nd.angle) * rad * 0.78;
      nodePos.push({ nd, nx, ny });
    }

    // Filaments connecting center & neighboring entities
    for (let i = 0; i < nodePos.length; i++) {
      const a = nodePos[i];
      const b = nodePos[(i + 1) % nodePos.length];
      g.beginPath();
      g.moveTo(cx, cy);
      g.quadraticCurveTo((cx + a.nx) * 0.5, (cy + a.ny) * 0.5 - 12 * dpr, a.nx, a.ny);
      g.strokeStyle = rgba(a.nd.color, this.enabled ? 0.22 + a.nd.pulse * 0.25 : 0.06);
      g.lineWidth = 1.0 * dpr;
      g.stroke();

      if (b && nodePos.length > 2) {
        g.beginPath();
        g.moveTo(a.nx, a.ny);
        g.lineTo(b.nx, b.ny);
        g.strokeStyle = rgba(cAccent, this.enabled ? 0.14 : 0.04);
        g.lineWidth = 0.8 * dpr;
        g.stroke();
      }
    }

    // Star nodes + entity tags
    g.font = `600 ${Math.round(9.5 * dpr)}px ui-monospace, Consolas, monospace`;
    for (const { nd, nx, ny } of nodePos) {
      const halo = g.createRadialGradient(nx, ny, 0, nx, ny, (nd.size * 3.8 + nd.pulse * 8) * dpr);
      halo.addColorStop(0, rgba(nd.color, this.enabled ? 0.85 : 0.25));
      halo.addColorStop(1, rgba(nd.color, 0));
      g.fillStyle = halo;
      g.beginPath();
      g.arc(nx, ny, (nd.size * 3.8 + nd.pulse * 8) * dpr, 0, Math.PI * 2);
      g.fill();

      g.fillStyle = "#f8fafc";
      g.beginPath();
      g.arc(nx, ny, nd.size * 0.65 * dpr, 0, Math.PI * 2);
      g.fill();

      g.fillStyle = "rgba(232,242,255,0.88)";
      g.fillText(nd.label.slice(0, 14), nx, ny - (nd.size + 7) * dpr);
    }

    // 6. Core Singularity Nucleus + Shockwaves
    const coreR = (8 + Math.sin(this.t * 3.2) * 2 + (this.strength / 100) * 5) * dpr;
    const coreGrad = g.createRadialGradient(cx, cy, 0, cx, cy, coreR * 2.6);
    coreGrad.addColorStop(0, this.enabled ? "#ffffff" : "#94a3b8");
    coreGrad.addColorStop(0.35, rgba(cPrimary, this.enabled ? 0.85 : 0.28));
    coreGrad.addColorStop(1, rgba(cPrimary, 0));
    g.fillStyle = coreGrad;
    g.beginPath();
    g.arc(cx, cy, coreR * 2.6, 0, Math.PI * 2);
    g.fill();

    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const sw = this.shockwaves[i];
      sw.r += dt * 1.05;
      sw.alpha -= dt * 0.72;
      if (sw.alpha <= 0) {
        this.shockwaves.splice(i, 1);
        continue;
      }
      g.beginPath();
      g.arc(cx, cy, R * 1.35 * sw.r, 0, Math.PI * 2);
      g.strokeStyle = rgba(sw.color, Math.max(0, sw.alpha));
      g.lineWidth = 2.0 * dpr;
      g.stroke();
    }

    // Corner HUD telemetry overlay
    g.textAlign = "left";
    g.font = `600 ${Math.round(9.5 * dpr)}px ui-monospace, Consolas, monospace`;
    g.fillStyle = "rgba(186,214,255,0.75)";
    g.fillText(`OCEAN // ${this.character.toUpperCase()}`, 12 * dpr, 16 * dpr);
    g.textAlign = "right";
    g.fillStyle = this.enabled ? rgba(cPrimary, 0.92) : "rgba(148,163,184,0.65)";
    g.fillText(this.enabled ? `RESONANCE ${this.strength}%` : "STANDBY", w - 12 * dpr, 16 * dpr);
  }
}

// ---------------------------------------------------------------------------
// Dual-Mode Host Bridge (MCP Apps SEP-1865 SDK + Standalone Companion HTTP)
// ---------------------------------------------------------------------------
async function createBridge(onSnapshot) {
  const inIframe = window.parent && window.parent !== window;
  if (inIframe) {
    const app = new App({ name: "VisualOcean", version: __VISUALOCEAN_VERSION__ }, {});
    app.ontoolresult = (result) => {
      const sc = result && result.structuredContent;
      if (sc && sc.settings) onSnapshot(sc);
    };
    app.onhostcontextchanged = (ctx) => {
      if (ctx?.theme) applyDocumentTheme(ctx.theme);
      if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
    };
    try {
      await app.connect();
      const hc = app.getHostContext();
      if (hc?.theme) applyDocumentTheme(hc.theme);
      if (hc?.styles?.variables) applyHostStyleVariables(hc.styles.variables);
      return {
        mode: "mcp-app",
        async control(args) {
          const res = await app.callServerTool({ name: "vo_v6_app_control", arguments: args });
          if (res?.isError) throw new Error(res.content?.[0]?.text || "VisualOcean call failed");
          if (res?.structuredContent) return res.structuredContent;
          const txt = (res?.content || []).find((c) => c.type === "text")?.text;
          return txt ? JSON.parse(txt) : null;
        },
      };
    } catch (err) {
      console.warn("[VisualOcean] MCP App connect fallback:", err);
    }
  }

  // Standalone browser / Pi / Codex CLI companion HTTP fallback
  const sessionToken =
    document.querySelector('meta[name="vo-session-token"]')?.getAttribute("content") || "";
  return {
    mode: "http",
    async control(args) {
      const headers = { "Content-Type": "application/json" };
      if (sessionToken) headers["X-VisualOcean-Token"] = sessionToken;
      const resp = await fetch("/api/control", {
        method: "POST",
        headers,
        body: JSON.stringify(args || {}),
      });
      const data = await resp.json();
      if (!resp.ok || data.ok === false) throw new Error(data.error || `HTTP ${resp.status}`);
      return data;
    },
  };
}

// ---------------------------------------------------------------------------
// UI Controller Wiring
// ---------------------------------------------------------------------------
async function boot() {
  const canvas = document.getElementById("vo-canvas");
  const astrolabe = new ThinkingAstrolabe(canvas);

  const elStatusDot = document.getElementById("vo-status-dot");
  const elStatusText = document.getElementById("vo-status-text");
  const btnPower = document.getElementById("vo-power-btn");
  const btnWarm = document.getElementById("vo-warm-btn");
  const selChar = document.getElementById("vo-char-select");
  const elCharMeta = document.getElementById("vo-char-meta");
  const elSwatches = document.getElementById("vo-swatches");
  const slider = document.getElementById("vo-rheostat");
  const elStrengthVal = document.getElementById("vo-strength-val");
  const elStrengthBand = document.getElementById("vo-strength-band");
  const elHdrBadge = document.getElementById("vo-hdr-badge");
  const elHdrDesc = document.getElementById("vo-hdr-desc");
  const hdrBtns = Array.from(document.querySelectorAll("[data-hdr]"));
  const elModeBadge = document.getElementById("vo-mode-badge");
  const elModeDesc = document.getElementById("vo-mode-desc");
  const modeBtns = Array.from(document.querySelectorAll("[data-cmode]"));
  const inpPulse = document.getElementById("vo-pulse-input");
  const btnPulse = document.getElementById("vo-pulse-btn");
  const elFeed = document.getElementById("vo-feed");
  const elToast = document.getElementById("vo-toast");

  let latestSnap = null;
  let pulsePending = false;
  let rheostatTimer = null;
  let bridge = null;

  function showToast(msg, isErr = false) {
    elToast.textContent = msg;
    elToast.style.color = isErr ? "#fca5a5" : "#7dd3fc";
  }

  function renderSnapshot(snap) {
    if (!snap || !snap.settings) return;
    latestSnap = snap;
    astrolabe.ingestSnapshot(snap);

    const st = snap.settings;
    const on = Boolean(st.enabled);
    const strength = Number(st.interference_strength ?? 60);

    elStatusDot.className = "dot " + (on ? "on" : "off");
    elStatusText.textContent = on ? `ONLINE · CPU (${snap.warmed_characters?.length || 0} 已预热)` : "STANDBY · 已休眠";
    btnPower.textContent = on ? "停止服务" : "启动服务";
    btnPower.className = "btn " + (on ? "btn-danger" : "btn-primary");

    // Populate character dropdown
    const chars = snap.characters || [];
    selChar.disabled = chars.length === 0;
    btnWarm.disabled = chars.length === 0;
    btnPulse.disabled = chars.length === 0 || pulsePending;
    const characterLabels = chars.map((c) => `${c.character}  (${c.bundle_mb} MiB${c.warmed ? " · 热" : ""})`);
    if (selChar.options.length !== chars.length ||
        chars.some((c, i) => selChar.options[i].textContent !== characterLabels[i])) {
      selChar.replaceChildren(...chars.map((c, i) => new Option(characterLabels[i], c.character)));
    }
    if (st.active_character && selChar.value !== st.active_character) {
      selChar.value = st.active_character;
    }

    const activeInfo = chars.find((c) => c.character === st.active_character);
    elCharMeta.textContent = activeInfo
      ? (activeInfo.has_v64_seven_eye
          ? `V6.4 七眼密封包 · ${activeInfo.bundle_mb} MiB · ${(activeInfo.v64_total_nodes ?? 0).toLocaleString()} 七眼节点 · ${(activeInfo.v64_spatial_pairs ?? 0).toLocaleString()} 空间对`
          : `零原图密封包 · ${activeInfo.bundle_mb} MiB · ${activeInfo.num_entities ?? "—"} 实体原型 · ${activeInfo.num_spatial_pairs ?? "—"} 空间关系`)
      : "未找到角色包。请将可信角色包放入 characters_v6/。";

    // Swatches
    elSwatches.replaceChildren();
    for (const hex of astrolabe.palette.slice(0, 5)) {
      const chip = document.createElement("span");
      chip.className = "swatch";
      chip.style.background = hex;
      chip.title = hex;
      elSwatches.appendChild(chip);
    }

    // Rheostat UI
    if (document.activeElement !== slider) {
      slider.value = String(strength);
    }
    slider.style.setProperty("--pct", `${strength}%`);
    const bi = bandInfo(strength, on);
    elStrengthVal.textContent = `${strength}%`;
    elStrengthVal.style.color = bi.color;
    elStrengthBand.textContent = bi.text;

    // V6.4 Creator Mode 7-way selector UI
    const cMode = ["off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy", "auto"].includes(st.creator_mode) ? st.creator_mode : "auto";
    modeBtns.forEach((b) => {
      const m = b.getAttribute("data-cmode");
      const base = b.classList.contains("span-all") ? "hdr-btn span-all" : "hdr-btn";
      b.className = base + (m === cMode ? ` active-${m}` : "");
    });
    if (elModeBadge && elModeDesc) {
      if (cMode === "off") {
        elModeBadge.className = "hdr-badge";
        elModeBadge.textContent = "OFF · 关闭对照";
        elModeDesc.textContent = "静默跳过记忆调用，作为无插件纯模型基线对照。";
      } else if (cMode === "standard") {
        elModeBadge.className = "hdr-badge live";
        elModeBadge.textContent = "STANDARD · 观众下限";
        elModeDesc.textContent = "六步单遍前向推理 + 缓冲冻结（不做审视修订），用于与 Pro 严格对照。";
      } else if (cMode === "pro") {
        elModeBadge.className = "hdr-badge live";
        elModeBadge.textContent = "PRO · 创作者审视";
        elModeDesc.textContent = "六步流程 + 适用范围自审修订 + 强制终审冻结（保持零审美偏向）。";
      } else if (cMode === "promax") {
        elModeBadge.className = "hdr-badge live";
        elModeBadge.textContent = "PROMAX · 深度记忆 (推荐100%)";
        elModeDesc.textContent = "在 Pro 基础上深度挖出七眼骨架层级、自发游戏画面 HUD 召回与纯物理视觉复杂度审计（推荐默认强度 100%）。";
      } else if (cMode === "promaaaaaax") {
        elModeBadge.className = "hdr-badge live";
        elModeBadge.textContent = "PROMAAAAAAX · 微距频谱 (推荐100%)";
        elModeDesc.textContent = "在 ProMAX 基础上叠加「局部注意力微距回忆」与「低/中/高三频段空间频率谱」，弹性记忆门禁（默认强度 100%）。";
      } else if (cMode === "promaaaaaaaaaax_no_mercy") {
        elModeBadge.className = "hdr-badge live";
        elModeBadge.textContent = "NO MERCY · 硬规则死磕 (100%)";
        elModeDesc.textContent = "用户主动授权硬规则：取消温和建议措辞与提前收敛放行，全局三频段 + 全部 3 个去天空微距窗口 + 局部七眼 + OKLab≥90% + ≥2套程序化纹理全过才放行（最多6轮）。";
      } else {
        elModeBadge.className = "hdr-badge";
        elModeBadge.textContent = "AUTO · 自动";
        elModeDesc.textContent = "V6.4 角色包自动走 Pro 六步冻结；V6.2 轻量包走原生快速通道。";
      }
    }

    // HDR Dynamic Range 3-way selector UI
    const hdrMode = ["auto", "on", "off"].includes(st.hdr_mode) ? st.hdr_mode : "auto";
    hdrBtns.forEach((b) => {
      const m = b.getAttribute("data-hdr");
      b.className = "hdr-btn" + (m === hdrMode ? ` active-${m}` : "");
    });
    const lastConceive = (snap.recent_events || []).slice().reverse().find((e) => e.kind === "conceive");
    if (hdrMode === "on") {
      elHdrBadge.className = "hdr-badge live";
      elHdrBadge.textContent = "HDR ON · 强制高光比";
      elHdrDesc.textContent = "已强制开启高动态光比：解锁深暗影底噪（ambient 下探至 0.06）与强局部主光。";
    } else if (hdrMode === "off") {
      elHdrBadge.className = "hdr-badge";
      elHdrBadge.textContent = "HDR OFF · 标准 SDR";
      elHdrDesc.textContent = "已关闭 HDR 增强，使用柔和均衡的标准动态范围布光。";
    } else if (lastConceive && lastConceive.hdr_active) {
      elHdrBadge.className = "hdr-badge live";
      elHdrBadge.textContent = `AUTO · 已激活 HDR (${lastConceive.hdr_ratio || "8.0"}:1)`;
      elHdrDesc.textContent = `上次唤起自动识别高反差场景（${lastConceive.hdr_reason || "auto_hdr"}），已解锁高动态光比。`;
    } else {
      elHdrBadge.className = "hdr-badge";
      elHdrBadge.textContent = "AUTO · 自动识别";
      elHdrDesc.textContent = "自动识别夜景、篝火、逆光与高反差场景，按需解锁深暗影与高光比。";
    }

    // Live telemetry feed
    const evs = (snap.recent_events || []).slice(-6).reverse();
    // Event summaries may contain a user prompt. Render them only as text.
    function eventText(className, value) {
      const el = document.createElement("span");
      el.className = className;
      el.textContent = value;
      return el;
    }
    elFeed.replaceChildren(...evs.map((e) => {
      const row = document.createElement("div");
      row.className = "ev-row";
      row.append(
        eventText("ev-time", new Date((e.ts || 0) * 1000).toTimeString().slice(0, 8)),
        eventText("ev-tag", e.kind || "event"),
        eventText("ev-msg", e.summary || "")
      );
      return row;
    }));
    if (!evs.length) elFeed.append(eventText("ev-empty", "等待首次记忆唤起… 安装角色包后可点击「测试脉冲」。"));
  }

  bridge = await createBridge(renderSnapshot);

  async function sendControl(args, toastOk) {
    try {
      const res = await bridge.control(args);
      if (res) renderSnapshot(res);
      if (toastOk) showToast(toastOk);
      return res;
    } catch (err) {
      showToast(`操作失败: ${err?.message || err}`, true);
      return null;
    }
  }

  btnPower.addEventListener("click", () => {
    const nextOn = !(latestSnap?.settings?.enabled ?? true);
    showToast(nextOn ? `正在启动 V${__VISUALOCEAN_VERSION__} 纯 CPU 服务...` : "正在切入休眠待机...");
    sendControl({ action: "set_service", enabled: nextOn, warm: nextOn && Boolean(latestSnap?.characters?.length) }, nextOn ? "忆海服务已就绪" : "服务已休眠");
  });

  btnWarm.addEventListener("click", () => {
    showToast("正在预热当前角色包与视觉特征引擎...");
    sendControl({ action: "set_service", enabled: true, warm: true }, "角色包与 CPU 引擎已预热");
  });

  selChar.addEventListener("change", () => {
    const ch = selChar.value;
    astrolabe.triggerShockwave("#a78bfa");
    showToast(`正在切换至 ${ch}...`);
    sendControl({ action: "set_character", character: ch, warm: true }, `已切换至 ${ch}`);
  });

  slider.addEventListener("input", () => {
    const val = Number(slider.value);
    slider.style.setProperty("--pct", `${val}%`);
    astrolabe.strength = val;
    const bi = bandInfo(val, latestSnap?.settings?.enabled ?? true);
    elStrengthVal.textContent = `${val}%`;
    elStrengthVal.style.color = bi.color;
    elStrengthBand.textContent = bi.text;
    clearTimeout(rheostatTimer);
    rheostatTimer = setTimeout(() => {
      sendControl({ action: "set_strength", strength: val }, `干涉强度已保存为 ${val}%`);
    }, 180);
  });

  document.querySelectorAll("[data-notch]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = Number(btn.getAttribute("data-notch"));
      slider.value = String(val);
      slider.dispatchEvent(new Event("input"));
    });
  });

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-cmode") || "auto";
      const label = mode === "off" ? "OFF 关闭对照" : mode === "standard" ? "STANDARD 标准版" : mode === "pro" ? "PRO 创作者版" : mode === "promax" ? "PROMAX 深度记忆版（默认100%）" : mode === "promaaaaaax" ? "PROMAAAAAAX 微距频谱版（默认100%）" : mode === "promaaaaaaaaaax_no_mercy" ? "PRO MAAAAAAAAAAX No Mercy 硬规则版（100%）" : "AUTO 自动";
      astrolabe.triggerShockwave(mode === "promaaaaaaaaaax_no_mercy" ? "#ef4444" : mode === "promaaaaaax" ? "#f43f5e" : mode === "promax" ? "#ec4899" : mode === "pro" ? "#f59e0b" : mode === "standard" ? "#818cf8" : "#38bdf8");
      const ctrlArgs = { action: "set_creator_mode", creator_mode: mode };
      if (mode === "promax" || mode === "promaaaaaax" || mode === "promaaaaaaaaaax_no_mercy") {
        ctrlArgs.strength = 100;
        slider.value = "100";
        slider.style.setProperty("--pct", "100%");
      }
      sendControl(ctrlArgs, `创作模式已切至：${label}`);
    });
  });

  hdrBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-hdr") || "auto";
      const label = mode === "on" ? "强制开启 HDR" : mode === "off" ? "关闭 HDR (SDR)" : "自动识别 HDR";
      astrolabe.triggerShockwave(mode === "on" ? "#f59e0b" : "#38bdf8");
      sendControl({ action: "set_hdr_mode", hdr_mode: mode }, `高动态光比已切至：${label}`);
    });
  });

  async function runPulse(q) {
    const query = (q || inpPulse.value || "").trim() || "Rainy-night Japanese corner convenience store with glowing signage";
    if (pulsePending || !latestSnap?.characters?.length) return;
    pulsePending = true;
    btnPulse.disabled = true;
    showToast("星仪正在检索角色记忆海...");
    astrolabe.triggerShockwave("#38bdf8");
    await sendControl({ action: "test_pulse", prompt: query }, "记忆唤起完成 · 星仪已同步最新实体与色板");
    pulsePending = false;
    btnPulse.disabled = !latestSnap?.characters?.length;
  }

  btnPulse.addEventListener("click", () => runPulse());
  inpPulse.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runPulse();
  });
  document.querySelectorAll("[data-quick]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.getAttribute("data-quick");
      inpPulse.value = q;
      runPulse(q);
    });
  });

  // Initial load + lightweight live sync so external LLM tool calls animate the graph in real time!
  await sendControl({ action: "get_state" });
  setInterval(() => {
    if (!document.hidden && bridge) {
      bridge.control({ action: "get_state" }).then((r) => r && renderSnapshot(r)).catch(() => {});
    }
  }, 2800);
}

boot();
