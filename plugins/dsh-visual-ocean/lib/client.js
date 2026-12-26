/**
 * DeepSeek Harness Web Client Bundle for 忆海 VisualOcean V6.4.0 (`dsh-visual-ocean` v6.4.0).
 *
 * Mounts cleanly into:
 *  - Left Sidebar Navigation ("忆海") + Main Workspace
 *  - Single Deduplicated Right Sidebar Tab ("忆海")
 *  - Conversation Header Live Status Pill ("忆海 · 自动选择 · 60%")
 *  - Settings Section ("忆海")
 *
 * Includes the brand-new Sci-Fi + Artistic Thinking Astrolabe Canvas, One-Click CPU Service
 * Start/Stop/Prewarm, Character Pack Dropdown, and 0–100% Illuminated Interference Rheostat.
 */
window.__ModuleLoader__.load({
  id: "dsh-visual-ocean",
  dependencies: ["react"],
  factory(require) {
    const React = require("react");
    const { createElement: h, useState, useEffect, useCallback, useRef } = React;
    const exports = {};
    const module = { exports };

    const MAIN_PANEL_ID = "visual-ocean";
    const TAB_ID = "dsh-visual-ocean/panel";
    const BETTER_SIDEBAR_TAB_ID = "dsh-visual-ocean:ocean";
    const HEADER_PILL_ID = "dsh-visual-ocean:header";
    const APP_TITLE = "忆海";
    const BODY_SLOT = "sidebar.right.pane.tab";
    const TITLE_SLOT = "sidebar.right.pane.tab.title";

    const EYES = ["构图", "色彩", "材质", "空间", "语义", "主体", "熵律"];
    const DEFAULT_PALETTE = ["#0b1324", "#1d3557", "#38bdf8", "#a78bfa", "#f5c27a"];

    function apiUrl(sub) {
      return `/visual-ocean/api/${sub}`;
    }

    async function apiJson(route, options = {}) {
      const resp = await fetch(apiUrl(route), {
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
        ...options,
      });
      const text = await resp.text();
      let data = {};
      try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      return data;
    }

    function hexToRgb(hex) {
      const s = String(hex || "#38bdf8").replace("#", "").trim();
      const full = s.length === 3 ? s.split("").map((c) => c + c).join("") : s.padEnd(6, "0").slice(0, 6);
      const n = parseInt(full, 16);
      if (Number.isNaN(n)) return [56, 189, 248];
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    function rgba(hex, a) {
      const [r, g, b] = hexToRgb(hex);
      return `rgba(${r},${g},${b},${a})`;
    }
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
    function bandMeta(strength, enabled) {
      if (!enabled) return { text: "休眠待机 · 不干涉", color: "#64748b" };
      if (strength <= 0) return { text: "0% 静默观察 · 纯模型自由发挥", color: "#94a3b8" };
      if (strength <= 35) return { text: `${strength}% 轻度缓冲 · 柔和灵感提示`, color: "#38bdf8" };
      if (strength <= 70) return { text: `${strength}% 记忆共振 · 平衡角色美学`, color: "#818cf8" };
      return { text: `${strength}% 深度沉浸 · 强风格参考（不锁死）`, color: "#f59e0b" };
    }

    function YihaiIcon({ size = 16, className } = {}) {
      return h(
        "svg",
        {
          width: size,
          height: size,
          className,
          viewBox: "0 0 24 24",
          fill: "none",
          stroke: "currentColor",
          strokeWidth: 1.8,
          strokeLinecap: "round",
          strokeLinejoin: "round",
        },
        h("circle", { cx: 12, cy: 12, r: 9, opacity: 0.45 }),
        h("circle", { cx: 12, cy: 12, r: 4.5, strokeDasharray: "2.4 2.4", opacity: 0.7 }),
        h("path", { d: "M3.5 13.6c2.2-1.8 4.4-1.8 6.6 0s4.4 1.8 6.6 0c1.4-1.1 2.7-1.5 3.8-1.1" }),
        h("circle", { cx: 12, cy: 8.8, r: 2.1, fill: "currentColor", stroke: "none" })
      );
    }

    class SafeBoundary extends React.Component {
      constructor(props) { super(props); this.state = { error: null }; }
      static getDerivedStateFromError(error) { return { error }; }
      render() {
        if (this.state.error) {
          return h("div", { style: { padding: "12px", color: "#fca5a5", fontSize: "12px" } }, "忆海界面异常: " + String(this.state.error?.message || this.state.error));
        }
        return this.props.children;
      }
    }

    // Sci-Fi + Artistic Thinking Astrolabe Canvas Component
    function ThinkingAstrolabeCanvas({ snap, localStrength }) {
      const ref = useRef(null);
      const stateRef = useRef({
        t: 0,
        lastNow: performance.now(),
        lastEvTs: 0,
        enabled: true,
        strength: 60,
        character: "自动选择",
        palette: [...DEFAULT_PALETTE],
        eyeVals: [0.72, 0.78, 0.68, 0.74, 0.82, 0.7, 0.65],
        targetEyeVals: [0.72, 0.78, 0.68, 0.74, 0.82, 0.7, 0.65],
        shockwaves: [],
        nodes: ["building", "signboard", "light", "material", "space", "horizon"].map((label, i) => ({
          label,
          color: DEFAULT_PALETTE[2 + (i % 3)],
          angle: (i / 6) * Math.PI * 2,
          radiusNorm: 0.62 + (i % 2) * 0.16,
          speed: (i % 2 === 0 ? 1 : -1) * (0.14 + (i % 3) * 0.05),
          size: 3.2 + (i % 3) * 1.1,
          pulse: 0.4,
        })),
        stars: Array.from({ length: 42 }, (_, i) => ({
          x: ((i * 73) % 100) / 100,
          y: ((i * 41 + 17) % 100) / 100,
          r: 0.6 + (i % 3) * 0.5,
          ph: i * 0.9,
        })),
      });

      useEffect(() => {
        const s = stateRef.current;
        if (!snap?.settings) return;
        s.enabled = Boolean(snap.settings.enabled && snap.processRunning !== false);
        s.strength = localStrength !== null ? localStrength : Number(snap.settings.interference_strength ?? 60);
        s.character = String(snap.settings.active_character || "自动选择");
        const evs = Array.isArray(snap.recent_events) ? snap.recent_events : [];
        for (let i = evs.length - 1; i >= 0; i--) {
          if (Array.isArray(evs[i].palette) && evs[i].palette.length >= 3) {
            s.palette = [...evs[i].palette, ...DEFAULT_PALETTE].slice(0, 5);
            break;
          }
        }
        const latest = evs.length ? evs[evs.length - 1] : null;
        if (latest && Number(latest.ts || 0) > s.lastEvTs) {
          s.lastEvTs = Number(latest.ts || Date.now() / 1000);
          s.shockwaves.push({ r: 0.08, alpha: 0.95, color: s.palette[2] || "#38bdf8" });
          if (s.shockwaves.length > 5) s.shockwaves.shift();
          if (Array.isArray(latest.nodes) && latest.nodes.length) {
            const picked = latest.nodes.slice(0, 7);
            s.nodes = picked.map((n, idx) => ({
              label: String(n.label || "entity"),
              color: liftGlow(n.color || s.palette[2 + (idx % 3)] || "#38bdf8", DEFAULT_PALETTE[2 + (idx % 3)]),
              angle: (idx / Math.max(1, picked.length)) * Math.PI * 2 + 0.25,
              radiusNorm: 0.92 + (idx % 2) * 0.13,
              speed: 0.11,
              size: 3.5 + Math.min(2.8, Number(n.sim || 0.35) * 5),
              pulse: 1.0,
            }));
          }
          if (latest.eye_gaps) {
            const eg = latest.eye_gaps;
            s.targetEyeVals = [
              Math.max(0.25, 1 - Number(eg.comp || 0.5) * 0.5),
              Math.max(0.25, 1 - Number(eg.color || 0.5) * 0.5),
              Math.max(0.25, 1 - Number(eg.material || 0.5) * 0.5),
              Math.max(0.25, 1 - Number(eg.space || 0.5) * 0.5),
              0.84,
              0.78,
              Math.max(0.25, 1 - Number(eg.entropy || 0.5) * 0.5),
            ];
          }
        }
      }, [snap, localStrength]);

      useEffect(() => {
        let raf = 0;
        const draw = (now) => {
          raf = requestAnimationFrame(draw);
          const canvas = ref.current;
          if (!canvas) return;
          const g = canvas.getContext("2d");
          const s = stateRef.current;
          const dt = Math.min(0.05, Math.max(0.004, (now - s.lastNow) / 1000));
          s.lastNow = now;
          const activity = s.enabled ? 0.22 + (s.strength / 100) * 0.95 : 0.08;
          s.t += dt * (0.65 + activity * 1.15);

          const rect = canvas.getBoundingClientRect();
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const w = Math.max(240, Math.round(rect.width * dpr));
          const h2 = Math.max(190, Math.round(rect.height * dpr));
          if (canvas.width !== w || canvas.height !== h2) { canvas.width = w; canvas.height = h2; }

          const cx = w * 0.5, cy = h2 * 0.49, R = Math.min(w, h2) * 0.38;
          const cP = liftGlow(s.palette[2] || "#38bdf8", "#38bdf8", 162), cA = liftGlow(s.palette[3] || "#a78bfa", "#a78bfa", 156), cW = liftGlow(s.palette[4] || "#f5c27a", "#f5c27a", 168), cD = s.palette[0] || "#070c18";

          const bg = g.createRadialGradient(cx, cy, R * 0.06, cx, cy, Math.max(w, h2) * 0.72);
          bg.addColorStop(0, s.enabled ? rgba(cP, 0.16 + activity * 0.08) : "rgba(30,41,59,0.16)");
          bg.addColorStop(0.45, rgba(cD, 0.92));
          bg.addColorStop(1, "#040711");
          g.fillStyle = bg;
          g.fillRect(0, 0, w, h2);

          for (const st of s.stars) {
            const tw = 0.22 + 0.55 * (0.5 + 0.5 * Math.sin(s.t * 1.4 + st.ph));
            g.fillStyle = `rgba(210,232,255,${tw * (s.enabled ? 0.65 : 0.22)})`;
            g.beginPath(); g.arc(st.x * w, st.y * h2, st.r * dpr, 0, Math.PI * 2); g.fill();
          }

          const waveAmp = (4 + (s.strength / 100) * 18) * dpr * (s.enabled ? 1 : 0.25);
          for (let layer = 0; layer < 4; layer++) {
            g.beginPath();
            const baseY = h2 * (0.64 + layer * 0.085);
            const col = layer % 2 === 0 ? cP : cA;
            for (let x = 0; x <= w; x += Math.max(8, Math.floor(w / 40))) {
              const u = x / w;
              const y = baseY + Math.sin(u * Math.PI * (2.6 + layer * 0.55) + s.t * (0.9 + layer * 0.22)) * waveAmp * (1 - layer * 0.16)
                + Math.cos(u * Math.PI * 5.2 - s.t * 0.65 + layer) * waveAmp * 0.32;
              if (x === 0) g.moveTo(x, y); else g.lineTo(x, y);
            }
            g.strokeStyle = rgba(col, s.enabled ? 0.24 - layer * 0.04 : 0.08);
            g.lineWidth = (1.5 - layer * 0.2) * dpr;
            g.stroke();
          }

          [1.02, 0.78, 0.52].forEach((mul, idx) => {
            g.save(); g.translate(cx, cy);
            g.rotate(s.t * (idx % 2 === 0 ? 0.12 : -0.18) * (idx + 1) * 0.5);
            g.beginPath(); g.arc(0, 0, R * mul, 0, Math.PI * 2);
            g.strokeStyle = s.enabled ? [rgba(cP, 0.34), rgba(cA, 0.26), rgba(cW, 0.22)][idx] : "rgba(148,163,184,0.16)";
            g.lineWidth = (idx === 0 ? 1.15 : 0.9) * dpr;
            if (idx === 1) g.setLineDash([5 * dpr, 7 * dpr]);
            g.stroke(); g.setLineDash([]);
            if (idx === 0) {
              for (let k = 0; k < 36; k++) {
                const a = (k / 36) * Math.PI * 2, maj = k % 3 === 0;
                g.beginPath();
                g.moveTo(Math.cos(a) * R * (maj ? 0.95 : 0.985), Math.sin(a) * R * (maj ? 0.95 : 0.985));
                g.lineTo(Math.cos(a) * R * (maj ? 1.08 : 1.045), Math.sin(a) * R * (maj ? 1.08 : 1.045));
                g.strokeStyle = rgba(maj ? cW : cP, s.enabled ? (maj ? 0.55 : 0.25) : 0.12);
                g.lineWidth = (maj ? 1.3 : 0.8) * dpr;
                g.stroke();
              }
            }
            g.restore();
          });

          const pts = [];
          for (let i = 0; i < 7; i++) {
            s.eyeVals[i] += (s.targetEyeVals[i] - s.eyeVals[i]) * Math.min(1, dt * 3.5);
            const val = Math.max(0.2, Math.min(0.96, s.eyeVals[i] * (0.55 + activity * 0.45) + Math.sin(s.t * 1.8 + i * 0.95) * (0.04 + activity * 0.04)));
            const ang = -Math.PI / 2 + (i / 7) * Math.PI * 2 + Math.sin(s.t * 0.35) * 0.05;
            pts.push({ x: cx + Math.cos(ang) * R * 0.72 * val, y: cy + Math.sin(ang) * R * 0.72 * val, ax: cx + Math.cos(ang) * R * 0.86, ay: cy + Math.sin(ang) * R * 0.86, label: EYES[i] });
          }
          g.beginPath();
          pts.forEach((p, i) => (i === 0 ? g.moveTo(p.x, p.y) : g.lineTo(p.x, p.y)));
          g.closePath();
          const pg = g.createRadialGradient(cx, cy, R * 0.05, cx, cy, R * 0.76);
          pg.addColorStop(0, rgba(cW, s.enabled ? 0.34 : 0.08));
          pg.addColorStop(0.55, rgba(cP, s.enabled ? 0.24 : 0.06));
          pg.addColorStop(1, rgba(cA, s.enabled ? 0.14 : 0.04));
          g.fillStyle = pg; g.fill();
          g.strokeStyle = s.enabled ? rgba(cP, 0.82) : "rgba(148,163,184,0.32)";
          g.lineWidth = 1.5 * dpr; g.stroke();

          g.font = `${Math.round(9.5 * dpr)}px system-ui, sans-serif`;
          g.textAlign = "center"; g.textBaseline = "middle";
          for (const p of pts) {
            g.fillStyle = s.enabled ? cW : "#64748b";
            g.beginPath(); g.arc(p.x, p.y, 2.5 * dpr, 0, Math.PI * 2); g.fill();
            g.fillStyle = "rgba(214,228,255,0.68)"; g.fillText(p.label, p.ax, p.ay);
          }

          const npos = s.nodes.map((nd) => {
            nd.angle += dt * nd.speed * (0.4 + activity);
            nd.pulse = Math.max(0.25, nd.pulse - dt * 0.35);
            const rad = R * (nd.radiusNorm + 0.28);
            return { nd, nx: cx + Math.cos(nd.angle) * rad * 1.24, ny: cy + Math.sin(nd.angle) * rad * 0.78 };
          });
          g.font = `600 ${Math.round(9.5 * dpr)}px ui-monospace, Consolas, monospace`;
          for (let i = 0; i < npos.length; i++) {
            const { nd, nx, ny } = npos[i];
            g.beginPath(); g.moveTo(cx, cy); g.quadraticCurveTo((cx + nx) * 0.5, (cy + ny) * 0.5 - 12 * dpr, nx, ny);
            g.strokeStyle = rgba(nd.color, s.enabled ? 0.22 + nd.pulse * 0.25 : 0.06);
            g.lineWidth = 1.0 * dpr; g.stroke();
            const halo = g.createRadialGradient(nx, ny, 0, nx, ny, (nd.size * 3.8 + nd.pulse * 8) * dpr);
            halo.addColorStop(0, rgba(nd.color, s.enabled ? 0.85 : 0.25)); halo.addColorStop(1, rgba(nd.color, 0));
            g.fillStyle = halo; g.beginPath(); g.arc(nx, ny, (nd.size * 3.8 + nd.pulse * 8) * dpr, 0, Math.PI * 2); g.fill();
            g.fillStyle = "#f8fafc"; g.beginPath(); g.arc(nx, ny, nd.size * 0.65 * dpr, 0, Math.PI * 2); g.fill();
            g.fillStyle = "rgba(232,242,255,0.88)"; g.fillText(nd.label.slice(0, 14), nx, ny - (nd.size + 7) * dpr);
          }

          const coreR = (8 + Math.sin(s.t * 3.2) * 2 + (s.strength / 100) * 5) * dpr;
          const cg = g.createRadialGradient(cx, cy, 0, cx, cy, coreR * 2.6);
          cg.addColorStop(0, s.enabled ? "#ffffff" : "#94a3b8");
          cg.addColorStop(0.35, rgba(cP, s.enabled ? 0.85 : 0.28));
          cg.addColorStop(1, rgba(cP, 0));
          g.fillStyle = cg; g.beginPath(); g.arc(cx, cy, coreR * 2.6, 0, Math.PI * 2); g.fill();

          for (let i = s.shockwaves.length - 1; i >= 0; i--) {
            const sw = s.shockwaves[i]; sw.r += dt * 1.05; sw.alpha -= dt * 0.72;
            if (sw.alpha <= 0) { s.shockwaves.splice(i, 1); continue; }
            g.beginPath(); g.arc(cx, cy, R * 1.35 * sw.r, 0, Math.PI * 2);
            g.strokeStyle = rgba(sw.color, Math.max(0, sw.alpha)); g.lineWidth = 2 * dpr; g.stroke();
          }

          g.textAlign = "left"; g.font = `600 ${Math.round(9.5 * dpr)}px ui-monospace, Consolas, monospace`;
          g.fillStyle = "rgba(186,214,255,0.75)"; g.fillText(`OCEAN // ${s.character.toUpperCase()}`, 12 * dpr, 16 * dpr);
          g.textAlign = "right"; g.fillStyle = s.enabled ? rgba(cP, 0.92) : "rgba(148,163,184,0.65)";
          g.fillText(s.enabled ? `RESONANCE ${s.strength}%` : "STANDBY", w - 12 * dpr, 16 * dpr);
        };
        raf = requestAnimationFrame(draw);
        return () => cancelAnimationFrame(raf);
      }, []);

      return h(
        "div",
        {
          style: {
            borderRadius: "12px",
            overflow: "hidden",
            border: "1px solid rgba(56,189,248,0.28)",
            background: "#040711",
            boxShadow: "0 8px 24px rgba(0,0,0,0.42)",
          },
        },
        h("canvas", { ref, style: { display: "block", width: "100%", height: "216px" } })
      );
    }

    function VisualOceanConsole({ wide = false }) {
      const [snap, setSnap] = useState(null);
      const [localStrength, setLocalStrength] = useState(null);
      const [pulseText, setPulseText] = useState("");
      const [busy, setBusy] = useState(false);
      const [notice, setNotice] = useState("");
      const timerRef = useRef(null);

      const refresh = useCallback(async () => {
        try {
          const data = await apiJson("state");
          setSnap(data);
        } catch (err) {
          setNotice("状态同步失败: " + String(err?.message || err));
        }
      }, []);

      useEffect(() => {
        refresh();
        let es;
        try {
          es = new EventSource(apiUrl("events"));
          es.addEventListener("state-changed", refresh);
        } catch {}
        const iv = setInterval(refresh, 4000);
        return () => { clearInterval(iv); if (es) es.close(); };
      }, [refresh]);

      const sendControl = async (payload, okMsg) => {
        setBusy(true);
        try {
          const data = await apiJson("control", { method: "POST", body: JSON.stringify(payload) });
          setSnap(data);
          if (okMsg) setNotice(okMsg);
        } catch (err) {
          setNotice("操作失败: " + String(err?.message || err));
        } finally {
          setBusy(false);
        }
      };

      const st = snap?.settings || { enabled: false, active_character: "", interference_strength: 60, hdr_mode: "auto", creator_mode: "auto" };
      const running = Boolean(st.enabled && snap?.processRunning !== false);
      const strength = localStrength !== null ? localStrength : Number(st.interference_strength ?? 60);
      const hdrMode = ["auto", "on", "off"].includes(st.hdr_mode) ? st.hdr_mode : "auto";
      const creatorMode = ["off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy", "auto"].includes(st.creator_mode) ? st.creator_mode : "auto";
      const lastConceive = (snap?.recent_events || []).slice().reverse().find((e) => e.kind === "conceive");
      const bm = bandMeta(strength, running);
      const chars = snap?.characters || [];
      const evs = (snap?.recent_events || []).slice(-6).reverse();

      const cardStyle = {
        border: "1px solid rgba(148,180,220,0.16)",
        borderRadius: "10px",
        padding: "10px 12px",
        background: "rgba(13,19,34,0.82)",
        display: "flex",
        flexDirection: "column",
        gap: "8px",
      };
      const btnStyle = (kind) => ({
        padding: "5px 10px",
        borderRadius: "7px",
        fontSize: "11.5px",
        fontWeight: 600,
        cursor: busy ? "default" : "pointer",
        border: kind === "primary" ? "1px solid rgba(56,189,248,0.6)" : kind === "danger" ? "1px solid rgba(248,113,113,0.48)" : "1px solid rgba(148,180,220,0.22)",
        background: kind === "primary" ? "rgba(56,189,248,0.22)" : kind === "danger" ? "rgba(248,113,113,0.15)" : "rgba(255,255,255,0.05)",
        color: kind === "danger" ? "#fecaca" : "#e6eefc",
      });

      return h(
        "div",
        {
          style: {
            display: "flex",
            flexDirection: "column",
            gap: "10px",
            padding: "12px",
            height: "100%",
            overflowY: "auto",
            boxSizing: "border-box",
            fontFamily: "var(--font-sans, system-ui, sans-serif)",
            fontSize: "12.5px",
            color: "var(--text-primary, #e6eefc)",
            maxWidth: wide ? "760px" : "100%",
          },
        },
        // Top Bar
        h(
          "div",
          { style: { ...cardStyle, flexDirection: "row", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" } },
          h(
            "div",
            { style: { display: "flex", alignItems: "center", gap: "8px", fontWeight: 700 } },
            h(YihaiIcon, { size: 18 }),
            h("span", null, "忆海 · VisualOcean V6.4.0")
          ),
          h(
            "div",
            { style: { display: "flex", alignItems: "center", gap: "6px" } },
            h("span", { style: { fontSize: "11px", color: running ? "#34d399" : "#94a3b8", fontFamily: "ui-monospace, Consolas, monospace" } }, running ? "● ONLINE · CPU" : "○ STANDBY"),
            h("button", { type: "button", disabled: busy || !chars.length, style: btnStyle(), onClick: () => sendControl({ action: "set_service", enabled: true, warm: true }, "角色包与 CPU 引擎已预热") }, "预热"),
            h(
              "button",
              {
                type: "button",
                disabled: busy,
                style: btnStyle(running ? "danger" : "primary"),
                onClick: () => sendControl({ action: "set_service", enabled: !running, warm: false }, !running ? "服务已启动" : "服务已休眠"),
              },
              running ? "停止服务" : "启动服务"
            )
          )
        ),

        notice && /失败/.test(notice)
          ? h(
              "div",
              {
                style: {
                  padding: "7px 10px",
                  borderRadius: "8px",
                  border: "1px solid rgba(248,113,113,0.45)",
                  background: "rgba(248,113,113,0.12)",
                  color: "#fecaca",
                  fontSize: "11.5px",
                  wordBreak: "break-word",
                },
              },
              notice
            )
          : null,

        // Sci-Fi Thinking Graph
        h(ThinkingAstrolabeCanvas, { snap, localStrength }),

        // Character Dropdown
        h(
          "div",
          { style: cardStyle },
          h("div", { style: { fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase", color: "#8fa3c4", fontWeight: 600 } }, "角色记忆海 · Character Pack"),
          h(
            "select",
            {
              value: st.active_character || "",
              disabled: busy || !chars.length,
              onChange: (e) => sendControl({ action: "set_character", character: e.target.value, warm: true }, `已切换至 ${e.target.value}`),
              style: { width: "100%", padding: "7px 10px", borderRadius: "8px", background: "#080d1a", color: "#e6eefc", border: "1px solid rgba(148,180,220,0.24)", fontSize: "12.5px" },
            },
            chars.length
              ? chars.map((c) => h("option", { key: c.character, value: c.character }, `${c.character} (${c.bundle_mb} MiB${c.warmed ? " · 热" : ""})`))
              : h("option", { value: "" }, running ? "未找到角色包，请先安装到 characters_v6/" : "启动服务后扫描角色包")
          )
        ),

        // Interference Rheostat
        h(
          "div",
          { style: cardStyle },
          h(
            "div",
            { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
            h("span", { style: { fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase", color: "#8fa3c4", fontWeight: 600 } }, "忆海干涉强度 · Rheostat"),
            h("span", { style: { fontFamily: "ui-monospace, Consolas, monospace", fontSize: "15px", fontWeight: 700, color: bm.color } }, `${strength}%`)
          ),
          h("input", {
            type: "range",
            min: 0,
            max: 100,
            step: 1,
            value: strength,
            onChange: (e) => {
              const v = Number(e.target.value);
              setLocalStrength(v);
              clearTimeout(timerRef.current);
              timerRef.current = setTimeout(() => {
                sendControl({ action: "set_strength", strength: v }, `干涉强度已设为 ${v}%`).then(() => setLocalStrength(null));
              }, 180);
            },
            style: { width: "100%", accentColor: "#38bdf8", cursor: "pointer" },
          }),
          h("div", { style: { fontSize: "11px", color: "#9fb2d4" } }, bm.text),
          h(
            "div",
            { style: { display: "flex", gap: "5px" } },
            [0, 30, 60, 90].map((v) =>
              h(
                "button",
                {
                  key: v,
                  type: "button",
                  onClick: () => { setLocalStrength(v); sendControl({ action: "set_strength", strength: v }, `干涉强度已设为 ${v}%`).then(() => setLocalStrength(null)); },
                  style: { flex: 1, padding: "3px 0", borderRadius: "6px", fontSize: "10.5px", border: "1px solid rgba(148,180,220,0.2)", background: "rgba(255,255,255,0.03)", color: "#b6c7e2", cursor: "pointer" },
                },
                `${v}%`
              )
            )
          )
        ),

        // V6.4 Creator Mode 7-Way Selector
        h(
          "div",
          { style: cardStyle },
          h(
            "div",
            { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
            h("span", { style: { fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase", color: "#8fa3c4", fontWeight: 600 } }, "创作者引擎模式 · V6.4 Mode"),
            h(
              "span",
              {
                style: {
                  fontFamily: "ui-monospace, Consolas, monospace",
                  fontSize: "10.5px",
                  padding: "2px 7px",
                  borderRadius: "999px",
                  border: creatorMode === "promaaaaaaaaaax_no_mercy" ? "1px solid rgba(248,113,113,0.85)" : creatorMode !== "off" && creatorMode !== "auto" ? "1px solid rgba(245,158,11,0.65)" : "1px solid rgba(148,180,220,0.25)",
                  background: creatorMode === "promaaaaaaaaaax_no_mercy" ? "rgba(220,38,38,0.28)" : creatorMode !== "off" && creatorMode !== "auto" ? "rgba(245,158,11,0.16)" : "rgba(255,255,255,0.04)",
                  color: creatorMode === "promaaaaaaaaaax_no_mercy" ? "#fecaca" : creatorMode !== "off" && creatorMode !== "auto" ? "#fcd34d" : "#94a3b8",
                },
              },
              creatorMode === "promaaaaaaaaaax_no_mercy"
                ? "NO MERCY · 100%"
                : creatorMode === "promaaaaaax"
                ? "PROMAAAAAAX · 100%"
                : creatorMode === "promax"
                ? "PROMAX · 100%"
                : creatorMode.toUpperCase()
            )
          ),
          h(
            "div",
            { style: { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "5px" } },
            [
              { id: "off", label: "OFF 关", bg: "rgba(148,163,184,0.18)", bd: "rgba(148,163,184,0.55)", col: "#e2e8f0" },
              { id: "standard", label: "STD 标准", bg: "rgba(129,140,248,0.22)", bd: "rgba(129,140,248,0.75)", col: "#e0e7ff" },
              { id: "pro", label: "PRO 创作", bg: "rgba(245,158,11,0.22)", bd: "rgba(245,158,11,0.75)", col: "#fef3c7" },
              { id: "promax", label: "ProMAX", bg: "rgba(236,72,153,0.24)", bd: "rgba(236,72,153,0.82)", col: "#fce7f3", maxStr: true },
              { id: "promaaaaaax", label: "ProMAAAAAAX", bg: "rgba(244,63,94,0.28)", bd: "rgba(251,113,133,0.88)", col: "#fff1f2", maxStr: true },
              { id: "auto", label: "AUTO 自动", bg: "rgba(56,189,248,0.2)", bd: "rgba(56,189,248,0.7)", col: "#e0f2fe" },
              { id: "promaaaaaaaaaax_no_mercy", label: "PRO MAAAAAAAAAAX · No Mercy (硬规则)", bg: "rgba(220,38,38,0.42)", bd: "rgba(248,113,113,0.95)", col: "#fef2f2", spanAll: true, maxStr: true },
            ].map((opt) => {
              const active = creatorMode === opt.id;
              return h(
                "button",
                {
                  key: opt.id,
                  type: "button",
                  disabled: busy,
                  onClick: async () => {
                    const payload = { action: "set_creator_mode", creator_mode: opt.id };
                    if (opt.maxStr) {
                      payload.strength = 100;
                      setLocalStrength(100);
                    }
                    await sendControl(payload, `创作模式已切至：${opt.label}`);
                    if (opt.maxStr) setLocalStrength(null);
                  },
                  style: {
                    gridColumn: opt.spanAll ? "1 / -1" : undefined,
                    padding: "6px 4px",
                    borderRadius: "7px",
                    fontSize: "10.5px",
                    fontWeight: opt.spanAll ? 800 : 600,
                    cursor: busy ? "default" : "pointer",
                    border: `1px solid ${active ? opt.bd : "rgba(148,180,220,0.2)"}`,
                    background: active ? opt.bg : "rgba(255,255,255,0.03)",
                    color: active ? opt.col : "#94a3b8",
                  },
                },
                opt.label
              );
            })
          )
        ),

        // HDR Dynamic Range 3-Way Selector
        h(
          "div",
          { style: cardStyle },
          h(
            "div",
            { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
            h("span", { style: { fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase", color: "#8fa3c4", fontWeight: 600 } }, "高动态光比 · HDR Dynamic Range"),
            h(
              "span",
              {
                style: {
                  fontFamily: "ui-monospace, Consolas, monospace",
                  fontSize: "10.5px",
                  padding: "2px 7px",
                  borderRadius: "999px",
                  border: hdrMode === "on" || (hdrMode === "auto" && lastConceive?.hdr_active) ? "1px solid rgba(245,158,11,0.65)" : "1px solid rgba(148,180,220,0.25)",
                  background: hdrMode === "on" || (hdrMode === "auto" && lastConceive?.hdr_active) ? "rgba(245,158,11,0.16)" : "rgba(255,255,255,0.04)",
                  color: hdrMode === "on" || (hdrMode === "auto" && lastConceive?.hdr_active) ? "#fcd34d" : "#94a3b8",
                },
              },
              hdrMode === "on"
                ? "HDR ON · 强制高光比"
                : hdrMode === "off"
                ? "HDR OFF · 标准 SDR"
                : lastConceive?.hdr_active
                ? `AUTO · 已激活 HDR (${lastConceive.hdr_ratio || "8.0"}:1)`
                : "AUTO · 自动识别"
            )
          ),
          h(
            "div",
            { style: { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "6px" } },
            [
              { id: "auto", label: "自动识别 AUTO", activeBg: "rgba(56,189,248,0.2)", activeBd: "rgba(56,189,248,0.7)", activeCol: "#e0f2fe" },
              { id: "on", label: "强制开启 ON", activeBg: "rgba(245,158,11,0.22)", activeBd: "rgba(245,158,11,0.75)", activeCol: "#fef3c7" },
              { id: "off", label: "关闭 SDR", activeBg: "rgba(148,163,184,0.18)", activeBd: "rgba(148,163,184,0.55)", activeCol: "#e2e8f0" },
            ].map((opt) => {
              const active = hdrMode === opt.id;
              return h(
                "button",
                {
                  key: opt.id,
                  type: "button",
                  disabled: busy,
                  onClick: () => sendControl({ action: "set_hdr_mode", hdr_mode: opt.id }, `高动态光比已切至：${opt.label}`),
                  style: {
                    padding: "6px 6px",
                    borderRadius: "7px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: busy ? "default" : "pointer",
                    border: `1px solid ${active ? opt.activeBd : "rgba(148,180,220,0.2)"}`,
                    background: active ? opt.activeBg : "rgba(255,255,255,0.03)",
                    color: active ? opt.activeCol : "#94a3b8",
                  },
                },
                opt.label
              );
            })
          ),
          h(
            "div",
            { style: { fontSize: "11px", color: "#9fb2d4" } },
            hdrMode === "on"
              ? "已强制开启高动态光比：解锁深暗影底噪与强局部主光。"
              : hdrMode === "off"
              ? "已关闭 HDR 增强，使用柔和均衡的标准动态范围布光。"
              : "自动识别夜景、篝火、逆光与高反差场景，按需解锁深暗影与高光比。"
          )
        ),

        // Live Recall Pulse + Telemetry Feed
        h(
          "div",
          { style: cardStyle },
          h(
            "div",
            { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
            h("span", { style: { fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase", color: "#8fa3c4", fontWeight: 600 } }, "实时记忆唤起 · Live Pulse"),
            h("span", { style: { fontSize: "11px", color: "#7dd3fc" } }, notice)
          ),
          h(
            "div",
            { style: { display: "flex", gap: "6px" } },
            h("input", {
              value: pulseText,
              onChange: (e) => setPulseText(e.target.value),
              placeholder: "输入场景短语唤醒星仪（如：雨夜日系便利店）...",
              style: { flex: 1, padding: "6px 9px", borderRadius: "7px", background: "#080d1a", color: "#e6eefc", border: "1px solid rgba(148,180,220,0.2)", fontSize: "12px" },
            }),
            h(
              "button",
              {
                type: "button",
                disabled: busy || !chars.length,
                style: btnStyle("primary"),
                onClick: () => sendControl({ action: "test_pulse", prompt: pulseText || "Rainy-night Japanese corner convenience store with glowing signage" }, "记忆唤起完成"),
              },
              "测试脉冲"
            )
          ),
          h(
            "div",
            { style: { display: "flex", flexDirection: "column", gap: "4px", maxHeight: "120px", overflowY: "auto" } },
            evs.length
              ? evs.map((e, i) =>
                  h(
                    "div",
                    { key: i, style: { display: "flex", gap: "6px", fontSize: "11px", padding: "4px 6px", borderRadius: "6px", background: "rgba(255,255,255,0.025)" } },
                    h("span", { style: { padding: "1px 5px", borderRadius: "4px", background: "rgba(56,189,248,0.16)", color: "#7dd3fc", fontFamily: "ui-monospace, Consolas, monospace", fontSize: "10px" } }, e.kind || "event"),
                    h("span", { style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, e.summary || "")
                  )
                )
              : h("div", { style: { fontSize: "11px", color: "#8fa3c4" } }, "点击「测试脉冲」或在对话中创作，实时观看星仪思考图形。")
          )
        )
      );
    }

    function ConversationHeaderPill({ onOpen }) {
      const [info, setInfo] = useState({ enabled: true, active_character: "", interference_strength: 60 });
      useEffect(() => {
        const pull = () => apiJson("state").then((d) => d?.settings && setInfo({ ...d.settings, running: d.processRunning !== false })).catch(() => {});
        pull();
        const iv = setInterval(pull, 8000);
        return () => clearInterval(iv);
      }, []);
      const on = Boolean(info.enabled && info.running !== false && info.creator_mode !== "off");
      const hdrTag = info.hdr_mode === "on" ? " · HDR开" : info.hdr_mode === "off" ? " · SDR" : "";
      const modeTag = info.creator_mode === "promaaaaaaaaaax_no_mercy" ? " · NoMercy" : info.creator_mode && info.creator_mode !== "auto" ? ` · ${String(info.creator_mode).toUpperCase()}` : "";
      return h(
        "button",
        {
          type: "button",
          onClick: onOpen,
          title: "打开忆海 VisualOcean V6.4.0 面板",
          style: {
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
            padding: "3px 9px",
            borderRadius: "999px",
            border: "1px solid rgba(56,189,248,0.35)",
            background: on ? "rgba(56,189,248,0.12)" : "rgba(100,116,139,0.12)",
            color: on ? "#bae6fd" : "#94a3b8",
            fontSize: "11.5px",
            cursor: "pointer",
          },
        },
        h(YihaiIcon, { size: 13 }),
        h("span", null, on ? `忆海 · ${info.active_character || "自动选择"} · ${info.interference_strength}%${modeTag}${hdrTag}` : "忆海 · 休眠")
      );
    }

    function registerNativeRightSidebar(host) {
      const tabs = host.get("sidebarRightTabs") || host.sidebarRightTabs;
      if (!tabs || typeof tabs.register !== "function") return () => {};
      const cleanups = [];
      const addCleanup = (fn) => {
        if (typeof fn === "function") cleanups.push(fn);
        else if (fn && typeof fn.dispose === "function") cleanups.push(() => fn.dispose());
      };
      try {
        addCleanup(
          tabs.register({
            id: TAB_ID,
            kind: TAB_ID,
            title: () => APP_TITLE,
            guide: [
              {
                id: TAB_ID,
                order: 25,
                title: () => APP_TITLE,
                description: () => "忆海 VisualOcean 活态视觉记忆与深海星仪",
                icon: YihaiIcon,
              },
            ],
          })
        );
        addCleanup(
          host.slots.inject(BODY_SLOT, () =>
            host.slots.register({ name: BODY_SLOT, key: TAB_ID }, () => h(SafeBoundary, null, h(VisualOceanConsole, { wide: false })))
          )
        );
        addCleanup(
          host.slots.inject(TITLE_SLOT, () =>
            host.slots.register({ name: TITLE_SLOT, key: TAB_ID }, () =>
              h("span", { style: { display: "inline-flex", alignItems: "center", gap: "5px" } }, h(YihaiIcon, { size: 14 }), h("span", null, APP_TITLE))
            )
          )
        );
      } catch {
        for (const off of cleanups.reverse()) { try { off?.(); } catch {} }
        return () => {};
      }
      return () => { for (const off of cleanups.reverse()) { try { off?.(); } catch {} } };
    }

    function openRightOrMainPanel(ctx) {
      try {
        const sr = ctx.get("sidebarRight");
        if (sr && typeof sr.openTab === "function") {
          sr.openTab(TAB_ID);
          return;
        }
      } catch {}
      try {
        ctx.get("layout")?.selectPanel?.(MAIN_PANEL_ID);
      } catch {}
    }

    function mountBetterSidebarTab(ctx) {
      let current;
      const reconcile = () => {
        const service = ctx.get("betterSidebar");
        if (current?.service === service) return;
        try { current?.dispose?.(); } catch {}
        current = void 0;
        if (!service || typeof service.registerTab !== "function") return;
        current = {
          service,
          dispose: service.registerTab({
            id: BETTER_SIDEBAR_TAB_ID,
            title: () => APP_TITLE,
            icon: (size) => h(YihaiIcon, { size: size || 16 }),
            order: 56,
            single: true,
            component: () => h(SafeBoundary, null, h(VisualOceanConsole, { wide: false })),
          }),
        };
      };
      reconcile();
      const unsub = typeof ctx.on === "function" ? ctx.on("internal/service", (n) => { if (n === "betterSidebar") reconcile(); }) : () => {};
      return () => { try { unsub?.(); } catch {} try { current?.dispose?.(); } catch {} };
    }

    exports.inject = ["slots"];
    exports.apply = function apply(ctx) {
      try {
        ctx.slots.inject("main", () =>
          ctx.slots.inject("sidebar.panellist", () => {
            const stopMain = ctx.slots.register({ name: "main", key: MAIN_PANEL_ID }, () => h(SafeBoundary, null, h(VisualOceanConsole, { wide: true })));
            const stopIcon = ctx.slots.register({ name: "sidebar.panellist", id: MAIN_PANEL_ID, order: 33, label: () => APP_TITLE }, ({ size }) => h("span", { style: { display: "inline-flex" } }, h(YihaiIcon, { size: size || 18 })));
            return () => { try { stopIcon?.(); } catch {} try { stopMain?.(); } catch {} };
          })
        );
      } catch {}

      try {
        let stopNative = null;
        const disposeHandle = (hnd) => {
          try {
            if (typeof hnd === "function") hnd();
            else hnd?.dispose?.();
          } catch {}
        };
        const syncRight = () => {
          const hasBetter = Boolean(ctx.get("betterSidebar")?.registerTab);
          if (hasBetter && stopNative) { disposeHandle(stopNative); stopNative = null; }
          else if (!hasBetter && !stopNative) {
            try { stopNative = ctx.inject(["sidebarRightTabs"], (inj) => registerNativeRightSidebar(inj)); } catch {}
          }
        };
        const stopBetter = mountBetterSidebarTab(ctx);
        syncRight();
        const unsubSvc = typeof ctx.on === "function" ? ctx.on("internal/service", (n) => { if (n === "betterSidebar") syncRight(); }) : () => {};
        if (typeof ctx.effect === "function") {
          ctx.effect(() => () => { try { unsubSvc?.(); } catch {} try { stopBetter?.(); } catch {} disposeHandle(stopNative); });
        }
      } catch {}

      try {
        ctx.slots.inject("conversation.session.header.utilities", () =>
          ctx.slots.register({ name: "conversation.session.header.utilities", id: HEADER_PILL_ID, order: 25, registrant: "dsh-visual-ocean" }, () =>
            h(SafeBoundary, null, h(ConversationHeaderPill, { onOpen: () => openRightOrMainPanel(ctx) }))
          )
        );
      } catch {}

      try {
        ctx.slots.inject("settings.section.icon", () =>
          ctx.slots.register({ name: "settings.section.icon", id: MAIN_PANEL_ID, order: 110, label: () => APP_TITLE }, ({ size }) => h(YihaiIcon, { size: size || 16 }))
        );
        ctx.slots.inject("settings.section", () =>
          ctx.slots.register({ name: "settings.section", id: MAIN_PANEL_ID, order: 110, label: () => APP_TITLE }, () => h(SafeBoundary, null, h(VisualOceanConsole, { wide: true })))
        );
      } catch {}
    };

    return module.exports;
  },
});
