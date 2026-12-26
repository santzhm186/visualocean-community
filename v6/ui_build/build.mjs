import esbuild from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outHtml = path.resolve(__dirname, "..", "ui", "visualocean_app.html");

const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, "package.json"), "utf8"));
const notices = fs.readFileSync(path.resolve(__dirname, "../../THIRD_PARTY_NOTICES.md"), "utf8")
  .replaceAll("\r\n", "\n").split("## Console dependencies\n")[1];
if (!notices) throw new Error("Missing console license notices");

const res = await esbuild.build({
  absWorkingDir: __dirname,
  metafile: true,
  define: { __VISUALOCEAN_VERSION__: JSON.stringify(manifest.visualoceanVersion) },
  entryPoints: [path.join(__dirname, "src", "app.js")],
  bundle: true,
  minify: true,
  format: "iife",
  write: false,
  target: ["es2020"],
});

// Verify that every npm package contributing bytes to the shipped HTML is credited.
const packages = new Set();
for (const [file, input] of Object.entries(Object.values(res.metafile.outputs)[0].inputs)) {
  if (!input.bytesInOutput || !file.includes("node_modules/")) continue;
  const packageName = file.split("node_modules/").pop().match(/^(?:@[^/]+\/)?[^/]+/)[0];
  packages.add(packageName);
}
for (const name of packages) {
  const root = path.join(__dirname, "node_modules", name);
  const { version } = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  const license = fs.readFileSync(path.join(root, "LICENSE"), "utf8").replaceAll("\r\n", "\n").trimEnd();
  if (!notices.includes(`[${name}@${version}]`) || !notices.includes(license)) {
    throw new Error(`Review THIRD_PARTY_NOTICES.md for ${name}@${version}`);
  }
}
const jsCode = res.outputFiles[0].text;
if (jsCode.includes("Douglas Christopher Wilson") && !notices.includes("[content-type@1.0.5]")) {
  throw new Error("Missing content-type license notice");
}
const noticeHtml = notices.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

const html = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>忆海 · VisualOcean V${manifest.visualoceanVersion}</title>
<style>
  :root {
    --bg: var(--color-background-primary, #060912);
    --surface: var(--color-background-secondary, #0d1322);
    --surface-hi: rgba(255,255,255,0.045);
    --border: var(--color-border-primary, rgba(148,180,220,0.16));
    --text: var(--color-text-primary, #e6eefc);
    --muted: var(--color-text-secondary, #8fa3c4);
    --accent: #38bdf8;
    --violet: #818cf8;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; min-height: 100%;
    background: var(--bg); color: var(--text);
    font-family: var(--font-sans, system-ui, -apple-system, "Segoe UI", sans-serif);
    font-size: 12.5px; line-height: 1.45;
  }
  .shell {
    display: flex; flex-direction: column; gap: 10px;
    padding: 10px 12px 14px; max-width: 780px; margin: 0 auto;
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 8px 10px; border-radius: 10px;
    background: linear-gradient(135deg, rgba(15,23,42,0.92), rgba(17,24,39,0.78));
    border: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px; letter-spacing: 0.02em; }
  .brand-sub { font-size: 11px; color: var(--muted); font-weight: 500; }
  .status-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px;
    border-radius: 999px; background: rgba(56,189,248,0.1); border: 1px solid rgba(56,189,248,0.25);
    font-size: 11px; font-family: ui-monospace, Consolas, monospace;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
  .dot.on { background: #34d399; box-shadow: 0 0 8px #34d399; }
  .dot.off { background: #64748b; }
  .actions { display: flex; align-items: center; gap: 6px; }
  .btn {
    border-radius: 7px; padding: 5px 10px; font-size: 11.5px; font-weight: 600;
    cursor: pointer; border: 1px solid var(--border); background: var(--surface-hi); color: var(--text);
    transition: all 0.15s ease;
  }
  .btn:hover { border-color: rgba(56,189,248,0.55); background: rgba(56,189,248,0.14); }
  .btn:disabled { opacity: 0.5; cursor: default; }
  .btn-primary { background: rgba(56,189,248,0.22); border-color: rgba(56,189,248,0.6); color: #e0f2fe; }
  .btn-danger { background: rgba(248,113,113,0.14); border-color: rgba(248,113,113,0.45); color: #fecaca; }

  .canvas-card {
    position: relative; border-radius: 12px; overflow: hidden;
    border: 1px solid rgba(56,189,248,0.26);
    background: #040711;
    box-shadow: 0 10px 30px rgba(0,0,0,0.45), inset 0 0 24px rgba(56,189,248,0.08);
  }
  #vo-canvas { display: block; width: 100%; height: 228px; }

  .card {
    display: flex; flex-direction: column; gap: 8px;
    padding: 10px 12px; border-radius: 10px;
    background: var(--surface); border: 1px solid var(--border);
  }
  .card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 600; }
  .select {
    width: 100%; padding: 7px 10px; border-radius: 8px;
    background: #080d1a; color: var(--text); border: 1px solid rgba(148,180,220,0.24);
    font-size: 12.5px; outline: none; cursor: pointer;
  }
  .select:focus { border-color: var(--accent); }
  .meta-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .muted { font-size: 11px; color: var(--muted); }
  .swatches { display: flex; align-items: center; gap: 5px; }
  .swatch { width: 16px; height: 11px; border-radius: 3px; border: 1px solid rgba(255,255,255,0.28); display: inline-block; }

  /* Illuminated Sci-Fi Rheostat */
  .rheostat-val { font-family: ui-monospace, Consolas, monospace; font-size: 15px; font-weight: 700; }
  input[type="range"]#vo-rheostat {
    -webkit-appearance: none; appearance: none; width: 100%; height: 8px; border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8 0%, #818cf8 var(--pct, 60%), rgba(148,163,184,0.2) var(--pct, 60%));
    outline: none; cursor: pointer;
  }
  input[type="range"]#vo-rheostat::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none; width: 18px; height: 18px; border-radius: 50%;
    background: #f8fafc; border: 2px solid #38bdf8;
    box-shadow: 0 0 12px rgba(56,189,248,0.85); cursor: pointer;
  }
  .notches { display: flex; justify-content: space-between; gap: 4px; }
  .notch-btn {
    flex: 1; padding: 3px 0; border-radius: 6px; font-size: 10.5px;
    border: 1px solid var(--border); background: rgba(255,255,255,0.03); color: var(--muted);
    cursor: pointer; font-family: ui-monospace, Consolas, monospace;
  }
  .notch-btn:hover { color: var(--text); border-color: rgba(56,189,248,0.5); }

  /* HDR & Creator Mode Segmented Selectors */
  .hdr-seg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .mode-seg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
  .hdr-btn {
    padding: 6px 4px; border-radius: 7px; font-size: 10.5px; font-weight: 600;
    border: 1px solid var(--border); background: rgba(255,255,255,0.03); color: var(--muted);
    cursor: pointer; transition: all 0.15s ease; text-align: center;
  }
  .hdr-btn:hover { color: var(--text); border-color: rgba(245,158,11,0.45); }
  .hdr-btn.active-auto { background: rgba(56,189,248,0.2); border-color: rgba(56,189,248,0.7); color: #e0f2fe; box-shadow: 0 0 12px rgba(56,189,248,0.22); }
  .hdr-btn.active-on, .hdr-btn.active-pro { background: rgba(245,158,11,0.22); border-color: rgba(245,158,11,0.75); color: #fef3c7; box-shadow: 0 0 12px rgba(245,158,11,0.26); }
  .hdr-btn.active-promax { background: rgba(236,72,153,0.24); border-color: rgba(236,72,153,0.82); color: #fce7f3; box-shadow: 0 0 14px rgba(236,72,153,0.3); }
  .hdr-btn.active-promaaaaaax { background: linear-gradient(135deg, rgba(236,72,153,0.32), rgba(245,158,11,0.32)); border-color: rgba(251,113,133,0.92); color: #fff1f2; box-shadow: 0 0 16px rgba(244,63,94,0.38); }
  .hdr-btn.active-promaaaaaaaaaax_no_mercy { background: linear-gradient(135deg, rgba(220,38,38,0.45), rgba(153,27,27,0.52)); border-color: rgba(248,113,113,0.98); color: #fef2f2; box-shadow: 0 0 18px rgba(239,68,68,0.55); font-weight: 800; }
  .hdr-btn.span-all { grid-column: 1 / -1; letter-spacing: 0.04em; }
  .hdr-btn.active-standard { background: rgba(129,140,248,0.22); border-color: rgba(129,140,248,0.75); color: #e0e7ff; box-shadow: 0 0 12px rgba(129,140,248,0.24); }
  .hdr-btn.active-off { background: rgba(148,163,184,0.18); border-color: rgba(148,163,184,0.55); color: #e2e8f0; }
  .hdr-badge {
    font-family: ui-monospace, Consolas, monospace; font-size: 10.5px; padding: 2px 7px; border-radius: 999px;
    border: 1px solid rgba(148,180,220,0.25); background: rgba(255,255,255,0.04); color: var(--muted);
  }
  .hdr-badge.live { border-color: rgba(245,158,11,0.65); background: rgba(245,158,11,0.16); color: #fcd34d; }

  .pulse-row { display: flex; gap: 6px; }
  .pulse-input {
    flex: 1; padding: 6px 9px; border-radius: 7px; font-size: 12px;
    background: #080d1a; color: var(--text); border: 1px solid var(--border); outline: none;
  }
  .pulse-input:focus { border-color: var(--accent); }
  .chips { display: flex; gap: 5px; flex-wrap: wrap; }
  .chip {
    padding: 3px 8px; border-radius: 999px; font-size: 10.5px; cursor: pointer;
    border: 1px solid rgba(129,140,248,0.3); background: rgba(129,140,248,0.1); color: #c7d2fe;
  }
  .chip:hover { background: rgba(129,140,248,0.24); }

  .feed { display: flex; flex-direction: column; gap: 4px; max-height: 124px; overflow-y: auto; }
  .ev-row {
    display: flex; align-items: baseline; gap: 6px; font-size: 11px;
    padding: 4px 6px; border-radius: 6px; background: rgba(255,255,255,0.025);
  }
  .ev-time { font-family: ui-monospace, Consolas, monospace; color: var(--muted); font-size: 10px; }
  .ev-tag {
    padding: 1px 5px; border-radius: 4px; font-size: 9.5px; font-family: ui-monospace, Consolas, monospace;
    background: rgba(56,189,248,0.16); color: #7dd3fc; white-space: nowrap;
  }
  .ev-msg { color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ev-empty { color: var(--muted); font-size: 11px; padding: 4px 2px; }
  .toast { font-size: 11px; min-height: 16px; color: #7dd3fc; }
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="brand">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="1.8">
        <circle cx="12" cy="12" r="9.2" opacity="0.45"/>
        <circle cx="12" cy="12" r="4.6" stroke="#a78bfa" stroke-dasharray="2.5 2.5"/>
        <path d="M3.2 13.8c2.4-2 4.8-2 7.2 0s4.8 2 7.2 0c1.2-1 2.2-1.3 3.2-1"/>
        <circle cx="12" cy="8.5" r="1.8" fill="#f5c27a" stroke="none"/>
      </svg>
      <span>忆海 · VisualOcean</span>
      <span class="brand-sub">V${manifest.visualoceanVersion}</span>
    </div>
    <div class="status-pill"><span id="vo-status-dot" class="dot on"></span><span id="vo-status-text">连接中...</span></div>
    <div class="actions">
      <button id="vo-warm-btn" class="btn" type="button">预热引擎</button>
      <button id="vo-power-btn" class="btn btn-danger" type="button">停止服务</button>
    </div>
  </div>

  <div class="canvas-card">
    <canvas id="vo-canvas"></canvas>
  </div>

  <div class="card">
    <div class="card-head">
      <span class="label">角色记忆海 · Character Pack</span>
      <div id="vo-swatches" class="swatches"></div>
    </div>
    <select id="vo-char-select" class="select"></select>
    <div class="meta-row">
      <span id="vo-char-meta" class="muted">扫描中...</span>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <span class="label">忆海干涉强度 · Interference Rheostat</span>
      <span id="vo-strength-val" class="rheostat-val">60%</span>
    </div>
    <input id="vo-rheostat" type="range" min="0" max="100" step="1" value="60"/>
    <div class="meta-row">
      <span id="vo-strength-band" class="muted">60% 记忆共振 · 平衡角色美学</span>
    </div>
    <div class="notches">
      <button class="notch-btn" data-notch="0" type="button">0% 静默</button>
      <button class="notch-btn" data-notch="30" type="button">30% 缓冲</button>
      <button class="notch-btn" data-notch="60" type="button">60% 共振</button>
      <button class="notch-btn" data-notch="90" type="button">90% 沉浸</button>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <span class="label">创作者引擎模式 · V6.4 Creator Mode</span>
      <span id="vo-mode-badge" class="hdr-badge">AUTO · 自动</span>
    </div>
    <div class="mode-seg">
      <button class="hdr-btn" data-cmode="off" type="button">OFF 关</button>
      <button class="hdr-btn" data-cmode="standard" type="button">STD 标准</button>
      <button class="hdr-btn" data-cmode="pro" type="button">PRO 创作</button>
      <button class="hdr-btn" data-cmode="promax" type="button">ProMAX</button>
      <button class="hdr-btn" data-cmode="promaaaaaax" type="button">ProMAAAAAAX</button>
      <button class="hdr-btn active-auto" data-cmode="auto" type="button">AUTO</button>
      <button class="hdr-btn span-all" data-cmode="promaaaaaaaaaax_no_mercy" type="button">PRO MAAAAAAAAAAX · No Mercy (硬规则不放水)</button>
    </div>
    <div class="meta-row">
      <span id="vo-mode-desc" class="muted">V6.4 角色包自动走 Pro 六步冻结；可在 OFF / STD / PRO / ProMAX / ProMAAAAAAX / No Mercy 间一键切换。</span>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <span class="label">高动态光比 · HDR Dynamic Range</span>
      <span id="vo-hdr-badge" class="hdr-badge">AUTO · 自动识别</span>
    </div>
    <div class="hdr-seg">
      <button class="hdr-btn active-auto" data-hdr="auto" type="button">自动识别 AUTO</button>
      <button class="hdr-btn" data-hdr="on" type="button">强制开启 ON</button>
      <button class="hdr-btn" data-hdr="off" type="button">关闭 SDR</button>
    </div>
    <div class="meta-row">
      <span id="vo-hdr-desc" class="muted">自动识别夜景、篝火、逆光与高反差场景，按需解锁深暗影与高光比。</span>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <span class="label">实时记忆唤起测试 · Live Recall Pulse</span>
      <span id="vo-toast" class="toast"></span>
    </div>
    <div class="pulse-row">
      <input id="vo-pulse-input" class="pulse-input" placeholder="输入场景短语（如：森林营地篝火、雨夜便利店、阳光花房）..." />
      <button id="vo-pulse-btn" class="btn btn-primary" type="button">测试脉冲</button>
    </div>
    <div class="chips">
      <button class="chip" data-quick="做森林营地Three.js场景，带视角、昼夜与篝火控件。" type="button">森林营地篝火</button>
      <button class="chip" data-quick="Rainy-night Japanese street-corner convenience store with glowing signage" type="button">雨夜便利店</button>
      <button class="chip" data-quick="Sunlit greenhouse cafe with glass roof and potted trees" type="button">阳光玻璃花房</button>
      <button class="chip" data-quick="Medieval stone blacksmith forge with glowing anvil and embers" type="button">铁匠铺炉火</button>
    </div>
    <div id="vo-feed" class="feed"></div>
  </div>
</div>
<pre hidden id="third-party-notices">${noticeHtml}</pre>
<script>
${jsCode}
</script>
</body>
</html>
`;

if (process.argv.includes("--check")) {
  if (!fs.existsSync(outHtml) || fs.readFileSync(outHtml, "utf8") !== html) {
    throw new Error("Console is stale. Run npm run build and include the generated HTML.");
  }
  console.log("Console matches the locked build and third-party notices.");
} else {
  fs.mkdirSync(path.dirname(outHtml), { recursive: true });
  fs.writeFileSync(outHtml, html, "utf8");
  console.log(`[VisualOcean UI] Built ${outHtml} (${Buffer.byteLength(html)} bytes)`);
}
