import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "@sinclair/typebox";
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const VISUALOCEAN_ROOT = process.env.VISUALOCEAN_ROOT ? path.resolve(process.env.VISUALOCEAN_ROOT) : "";
const PYTHON_BIN =
  process.env.VISUALOCEAN_PYTHON ||
  (process.platform === "win32"
    ? path.join(VISUALOCEAN_ROOT, ".venv", "Scripts", "python.exe")
    : path.join(VISUALOCEAN_ROOT, ".venv", "bin", "python"));
function pythonExecutable(): string {
  if (!VISUALOCEAN_ROOT || !fs.existsSync(path.join(VISUALOCEAN_ROOT, "v6", "visualocean_v6_mcp.py"))) {
    throw new Error("Set VISUALOCEAN_ROOT to the VisualOcean checkout and restart Pi.");
  }
  if (!path.isAbsolute(PYTHON_BIN) || !fs.existsSync(PYTHON_BIN)) {
    throw new Error("Set VISUALOCEAN_PYTHON to the absolute path of the environment's Python executable.");
  }
  return PYTHON_BIN;
}
const SETTINGS_PATH = path.join(process.env.VISUALOCEAN_DATA_DIR || path.join(os.homedir(), ".visualocean"), "runtime_settings.json");
const COMPANION_PORT = Number(process.env.VISUALOCEAN_COMPANION_PORT || 17890);

interface SharedSettings {
  enabled: boolean;
  active_character: string;
  interference_strength: number;
  hdr_mode: "auto" | "on" | "off";
  creator_mode: string;
}

const VALID_CREATOR_MODES = new Set([
  "auto",
  "off",
  "standard",
  "pro",
  "promax",
  "promaaaaaax",
  "promaaaaaaaaaax_no_mercy",
]);

export function parseSharedSettings(raw: any): SharedSettings {
  const hm = String(raw?.hdr_mode || "auto").toLowerCase();
  const cm = String(raw?.creator_mode || "auto").toLowerCase();
  return {
    enabled: raw?.enabled !== false,
    active_character: String(raw?.active_character || "Auto"),
    interference_strength: Math.max(0, Math.min(100, Number(raw?.interference_strength ?? 60))),
    hdr_mode: hm === "on" || hm === "off" ? hm : "auto",
    creator_mode: VALID_CREATOR_MODES.has(cm) ? cm : "auto",
  };
}

function readSettings(): SharedSettings {
  try {
    const raw = JSON.parse(fs.readFileSync(SETTINGS_PATH, "utf8"));
    return parseSharedSettings(raw);
  } catch {
    return parseSharedSettings({});
  }
}

function openBrowserUrl(url: string): void {
  try {
    if (process.platform === "win32") {
      spawn("rundll32.exe", ["url.dll,FileProtocolHandler", url], { windowsHide: true, detached: true, stdio: "ignore" }).on("error", () => {}).unref();
    } else if (process.platform === "darwin") {
      spawn("open", [url], { detached: true, stdio: "ignore" }).on("error", () => {}).unref();
    } else {
      spawn("xdg-open", [url], { detached: true, stdio: "ignore" }).on("error", () => {}).unref();
    }
  } catch {}
}

// This extension ships as a single file. The Python child runs from the checkout
// while the Pi session owns all relative file arguments.
export function workspaceArgs(name: string, args: Record<string, unknown>, cwd: string): Record<string, unknown> {
  const resolve = (p: unknown) => typeof p === "string" && p.trim() && !p.startsWith("~/")
    ? path.resolve(cwd, p.trim()) : p;
  const result = { ...args };
  if (name === "vo_v6_conceive") {
    if (args.tokens_out_path) result.tokens_out_path = resolve(args.tokens_out_path);
    if (args.session_dir) result.session_dir = resolve(args.session_dir);
  }
  if (name === "vo_v6_assemble" && args.out_html) result.out_html = resolve(args.out_html);
  if (name === "vo_v6_reflect") {
    if (args.image_path) result.image_path = resolve(args.image_path);
    if (Array.isArray(args.code_paths)) result.code_paths = args.code_paths.map(resolve);
  }
  return result;
}

export async function companionReady(url: string): Promise<boolean> {
  const signal = AbortSignal.timeout(1000);
  const page = await fetch(url + "/", { signal, redirect: "error" });
  if (!page.ok) return false;
  // Use the same session token as the console. Keep it out of URLs, logs and redirects.
  const token = (await page.text()).match(/<meta name="vo-session-token" content="([A-Za-z0-9_-]+)"\s*\/?>/)?.[1];
  if (!token) return false;
  const response = await fetch(url + "/api/state", {
    signal,
    redirect: "error",
    headers: { "X-VisualOcean-Token": token },
  });
  if (!response.ok) return false;
  const state = await response.json();
  return Boolean(state?.settings && Array.isArray(state.characters));
}

class PiVisualOceanBridge {
  private workspaceDir = process.cwd();
  private proc: ChildProcess | null = null;
  private readyPromise: Promise<void> | null = null;
  private companionProc: ChildProcess | null = null;
  private nextId = 1;
  private buf = "";
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; timer: NodeJS.Timeout }>();

  setWorkspace(cwd: string): void {
    if (!path.isAbsolute(cwd) || cwd.includes(path.delimiter)) throw new Error("Invalid Pi workspace directory");
    const workspace = path.resolve(cwd);
    if (workspace === this.workspaceDir) return;
    this.stop();
    this.workspaceDir = workspace;
  }

  async ensureStarted(): Promise<void> {
    if (this.proc && !this.proc.killed && this.readyPromise) return this.readyPromise;
    this.readyPromise = new Promise<void>((resolve, reject) => {
      const wsParts = String(process.env.VISUALOCEAN_WORKSPACE_DIR || "")
        .split(path.delimiter)
        .map((p) => p.trim())
        .filter(Boolean)
        .map((p) => path.resolve(p));
      if (!wsParts.includes(this.workspaceDir)) wsParts.push(this.workspaceDir);

      const child = spawn(pythonExecutable(), ["-u", "-m", "v6.visualocean_v6_mcp"], {
        cwd: VISUALOCEAN_ROOT,
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONPATH: VISUALOCEAN_ROOT,
          VISUALOCEAN_ROOT,
          VISUALOCEAN_WORKSPACE_DIR: wsParts.join(path.delimiter),
          PYTHONUNBUFFERED: "1",
          PYTHONIOENCODING: "utf-8",
        },
      });
      this.proc = child;
      this.buf = "";

      child.stderr?.resume(); // Drain model loading diagnostics so the pipe cannot block the server.
      child.stdout?.setEncoding("utf8");
      child.stdout?.on("data", (chunk: string) => {
        if (this.proc !== child) return;
        this.buf += chunk;
        let nl = -1;
        while ((nl = this.buf.indexOf("\n")) !== -1) {
          const line = this.buf.slice(0, nl).trim();
          this.buf = this.buf.slice(nl + 1);
          if (!line) continue;
          try {
            const msg = JSON.parse(line);
            const ent = this.pending.get(msg.id);
            if (ent) {
              this.pending.delete(msg.id);
              clearTimeout(ent.timer);
              ent.resolve(msg);
            }
          } catch {}
        }
      });

      const onClose = () => {
        if (this.proc !== child) return;
        this.proc = null;
        this.readyPromise = null;
        for (const [, ent] of this.pending) {
          clearTimeout(ent.timer);
          ent.reject(new Error("VisualOcean V6.4.0 MCP exited"));
        }
        this.pending.clear();
      };
      child.on("exit", onClose);
      child.on("error", (err) => {
        onClose();
        reject(err);
      });

      this.rpc("initialize", { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "pi-visualocean", version: "6.4.0" } }, 30000)
        .then((response) => {
          if (response.error) throw new Error(response.error.message || "VisualOcean initialize failed");
          if (this.proc !== child) throw new Error("VisualOcean service restarted");
          child.stdin?.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized", params: {} }) + "\n");
          resolve();
        })
        .catch((error) => {
          if (!child.killed) child.kill();
          reject(error);
        });
    });
    return this.readyPromise;
  }

  private rpc(method: string, params: Record<string, unknown>, timeoutMs = 120000): Promise<any> {
    return new Promise((resolve, reject) => {
      if (!this.proc?.stdin || this.proc.killed) return reject(new Error("VisualOcean service not running"));
      const id = this.nextId++;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`VisualOcean MCP timeout: ${method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n", "utf8");
    });
  }

  async callTool(name: string, args: Record<string, unknown> = {}): Promise<any> {
    const resolved = workspaceArgs(name, args, this.workspaceDir);
    await this.ensureStarted();
    const resp = await this.rpc("tools/call", { name, arguments: resolved });
    if (resp.error) throw new Error(resp.error.message || `MCP error: ${name}`);
    if (resp.result?.isError) throw new Error(resp.result.content?.[0]?.text || "VisualOcean call failed");
    if (resp.result?.structuredContent) return resp.result.structuredContent;
    const txt = (resp.result?.content || []).find((c: any) => c?.type === "text")?.text;
    try { return txt ? JSON.parse(txt) : resp.result; } catch { return { text: txt }; }
  }

  stop(): void {
    if (this.proc && !this.proc.killed) {
      try { this.proc.kill(); } catch {}
    }
    this.proc = null;
    this.readyPromise = null;
    for (const ent of this.pending.values()) {
      clearTimeout(ent.timer);
      ent.reject(new Error("VisualOcean service stopped"));
    }
    this.pending.clear();
    this.companionProc?.kill();
    this.companionProc = null;
  }

  async openCompanionUi(): Promise<string> {
    if (!Number.isInteger(COMPANION_PORT) || COMPANION_PORT < 1 || COMPANION_PORT > 65535) throw new Error("Invalid VISUALOCEAN_COMPANION_PORT");
    if (!this.companionProc || this.companionProc.killed) {
      this.companionProc = spawn(pythonExecutable(), ["-u", "-m", "v6.companion_server", "--port", String(COMPANION_PORT)], {
        cwd: VISUALOCEAN_ROOT,
        stdio: "ignore",
        windowsHide: true,
        detached: true,
        env: { ...process.env, PYTHONPATH: VISUALOCEAN_ROOT, VISUALOCEAN_ROOT },
      });
      const companion = this.companionProc;
      const resetCompanion = () => {
        if (companion === this.companionProc) this.companionProc = null;
      };
      companion.once("error", resetCompanion);
      companion.once("exit", resetCompanion);
      companion.unref();
    }
    const url = `http://127.0.0.1:${COMPANION_PORT}`;
    for (let attempt = 0; attempt < 120; attempt++) {
      try {
        if (await companionReady(url)) {
          openBrowserUrl(url);
          return url;
        }
      } catch {}
      if (!this.companionProc) break;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    throw new Error(`VisualOcean companion is unavailable at ${url}. Check the port and Python environment.`);
  }
}

export default function (pi: ExtensionAPI) {
  const bridge = new PiVisualOceanBridge();

  const syncStatus = (ctx?: ExtensionContext) => {
    if (!ctx?.hasUI) return;
    const st = readSettings();
    const active = st.enabled && st.creator_mode !== "off" && st.interference_strength > 0;
    const hdrTag = st.hdr_mode === "on" ? " · HDR ON" : st.hdr_mode === "off" ? " · SDR" : " · HDR Auto";
    const modeTag = st.creator_mode === "promaaaaaaaaaax_no_mercy" ? " · NO MERCY" : st.creator_mode && st.creator_mode !== "auto" ? ` · ${st.creator_mode.toUpperCase()}` : "";
    const label = active
      ? `VisualOcean · ${st.active_character}${modeTag} · ${st.interference_strength}%${hdrTag}`
      : "VisualOcean · Standby";
    ctx.ui.setStatus("visualocean", label);
  };

  pi.on("session_start", async (_ev, ctx) => {
    bridge.setWorkspace(ctx.cwd);
    syncStatus(ctx);
  });
  pi.on("session_shutdown", async () => bridge.stop());

  const wrapTool = (name: string, label: string, description: string, parameters: any) => {
    pi.registerTool({
      name,
      label,
      description,
      promptSnippet: `${name}: ${description.slice(0, 120)}`,
      parameters,
      async execute(_id, params, _signal, _onUpdate, ctx) {
        bridge.setWorkspace(ctx.cwd);
        const res = await bridge.callTool(name, params as Record<string, unknown>);
        syncStatus(ctx);
        return {
          content: [{ type: "text", text: JSON.stringify(res) }],
          details: res,
        };
      },
    });
  };

  wrapTool(
    "vo_v6_list_characters",
    "VisualOcean Characters",
    "List available VisualOcean 6.4.0 character bundles and current sidebar/rheostat/creator_mode settings.",
    Type.Object({})
  );

  wrapTool(
    "vo_v6_conceive",
    "VisualOcean Conceive",
    "Pass the user's objective task without pre-inventing unrequested style/color words. Returns atmosphere palette, contrast-safe UI/HUD `design_tokens`, HDR lighting, entity PBR cues, and scope `rev` (pass compact=false for interface_schema and v6_blueprint). In multi-file projects, persist `design_tokens` and lighting tokens in a shared theme or constants module early.",
    Type.Object({
      task_prompt: Type.String(),
      character: Type.Optional(Type.String()),
      modality: Type.Optional(Type.String()),
      strength: Type.Optional(Type.Number()),
      hdr_mode: Type.Optional(Type.Union([Type.Literal("auto"), Type.Literal("on"), Type.Literal("off")])),
      creator_mode: Type.Optional(Type.Union([
        Type.Literal("auto"), Type.Literal("off"), Type.Literal("standard"), Type.Literal("pro"),
        Type.Literal("promax"), Type.Literal("promaaaaaax"),
      ])),
      session_dir: Type.Optional(Type.String()),
      max_critique_rounds: Type.Optional(Type.Integer()),
      core_scene_query: Type.Optional(Type.String()),
      max_entities: Type.Optional(Type.Integer()),
      max_layers: Type.Optional(Type.Integer()),
      compact: Type.Optional(Type.Boolean()),
      scope: Type.Optional(Type.String()),
      tokens_out_path: Type.Optional(Type.String()),
      overwrite_tokens: Type.Optional(Type.Boolean()),
    })
  );

  wrapTool(
    "vo_v6_recall_entity",
    "VisualOcean Recall Entity",
    "Mid-thought on-demand entity & PBR memory recall.",
    Type.Object({
      phrase: Type.String(),
      character: Type.Optional(Type.String()),
      top_k: Type.Optional(Type.Integer()),
      include_neighbors: Type.Optional(Type.Boolean()),
      scope: Type.Optional(Type.String()),
      strength: Type.Optional(Type.Number()),
      expected_rev: Type.Optional(Type.String()),
    })
  );

  wrapTool(
    "vo_v6_decompose_archetype",
    "VisualOcean Decompose Archetype",
    "V6.4 seven-eye SAM2 structural blueprint lookup for multi-tier procedural 3D sub-meshes and attachments.",
    Type.Object({
      phrase: Type.String(),
      character: Type.Optional(Type.String()),
      scope: Type.Optional(Type.String()),
      strength: Type.Optional(Type.Number()),
      expected_rev: Type.Optional(Type.String()),
    })
  );

  wrapTool(
    "vo_v6_spatial_prior",
    "VisualOcean Spatial Prior",
    "Query empirical relative 3D placement distributions and overlap-avoidance regions between two objects.",
    Type.Object({
      subject_phrase: Type.String(),
      target_phrase: Type.String(),
      character: Type.Optional(Type.String()),
      rel_kind: Type.Optional(Type.String()),
      scope: Type.Optional(Type.String()),
      strength: Type.Optional(Type.Number()),
      expected_rev: Type.Optional(Type.String()),
    })
  );

  wrapTool(
    "vo_v6_layer_step_recall",
    "VisualOcean Layer Step Recall",
    "Incremental retrieval between build layers from visible code or summary of the completed layer.",
    Type.Object({
      completed_role: Type.String(),
      next_role: Type.String(),
      completed_layer_output: Type.String(),
      character: Type.Optional(Type.String()),
      already_injected_pids: Type.Optional(Type.Array(Type.Integer())),
      max_new_entities: Type.Optional(Type.Integer()),
      scope: Type.Optional(Type.String()),
      strength: Type.Optional(Type.Number()),
      expected_rev: Type.Optional(Type.String()),
    })
  );

  wrapTool(
    "vo_v6_assemble",
    "VisualOcean Assemble (Optional Multi-Module)",
    "Optional multi-module HTML assembler (only when explicitly combining separate JS modules with compact=false interface_schema).",
    Type.Object({
      modality: Type.String(),
      task_prompt: Type.String(),
      interface_schema: Type.Record(Type.String(), Type.Any()),
      modules: Type.Array(Type.Record(Type.String(), Type.Any())),
      out_html: Type.String(),
      scene_params: Type.Optional(Type.Record(Type.String(), Type.Any())),
    })
  );

  wrapTool(
    "vo_v6_reflect",
    "VisualOcean Reflect",
    "Evaluate a rendered screenshot (`image_path`) against character memory on CPU and/or scan project files (`code_paths`) in OKLab space for off-palette color drift and cross-scope bleed.",
    Type.Object({
      task_prompt: Type.String(),
      image_path: Type.Optional(Type.String()),
      code_paths: Type.Optional(Type.Array(Type.String())),
      v6_blueprint: Type.Optional(Type.Record(Type.String(), Type.Any())),
      character: Type.Optional(Type.String()),
      round_idx: Type.Optional(Type.Number()),
      max_rounds: Type.Optional(Type.Integer()),
      scope: Type.Optional(Type.String()),
      strength: Type.Optional(Type.Number()),
      expected_rev: Type.Optional(Type.String()),
    })
  );

  pi.registerCommand("visualocean", {
    description: "VisualOcean V6.4.0 Console: toggle service, switch character bundle, V6.4 creator mode, adjust 0–100% rheostat, open Companion UI",
    async handler(rawArgs, ctx) {
      bridge.setWorkspace(ctx.cwd);
      const parts = (rawArgs || "").trim().split(/\s+/).filter(Boolean);
      const sub = (parts[0] || "").toLowerCase();
      const character = parts.slice(1).join(" ");

      if (sub === "ui") {
        const url = await bridge.openCompanionUi();
        ctx.ui.notify(`VisualOcean Companion UI opened: ${url}`, "info");
        return;
      }
      if (sub === "start") {
        await bridge.callTool("vo_v6_app_control", { action: "set_service", enabled: true, warm: true });
        syncStatus(ctx);
        ctx.ui.notify("VisualOcean V6.4.0 CPU service started and warmed", "info");
        return;
      }
      if (sub === "stop") {
        await bridge.callTool("vo_v6_app_control", { action: "set_service", enabled: false });
        bridge.stop();
        syncStatus(ctx);
        ctx.ui.notify("VisualOcean V6.4.0 service stopped (standby)", "info");
        return;
      }
      if (sub === "char" && character) {
        await bridge.callTool("vo_v6_app_control", { action: "set_character", character, warm: true });
        syncStatus(ctx);
        ctx.ui.notify(`Switched character bundle to ${character}`, "info");
        return;
      }
      if (sub === "mode" && parts[1]) {
        const rawMode = parts.slice(1).join("_").toLowerCase();
        const ctrlPayload: Record<string, unknown> = { action: "set_creator_mode", creator_mode: rawMode };
        if (rawMode === "promax" || rawMode === "promaaaaaax" || rawMode === "promaaaaaaaaaax_no_mercy" || rawMode === "no_mercy") {
          ctrlPayload.strength = 100;
        }
        await bridge.callTool("vo_v6_app_control", ctrlPayload);
        syncStatus(ctx);
        ctx.ui.notify(`V6.4 creator mode set to ${rawMode}`, "info");
        return;
      }
      if (sub === "strength" && parts[1] !== undefined) {
        const val = Math.max(0, Math.min(100, Number(parts[1]) || 0));
        await bridge.callTool("vo_v6_app_control", { action: "set_strength", strength: val });
        syncStatus(ctx);
        ctx.ui.notify(`Interference rheostat set to ${val}%`, "info");
        return;
      }
      if (sub === "hdr" && parts[1]) {
        const m = parts[1].toLowerCase();
        const mode = m === "on" || m === "off" ? m : "auto";
        await bridge.callTool("vo_v6_app_control", { action: "set_hdr_mode", hdr_mode: mode });
        syncStatus(ctx);
        ctx.ui.notify(`HDR dynamic-range mode set to ${mode.toUpperCase()}`, "info");
        return;
      }

      const st = readSettings();
      const hdrTag = st.hdr_mode === "on" ? "HDR ON" : st.hdr_mode === "off" ? "SDR" : "HDR Auto";
      const modeTag = st.creator_mode.toUpperCase();
      const choice = await ctx.ui.select(
        `VisualOcean V6.4.0 (${st.enabled && st.creator_mode !== "off" && st.interference_strength > 0 ? "Running" : "Standby"} · ${st.active_character} · ${modeTag} · ${st.interference_strength}% · ${hdrTag})`,
        [
          "Open Companion UI (Browser)",
          st.enabled ? "Stop VisualOcean Service (Standby)" : "Start & Warm VisualOcean Service",
          "Switch Character Bundle",
          "Switch V6.4 Creator Mode (off / standard / pro / promax / promaaaaaax / no_mercy / auto)",
          "Adjust Interference Rheostat (0% – 100%)",
          "Switch HDR Dynamic Range Mode (auto / on / off)",
        ]
      );
      if (!choice) return;

      if (choice.startsWith("Open")) {
        const url = await bridge.openCompanionUi();
        ctx.ui.notify(`VisualOcean Companion UI: ${url}`, "info");
      } else if (choice.startsWith("Stop")) {
        await bridge.callTool("vo_v6_app_control", { action: "set_service", enabled: false });
        bridge.stop();
        syncStatus(ctx);
        ctx.ui.notify("VisualOcean service stopped", "info");
      } else if (choice.startsWith("Start")) {
        await bridge.callTool("vo_v6_app_control", { action: "set_service", enabled: true, warm: true });
        syncStatus(ctx);
        ctx.ui.notify("VisualOcean service started and warmed", "info");
      } else if (choice.startsWith("Switch Character")) {
        const list = await bridge.callTool("vo_v6_list_characters", {});
        const names = (list?.characters || []).map((c: any) => String(c.character));
        if (!names.length) {
          ctx.ui.notify("No character bundles found. Install one under characters_v6/ and retry.", "warning");
          return;
        }
        const picked = await ctx.ui.select("Select VisualOcean V6 Character Bundle", names);
        if (picked) {
          await bridge.callTool("vo_v6_app_control", { action: "set_character", character: picked, warm: true });
          syncStatus(ctx);
          ctx.ui.notify(`Switched to ${picked}`, "info");
        }
      } else if (choice.startsWith("Switch V6.4")) {
        const picked = await ctx.ui.select("Select V6.4 Creator Mode", [
          "auto · Auto (Pro on V6.4 bundles)",
          "off · OFF (Silent baseline)",
          "standard · STD (Forward 6-step, no critique)",
          "pro · PRO (6-step + critique + Regression Brake)",
          "promax · ProMAX (100% · SAM2 decomposition + emergent HUD)",
          "promaaaaaax · ProMAAAAAAX (100% · Foveated 3-band elastic gate)",
          "promaaaaaaaaaax_no_mercy · PRO MAAAAAAAAAAX No Mercy (100% · Hard rules)",
        ]);
        if (picked) {
          const modeId = picked.split(" ")[0];
          const ctrlPayload: Record<string, unknown> = { action: "set_creator_mode", creator_mode: modeId };
          if (modeId === "promax" || modeId === "promaaaaaax" || modeId === "promaaaaaaaaaax_no_mercy") {
            ctrlPayload.strength = 100;
          }
          await bridge.callTool("vo_v6_app_control", ctrlPayload);
          syncStatus(ctx);
          ctx.ui.notify(`V6.4 creator mode set to ${modeId}`, "info");
        }
      } else if (choice.startsWith("Adjust")) {
        const picked = await ctx.ui.select("Select Interference Strength (non-coercive)", ["0% Silent", "30% Light", "60% Resonance", "90% Deep"]);
        if (picked) {
          const val = parseInt(picked, 10);
          await bridge.callTool("vo_v6_app_control", { action: "set_strength", strength: val });
          syncStatus(ctx);
          ctx.ui.notify(`Interference strength set to ${val}%`, "info");
        }
      } else if (choice.startsWith("Switch HDR")) {
        const picked = await ctx.ui.select("Select HDR Dynamic Range Mode", [
          "auto · Automatic (recommended: activates HDR for night/fire/backlit scenes)",
          "on · Force HDR (deep shadows & high key-to-ambient contrast)",
          "off · Disable HDR (standard balanced SDR lighting)",
        ]);
        if (picked) {
          const mode = picked.startsWith("on") ? "on" : picked.startsWith("off") ? "off" : "auto";
          await bridge.callTool("vo_v6_app_control", { action: "set_hdr_mode", hdr_mode: mode });
          syncStatus(ctx);
          ctx.ui.notify(`HDR mode set to ${mode.toUpperCase()}`, "info");
        }
      }
    },
  });
}
