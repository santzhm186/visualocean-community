import fs from "node:fs";
import { resolveRuntime, stateDirectory } from "./runtime.js";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Schema from "@deepseek-ai/schemastery";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { VisualOceanV6McpClient } from "./mcp-client.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(__dirname, "..");
const CLIENT_BUNDLE_PATH = path.join(__dirname, "client.js");
const SKILL_MD_PATH = path.join(PLUGIN_ROOT, "skill", "SKILL.md");

export const name = "dsh-visual-ocean";
export const inject = ["tools"];

export const Config = Schema.object({
  alpha11Root: Schema.string()
    .default("")
    .description("VisualOcean V6.2.1 repository root (containing v6/visualocean_v6_mcp.py and characters_v6/)."),
  pythonPath: Schema.string()
    .default("")
    .description("Python executable for VisualOcean V6.2.1 MCP (runs purely on CPU without competing for LLM VRAM)."),
  prewarmMcp: Schema.boolean()
    .default(true)
    .description("Auto-start pure-CPU VisualOcean V6.2.1 service in the background on plugin load."),
});

function readRequestBody(req, maxBytes = 8 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on("data", (c) => {
      total += c.length;
      if (total > maxBytes) {
        reject(new Error("Request body too large"));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      if (!raw.trim()) return resolve({});
      try { resolve(JSON.parse(raw)); } catch (err) { reject(new Error(`Invalid JSON body: ${err.message}`)); }
    });
    req.on("error", reject);
  });
}

function sendJson(res, status, data) {
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(JSON.stringify(data, null, 2));
}

function readSharedSettingsFallback() {
  const p = path.join(stateDirectory(), "runtime_settings.json");
  try {
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return { enabled: true, active_character: "", interference_strength: 60, hdr_mode: "auto" };
  }
}

export function apply(ctx, rawConfig = {}) {
  const cfg = typeof Config === "function" ? Config(rawConfig) : rawConfig;
  const logger = ctx.logger?.("visual-ocean") || console;

  const runtime = resolveRuntime(cfg);

  const mcp = new VisualOceanV6McpClient({
    pythonPath: runtime.pythonPath,
    alpha11Root: runtime.alpha11Root,
    logger,
  });

  const sseClients = new Set();
  const broadcastEvent = (eventName, payload = {}) => {
    const wire = `event: ${eventName}\ndata: ${JSON.stringify({ event: eventName, ts: Date.now() / 1000, ...payload })}\n\n`;
    for (const res of sseClients) {
      try { res.write(wire); } catch { sseClients.delete(res); }
    }
  };

  const disposers = [];

  if (cfg.prewarmMcp !== false && readSharedSettingsFallback().enabled !== false) {
    mcp.ensureStarted()
      .then((info) => {
        logger.info?.(`[visual-ocean] V6.2.1 MCP ready in ${info.bootSec}s (${info.toolCount} tools)`);
        broadcastEvent("state-changed", { ready: true });
      })
      .catch((err) => logger.warn?.(`[visual-ocean] prewarm skipped: ${err.message}`));
  }

  // 1. Non-coercive V6.2.1 System Prompt & Skill Registration
  const sp = ctx.get("systemPrompt");
  if (sp && typeof sp.register === "function") {
    disposers.push(
      sp.register({
        id: "dsh-visual-ocean-v62",
        priority: 45,
        text: () => {
          const st = readSharedSettingsFallback();
          if (!st.enabled || Number(st.interference_strength) === 0) {
            return "[忆海 VisualOcean V6.2.1 当前处于休眠/0%静默态，请自由创作。]";
          }
          const hdrLabel = st.hdr_mode === "on" ? "HDR开" : st.hdr_mode === "off" ? "HDR关" : "HDR自动";
          return [
            `[忆海 VisualOcean V6.2.1 已就绪 | 当前角色包=${st.active_character || "自动选择"} | 干涉强度=${st.interference_strength}% | 高动态光比=${hdrLabel} (无硬绑定、无强迫词)]`,
            "进行 3D / 2D Canvas / SVG / 像素游戏或交互视觉创作时，可自然借助忆海 V6.2.1 工具流：",
            "1. `vo_v6_conceive`：第 0 拍零原图记忆唤起（默认返回色板与 PBR 基线，多模块装配时传 compact=false 获取接口契约）。",
            "2. `vo_v6_recall_entity` / `vo_v6_spatial_prior`：思考中按需拉取任意物体材质或长椅与树多峰空间直觉。",
            "3. `vo_v6_layer_step_recall`：层间读取上一层可见代码，流式补充下一层增量记忆。",
            "4. `vo_v6_assemble` / `vo_v6_reflect`：单闭包 ABI 离线装配与纯 CPU 审美反思（保留 A/B 两版交由用户抉择）。",
          ].join("\n");
        },
      })
    );
  }

  const skillsSvc = ctx.get("skills");
  if (skillsSvc && typeof skillsSvc.register === "function" && fs.existsSync(SKILL_MD_PATH)) {
    try {
      const off = skillsSvc.register({
        id: "visual-ocean-v62",
        name: "忆海 VisualOcean V6.2.1 活态视觉记忆工作流",
        description: "纯 CPU 零原图 V6.2.1 记忆海：动态契约、单闭包 ABI、思考中按需拉取、层间增量检索与用户主导双轮软缓冲。",
        content: fs.readFileSync(SKILL_MD_PATH, "utf8"),
      });
      if (typeof off === "function") disposers.push(off);
    } catch {}
  }

  // 2. Native DSH Tools mirroring VisualOcean V6.2.1 MCP
  const jsonOutput = () => ({
    schema: { type: "json" },
    render: (_args, value) => [{ type: "text", text: JSON.stringify(value) }],
  });

  const toolsToRegister = [
    defineTool({
      name: "vo_v6_list_characters",
      description: "列出全部 VisualOcean V6.2.1 密封角色包及当前侧栏设置（开关、角色、干涉强度）。",
      parameters: {},
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute() { return mcp.callTool("vo_v6_list_characters", {}, 60000); },
    }),
    defineTool({
      name: "vo_v6_conceive",
      description: "默认返回色板、光照和材质提示。传 compact=false 可获取装配与反思使用的完整蓝图及动态接口契约。",
      parameters: {
        task_prompt: { type: "string", required: true, description: "创作任务描述" },
        character: { type: "string", description: "可选角色包 ID（省略则使用侧栏当前角色）" },
        modality: { type: "string", enum: ["three", "canvas", "svg", "pixel", "web"], description: "目标模态" },
        compact: { type: "boolean", description: "默认 true。要获取 interface_schema、scene_params 和 v6_blueprint，请传 false。" },
        core_scene_query: { type: "string", description: "可选核心场景描述" },
        max_entities: { type: "number", description: "实体数上限，默认 8" },
        max_layers: { type: "number", description: "层数上限，默认 5" },
        strength: { type: "number", description: "可选干涉强度 0..100（省略则使用侧栏变阻器）" },
        hdr_mode: { type: "string", enum: ["auto", "on", "off"], description: "可选高动态光比模式：auto(自动识别)/on(强制开启)/off(关闭)" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args) {
        const res = await mcp.callTool("vo_v6_conceive", args, 120000);
        broadcastEvent("state-changed", { kind: "conceive" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_recall_entity",
      description: "查询当前角色对某个物体/材质的色板、PBR 与共现记忆。",
      parameters: {
        phrase: { type: "string", required: true, description: "待回忆的物体或材质短语" },
        character: { type: "string", description: "可选角色包 ID" },
        include_neighbors: { type: "boolean", description: "默认包括共现邻居" },
        top_k: { type: "number", description: "返回条数，默认 3" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args) {
        const res = await mcp.callTool("vo_v6_recall_entity", args, 60000);
        broadcastEvent("state-changed", { kind: "recall_entity" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_spatial_prior",
      description: "思考中按需查询长椅与树多峰 3D 空间分布与防穿模空谷。",
      parameters: {
        subject_phrase: { type: "string", required: true, description: "主体短语" },
        target_phrase: { type: "string", required: true, description: "目标物短语" },
        character: { type: "string", description: "可选角色包 ID" },
        rel_kind: { type: "string", enum: ["subject_relative", "parent_attachment"], description: "关系类型" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args) {
        const res = await mcp.callTool("vo_v6_spatial_prior", args, 60000);
        broadcastEvent("state-changed", { kind: "spatial_prior" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_layer_step_recall",
      description: "层间增量检索注入：读取上一层可见代码，流式补充下一层不重复的实体与空间记忆。",
      parameters: {
        completed_role: { type: "string", required: true, description: "刚完成的层角色" },
        next_role: { type: "string", required: true, description: "下一层角色" },
        completed_layer_output: { type: "string", required: true, description: "刚完成层的可见代码或摘要" },
        character: { type: "string", description: "可选角色包 ID" },
        max_new_entities: { type: "number", description: "新增实体数上限，默认 4" },
        already_injected_pids: {
          type: "array",
          items: { type: "number" },
          description: "已注入实体 PID 列表",
        },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args) {
        const res = await mcp.callTool("vo_v6_layer_step_recall", args, 60000);
        broadcastEvent("state-changed", { kind: "layer_delta" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_assemble",
      description: "可选多模块装配器（仅用于显式单闭包多模块管线；直接写单文件 HTML 时无需调用）。",
      parameters: {
        modality: { type: "string", required: true, enum: ["three", "canvas", "svg", "pixel"], description: "目标模态" },
        task_prompt: { type: "string", required: true, description: "任务描述" },
        interface_schema: {
          type: "object",
          required: true,
          additionalProperties: true,
          description: "来自 vo_v6_conceive(compact=false) 的动态接口契约对象",
        },
        modules: {
          type: "array",
          required: true,
          items: {
            type: "object",
            properties: {
              id: { type: "string" },
              role: { type: "string" },
              layer: { type: "number" },
              code: { type: "string" },
            },
            additionalProperties: true,
          },
          description: "单闭包模块列表",
        },
        out_html: { type: "string", required: true, description: "输出 HTML 绝对路径" },
        scene_params: {
          type: "object",
          additionalProperties: true,
          description: "可选场景参数对象",
        },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => false,
      async execute(args) {
        return mcp.callTool("vo_v6_assemble", args, 60000);
      },
    }),
    defineTool({
      name: "vo_v6_reflect",
      description: "纯 CPU 7 眼 + B-Chain 审美反思，返回客观 Gap 与无 MUST 引导（保留 A/B 交由用户抉择）。",
      parameters: {
        image_path: { type: "string", required: true, description: "渲染图路径" },
        task_prompt: { type: "string", required: true, description: "任务描述" },
        v6_blueprint: {
          type: "object",
          additionalProperties: true,
          description: "来自 vo_v6_conceive(compact=false) 的蓝图，省略时使用最近一次结果",
        },
        character: { type: "string", description: "可选角色包 ID" },
        round_idx: { type: "number", description: "当前轮次（默认 1）" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args) {
        const res = await mcp.callTool("vo_v6_reflect", args, 120000);
        broadcastEvent("state-changed", { kind: "reflect" });
        return res;
      },
    }),
  ];

  const toolsSvc = ctx.get("tools");
  if (toolsSvc && typeof toolsSvc.register === "function") {
    for (const tool of toolsToRegister) {
      try {
        const off = toolsSvc.register(tool);
        if (typeof off === "function") disposers.push(off);
      } catch (err) {
        logger.warn?.(`[visual-ocean] tool register failed (${tool.name}): ${err.message}`);
      }
    }
  }

  // 3. Web Server Routes: Client Bundle + Control REST + SSE + Streamable HTTP MCP
  ctx.inject(["webServer"], (webbed) => {
    const web = webbed.get("webServer");
    if (!web || typeof web.register !== "function") return;

    const unregisterClient = web.register("/visual-ocean/client.js", (_req, res) => {
      try {
        res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8", "Cache-Control": "no-store" });
        res.end(fs.readFileSync(CLIENT_BUNDLE_PATH, "utf8"));
      } catch (err) {
        sendJson(res, 500, { error: err.message });
      }
    });

    const unregisterApi = web.register("/visual-ocean/", async (req, res) => {
      const urlObj = new URL(req.url || "/", "http://127.0.0.1");
      const subPath = urlObj.pathname.replace(/^\/visual-ocean\//, "");

      if (subPath === "mcp") {
        if (req.method === "GET") {
          return sendJson(res, 200, {
            name: "visualocean-v62-mcp",
            version: "6.2.1",
            protocolVersion: "2024-11-05",
            transport: "http-jsonrpc",
            endpoint: "/visual-ocean/mcp",
            ready: mcp.isReady,
            tools: mcp.cachedTools.map((t) => t.name),
          });
        }
        if (req.method === "POST") {
          try {
            const rpcReq = await readRequestBody(req);
            const rpcResp = await mcp.forwardJsonRpc(rpcReq, 180000);
            if (rpcResp === null) {
              res.writeHead(202, { "Cache-Control": "no-store" });
              return res.end();
            }
            return sendJson(res, 200, rpcResp);
          } catch (err) {
            return sendJson(res, 500, { jsonrpc: "2.0", id: null, error: { code: -32000, message: err.message } });
          }
        }
      }

      if (subPath === "api/events" && req.method === "GET") {
        res.writeHead(200, {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache",
          Connection: "keep-alive",
        });
        res.write(`event: connected\ndata: ${JSON.stringify({ ok: true, mcpReady: mcp.isReady })}\n\n`);
        sseClients.add(res);
        const ka = setInterval(() => {
          try { res.write(": keepalive\n\n"); } catch { clearInterval(ka); sseClients.delete(res); }
        }, 20000);
        req.on("close", () => { clearInterval(ka); sseClients.delete(res); });
        return;
      }

      try {
        if (subPath === "api/state" && req.method === "GET") {
          if (!mcp.isReady) {
            return sendJson(res, 200, {
              ok: true,
              version: "6.2.1",
              device: "cpu",
              processRunning: false,
              settings: readSharedSettingsFallback(),
              warmed_characters: [],
              characters: [],
              recent_events: [],
            });
          }
          const snap = await mcp.callTool("vo_v6_app_control", { action: "get_state" }, 30000);
          return sendJson(res, 200, { ...snap, processRunning: true });
        }

        if (subPath === "api/control" && req.method === "POST") {
          const body = await readRequestBody(req);
          if (body.action === "set_service" && body.enabled === false) {
            await mcp.callTool("vo_v6_app_control", { action: "set_service", enabled: false }, 15000);
            await mcp.stopProcess();
            broadcastEvent("state-changed", { enabled: false });
            return sendJson(res, 200, {
              ok: true,
              version: "6.2.1",
              device: "cpu",
              processRunning: false,
              settings: readSharedSettingsFallback(),
              warmed_characters: [],
              characters: [],
              recent_events: [],
            });
          }
          await mcp.ensureStarted();
          const snap = await mcp.callTool("vo_v6_app_control", body, 120000);
          broadcastEvent("state-changed", { action: body.action || "control" });
          return sendJson(res, 200, { ...snap, processRunning: true });
        }

        return sendJson(res, 404, { error: `Unknown route: ${subPath}` });
      } catch (err) {
        return sendJson(res, 500, { ok: false, error: err.message });
      }
    });

    disposers.push(() => {
      try { unregisterClient?.(); } catch {}
      try { unregisterApi?.(); } catch {}
    });
  });

  if (typeof ctx.on === "function") {
    ctx.on("dispose", () => {
      for (const off of disposers.reverse()) { try { off?.(); } catch {} }
      for (const res of sseClients) { try { res.end(); } catch {} }
      sseClients.clear();
      mcp.dispose().catch(() => {});
    });
  }
}
