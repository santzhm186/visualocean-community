import fs from "node:fs";
import { registerWebRoute, resolveRuntime, sessionWorkspace, stateDirectory, workspaceClients } from "./runtime.js";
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
    .description("VisualOcean 6.4.0 repository root (containing v6/visualocean_v6_mcp.py and characters_v6/)."),
  pythonPath: Schema.string()
    .default("")
    .description("Python executable for VisualOcean 6.4.0 MCP (runs purely on CPU without competing for LLM VRAM)."),
  prewarmMcp: Schema.boolean()
    .default(true)
    .description("Auto-start pure-CPU VisualOcean 6.4.0 service in the background on plugin load."),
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
    return { enabled: true, active_character: "", interference_strength: 60, hdr_mode: "auto", creator_mode: "auto" };
  }
}

export function renderSystemPromptFromSettings(st) {
  if (!st || !st.enabled || Number(st.interference_strength) === 0 || st.creator_mode === "off") {
    return "";
  }
  const hdrLabel = st.hdr_mode === "on" ? "HDR开" : st.hdr_mode === "off" ? "HDR关" : "HDR自动";
  const rawMode = String(st.creator_mode || "auto");
  const isNoMercy = rawMode === "promaaaaaaaaaax_no_mercy";
  // Double-blind isolation: expose identical neutral mode label to the model for `standard` and `pro`
  const visibleMode = (rawMode === "standard" || rawMode === "pro") ? "v64_creator" : rawMode;
  const headerLine = isNoMercy
    ? `[忆海 VisualOcean 6.4.0 · PRO MAAAAAAAAAAX No Mercy 硬规则模式已启用 | 角色=${st.active_character || "自动选择"} | 强度=${st.interference_strength}% | 光比=${hdrLabel}（用户已授权硬规则门禁，交付前必须满足 vo_v6_reflect 全部阻塞项）]`
    : `[忆海 VisualOcean 6.4.0 已就绪 | 角色=${st.active_character || "自动选择"} | 档位=${visibleMode} | 强度=${st.interference_strength}% | 光比=${hdrLabel}（仅供参考，不强迫）]`;
  return [
    headerLine,
    "进行网页前端、3D、2D Canvas、SVG、Godot/游戏引擎或视觉场景创作时，按以下六步创作者流程调用工具：",
    "1. `vo_v6_conceive`：开始设计前先调用（在预设任何视觉风格前调用；查询参数只传用户原始客观题材与功能描述，切勿提前脑补用户未指定的风格词或默认霓虹/青橙配色），获取六步冻结计划（先 3D/2D 构图、再白模/PBR、再 P7 多峰光照含 `alternative_peaks`、最后色板与可读 `design_tokens`；在 ProMAX/ProMAAAAAAX/No Mercy 下还会附带结构蓝图、三频段空间频率谱，并在交互/游戏场景下按记忆自发提供 HUD 布局）。多模块用不同角色时可传 `scope` 隔离。",
    "2. `vo_v6_decompose_archetype` / `vo_v6_recall_entity` / `vo_v6_spatial_prior`：对关键建筑、主体、道具或场景结构做七眼 SAM2 层级骨架拆解，或按需查询具体物体/材质配色粗糙度与 3D 相对位置分布。",
    "3. `vo_v6_layer_step_recall`：分阶段或分层构建场景时，传入上一层的可见代码或摘要，补充下一层尚未覆盖的视觉细节。",
    "4. `vo_v6_reflect`：生成后传入单视图渲染截图 `image_path` 和/或源码目录 `code_paths`，做画面光色构图/三频段微纹理/局部微距与通用代码色差评估（含纯分数退步刹车与 2D HUD 自动遮罩；若 `needs_revision` 为 true，针对短板继续修复复审；修改用户已有文件前先征询用户）。",
    "5. 多文件工程色彩一致性：若项目包含多个代码、着色器或场景文件（如 Godot、多组件前端工程等），请尽早将 `vo_v6_conceive` 返回的主色板与 `design_tokens`（高对比文字色、强调色与状态信号色）、明暗曝光及材质基调写入共享主题或常量模块（切勿用模型自带的默认青橙/霓虹模板色替换），供世界场景、UI/HUD 与特效统一复用；单文件作品可直接使用 `design_tokens`，无需额外拆分主题文件。",
    "6. 严禁品牌名泄漏：忆海（VisualOcean）仅是幕后视觉参考工具；除非用户明确要求，切勿将“忆海”、“VisualOcean”或角色包 ID 写入成品的品牌名、页面标题、界面文案或虚构作者/乐队名中。",
  ].join("\n");
}

export function apply(ctx, rawConfig = {}) {
  const cfg = typeof Config === "function" ? Config(rawConfig) : rawConfig;
  const logger = ctx.logger?.("visual-ocean") || console;

  const runtime = resolveRuntime(cfg);

  const createClient = (workspaceDir) => new VisualOceanV6McpClient({ ...runtime, workspaceDir, logger });
  const mcp = createClient(process.cwd());
  const projects = workspaceClients(mcp, createClient);
  const callProjectTool = async (exec, ...args) => projects.call(await sessionWorkspace(ctx, exec), ...args);

  const sseClients = new Set();
  const broadcastEvent = (eventName, payload = {}) => {
    const wire = `event: ${eventName}\ndata: ${JSON.stringify({ event: eventName, ts: Date.now() / 1000, ...payload })}\n\n`;
    for (const res of sseClients) {
      try { res.write(wire); } catch { sseClients.delete(res); }
    }
  };

  const disposers = [];

  if (cfg.prewarmMcp !== false) {
    const bootSt = readSharedSettingsFallback();
    if (bootSt.enabled !== false && bootSt.creator_mode !== "off" && Number(bootSt.interference_strength ?? 60) > 0) {
      mcp.ensureStarted()
        .then((info) => {
          logger.info?.(`[visual-ocean] V6.4.0 MCP ready in ${info.bootSec}s (${info.toolCount} tools)`);
          broadcastEvent("state-changed", { ready: true });
        })
        .catch((err) => logger.warn?.(`[visual-ocean] prewarm skipped: ${err.message}`));
    }
  }

  // 1. V6.4.0 System Prompt & Skill Registration
  const renderSystemPrompt = () => renderSystemPromptFromSettings(readSharedSettingsFallback());
  const registerSystemPrompt = (targetCtx) => {
    const sp = targetCtx?.get?.("systemPrompt");
    if (!sp) return () => {};
    if (typeof sp.section === "function") {
      return sp.section({ name: "dsh-visual-ocean-v62", order: 45, text: renderSystemPrompt });
    }
    if (typeof sp.register === "function") {
      return sp.register({ id: "dsh-visual-ocean-v62", priority: 45, text: renderSystemPrompt });
    }
    return () => {};
  };
  if (typeof ctx.inject === "function") {
    ctx.inject(["systemPrompt"], (prompted) => {
      const off = registerSystemPrompt(prompted);
      if (typeof off === "function") {
        if (typeof prompted.effect === "function") prompted.effect(() => () => { try { off(); } catch {} });
        else disposers.push(off);
      }
    });
  } else {
    const off = registerSystemPrompt(ctx);
    if (typeof off === "function") disposers.push(off);
  }

  const skillsSvc = ctx.get("skills");
  if (skillsSvc && typeof skillsSvc.register === "function" && fs.existsSync(SKILL_MD_PATH)) {
    try {
      const off = skillsSvc.register({
        id: "visual-ocean-v64",
        name: "忆海 VisualOcean 6.4.0 视觉记忆工作流",
        description: "纯 CPU 本地七眼视觉记忆与 V6.4 创作者引擎：按需查询六步视觉计划、七眼骨架拆解、材质、空间分布与闭环截图评估。",
        content: fs.readFileSync(SKILL_MD_PATH, "utf8"),
      });
      if (typeof off === "function") disposers.push(off);
    } catch {}
  }

  // 2. Native DSH Tools mirroring VisualOcean V6.4.0 MCP (8 creation tools + 2 console tools = 10 MCP tools)
  const jsonOutput = () => ({
    schema: { type: "json" },
    render: (_args, value) => [{ type: "text", text: JSON.stringify(value) }],
  });

  const toolsToRegister = [
    defineTool({
      name: "vo_v6_list_characters",
      description: "列出已安装的 VisualOcean 角色包及当前侧栏设置（开关、角色、干涉强度与 HDR 模式）。",
      parameters: {},
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute() { return mcp.callTool("vo_v6_list_characters", {}, 60000); },
    }),
    defineTool({
      name: "vo_v6_conceive",
      description: "默认返回场景色板、高对比度可读 UI/HUD 语义色 `design_tokens`、光照与材质提示（多文件工程建议尽早将 `design_tokens` 与光比写入共享主题/常量模块以保持全局视觉统一）。传 compact=false 可获取装配与反思使用的完整蓝图及动态接口契约。",
      parameters: {
        task_prompt: { type: "string", required: true, description: "用户原始客观创作任务描述（仅保留用户提到的题材、环境与功能，切勿自行脑补未指定的风格词或默认配色）" },
        character: { type: "string", description: "可选角色包 ID（省略则使用侧栏当前角色）" },
        modality: { type: "string", enum: ["three", "canvas", "svg", "pixel", "web"], description: "目标模态" },
        compact: { type: "boolean", description: "默认 true。要获取 interface_schema、scene_params 和 v6_blueprint，请传 false。" },
        core_scene_query: { type: "string", description: "可选客观场景主干短语（仅含题材、环境与物理实体名词，不含预设风格或颜色形容词）" },
        max_entities: { type: "number", description: "实体数上限，默认 8" },
        max_layers: { type: "number", description: "层数上限，默认 5" },
        strength: { type: "number", description: "可选干涉强度 0..100（省略则使用侧栏变阻器）" },
        hdr_mode: { type: "string", enum: ["auto", "on", "off"], description: "可选高动态光比模式：auto(自动识别)/on(强制开启)/off(关闭)" },
        creator_mode: { type: "string", enum: ["auto", "off", "standard", "pro", "promax", "promaaaaaax"], description: "可选非硬规则 V6.4 创作引擎档位（省略则跟随侧栏设置；No Mercy 仅由用户在控制台显式开启）" },
        session_dir: { type: "string", description: "可选工作区或 ~/.visualocean 内目录路径，用于持久化 V6.4 思考缓冲与冻结印象档案" },
        max_critique_rounds: { type: "number", description: "可选内循环自审最大轮次（默认 2）" },
        scope: { type: "string", description: "可选模块作用域名称（如 'module-a'），用于多角色分模块隔离或并发会话防串色" },
        tokens_out_path: { type: "string", description: "可选工作区内 `.json` 路径，输出零品牌词的 W3C Design Tokens 文件（默认不覆盖已有文件）" },
        overwrite_tokens: { type: "boolean", description: "仅在用户确认更新已有 tokens 文件时传 true" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => false,
      async execute(args, exec) {
        const res = await callProjectTool(exec, "vo_v6_conceive", args, 120000);
        broadcastEvent("state-changed", { kind: "conceive" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_recall_entity",
      description: "查询当前或指定作用域角色对某个物体/材质的色板、PBR 与共现记忆。",
      parameters: {
        phrase: { type: "string", required: true, description: "待回忆的物体或材质短语" },
        character: { type: "string", description: "可选角色包 ID" },
        include_neighbors: { type: "boolean", description: "默认包括共现邻居" },
        top_k: { type: "number", description: "返回条数，默认 3" },
        scope: { type: "string", description: "可选模块作用域名称" },
        strength: { type: "number", description: "可选干涉强度 0..100" },
        expected_rev: { type: "string", description: "可选传入 conceive 返回的 rev 以检测中途设置变更" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const res = await callProjectTool(exec, "vo_v6_recall_entity", args, 60000);
        broadcastEvent("state-changed", { kind: "recall_entity" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_decompose_archetype",
      description: "V6.4 七眼骨架拆解：从角色七眼记忆与 SAM2 解剖层级查出目标建筑、主体、道具或结构的垂直分层、表面起伏子件、从属挂件与目标子网格数，避免单方块建模。",
      parameters: {
        phrase: { type: "string", required: true, description: "待拆解的 3D 物体、建筑、主体或道具客观名称" },
        character: { type: "string", description: "可选角色包 ID" },
        scope: { type: "string", description: "可选模块作用域名称" },
        strength: { type: "number", description: "可选干涉强度 0..100" },
        expected_rev: { type: "string", description: "可选传入 conceive 返回的 rev 以检测中途设置变更" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const res = await callProjectTool(exec, "vo_v6_decompose_archetype", args, 60000);
        broadcastEvent("state-changed", { kind: "decompose_archetype" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_spatial_prior",
      description: "查询两个物体之间的经验相对 3D 位置分布与防重叠间距，返回多组合理放置峰值。",
      parameters: {
        subject_phrase: { type: "string", required: true, description: "主体短语" },
        target_phrase: { type: "string", required: true, description: "目标物短语" },
        character: { type: "string", description: "可选角色包 ID" },
        rel_kind: { type: "string", enum: ["subject_relative", "parent_attachment"], description: "关系类型" },
        scope: { type: "string", description: "可选模块作用域名称" },
        strength: { type: "number", description: "可选干涉强度 0..100" },
        expected_rev: { type: "string", description: "可选传入 conceive 返回的 rev 以检测中途设置变更" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const res = await callProjectTool(exec, "vo_v6_spatial_prior", args, 60000);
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
        scope: { type: "string", description: "可选模块作用域名称" },
        strength: { type: "number", description: "可选干涉强度 0..100" },
        expected_rev: { type: "string", description: "可选传入 conceive 返回的 rev 以检测中途设置变更" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const res = await callProjectTool(exec, "vo_v6_layer_step_recall", args, 60000);
        broadcastEvent("state-changed", { kind: "layer_delta" });
        return res;
      },
    }),
    defineTool({
      name: "vo_v6_assemble",
      description: "可选多模块 HTML 装配器（仅在显式组合多个独立 JS 模块时使用；直接写单文件 HTML 时无需调用）。",
      parameters: {
        modality: { type: "string", required: true, enum: ["three", "canvas", "svg", "pixel"], description: "目标模态" },
        task_prompt: { type: "string", required: true, description: "任务描述" },
        interface_schema: {
          type: "object",
          required: true,
          additionalProperties: true,
          description: "来自 vo_v6_conceive(compact=false) 的接口契约对象",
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
          description: "待装配的模块列表",
        },
        out_html: { type: "string", required: true, description: "输出 HTML 路径（相对路径基于会话工作区）" },
        scene_params: {
          type: "object",
          additionalProperties: true,
          description: "可选场景参数对象",
        },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => false,
      async execute(args, exec) {
        return callProjectTool(exec, "vo_v6_assemble", args, 60000);
      },
    }),
    defineTool({
      name: "vo_v6_reflect",
      description: "在 CPU 上对照角色记忆评估单视图渲染截图（image_path）的光色构图，并/或在 OKLab 空间扫描工程代码文件（code_paths）检测偏离色板的默认霓虹色与跨作用域串色，返回非强迫改进建议。",
      parameters: {
        image_path: { type: "string", description: "可选渲染截图路径（传 image_path 和/或 code_paths）" },
        task_prompt: { type: "string", required: true, description: "任务描述" },
        code_paths: {
          type: "array",
          items: { type: "string" },
          description: "可选源码/着色器/样式文件或目录路径列表，用于通用色值一致性扫描",
        },
        v6_blueprint: {
          type: "object",
          additionalProperties: true,
          description: "来自 vo_v6_conceive(compact=false) 的蓝图，省略时使用当前作用域最近一次结果",
        },
        character: { type: "string", description: "可选角色包 ID" },
        round_idx: { type: "number", description: "当前轮次（默认 1）" },
        max_rounds: { type: "number", description: "可选最大反思轮次上限（Pro 默认 3，ProMAAAAAAX 默认 5，No Mercy 默认 6）" },
        scope: { type: "string", description: "可选模块作用域名称" },
        strength: { type: "number", description: "可选干涉强度 0..100" },
        expected_rev: { type: "string", description: "可选传入 conceive 返回的 rev 以检测中途设置变更" },
      },
      output: jsonOutput(),
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const res = await callProjectTool(exec, "vo_v6_reflect", args, 120000);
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

    const handleVisualOceanRoute = async (req, res) => {
      const urlObj = new URL(req.url || "/", "http://127.0.0.1");
      const subPath = urlObj.pathname.replace(/^\/visual-ocean\/?/, "");

      if (subPath === "client.js" && req.method === "GET") {
        try {
          res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8", "Cache-Control": "no-store" });
          res.end(fs.readFileSync(CLIENT_BUNDLE_PATH, "utf8"));
        } catch (err) {
          sendJson(res, 500, { error: err.message });
        }
        return;
      }

      if (subPath === "mcp") {
        if (req.method === "GET") {
          return sendJson(res, 200, {
            name: "visualocean-v64-mcp",
            version: "6.4.0",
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
              version: "6.4.0",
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
            if (mcp.isReady) {
              await mcp.callTool("vo_v6_app_control", { action: "set_service", enabled: false }, 15000).catch(() => {});
            } else {
              try {
                const st = readSharedSettingsFallback();
                const p = path.join(stateDirectory(), "runtime_settings.json");
                fs.mkdirSync(path.dirname(p), { recursive: true });
                fs.writeFileSync(p, JSON.stringify({ ...st, enabled: false, updated_at: Date.now() / 1000 }, null, 2), "utf8");
              } catch {}
            }
            await projects.clear();
            await mcp.stopProcess();
            broadcastEvent("state-changed", { enabled: false });
            return sendJson(res, 200, {
              ok: true,
              version: "6.4.0",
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
    };

    const unregisterApi = registerWebRoute(web, "/visual-ocean", handleVisualOceanRoute, logger);
    const cleanup = () => { try { unregisterApi?.(); } catch {} };
    if (typeof webbed.effect === "function") webbed.effect(() => cleanup);
    else disposers.push(cleanup);
  });

  if (typeof ctx.on === "function") {
    ctx.on("dispose", () => {
      for (const off of disposers.reverse()) { try { off?.(); } catch {} }
      for (const res of sseClients) { try { res.end(); } catch {} }
      sseClients.clear();
      projects.clear().catch(() => {});
      mcp.dispose().catch(() => {});
    });
  }
}
