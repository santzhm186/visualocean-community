import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { registerWebRoute, resolveRuntime, sessionWorkspace, workspaceClients } from "../lib/runtime.js";
import { VisualOceanV6McpClient } from "../lib/mcp-client.js";

function withState(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "visualocean-dsh-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return { VISUALOCEAN_DATA_DIR: dir };
}

test("source checkout uses the correct .venv for this platform", (t) => {
  const resolved = resolveRuntime({}, withState(t));
  const root = path.resolve(fileURLToPath(new URL("../../../", import.meta.url)));
  assert.equal(resolved.alpha11Root, root);
  const suffix = process.platform === "win32" ? "Scripts/python.exe" : "bin/python";
  assert.equal(resolved.pythonPath, path.join(root, ".venv", suffix));
});

test("installed package reads the saved paths and handles overrides", (t) => {
  const env = withState(t);
  const dir = env.VISUALOCEAN_DATA_DIR;
  const saved = { alpha11Root: path.join(dir, "源 码"), pythonPath: path.join(dir, "custom python") };
  fs.writeFileSync(path.join(dir, "dsh.json"), JSON.stringify(saved));
  assert.deepEqual(resolveRuntime({}, env), saved);
  const other = path.join(dir, "other");
  env.VISUALOCEAN_ROOT = other;
  const runtime = resolveRuntime({}, env);
  assert.equal(runtime.alpha11Root, other);
  assert.ok(runtime.pythonPath.startsWith(path.join(other, ".venv")));
  env.VISUALOCEAN_PYTHON = path.join(dir, "override");
  assert.equal(resolveRuntime({}, env).pythonPath, env.VISUALOCEAN_PYTHON);
  assert.deepEqual(resolveRuntime(saved, env), saved);
  const withMirror = { ...saved, hfEndpoint: "https://hf-mirror.com" };
  fs.writeFileSync(path.join(dir, "dsh.json"), JSON.stringify(withMirror));
  assert.equal(resolveRuntime({}, { VISUALOCEAN_DATA_DIR: dir }).hfEndpoint, "https://hf-mirror.com");
});

test("registerWebRoute uses DSH 0.2.2 prefix route descriptor with legacy fallback", () => {
  const calls = [];
  const modernWeb = {
    register(route) {
      calls.push(route);
      return () => {};
    },
  };
  const fn = () => {};
  registerWebRoute(modernWeb, "/visual-ocean/", fn);
  assert.deepEqual(calls, [{ kind: "prefix", path: "/visual-ocean", handler: fn }]);

  const legacyCalls = [];
  const legacyWeb = {
    register(arg1, arg2) {
      if (typeof arg1 !== "string") throw new TypeError("expected string path");
      legacyCalls.push([arg1, arg2]);
      return () => {};
    },
  };
  registerWebRoute(legacyWeb, "/visual-ocean", fn);
  assert.deepEqual(legacyCalls, [["/visual-ocean/", fn]]);
});

test("an invalid Python path fails before spawn", async (t) => {
  const env = withState(t);
  const mcp = new VisualOceanV6McpClient({ pythonPath: path.join(env.VISUALOCEAN_DATA_DIR, "missing") });
  await assert.rejects(mcp.ensureStarted(), /Python/);
  assert.equal(mcp.isReady, false);
});

test("VisualOceanV6McpClient captures host workspaceDir for safe reflect I/O", (t) => {
  const env = withState(t);
  const ws = path.join(env.VISUALOCEAN_DATA_DIR, "user-project");
  const mcp = new VisualOceanV6McpClient({
    pythonPath: path.join(env.VISUALOCEAN_DATA_DIR, "missing"),
    alpha11Root: env.VISUALOCEAN_DATA_DIR,
    workspaceDir: ws,
  });
  assert.equal(mcp.workspaceDir, path.resolve(ws));
});

test("native and forwarded file arguments resolve against the project, not the checkout", async (t) => {
  const root = withState(t).VISUALOCEAN_DATA_DIR;
  const cwd = path.join(root, "项目 A");
  const client = new VisualOceanV6McpClient({ alpha11Root: root, workspaceDir: cwd });
  client.ensureStarted = async () => {};
  client._sendRaw = async ({ params }) => ({ result: { structuredContent: params.arguments } });
  const absolute = path.join(root, "external.css");
  const args = { image_path: "view.png", code_paths: [".", "src/theme.css", absolute], task_prompt: "view.png" };
  const expected = { image_path: path.join(cwd, "view.png"), code_paths: [cwd, path.join(cwd, "src/theme.css"), absolute], task_prompt: "view.png" };
  assert.deepEqual(await client.callTool("vo_v6_reflect", args), expected);
  const rpc = await client.forwardJsonRpc({ id: 42, method: "tools/call", params: { name: "vo_v6_reflect", arguments: args } });
  assert.deepEqual(rpc.result.structuredContent, expected);
  assert.equal(args.code_paths[0], ".");
  assert.deepEqual(await client.callTool("vo_v6_conceive", { tokens_out_path: "tokens.json", session_dir: "v64_buf" }),
    { tokens_out_path: path.join(cwd, "tokens.json"), session_dir: path.join(cwd, "v64_buf") });
  assert.deepEqual(await client.callTool("vo_v6_assemble", { out_html: "web/index.html" }),
    { out_html: path.join(cwd, "web/index.html") });
});

test("DSH resolves live session directories and keeps concurrent projects separate", async (t) => {
  const root = withState(t).VISUALOCEAN_DATA_DIR;
  const a = path.join(root, "project-a"), b = path.join(root, "project-b");
  const ctx = { get: () => ({ ensure: async (agent) => agent.session.cwd }) };
  assert.equal(await sessionWorkspace(ctx, { agent: { session: { cwd: a } } }), a);
  await assert.rejects(sessionWorkspace(ctx, { agent: { session: { cwd: "." } } }), /absolute/);
  const disposed = [];
  const create = (workspaceDir) => ({
    workspaceDir,
    async callTool(wait) { await wait; return workspaceDir; },
    async dispose() { disposed.push(workspaceDir); },
  });
  const clients = workspaceClients(create(root), create);
  let release;
  const pending = clients.call(a, new Promise((done) => { release = done; }));
  assert.equal(await clients.call(b), b);
  assert.deepEqual(disposed, []);
  release();
  assert.equal(await pending, a);
  assert.deepEqual(disposed, [b]);
  await clients.clear();
  assert.deepEqual(disposed, [b, a]);
});

test("plugin manifest, prompt rules, and skill align on 6.4.0 and V6.4 creator engine governance", () => {
  const pluginRoot = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
  const pkg = JSON.parse(fs.readFileSync(path.join(pluginRoot, "package.json"), "utf8"));
  const indexSrc = fs.readFileSync(path.join(pluginRoot, "lib", "index.js"), "utf8");
  const clientSrc = fs.readFileSync(path.join(pluginRoot, "lib", "client.js"), "utf8");
  const skillSrc = fs.readFileSync(path.join(pluginRoot, "skill", "SKILL.md"), "utf8");
  const readmeSrc = fs.readFileSync(path.join(pluginRoot, "README.md"), "utf8");
  assert.equal(pkg.version, "6.4.0");
  assert.equal(pkg.visualoceanVersion, "6.4.0");
  assert.match(indexSrc, /vo_v6_decompose_archetype/);
  assert.match(indexSrc, /session_dir/);
  assert.match(indexSrc, /多文件工程色彩一致性/);
  assert.match(indexSrc, /切勿提前脑补用户未指定的风格词/);
  assert.match(indexSrc, /严禁品牌名泄漏/);
  assert.match(clientSrc, /promaaaaaaaaaax_no_mercy/);
  assert.match(skillSrc, /6\.4\.0/);
  assert.match(skillSrc, /共享主题或常量模块/);
  assert.match(readmeSrc, /6\.4\.0/);
  assert.doesNotMatch(readmeSrc, /6\.2\.3/);
});

test("DSH system prompt enforces OFF silence and strict Standard/Pro double-blind parity", async () => {
  const indexSrc = fs.readFileSync(path.resolve(fileURLToPath(new URL("../lib/index.js", import.meta.url))), "utf8");
  // Extract pure renderSystemPromptFromSettings without requiring host peer deps
  const match = indexSrc.match(/export function renderSystemPromptFromSettings\(st\)\s*\{[\s\S]*?\n\}/);
  assert.ok(match, "renderSystemPromptFromSettings must be exported");
  const fn = new Function("st", match[0].replace(/^export function renderSystemPromptFromSettings\(st\)\s*\{/, "").replace(/\}$/, ""));
  assert.equal(fn({ enabled: false, active_character: "B1_27yr_V6.4", interference_strength: 60, creator_mode: "pro" }), "");
  assert.equal(fn({ enabled: true, active_character: "B1_27yr_V6.4", interference_strength: 0, creator_mode: "pro" }), "");
  assert.equal(fn({ enabled: true, active_character: "B1_27yr_V6.4", interference_strength: 60, creator_mode: "off" }), "");
  const pStd = fn({ enabled: true, active_character: "B1_27yr_V6.4", interference_strength: 80, creator_mode: "standard", hdr_mode: "auto" });
  const pPro = fn({ enabled: true, active_character: "B1_27yr_V6.4", interference_strength: 80, creator_mode: "pro", hdr_mode: "auto" });
  assert.equal(pStd, pPro, "Standard and Pro system prompts must be strictly identical for double-blind parity");
  assert.doesNotMatch(pStd, /档位=standard|档位=pro/);
  const pNm = fn({ enabled: true, active_character: "B1_27yr_V6.4", interference_strength: 100, creator_mode: "promaaaaaaaaaax_no_mercy", hdr_mode: "auto" });
  assert.match(pNm, /No Mercy/);
});

test("stdio serves the public MCP contract", { skip: process.env.VISUALOCEAN_TEST_MCP !== "1" }, async (t) => {
  const env = withState(t);
  const old = process.env.VISUALOCEAN_DATA_DIR;
  process.env.VISUALOCEAN_DATA_DIR = env.VISUALOCEAN_DATA_DIR;
  const client = new VisualOceanV6McpClient(resolveRuntime());
  try {
    const ready = await client.ensureStarted();
    assert.match(String(ready.serverInfo.version), /^6\.4\./);
    const schemas = Object.fromEntries(client.cachedTools.map((tool) => [tool.name, tool.inputSchema]));
    assert.equal(schemas.vo_v6_conceive.properties.compact.default, true);
    assert.equal(schemas.vo_v6_assemble.required.includes("scene_params"), false);
    const { characters } = await client.callTool("vo_v6_list_characters");
    assert.ok(Array.isArray(characters));
    const state = await client.callTool("vo_v6_app_control", { action: "get_state" });
    if (characters.length) assert.ok(characters.some((c) => c.character === state.settings.active_character));
  } finally {
    await client.dispose();
    if (old === undefined) delete process.env.VISUALOCEAN_DATA_DIR;
    else process.env.VISUALOCEAN_DATA_DIR = old;
  }
});
