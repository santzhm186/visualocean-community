import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { registerWebRoute, resolveRuntime } from "../lib/runtime.js";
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

test("plugin manifest, prompt rules, and skill align on 6.2.3.1 and multi-file dilution governance", () => {
  const pluginRoot = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
  const pkg = JSON.parse(fs.readFileSync(path.join(pluginRoot, "package.json"), "utf8"));
  const indexSrc = fs.readFileSync(path.join(pluginRoot, "lib", "index.js"), "utf8");
  const skillSrc = fs.readFileSync(path.join(pluginRoot, "skill", "SKILL.md"), "utf8");
  assert.equal(pkg.version, "6.2.3.1");
  assert.match(indexSrc, /多文件工程色彩一致性/);
  assert.match(indexSrc, /切勿提前脑补用户未指定的风格词/);
  assert.match(indexSrc, /严禁品牌名泄漏/);
  assert.match(skillSrc, /6\.2\.3\.1/);
  assert.match(skillSrc, /共享主题或常量模块/);
});

test("stdio serves the public MCP contract", { skip: process.env.VISUALOCEAN_TEST_MCP !== "1" }, async (t) => {
  const env = withState(t);
  const old = process.env.VISUALOCEAN_DATA_DIR;
  process.env.VISUALOCEAN_DATA_DIR = env.VISUALOCEAN_DATA_DIR;
  const client = new VisualOceanV6McpClient(resolveRuntime());
  try {
    const ready = await client.ensureStarted();
    assert.match(String(ready.serverInfo.version), /^6\.2\./);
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
