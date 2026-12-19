import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const sourceRoot = fileURLToPath(new URL("../../../", import.meta.url));

export function stateDirectory(env = process.env) {
  return env.VISUALOCEAN_DATA_DIR || path.join(os.homedir(), ".visualocean");
}

export async function sessionWorkspace(ctx, exec) {
  const service = ctx.get("workingDirectory");
  const agent = exec?.agent;
  if (!service || !agent) return process.cwd();
  const cwd = typeof service.ensure === "function"
    ? await service.ensure(agent, exec.signal)
    : service.get?.(agent.session) ?? service.getWorkingDirectory?.(agent.session?.id) ?? service.current;
  if (typeof cwd !== "string" || !path.isAbsolute(cwd)) {
    throw new Error("DSH did not provide an absolute session workspace");
  }
  return path.resolve(cwd);
}

// A child's workspace permissions are fixed at spawn. Never merge unrelated
// sessions into one allowlist or stop an in-flight call when the user switches.
export function workspaceClients(primary, createClient) {
  const projects = new Map();
  return {
    async call(cwd, ...args) {
      if (cwd === primary.workspaceDir) return primary.callTool(...args);
      let entry = projects.get(cwd);
      if (!entry) {
        entry = { client: createClient(cwd), busy: 0 };
        projects.set(cwd, entry);
      }
      entry.busy++;
      try {
        return await entry.client.callTool(...args);
      } finally {
        entry.busy--;
        // Retain one warm project in addition to the host's console client.
        for (const [key, other] of projects) {
          if (key !== cwd && !other.busy) {
            projects.delete(key);
            await other.client.dispose();
          }
        }
      }
    },
    async clear() {
      const entries = [...projects.values()];
      projects.clear();
      await Promise.all(entries.map(({ client }) => client.dispose()));
    },
  };
}

export function resolveRuntime(config = {}, env = process.env) {
  const filename = path.join(stateDirectory(env), "dsh.json");
  let saved = {};
  if (fs.existsSync(filename)) {
    saved = JSON.parse(fs.readFileSync(filename, "utf8").replace(/^\uFEFF/, ""));
  }
  const alpha11Root = path.resolve(config.alpha11Root || env.VISUALOCEAN_ROOT || saved.alpha11Root || sourceRoot);
  // Reuse a saved interpreter only with its original checkout.
  const sameRoot = saved.alpha11Root && path.resolve(saved.alpha11Root) === alpha11Root;
  const pythonPath = config.pythonPath || env.VISUALOCEAN_PYTHON ||
    (sameRoot && saved.pythonPath) ||
    path.join(alpha11Root, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
  const hfEndpoint = String(config.hfEndpoint || env.HF_ENDPOINT || saved.hfEndpoint || "").trim();
  return {
    alpha11Root,
    pythonPath: path.resolve(pythonPath),
    ...(hfEndpoint ? { hfEndpoint } : {}),
  };
}

export function registerWebRoute(web, routePath, handler, logger) {
  if (!web || typeof web.register !== "function") return () => {};
  const normalized = "/" + String(routePath || "").replace(/^\/+|\/+$/g, "");
  try {
    return web.register({ kind: "prefix", path: normalized, handler });
  } catch (err) {
    try {
      return web.register(`${normalized}/`, handler);
    } catch {
      logger?.warn?.(`[visual-ocean] webServer.register failed for ${normalized}: ${err?.message || err}`);
      return () => {};
    }
  }
}
