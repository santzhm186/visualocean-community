import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const sourceRoot = fileURLToPath(new URL("../../../", import.meta.url));

export function stateDirectory(env = process.env) {
  return env.VISUALOCEAN_DATA_DIR || path.join(os.homedir(), ".visualocean");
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
