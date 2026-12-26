import { spawn } from "node:child_process";
import EventEmitter from "node:events";
import fs from "node:fs";
import path from "node:path";

// Python runs from the installation directory. Resolve only file arguments,
// leaving ordinary text, empty inputs and schema validation to the server.
function workspaceArgs(name, args, cwd) {
  const resolve = (p) => typeof p === "string" && p.trim() && !p.startsWith("~/")
    ? path.resolve(cwd, p.trim()) : p;
  if (name === "vo_v6_conceive" && args) {
    const result = { ...args };
    if (args.tokens_out_path) result.tokens_out_path = resolve(args.tokens_out_path);
    if (args.session_dir) result.session_dir = resolve(args.session_dir);
    return result;
  }
  if (name === "vo_v6_assemble" && args?.out_html) {
    return { ...args, out_html: resolve(args.out_html) };
  }
  if (name === "vo_v6_reflect" && args) {
    const result = { ...args };
    if (args.image_path) result.image_path = resolve(args.image_path);
    if (Array.isArray(args.code_paths)) result.code_paths = args.code_paths.map(resolve);
    return result;
  }
  return args;
}

/**
 * Pure Stdio JSON-RPC 2.0 MCP Client for VisualOcean V6.4.0 (`python -u -m v6.visualocean_v6_mcp`).
 * Pure CPU runtime, zero GPU VRAM theft, supports live start/stop/restart from DSH UI.
 */
export class VisualOceanV6McpClient extends EventEmitter {
  constructor(options) {
    super();
    this.pythonPath = options.pythonPath;
    this.alpha11Root = options.alpha11Root;
    this.workspaceDir = options.workspaceDir ? path.resolve(options.workspaceDir) : process.cwd();
    this.hfEndpoint = options.hfEndpoint ? String(options.hfEndpoint).trim() : "";
    this.logger = options.logger || console;

    this.proc = null;
    this.readyPromise = null;
    this.readyInfo = null;
    this.cachedTools = [];
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = "";
    this.disposed = false;
  }

  get isReady() {
    return Boolean(this.proc && !this.proc.killed && this.readyInfo);
  }

  async ensureStarted() {
    if (this.disposed) throw new Error("VisualOcean V6.4.0 MCP client has been disposed");
    if (this.proc && !this.proc.killed && this.readyPromise) {
      return this.readyPromise;
    }
    if (!fs.existsSync(this.pythonPath)) {
      throw new Error(`Python 可执行文件不存在: ${this.pythonPath}`);
    }
    const mcpPy = path.join(this.alpha11Root, "v6", "visualocean_v6_mcp.py");
    if (!fs.existsSync(mcpPy)) {
      throw new Error(`未找到 VisualOcean V6.4.0 MCP 服务: ${mcpPy}`);
    }

    const wsParts = [];
    for (const part of String(process.env.VISUALOCEAN_WORKSPACE_DIR || "").split(path.delimiter)) {
      if (part.trim()) wsParts.push(path.resolve(part.trim()));
    }
    // A path-list separator inside a directory name would create extra roots.
    if (this.workspaceDir.includes(path.delimiter)) {
      throw new Error("Workspace path contains the platform path-list separator");
    }
    if (!wsParts.includes(this.workspaceDir)) wsParts.push(this.workspaceDir);

    const startTs = Date.now();
    this.readyInfo = null;
    this.readyPromise = new Promise((resolve, reject) => {
      const env = {
        ...process.env,
        ...(this.hfEndpoint && !process.env.HF_ENDPOINT ? { HF_ENDPOINT: this.hfEndpoint } : {}),
        PYTHONUNBUFFERED: "1",
        PYTHONIOENCODING: "utf-8",
        PYTHONPATH: this.alpha11Root,
        VISUALOCEAN_ROOT: this.alpha11Root,
        VISUALOCEAN_WORKSPACE_DIR: wsParts.join(path.delimiter),
      };

      const child = spawn(this.pythonPath, ["-u", "-m", "v6.visualocean_v6_mcp"], {
        cwd: this.alpha11Root,
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
        env,
      });

      this.proc = child;
      this.buffer = "";
      let settled = false;

      const failAll = (err) => {
        for (const [, entry] of this.pending.entries()) {
          clearTimeout(entry.timer);
          entry.reject(err);
        }
        this.pending.clear();
        if (!settled) {
          settled = true;
          reject(err);
        }
      };

      child.stderr.setEncoding("utf8");
      child.stderr.on("data", (chunk) => {
        const text = chunk.trim();
        if (text) this.logger.info?.(`[visual-ocean-v6] ${text}`);
      });

      child.stdout.setEncoding("utf8");
      child.stdout.on("data", (chunk) => {
        if (this.proc !== child) return;
        this.buffer += chunk;
        let nl;
        while ((nl = this.buffer.indexOf("\n")) !== -1) {
          const line = this.buffer.slice(0, nl).trim();
          this.buffer = this.buffer.slice(nl + 1);
          if (!line) continue;
          let msg;
          try {
            msg = JSON.parse(line);
          } catch {
            continue;
          }
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            clearTimeout(entry.timer);
            entry.resolve(msg);
          }
        }
      });

      child.on("error", (err) => {
        if (this.proc !== child) return;
        this.proc = null;
        this.readyPromise = null;
        this.readyInfo = null;
        failAll(new Error(`无法启动 VisualOcean V6.4.0 MCP: ${err.message}`));
      });

      child.on("exit", (code, signal) => {
        if (this.proc !== child) return;
        this.proc = null;
        this.readyPromise = null;
        this.readyInfo = null;
        failAll(new Error(`VisualOcean V6.4.0 MCP 已停止 (code=${code}, signal=${signal})`));
      });

      (async () => {
        try {
          const initResp = await this._sendRaw(
            {
              jsonrpc: "2.0",
              id: this.nextId++,
              method: "initialize",
              params: {
                protocolVersion: "2024-11-05",
                capabilities: {},
                clientInfo: { name: "dsh-visual-ocean", version: "6.4.0" },
              },
            },
            30000
          );
          if (initResp.error) throw new Error(initResp.error.message || "MCP initialize failed");
          this._notify({ jsonrpc: "2.0", method: "notifications/initialized", params: {} });

          const listResp = await this._sendRaw(
            { jsonrpc: "2.0", id: this.nextId++, method: "tools/list", params: {} },
            30000
          );
          if (listResp.error) throw new Error(listResp.error.message || "MCP tools/list failed");
          this.cachedTools = listResp.result?.tools || [];
          this.readyInfo = {
            serverInfo: initResp.result?.serverInfo || { name: "visualocean-v62-mcp", version: "6.4.0" },
            protocolVersion: initResp.result?.protocolVersion || "2024-11-05",
            toolCount: this.cachedTools.length,
            bootSec: Number(((Date.now() - startTs) / 1000).toFixed(2)),
          };
          settled = true;
          this.emit("ready", this.readyInfo);
          resolve(this.readyInfo);
        } catch (err) {
          try { child.kill(); } catch {}
          if (this.proc === child) failAll(err);
          else reject(err);
        }
      })();
    });

    return this.readyPromise;
  }

  _notify(payload) {
    if (!this.proc || this.proc.killed) return;
    this.proc.stdin.write(JSON.stringify(payload) + "\n", "utf8");
  }

  _sendRaw(payload, timeoutMs = 180000) {
    return new Promise((resolve, reject) => {
      if (!this.proc || this.proc.killed) {
        reject(new Error("VisualOcean V6.4.0 MCP 进程未运行"));
        return;
      }
      const id = payload.id;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`VisualOcean MCP 超时 (${timeoutMs}ms): ${payload.method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      try {
        this.proc.stdin.write(JSON.stringify(payload) + "\n", "utf8");
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(err);
      }
    });
  }

  async forwardJsonRpc(req, timeoutMs = 180000) {
    await this.ensureStarted();
    const method = String(req?.method || "");
    if ((req?.id === undefined || req?.id === null) && method.startsWith("notifications/")) {
      this._notify({ jsonrpc: "2.0", method, params: req.params || {} });
      return null;
    }
    let params = req?.params || {};
    if (method === "tools/call" && params.arguments) {
      params = { ...params, arguments: workspaceArgs(params.name, params.arguments, this.workspaceDir) };
    }
    const resp = await this._sendRaw(
      { jsonrpc: "2.0", id: this.nextId++, method, params },
      timeoutMs
    );
    return { ...resp, id: req?.id ?? null };
  }

  async callTool(name, args = {}, timeoutMs = 180000) {
    await this.ensureStarted();
    const resp = await this._sendRaw(
      { jsonrpc: "2.0", id: this.nextId++, method: "tools/call", params: { name, arguments: workspaceArgs(name, args, this.workspaceDir) } },
      timeoutMs
    );
    if (resp.error) throw new Error(resp.error.message || `MCP tool error: ${name}`);
    if (resp.result?.isError) throw new Error(resp.result.content?.[0]?.text || "VisualOcean call failed");
    if (resp.result?.structuredContent) return resp.result.structuredContent;
    const textBlock = (resp.result?.content || []).find((c) => c?.type === "text")?.text;
    if (typeof textBlock === "string") {
      try { return JSON.parse(textBlock); } catch { return { ok: true, text: textBlock }; }
    }
    return resp.result || { ok: false, error: "Empty MCP response" };
  }

  async stopProcess() {
    const proc = this.proc;
    this.proc = null;
    this.readyPromise = null;
    this.readyInfo = null;
    this.cachedTools = [];
    for (const [, entry] of this.pending.entries()) {
      clearTimeout(entry.timer);
      entry.reject(new Error("VisualOcean service stopped by user"));
    }
    this.pending.clear();
    if (proc && !proc.killed) {
      try { proc.stdin.end(); } catch {}
      setTimeout(() => { try { if (!proc.killed) proc.kill(); } catch {} }, 400);
    }
  }

  async dispose() {
    this.disposed = true;
    await this.stopProcess();
  }
}
