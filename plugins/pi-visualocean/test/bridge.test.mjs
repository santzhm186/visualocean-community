import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import path from "node:path";
import test from "node:test";

// Pi provides TypeBox at runtime. These pure helpers do not register any tools.
const hook = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "@sinclair/typebox") {
      return { shortCircuit: true, url: "data:text/javascript,export const Type = {}" };
    }
    return nextResolve(specifier, context);
  },
});
const { companionReady, parseSharedSettings, workspaceArgs } = await import("../visualocean.ts");
hook.deregister();

test("Pi resolves all file arguments relative to the active project", () => {
  for (const cwd of [path.resolve("project A"), path.resolve("项目 B")]) {
    const absolute = path.resolve("another", "theme.css");
    const args = { task_prompt: "view.png", image_path: "view.png", code_paths: [".", "src/app.ts", absolute] };
    assert.deepEqual(workspaceArgs("vo_v6_reflect", args, cwd), {
      task_prompt: "view.png", image_path: path.join(cwd, "view.png"), code_paths: [cwd, path.join(cwd, "src/app.ts"), absolute],
    });
    assert.equal(args.code_paths[0], ".");
    assert.deepEqual(
      workspaceArgs("vo_v6_conceive", { tokens_out_path: "colors.json", session_dir: "v64_sess" }, cwd),
      { tokens_out_path: path.join(cwd, "colors.json"), session_dir: path.join(cwd, "v64_sess") }
    );
    assert.equal(workspaceArgs("vo_v6_assemble", { out_html: "web/index.html" }, cwd).out_html, path.join(cwd, "web/index.html"));
  }
});

const url = "http://127.0.0.1:17890";
test("the readiness check uses the token from the console for the state request", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async (target, options) => {
    assert.equal(options.redirect, "error");
    if (target === url + "/") return new Response('<meta name="vo-session-token" content="sample_Token-123"/>');
    assert.equal(target, url + "/api/state");
    assert.equal(options.headers["X-VisualOcean-Token"], "sample_Token-123");
    return Response.json({ settings: {}, characters: [] });
  });
  assert.equal(await companionReady(url), true);
  assert.equal(fetch.mock.callCount(), 2);
});

test("parseSharedSettings preserves all 7 V6.4 creator modes instead of falling back to auto", () => {
  for (const mode of ["auto", "off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy"]) {
    const parsed = parseSharedSettings({ enabled: true, active_character: "B1_27yr_V6.4", interference_strength: 100, hdr_mode: "on", creator_mode: mode });
    assert.equal(parsed.creator_mode, mode);
    assert.equal(parsed.hdr_mode, "on");
  }
  assert.equal(parseSharedSettings({ creator_mode: "unknown_xyz" }).creator_mode, "auto");
});

test("a page with no session token never triggers a state request", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response("<html></html>"));
  assert.equal(await companionReady(url), false);
  assert.equal(fetch.mock.callCount(), 1);
});
