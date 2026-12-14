/**
 * Official DSH Runner for VisualOcean FT-1 (Phase 1 Pilot & Phase 2 Main).
 *
 * Usage:
 *   node run_ft1.mjs --pilot            # Run all 4 Phase 1 pilot runs serially
 *   node run_ft1.mjs --pilot --only p001
 *   node run_ft1.mjs --main             # Run Phase 2 schedule serially (skips already completed)
 */

import { execSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const DSH = "C:\\Users\\Samst\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd";
const EXP_DIR = "E:\\忆海\\visualocean-release\\experiments\\ft1";
const PATCH_OFF = path.join(EXP_DIR, "ft1_common_patch.yml");
const PATCH_ON = path.join(EXP_DIR, "ft1_on_patch.yml");
const FIX_JSON = path.join(EXP_DIR, "fixed_payload.json");
const VENDOR_DIR = path.join(EXP_DIR, "vendor");
const PROMPTS = JSON.parse(fs.readFileSync(path.join(EXP_DIR, "prompts.json"), "utf8"));

const RUN_ROOT = "C:\\Users\\Samst\\ft1_runs";
const META_ROOT = path.join(RUN_ROOT, "_meta");
const STATE_ROOT = path.join(RUN_ROOT, "_state");
const HARD_TIMEOUT_MS = 18 * 60 * 1000; // 18 minutes hard cap per run

function parseCsv(filePath) {
  const lines = fs.readFileSync(filePath, "utf8").trim().split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const vals = line.split(",");
    const row = {};
    headers.forEach((h, i) => (row[h.trim()] = (vals[i] || "").trim()));
    return row;
  });
}

function buildPrompt(taskId) {
  const t = PROMPTS.tasks[taskId];
  if (!t) throw new Error(`Unknown taskId: ${taskId}`);
  if (t.append_unified_constraint) {
    return `${t.body}\n\n${PROMPTS.unified_constraint}`;
  }
  return t.body;
}

function readDshSessionEvents(sessionId) {
  if (!sessionId) return [];
  const sessRoot = path.join(process.env.USERPROFILE, ".dsh", "sessions");
  if (!fs.existsSync(sessRoot)) return [];
  for (const dirName of fs.readdirSync(sessRoot)) {
    const zstdPath = path.join(sessRoot, dirName, sessionId, "session.v4.jsonl.zstd");
    if (fs.existsSync(zstdPath)) {
      const buf = fs.readFileSync(zstdPath);
      const magic = Buffer.from([0x28, 0xb5, 0x2f, 0xfd]);
      const offs = [];
      for (let i = 0; (i = buf.indexOf(magic, i)) !== -1; i += 4) offs.push(i);
      const out = [];
      for (let f = 0; f < offs.length; f++) {
        try {
          const txt = zlib.zstdDecompressSync(buf.subarray(offs[f], offs[f + 1] || buf.length)).toString("utf8");
          for (const ln of txt.split(/\r?\n/)) if (ln.trim()) out.push(JSON.parse(ln));
        } catch {}
      }
      return out;
    }
  }
  return [];
}

function extractArtifacts(workDir, tracePath, runInfo) {
  const traceLines = fs.readFileSync(tracePath, "utf8").split(/\r?\n/).filter(Boolean);
  const traceEvents = [];
  for (const l of traceLines) {
    try { traceEvents.push(JSON.parse(l)); } catch {}
  }

  const sessionId = traceEvents.find((e) => e.type === "session")?.sessionId || null;
  const finalEv = traceEvents.find((e) => e.type === "final") || null;
  const sessEvents = readDshSessionEvents(sessionId);

  // Extract actual model route & loaded skills from session events
  const reqHdr = sessEvents.find((e) => e.type === "request/header");
  const modelConfig = reqHdr?.data?.header?.config || null;
  const allToolNames = (reqHdr?.data?.header?.tools || []).map((t) => t.name);
  const sysAndUser = JSON.stringify(sessEvents.filter((e) => e.type === "system/message" || e.type === "user/message"));
  const availableSkills = [...new Set([...sysAndUser.matchAll(/- `([a-z0-9_-]+)`:/gi)].map((m) => m[1]))];

  // Extract thinking dump (from traceEvents or session assistant messages)
  const thinkingParts = [];
  let stepIdx = 0;
  for (const e of traceEvents) {
    if (e.type === "status" && e.phase === "step_start") stepIdx = e.step || stepIdx + 1;
    if (e.type === "thinking" && e.text) {
      thinkingParts.push(`=== Step ${stepIdx} ===\n${e.text}\n`);
    }
  }
  fs.writeFileSync(path.join(workDir, "thinking_dump.txt"), thinkingParts.join("\n"), "utf8");

  // Extract full tool calls & results from session events (exact lossless inputs & outputs!)
  const callMap = new Map();
  const toolCounts = {};
  const voCalls = [];
  const skillsInvoked = [];

  for (const ev of sessEvents) {
    if (ev.type === "tool/call") {
      const d = ev.data || {};
      const name = d.name || "unknown";
      toolCounts[name] = (toolCounts[name] || 0) + 1;
      let parsedArgs = d.arguments;
      try { parsedArgs = typeof d.arguments === "string" ? JSON.parse(d.arguments) : d.arguments; } catch {}
      if (name === "skill" && parsedArgs?.name) skillsInvoked.push(parsedArgs.name);
      const rec = {
        callId: d.callId,
        turn: d.turn,
        step: d.step,
        time: ev.time,
        name,
        arguments: parsedArgs,
        result: null,
      };
      callMap.set(d.callId, rec);
      if (name.startsWith("vo_")) voCalls.push(rec);
    } else if (ev.type === "tool/result") {
      const d = ev.data || {};
      const callId = d.message?.toolCallId || d.message?.source?.callId;
      const rec = callMap.get(callId);
      if (rec && rec.name.startsWith("vo_")) {
        const texts = (d.message?.content || []).map((c) => c.text || "").join("\n");
        try { rec.result = JSON.parse(texts); } catch { rec.result = texts; }
      }
    }
  }
  fs.writeFileSync(path.join(workDir, "vo_calls.json"), JSON.stringify(voCalls, null, 2), "utf8");

  // Extract per-step usage from traceEvents
  const steps = [];
  const totals = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, totalTokens: 0 };
  for (const e of traceEvents) {
    if (e.type === "status" && e.phase === "step_end" && e.usage) {
      steps.push({ turn: e.turn, step: e.step, ...e.usage });
      totals.inputTokens += e.usage.inputTokens || 0;
      totals.outputTokens += e.usage.outputTokens || 0;
      totals.cacheReadTokens += e.usage.cacheReadTokens || 0;
      totals.cacheWriteTokens += e.usage.cacheWriteTokens || 0;
      totals.totalTokens += e.usage.totalTokens || 0;
    }
  }
  const usageSummary = {
    steps_count: steps.length,
    totals,
    tool_counts: toolCounts,
    vo_call_count: voCalls.length,
    vo_tool_counts: Object.fromEntries(Object.entries(toolCounts).filter(([k]) => k.startsWith("vo_"))),
    steps,
  };
  fs.writeFileSync(path.join(workDir, "usage.json"), JSON.stringify(usageSummary, null, 2), "utf8");

  const indexPath = path.join(workDir, "index.html");
  const indexBytes = fs.existsSync(indexPath) ? fs.statSync(indexPath).size : 0;
  const htmlFiles = fs.readdirSync(workDir).filter((f) => f.toLowerCase().endsWith(".html"));

  const meta = {
    run_id: runInfo.run_id,
    phase: runInfo.phase,
    task_id: runInfo.task_id,
    rep: Number(runInfo.rep),
    session_id: sessionId,
    dsh_version: runInfo.dsh_version,
    plugin_version: runInfo.arm === "OFF" ? null : "dsh-visual-ocean@6.2.2",
    model_route: modelConfig,
    available_skills: availableSkills,
    skills_invoked: skillsInvoked,
    tool_count_available: allToolNames.length,
    vo_tools_available: allToolNames.filter((t) => t.startsWith("vo_")),
    start_iso: runInfo.start_iso,
    end_iso: runInfo.end_iso,
    elapsed_sec: runInfo.elapsed_sec,
    exit_code: runInfo.exit_code,
    got_final: runInfo.got_final,
    timed_out: runInfo.timed_out,
    final_reason: finalEv?.reason || null,
    index_exists: indexBytes > 0,
    index_bytes: indexBytes,
    html_files: htmlFiles,
    vo_call_count: voCalls.length,
    steps_count: steps.length,
    total_tokens: totals.totalTokens,
    output_tokens: totals.outputTokens,
    cache_read_tokens: totals.cacheReadTokens,
  };
  fs.writeFileSync(path.join(workDir, "run_meta.json"), JSON.stringify(meta, null, 2), "utf8");
  return meta;
}

async function executeOne(row, dshVersion) {
  const { run_id, phase, task_id, arm, rep } = row;
  const workDir = path.join(RUN_ROOT, run_id);
  const stateDir = path.join(STATE_ROOT, run_id);

  // Clean workspace completely before run
  fs.rmSync(workDir, { recursive: true, force: true });
  fs.mkdirSync(workDir, { recursive: true });
  fs.rmSync(stateDir, { recursive: true, force: true });
  fs.mkdirSync(stateDir, { recursive: true });

  const taskSpec = PROMPTS.tasks[task_id];
  if (taskSpec.needs_three_vendor) {
    const dstVendor = path.join(workDir, "vendor");
    fs.mkdirSync(dstVendor, { recursive: true });
    for (const f of fs.readdirSync(VENDOR_DIR)) {
      fs.copyFileSync(path.join(VENDOR_DIR, f), path.join(dstVendor, f));
    }
  }

  const profile = arm === "OFF" ? "ft1-off" : "ft1-on";
  const patch = arm === "OFF" ? PATCH_OFF : PATCH_ON;
  const extraEnv = {
    PYTHONIOENCODING: "utf-8",
    VISUALOCEAN_DATA_DIR: stateDir,
    VISUALOCEAN_ROOT: "E:\\忆海\\visualocean-release",
  };

  if (arm !== "OFF") {
    const activeChar = arm === "G7" ? "G7_V6.2" : "B1_V6.2";
    const settings = {
      enabled: true,
      active_character: activeChar,
      interference_strength: 85,
      hdr_mode: "auto",
      default_modality: taskSpec.modality,
      updated_at: Number((Date.now() / 1000).toFixed(3)),
    };
    fs.writeFileSync(path.join(stateDir, "runtime_settings.json"), JSON.stringify(settings, null, 2), "utf8");
    if (arm === "FIX") {
      extraEnv.VISUALOCEAN_FIXED_PAYLOAD = FIX_JSON;
    } else {
      delete extraEnv.VISUALOCEAN_FIXED_PAYLOAD;
    }
  }

  const promptText = buildPrompt(task_id);
  const tracePath = path.join(workDir, "dsh_trace.jsonl");
  const stderrPath = path.join(workDir, "dsh_stderr.log");
  const traceStream = fs.createWriteStream(tracePath, { encoding: "utf8" });
  const errStream = fs.createWriteStream(stderrPath, { encoding: "utf8" });

  const startIso = new Date().toISOString();
  const t0 = Date.now();
  console.log(`\n[${run_id}] Starting ${phase} | ${task_id} | arm=${arm} | profile=${profile} | cwd=${workDir}`);

  const childEnv = { ...process.env, ...extraEnv };
  if (arm !== "FIX") delete childEnv.VISUALOCEAN_FIXED_PAYLOAD;

  const result = await new Promise((resolve) => {
    const child = spawn(
      "pwsh",
      [
        "-NoProfile",
        "-Command",
        `& '${DSH}' --profile ${profile} --patch '${patch}' --json --permission-mode danger-full-access --approval-policy never -`,
      ],
      {
        cwd: workDir,
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
        env: childEnv,
      }
    );
    child.stdin.end(promptText + "\n", "utf8");

    let buf = "";
    let gotFinal = false;
    let killedAfterFinal = false;
    let timedOut = false;
    let graceTimer = null;

    const killTree = () => {
      try { execSync(`taskkill /T /F /PID ${child.pid}`, { stdio: "ignore" }); } catch {}
    };

    const hardTimer = setTimeout(() => {
      timedOut = true;
      console.log(`  [${run_id}] HARD TIMEOUT (${HARD_TIMEOUT_MS / 60000}m) reached, killing process tree.`);
      killTree();
    }, HARD_TIMEOUT_MS);

    child.stdout.on("data", (chunk) => {
      const s = chunk.toString("utf8");
      traceStream.write(s);
      buf += s;
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        try {
          const ev = JSON.parse(line);
          if (ev.type === "status" && ev.phase === "step_end") {
            const sec = ((Date.now() - t0) / 1000).toFixed(0);
            console.log(`  [${run_id} +${sec}s] step ${ev.step} done | totalTok=${ev.usage?.totalTokens ?? "?"}`);
          } else if (ev.type === "final" && !gotFinal) {
            gotFinal = true;
            graceTimer = setTimeout(() => {
              killedAfterFinal = true;
              killTree();
            }, 2500);
          }
        } catch {}
      }
    });

    child.stderr.on("data", (chunk) => errStream.write(chunk.toString("utf8")));

    child.on("close", (code) => {
      clearTimeout(hardTimer);
      if (graceTimer) clearTimeout(graceTimer);
      traceStream.end();
      errStream.end();
      const finalCode = gotFinal && killedAfterFinal ? 0 : code;
      resolve({ exit_code: finalCode, got_final: gotFinal, timed_out: timedOut });
    });
  });

  const endIso = new Date().toISOString();
  const elapsedSec = Number(((Date.now() - t0) / 1000).toFixed(1));

  // Wait briefly for streams to flush
  await new Promise((r) => setTimeout(r, 300));

  const meta = extractArtifacts(workDir, tracePath, {
    run_id,
    phase,
    task_id,
    arm,
    rep,
    dsh_version: dshVersion,
    start_iso: startIso,
    end_iso: endIso,
    elapsed_sec: elapsedSec,
    ...result,
  });

  // Record mapping in external key.csv (outside run directory!)
  fs.mkdirSync(META_ROOT, { recursive: true });
  const keyPath = path.join(META_ROOT, `${phase}_key.csv`);
  if (!fs.existsSync(keyPath)) {
    fs.writeFileSync(keyPath, "run_id,phase,task_id,arm,rep,elapsed_sec,exit_code,index_bytes,steps,vo_calls,total_tokens\n", "utf8");
  }
  fs.appendFileSync(
    keyPath,
    `${run_id},${phase},${task_id},${arm},${rep},${elapsedSec},${meta.exit_code},${meta.index_bytes},${meta.steps_count},${meta.vo_call_count},${meta.total_tokens}\n`,
    "utf8"
  );

  console.log(
    `[${run_id}] DONE in ${elapsedSec}s | arm=${arm} | exit=${meta.exit_code} | index=${meta.index_bytes}B | steps=${meta.steps_count} | vo_calls=${meta.vo_call_count} | tokens=${meta.total_tokens}`
  );
  return meta;
}

async function main() {
  const args = process.argv.slice(2);
  const isPilot = args.includes("--pilot");
  const isMain = args.includes("--main");
  if (!isPilot && !isMain) {
    console.error("Usage: node run_ft1.mjs <--pilot|--main> [--only <run_id>]");
    process.exit(2);
  }
  const onlyIdx = args.indexOf("--only");
  const onlyId = onlyIdx >= 0 ? args[onlyIdx + 1] : null;

  const schedFile = path.join(EXP_DIR, isPilot ? "pilot_schedule.csv" : "schedule.csv");
  let rows = parseCsv(schedFile);
  if (onlyId) rows = rows.filter((r) => r.run_id === onlyId);

  const dshVersion = execSync(`pwsh -NoProfile -Command "& '${DSH}' --version"`, { encoding: "utf8" }).trim();
  console.log(`Official DSH version: ${dshVersion} | Runs queued: ${rows.length}`);

  const summary = [];
  for (const row of rows) {
    const meta = await executeOne(row, dshVersion);
    summary.push({ ...row, ...meta });
  }
  fs.mkdirSync(META_ROOT, { recursive: true });
  const sumPath = path.join(META_ROOT, `${isPilot ? "phase1_pilot" : "phase2_main"}_summary.json`);
  fs.writeFileSync(sumPath, JSON.stringify(summary, null, 2), "utf8");
  console.log(`\nSaved summary to ${sumPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
