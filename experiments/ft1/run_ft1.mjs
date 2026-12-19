/**
 * Official DSH Runner for VisualOcean FT-1 (Phase 1 Pilot & Phase 2 Main).
 * Supports strict per-run isolation (cwd, VISUALOCEAN_DATA_DIR, TEMP/TMP, external _logs)
 * and deterministic N-way parallel worker pool execution.
 *
 * Usage:
 *   node run_ft1.mjs --pilot
 *   node run_ft1.mjs --main --concurrency 4
 *   node run_ft1.mjs --main --only r001
 */

import { execSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import zlib from "node:zlib";

const DSH = "C:\\Users\\Samst\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd";
const EXP_DIR = path.dirname(fileURLToPath(import.meta.url));
const PATCH_OFF = path.join(EXP_DIR, "ft1_common_patch.yml");
const PATCH_ON = path.join(EXP_DIR, "ft1_on_patch.yml");
const FIX_JSON_PATH = path.join(EXP_DIR, "fixed_payload.json");
const FIX_JSON = JSON.parse(fs.readFileSync(FIX_JSON_PATH, "utf8"));
const VENDOR_DIR = path.join(EXP_DIR, "vendor");
const PROMPTS = JSON.parse(fs.readFileSync(path.join(EXP_DIR, "prompts.json"), "utf8"));

const RUN_ROOT = process.env.FT1_RUN_ROOT || path.join(process.env.USERPROFILE || process.env.HOME, "ft1_runs");
const META_ROOT = path.join(RUN_ROOT, "_meta");
const STATE_ROOT = path.join(RUN_ROOT, "_state");
const LOGS_ROOT = path.join(RUN_ROOT, "_logs");
const TMP_ROOT = path.join(RUN_ROOT, "_tmp");
const FAILED_ROOT = path.join(RUN_ROOT, "_failed");

const HARD_TIMEOUT_MS = 25 * 60 * 1000; // 25 minutes hard cap per run (default high effort)
const MAX_INFRA_RETRIES = 1; // Only for infra failures (zero deliverable / crash / network error)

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

function decodeZstdMultiFrame(zstdPath) {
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

function readDshSessionEvents(sessionId, runId) {
  const sessRoot = path.join(process.env.USERPROFILE, ".dsh", "sessions");
  if (!fs.existsSync(sessRoot)) return { sessionId, events: [] };
  if (sessionId) {
    for (const dirName of fs.readdirSync(sessRoot)) {
      const zstdPath = path.join(sessRoot, dirName, sessionId, "session.v4.jsonl.zstd");
      if (fs.existsSync(zstdPath)) return { sessionId, events: decodeZstdMultiFrame(zstdPath) };
    }
  }
  // Fallback lookup by cwd folder name (e.g. ft1_runs-r001)
  if (runId) {
    const suffix = `ft1_runs-${runId}--`;
    for (const dirName of fs.readdirSync(sessRoot)) {
      if (!dirName.endsWith(suffix)) continue;
      const sub = path.join(sessRoot, dirName);
      const sids = fs.readdirSync(sub).map((s) => ({
        s,
        mtime: fs.statSync(path.join(sub, s)).mtimeMs,
      })).sort((a, b) => b.mtime - a.mtime);
      for (const { s } of sids) {
        const zstdPath = path.join(sub, s, "session.v4.jsonl.zstd");
        if (fs.existsSync(zstdPath)) return { sessionId: s, events: decodeZstdMultiFrame(zstdPath) };
      }
    }
  }
  return { sessionId, events: [] };
}

function extractArtifacts(workDir, extTracePath, extStderrPath, runInfo) {
  // Safely archive external trace & stderr into workDir AFTER model process has exited
  const dstTrace = path.join(workDir, "dsh_trace.jsonl");
  const dstStderr = path.join(workDir, "dsh_stderr.log");
  if (fs.existsSync(extTracePath)) fs.copyFileSync(extTracePath, dstTrace);
  if (fs.existsSync(extStderrPath)) fs.copyFileSync(extStderrPath, dstStderr);

  const traceLines = fs.existsSync(extTracePath)
    ? fs.readFileSync(extTracePath, "utf8").split(/\r?\n/).filter(Boolean)
    : [];
  const traceEvents = [];
  for (const l of traceLines) {
    try { traceEvents.push(JSON.parse(l)); } catch {}
  }

  let sessionId = traceEvents.find((e) => e.type === "session")?.sessionId || null;
  const finalEv = traceEvents.find((e) => e.type === "final") || null;
  const sessRes = readDshSessionEvents(sessionId, runInfo.run_id);
  sessionId = sessRes.sessionId || sessionId;
  const sessEvents = sessRes.events;

  const reqHdr = sessEvents.find((e) => e.type === "request/header");
  const modelConfig = reqHdr?.data?.header?.config || null;
  const allToolNames = (reqHdr?.data?.header?.tools || []).map((t) => t.name);
  const sysAndUser = JSON.stringify(sessEvents.filter((e) => e.type === "system/message" || e.type === "user/message"));
  const availableSkills = [...new Set([...sysAndUser.matchAll(/- `([a-z0-9_-]+)`:/gi)].map((m) => m[1]))];
  const hasVoTrace = /visualocean|vo_v6_|忆海/i.test(sysAndUser + JSON.stringify(allToolNames));

  // Extract thinking dump (prefer lossless session assistant messages, fallback to traceEvents)
  const thinkingParts = [];
  for (const ev of sessEvents) {
    if (ev.type === "assistant/message") {
      for (const blk of ev.data?.message?.content || []) {
        if (blk.type === "reasoning" && blk.text) {
          thinkingParts.push(`=== Step ${ev.data.step} ===\n${blk.text}\n`);
        }
      }
    }
  }
  if (!thinkingParts.length) {
    let stepIdx = 0;
    for (const e of traceEvents) {
      if (e.type === "status" && e.phase === "step_start") stepIdx = e.step || stepIdx + 1;
      if (e.type === "thinking" && e.text) thinkingParts.push(`=== Step ${stepIdx} ===\n${e.text}\n`);
    }
  }
  fs.writeFileSync(path.join(workDir, "thinking_dump.txt"), thinkingParts.join("\n"), "utf8");

  // Extract full tool calls & results from lossless session events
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

  // Integrity checks per arm (non-destructive audit flags!)
  let isolationAudit = { ok: true, notes: [] };
  if (runInfo.arm === "OFF") {
    if (hasVoTrace || voCalls.length > 0) {
      isolationAudit.ok = false;
      isolationAudit.notes.push(`OFF contamination: hasVoTrace=${hasVoTrace}, voCalls=${voCalls.length}`);
    }
  } else if (runInfo.arm === "FIX") {
    for (const vc of voCalls) {
      if (vc.name === "vo_v6_conceive" && JSON.stringify(vc.result) !== JSON.stringify(FIX_JSON.conceive_compact)) {
        isolationAudit.ok = false;
        isolationAudit.notes.push("FIX conceive payload mismatch");
      }
      if (vc.name === "vo_v6_reflect" && JSON.stringify(vc.result) !== JSON.stringify(FIX_JSON.reflect)) {
        isolationAudit.ok = false;
        isolationAudit.notes.push("FIX reflect payload mismatch");
      }
    }
  } else {
    const expectedChar = runInfo.arm === "G7" ? "G7_V6.2" : "B1_V6.2";
    for (const vc of voCalls) {
      if (vc.result && typeof vc.result === "object" && vc.result.character && vc.result.character !== expectedChar) {
        isolationAudit.ok = false;
        isolationAudit.notes.push(`Character mismatch on ${vc.name}: got ${vc.result.character}, expected ${expectedChar}`);
      }
    }
  }

  // Extract per-step usage (prefer lossless session events, fallback to traceEvents)
  const steps = [];
  const totals = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, totalTokens: 0 };
  for (const ev of sessEvents) {
    if (ev.type === "assistant/message" && ev.data?.usage) {
      const u = ev.data.usage;
      steps.push({ turn: ev.data.turn, step: ev.data.step, ...u });
      totals.inputTokens += u.inputTokens || 0;
      totals.outputTokens += u.outputTokens || 0;
      totals.cacheReadTokens += u.cacheReadTokens || 0;
      totals.cacheWriteTokens += u.cacheWriteTokens || 0;
      totals.totalTokens += u.totalTokens || 0;
    }
  }
  if (!steps.length) {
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

  // Note: run_meta.json intentionally omits `arm` label to keep run dir blind; mapping lives in external key.csv
  const meta = {
    run_id: runInfo.run_id,
    phase: runInfo.phase,
    task_id: runInfo.task_id,
    rep: Number(runInfo.rep),
    attempt: runInfo.attempt,
    worker_id: runInfo.worker_id,
    session_id: sessionId,
    dsh_version: runInfo.dsh_version,
    plugin_version: runInfo.arm === "OFF" ? null : "dsh-visual-ocean@6.2.2",
    model_route: modelConfig,
    available_skills: availableSkills,
    skills_invoked: skillsInvoked,
    tool_count_available: allToolNames.length,
    vo_tools_available: allToolNames.filter((t) => t.startsWith("vo_")),
    has_vo_trace: hasVoTrace,
    isolation_audit: isolationAudit,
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
    input_tokens: totals.inputTokens,
    output_tokens: totals.outputTokens,
    cache_read_tokens: totals.cacheReadTokens,
  };
  fs.writeFileSync(path.join(workDir, "run_meta.json"), JSON.stringify(meta, null, 2), "utf8");
  return meta;
}

async function executeAttempt(row, dshVersion, workerId, attempt) {
  const { run_id, phase, task_id, arm, rep } = row;
  const workDir = path.join(RUN_ROOT, run_id);
  const stateDir = path.join(STATE_ROOT, run_id);
  const tmpDir = path.join(TMP_ROOT, run_id);
  const extTracePath = path.join(LOGS_ROOT, `${run_id}_a${attempt}.trace.jsonl`);
  const extStderrPath = path.join(LOGS_ROOT, `${run_id}_a${attempt}.stderr.log`);

  fs.mkdirSync(LOGS_ROOT, { recursive: true });
  fs.rmSync(workDir, { recursive: true, force: true });
  fs.mkdirSync(workDir, { recursive: true });
  fs.rmSync(stateDir, { recursive: true, force: true });
  fs.mkdirSync(stateDir, { recursive: true });
  fs.rmSync(tmpDir, { recursive: true, force: true });
  fs.mkdirSync(tmpDir, { recursive: true });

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

  const childEnv = {
    ...process.env,
    PYTHONIOENCODING: "utf-8",
    TEMP: tmpDir,
    TMP: tmpDir,
    VISUALOCEAN_ROOT: path.resolve(EXP_DIR, "../.."),
  };
  delete childEnv.VISUALOCEAN_FIXED_PAYLOAD;
  delete childEnv.VISUALOCEAN_DATA_DIR;

  if (arm !== "OFF") {
    childEnv.VISUALOCEAN_DATA_DIR = stateDir;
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
      childEnv.VISUALOCEAN_FIXED_PAYLOAD = FIX_JSON_PATH;
    }
  }

  const promptText = buildPrompt(task_id);
  const traceStream = fs.createWriteStream(extTracePath, { encoding: "utf8" });
  const errStream = fs.createWriteStream(extStderrPath, { encoding: "utf8" });

  const startIso = new Date().toISOString();
  const t0 = Date.now();
  console.log(`[W${workerId}][${run_id} a${attempt}] START ${task_id} | arm=${arm} | rep=${rep} | profile=${profile}`);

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
      console.log(`  [W${workerId}][${run_id}] HARD TIMEOUT (${HARD_TIMEOUT_MS / 60000}m) reached, killing tree.`);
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
          if (ev.type === "status" && ev.phase === "step_end" && (ev.step % 10 === 0 || ev.step === 1)) {
            const sec = ((Date.now() - t0) / 1000).toFixed(0);
            console.log(`  [W${workerId}][${run_id} +${sec}s] step ${ev.step} | totalTok=${ev.usage?.totalTokens ?? "?"}`);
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
  await new Promise((r) => setTimeout(r, 350));

  const meta = extractArtifacts(workDir, extTracePath, extStderrPath, {
    run_id,
    phase,
    task_id,
    arm,
    rep,
    attempt,
    worker_id: workerId,
    dsh_version: dshVersion,
    start_iso: startIso,
    end_iso: endIso,
    elapsed_sec: elapsedSec,
    ...result,
  });

  // Clean worker temp dir after completion to keep disk tidy
  try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch {}

  console.log(
    `[W${workerId}][${run_id} a${attempt}] DONE ${elapsedSec}s | arm=${arm} | exit=${meta.exit_code} | timeout=${meta.timed_out} | iso_ok=${meta.isolation_audit.ok} | idx=${meta.index_bytes}B | steps=${meta.steps_count} | vo=${meta.vo_call_count} | tok=${meta.total_tokens}`
  );
  return meta;
}

function isPureInfraFailure(meta) {
  if (meta.index_bytes > 0) return false;
  if (meta.final_reason?.kind === "error") return true;
  if (!meta.got_final && !meta.timed_out) return true;
  if (meta.steps_count === 0) return true;
  return false;
}

function appendKeyRow(phase, row, meta) {
  fs.mkdirSync(META_ROOT, { recursive: true });
  const keyPath = path.join(META_ROOT, `${phase}_key.csv`);
  if (!fs.existsSync(keyPath)) {
    fs.writeFileSync(
      keyPath,
      "run_id,phase,task_id,arm,rep,attempt,worker_id,elapsed_sec,exit_code,timed_out,iso_ok,index_bytes,steps,vo_calls,total_tokens,output_tokens,reasoning_effort,model\n",
      "utf8"
    );
  }
  const reff = meta.model_route?.reasoningEffort || "";
  const mod = meta.model_route?.model || "";
  fs.appendFileSync(
    keyPath,
    `${row.run_id},${phase},${row.task_id},${row.arm},${row.rep},${meta.attempt},${meta.worker_id},${meta.elapsed_sec},${meta.exit_code},${meta.timed_out},${meta.isolation_audit.ok},${meta.index_bytes},${meta.steps_count},${meta.vo_call_count},${meta.total_tokens},${meta.output_tokens},${reff},${mod}\n`,
    "utf8"
  );
}

function recordRerun(row, meta, reason, archiveDir) {
  fs.mkdirSync(META_ROOT, { recursive: true });
  const rerunPath = path.join(META_ROOT, "reruns.csv");
  if (!fs.existsSync(rerunPath)) {
    fs.writeFileSync(rerunPath, "timestamp,run_id,task_id,arm,attempt,reason,archive_dir\n", "utf8");
  }
  const cleanReason = String(reason).replace(/[\r\n,]+/g, " ");
  fs.appendFileSync(
    rerunPath,
    `${new Date().toISOString()},${row.run_id},${row.task_id},${row.arm},${meta.attempt},${cleanReason},${archiveDir}\n`,
    "utf8"
  );
}

function isAlreadyDone(runId) {
  const mp = path.join(RUN_ROOT, runId, "run_meta.json");
  if (!fs.existsSync(mp)) return false;
  try {
    const m = JSON.parse(fs.readFileSync(mp, "utf8"));
    return Boolean(m.index_exists && (m.got_final || m.timed_out));
  } catch {
    return false;
  }
}

async function runWithRetry(row, dshVersion, workerId) {
  for (let attempt = 1; attempt <= 1 + MAX_INFRA_RETRIES; attempt++) {
    const meta = await executeAttempt(row, dshVersion, workerId, attempt);
    if (isPureInfraFailure(meta) && attempt <= MAX_INFRA_RETRIES) {
      const archiveDir = path.join(FAILED_ROOT, `${row.run_id}_a${attempt}_${Date.now()}`);
      fs.mkdirSync(FAILED_ROOT, { recursive: true });
      fs.cpSync(path.join(RUN_ROOT, row.run_id), archiveDir, { recursive: true });
      const reason = meta.final_reason?.error?.message || `exit=${meta.exit_code},index=0,steps=${meta.steps_count}`;
      recordRerun(row, meta, reason, archiveDir);
      console.log(`[W${workerId}][${row.run_id}] Infra failure (${reason}); preserved to ${archiveDir}, retrying after 10s...`);
      await new Promise((r) => setTimeout(r, 10000));
      continue;
    }
    appendKeyRow(row.phase, row, meta);
    return meta;
  }
}

export function selectSchedule(schedule, isPilot, args) {
  const validId = isPilot ? /^p[0-9]{3}$/ : /^r[0-9]{3}$/;
  if (schedule.some(row => !validId.test(row.run_id))) throw new Error("Unexpected run ID in schedule");
  const onlyIdx = args.indexOf("--only");
  const phase = isPilot ? "phase1_pilot" : "phase2_main";
  if (onlyIdx < 0) return { rows: schedule, outputPrefix: phase };
  const id = args[onlyIdx + 1];
  const rows = schedule.filter(row => row.run_id === id);
  if (rows.length !== 1) throw new Error("--only requires exactly one known run ID");
  // A single-run report must never replace the complete data used by Phase 3.
  return { rows, outputPrefix: `${phase}_${id}` };
}

async function main() {
  const args = process.argv.slice(2);
  const isPilot = args.includes("--pilot");
  const isMain = args.includes("--main");
  if (!isPilot && !isMain) {
    console.error("Usage: node run_ft1.mjs <--pilot|--main> [--concurrency N] [--only <run_id>] [--force]");
    process.exit(2);
  }
  const concIdx = args.indexOf("--concurrency");
  const concurrency = Math.max(1, Math.min(6, concIdx >= 0 ? Number(args[concIdx + 1]) || 1 : 1));
  const force = args.includes("--force");

  const schedFile = path.join(EXP_DIR, isPilot ? "pilot_schedule.csv" : "schedule.csv");
  const { rows, outputPrefix } = selectSchedule(parseCsv(schedFile), isPilot, args);

  const pending = force ? rows : rows.filter((r) => !isAlreadyDone(r.run_id));
  const skipped = rows.length - pending.length;

  const dshVersion = execSync(`pwsh -NoProfile -Command "& '${DSH}' --version"`, { encoding: "utf8" }).trim();
  const batchStart = Date.now();
  console.log(
    `Official DSH: ${dshVersion} | Phase: ${isPilot ? "pilot" : "main"} | Total: ${rows.length} | Skipped(done): ${skipped} | Pending: ${pending.length} | Concurrency: ${concurrency}`
  );

  const queue = [...pending];
  const results = [];
  let completedCount = skipped;

  const writeProgress = () => {
    fs.mkdirSync(META_ROOT, { recursive: true });
    const prog = {
      updated_iso: new Date().toISOString(),
      phase: isPilot ? "phase1_pilot" : "phase2_main",
      dsh_version: dshVersion,
      concurrency,
      total: rows.length,
      completed: completedCount,
      remaining: rows.length - completedCount,
      elapsed_min: Number(((Date.now() - batchStart) / 60000).toFixed(1)),
      isolation_failures: results.filter((r) => !r.isolation_audit?.ok).map((r) => r.run_id),
      timeouts: results.filter((r) => r.timed_out).map((r) => r.run_id),
      missing_index: results.filter((r) => !r.index_exists).map((r) => r.run_id),
    };
    fs.writeFileSync(path.join(META_ROOT, `${outputPrefix}_progress.json`), JSON.stringify(prog, null, 2), "utf8");
  };
  writeProgress();

  const workerFn = async (workerId) => {
    // Stagger worker startups by 5s to avoid simultaneous cold-start spikes
    if (workerId > 1) await new Promise((r) => setTimeout(r, (workerId - 1) * 5000));
    while (queue.length > 0) {
      const row = queue.shift();
      if (!row) break;
      const meta = await runWithRetry(row, dshVersion, workerId);
      results.push({ ...row, ...meta });
      completedCount++;
      writeProgress();
      console.log(`=== PROGRESS: ${completedCount}/${rows.length} done (${((Date.now() - batchStart) / 60000).toFixed(1)} min elapsed) ===`);
    }
  };

  await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, pending.length)) }, (_, i) => workerFn(i + 1)));

  // Build final complete summary across all scheduled runs
  const fullSummary = rows.map((row) => {
    const mp = path.join(RUN_ROOT, row.run_id, "run_meta.json");
    const meta = fs.existsSync(mp) ? JSON.parse(fs.readFileSync(mp, "utf8")) : { missing: true };
    return { ...row, ...meta };
  });
  const sumPath = path.join(META_ROOT, `${outputPrefix}_summary.json`);
  fs.writeFileSync(sumPath, JSON.stringify(fullSummary, null, 2), "utf8");
  console.log(`\nALL DONE! Completed ${completedCount}/${rows.length} in ${((Date.now() - batchStart) / 60000).toFixed(1)} min. Summary: ${sumPath}`);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
