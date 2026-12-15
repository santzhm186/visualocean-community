"""FT-1 Phase 4 Standalone Blind-Review Web Server (Zero External Deps, SQLite WAL).

v2 Upgrade (Uniform Per-Trial Balancing + Instant Per-Question Save):
  - No fixed sequential packets: draws a 10-question balanced mini-batch globally from
    the least-rated trials across all 68 pairwise + 72 odd-one-out items (randomized order,
    covering diverse tasks T1-T6, with 1 attention check placed early at position 3-5).
  - Every single answer is saved immediately via POST /api/answer so reviewers who only
    have 1-2 minutes never lose partial progress; completing 10 questions offers an optional
    "再来 10 题" button.
  - 100% backward-compatible with legacy P1-P6 full-packet submissions already in SQLite.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import time
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR") or (HERE / "data"))
PUBLIC_PATH = DATA_DIR / "trials_public.json"
KEY_PATH = DATA_DIR / "trials_key.json"
DEFAULT_DB = HERE / "blind_review.sqlite3"
SAFE_IMG_RE = re.compile(r"^[0-9a-f]{16}\.(?:png|webp|jpg)$")

PUBLIC_DATA = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
PACKETS: dict[str, list[str]] = PUBLIC_DATA["packets"]
TRIALS: dict[str, dict[str, Any]] = PUBLIC_DATA["trials"]

REAL_PW_IDS = [tid for tid, t in TRIALS.items() if t["kind"] == "pairwise"]
REAL_OO_IDS = [tid for tid, t in TRIALS.items() if t["kind"] == "odd_one_out" and not tid.startswith("AC")]
ATT_IDS = [tid for tid in TRIALS if tid.startswith("AC")]

ADMIN_TOKEN = os.environ.get("FT1_ADMIN_TOKEN", "")
if not ADMIN_TOKEN and os.environ.get("FT1_ADMIN_TOKEN_FILE"):
    ADMIN_TOKEN = Path(os.environ["FT1_ADMIN_TOKEN_FILE"]).read_text(encoding="utf-8").strip()
if not ADMIN_TOKEN:
    ADMIN_TOKEN = "ft1-staff-20261214"


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                submission_id TEXT PRIMARY KEY,
                packet_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                nickname TEXT NOT NULL,
                role TEXT NOT NULL,
                is_dev INTEGER NOT NULL,
                started_at REAL NOT NULL,
                submitted_at REAL NOT NULL,
                duration_sec REAL NOT NULL,
                user_agent TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS answers (
                submission_id TEXT NOT NULL,
                trial_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                q1 TEXT NOT NULL,
                q2 TEXT NOT NULL,
                elapsed_ms INTEGER NOT NULL,
                PRIMARY KEY (submission_id, trial_id)
            ) WITHOUT ROWID
            """
        )
        db.commit()


def trial_rating_counts(db_path: Path) -> dict[str, int]:
    counts = {tid: 0 for tid in REAL_PW_IDS + REAL_OO_IDS}
    with closing(sqlite3.connect(db_path, timeout=10)) as db:
        for tid, cnt in db.execute(
            """
            SELECT a.trial_id, COUNT(*)
            FROM answers a
            JOIN submissions s ON s.submission_id = a.submission_id
            WHERE s.is_dev = 0
            GROUP BY a.trial_id
            """
        ):
            if tid in counts:
                counts[tid] = int(cnt)
    return counts


def reviewer_seen_trials(db_path: Path, reviewer_id: str) -> set[str]:
    if not reviewer_id:
        return set()
    with closing(sqlite3.connect(db_path, timeout=10)) as db:
        return {
            r[0]
            for r in db.execute(
                """
                SELECT DISTINCT a.trial_id
                FROM answers a
                JOIN submissions s ON s.submission_id = a.submission_id
                WHERE s.reviewer_id = ?
                """,
                (reviewer_id,),
            )
        }


def sample_least_rated(pool: list[str], counts: dict[str, int], seen: set[str], k: int, rng: random.Random) -> list[str]:
    avail = [tid for tid in pool if tid not in seen]
    if not avail:
        return []
    # Group by (count, random tie-break) while preferring task diversity (T1-T6)
    rng.shuffle(avail)
    avail.sort(key=lambda tid: counts.get(tid, 0))
    chosen: list[str] = []
    used_tasks: set[str] = set()
    # First pass: take least-rated items favoring unseen tasks within the current mini-batch
    remaining = list(avail)
    while len(chosen) < k and remaining:
        min_c = counts.get(remaining[0], 0)
        band = [tid for tid in remaining if counts.get(tid, 0) <= min_c + 1]
        fresh_task = [tid for tid in band if TRIALS[tid]["task_id"] not in used_tasks]
        pick = fresh_task[0] if fresh_task else band[0]
        chosen.append(pick)
        used_tasks.add(TRIALS[pick]["task_id"])
        remaining.remove(pick)
        if len(used_tasks) >= 6:
            used_tasks.clear()
    return chosen


def start_batch_session(db_path: Path, payload: dict[str, Any], ua: str) -> dict[str, Any]:
    reviewer_id = str(payload.get("reviewer_id") or uuid.uuid4())[:64]
    nickname = str(payload.get("nickname") or "匿名评审").strip()[:40] or "匿名评审"
    role = str(payload.get("role") or "non_dev").strip()[:32]
    batch_size = max(4, min(20, int(payload.get("batch_size") or 10)))

    counts = trial_rating_counts(db_path)
    seen = reviewer_seen_trials(db_path, reviewer_id)
    # Also exclude any trial_ids explicitly sent by client localStorage
    for extra in payload.get("exclude_trials") or []:
        if isinstance(extra, str):
            seen.add(extra)

    rng = random.SystemRandom()
    n_att = 1 if batch_size >= 5 else 0
    real_target = batch_size - n_att
    n_pw = (real_target + 1) // 2
    n_oo = real_target - n_pw

    picked_pw = sample_least_rated(REAL_PW_IDS, counts, seen, n_pw, rng)
    picked_oo = sample_least_rated(REAL_OO_IDS, counts, seen, n_oo, rng)

    # Top up from the other pool if one pool is exhausted for this reviewer
    if len(picked_pw) < n_pw:
        picked_oo += sample_least_rated(REAL_OO_IDS, counts, seen | set(picked_oo), n_pw - len(picked_pw), rng)
    if len(picked_oo) < n_oo:
        picked_pw += sample_least_rated(REAL_PW_IDS, counts, seen | set(picked_pw), n_oo - len(picked_oo), rng)

    real_picked = picked_pw + picked_oo
    if not real_picked:
        return {"ok": True, "exhausted": True, "message": "您已完成题库中的全部题目，非常感谢您的耐心参与！"}

    rng.shuffle(real_picked)
    if n_att and ATT_IDS:
        att_avail = [a for a in ATT_IDS if a not in seen] or list(ATT_IDS)
        att_id = rng.choice(att_avail)
        insert_pos = min(len(real_picked), rng.randint(2, min(4, len(real_picked))))
        real_picked.insert(insert_pos, att_id)

    submission_id = str(uuid.uuid4())
    now = time.time()
    with closing(sqlite3.connect(db_path, timeout=15)) as db:
        with db:
            db.execute(
                """
                INSERT INTO submissions
                (submission_id, packet_id, reviewer_id, nickname, role, is_dev, started_at, submitted_at, duration_sec, user_agent)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?, 0.0, ?)
                """,
                (submission_id, "LIVE", reviewer_id, nickname, role, now, now, ua[:200]),
            )

    return {
        "ok": True,
        "exhausted": False,
        "submission_id": submission_id,
        "reviewer_id": reviewer_id,
        "trials": [TRIALS[tid] for tid in real_picked],
        "remaining_unseen": max(0, len(REAL_PW_IDS) + len(REAL_OO_IDS) - len(seen & set(REAL_PW_IDS + REAL_OO_IDS)) - len([x for x in real_picked if not x.startswith("AC")])),
    }


def save_single_answer(db_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    submission_id = str(payload.get("submission_id") or "")
    trial_id = str(payload.get("trial_id") or "")
    if trial_id not in TRIALS:
        raise ValueError("无效的题目编号。")
    t = TRIALS[trial_id]
    if t["kind"] == "pairwise":
        q1 = str(payload.get("q1") or "")
        q2 = str(payload.get("q2") or "")
        if q1 not in ("left", "tie", "right") or q2 not in ("left", "tie", "right"):
            raise ValueError("请完成两道选择题。")
    else:
        q1 = str(payload.get("choice") or "")
        q2 = ""
        if q1 not in ("A", "B", "C"):
            raise ValueError("请选择 A / B / C。")

    elapsed_ms = max(0, min(600000, int(payload.get("elapsed_ms") or 0)))
    now = time.time()

    with closing(sqlite3.connect(db_path, timeout=15)) as db:
        row = db.execute("SELECT started_at FROM submissions WHERE submission_id = ?", (submission_id,)).fetchone()
        if not row:
            raise ValueError("评测会话不存在或已过期，请刷新页面重新开始。")
        duration_sec = max(0.0, min(7200.0, now - float(row[0])))
        with db:
            db.execute(
                """
                INSERT INTO answers (submission_id, trial_id, kind, q1, q2, elapsed_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(submission_id, trial_id)
                DO UPDATE SET q1=excluded.q1, q2=excluded.q2, elapsed_ms=excluded.elapsed_ms
                """,
                (submission_id, trial_id, t["kind"], q1, q2, elapsed_ms),
            )
            db.execute(
                "UPDATE submissions SET submitted_at = ?, duration_sec = ? WHERE submission_id = ?",
                (now, duration_sec, submission_id),
            )
    return {"ok": True, "trial_id": trial_id}


def coverage_status(db_path: Path) -> dict[str, Any]:
    counts = trial_rating_counts(db_path)
    pw_vals = [counts[tid] for tid in REAL_PW_IDS]
    oo_vals = [counts[tid] for tid in REAL_OO_IDS]
    all_vals = pw_vals + oo_vals
    with closing(sqlite3.connect(db_path, timeout=10)) as db:
        total_answers = db.execute(
            "SELECT COUNT(*) FROM answers a JOIN submissions s ON s.submission_id=a.submission_id WHERE s.is_dev=0 AND a.trial_id NOT LIKE 'AC%'"
        ).fetchone()[0]
        active_sessions = db.execute(
            "SELECT COUNT(DISTINCT a.submission_id) FROM answers a JOIN submissions s ON s.submission_id=a.submission_id WHERE s.is_dev=0"
        ).fetchone()[0]
        unique_reviewers = db.execute(
            "SELECT COUNT(DISTINCT s.reviewer_id) FROM answers a JOIN submissions s ON s.submission_id=a.submission_id WHERE s.is_dev=0"
        ).fetchone()[0]
    target = 5
    return {
        "mode": "uniform_live_10q",
        "total_real_answers": int(total_answers),
        "active_sessions": int(active_sessions),
        "unique_reviewers": int(unique_reviewers),
        "pairwise": {
            "total_trials": len(pw_vals),
            "covered_ge_1": sum(1 for v in pw_vals if v >= 1),
            "covered_ge_5": sum(1 for v in pw_vals if v >= target),
            "min": min(pw_vals) if pw_vals else 0,
            "avg": round(sum(pw_vals) / len(pw_vals), 2) if pw_vals else 0.0,
            "max": max(pw_vals) if pw_vals else 0,
        },
        "odd_one_out": {
            "total_trials": len(oo_vals),
            "covered_ge_1": sum(1 for v in oo_vals if v >= 1),
            "covered_ge_5": sum(1 for v in oo_vals if v >= target),
            "min": min(oo_vals) if oo_vals else 0,
            "avg": round(sum(oo_vals) / len(oo_vals), 2) if oo_vals else 0.0,
            "max": max(oo_vals) if oo_vals else 0,
        },
        "target_per_trial": target,
        "ready_for_analysis": all(v >= target for v in all_vals),
    }


INDEX_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>界面与视觉作品盲评</title>
<style>
  :root { --bg:#111318; --card:#181c23; --line:#2a303c; --txt:#e8ecf2; --mut:#9aa3b2; --acc:#4f8cff; --acc2:#22c55e; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font:14px/1.55 system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  .wrap { max-width:1360px; margin:0 auto; padding:20px 20px 48px; }
  header { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding-bottom:12px; margin-bottom:18px; gap:12px; flex-wrap:wrap; }
  header h1 { margin:0; font-size:18px; font-weight:600; }
  .pill { background:#222834; border:1px solid var(--line); border-radius:999px; padding:4px 12px; color:var(--mut); font-size:12px; }
  .pill.ok { color:#86efac; border-color:#1f4d35; background:#12271d; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:22px; }
  .intro { max-width:680px; margin:32px auto; }
  .intro h2 { margin:0 0 10px; font-size:20px; }
  .intro p, .intro li { color:var(--mut); }
  .field { margin:14px 0; }
  .field label { display:block; margin-bottom:6px; font-weight:500; }
  input[type=text], select { width:100%; padding:10px 12px; background:#0f1217; border:1px solid var(--line); border-radius:8px; color:var(--txt); font-size:14px; }
  .btn { cursor:pointer; border:1px solid var(--line); background:#232a36; color:var(--txt); padding:10px 18px; border-radius:8px; font-size:14px; font-weight:500; transition:.12s; }
  .btn:hover { background:#2d3647; }
  .btn.primary { background:var(--acc); border-color:var(--acc); color:#fff; }
  .btn.primary:hover { filter:brightness(1.08); }
  .btn.active { background:var(--acc); border-color:var(--acc); color:#fff; }
  .btn:disabled { opacity:.45; cursor:not-allowed; }
  .progress-bar { height:6px; background:#232834; border-radius:999px; overflow:hidden; margin-bottom:16px; }
  .progress-fill { height:100%; background:var(--acc); width:0%; transition:width .2s; }
  .toolbar { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:12px; }
  .state-tabs { display:flex; gap:6px; flex-wrap:wrap; }
  .state-tabs .btn { padding:5px 11px; font-size:12px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .grid-3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
  @media (max-width:960px) { .grid-2, .grid-3 { grid-template-columns:1fr; } }
  .panel { background:#0e1015; border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  .panel-head { padding:8px 12px; border-bottom:1px solid var(--line); display:flex; justify-content:space-between; align-items:center; font-weight:600; font-size:13px; color:var(--mut); }
  .panel img { width:100%; display:block; aspect-ratio:16/10; object-fit:contain; background:#090b0f; cursor:zoom-in; }
  .q-block { margin-top:16px; padding-top:14px; border-top:1px solid var(--line); display:grid; gap:12px; }
  .q-row { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; background:#141820; border:1px solid var(--line); border-radius:10px; padding:12px 16px; }
  .q-title { font-weight:600; font-size:15px; }
  .choices { display:flex; gap:8px; flex-wrap:wrap; }
  .choices .btn { min-width:96px; }
  .nav { margin-top:18px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .hint { color:var(--mut); font-size:12px; }
  #lightbox { position:fixed; inset:0; background:rgba(0,0,0,.92); display:none; align-items:center; justify-content:center; z-index:999; padding:20px; cursor:zoom-out; }
  #lightbox img { max-width:96vw; max-height:94vh; border-radius:6px; box-shadow:0 12px 48px rgba(0,0,0,.7); }
  .hidden { display:none !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>界面与视觉作品盲评</h1>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="pill ok" id="saveBadge">每题自动保存</span>
      <span class="pill" id="counterBadge">短测 · 10 题</span>
    </div>
  </header>

  <section id="introSec" class="card intro">
    <h2>欢迎参与匿名视觉盲评</h2>
    <p>系统会从题库中随机均衡抽取 <strong>10 道看图选择题（仅需 2–3 分钟）</strong>，<strong>每答一题立即自动保存</strong>，中途有事随时可停，答完一轮也可自愿再评 10 题：</p>
    <ul>
      <li><strong>两两对比</strong>：同题两件作品左右随机展示，凭直觉判断“哪张整体更好看”以及“哪张更不像 AI 通用模板”（允许平局）。</li>
      <li><strong>三选一挑异类</strong>：三件作品中有两件同源、一件不同，选出“与另外两件不是同一个来源”的那一件。</li>
    </ul>
    <p class="hint">点击任意图片可全屏放大；包含多个交互状态的作品可点击上方状态标签同步切换。</p>
    <div class="field">
      <label for="nick">匿名代号（可选）</label>
      <input id="nick" type="text" placeholder="留空则匿名" maxlength="40" />
    </div>
    <div class="field">
      <label for="role">您的背景</label>
      <select id="role">
        <option value="non_dev">非软件开发 / 普通用户</option>
        <option value="design">视觉设计 / 美术 / 产品</option>
        <option value="dev">软件开发 / 工程技术</option>
        <option value="other">其他</option>
      </select>
    </div>
    <button id="startBtn" class="btn primary" style="width:100%;margin-top:8px;">开始盲评（10 题 · 约 2 分钟）</button>
    <p id="introMsg" class="hint" style="margin-top:10px;color:#f87171;"></p>
  </section>

  <section id="trialSec" class="card hidden">
    <div class="progress-bar"><div class="progress-fill" id="progFill"></div></div>
    <div class="toolbar">
      <div>
        <strong id="trialHeading"></strong>
        <span class="hint" id="trialSub" style="margin-left:8px;"></span>
      </div>
      <div class="state-tabs" id="stateTabs"></div>
    </div>
    <div id="gallery"></div>
    <div class="q-block" id="questions"></div>
    <div class="nav">
      <div style="display:flex;gap:8px;">
        <button class="btn" id="prevBtn">上一题</button>
        <button class="btn" id="finishEarlyBtn">先到这里（已答自动生效）</button>
      </div>
      <span class="hint">点击图片可放大 · 凭直觉作答即可</span>
      <button class="btn primary" id="nextBtn">下一题</button>
    </div>
  </section>

  <section id="doneSec" class="card intro hidden" style="text-align:center;">
    <h2 style="color:var(--acc2);">感谢您的参与！</h2>
    <p id="doneInfo"></p>
    <div style="margin-top:18px;display:flex;gap:12px;justify-content:center;">
      <button class="btn primary" id="moreBtn">再来 10 题（可选）</button>
    </div>
  </section>
</div>

<div id="lightbox"><img id="lbImg" src="" alt="zoom" /></div>

<script>
const BASE = __BASE_JSON__;
const state = {
  reviewerId: localStorage.getItem('ft1_reviewer_id') || (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)),
  seenTrials: JSON.parse(localStorage.getItem('ft1_seen_trials') || '[]'),
  submissionId: null,
  trials: [],
  idx: 0,
  imgStateIdx: 0,
  itemStartMs: 0,
  savedCount: 0,
  answers: {},
};
localStorage.setItem('ft1_reviewer_id', state.reviewerId);

const $ = (id) => document.getElementById(id);
const urlOf = (p) => BASE + p;
function openZoom(src) { $('lbImg').src = src; $('lightbox').style.display = 'flex'; }
$('lightbox').onclick = () => { $('lightbox').style.display = 'none'; };

async function startBatch() {
  $('introMsg').textContent = '';
  $('startBtn').disabled = true;
  const resp = await fetch(urlOf('/api/session'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      reviewer_id: state.reviewerId,
      nickname: $('nick').value,
      role: $('role').value,
      batch_size: 10,
      exclude_trials: state.seenTrials,
    }),
  });
  const data = await resp.json();
  $('startBtn').disabled = false;
  if (!resp.ok || !data.ok) {
    $('introMsg').textContent = data.error || '无法加载题目，请稍后重试。';
    return;
  }
  if (data.exhausted) {
    $('introSec').classList.add('hidden');
    $('trialSec').classList.add('hidden');
    $('doneSec').classList.remove('hidden');
    $('doneInfo').textContent = data.message;
    $('moreBtn').classList.add('hidden');
    return;
  }
  state.submissionId = data.submission_id;
  state.trials = data.trials;
  state.idx = 0;
  state.savedCount = 0;
  state.answers = {};
  $('introSec').classList.add('hidden');
  $('doneSec').classList.add('hidden');
  $('trialSec').classList.remove('hidden');
  renderTrial();
}

function getAns(tid) {
  if (!state.answers[tid]) state.answers[tid] = { elapsed_ms: 0 };
  return state.answers[tid];
}

function isTrialComplete(t) {
  const a = state.answers[t.trial_id];
  if (!a) return false;
  if (t.kind === 'pairwise') return Boolean(a.q1 && a.q2);
  return Boolean(a.choice);
}

function preloadTrial(t) {
  if (!t) return;
  const imgs = t.kind === 'pairwise'
    ? [...t.left_images, ...t.right_images]
    : t.options.flatMap((o) => o.images);
  imgs.forEach((im) => { const i = new Image(); i.src = urlOf(im.url); });
}

async function persistCurrent(t) {
  const a = state.answers[t.trial_id];
  if (!isTrialComplete(t)) return false;
  $('saveBadge').textContent = '保存中...';
  const body = {
    submission_id: state.submissionId,
    trial_id: t.trial_id,
    elapsed_ms: a.elapsed_ms || 0,
    ...(t.kind === 'pairwise' ? { q1: a.q1, q2: a.q2 } : { choice: a.choice }),
  };
  const resp = await fetch(urlOf('/api/answer'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok || !data.ok) {
    $('saveBadge').textContent = '保存失败，请重试';
    alert('保存失败：' + (data.error || resp.statusText));
    return false;
  }
  if (!a._saved) {
    a._saved = true;
    state.savedCount++;
    if (!state.seenTrials.includes(t.trial_id)) {
      state.seenTrials.push(t.trial_id);
      localStorage.setItem('ft1_seen_trials', JSON.stringify(state.seenTrials));
    }
  }
  $('saveBadge').textContent = `已自动保存 ${state.savedCount} 题`;
  return true;
}

function renderTrial() {
  const t = state.trials[state.idx];
  state.imgStateIdx = 0;
  state.itemStartMs = Date.now();
  const total = state.trials.length;
  $('counterBadge').textContent = `${state.idx + 1} / ${total}`;
  $('progFill').style.width = `${((state.idx + 1) / total) * 100}%`;
  const kindLabel = t.kind === 'pairwise' ? '两两对比' : '三选一挑异类';
  $('trialHeading').textContent = `${kindLabel} — ${t.task_title}`;
  $('trialSub').textContent = `本轮第 ${state.idx + 1}/${total} 题`;

  const sampleImgs = t.kind === 'pairwise' ? t.left_images : t.options[0].images;
  const tabs = $('stateTabs');
  tabs.innerHTML = '';
  if (sampleImgs.length > 1) {
    sampleImgs.forEach((im, sIdx) => {
      const b = document.createElement('button');
      b.className = 'btn' + (sIdx === 0 ? ' active' : '');
      b.textContent = im.label;
      b.onclick = () => { state.imgStateIdx = sIdx; renderGallery(t); [...tabs.children].forEach((c, i) => c.classList.toggle('active', i === sIdx)); };
      tabs.appendChild(b);
    });
  }

  renderGallery(t);
  renderQuestions(t);
  preloadTrial(state.trials[state.idx + 1]);
  $('prevBtn').disabled = state.idx === 0;
  const nextBtn = $('nextBtn');
  nextBtn.textContent = state.idx === total - 1 ? '完成本轮' : '下一题';
  nextBtn.disabled = !isTrialComplete(t);
}

function renderGallery(t) {
  const g = $('gallery');
  g.innerHTML = '';
  const si = state.imgStateIdx;
  if (t.kind === 'pairwise') {
    g.className = 'grid-2';
    [['左侧作品', t.left_images], ['右侧作品', t.right_images]].forEach(([title, imgs]) => {
      const img = imgs[Math.min(si, imgs.length - 1)];
      const fullUrl = urlOf(img.url);
      const div = document.createElement('div');
      div.className = 'panel';
      div.innerHTML = `<div class="panel-head"><span>${title}</span><span>${img.label}</span></div><img src="${fullUrl}" alt="${title}" />`;
      div.querySelector('img').onclick = () => openZoom(fullUrl);
      g.appendChild(div);
    });
  } else {
    g.className = 'grid-3';
    t.options.forEach((opt) => {
      const img = opt.images[Math.min(si, opt.images.length - 1)];
      const fullUrl = urlOf(img.url);
      const div = document.createElement('div');
      div.className = 'panel';
      div.innerHTML = `<div class="panel-head"><span>作品 ${opt.slot}</span><span>${img.label}</span></div><img src="${fullUrl}" alt="作品 ${opt.slot}" />`;
      div.querySelector('img').onclick = () => openZoom(fullUrl);
      g.appendChild(div);
    });
  }
}

function renderQuestions(t) {
  const qb = $('questions');
  qb.innerHTML = '';
  const a = getAns(t.trial_id);
  const onPick = () => {
    a.elapsed_ms = (a.elapsed_ms || 0) + (Date.now() - state.itemStartMs);
    state.itemStartMs = Date.now();
    $('nextBtn').disabled = !isTrialComplete(t);
    if (isTrialComplete(t)) persistCurrent(t);
  };

  if (t.kind === 'pairwise') {
    const defs = [
      ['q1', '1. 哪张整体更好看？'],
      ['q2', '2. 哪张更不像 AI 生成的通用模板？'],
    ];
    defs.forEach(([key, label]) => {
      const row = document.createElement('div');
      row.className = 'q-row';
      row.innerHTML = `<div class="q-title">${label}</div><div class="choices"></div>`;
      const ch = row.querySelector('.choices');
      [['left', '左侧更好'], ['tie', '平局 / 差不多'], ['right', '右侧更好']].forEach(([val, txt]) => {
        const b = document.createElement('button');
        b.className = 'btn' + (a[key] === val ? ' active' : '');
        b.textContent = txt;
        b.onclick = () => {
          a[key] = val;
          [...ch.children].forEach((c) => c.classList.remove('active'));
          b.classList.add('active');
          onPick();
        };
        ch.appendChild(b);
      });
      qb.appendChild(row);
    });
  } else {
    const row = document.createElement('div');
    row.className = 'q-row';
    row.innerHTML = `<div class="q-title">这三件作品中，哪一件和另外两件不是同一个来源？</div><div class="choices"></div>`;
    const ch = row.querySelector('.choices');
    ['A', 'B', 'C'].forEach((slot) => {
      const b = document.createElement('button');
      b.className = 'btn' + (a.choice === slot ? ' active' : '');
      b.textContent = '作品 ' + slot;
      b.onclick = () => {
        a.choice = slot;
        [...ch.children].forEach((c) => c.classList.remove('active'));
        b.classList.add('active');
        onPick();
      };
      ch.appendChild(b);
    });
    qb.appendChild(row);
  }
}

function showDone() {
  $('trialSec').classList.add('hidden');
  $('doneSec').classList.remove('hidden');
  $('doneInfo').textContent = `本轮已自动保存 ${state.savedCount} 题（累计已评 ${state.seenTrials.length} 题）。您的每一题都已生效！`;
}

$('startBtn').onclick = () => startBatch();
$('prevBtn').onclick = () => { if (state.idx > 0) { state.idx--; renderTrial(); } };
$('finishEarlyBtn').onclick = async () => {
  const t = state.trials[state.idx];
  if (isTrialComplete(t)) await persistCurrent(t);
  showDone();
};
$('nextBtn').onclick = async () => {
  const t = state.trials[state.idx];
  if (!isTrialComplete(t)) return;
  $('nextBtn').disabled = true;
  const ok = await persistCurrent(t);
  if (!ok) { $('nextBtn').disabled = false; return; }
  if (state.idx < state.trials.length - 1) {
    state.idx++;
    renderTrial();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    showDone();
  }
};
$('moreBtn').onclick = () => startBatch();
</script>
</body>
</html>
"""


def make_handler(db_path: Path, prefix: str, images_dir: Path | None, image_map: dict[str, str], public_origin: str):
    norm_prefix = "/" + prefix.strip("/") if prefix.strip("/") else ""
    index_bytes = INDEX_HTML_TEMPLATE.replace("__BASE_JSON__", json.dumps(norm_prefix)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _security_headers(self, *, is_html: bool = False) -> None:
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()")
            if is_html:
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; form-action 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'",
                )

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)

        def _send_bytes(self, status: int, ctype: str, data: bytes, *, cache: str = "no-store", is_html: bool = False) -> None:
            self.send_response(status)
            self._security_headers(is_html=is_html)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _strip_prefix(self, raw_path: str) -> str | None:
            if not norm_prefix:
                return raw_path
            if raw_path == norm_prefix:
                return "__REDIRECT_SLASH__"
            if raw_path.startswith(norm_prefix + "/"):
                return raw_path[len(norm_prefix):]
            return None

        def do_GET(self) -> None:
            if public_origin and (self.headers.get("X-Forwarded-Proto") or "").lower() == "http":
                self.send_response(308)
                self.send_header("Location", public_origin + self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            u = urlsplit(self.path)
            sub = self._strip_prefix(u.path)
            if sub == "__REDIRECT_SLASH__":
                self.send_response(308)
                self.send_header("Location", (public_origin + norm_prefix + "/") if public_origin else (norm_prefix + "/"))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if sub is None:
                self._send_json(404, {"error": "not found"})
                return

            if sub in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", index_bytes, cache="no-cache", is_html=True)
                return

            if sub.startswith("/img/"):
                oid = sub[len("/img/"):]
                if not SAFE_IMG_RE.match(oid):
                    self._send_json(404, {"error": "not found"})
                    return
                fpath: Path | None = None
                if images_dir is not None:
                    cand = images_dir / oid
                    if cand.is_file():
                        fpath = cand
                elif oid in image_map:
                    cand = Path(image_map[oid])
                    if cand.is_file():
                        fpath = cand
                if not fpath:
                    self._send_json(404, {"error": "not found"})
                    return
                ctype = "image/webp" if fpath.suffix == ".webp" else ("image/jpeg" if fpath.suffix == ".jpg" else "image/png")
                self._send_bytes(200, ctype, fpath.read_bytes(), cache="public, max-age=604800, immutable")
                return

            if sub == "/api/status":
                self._send_json(200, coverage_status(db_path))
                return

            if sub == "/admin/export":
                qs = parse_qs(u.query)
                if qs.get("token", [""])[0] != ADMIN_TOKEN:
                    self._send_json(403, {"error": "forbidden"})
                    return
                with closing(sqlite3.connect(db_path, timeout=10)) as db:
                    db.row_factory = sqlite3.Row
                    subs = [dict(r) for r in db.execute("SELECT * FROM submissions ORDER BY submitted_at")]
                    ans = [dict(r) for r in db.execute("SELECT * FROM answers")]
                self._send_json(200, {"submissions": subs, "answers": ans})
                return

            self._send_json(404, {"error": "not found"})

        do_HEAD = do_GET

        def do_POST(self) -> None:
            u = urlsplit(self.path)
            sub = self._strip_prefix(u.path)
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 256 * 1024:
                self._send_json(400, {"ok": False, "error": "invalid content length"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if sub == "/api/session":
                    res = start_batch_session(db_path, body, self.headers.get("User-Agent", ""))
                    self._send_json(200, res)
                    return
                if sub == "/api/answer":
                    res = save_single_answer(db_path, body)
                    self._send_json(200, res)
                    return
                self._send_json(404, {"ok": False, "error": "not found"})
            except ValueError as ve:
                self._send_json(400, {"ok": False, "error": str(ve)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return Handler


class BlindServer(ThreadingHTTPServer):
    request_queue_size = 64

    def handle_error(self, request, client_address):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("LISTEN_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    ap.add_argument("--db", default=os.environ.get("DB_PATH", str(DEFAULT_DB)))
    ap.add_argument("--prefix", default=os.environ.get("URL_PREFIX", ""))
    ap.add_argument("--images-dir", default=os.environ.get("IMAGES_DIR", ""))
    ap.add_argument("--public-origin", default=os.environ.get("PUBLIC_ORIGIN", ""))
    args = ap.parse_args()

    os.umask(0o077)
    db_path = Path(args.db)
    init_db(db_path)
    images_dir = Path(args.images_dir) if args.images_dir else None
    image_map: dict[str, str] = {}
    if images_dir is None and KEY_PATH.is_file():
        image_map = json.loads(KEY_PATH.read_text(encoding="utf-8")).get("image_map", {})

    srv = BlindServer((args.host, args.port), make_handler(db_path, args.prefix, images_dir, image_map, args.public_origin.rstrip("/")))
    print(f"FT-1 Blind Review Server v2 listening on http://{args.host}:{args.port}{args.prefix or '/'} (DB: {db_path})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
