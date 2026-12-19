"""FT-1 Phase 4 Production Blind-Review Web Server (v3 — 7-Day Public Edition).

Key features:
  - Zero-interference single-click UX:
      * Pairwise asks ONLY Q1 ("这两张作品，你更喜欢哪一张？") — Q2 removed to prevent
        AI-template priming/demand characteristics (backward-compatible with legacy Q2 rows).
      * Odd-one-out asks ("这三件作品中，哪一件的视觉风格与另外两件最不同？").
      * 1-click zero-form onboarding; optional background role selector on thank-you screen.
  - Ultra-fast mobile experience:
      * Serves 640px lightweight WebP thumbnails (/thumb/<id>) for cards (~20 KB each) and
        1280px WebP originals (/img/<id>) on zoom click.
      * Background preloads all 10 trials in the batch immediately on question 1.
      * Optimistic async answer queue (instant transitions, 3x background retry).
  - 7-day public guardrails:
      * Salted IP-hash rate limiting (45 POSTs/min, 240/hour, 480 distinct answers/IP).
      * Configurable automatic cutoff timestamp (CUTOFF_ISO, e.g. 2026-12-22T23:59:59+08:00).
      * Relative /ft1/ redirects so both https://www.tinxie.art/ft1/ and https://hncszqt.art/ft1/
        share the exact same backend and SQLite database seamlessly.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR") or (HERE / "data"))
PUBLIC_PATH = DATA_DIR / "trials_public.json"
KEY_PATH = DATA_DIR / "trials_key.json"
DEFAULT_DB = HERE / "blind_review.sqlite3"
SAFE_IMG_RE = re.compile(r"^[0-9a-f]{16}\.(?:png|webp|jpg)$")

PUBLIC_DATA = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
TRIALS: dict[str, dict[str, Any]] = PUBLIC_DATA["trials"]
REAL_PW_IDS = [tid for tid, t in TRIALS.items() if t["kind"] == "pairwise"]
REAL_OO_IDS = [tid for tid, t in TRIALS.items() if t["kind"] == "odd_one_out" and not tid.startswith("AC")]
ATT_IDS = [tid for tid in TRIALS if tid.startswith("AC")]


def configured_secret(name: str) -> str:
    value = os.environ.get(name, "").strip()
    file = os.environ.get(name + "_FILE")
    if not value and file:
        value = Path(file).read_text(encoding="utf-8").strip()
    return value


ADMIN_TOKEN = configured_secret("FT1_ADMIN_TOKEN")
# Set an independent, persistent salt to preserve per-IP quotas across restarts.
IP_SALT = configured_secret("FT1_IP_SALT") or secrets.token_hex(32)
if ADMIN_TOKEN and IP_SALT == ADMIN_TOKEN:
    raise ValueError("FT1_IP_SALT and FT1_ADMIN_TOKEN must be independent")


def parse_cutoff(iso_str: str) -> float | None:
    s = (iso_str or "").strip()
    if not s:
        return None
    return datetime.datetime.fromisoformat(s).timestamp()


class RateLimiter:
    """In-memory sliding-window per-IP-hash rate limiter (zero plaintext IP stored)."""

    def __init__(self, max_per_min: int = 45, max_per_hour: int = 240) -> None:
        self.max_per_min = max_per_min
        self.max_per_hour = max_per_hour
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, ip_hash: str) -> bool:
        now = time.time()
        with self._lock:
            dq = self._hits[ip_hash]
            cutoff_hr = now - 3600.0
            while dq and dq[0] < cutoff_hr:
                dq.popleft()
            if len(dq) >= self.max_per_hour:
                return False
            cutoff_min = now - 60.0
            recent_min = sum(1 for ts in dq if ts >= cutoff_min)
            if recent_min >= self.max_per_min:
                return False
            dq.append(now)
            return True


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
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS ip_quota (
                ip_hash TEXT PRIMARY KEY,
                answer_count INTEGER NOT NULL,
                updated_at REAL NOT NULL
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
    rng.shuffle(avail)
    avail.sort(key=lambda tid: counts.get(tid, 0))
    chosen: list[str] = []
    used_tasks: set[str] = set()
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
    role = str(payload.get("role") or "unknown").strip()[:32]
    batch_size = max(4, min(20, int(payload.get("batch_size") or 10)))

    counts = trial_rating_counts(db_path)
    seen = reviewer_seen_trials(db_path, reviewer_id)
    for extra in payload.get("exclude_trials") or []:
        if isinstance(extra, str):
            seen.add(extra)

    rng = random.SystemRandom()
    n_att = 1 if ATT_IDS else 0
    real_target = batch_size - n_att
    n_pw = (real_target + 1) // 2
    n_oo = real_target - n_pw

    picked_pw = sample_least_rated(REAL_PW_IDS, counts, seen, n_pw, rng)
    picked_oo = sample_least_rated(REAL_OO_IDS, counts, seen, n_oo, rng)

    if len(picked_pw) < n_pw:
        picked_oo += sample_least_rated(REAL_OO_IDS, counts, seen | set(picked_oo), n_pw - len(picked_pw), rng)
    if len(picked_oo) < n_oo:
        picked_pw += sample_least_rated(REAL_PW_IDS, counts, seen | set(picked_pw), n_oo - len(picked_oo), rng)

    real_picked = picked_pw + picked_oo
    if not real_picked:
        return {"ok": True, "exhausted": True, "message": "您已完成题库中的全部题目，非常感谢您的参与！"}

    rng.shuffle(real_picked)
    if n_att:
        att_avail = [a for a in ATT_IDS if a not in seen] or list(ATT_IDS)
        att_id = rng.choice(att_avail)
        insert_pos = min(len(real_picked), rng.randint(2, 4))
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
                (submission_id, "LIVE_V3", reviewer_id, nickname, role, now, now, ua[:200]),
            )

    return {
        "ok": True,
        "exhausted": False,
        "submission_id": submission_id,
        "reviewer_id": reviewer_id,
        "trials": [TRIALS[tid] for tid in real_picked],
        "remaining_unseen": max(
            0,
            len(REAL_PW_IDS) + len(REAL_OO_IDS)
            - len(seen & set(REAL_PW_IDS + REAL_OO_IDS))
            - len([x for x in real_picked if not x.startswith("AC")]),
        ),
    }


def save_single_answer(db_path: Path, payload: dict[str, Any], ip_hash: str) -> dict[str, Any]:
    submission_id = str(payload.get("submission_id") or "")
    trial_id = str(payload.get("trial_id") or "")
    if trial_id not in TRIALS:
        raise ValueError("无效的题目编号。")
    t = TRIALS[trial_id]
    if t["kind"] == "pairwise":
        q1 = str(payload.get("q1") or "")
        q2 = str(payload.get("q2") or "")
        if q1 not in ("left", "tie", "right"):
            raise ValueError("请选择左侧、差不多或右侧。")
        if q2 not in ("", "left", "tie", "right"):
            raise ValueError("Q2 选项无效。")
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
        # Soft per-IP cumulative cap (allows full 140-trial bank + 20 attention checks = 160; allows shared NAT up to 480)
        qrow = db.execute("SELECT answer_count FROM ip_quota WHERE ip_hash = ?", (ip_hash,)).fetchone()
        if qrow and int(qrow[0]) >= 480:
            raise ValueError("当前网络提交次数已达上限，感谢您的参与！")

        exists = db.execute("SELECT 1 FROM answers WHERE submission_id = ? AND trial_id = ?", (submission_id, trial_id)).fetchone()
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
            if not exists:
                db.execute(
                    """
                    INSERT INTO ip_quota (ip_hash, answer_count, updated_at) VALUES (?, 1, ?)
                    ON CONFLICT(ip_hash) DO UPDATE SET answer_count = answer_count + 1, updated_at = excluded.updated_at
                    """,
                    (ip_hash, now),
                )
    return {"ok": True, "trial_id": trial_id}


def update_profile(db_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    submission_id = str(payload.get("submission_id") or "")
    role = str(payload.get("role") or "unknown").strip()[:32]
    nickname = str(payload.get("nickname") or "").strip()[:40]
    if role not in ("non_dev", "design", "dev", "other", "unknown"):
        role = "other"
    with closing(sqlite3.connect(db_path, timeout=10)) as db:
        with db:
            if nickname:
                db.execute("UPDATE submissions SET role = ?, nickname = ? WHERE submission_id = ?", (role, nickname, submission_id))
            else:
                db.execute("UPDATE submissions SET role = ? WHERE submission_id = ?", (role, submission_id))
    return {"ok": True}


def coverage_status(db_path: Path, cutoff_ts: float | None, cutoff_iso: str) -> dict[str, Any]:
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
    closed = bool(cutoff_ts is not None and time.time() >= cutoff_ts)
    return {
        "mode": "uniform_live_10q_v3",
        "closed": closed,
        "cutoff_iso": cutoff_iso or None,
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
<title>视觉作品公开双盲测试</title>
<style>
  :root { --bg:#101319; --card:#171b23; --line:#272e3b; --txt:#edf1f7; --mut:#98a2b3; --acc:#4f8cff; --acc2:#22c55e; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font:14px/1.55 system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  .wrap { max-width:1360px; margin:0 auto; padding:16px 16px 40px; }
  header { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding-bottom:10px; margin-bottom:14px; gap:8px; flex-wrap:wrap; }
  header h1 { margin:0; font-size:17px; font-weight:600; }
  .pill { background:#202632; border:1px solid var(--line); border-radius:999px; padding:4px 11px; color:var(--mut); font-size:12px; }
  .pill.ok { color:#86efac; border-color:#1f4d35; background:#12271d; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; }
  .intro { max-width:620px; margin:24px auto; }
  .intro h2 { margin:0 0 10px; font-size:21px; }
  .intro p, .intro li { color:var(--mut); }
  .intro ul { padding-left:18px; margin:10px 0 16px; }
  .stat-bar { display:flex; gap:10px; flex-wrap:wrap; margin:14px 0 18px; }
  .stat-chip { flex:1; min-width:130px; background:#11151d; border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
  .stat-chip b { display:block; font-size:18px; color:var(--txt); }
  .stat-chip span { font-size:12px; color:var(--mut); }
  .btn { cursor:pointer; border:1px solid var(--line); background:#232a36; color:var(--txt); padding:10px 16px; border-radius:9px; font-size:14px; font-weight:500; transition:.12s; touch-action:manipulation; }
  .btn:hover { background:#2d3647; }
  .btn.primary { background:var(--acc); border-color:var(--acc); color:#fff; }
  .btn.primary:hover { filter:brightness(1.08); }
  .btn.active { background:var(--acc); border-color:var(--acc); color:#fff; }
  .btn:disabled { opacity:.45; cursor:not-allowed; }
  .progress-bar { height:6px; background:#232834; border-radius:999px; overflow:hidden; margin-bottom:12px; }
  .progress-fill { height:100%; background:var(--acc); width:0%; transition:width .18s; }
  .toolbar { display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
  .state-tabs { display:flex; gap:6px; flex-wrap:wrap; }
  .state-tabs .btn { padding:5px 10px; font-size:12px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .grid-3 { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
  @media (max-width:860px) {
    .wrap { padding:10px 10px 32px; }
    .card { padding:13px; }
    .grid-2, .grid-3 { grid-template-columns:1fr; gap:10px; }
    .panel img { max-height:36vh; }
  }
  .panel { background:#0d0f14; border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  .panel-head { padding:6px 11px; border-bottom:1px solid var(--line); display:flex; justify-content:space-between; align-items:center; font-weight:600; font-size:12px; color:var(--mut); }
  .panel img { width:100%; display:block; aspect-ratio:16/10; object-fit:contain; background:#090b0f; cursor:zoom-in; }
  .q-block { margin-top:14px; padding-top:12px; border-top:1px solid var(--line); }
  .q-row { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; background:#131720; border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .q-title { font-weight:600; font-size:15px; }
  .choices { display:flex; gap:8px; flex-wrap:wrap; }
  .choices .btn { min-width:98px; padding:11px 16px; }
  .nav { margin-top:14px; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .hint { color:var(--mut); font-size:12px; }
  .role-pills { display:flex; gap:8px; flex-wrap:wrap; justify-content:center; margin:12px 0 18px; }
  #lightbox { position:fixed; inset:0; background:rgba(0,0,0,.93); display:none; align-items:center; justify-content:center; z-index:999; padding:16px; cursor:zoom-out; }
  #lightbox img { max-width:96vw; max-height:94vh; border-radius:6px; }
  .hidden { display:none !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>视觉作品公开双盲测试</h1>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="pill ok" id="saveBadge">每题自动保存</span>
      <span class="pill" id="counterBadge">10 题 · 约 2 分钟</span>
    </div>
  </header>

  <section id="closedSec" class="card intro hidden" style="text-align:center;">
    <h2>本次 7 天公开双盲测试已截止</h2>
    <p>感谢所有评审的参与！我们正在整理统计全部公开数据，结果报告将随后发布。</p>
  </section>

  <section id="introSec" class="card intro">
    <h2>2 分钟帮我们当一次盲评裁判</h2>
    <p>免登录、免填表，随机抽取 <strong>10 道直觉看图题</strong>，每点一次自动保存、随时可停：</p>
    <ul>
      <li><strong>两两对比</strong>：同题两张作品左右随机展示，选出你更喜欢的那一张（允许差不多）。</li>
      <li><strong>三选一</strong>：三张作品中，选出视觉风格与另外两张最不同的那一张。</li>
    </ul>
    <div class="stat-bar">
      <div class="stat-chip"><b id="stUsers">—</b><span>已参与评审</span></div>
      <div class="stat-chip"><b id="stAnswers">—</b><span>累计有效答题</span></div>
      <div class="stat-chip"><b id="stDeadline">开放 7 天</b><span>截止 12 月 22 日</span></div>
    </div>
    <button id="startBtn" class="btn primary" style="width:100%;padding:13px;font-size:16px;">立即开始盲测（10 题 · 约 2 分钟）</button>
    <p class="hint" style="margin-top:10px;text-align:center;">点击图片可放大查看细节 · 凭第一直觉作答即可</p>
    <p id="introMsg" class="hint" style="margin-top:8px;color:#f87171;text-align:center;"></p>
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
        <button class="btn" id="finishEarlyBtn">先到这里</button>
      </div>
      <span class="hint">点击图片可看高清大图 · 选中即自动保存并进入下一题</span>
    </div>
  </section>

  <section id="doneSec" class="card intro hidden" style="text-align:center;">
    <h2 style="color:var(--acc2);">非常感谢您的参与！</h2>
    <p id="doneInfo"></p>
    <div id="roleBox" style="margin-top:16px;padding-top:14px;border-top:1px solid var(--line);">
      <div class="hint">顺手点一下您的背景（选填，仅用于统计分析）：</div>
      <div class="role-pills">
        <button class="btn role-btn" data-role="non_dev">普通用户 / 非开发</button>
        <button class="btn role-btn" data-role="design">设计 / 美术 / 产品</button>
        <button class="btn role-btn" data-role="dev">程序员 / 技术</button>
        <button class="btn role-btn" data-role="other">其他</button>
      </div>
      <div id="roleSaved" class="hint" style="color:var(--acc2);"></div>
    </div>
    <div style="margin-top:18px;display:flex;gap:12px;justify-content:center;">
      <button class="btn hidden" id="retryBtn">重试未保存的答案</button>
      <button class="btn primary" id="moreBtn">再评 10 题（可选）</button>
    </div>
  </section>
</div>

<div id="lightbox"><img id="lbImg" src="" alt="高清预览" /></div>

<script>
const BASE = __BASE_JSON__;
const HAS_THUMBS = __HAS_THUMBS__;
const state = {
  reviewerId: localStorage.getItem('ft1_reviewer_id') || (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)),
  seenTrials: JSON.parse(localStorage.getItem('ft1_seen_trials') || '[]'),
  savedRole: localStorage.getItem('ft1_role') || 'unknown',
  submissionId: null,
  trials: [],
  idx: 0,
  imgStateIdx: 0,
  itemStartMs: 0,
  confirmed: new Set(),
  answers: {},
  pendingQueue: new Map(),
  unsaved: new Map(),
};
localStorage.setItem('ft1_reviewer_id', state.reviewerId);

const $ = (id) => document.getElementById(id);
const fullUrlOf = (p) => BASE + p;
const thumbUrlOf = (p) => HAS_THUMBS ? BASE + p.replace('/img/', '/thumb/') : BASE + p;
function openZoom(src) { $('lbImg').src = src; $('lightbox').style.display = 'flex'; }
$('lightbox').onclick = () => { $('lightbox').style.display = 'none'; };

// Load live blind stats on homepage
fetch(BASE + '/api/status').then(r => r.json()).then(st => {
  if (st.closed) {
    $('introSec').classList.add('hidden');
    $('closedSec').classList.remove('hidden');
    return;
  }
  $('stUsers').textContent = st.unique_reviewers ?? '—';
  $('stAnswers').textContent = st.total_real_answers ?? '—';
}).catch(() => {});

function preloadAllBatch(trials) {
  // Preload state-0 thumbnails for the entire 10-question batch in background (~450KB total)
  trials.forEach((t) => {
    const imgs = t.kind === 'pairwise' ? [t.left_images[0], t.right_images[0]] : t.options.map(o => o.images[0]);
    imgs.forEach((im) => { if (im) { const i = new Image(); i.src = thumbUrlOf(im.url); } });
  });
}

async function sendAnswerWithRetry(body, retries = 3) {
  for (let attempt = 0; attempt < retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
      const resp = await fetch(BASE + '/api/answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      if (resp.ok) {
        const data = await resp.json();
        if (data.ok && data.trial_id === body.trial_id) return true;
      }
      if (resp.status === 400 || resp.status === 403) return false;
    } catch {} finally {
      clearTimeout(timer);
    }
    if (attempt + 1 < retries) await new Promise(r => setTimeout(r, 600 * (attempt + 1)));
  }
  return false;
}

function enqueuePersist(t, a) {
  const body = {
    submission_id: state.submissionId,
    trial_id: t.trial_id,
    elapsed_ms: a.elapsed_ms || 0,
    ...(t.kind === 'pairwise' ? { q1: a.q1, q2: '' } : { choice: a.choice }),
  };
  persistAnswer(body);
}

function persistAnswer(body) {
  const tid = body.trial_id;
  state.confirmed.delete(tid);
  state.unsaved.set(tid, body);
  $('saveBadge').textContent = '正在保存…';
  // Serialize edits to the same trial so an older retry cannot replace a later choice.
  const previous = state.pendingQueue.get(tid) || Promise.resolve();
  const pending = previous.then(() => sendAnswerWithRetry(body)).then(ok => {
    if (state.unsaved.get(tid) !== body) return;
    if (ok) {
      state.unsaved.delete(tid);
      state.confirmed.add(tid);
      if (!state.seenTrials.includes(tid)) {
        state.seenTrials.push(tid);
        try { localStorage.setItem('ft1_seen_trials', JSON.stringify(state.seenTrials)); } catch {}
      }
    }
    $('saveBadge').textContent = state.unsaved.size
      ? `${state.unsaved.size} 题待确认` : `已保存 ${state.confirmed.size} 题`;
  }).catch(() => { $('saveBadge').textContent = '保存失败，请重试'; });
  state.pendingQueue.set(tid, pending);
}

async function startBatch() {
  $('introMsg').textContent = '';
  $('startBtn').disabled = true;
  try {
    const resp = await fetch(BASE + '/api/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        reviewer_id: state.reviewerId,
        role: state.savedRole,
        batch_size: 10,
        exclude_trials: state.seenTrials,
      }),
    });
    const data = await resp.json();
    $('startBtn').disabled = false;
    if (!resp.ok || !data.ok) {
      $('introMsg').textContent = data.error || '加载失败，请重试。';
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
    state.confirmed.clear();
    state.answers = {};
    state.pendingQueue.clear();
    state.unsaved.clear();
    $('saveBadge').textContent = '每题自动保存';
    $('introSec').classList.add('hidden');
    $('doneSec').classList.add('hidden');
    $('trialSec').classList.remove('hidden');
    renderTrial();
    setTimeout(() => preloadAllBatch(state.trials), 150);
  } catch {
    $('startBtn').disabled = false;
    $('introMsg').textContent = '网络连接失败，请刷新重试。';
  }
}

function getAns(tid) {
  if (!state.answers[tid]) state.answers[tid] = { elapsed_ms: 0 };
  return state.answers[tid];
}

function advanceAfterPick() {
  if (state.idx < state.trials.length - 1) {
    state.idx++;
    renderTrial();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    showDone();
  }
}

function renderTrial() {
  const t = state.trials[state.idx];
  state.imgStateIdx = 0;
  state.itemStartMs = Date.now();
  const total = state.trials.length;
  $('counterBadge').textContent = `${state.idx + 1} / ${total}`;
  $('progFill').style.width = `${((state.idx + 1) / total) * 100}%`;
  const kindLabel = t.kind === 'pairwise' ? '两两对比' : '三选一';
  $('trialHeading').textContent = `${kindLabel} — ${t.task_title}`;
  $('trialSub').textContent = `第 ${state.idx + 1}/${total} 题`;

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
  $('prevBtn').disabled = state.idx === 0;
}

function renderGallery(t) {
  const g = $('gallery');
  g.innerHTML = '';
  const si = state.imgStateIdx;
  if (t.kind === 'pairwise') {
    g.className = 'grid-2';
    [['左侧作品', t.left_images], ['右侧作品', t.right_images]].forEach(([title, imgs]) => {
      const img = imgs[Math.min(si, imgs.length - 1)];
      const div = document.createElement('div');
      div.className = 'panel';
      div.innerHTML = `<div class="panel-head"><span>${title}</span><span>${img.label}</span></div><img src="${thumbUrlOf(img.url)}" alt="${title}" />`;
      div.querySelector('img').onclick = () => openZoom(fullUrlOf(img.url));
      g.appendChild(div);
    });
  } else {
    g.className = 'grid-3';
    t.options.forEach((opt) => {
      const img = opt.images[Math.min(si, opt.images.length - 1)];
      const div = document.createElement('div');
      div.className = 'panel';
      div.innerHTML = `<div class="panel-head"><span>作品 ${opt.slot}</span><span>${img.label}</span></div><img src="${thumbUrlOf(img.url)}" alt="作品 ${opt.slot}" />`;
      div.querySelector('img').onclick = () => openZoom(fullUrlOf(img.url));
      g.appendChild(div);
    });
  }
}

function renderQuestions(t) {
  const qb = $('questions');
  qb.innerHTML = '';
  const a = getAns(t.trial_id);
  const row = document.createElement('div');
  row.className = 'q-row';

  if (t.kind === 'pairwise') {
    row.innerHTML = `<div class="q-title">这两张作品，你更喜欢哪一张？</div><div class="choices"></div>`;
    const ch = row.querySelector('.choices');
    [['left', '左侧更好'], ['tie', '差不多'], ['right', '右侧更好']].forEach(([val, txt]) => {
      const b = document.createElement('button');
      b.className = 'btn' + (a.q1 === val ? ' active' : '');
      b.textContent = txt;
      b.onclick = () => {
        a.q1 = val;
        a.elapsed_ms = (a.elapsed_ms || 0) + (Date.now() - state.itemStartMs);
        enqueuePersist(t, a);
        advanceAfterPick();
      };
      ch.appendChild(b);
    });
  } else {
    row.innerHTML = `<div class="q-title">这三件作品中，哪一件的视觉风格与另外两件最不同？</div><div class="choices"></div>`;
    const ch = row.querySelector('.choices');
    ['A', 'B', 'C'].forEach((slot) => {
      const b = document.createElement('button');
      b.className = 'btn' + (a.choice === slot ? ' active' : '');
      b.textContent = '作品 ' + slot;
      b.onclick = () => {
        a.choice = slot;
        a.elapsed_ms = (a.elapsed_ms || 0) + (Date.now() - state.itemStartMs);
        enqueuePersist(t, a);
        advanceAfterPick();
      };
      ch.appendChild(b);
    });
  }
  qb.appendChild(row);
}

async function showDone() {
  $('trialSec').classList.add('hidden');
  $('doneSec').classList.remove('hidden');
  $('moreBtn').disabled = true;
  $('retryBtn').classList.add('hidden');
  $('doneInfo').textContent = '正在确认答案保存情况…';
  await Promise.allSettled(state.pendingQueue.values());
  if (state.unsaved.size) {
    $('doneInfo').textContent = `本轮已保存 ${state.confirmed.size} 题，另有 ${state.unsaved.size} 题未确认保存。请保留此页并重试。`;
    $('retryBtn').classList.remove('hidden');
    return;
  }
  $('moreBtn').disabled = false;
  $('doneInfo').textContent = `本轮已完成并保存 ${state.confirmed.size} 题（累计已评 ${state.seenTrials.length} 题）。7 天后将公开全部统计结果！`;
  if (state.savedRole !== 'unknown') $('roleBox').classList.add('hidden');
}

document.querySelectorAll('.role-btn').forEach((btn) => {
  btn.onclick = async () => {
    const r = btn.dataset.role;
    state.savedRole = r;
    localStorage.setItem('ft1_role', r);
    document.querySelectorAll('.role-btn').forEach(b => b.classList.toggle('active', b === btn));
    $('roleSaved').textContent = '已记录，感谢！';
    if (state.submissionId) {
      fetch(BASE + '/api/profile', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ submission_id: state.submissionId, role: r }),
      }).catch(() => {});
    }
  };
});

$('startBtn').onclick = () => startBatch();
$('prevBtn').onclick = () => { if (state.idx > 0) { state.idx--; renderTrial(); } };
$('finishEarlyBtn').onclick = () => showDone();
$('retryBtn').onclick = () => {
  for (const body of state.unsaved.values()) persistAnswer(body);
  return showDone();
};
$('moreBtn').onclick = () => startBatch();
</script>
</body>
</html>
"""


def make_handler(
    db_path: Path,
    prefix: str,
    images_dir: Path | None,
    thumbs_dir: Path | None,
    image_map: dict[str, str],
    cutoff_ts: float | None,
    cutoff_iso: str,
    limiter: RateLimiter,
):
    norm_prefix = "/" + prefix.strip("/") if prefix.strip("/") else ""
    has_thumbs = thumbs_dir is not None and thumbs_dir.is_dir()
    index_bytes = (
        INDEX_HTML_TEMPLATE
        .replace("__BASE_JSON__", json.dumps(norm_prefix))
        .replace("__HAS_THUMBS__", "true" if has_thumbs else "false")
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _client_ip_hash(self) -> str:
            ip = (
                self.headers.get("CF-Connecting-IP")
                or (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
                or self.headers.get("X-Real-IP")
                or (self.client_address[0] if self.client_address else "unknown")
            )
            return hashlib.sha256(f"{IP_SALT}|{ip}".encode("utf-8")).hexdigest()[:24]

        def _is_closed(self) -> bool:
            return bool(cutoff_ts is not None and time.time() >= cutoff_ts)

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
            u = urlsplit(self.path)
            sub = self._strip_prefix(u.path)
            if sub == "__REDIRECT_SLASH__":
                self.send_response(308)
                self.send_header("Location", norm_prefix + "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if sub is None:
                self._send_json(404, {"error": "not found"})
                return

            if sub in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", index_bytes, cache="no-cache", is_html=True)
                return

            if sub.startswith("/thumb/") or sub.startswith("/img/"):
                is_thumb = sub.startswith("/thumb/")
                oid = sub[len("/thumb/"):] if is_thumb else sub[len("/img/"):]
                if not SAFE_IMG_RE.match(oid):
                    self._send_json(404, {"error": "not found"})
                    return
                fpath: Path | None = None
                if is_thumb and thumbs_dir is not None:
                    cand = thumbs_dir / oid
                    if cand.is_file():
                        fpath = cand
                if fpath is None:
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
                self._send_json(200, coverage_status(db_path, cutoff_ts, cutoff_iso))
                return

            if sub == "/admin/export":
                if not ADMIN_TOKEN:
                    self._send_json(404, {"error": "not found"})
                    return
                auth = self.headers.get("Authorization", "")
                if u.query or not secrets.compare_digest(auth.encode(), f"Bearer {ADMIN_TOKEN}".encode()):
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
            if self._is_closed():
                self._send_json(403, {"ok": False, "error": "本次 7 天公开测试已截止，感谢关注！"})
                return
            ip_hash = self._client_ip_hash()
            if not limiter.allow(ip_hash):
                self._send_json(429, {"ok": False, "error": "操作过于频繁，请稍后再试。"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 256 * 1024:
                self._send_json(400, {"ok": False, "error": "invalid content length"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if sub == "/api/session":
                    self._send_json(200, start_batch_session(db_path, body, self.headers.get("User-Agent", "")))
                    return
                if sub == "/api/answer":
                    self._send_json(200, save_single_answer(db_path, body, ip_hash))
                    return
                if sub == "/api/profile":
                    self._send_json(200, update_profile(db_path, body))
                    return
                self._send_json(404, {"ok": False, "error": "not found"})
            except ValueError as ve:
                self._send_json(400, {"ok": False, "error": str(ve)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return Handler


class BlindServer(ThreadingHTTPServer):
    request_queue_size = 128

    def handle_error(self, request, client_address):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("LISTEN_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    ap.add_argument("--db", default=os.environ.get("DB_PATH", str(DEFAULT_DB)))
    ap.add_argument("--prefix", default=os.environ.get("URL_PREFIX", ""))
    ap.add_argument("--images-dir", default=os.environ.get("IMAGES_DIR", ""))
    ap.add_argument("--thumbs-dir", default=os.environ.get("THUMBS_DIR", ""))
    ap.add_argument("--cutoff-iso", default=os.environ.get("CUTOFF_ISO", ""))
    args = ap.parse_args()

    os.umask(0o077)
    db_path = Path(args.db)
    init_db(db_path)
    images_dir = Path(args.images_dir) if args.images_dir else None
    thumbs_dir = Path(args.thumbs_dir) if args.thumbs_dir else None
    image_map: dict[str, str] = {}
    if images_dir is None and KEY_PATH.is_file():
        image_map = json.loads(KEY_PATH.read_text(encoding="utf-8")).get("image_map", {})

    cutoff_ts = parse_cutoff(args.cutoff_iso)
    limiter = RateLimiter(max_per_min=45, max_per_hour=240)
    srv = BlindServer(
        (args.host, args.port),
        make_handler(db_path, args.prefix, images_dir, thumbs_dir, image_map, cutoff_ts, args.cutoff_iso, limiter),
    )
    print(f"FT-1 Blind Review Server v3 listening on http://{args.host}:{args.port}{args.prefix or '/'} (cutoff={args.cutoff_iso or 'none'})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
