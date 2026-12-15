"""FT-1 Phase 4 Standalone Blind-Review Web Server (Zero External Deps, SQLite WAL).

Serves opaque hashed screenshots (/img/<hash>.png), auto-balances 6 short packets
(25-26 items each: pairwise + odd-one-out + 2 attention checks), and exposes zero
arm/character/hypothesis information to reviewers.

Usage:
  python server.py --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import time
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PUBLIC_PATH = DATA_DIR / "trials_public.json"
KEY_PATH = DATA_DIR / "trials_key.json"
DEFAULT_DB = HERE / "blind_review.sqlite3"

PUBLIC_DATA = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
KEY_DATA = json.loads(KEY_PATH.read_text(encoding="utf-8"))
IMAGE_MAP: dict[str, str] = KEY_DATA["image_map"]
PACKETS: dict[str, list[str]] = PUBLIC_DATA["packets"]
TRIALS: dict[str, dict[str, Any]] = PUBLIC_DATA["trials"]
ADMIN_TOKEN = os.environ.get("FT1_ADMIN_TOKEN", "ft1-staff-20261214")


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


def packet_counts(db_path: Path) -> dict[str, int]:
    counts = {pid: 0 for pid in PACKETS}
    with closing(sqlite3.connect(db_path, timeout=10)) as db:
        for pid, cnt in db.execute("SELECT packet_id, COUNT(*) FROM submissions GROUP BY packet_id"):
            if pid in counts:
                counts[pid] = int(cnt)
    return counts


def choose_packet(db_path: Path, exclude: set[str]) -> str | None:
    counts = packet_counts(db_path)
    candidates = [(cnt, pid) for pid, cnt in counts.items() if pid not in exclude]
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][1]


def validate_and_save(db_path: Path, payload: dict[str, Any], ua: str) -> dict[str, Any]:
    packet_id = str(payload.get("packet_id") or "")
    if packet_id not in PACKETS:
        raise ValueError("无效的问卷分组编号。")
    expected_ids = set(PACKETS[packet_id])
    answers = payload.get("answers")
    if not isinstance(answers, dict) or set(answers.keys()) != expected_ids:
        raise ValueError("请完成本组全部题目后再提交。")

    submission_id = str(uuid.uuid4())
    reviewer_id = str(payload.get("reviewer_id") or uuid.uuid4())[:64]
    nickname = str(payload.get("nickname") or "匿名评审").strip()[:40] or "匿名评审"
    role = str(payload.get("role") or "other").strip()[:32]
    is_dev = 1 if payload.get("is_dev") else 0
    now = time.time()
    started_at = float(payload.get("started_at") or now)
    duration_sec = max(0.0, min(7200.0, now - started_at))

    rows = []
    for tid in PACKETS[packet_id]:
        t = TRIALS[tid]
        ans = answers.get(tid)
        if not isinstance(ans, dict):
            raise ValueError(f"题目 {tid} 回答格式无效。")
        if t["kind"] == "pairwise":
            q1 = str(ans.get("q1") or "")
            q2 = str(ans.get("q2") or "")
            if q1 not in ("left", "tie", "right") or q2 not in ("left", "tie", "right"):
                raise ValueError(f"成对题 {tid} 选项无效。")
            rows.append((submission_id, tid, "pairwise", q1, q2, int(ans.get("elapsed_ms") or 0)))
        else:
            q1 = str(ans.get("choice") or "")
            if q1 not in ("A", "B", "C"):
                raise ValueError(f"三选一题 {tid} 选项无效。")
            rows.append((submission_id, tid, "odd_one_out", q1, "", int(ans.get("elapsed_ms") or 0)))

    with closing(sqlite3.connect(db_path, timeout=15)) as db:
        with db:
            db.execute(
                """
                INSERT INTO submissions
                (submission_id, packet_id, reviewer_id, nickname, role, is_dev, started_at, submitted_at, duration_sec, user_agent)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (submission_id, packet_id, reviewer_id, nickname, role, is_dev, started_at, now, duration_sec, ua[:200]),
            )
            db.executemany(
                "INSERT INTO answers (submission_id, trial_id, kind, q1, q2, elapsed_ms) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
    return {"ok": True, "submission_id": submission_id, "packet_id": packet_id, "count": len(rows)}


INDEX_HTML = r"""<!DOCTYPE html>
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
  .nav { margin-top:18px; display:flex; justify-content:space-between; align-items:center; gap:10px; }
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
      <span class="pill" id="packetBadge">准备中</span>
      <span class="pill" id="counterBadge">—</span>
    </div>
  </header>

  <section id="introSec" class="card intro">
    <h2>欢迎参与匿名视觉盲评</h2>
    <p>本问卷包含约 25 道看图选择题（预计 8–10 分钟），分为两部分：</p>
    <ul>
      <li><strong>前半部分（两两对比）</strong>：同一题目的两件作品左右随机展示，请凭直觉判断“哪张整体更好看”以及“哪张更不像通用模板”，允许平局。</li>
      <li><strong>后半部分（三选一挑异类）</strong>：三件作品中，有两件来自同一来源、一件来自另一来源，请选出“与另外两件不同”的那一件。</li>
    </ul>
    <p class="hint">点击任意图片可放大查看细节；如作品包含多个交互状态，可点击上方状态按钮同步切换对比。</p>
    <div class="field">
      <label for="nick">匿名代号（可选，用于区分不同评审）</label>
      <input id="nick" type="text" placeholder="例如：评审01 / 小明（留空则匿名）" maxlength="40" />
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
    <div class="field">
      <label style="display:flex;align-items:center;gap:8px;font-weight:400;cursor:pointer;">
        <input id="isDev" type="checkbox" /> 我参与过本项目或本题库的开发（仅用于统计隔离，请如实勾选）
      </label>
    </div>
    <button id="startBtn" class="btn primary" style="width:100%;margin-top:8px;">开始评测</button>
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
      <button class="btn" id="prevBtn">上一题</button>
      <span class="hint">点击图片可全屏放大 · 请完全凭视觉直觉作答</span>
      <button class="btn primary" id="nextBtn">下一题</button>
    </div>
  </section>

  <section id="doneSec" class="card intro hidden" style="text-align:center;">
    <h2 style="color:var(--acc2);">提交成功，非常感谢您的参与！</h2>
    <p id="doneInfo"></p>
    <div style="margin-top:18px;display:flex;gap:12px;justify-content:center;">
      <button class="btn primary" id="moreBtn">再评下一组（可选）</button>
    </div>
  </section>
</div>

<div id="lightbox" onclick="this.style.display='none'"><img id="lbImg" src="" alt="zoom" /></div>

<script>
const state = {
  reviewerId: localStorage.getItem('ft1_reviewer_id') || (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)),
  donePackets: JSON.parse(localStorage.getItem('ft1_done_packets') || '[]'),
  packetId: null,
  trials: [],
  idx: 0,
  imgStateIdx: 0,
  startedAt: 0,
  itemStartMs: 0,
  answers: {},
};
localStorage.setItem('ft1_reviewer_id', state.reviewerId);

const $ = (id) => document.getElementById(id);
function openZoom(src) { $('lbImg').src = src; $('lightbox').style.display = 'flex'; }

async function loadPacket() {
  $('introMsg').textContent = '';
  const q = encodeURIComponent(state.donePackets.join(','));
  const resp = await fetch('/api/assign?exclude=' + q);
  const data = await resp.json();
  if (!resp.ok || !data.packet_id) {
    $('introMsg').textContent = data.message || '您已完成全部 6 组问卷，非常感谢！';
    return false;
  }
  state.packetId = data.packet_id;
  state.trials = data.trials;
  state.idx = 0;
  state.answers = {};
  state.startedAt = Date.now() / 1000;
  $('packetBadge').textContent = '问卷组 ' + state.packetId;
  $('introSec').classList.add('hidden');
  $('doneSec').classList.add('hidden');
  $('trialSec').classList.remove('hidden');
  renderTrial();
  return true;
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

function renderTrial() {
  const t = state.trials[state.idx];
  state.imgStateIdx = 0;
  state.itemStartMs = Date.now();
  const total = state.trials.length;
  $('counterBadge').textContent = `${state.idx + 1} / ${total}`;
  $('progFill').style.width = `${((state.idx + 1) / total) * 100}%`;
  const kindLabel = t.kind === 'pairwise' ? '第一部分 · 两两对比' : '第二部分 · 三选一挑异类';
  $('trialHeading').textContent = `${kindLabel} — ${t.task_title}`;
  $('trialSub').textContent = `题号 ${state.idx + 1}/${total}`;

  // Build synced state switcher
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
  const nextBtn = $('nextBtn');
  nextBtn.textContent = state.idx === total - 1 ? '提交本组问卷' : '下一题';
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
      const div = document.createElement('div');
      div.className = 'panel';
      div.innerHTML = `<div class="panel-head"><span>${title}</span><span>${img.label}</span></div><img src="${img.url}" alt="${title}" />`;
      div.querySelector('img').onclick = () => openZoom(img.url);
      g.appendChild(div);
    });
  } else {
    g.className = 'grid-3';
    t.options.forEach((opt) => {
      const img = opt.images[Math.min(si, opt.images.length - 1)];
      const div = document.createElement('div');
      div.className = 'panel';
      div.innerHTML = `<div class="panel-head"><span>作品 ${opt.slot}</span><span>${img.label}</span></div><img src="${img.url}" alt="作品 ${opt.slot}" />`;
      div.querySelector('img').onclick = () => openZoom(img.url);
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

$('startBtn').onclick = () => loadPacket();
$('prevBtn').onclick = () => { if (state.idx > 0) { state.idx--; renderTrial(); } };
$('nextBtn').onclick = async () => {
  const t = state.trials[state.idx];
  if (!isTrialComplete(t)) return;
  if (state.idx < state.trials.length - 1) {
    state.idx++;
    renderTrial();
    window.scrollTo({ top: 0, behavior: 'smooth' });
    return;
  }
  $('nextBtn').disabled = true;
  $('nextBtn').textContent = '提交中...';
  const payload = {
    packet_id: state.packetId,
    reviewer_id: state.reviewerId,
    nickname: $('nick').value,
    role: $('role').value,
    is_dev: $('isDev').checked,
    started_at: state.startedAt,
    answers: state.answers,
  };
  const resp = await fetch('/api/submit', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  const data = await resp.json();
  if (!resp.ok || !data.ok) {
    alert('提交失败：' + (data.error || resp.statusText));
    $('nextBtn').disabled = false;
    $('nextBtn').textContent = '提交本组问卷';
    return;
  }
  state.donePackets.push(state.packetId);
  localStorage.setItem('ft1_done_packets', JSON.stringify([...new Set(state.donePackets)]));
  $('trialSec').classList.add('hidden');
  $('doneSec').classList.remove('hidden');
  $('doneInfo').textContent = `已完成问卷组 ${state.packetId}（共 ${data.count} 题，提交编号 ${data.submission_id.slice(0, 8)}）。`;
  if (state.donePackets.length >= 6) $('moreBtn').classList.add('hidden');
};
$('moreBtn').onclick = () => loadPacket();
</script>
</body>
</html>
"""


def make_handler(db_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, ctype: str, data: bytes, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            u = urlsplit(self.path)
            if u.path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
                return

            if u.path.startswith("/img/"):
                oid = u.path[len("/img/"):]
                real = IMAGE_MAP.get(oid)
                if not real or not Path(real).is_file():
                    self._send_json(404, {"error": "not found"})
                    return
                self._send_bytes(200, "image/png", Path(real).read_bytes(), cache="public, max-age=3600")
                return

            if u.path == "/api/assign":
                qs = parse_qs(u.query)
                excl = {x.strip() for x in (qs.get("exclude", [""])[0]).split(",") if x.strip()}
                pid = choose_packet(db_path, excl)
                if not pid:
                    self._send_json(200, {"packet_id": None, "message": "您已完成全部 6 组问卷，非常感谢！"})
                    return
                trials = [TRIALS[tid] for tid in PACKETS[pid]]
                self._send_json(200, {"packet_id": pid, "trials": trials})
                return

            if u.path == "/api/status":
                counts = packet_counts(db_path)
                total = sum(counts.values())
                self._send_json(200, {
                    "packets": counts,
                    "total_submissions": total,
                    "target_per_packet": 5,
                    "ready_for_analysis": all(c >= 5 for c in counts.values()),
                })
                return

            if u.path == "/admin/export":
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

        def do_POST(self) -> None:
            u = urlsplit(self.path)
            if u.path != "/api/submit":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 256 * 1024:
                self._send_json(400, {"error": "invalid content length"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                res = validate_and_save(db_path, body, self.headers.get("User-Agent", ""))
                self._send_json(200, res)
            except ValueError as ve:
                self._send_json(400, {"ok": False, "error": str(ve)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    args = ap.parse_args()
    db_path = Path(args.db)
    init_db(db_path)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(db_path))
    print(f"FT-1 Blind Review Server listening on http://127.0.0.1:{args.port}/ (DB: {db_path})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
