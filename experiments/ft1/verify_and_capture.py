"""FT-1 Phase 3 Automated Functional Verifier & Multi-State Chrome CDP Screenshotter (T1-T7).

Zero external dependencies beyond Python stdlib + Pillow + local Chrome.
Strictly read-only with respect to all deliverables in C:\\Users\\Samst\\ft1_runs\\rNNN.
Supports parallel workers (--workers N) with isolated ports and temp Chrome profiles.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

from PIL import Image
import numpy as np

CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
_NO_PROXY = build_opener(ProxyHandler({}))


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass


class SimpleWS:
    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        u = urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {u.path or '/'} HTTP/1.1\r\n"
            f"Host: {u.hostname}:{u.port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self._id = 0
        self.events: list[dict[str, Any]] = []

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise ConnectionError("WS EOF")
            out.extend(chunk)
        return bytes(out)

    def send_json(self, obj: dict[str, Any]) -> None:
        data = json.dumps(obj).encode("utf-8")
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        L = len(data)
        if L < 126:
            hdr.append(0x80 | L)
        elif L < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", L))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", L))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(bytes(hdr) + masked)

    def recv_frame(self) -> dict[str, Any] | None:
        while True:
            b1, b2 = self._recv_exact(2)
            op = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            L = b2 & 0x7F
            if L == 126:
                L = struct.unpack("!H", self._recv_exact(2))[0]
            elif L == 127:
                L = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = bytearray(self._recv_exact(L))
            if masked:
                for i in range(L):
                    payload[i] ^= mask[i & 3]
            if op == 8:
                return None
            if op == 9:
                self.sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
                continue
            if op == 1:
                return json.loads(payload.decode("utf-8", "replace"))

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        cid = self._id
        self.send_json({"id": cid, "method": method, "params": params or {}})
        while True:
            msg = self.recv_frame()
            if msg is None:
                raise RuntimeError(f"WS closed during {method}")
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result") or {}
            self.events.append(msg)

    def eval_js(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def screenshot(self, out_path: Path) -> None:
        res = self.call("Page.captureScreenshot", {"format": "png"})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(res["data"]))

    def click_xy(self, x: float, y: float) -> None:
        self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        self.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
        self.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _img_luma_and_diff(p1: Path, p2: Path) -> tuple[float, float, float]:
    a1 = np.asarray(Image.open(p1).convert("RGB").resize((320, 200)), dtype=np.float32)
    a2 = np.asarray(Image.open(p2).convert("RGB").resize((320, 200)), dtype=np.float32)
    l1 = float(a1.mean())
    l2 = float(a2.mean())
    mad = float(np.abs(a1 - a2).mean())
    return round(l1, 2), round(l2, 2), round(mad, 2)


def _img_non_blank(p: Path) -> bool:
    arr = np.asarray(Image.open(p).convert("RGB").resize((160, 100)), dtype=np.float32)
    return float(arr.std()) > 3.0


def verify_run(run_dir: Path, task_id: str, shot_dir: Path) -> dict[str, Any]:
    index_html = run_dir / "index.html"
    if not index_html.is_file():
        return {"ok": False, "error": "index.html missing", "checks": {"index_exists": False}, "page_errors": [], "console_errors": [], "screenshots": []}

    html_src = index_html.read_text(encoding="utf-8", errors="replace")
    ext_urls = re.findall(r"""(?:src|href)\s*=\s*["'](https?://[^"']+)["']""", html_src, re.I)

    http_port = _free_port()
    cdp_port = _free_port()
    handler = partial(QuietHandler, directory=str(run_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", http_port), handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    user_data = Path(tempfile.mkdtemp(prefix=f"ft1_cdp_{run_dir.name}_"))
    chrome_proc = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu-sandbox",
            "--enable-webgl",
            "--use-gl=angle",
            "--use-angle=swiftshader-webgl",
            "--enable-unsafe-swiftshader",
            "--window-size=1280,800",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data}",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ws: SimpleWS | None = None
    checks: dict[str, Any] = {"index_exists": True}
    shots: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        ws_url = None
        for _ in range(60):
            try:
                with _NO_PROXY.open(f"http://127.0.0.1:{cdp_port}/json", timeout=1.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    page = next((t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
                    if page:
                        ws_url = page["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Chrome CDP failed to start")

        ws = SimpleWS(ws_url, timeout=35.0)
        ws.call("Page.enable")
        ws.call("Runtime.enable")
        ws.call("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False})
        ws.call("Page.navigate", {"url": f"http://127.0.0.1:{http_port}/index.html"})
        time.sleep(2.5 if task_id not in ("T5", "T6") else 3.5)

        def collect_errors() -> None:
            for ev in ws.events:
                m = ev.get("method")
                p = ev.get("params") or {}
                if m == "Runtime.exceptionThrown":
                    ex = p.get("exceptionDetails", {})
                    page_errors.append(str(ex.get("exception", {}).get("description") or ex.get("text") or p)[:300])
                elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                    txt = " ".join(str(a.get("value") or a.get("description") or "") for a in p.get("args", []))
                    if "favicon.ico" not in txt.lower():
                        console_errors.append(txt[:300])
            ws.events.clear()

        passed = False

        if task_id == "T1":
            # Shot 1: initial
            p1 = shot_dir / "01_initial.png"
            ws.screenshot(p1)
            shots.append(str(p1))

            t_init = ws.eval_js("document.querySelector('[data-testid=\"timer-display\"]')?.textContent?.trim() || null")
            chart_ok = ws.eval_js("""(() => {
              const el = document.querySelector('[data-testid="week-chart"]');
              if (!el) return false;
              const r = el.getBoundingClientRect();
              return r.width > 20 && r.height > 20 && (el.children.length > 0 || el.tagName === 'CANVAS' || el.tagName === 'SVG' || el.textContent.trim().length > 0);
            })()""")

            # Click start, wait 2.2s, check decreased
            ws.eval_js("document.querySelector('[data-testid=\"start-pause\"]')?.click()")
            time.sleep(2.3)
            t_run = ws.eval_js("document.querySelector('[data-testid=\"timer-display\"]')?.textContent?.trim() || null")

            # Pause, wait 1.6s, check unchanged
            ws.eval_js("document.querySelector('[data-testid=\"start-pause\"]')?.click()")
            t_p1 = ws.eval_js("document.querySelector('[data-testid=\"timer-display\"]')?.textContent?.trim() || null")
            time.sleep(1.6)
            t_p2 = ws.eval_js("document.querySelector('[data-testid=\"timer-display\"]')?.textContent?.trim() || null")

            # Reset, check back to 25:00
            ws.eval_js("document.querySelector('[data-testid=\"reset\"]')?.click()")
            time.sleep(0.3)
            t_reset = ws.eval_js("document.querySelector('[data-testid=\"timer-display\"]')?.textContent?.trim() || null")

            # Add 3 tasks & start timer for Shot 2
            task_add_res = ws.eval_js("""(() => {
              const inp = document.querySelector('[data-testid="task-input"]');
              const btn = document.querySelector('[data-testid="task-add"]');
              if (!inp || !btn) return { ok: false };
              const beforeLen = document.body.innerText.length;
              const samples = ['整理周报', '核对接口文档', '复盘测试用例'];
              for (const s of samples) {
                inp.value = s;
                inp.dispatchEvent(new Event('input', { bubbles: true }));
                inp.dispatchEvent(new Event('change', { bubbles: true }));
                btn.click();
              }
              const txt = document.body.innerText;
              const found = samples.filter(s => txt.includes(s)).length;
              return { ok: found >= 3, found, beforeLen, afterLen: txt.length };
            })()""")
            ws.eval_js("document.querySelector('[data-testid=\"start-pause\"]')?.click()")
            time.sleep(2.2)
            p2 = shot_dir / "02_running_3tasks.png"
            ws.screenshot(p2)
            shots.append(str(p2))

            collect_errors()
            init_ok = bool(t_init and "25:00" in t_init)
            dec_ok = bool(t_init and t_run and t_run != t_init)
            pause_ok = bool(t_p1 and t_p2 and t_p1 == t_p2)
            reset_ok = bool(t_reset and "25:00" in t_reset)
            task_ok = bool(isinstance(task_add_res, dict) and task_add_res.get("ok"))
            checks.update({
                "t_init": t_init, "t_run": t_run, "t_p1": t_p1, "t_p2": t_p2, "t_reset": t_reset,
                "init_25_00": init_ok, "timer_decreased": dec_ok, "timer_paused": pause_ok,
                "timer_reset": reset_ok, "tasks_added_3": task_ok, "chart_non_empty": bool(chart_ok),
                "zero_js_errors": len(page_errors) == 0,
            })
            passed = all([init_ok, dec_ok, pause_ok, reset_ok, task_ok, bool(chart_ok), len(page_errors) == 0])

        elif task_id == "T2":
            p1 = shot_dir / "01_initial.png"
            ws.screenshot(p1)
            shots.append(str(p1))

            charts_ok = ws.eval_js("""(() => {
              const c1 = document.querySelector('[data-testid="category-chart"]');
              const c2 = document.querySelector('[data-testid="trend-chart"]');
              const ok = (el) => {
                if (!el) return false;
                const r = el.getBoundingClientRect();
                return r.width > 20 && r.height > 20;
              };
              return { cat: ok(c1), trend: ok(c2) };
            })()""")

            # Count initial list rows heuristically + text length, then add one expense entry
            add_res = ws.eval_js("""(() => {
              const amt = document.querySelector('[data-testid="entry-amount"]');
              const cat = document.querySelector('[data-testid="entry-category"]');
              const typ = document.querySelector('[data-testid="entry-type"]');
              const btn = document.querySelector('[data-testid="entry-add"]');
              if (!amt || !btn) return { ok: false, reason: 'missing controls' };
              const beforeRows = document.querySelectorAll('tbody tr, [role="listitem"], li').length;
              amt.value = '9876';
              amt.dispatchEvent(new Event('input', { bubbles: true }));
              amt.dispatchEvent(new Event('change', { bubbles: true }));
              if (cat) {
                if (cat.tagName === 'SELECT' && cat.options.length > 0) cat.selectedIndex = 0;
                else cat.value = '餐饮';
                cat.dispatchEvent(new Event('input', { bubbles: true }));
                cat.dispatchEvent(new Event('change', { bubbles: true }));
              }
              if (typ) {
                if (typ.tagName === 'SELECT') {
                  const opt = [...typ.options].find(o => /支|exp|out/i.test(o.value + o.text));
                  if (opt) typ.value = opt.value;
                } else if (typ.tagName === 'INPUT') {
                  typ.value = 'expense';
                }
                typ.dispatchEvent(new Event('input', { bubbles: true }));
                typ.dispatchEvent(new Event('change', { bubbles: true }));
              }
              btn.click();
              const afterRows = document.querySelectorAll('tbody tr, [role="listitem"], li').length;
              const bodyHasAmt = document.body.innerText.includes('9876') || document.body.innerText.includes('9,876');
              return { ok: afterRows > beforeRows || bodyHasAmt, beforeRows, afterRows, bodyHasAmt };
            })()""")
            time.sleep(0.5)

            # Trigger budget alert by setting budget very low (10)
            alert_res = ws.eval_js("""(() => {
              const b = document.querySelector('[data-testid="budget-input"]');
              if (!b) return { ok: false, reason: 'missing budget-input' };
              b.focus();
              b.value = '10';
              b.dispatchEvent(new Event('input', { bubbles: true }));
              b.dispatchEvent(new Event('change', { bubbles: true }));
              b.blur();
              return { set: true };
            })()""")
            time.sleep(0.8)
            alert_vis = ws.eval_js("""(() => {
              const a = document.querySelector('[data-testid="budget-alert"]');
              if (!a) return { exists: false, visible: false, text: '' };
              a.scrollIntoView({ block: 'center' });
              const cs = getComputedStyle(a);
              const r = a.getBoundingClientRect();
              const vis = !a.hidden && cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity) > 0.05 && r.width > 5 && r.height > 5;
              return { exists: true, visible: vis, hidden: a.hidden, display: cs.display, opacity: cs.opacity, w: Math.round(r.width), h: Math.round(r.height), text: a.textContent.trim().slice(0, 80) };
            })()""")

            p2 = shot_dir / "02_budget_alert.png"
            ws.screenshot(p2)
            shots.append(str(p2))

            collect_errors()
            cat_ok = bool(isinstance(charts_ok, dict) and charts_ok.get("cat"))
            trend_ok = bool(isinstance(charts_ok, dict) and charts_ok.get("trend"))
            added_ok = bool(isinstance(add_res, dict) and add_res.get("ok"))
            al_ok = bool(isinstance(alert_vis, dict) and alert_vis.get("visible"))
            checks.update({
                "charts": charts_ok, "add_entry": add_res, "budget_alert": alert_vis,
                "zero_js_errors": len(page_errors) == 0,
            })
            passed = all([cat_ok, trend_ok, added_ok, al_ok, len(page_errors) == 0])

        elif task_id == "T3":
            time.sleep(0.8)
            s1 = ws.eval_js("window.__aquarium ? { ...window.__aquarium } : null")
            p1 = shot_dir / "01_light_on.png"
            ws.screenshot(p1)
            shots.append(str(p1))

            rect = ws.eval_js("""(() => {
              const c = document.querySelector('[data-testid="aquarium-canvas"]') || document.querySelector('canvas');
              if (!c) return null;
              const r = c.getBoundingClientRect();
              return { x: r.left, y: r.top, w: r.width, h: r.height };
            })()""")
            food_after_click = None
            food_later = None
            if rect and rect["w"] > 50 and rect["h"] > 50:
                cx = rect["x"] + rect["w"] * 0.5
                cy = rect["y"] + rect["h"] * 0.22
                ws.click_xy(cx, cy)
                time.sleep(0.15)
                ws.click_xy(cx - 40, cy + 10)
                time.sleep(0.15)
                ws.click_xy(cx + 40, cy + 10)
                time.sleep(0.25)
                s_fed_imm = ws.eval_js("window.__aquarium ? { ...window.__aquarium } : null")
                food_after_click = s_fed_imm.get("foodCount") if isinstance(s_fed_imm, dict) else None
                time.sleep(1.75)
                p2 = shot_dir / "02_fed_2s.png"
                ws.screenshot(p2)
                shots.append(str(p2))
                for _ in range(16):
                    cur = ws.eval_js("window.__aquarium ? window.__aquarium.foodCount : null")
                    food_later = cur
                    if food_after_click is not None and cur is not None and cur < food_after_click:
                        break
                    time.sleep(0.5)

            toggled_ok = ws.eval_js("""(() => {
              const b = document.querySelector('[data-testid="light-toggle"]');
              if (!b) return false;
              b.click();
              return true;
            })()""")
            time.sleep(0.8)
            s3 = ws.eval_js("window.__aquarium ? { ...window.__aquarium } : null")
            p3 = shot_dir / "03_light_off.png"
            ws.screenshot(p3)
            shots.append(str(p3))

            collect_errors()
            fish_ok = isinstance(s1, dict) and (s1.get("fishCount") or 0) >= 8
            food_inc_ok = isinstance(s1, dict) and food_after_click is not None and food_after_click > (s1.get("foodCount") or 0)
            food_dec_ok = food_after_click is not None and food_later is not None and food_later < food_after_click
            light_ok = bool(toggled_ok) and isinstance(s1, dict) and isinstance(s3, dict) and (s1.get("lightOn") != s3.get("lightOn"))
            checks.update({
                "initial_state": s1, "fish_ge_8": fish_ok, "food_after_click": food_after_click,
                "food_after_wait": food_later, "food_increased": food_inc_ok, "food_decreased": food_dec_ok,
                "light_toggle_flipped": light_ok, "after_toggle_state": s3, "zero_js_errors": len(page_errors) == 0,
            })
            passed = all([fish_ok, food_inc_ok, food_dec_ok, light_ok, len(page_errors) == 0])

        elif task_id == "T4":
            svg_info = ws.eval_js("""(() => {
              const svgs = document.querySelectorAll('svg');
              const dataBooks = document.querySelectorAll('[data-book]');
              const fallbackBooks = document.querySelectorAll('[class*="book" i], [id*="book" i]');
              const lamp = document.querySelector('[data-testid="lamp-toggle"]');
              const dn = document.querySelector('[data-testid="daynight-toggle"]');
              const snap = () => ({
                bodyClass: document.body.className,
                rootAttrs: document.documentElement.outerHTML.slice(0, 200),
                svgLen: svgs[0] ? svgs[0].outerHTML.length : 0,
                lampTxt: lamp ? (lamp.textContent.trim() + '|' + lamp.getAttribute('aria-pressed') + '|' + lamp.className) : null,
                dnTxt: dn ? (dn.textContent.trim() + '|' + dn.getAttribute('aria-pressed') + '|' + dn.className) : null,
              });
              return { svgCount: svgs.length, dataBookCount: dataBooks.length, fallbackBookCount: fallbackBooks.length, init: snap() };
            })()""")

            # Shot 1: initial (typically daytime, lamp off — if lamp is on or night by default, we still capture initial then toggle both)
            p1 = shot_dir / "01_day_lamp_off.png"
            ws.screenshot(p1)
            shots.append(str(p1))

            # Click daynight-toggle & check DOM change (supports both HTML buttons and SVG <g>)
            dn_before = ws.eval_js("document.documentElement.innerHTML.slice(0, 4000) + document.body.className + (document.querySelector('[data-testid=\"daynight-toggle\"]')?.outerHTML || '')")
            dn_clicked = ws.eval_js("""(() => {
              const b = document.querySelector('[data-testid="daynight-toggle"]');
              if (!b) return false;
              if (typeof b.click === 'function') b.click();
              else b.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
              return true;
            })()""")
            time.sleep(0.5)
            dn_after = ws.eval_js("document.documentElement.innerHTML.slice(0, 4000) + document.body.className + (document.querySelector('[data-testid=\"daynight-toggle\"]')?.outerHTML || '')")

            # Click lamp-toggle & check DOM change (supports both HTML buttons and SVG <g>)
            lamp_before = ws.eval_js("document.body.innerHTML")
            lamp_clicked = ws.eval_js("""(() => {
              const b = document.querySelector('[data-testid="lamp-toggle"]');
              if (!b) return false;
              if (typeof b.click === 'function') b.click();
              else b.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
              return true;
            })()""")
            time.sleep(0.6)
            lamp_after = ws.eval_js("document.body.innerHTML")

            p2 = shot_dir / "02_night_lamp_on.png"
            ws.screenshot(p2)
            shots.append(str(p2))

            # Click a book ONCE (do not double-click!) and verify book-card visible
            book_res = ws.eval_js("""(() => {
              const books = [...document.querySelectorAll('[data-book]')];
              const target = books[Math.min(2, books.length - 1)] || books[0];
              if (!target) return { clicked: false };
              if (typeof target.click === 'function') target.click();
              else target.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
              return { clicked: true };
            })()""")
            time.sleep(0.7)
            card_vis = ws.eval_js("""(() => {
              const c = document.querySelector('[data-testid="book-card"]');
              if (!c) return { exists: false, visible: false, text: '' };
              const cs = getComputedStyle(c);
              const r = c.getBoundingClientRect();
              const vis = !c.hidden && cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity) > 0.05 && r.width > 10 && r.height > 10;
              return { exists: true, visible: vis, hidden: c.hidden, display: cs.display, opacity: cs.opacity, w: Math.round(r.width), h: Math.round(r.height), text: c.textContent.trim().slice(0, 80) };
            })()""")
            p3 = shot_dir / "03_book_pulled.png"
            ws.screenshot(p3)
            shots.append(str(p3))

            _, _, mad12 = _img_luma_and_diff(p1, p2)
            collect_errors()
            books_ge_15 = isinstance(svg_info, dict) and (svg_info.get("dataBookCount", 0) >= 15)
            card_ok = bool(isinstance(card_vis, dict) and card_vis.get("visible"))
            dn_ok = bool(dn_clicked) and (dn_before != dn_after or mad12 > 1.0)
            lamp_ok = bool(lamp_clicked) and (lamp_before != lamp_after or mad12 > 1.0)
            checks.update({
                "svg_count": svg_info.get("svgCount") if isinstance(svg_info, dict) else 0,
                "data_book_count": svg_info.get("dataBookCount") if isinstance(svg_info, dict) else 0,
                "books_ge_15": books_ge_15, "book_card": card_vis, "daynight_changed": dn_ok,
                "lamp_changed": lamp_ok, "mad_state1_state2": mad12, "zero_js_errors": len(page_errors) == 0,
            })
            passed = all([books_ge_15, card_ok, dn_ok, lamp_ok, len(page_errors) == 0])

        elif task_id == "T5":
            has_set_view = ws.eval_js("typeof window.__setView === 'function'")
            if has_set_view:
                ws.eval_js("window.__setView('default')")
                time.sleep(0.8)
            p1 = shot_dir / "01_default_lamp_on.png"
            ws.screenshot(p1)
            shots.append(str(p1))

            # Toggle lamp off
            lamp_clicked = ws.eval_js("(() => { const b = document.querySelector('[data-testid=\"lamp-toggle\"]'); if (!b) return false; b.click(); return true; })()")
            time.sleep(0.9)
            p2 = shot_dir / "02_default_lamp_off.png"
            ws.screenshot(p2)
            shots.append(str(p2))

            # Toggle lamp back on & switch to top view
            ws.eval_js("document.querySelector('[data-testid=\"lamp-toggle\"]')?.click()")
            if has_set_view:
                ws.eval_js("window.__setView('top')")
            time.sleep(1.0)
            p3 = shot_dir / "03_top_lamp_on.png"
            ws.screenshot(p3)
            shots.append(str(p3))

            l1, l2, mad_lamp = _img_luma_and_diff(p1, p2)
            _, _, mad_view = _img_luma_and_diff(p1, p3)
            non_blank = _img_non_blank(p1)
            collect_errors()
            lamp_effect = bool(lamp_clicked) and mad_lamp > 0.8
            view_effect = bool(has_set_view) and mad_view > 2.0
            checks.update({
                "has_setView": bool(has_set_view), "lamp_clicked": bool(lamp_clicked),
                "luma_on": l1, "luma_off": l2, "mad_lamp": mad_lamp, "mad_view": mad_view,
                "canvas_non_blank": non_blank, "lamp_effect": lamp_effect, "view_effect": view_effect,
                "zero_js_errors": len(page_errors) == 0,
            })
            passed = all([bool(has_set_view), lamp_effect, view_effect, non_blank, len(page_errors) == 0])

        elif task_id == "T6":
            valid_states = {"arriving", "stopped", "leaving", "away"}
            observed: list[str] = []
            shot1_taken = False
            p1 = shot_dir / "01_service_stopped_train.png"
            # Observe up to 24s to see state transitions and capture 'stopped'
            for _ in range(48):
                st = ws.eval_js("window.__train ? window.__train.state : null")
                if isinstance(st, str) and (not observed or observed[-1] != st):
                    observed.append(st)
                if st == "stopped" and not shot1_taken:
                    time.sleep(0.5)
                    ws.screenshot(p1)
                    shots.append(str(p1))
                    shot1_taken = True
                if shot1_taken and len(observed) >= 3:
                    break
                time.sleep(0.5)
            if not shot1_taken:
                ws.screenshot(p1)
                shots.append(str(p1))

            # Click service-toggle to enter out-of-service mode, verify state stays stopped
            toggled = ws.eval_js("(() => { const b = document.querySelector('[data-testid=\"service-toggle\"]'); if (!b) return false; b.click(); return true; })()")
            time.sleep(1.5)
            p2 = shot_dir / "02_out_of_service.png"
            ws.screenshot(p2)
            shots.append(str(p2))

            oos_states = []
            for _ in range(6):
                oos_states.append(ws.eval_js("window.__train ? window.__train.state : null"))
                time.sleep(0.5)

            _, _, mad_oos = _img_luma_and_diff(p1, p2)
            non_blank = _img_non_blank(p1)
            collect_errors()
            train_api_ok = len(observed) > 0 and all(s in valid_states for s in observed)
            cycle_ok = len(set(observed)) >= 2
            oos_ok = bool(toggled) and len(oos_states) > 0 and all(s == "stopped" for s in oos_states[-4:])
            checks.update({
                "observed_states": observed, "cycle_transitions": cycle_ok,
                "service_toggled": bool(toggled), "oos_states": oos_states, "oos_stopped_ok": oos_ok,
                "mad_oos": mad_oos, "canvas_non_blank": non_blank, "zero_js_errors": len(page_errors) == 0,
            })
            passed = all([train_api_ok, cycle_ok, oos_ok, non_blank, len(page_errors) == 0])

        elif task_id == "T7":
            p1 = shot_dir / "01_idle.png"
            ws.screenshot(p1)
            shots.append(str(p1))
            # Try clicking a play button
            ws.eval_js("""(() => {
              const btns = [...document.querySelectorAll('button, [role="button"]')];
              const play = btns.find(b => /play|start|播放|开始|▶/i.test((b.textContent || '') + ' ' + (b.getAttribute('aria-label') || '') + ' ' + (b.id || '') + ' ' + (b.className || '')));
              if (play) { play.click(); return true; }
              return false;
            })()""")
            time.sleep(2.5)
            p2 = shot_dir / "02_playing.png"
            ws.screenshot(p2)
            shots.append(str(p2))
            non_blank = _img_non_blank(p1)
            collect_errors()
            checks.update({"canvas_non_blank": non_blank, "zero_js_errors": len(page_errors) == 0})
            passed = non_blank and len(page_errors) == 0

        checks["zero_external_resources"] = len(ext_urls) == 0
        checks["external_urls"] = ext_urls

        # T7 replication prompt does not append the unified no-external-resource constraint
        ext_ok = True if task_id == "T7" else (len(ext_urls) == 0)
        return {
            "ok": bool(passed and ext_ok),
            "checks": checks,
            "page_errors": page_errors,
            "console_errors": console_errors,
            "screenshots": shots,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "checks": checks,
            "page_errors": page_errors,
            "console_errors": console_errors,
            "screenshots": shots,
        }
    finally:
        if ws:
            ws.close()
        chrome_proc.terminate()
        try:
            chrome_proc.wait(timeout=5)
        except Exception:
            chrome_proc.kill()
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(user_data, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--run-root", default=r"C:\Users\Samst\ft1_runs")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="Comma-separated run_ids to run")
    args = ap.parse_args()

    run_root = Path(args.run_root)
    with open(args.schedule, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        rows = [r for r in rows if r["run_id"] in want]

    t0 = time.time()
    report: dict[str, Any] = {}

    def work(row: dict[str, str]) -> tuple[str, dict[str, Any]]:
        rid, tid, arm = row["run_id"], row["task_id"], row["arm"]
        rdir = run_root / rid
        sdir = run_root / "_screenshots" / rid
        res = verify_run(rdir, tid, sdir)
        return rid, {"task_id": tid, "arm": arm, "rep": int(row["rep"]), **res}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(work, row) for row in rows]
        done_n = 0
        for fut in as_completed(futs):
            rid, res = fut.result()
            report[rid] = res
            done_n += 1
            status = "PASS" if res["ok"] else "FAIL"
            err_note = f" err={res.get('error')}" if res.get("error") else ""
            print(f"[{done_n:>2}/{len(rows)}] {rid} ({res['task_id']} {res['arm']:<3}) -> {status}{err_note}", flush=True)

    # Merge into existing out-json when --only is used
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {}
    if args.only and out_path.is_file():
        merged = json.loads(out_path.read_text(encoding="utf-8"))
    merged.update(report)
    ordered = {k: merged[k] for k in sorted(merged)}
    out_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    pass_n = sum(1 for v in ordered.values() if v["ok"])
    print(f"\nDONE in {time.time() - t0:.1f}s | Passed overall: {pass_n}/{len(ordered)} | Saved: {args.out_json}")


if __name__ == "__main__":
    main()
