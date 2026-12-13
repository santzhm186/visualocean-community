"""VisualOcean V5.0 (Alpha 1.1) — Item 4: Zero-Dependency Pure-Python CDP Multi-View & Game Probes.

Provides creation-time self-check probes with ZERO external Playwright/WebSocket dependencies:
  1. `probe_3d_multiview`: 3-tier camera capture (`3/4 main`, `side`, `subject closeup`) + automatic
     DINOv2/saliency subject bounding-box crop (`subject_crop.png`) + 3-panel VLM contact sheet
     (`multiview_sheet.png`) + optional `window.__voProbe.getBounds()` 3D bbox/occlusion telemetry.
  2. `probe_2d_canvas_or_svg`: 2-timestamp capture (`t=0.15s`, `t=1.65s`), JS error capture,
     animation motion check, and automatic subject local crop.
  3. `probe_pixel_game`: captures `menu.png`, auto-clicks Start / Enter / `window.startGame()`,
     simulates live keyboard gameplay, captures `gameplay_t015.png` & `gameplay_t165.png`.
  4. `aggregate_multiview_reflection`: view-aware non-conflicting multi-view 7-eye + 4-layer
     aggregation (prevents side-view horizon from fighting main 3/4 composition).
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from typing import Any
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image, ImageDraw

from .contracts import V5_EYE_NAMES, bootstrap_alpha10_paths
from .multiscale_planner import WEB_DOM_TELEMETRY_JS

_NO_PROXY = build_opener(ProxyHandler({}))


def find_chromium_binary() -> Path:
    """Locate local Chrome/Edge/Chromium binary without network or Playwright."""
    env_p = os.environ.get("CHROME_PATH") or os.environ.get("CHROMIUM_PATH")
    if env_p and Path(env_p).exists():
        return Path(env_p)

    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe")
        candidates.append(Path(local_app) / "Chromium" / "Application" / "chrome.exe")

    for c in candidates:
        if c.exists():
            return c

    for name in ("chrome", "msedge", "chromium", "google-chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)

    try:
        bootstrap_alpha10_paths()
        from step6_open_creation_harness import find_browser

        b = find_browser()
        if b and Path(b).exists():
            return Path(b)
    except Exception:
        pass

    raise FileNotFoundError("No Chromium/Chrome/Edge browser executable found for headless CDP probing.")


class _SimpleWS:
    """Minimal RFC 6455 WebSocket client over Python stdlib socket."""

    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed prematurely")
            buf += chunk
        header_end = buf.index(b"\r\n\r\n")
        header = buf[:header_end].decode("latin1")
        if "101 " not in header.splitlines()[0]:
            raise ConnectionError(f"WebSocket handshake failed: {header.splitlines()[0]}")
        self._buf = bytearray(buf[header_end + 4 :])

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("WebSocket connection closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x81])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self, timeout: float | None = None) -> str:
        old_to = self.sock.gettimeout()
        if timeout is not None:
            self.sock.settimeout(timeout)
        try:
            chunks: list[bytes] = []
            while True:
                b1, b2 = self._recv_exact(2)
                fin = (b1 & 0x80) != 0
                opcode = b1 & 0x0F
                masked = (b2 & 0x80) != 0
                length = b2 & 0x7F
                if length == 126:
                    length = struct.unpack("!H", self._recv_exact(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", self._recv_exact(8))[0]
                mask_key = self._recv_exact(4) if masked else None
                data = self._recv_exact(length)
                if mask_key:
                    data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
                if opcode == 0x8:
                    raise ConnectionError("WebSocket closed by peer")
                if opcode == 0x9:
                    self._send_pong(data)
                    continue
                if opcode == 0xA:
                    continue
                chunks.append(data)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")
        finally:
            if timeout is not None:
                self.sock.settimeout(old_to)

    def _send_pong(self, payload: bytes) -> None:
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x8A, 0x80 | length])
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _CDPSession:
    """Isolated headless Chromium CDP session with automatic cleanup & JS error logging."""

    def __init__(self, browser: Path, *, is_3d: bool = False, width: int = 960, height: int = 600) -> None:
        self.browser = Path(browser)
        self.is_3d = is_3d
        self.width = int(width)
        self.height = int(height)
        self.port = _pick_free_port()
        self.user_dir = Path(tempfile.mkdtemp(prefix="yihai_v5_cdp_"))
        self.proc: subprocess.Popen | None = None
        self.ws: _SimpleWS | None = None
        self._msg_id = 0
        self.js_errors: list[str] = []

    def __enter__(self) -> "_CDPSession":
        gl_flags = (
            ["--enable-webgl", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
            if self.is_3d
            else ["--disable-gpu"]
        )
        cmd = [
            str(self.browser),
            "--headless=new",
            *gl_flags,
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.user_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--mute-audio",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--allow-file-access-from-files",
            f"--window-size={self.width},{self.height}",
            "about:blank",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ws_url = None
        deadline = time.perf_counter() + 20.0
        while time.perf_counter() < deadline:
            try:
                with _NO_PROXY.open(f"http://127.0.0.1:{self.port}/json/list", timeout=1.5) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Failed to connect to headless Chromium CDP endpoint")

        self.ws = _SimpleWS(ws_url, timeout=30.0)
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call("Log.enable")
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": self.width,
                "height": self.height,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.ws is not None:
            self.ws.close()
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        shutil.rmtree(self.user_dir, ignore_errors=True)

    def _record_event(self, ev: dict[str, Any]) -> None:
        method = ev.get("method", "")
        params = ev.get("params") or {}
        if method == "Runtime.exceptionThrown":
            det = params.get("exceptionDetails") or {}
            exc_obj = det.get("exception") or {}
            desc = exc_obj.get("description") or det.get("text") or "Uncaught JS exception"
            self.js_errors.append(str(desc)[:300])
        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            args = params.get("args") or []
            txt = " ".join(str(a.get("value", a.get("description", ""))) for a in args)
            if txt and "favicon.ico" not in txt.lower():
                self.js_errors.append(f"console.error: {txt[:260]}")
        elif method == "Log.entryAdded":
            ent = params.get("entry") or {}
            if ent.get("level") == "error":
                txt = str(ent.get("text", ""))
                if txt and "favicon.ico" not in txt.lower():
                    self.js_errors.append(f"log.error: {txt[:260]}")

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
        assert self.ws is not None
        self._msg_id += 1
        cid = self._msg_id
        payload: dict[str, Any] = {"id": cid, "method": method}
        if params:
            payload["params"] = params
        self.ws.send_text(json.dumps(payload))
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            rem = max(0.5, deadline - time.perf_counter())
            raw = self.ws.recv_text(timeout=rem)
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result") or {}
            self._record_event(msg)
        raise TimeoutError(f"CDP {method} timed out after {timeout}s")

    def drain_events(self, wait_sec: float) -> None:
        assert self.ws is not None
        end = time.perf_counter() + wait_sec
        while True:
            rem = end - time.perf_counter()
            if rem <= 0:
                break
            try:
                raw = self.ws.recv_text(timeout=min(0.15, rem))
                self._record_event(json.loads(raw))
            except socket.timeout:
                continue

    def navigate_file(self, html_path: Path, timeout: float = 20.0) -> None:
        url = Path(html_path).resolve().as_uri()
        self.call("Page.navigate", {"url": url})
        assert self.ws is not None
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            rem = max(0.2, deadline - time.perf_counter())
            try:
                raw = self.ws.recv_text(timeout=min(0.3, rem))
                msg = json.loads(raw)
                self._record_event(msg)
                if msg.get("method") == "Page.loadEventFired":
                    return
            except socket.timeout:
                continue

    def eval_js(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if "exceptionDetails" in res:
            self.js_errors.append(f"eval_js: {res['exceptionDetails']}")
            return None
        return (res.get("result") or {}).get("value")

    def capture_png(self, out_path: Path) -> np.ndarray:
        res = self.call(
            "Page.captureScreenshot",
            {
                "format": "png",
                "clip": {"x": 0, "y": 0, "width": self.width, "height": self.height, "scale": 1},
            },
        )
        png_bytes = base64.b64decode(res["data"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(png_bytes)
        with Image.open(out_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (self.width, self.height):
                rgb = rgb.resize((self.width, self.height), Image.Resampling.NEAREST)
                rgb.save(out_path)
            return np.asarray(rgb, dtype=np.float64)

    def click(self, x: float, y: float) -> None:
        for et in ("mousePressed", "mouseReleased"):
            self.call(
                "Input.dispatchMouseEvent",
                {"type": et, "x": float(x), "y": float(y), "button": "left", "clickCount": 1},
            )

    def drag_xy(self, x0: float, y0: float, x1: float, y1: float, steps: int = 10) -> None:
        self.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": float(x0), "y": float(y0), "button": "left", "clickCount": 1})
        for i in range(1, steps + 1):
            t = i / float(steps)
            self.call(
                "Input.dispatchMouseEvent",
                {"type": "mouseMoved", "x": float(x0 + (x1 - x0) * t), "y": float(y0 + (y1 - y0) * t), "button": "left", "buttons": 1},
            )
            time.sleep(0.025)
        self.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": float(x1), "y": float(y1), "button": "left", "clickCount": 1})

    def press_key(self, key: str, code: str, key_code: int, hold_ms: int = 240) -> None:
        self.call(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": key_code, "nativeVirtualKeyCode": key_code},
        )
        self.drain_events(max(0.05, hold_ms / 1000.0))
        self.call(
            "Input.dispatchKeyEvent",
            {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": key_code, "nativeVirtualKeyCode": key_code},
        )


def _crop_subject_image(
    src_path: Path,
    out_crop_path: Path,
    *,
    subject_eye: Any | None = None,
    margin: float = 0.16,
) -> tuple[tuple[float, float, float, float] | None, float]:
    """Extract subject local close-up crop using DINOv2 saliency (or fallback center crop)."""
    from .layered_skin import extract_subject_saliency_dinov2

    with Image.open(src_path) as im_raw:
        im = im_raw.convert("RGB")
        w, h = im.size
        sinfo = extract_subject_saliency_dinov2(im, subject_eye=subject_eye)
        bbox = sinfo.get("bbox_norm")
        conf = float(sinfo.get("confidence", 0.0))
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            bw = max(0.12, x1 - x0)
            bh = max(0.12, y1 - y0)
            cx0 = max(0.0, x0 - margin * bw)
            cy0 = max(0.0, y0 - margin * bh)
            cx1 = min(1.0, x1 + margin * bw)
            cy1 = min(1.0, y1 + margin * bh)
        else:
            cx0, cy0, cx1, cy1 = 0.22, 0.20, 0.78, 0.80
        box_px = (
            max(0, int(round(cx0 * w))),
            max(0, int(round(cy0 * h))),
            min(w, max(16, int(round(cx1 * w)))),
            min(h, max(16, int(round(cy1 * h)))),
        )
        crop = im.crop(box_px)
        crop.thumbnail((512, 512), Image.Resampling.LANCZOS)
        out_crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_crop_path)
    return bbox, conf


def _build_contact_sheet(panels: list[tuple[str, Path]], out_path: Path, panel_w: int = 400, panel_h: int = 250) -> Path:
    """Stitch multi-view PNGs into a clean labeled horizontal sheet for multimodal VLM review."""
    valid = [(lbl, p) for lbl, p in panels if p.exists()]
    if not valid:
        return out_path
    header_h = 26
    sheet = Image.new("RGB", (panel_w * len(valid), panel_h + header_h), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(valid):
        x0 = idx * panel_w
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((panel_w, panel_h), Image.Resampling.LANCZOS)
            ox = x0 + (panel_w - rgb.width) // 2
            oy = header_h + (panel_h - rgb.height) // 2
            sheet.paste(rgb, (ox, oy))
        draw.text((x0 + 8, 6), label, fill=(230, 236, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


_JS_TIER2_ORBIT = r"""
((azimDeltaRad, distScale) => {
  try {
    let cam = window.camera || window.__voThreeCamera || null;
    let ctrl = window.controls || window.__voThreeControls || null;
    if (!cam) {
      for (const k of Object.keys(window)) {
        try {
          const v = window[k];
          if (v && typeof v === 'object' && v.isCamera && v.position) { cam = v; break; }
        } catch (_) {}
      }
    }
    if (!ctrl) {
      for (const k of Object.keys(window)) {
        try {
          const v = window[k];
          if (v && typeof v === 'object' && v.target && typeof v.update === 'function') { ctrl = v; break; }
        } catch (_) {}
      }
    }
    if (!cam) return {ok: false, reason: 'no_camera'};
    if (!window.__voOrigCam) {
      const t = (ctrl && ctrl.target) ? {x: ctrl.target.x, y: ctrl.target.y, z: ctrl.target.z} : {x: 0, y: 0, z: 0};
      window.__voOrigCam = {px: cam.position.x, py: cam.position.y, pz: cam.position.z, tx: t.x, ty: t.y, tz: t.z};
    }
    const o = window.__voOrigCam;
    const dx = o.px - o.tx, dy = o.py - o.ty, dz = o.pz - o.tz;
    const cosA = Math.cos(azimDeltaRad), sinA = Math.sin(azimDeltaRad);
    const nx = (dx * cosA - dz * sinA) * distScale;
    const nz = (dx * sinA + dz * cosA) * distScale;
    const ny = dy * distScale;
    cam.position.set(o.tx + nx, o.ty + ny, o.tz + nz);
    if (typeof cam.lookAt === 'function') cam.lookAt(o.tx, o.ty, o.tz);
    if (ctrl && typeof ctrl.update === 'function') ctrl.update();
    return {ok: true};
  } catch (e) {
    return {ok: false, reason: String(e)};
  }
})
"""


def _check_frame_visibility(arr_rgb_f64: np.ndarray) -> tuple[bool, str | None]:
    r, g, b = np.moveaxis(arr_rgb_f64, -1, 0)
    y = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0 * 100.0
    std = float(np.std(arr_rgb_f64))
    mean_y = float(y.mean())
    p95_y = float(np.percentile(y, 95))
    visible_share = float((y > 5.0).mean())
    if mean_y >= 96.5 and std < 4.5:
        return False, f"frame_overexposed_white_or_blank (std={std:.1f}, mean_luma={mean_y:.1f})"
    if std > 2.0 and (mean_y >= 2.5 or (p95_y >= 12.0 and visible_share >= 0.035)):
        return True, None
    return False, f"frame_near_black_or_blank (std={std:.1f}, mean_luma={mean_y:.1f}, visible_share={visible_share:.1%})"


def compute_frame_delta_mae(img_a: Path | str | np.ndarray, img_b: Path | str | np.ndarray) -> float:
    """Mean absolute RGB channel difference, measured at the first frame's resolution."""
    def rgb(source: Path | str | np.ndarray) -> np.ndarray:
        if isinstance(source, (str, Path)):
            with Image.open(source) as image:
                return np.asarray(image.convert("RGB"), dtype=np.float64)
        arr = np.asarray(source, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("Expected an RGB or RGBA frame")
        return arr[:, :, :3]

    a, b = rgb(img_a), rgb(img_b)
    if a.shape != b.shape:
        size = (a.shape[1], a.shape[0])
        b = np.stack([np.asarray(Image.fromarray(channel.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))
                      for channel in np.moveaxis(b, -1, 0)], axis=-1)
    return round(float(np.mean(np.abs(a - b))), 4)


def _compute_edge_clip_alert(bbox_norm: tuple[float, float, float, float] | None) -> bool:
    if bbox_norm is None or len(bbox_norm) != 4:
        return False
    if not all(isinstance(v, (float, int, np.number)) and np.isfinite(v) for v in bbox_norm):
        return False
    x0, y0, x1, y1 = bbox_norm
    return bool(x1 > x0 and y1 > y0 and (x1-x0) * (y1-y0) < 0.60 and
                (x0 <= 0.005 or y0 <= 0.005 or x1 >= 0.995 or y1 >= 0.995))


_TELEMETRY_JS = (
    "(typeof window.__voProbe === 'object' && typeof window.__voProbe.getTelemetry === 'function') "
    "? window.__voProbe.getTelemetry() : null"
)


# Shared CSS-pixel coordinates, including transforms and SVG viewBox scaling.
_XRAY_DOM_JS = r"""
  const W = window.innerWidth, H = window.innerHeight;
  const root = document.getElementById('vo-app') || document.body || document.documentElement;
  const primitives = 'path,circle,ellipse,polygon,polyline,rect,line';
  const area = r => r.width * r.height / Math.max(1, W * H);
  const box = ({x, y, width, height}) => ({x, y, width, height});
  const compact = s => String(s || '').replace(/\s+/g, ' ').trim();
  const label = el => el.localName + (el.id ? '#' + el.id : '') +
    Array.from(el.classList).slice(0, 2).map(c => '.' + c).join('');
  function visible(el, r) {
    if (!(r.width > 0 && r.height > 0 && r.right > 0 && r.bottom > 0 && r.left < W && r.top < H))
      return false;
    if (getComputedStyle(el).visibility !== 'visible') return false;
    for (let p = el; p; p = p.parentElement) {
      const s = getComputedStyle(p);
      if (s.display === 'none' || Number(s.opacity) === 0 || s.contentVisibility === 'hidden') return false;
      if (p === el || p === document.documentElement) continue;
      if (s.overflowX !== 'visible' || s.overflowY !== 'visible') {
        const clip = p.getBoundingClientRect();
        if (s.overflowX !== 'visible' && (r.right <= clip.left || r.left >= clip.right)) return false;
        if (s.overflowY !== 'visible' && (r.bottom <= clip.top || r.top >= clip.bottom)) return false;
      }
    }
    return true;
  }
"""

WEB_GEOMETRY_XRAY_JS = "(() => {" + _XRAY_DOM_JS + r"""
  const overlap_pairs = [], clipped_elements = [], crushed_text = [], contrast_failures = [];
  const empty_slots = [], slot_geometry = {}, landmarks = [], candidates = [];
  const controls = 'button,[role="button"],a,input,select,canvas,svg,h1,h2,h3';
  const stats = {svg_count: root.querySelectorAll('svg').length + Number(root.matches('svg')),
    primitive_count: root.querySelectorAll('svg :is(' + primitives + ')').length,
    gradient_count: root.querySelectorAll('svg :is(linearGradient,radialGradient)').length,
    canvas_count: root.querySelectorAll('canvas').length, largest_visual_area_ratio: 0};

  // Let the browser convert computed CSS colors (including wide-gamut syntax) to sRGB.
  const ctx = document.createElement('canvas').getContext('2d', {willReadFrequently: true});
  const colors = new Map();
  function rgba(css) {
    if (!colors.has(css)) {
      ctx.clearRect(0, 0, 1, 1);
      ctx.fillStyle = css;
      ctx.fillRect(0, 0, 1, 1);
      colors.set(css, Array.from(ctx.getImageData(0, 0, 1, 1).data, v => v / 255));
    }
    return colors.get(css);
  }
  function over(front, back) {
    const a = front[3] + back[3] * (1 - front[3]);
    return [0,1,2].map(i => a ? (front[i]*front[3] + back[i]*back[3]*(1-front[3])) / a : 0).concat(a);
  }
  function luminance(c) {
    const linear = c.slice(0, 3).map(v => v <= 0.04045 ? v/12.92 : ((v+0.055)/1.055)**2.4);
    return linear[0]*0.2126 + linear[1]*0.7152 + linear[2]*0.0722;
  }
  function contrast(el) {
    const css = getComputedStyle(el);
    let fg = rgba(el instanceof SVGElement ? css.fill : css.color), bg = [0,0,0,0];
    for (let p = el; p; p = p.parentElement) {
      const s = getComputedStyle(p), layer = rgba(s.backgroundColor);
      fg = over(fg, layer);
      bg = over(bg, layer);
      fg[3] *= Number(s.opacity);
      bg[3] *= Number(s.opacity);
    }
    const white = [1,1,1,1];
    fg = over(fg, white);
    bg = over(bg, white);
    const a = luminance(fg), b = luminance(bg);
    const rgb = c => 'rgb(' + c.slice(0,3).map(v => Math.round(v*255)).join(',') + ')';
    return {ratio: (Math.max(a,b)+0.05)/(Math.min(a,b)+0.05), fg: rgb(fg), bg: rgb(bg)};
  }

  let sampled = 0;
  for (const el of [root, ...root.querySelectorAll('*')]) {
    if (el.closest('script,style,template,defs,clipPath,mask,symbol')) continue;
    const isText = el instanceof HTMLElement || el.matches('text,tspan');
    if (!isText && !el.matches(controls)) continue;
    const r = el.getBoundingClientRect();
    if (!visible(el, r)) continue;
    if (el.matches('svg,canvas')) stats.largest_visual_area_ratio = Math.max(stats.largest_visual_area_ratio, area(r));
    if (el.matches(controls)) {
      const title = compact(el.innerText || el.getAttribute('aria-label') || el.textContent).slice(0,48);
      const name = label(el) + '(' + JSON.stringify(title) + ')';
      const icon = el.matches('svg') && el.closest('button,[role="button"],a') && Math.max(r.width,r.height) <= 32;
      const cs = getComputedStyle(el);
      const bgWallpaper = el.matches('svg') && area(r) >= 0.70 && (cs.pointerEvents === 'none' || Number(cs.zIndex) <= 0 || cs.position === 'absolute' || cs.position === 'fixed');
      let hitR = r;
      if (el.matches('svg,canvas') && cs.transform && cs.transform.startsWith('matrix(')) {
        const m = cs.transform.slice(7, -1).split(',').map(Number);
        if (m.length >= 4 && Math.abs(m[1]) > 0.01) {
          const sc = Math.hypot(m[0], m[1]) || 1;
          const bw = el.clientWidth || Number(el.getAttribute('width')) || 0;
          const bh = el.clientHeight || Number(el.getAttribute('height')) || 0;
          if (bw > 0 && bh > 0 && Math.abs(bw - bh) / Math.max(bw, bh) < 0.15) {
            const ew = bw * sc, eh = bh * sc, cx = r.left + r.width / 2, cy = r.top + r.height / 2;
            hitR = {left: cx - ew / 2, top: cy - eh / 2, right: cx + ew / 2, bottom: cy + eh / 2, x: cx - ew / 2, y: cy - eh / 2, width: ew, height: eh};
          }
        }
      }
      if (!icon && !bgWallpaper) candidates.push({el, r: hitR, name});
      if (landmarks.length < 6 && el.matches('h1,h2,h3,canvas,svg') && !icon)
        landmarks.push({selector: name, rect: box(r)});
    }
    if (!isText || el === root || el.matches('html,body')) continue;
    const s = getComputedStyle(el);
    const dx = el.scrollWidth - el.clientWidth, dy = el.scrollHeight - el.clientHeight;
    if (clipped_elements.length < 8 && ((dx > 4 && /^(hidden|clip)$/.test(s.overflowX)) ||
        (dy > 4 && /^(hidden|clip)$/.test(s.overflowY)))) {
      const text = compact(el.innerText).slice(0,80);
      if (text) clipped_elements.push({selector: label(el), text, overflow_y: dy, overflow_x: dx, rect: box(r)});
    }
    const direct = compact(Array.from(el.childNodes).filter(n => n.nodeType === 3).map(n => n.data).join(' '));
    if (direct.length < 2) continue;
    const info = {selector: label(el), text: direct.slice(0,80), rect: box(r)};
    if (crushed_text.length < 8 && direct.length >= 4 && r.width < 36 && r.height > 54 &&
        r.height/r.width >= 2 && !Array.from(el.children).some(c => /^(block|flex|grid|table|list-item|flow-root)/.test(getComputedStyle(c).display)))
      crushed_text.push({...info, width: r.width, height: r.height});
    if (sampled < 60 && el.childElementCount === 0 && parseFloat(s.fontSize) >= 10) {
      sampled++;
      const c = contrast(el);
      if (c.ratio < 4 && contrast_failures.length < 8) contrast_failures.push({...info, ...c});
    }
  }
  candidates.sort((a,b) => a.r.left - b.r.left);
  for (let i = 0; i < candidates.length && overlap_pairs.length < 8; i++) {
    const a = candidates[i];
    for (let j = i+1; j < candidates.length && overlap_pairs.length < 8; j++) {
      const b = candidates[j];
      if (b.r.left > a.r.right - 6) break;
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const x = Math.min(a.r.right,b.r.right) - b.r.left;
      const y = Math.min(a.r.bottom,b.r.bottom) - Math.max(a.r.top,b.r.top);
      if (x >= 6 && y >= 6) overlap_pairs.push({a: a.name, b: b.name, overlap_x: x, overlap_y: y,
        rect_a: box(a.r), rect_b: box(b.r)});
    }
  }
  for (const [name, el] of Object.entries(window.__voSlots || {})) {
    if (!(el instanceof Element)) continue;
    const r = el.getBoundingClientRect();
    if ((!el.children.length && !compact(el.textContent)) || r.width < 16 || r.height < 16) {
      empty_slots.push(name);
      slot_geometry[name] = {rect: box(r), children: el.children.length};
    }
  }
  return {overlap_pairs, clipped_elements, crushed_text, contrast_failures, svg_craft_stats: stats,
    empty_slots, slot_geometry, landmarks};
})()
"""

SVG_CRAFT_XRAY_JS = "(() => {" + _XRAY_DOM_JS + r"""
  const svgs = document.querySelectorAll('svg');
  if (!svgs.length) return {};
  const subject = document.querySelector('svg #mod_subject');
  const fx_large_overlays = [];
  for (const el of document.querySelectorAll('svg #mod_materials_fx :is(ellipse,circle,rect)')) {
    const r = el.getBoundingClientRect(), share = area(r), style = getComputedStyle(el);
    if (share < 0.32 || style.fill === 'none' || !visible(el, r) || el.closest('defs,mask,clipPath,symbol')) continue;
    let opacity = parseFloat(style.fillOpacity);
    for (let p = el; p; p = p.parentElement) opacity *= Number(getComputedStyle(p).opacity);
    if (opacity > 0.035) fx_large_overlays.push({selector: label(el), rect: box(r), area_ratio: share,
      opacity, fill: style.fill});
    if (fx_large_overlays.length === 4) break;
  }
  const primitive_count = document.querySelectorAll('svg :is(' + primitives + ')').length;
  return {svg_count: svgs.length, primitive_count,
    subject_primitive_count: subject ? subject.querySelectorAll(primitives).length : primitive_count,
    gradient_count: document.querySelectorAll('svg :is(linearGradient,radialGradient)').length,
    subject_area_ratio: subject ? area(subject.getBoundingClientRect()) : null, fx_large_overlays};
})()
"""


def _probe_diagnostics(telemetry: Any, bbox: tuple[float, float, float, float] | None) -> dict[str, Any]:
    data = telemetry if isinstance(telemetry, dict) else {}
    gap = data.get("ground_gap")
    exact_bbox = data.get("subject_bbox_norm")
    clipped = data.get("edge_clip_alert") is True or _compute_edge_clip_alert(bbox)
    if isinstance(exact_bbox, (tuple, list)):
        clipped |= _compute_edge_clip_alert(exact_bbox)
    labels = data.get("hud_text_errors")
    dom_errs = data.get("dom_text_errors")
    try:
        nan_draw_calls = max(0, int(data.get("nan_draw_calls", 0)))
    except (ValueError, TypeError, OverflowError):
        nan_draw_calls = 0
    try:
        horiz_ov = max(0.0, float(data.get("horizontal_overflow", 0.0)))
    except (ValueError, TypeError, OverflowError):
        horiz_ov = 0.0
    try:
        inter_cnt = max(0, int(data.get("interactive_count", 0)))
    except (ValueError, TypeError, OverflowError):
        inter_cnt = 0
    root_ch = data.get("root_children")
    return {"probe_telemetry": telemetry, "edge_clip_alert": clipped,
            "hud_text_errors": [s for s in labels if isinstance(s, str)] if isinstance(labels, list) else [],
            "dom_text_errors": [s for s in dom_errs if isinstance(s, str)] if isinstance(dom_errs, list) else [],
            "horizontal_overflow": round(horiz_ov, 1),
            "interactive_count": inter_cnt,
            "root_children": int(root_ch) if type(root_ch) is int else None,
            "nan_draw_calls": nan_draw_calls,
            "ground_gap": gap if type(gap) in (int, float) and math.isfinite(gap) else None}


def probe_3d_multiview(
    html_path: Path | str,
    out_dir: Path | str,
    *,
    width: int = 960,
    height: int = 600,
    subject_eye: Any | None = None,
    space_eye: Any | None = None,
) -> dict[str, Any]:
    """Capture 3/4 main + side + closeup + subject crop from any single-file Three.js HTML scene."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    browser = find_chromium_binary()

    view_paths: dict[str, str] = {}
    view_conf: dict[str, float] = {}
    camera_tier = "main_only"
    probe_bounds: Any = None

    with _CDPSession(browser, is_3d=True, width=width, height=height) as cdp:
        cdp.navigate_file(Path(html_path))
        cdp.drain_events(0.35)
        p_main = out / "main_34_t015.png"
        arr_t0 = cdp.capture_png(p_main)
        view_paths["main_34"] = str(p_main)
        view_conf["main_34"] = 1.0

        cdp.drain_events(1.35)
        p_main2 = out / "main_34_t165.png"
        arr_t1 = cdp.capture_png(p_main2)
        view_paths["main_34_t165"] = str(p_main2)

        motion_mae = float(np.mean(np.abs(arr_t1 - arr_t0)))
        non_blank, visibility_error = _check_frame_visibility(arr_t0)

        # Optional 3D bbox/occlusion telemetry hook
        probe_telemetry = cdp.eval_js(_TELEMETRY_JS)
        probe_bounds = cdp.eval_js(
            "(typeof window.__voProbe === 'object' && typeof window.__voProbe.getBounds === 'function') ? window.__voProbe.getBounds() : null"
        )

        # Tier 1: explicit window.__voCamera hook
        has_hook = bool(cdp.eval_js("typeof window.__voCamera === 'object' && typeof window.__voCamera.setView === 'function'"))
        p_side = out / "side.png"
        p_close = out / "closeup.png"

        if has_hook:
            camera_tier = "tier1_voCamera_hook"
            cdp.eval_js("window.__voCamera.setView('side')")
            cdp.drain_events(0.25)
            arr_side = cdp.capture_png(p_side)
            view_paths["side"] = str(p_side)
            view_conf["side"] = 1.0 if float(np.mean(np.abs(arr_side - arr_t0))) > 1.0 else 0.35

            cdp.eval_js("window.__voCamera.setView('closeup')")
            cdp.drain_events(0.25)
            arr_close = cdp.capture_png(p_close)
            view_paths["closeup"] = str(p_close)
            view_conf["closeup"] = 1.0 if float(np.mean(np.abs(arr_close - arr_t0))) > 1.0 else 0.35
            cdp.eval_js("window.__voCamera.setView('main_34')")
        else:
            # Tier 2: Three.js global camera/controls discovery
            t2_side = cdp.eval_js(f"{_JS_TIER2_ORBIT}({math.radians(70.0):.4f}, 1.0)")
            if isinstance(t2_side, dict) and t2_side.get("ok"):
                camera_tier = "tier2_three_autodiscovery"
                cdp.drain_events(0.25)
                arr_side = cdp.capture_png(p_side)
                view_paths["side"] = str(p_side)
                view_conf["side"] = 0.85 if float(np.mean(np.abs(arr_side - arr_t0))) > 1.0 else 0.30

                cdp.eval_js(f"{_JS_TIER2_ORBIT}({math.radians(15.0):.4f}, 0.55)")
                cdp.drain_events(0.25)
                arr_close = cdp.capture_png(p_close)
                view_paths["closeup"] = str(p_close)
                view_conf["closeup"] = 0.85 if float(np.mean(np.abs(arr_close - arr_t0))) > 1.0 else 0.30
                cdp.eval_js(f"{_JS_TIER2_ORBIT}(0.0, 1.0)")
            else:
                # Tier 3: Synthetic pointer-orbit drag fallback
                camera_tier = "tier3_pointer_drag_fallback"
                cdp.drag_xy(width * 0.5, height * 0.5, width * 0.78, height * 0.48, steps=10)
                cdp.drain_events(0.25)
                arr_side = cdp.capture_png(p_side)
                side_diff = float(np.mean(np.abs(arr_side - arr_t0)))
                view_paths["side"] = str(p_side)
                view_conf["side"] = 0.65 if side_diff > 1.5 else 0.20

        js_errors = list(cdp.js_errors)
        if visibility_error:
            js_errors.append(visibility_error)

    # Subject local bounding-box crop on main 3/4 view
    p_crop = out / "subject_crop.png"
    sub_bbox, sub_conf = _crop_subject_image(p_main, p_crop, subject_eye=subject_eye)
    view_paths["subject_crop"] = str(p_crop)
    view_conf["subject_crop"] = round(max(0.55, sub_conf), 3)

    # 3-panel contact sheet for multimodal VLM review
    p_sheet = _build_contact_sheet(
        [
            ("3/4 Main View", Path(view_paths["main_34"])),
            ("Side View", Path(view_paths["side"])),
            ("Subject Close-Up", Path(view_paths.get("closeup", view_paths["subject_crop"]))),
        ],
        out / "multiview_sheet.png",
    )

    return {
        "ok": non_blank and len(js_errors) == 0,
        "mode": "3d_multiview",
        "js_errors": js_errors,
        "non_blank": non_blank,
        "motion_mae": round(motion_mae, 3),
        "camera_tier": camera_tier,
        "view_paths": view_paths,
        "view_confidences": view_conf,
        "probe_bounds": probe_bounds,
        **_probe_diagnostics(probe_telemetry, sub_bbox),
        "subject_bbox_norm": sub_bbox,
        "sheet_path": str(p_sheet),
    }


def probe_2d_canvas_or_svg(
    html_path: Path | str,
    out_dir: Path | str,
    *,
    width: int = 960,
    height: int = 600,
    subject_eye: Any | None = None,
) -> dict[str, Any]:
    """Capture 2-timestamp frames + subject local crop for 2D Canvas or pure SVG scenes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    browser = find_chromium_binary()

    with _CDPSession(browser, is_3d=False, width=width, height=height) as cdp:
        cdp.navigate_file(Path(html_path))
        cdp.drain_events(0.20)
        p0 = out / "frame_t015.png"
        arr0 = cdp.capture_png(p0)
        probe_telemetry = cdp.eval_js(_TELEMETRY_JS)
        svg_stats = cdp.eval_js(SVG_CRAFT_XRAY_JS) or {}
        cdp.drain_events(1.45)
        p1 = out / "frame_t165.png"
        arr1 = cdp.capture_png(p1)
        js_errors = list(cdp.js_errors)

    motion_mae = float(np.mean(np.abs(arr1 - arr0)))
    non_blank, visibility_error = _check_frame_visibility(arr0)
    if visibility_error:
        js_errors.append(visibility_error)
    p_crop = out / "subject_crop.png"
    sub_bbox, sub_conf = _crop_subject_image(p0, p_crop, subject_eye=subject_eye)

    return {
        "ok": non_blank and len(js_errors) == 0,
        "mode": "2d_or_svg",
        "svg_craft_stats": svg_stats,
        "fx_large_overlays": svg_stats.get("fx_large_overlays", []),
        **_probe_diagnostics(probe_telemetry, sub_bbox),
        "js_errors": js_errors,
        "non_blank": non_blank,
        "motion_mae": round(motion_mae, 3),
        "view_paths": {"main_34": str(p0), "t165": str(p1), "subject_crop": str(p_crop)},
        "view_confidences": {"main_34": 1.0, "subject_crop": round(max(0.55, sub_conf), 3)},
        "subject_bbox_norm": sub_bbox,
    }


def probe_pixel_game(
    html_path: Path | str,
    out_dir: Path | str,
    *,
    width: int = 960,
    height: int = 600,
    subject_eye: Any | None = None,
) -> dict[str, Any]:
    """Capture a pixel game's menu, spawn and subsequent gameplay frames."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    browser = find_chromium_binary()

    with _CDPSession(browser, is_3d=False, width=width, height=height) as cdp:
        cdp.navigate_file(Path(html_path))
        cdp.drain_events(0.30)
        p_menu = out / "menu.png"
        arr_menu = cdp.capture_png(p_menu)

        # Trigger start via DOM button / window.startGame / Enter / canvas click
        cdp.eval_js(
            """
            (() => {
              if (typeof window.startGame === 'function') { window.startGame(); return 'startGame'; }
              const btns = Array.from(document.querySelectorAll('button, [role="button"], .start-btn'));
              const hit = btns.find(b => /start|play|开始|进入/i.test(b.textContent || ''));
              if (hit) { hit.click(); return 'button_click'; }
              if (btns[0]) { btns[0].click(); return 'first_button'; }
              return 'none';
            })()
            """
        )
        cdp.press_key("Enter", "Enter", 13, hold_ms=100)
        cdp.click(width * 0.5, height * 0.55)
        cdp.drain_events(0.35)

        p_play0 = out / "gameplay_t015.png"
        arr_play0 = cdp.capture_png(p_play0)
        probe_telemetry = cdp.eval_js(_TELEMETRY_JS)

        # Simulate active platformer movement + jump + attack
        cdp.press_key("ArrowRight", "ArrowRight", 39, hold_ms=420)
        cdp.press_key(" ", "Space", 32, hold_ms=160)
        cdp.press_key("d", "KeyD", 68, hold_ms=350)
        cdp.press_key("j", "KeyJ", 74, hold_ms=120)
        cdp.drain_events(0.25)

        p_play1 = out / "gameplay_t165.png"
        arr_play1 = cdp.capture_png(p_play1)
        # Keep spawn geometry aligned with the scored frame, but include input-triggered draw faults.
        final_telemetry = cdp.eval_js(_TELEMETRY_JS)
        if isinstance(final_telemetry, dict):
            probe_telemetry = {**(probe_telemetry if isinstance(probe_telemetry, dict) else {}),
                               **{k: final_telemetry[k] for k in ("hud_text_errors", "nan_draw_calls") if k in final_telemetry}}
        js_errors = list(cdp.js_errors)

    menu_vs_play_mae = float(np.mean(np.abs(arr_play0 - arr_menu)))
    gameplay_motion_mae = float(np.mean(np.abs(arr_play1 - arr_play0)))
    median_rgb = np.median(arr_play0, axis=(0, 1))
    bg_uniformity_ratio = float(np.mean(np.max(np.abs(arr_play0 - median_rgb), axis=2) <= 8.0))
    non_blank, visibility_error = _check_frame_visibility(arr_play0)
    if visibility_error:
        js_errors.append(visibility_error)

    p_crop = out / "subject_crop.png"
    sub_bbox, sub_conf = _crop_subject_image(p_play0, p_crop, subject_eye=subject_eye)
    diagnostics = _probe_diagnostics(probe_telemetry, sub_bbox)
    hud_text_errors = diagnostics["hud_text_errors"]
    nan_draw_calls = diagnostics["nan_draw_calls"]
    if hud_text_errors:
        js_errors.append(f"hud_text_leak: {hud_text_errors[:3]}")
    if nan_draw_calls:
        js_errors.append(f"canvas_nan_draw_calls: {nan_draw_calls} (check cam.x vs cam object math)")

    return {
        "ok": non_blank and len(js_errors) == 0,
        "mode": "pixel_game",
        **diagnostics,
        "bg_uniformity_ratio": round(bg_uniformity_ratio, 4),
        "js_errors": js_errors,
        "non_blank": non_blank,
        "menu_vs_play_mae": round(menu_vs_play_mae, 3),
        "gameplay_motion_mae": round(gameplay_motion_mae, 3),
        "view_paths": {
            "menu": str(p_menu),
            "main_34": str(p_play0),  # Gameplay frame goes to 7-eye reflect(), never menu!
            "gameplay_t165": str(p_play1),
            "subject_crop": str(p_crop),
        },
        "view_confidences": {"main_34": 1.0, "subject_crop": round(max(0.55, sub_conf), 3)},
        "subject_bbox_norm": sub_bbox,
    }


def probe_web_app(
    html_path: Path | str,
    out_dir: Path | str,
    *,
    width: int = 960,
    height: int = 600,
    interaction_kind: str = "auto",
    subject_eye: Any | None = None,
) -> dict[str, Any]:
    """Capture initial & interacted frames + DOM health telemetry for webpages, PPT decks, and web apps."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    browser = find_chromium_binary()
    fallback_tel_js = (
        f"(({WEB_DOM_TELEMETRY_JS})(document.getElementById('vo-app') || document.body, {int(width)}))"
    )

    with _CDPSession(browser, is_3d=False, width=width, height=height) as cdp:
        cdp.navigate_file(Path(html_path))
        cdp.drain_events(0.45)
        p0 = out / "frame_initial.png"
        arr0 = cdp.capture_png(p0)
        geometry = cdp.eval_js(WEB_GEOMETRY_XRAY_JS) or {}
        probe_telemetry = cdp.eval_js(_TELEMETRY_JS)
        if not isinstance(probe_telemetry, dict):
            probe_telemetry = cdp.eval_js(fallback_tel_js)

        kind = str(interaction_kind or "auto").lower()
        interact_action = "none"
        if kind == "ppt":
            interact_action = str(cdp.eval_js("""
                (() => {
                  const btns = Array.from(document.querySelectorAll('button, [role="button"]')).filter(b => b.offsetParent !== null);
                  const hit = btns.find(b => /next|下一|›|→|>/i.test((b.textContent || '') + ' ' + (b.getAttribute('aria-label') || '')));
                  if (hit) { hit.click(); return 'click_next'; }
                  return 'key_right';
                })()
            """) or "key_right")
            if interact_action == "key_right":
                cdp.press_key("ArrowRight", "ArrowRight", 39, hold_ms=100)
            cdp.drain_events(0.45)
        elif kind == "wheel":
            interact_action = str(cdp.eval_js("""
                (() => {
                  const btns = Array.from(document.querySelectorAll('button, [role="button"]')).filter(b => b.offsetParent !== null);
                  const hit = btns.find(b => /转|抽|开始|吃|spin|roll|start|go/i.test(b.textContent || '')) || btns[0];
                  if (hit) { hit.click(); return 'click_spin:' + (hit.textContent || '').trim().slice(0, 24); }
                  return 'none';
                })()
            """) or "none")
            cdp.drain_events(1.35)
        else:
            interact_action = str(cdp.eval_js(f"""
                (() => {{
                  const btns = Array.from(document.querySelectorAll('button, [role="button"]')).filter(b => b.offsetParent !== null);
                  const spin = btns.find(b => /转|抽|spin|roll/i.test(b.textContent || ''));
                  if (spin && '{kind}' === 'auto') {{ spin.click(); return 'auto_spin'; }}
                  const next = btns.find(b => /next|下一|›|→/i.test((b.textContent || '') + ' ' + (b.getAttribute('aria-label') || '')));
                  if (next && '{kind}' === 'auto') {{ next.click(); return 'auto_next'; }}
                  const app = document.getElementById('vo-app');
                  if (app && app.scrollHeight > app.clientHeight + 20) {{
                    app.scrollTo(0, Math.min(420, app.scrollHeight - app.clientHeight));
                    return 'scroll_app';
                  }}
                  const maxWin = Math.max(0, document.documentElement.scrollHeight - {int(height)});
                  if (maxWin > 20) {{
                    window.scrollTo(0, Math.min(420, maxWin));
                    return 'scroll_window';
                  }}
                  const tabs = Array.from(document.querySelectorAll('button, [role="button"], [role="tab"], .tag, .tab, .filter-btn, [data-filter], [data-cat]')).filter(b => b.offsetParent !== null);
                  if (tabs.length > 1) {{ tabs[1].click(); return 'click_tab'; }}
                  if (app) {{
                    const scroller = Array.from(app.querySelectorAll('*')).find(el => el.scrollHeight > el.clientHeight + 24 && /auto|scroll/i.test(getComputedStyle(el).overflowY));
                    if (scroller) {{ scroller.scrollTo(0, Math.min(360, scroller.scrollHeight - scroller.clientHeight)); return 'scroll_inner'; }}
                  }}
                  if (btns[0]) {{ btns[0].click(); return 'click_btn0'; }}
                  return 'none';
                }})()
            """) or "none")
            cdp.drain_events(1.25 if "spin" in interact_action else 0.45)

        p1 = out / "frame_interacted.png"
        arr1 = cdp.capture_png(p1)
        interacted = cdp.eval_js(WEB_GEOMETRY_XRAY_JS) or {}
        for key, identity in (("overlap_pairs", ("a", "b")), ("clipped_elements", ("selector", "text"))):
            findings = geometry.setdefault(key, [])
            seen = {tuple(item[k] for k in identity) for item in findings}
            for item in interacted.get(key, []):
                signature = tuple(item[k] for k in identity)
                if len(findings) < 8 and signature not in seen:
                    findings.append({**item, "frame": "interacted"})
                    seen.add(signature)
        final_tel = cdp.eval_js(_TELEMETRY_JS)
        if not isinstance(final_tel, dict):
            final_tel = cdp.eval_js(fallback_tel_js)
        if isinstance(final_tel, dict):
            prev_errs = list((probe_telemetry or {}).get("dom_text_errors") or []) if isinstance(probe_telemetry, dict) else []
            new_errs = list(final_tel.get("dom_text_errors") or [])
            merged_errs = list(dict.fromkeys(prev_errs + new_errs))[:8]
            probe_telemetry = {**(probe_telemetry if isinstance(probe_telemetry, dict) else {}), "dom_text_errors": merged_errs}
        js_errors = list(cdp.js_errors)

    interaction_mae = float(np.mean(np.abs(arr1 - arr0)))
    non_blank, visibility_error = _check_frame_visibility(arr0)
    if visibility_error:
        js_errors.append(visibility_error)

    p_crop = out / "subject_crop.png"
    sub_bbox, sub_conf = _crop_subject_image(p0, p_crop, subject_eye=subject_eye)
    diagnostics = _probe_diagnostics(probe_telemetry, sub_bbox)
    dom_text_errors = diagnostics["dom_text_errors"]
    if dom_text_errors:
        js_errors.append(f"dom_text_leak: {dom_text_errors[:3]}")
    if diagnostics["root_children"] == 0:
        js_errors.append("empty_web_root: #vo-app has 0 mounted children")

    p_sheet = _build_contact_sheet(
        [("Initial View", p0), (f"Interacted ({interact_action})", p1)],
        out / "web_sheet.png",
    )
    return {
        "ok": non_blank and len(js_errors) == 0,
        "mode": "web_app",
        "dom_geometry": geometry,
        "overlap_count": len(geometry.get("overlap_pairs", [])),
        "clipped_count": len(geometry.get("clipped_elements", [])),
        "crushed_text_count": len(geometry.get("crushed_text", [])),
        "contrast_failure_count": len(geometry.get("contrast_failures", [])),
        "empty_slots": geometry.get("empty_slots", []),
        "svg_craft_stats": geometry.get("svg_craft_stats", {}),
        **diagnostics,
        "interact_action": interact_action,
        "interaction_mae": round(interaction_mae, 3),
        "js_errors": js_errors,
        "non_blank": non_blank,
        "view_paths": {
            "main_34": str(p0),
            "interacted": str(p1),
            "subject_crop": str(p_crop),
        },
        "view_confidences": {"main_34": 1.0, "subject_crop": round(max(0.55, sub_conf), 3)},
        "sheet_path": str(p_sheet),
        "subject_bbox_norm": sub_bbox,
    }


def _unit_vec(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-12 else a


def aggregate_multiview_reflection(
    view_vecs: dict[str, dict[str, np.ndarray]],
    view_layered: dict[str, dict[str, Any]],
    view_confidences: dict[str, float],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """View-aware, non-conflicting multi-view 7-eye + 4-layer aggregation for `reflect()`.

    - `comp`, `space`, `color`: anchored on `main_34` (0.85) + minor `side` residual (0.15)
      so a side view never fights the primary 3/4 horizon or framing composition.
    - `subject`, `material`, `entropy`, `semantic_eye`: confidence-weighted spherical blend of
      `main_34` (0.45) + `closeup`/`subject_crop` (0.35) + `side` (0.20), curing white-ball
      placeholders and back-face/side clipping.
    """
    primary_key = "main_34" if "main_34" in view_vecs else next(iter(view_vecs))
    crop_key = "closeup" if "closeup" in view_vecs else ("subject_crop" if "subject_crop" in view_vecs else None)
    side_key = "side" if "side" in view_vecs else None

    agg_vecs: dict[str, np.ndarray] = {}
    residuals: dict[str, dict[str, float]] = {}

    for eye in V5_EYE_NAMES:
        if eye not in view_vecs[primary_key]:
            continue
        if eye in ("comp", "space", "color"):
            base_weights = [(primary_key, 0.85), (side_key, 0.15)]
        else:
            base_weights = [(primary_key, 0.45), (crop_key, 0.35), (side_key, 0.20)]

        acc = np.zeros_like(view_vecs[primary_key][eye], dtype=np.float64)
        w_sum = 0.0
        for vk, bw in base_weights:
            if vk is None or vk not in view_vecs or eye not in view_vecs[vk]:
                continue
            conf = max(0.05, float(view_confidences.get(vk, 1.0)))
            w = bw * conf
            acc += w * _unit_vec(view_vecs[vk][eye])
            w_sum += w
        agg_vecs[eye] = _unit_vec(acc / max(w_sum, 1e-12))

        # Per-view angular residual relative to primary 3/4 view
        v_p = _unit_vec(view_vecs[primary_key][eye])
        r_eye: dict[str, float] = {}
        for vk in (side_key, crop_key):
            if vk is not None and vk in view_vecs and eye in view_vecs[vk]:
                ang = math.acos(float(np.clip(np.dot(v_p, _unit_vec(view_vecs[vk][eye])), -1.0, 1.0)))
                r_eye[vk] = round(ang, 4)
        residuals[eye] = r_eye

    # Merge 4-layer physical stats: global layering from main_34 + worst-case occlusion + closeup detail
    merged_layered = dict(view_layered.get(primary_key) or {})
    occ_flags = [bool((view_layered.get(k) or {}).get("occlusion_alert", False)) for k in (primary_key, side_key) if k]
    unobs_vals = [float((view_layered.get(k) or {}).get("unobstructed_rate", 1.0)) for k in (primary_key, side_key) if k and k in view_layered]
    if merged_layered:
        merged_layered["occlusion_alert"] = any(occ_flags)
        if unobs_vals:
            merged_layered["unobstructed_rate"] = round(min(unobs_vals), 4)
        # Enrich subject sharpness/grain from closeup crop if higher-confidence
        if crop_key and crop_key in view_layered:
            crop_sub = (view_layered[crop_key].get("layers") or {}).get("subject") or {}
            main_layers = dict(merged_layered.get("layers") or {})
            if "subject" in main_layers and crop_sub.get("edge_sharpness", 0.0) > 0:
                sub_copy = dict(main_layers["subject"])
                sub_copy["closeup_edge_sharpness"] = crop_sub["edge_sharpness"]
                sub_copy["closeup_fine_grain_rms"] = crop_sub["fine_grain_rms"]
                main_layers["subject"] = sub_copy
                merged_layered["layers"] = main_layers
        merged_layered["view_residuals_rad"] = residuals

    return agg_vecs, merged_layered
