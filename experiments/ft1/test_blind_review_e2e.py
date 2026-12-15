"""End-to-end automated test for FT-1 Phase 4 Blind-Review Server + Phase 5 Statistical Analyzer."""

from __future__ import annotations

import json
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

EXP_DIR = Path(r"E:\忆海\visualocean-release\experiments\ft1")
SERVER_PY = EXP_DIR / "blind_review" / "server.py"
ANALYZE_PY = EXP_DIR / "analysis" / "analyze_ft1.py"
KEY_PATH = EXP_DIR / "blind_review" / "data" / "trials_key.json"
NO_PROXY = build_opener(ProxyHandler({}))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    port = free_port()
    tmp_dir = Path(tempfile.mkdtemp(prefix="ft1_e2e_"))
    test_db = tmp_dir / "test_blind.sqlite3"
    proc = subprocess.Popen(
        [sys.executable, str(SERVER_PY), "--host", "127.0.0.1", "--port", str(port), "--db", str(test_db)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for boot
        for _ in range(40):
            try:
                with NO_PROXY.open(f"http://127.0.0.1:{port}/api/status", timeout=1) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    assert st["total_submissions"] == 0
                    break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError("Blind review server failed to start")

        # 1. Check HTML has zero brand/arm leakage
        html = NO_PROXY.open(f"http://127.0.0.1:{port}/", timeout=3).read().decode("utf-8")
        assert not re.search(r"visualocean|忆海|B1_V6|G7_V6", html, re.I), "Leak found in HTML!"

        # 2. Check all 6 packets assign cleanly, zero leakage in JSON, and opaque PNG image loads
        tkey = json.loads(KEY_PATH.read_text(encoding="utf-8"))["trials_key"]
        rng = random.Random(7)
        seen_packets = set()
        for rev_i in range(6):
            data = json.loads(NO_PROXY.open(f"http://127.0.0.1:{port}/api/assign", timeout=3).read().decode("utf-8"))
            pid = data["packet_id"]
            seen_packets.add(pid)
            raw_json = json.dumps(data, ensure_ascii=False)
            assert not re.search(r"visualocean|忆海|B1_V6|G7_V6|\br0\d\d\b|\"(OFF|FIX|B1|G7)\"", raw_json, re.I), f"Leak in /api/assign for {pid}!"

            # Test fetching first opaque image
            first_trial = data["trials"][0]
            img_url = first_trial["left_images"][0]["url"] if first_trial["kind"] == "pairwise" else first_trial["options"][0]["images"][0]["url"]
            img_bytes = NO_PROXY.open(f"http://127.0.0.1:{port}{img_url}", timeout=3).read()
            assert img_bytes[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG served at {img_url}"

            # Submit synthetic answers (passing attention checks for 5 reviewers, failing for 1)
            answers = {}
            for t in data["trials"]:
                tid = t["trial_id"]
                if t["kind"] == "pairwise":
                    answers[tid] = {"q1": rng.choice(["left", "tie", "right"]), "q2": rng.choice(["left", "tie", "right"]), "elapsed_ms": 4200}
                else:
                    info = tkey[tid]
                    if info["kind"] == "attention_check":
                        ans_slot = info["expected_slot"] if rev_i < 5 else next(s for s in ("A", "B", "C") if s != info["expected_slot"])
                    else:
                        ans_slot = rng.choice(["A", "B", "C"])
                    answers[tid] = {"choice": ans_slot, "elapsed_ms": 3800}

            req = Request(
                f"http://127.0.0.1:{port}/api/submit",
                data=json.dumps({
                    "packet_id": pid, "reviewer_id": f"rev-{rev_i}", "nickname": f"tester{rev_i}",
                    "role": "non_dev", "is_dev": False, "started_at": time.time() - 300, "answers": answers,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(NO_PROXY.open(req, timeout=3).read().decode("utf-8"))
            assert res["ok"] is True

        assert len(seen_packets) == 6, f"Expected all 6 packets round-robined, got {seen_packets}"

        # 3. Verify incomplete submission is rejected with 400
        bad_req = Request(
            f"http://127.0.0.1:{port}/api/submit",
            data=json.dumps({"packet_id": "P1", "answers": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            NO_PROXY.open(bad_req, timeout=3)
            raise AssertionError("Incomplete submission should have returned 400")
        except HTTPError as he:
            assert he.code == 400

        # 4. Run Phase 5 analyzer on the synthetic DB into tmp_dir
        out_a = tmp_dir / "analysis_out"
        subprocess.check_call([sys.executable, str(ANALYZE_PY), "--db", str(test_db), "--out-dir", str(out_a)])
        stats = json.loads((out_a / "phase5_stats.json").read_text(encoding="utf-8"))
        assert stats["primary_filtered"]["submissions_total"] == 6
        assert stats["primary_filtered"]["submissions_kept"] == 5, "Attention-check filter should drop the 1 failing submission"
        assert (out_a / "REPORT.md").is_file()
        print("E2E PASS: zero leakage, 6-packet load balance, PNG serving, validation, attention filter (5/6 kept), and Phase 5 analyzer all verified!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
