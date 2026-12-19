"""Offline FT-1 v3 HTTP and analysis tests using a synthetic, temporary trial bank."""

from __future__ import annotations

import json
import os
import sqlite3
import tarfile
import tempfile
import threading
import unittest
from contextlib import closing
from http.client import HTTPConnection
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


def load_module(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_bank(data):
    trials, keys = {}, {}
    image = "1234567890abcdef.png"
    images = [{"label": "Preview", "url": "/img/" + image}]
    (data / image).write_bytes(b"synthetic-image")
    for comp in ("OFF", "FIX"):
        for i in range(17):
            tid = f"PW{len(trials)}"
            task = f"T{i % 6 + 1}"
            trials[tid] = dict(trial_id=tid, kind="pairwise", task_id=task, task_title="Sample",
                               left_images=images, right_images=images)
            keys[tid] = dict(kind="pairwise", comparison="B1_vs_" + comp, left_arm="B1",
                             right_arm=comp, left_run="r001", right_run="r002", task_id=task)
    for tid in ("OO1", "AC1"):
        trials[tid] = dict(trial_id=tid, kind="odd_one_out", task_id="T1", task_title="Sample",
                           options=[dict(slot=s, images=images) for s in "ABC"])
    keys["AC1"] = dict(kind="attention_check", expected_slot="B")
    keys["OO1"] = dict(kind="odd_one_out", subgroup="test_B1_G7", task_id="T1", odd_slot="B",
                       slots=[dict(run_id="r001")])
    (data / "trials_public.json").write_text(json.dumps(dict(trials=trials)), encoding="utf-8")
    (data / "trials_key.json").write_text(json.dumps(dict(trials_key=keys, excluded_pairs=[])), encoding="utf-8")


class ReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        data = Path(temp.name)
        self.db = data / "test.sqlite3"
        write_bank(data)
        with patch.dict(os.environ, {"DATA_DIR": str(data)}, clear=True):
            self.server = load_module("review", "blind_review/server.py")
            self.analysis = load_module("analysis", "analysis/analyze_ft1.py")
        self.server.init_db(self.db)
        handler = self.server.make_handler(self.db, "/ft1", data, None, {}, None, "",
                                           self.server.RateLimiter())
        self.http = self.server.BlindServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.http.shutdown)

    def request(self, path, payload=None, *, headers=None, status=200):
        with closing(HTTPConnection(*self.http.server_address, timeout=5)) as conn:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request("POST" if body else "GET", "/ft1" + path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            self.assertEqual(resp.status, status)
            return json.loads(raw) if resp.getheader("Content-Type").startswith("application/json") else raw

    def test_v3_session_answers_profile_and_coverage(self):
        self.assertEqual(self.request("/api/status")["active_sessions"], 0)
        self.assertNotIn(b"visualocean", self.request("/").lower())
        self.assertEqual(self.request("/img/1234567890abcdef.png"), b"synthetic-image")
        session = self.request("/api/session", {"reviewer_id": "reviewer"})
        self.assertEqual(len(session["trials"]), 10)
        self.assertNotRegex(json.dumps(session), r"left_arm|right_arm|expected_slot|odd_slot|run_id")
        sid = session["submission_id"]
        self.assertEqual(self.analysis.analyze(self.db)["submissions_kept"], 0)
        tid = session["trials"][0]["trial_id"]
        payload = {"submission_id": sid, "trial_id": tid, "q1": "tie", "choice": "A"}
        self.assertTrue(self.request("/api/answer", payload)["ok"])
        self.request("/api/answer", payload)
        stats = self.request("/api/status")
        self.assertEqual((stats["active_sessions"], stats["total_real_answers"]), (1, 1))
        self.assertEqual(self.analysis.analyze(self.db)["submissions_kept"], 0)
        self.assertEqual(self.analysis.analyze(self.db, require_att_pass=False)["submissions_kept"], 1)
        check = dict(submission_id=sid, trial_id="AC1", choice="A")
        self.request("/api/answer", check)
        self.assertEqual(self.analysis.analyze(self.db)["submissions_kept"], 0)
        self.request("/api/answer", dict(check, choice="B"))
        self.request("/api/profile", dict(submission_id=sid, role="design"))
        valid = self.analysis.analyze(self.db)
        self.assertEqual(valid["submissions_kept"], 1)
        self.assertEqual(valid["submission_audit"][0]["role"], "design")

    def test_last_real_trial(self):
        ids = self.server.REAL_PW_IDS + self.server.REAL_OO_IDS
        session = self.request("/api/session", dict(exclude_trials=ids[:-1]))
        self.assertEqual([t["trial_id"] for t in session["trials"]], [ids[-1], "AC1"])
        self.assertTrue(self.request("/api/session", dict(exclude_trials=ids))["exhausted"])

    def test_rotate_bank_and_package_public_images_only(self):
        from PIL import Image

        home = self.db.parent
        bank = home / "bank"
        meta = home / "_meta"
        meta.mkdir()
        picture = home / "sample.png"
        Image.new("RGB", (8, 8), "navy").save(picture)
        rows = [dict(run_id=f"r{i:03}", task_id=f"T{task}", arm=arm, rep=rep)
                for i, (task, arm, rep) in enumerate(
                    (t, a, r) for t in range(1, 7) for a in ("OFF", "B1", "FIX", "G7") for r in range(1, 4))]
        screenshots = {row["run_id"]: dict(ok=True, screenshots=[str(picture)]) for row in rows}
        (meta / "phase2_main_summary.json").write_text(json.dumps(rows), encoding="utf-8")
        (meta / "phase3_verify.json").write_text(json.dumps(screenshots), encoding="utf-8")
        archive = home / "bundle.tar.gz"
        env = dict(FT1_RUN_ROOT=str(home), DATA_DIR=str(bank), FT1_DEPLOY_TAR=str(archive))
        with patch.dict(os.environ, env):
            builder = load_module("builder", "build_blind_trials.py")
            packager = load_module("packager", "blind_review/package_deploy.py")
        key_path = bank / "trials_key.json"
        builder.main()
        first = json.loads(key_path.read_text(encoding="utf-8"))
        builder.main()
        second = json.loads(key_path.read_text(encoding="utf-8"))
        self.assertEqual(len(second["trials_key"]), 156)
        for field in ("image_map", "trials_key"):
            self.assertTrue(set(first[field]).isdisjoint(second[field]))
        # Exercise the packager with a tiny subset and a deliberately unreferenced image.
        public = json.loads((bank / "trials_public.json").read_text(encoding="utf-8"))
        tid = next(t for t in public["trials"] if t.startswith("PW"))
        public["trials"] = {tid: public["trials"][tid]}
        public["packets"] = {}
        second["trials_key"] = {tid: second["trials_key"][tid]}
        key_path.write_text(json.dumps(second), encoding="utf-8")
        (bank / "trials_public.json").write_text(json.dumps(public), encoding="utf-8")
        packager.main()
        with tarfile.open(archive) as tar:
            names = tar.getnames()
            self.assertEqual(len([x for x in names if x.startswith("images/")]), 2)
            self.assertEqual(len([x for x in names if x.startswith("thumbs/")]), 2)
            self.assertFalse(any("trials_key" in x for x in names))
            self.assertNotIn(b"left_arm", tar.extractfile("data/trials_public.json").read())

    def test_admin_export_opt_in(self):
        self.assertFalse(self.server.ADMIN_TOKEN)
        self.assertTrue(self.server.IP_SALT)
        self.request("/admin/export", status=404)
        self.server.ADMIN_TOKEN = "local-test"
        self.request("/admin/export", status=403)
        self.request("/admin/export?token=local-test", status=403)
        auth = {"Authorization": "Bearer local-test"}
        self.assertEqual(self.request("/admin/export", headers=auth), {"submissions": [], "answers": []})

    def test_all_wins_and_function_threshold(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("INSERT INTO submissions VALUES ('s','LIVE_V3','u','anon','other',0,0,1,1,'test')")
            conn.execute("INSERT INTO answers VALUES ('s','AC1','odd_one_out','B','',500)")
            conn.executemany("INSERT INTO answers VALUES ('s',?,'pairwise','left','',500)",
                             [(tid,) for tid in self.server.REAL_PW_IDS])
        summary = self.analysis.analyze(self.db)
        for comp in ("B1_vs_OFF", "B1_vs_FIX"):
            item = summary["pairwise"][comp]["q1"]
            self.assertEqual(item["wilcoxon_p_two_sided"], 2 / (2 ** 17))
            self.assertEqual(item["perm_p_two_sided"], round(2 / (2 ** 6), 4))
        self.assertTrue(summary["decisions"]["H1_B1_gt_OFF"])
        self.assertTrue(summary["decisions"]["H2_B1_gt_FIX"])
        phase3 = json.loads(self.analysis.PHASE3_AGG_PATH.read_text(encoding="utf-8"))
        phase3["main72_arm_stats"]["OFF"]["func_pass_rate"] = 100
        for rate, result in [(0, "**未达标**"), (90, "**达标**")]:
            phase3["main72_arm_stats"]["B1"]["func_pass_rate"] = rate
            self.assertIn(result, self.analysis.render_report_md(summary, summary, phase3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
