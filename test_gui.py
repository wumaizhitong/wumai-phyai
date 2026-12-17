"""The GUI only reads results: overview/detail rows, the local server's token and Host
checks, the file whitelist, and run_check's per-recording callback.
python -m unittest test_gui
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from http.client import HTTPConnection
from urllib.parse import urlparse, parse_qs

import check_timestamps
import gui
import make_mcap_fixtures
from result import from_json

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "testdata", "sample_result.json")


def sample():
    with open(SAMPLE, encoding="utf-8") as f:
        return from_json(f.read())


class TestRows(unittest.TestCase):
    def test_overview_matches_worst(self):
        ds = sample()
        for res in ds.results:
            row = gui.overview(res)
            worst = min((res.worst(c).verdict for c in {f.check for f in res.findings}),
                        key=gui.RANK.get)
            self.assertEqual(row["verdict"], worst)
            self.assertEqual(row["label"], gui.LABELS[worst])
            if worst in ("fail", "review"):  # the worst finding is named, with its time
                self.assertTrue(row["check"] and row["reason"] and row["when"])
                hit = [f for f in res.findings if f.check == row["check"]
                       and f.target == row["target"] and f.verdict == worst]
                self.assertTrue(hit)
                self.assertTrue(row["when"] == gui.WHOLE or row["when"].endswith(" s"))

    def test_detail_sorted_without_pass(self):
        for res in sample().results:
            fs = gui.detail(res)["findings"]
            self.assertTrue(all(f["verdict"] != "pass" for f in fs))
            ranks = [gui.RANK[f["verdict"]] for f in fs]
            self.assertEqual(ranks, sorted(ranks))

    def test_dataset_rows_are_the_findings(self):
        ds = sample()
        rows = gui.dataset_rows(ds)
        self.assertEqual(len(rows), sum(f.verdict != "pass" for f in ds.findings))
        ds.results = ds.results[:1]
        self.assertEqual(len(gui.dataset_rows(ds)), len(rows))


class TestServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        shutil.copy(SAMPLE, os.path.join(self.tmp, "ts_result.json"))
        with open(os.path.join(self.tmp, "secret.txt"), "w") as f:
            f.write("x")
        self.srv, self.url = gui.serve(self.tmp)
        u = urlparse(self.url)
        self.port, self.token = u.port, parse_qs(u.query)["t"][0]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp)

    def req(self, method, path, body=None, token=True, host=None):
        c = HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Content-Type": "application/json"}
        if token:
            h["X-Token"] = self.token
        if host:
            h["Host"] = host
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def wait_done(self):
        for _ in range(100):
            _, d = self.req("GET", "/api/state")
            s = json.loads(d)
            if not s["running"]:
                return s
            time.sleep(0.05)
        self.fail("check did not finish")

    def test_words_match_report(self):
        # same words as the report (合格 / 不合格 / 请核查), company in the title
        self.assertEqual(gui.LABELS["review"], "REVIEW")
        self.assertEqual(gui.LABELS["info"], "NOT APPLICABLE")
        self.assertNotIn("UNCERTAIN", gui.PAGE)
        self.assertNotIn("timestamp checks", gui.PAGE)
        self.assertIn("苏州物脉智通科技", gui.PAGE)
        self.assertIn("recordings, ${fail} FAIL, ${rev} REVIEW", gui.PAGE)

    def test_token_and_host(self):
        self.assertEqual(self.req("GET", "/api/state", token=False)[0], 403)
        self.assertEqual(self.req("GET", "/api/state", host=f"evil.example:{self.port}")[0], 403)
        self.assertEqual(self.req("POST", "/api/check", {"src": "x"}, token=False)[0], 403)
        self.assertEqual(self.req("GET", f"/?t={self.token}", token=False)[0], 200)
        code, page = self.req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn(self.token.encode(), page)

    def test_open_result_and_files(self):
        code, _ = self.req("POST", "/api/check",
                           {"src": os.path.join(self.tmp, "ts_result.json")})
        self.assertEqual(code, 200)
        s = self.wait_done()
        self.assertEqual(s["error"], "")
        self.assertEqual(s["total"], len(sample().results))
        self.assertTrue(s["has_fail"])
        self.assertIn("ts_result.json", s["files"])
        self.assertEqual(self.req("GET", "/api/detail?i=0")[0], 200)
        self.assertEqual(self.req("GET", "/api/detail?i=99")[0], 404)
        self.assertEqual(self.req("GET", "/files/ts_result.json")[0], 200)
        for bad in ("secret.txt", "..%2Fsecret.txt", "../ts_result.json"):
            self.assertEqual(self.req("GET", "/files/" + bad)[0], 404, bad)

    def test_bad_input(self):
        self.assertEqual(self.req("POST", "/api/check", {"src": " "})[0], 400)
        self.assertEqual(self.req("POST", "/api/check", {"src": "a", "max_episodes": "x"})[0], 400)


class TestRunCheck(unittest.TestCase):
    def test_callback_and_stop(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            make_mcap_fixtures.make(src)
            n = len([f for f in os.listdir(src) if f.endswith(".mcap")])
            seen = []
            ds = check_timestamps.run_check(src, out, on_recording=seen.append)
            self.assertEqual(len(seen), n)
            self.assertEqual([r.name for r in seen], [r.name for r in ds.results])
            for name in ("ts_result.json", "ts_report.html", "ts_summary.csv"):
                self.assertTrue(os.path.exists(os.path.join(out, name)), name)
            ds = check_timestamps.run_check(src, out, stop=lambda: True)
            self.assertEqual(len(ds.results), 1)


class TestStart(unittest.TestCase):
    """Local input only (user decision 2026-12-14); the yaml files are read before the
    check starts and passed through to run_check like the command line options."""

    def wait(self, s):
        for _ in range(200):
            if not s.running:
                return
            time.sleep(0.01)

    def test_local_only_and_yaml(self):
        calls = []
        orig = check_timestamps.run_check
        check_timestamps.run_check = lambda src, out, **kw: calls.append((src, kw))
        try:
            with tempfile.TemporaryDirectory() as d:
                s = gui.Session(d)
                self.assertIn("not found", s.start("user/dataset"))
                self.assertFalse(s.running)
                good = os.path.join(d, "fps.yaml")
                with open(good, "w") as f:
                    f.write('nominal_fps:\n  "/cam_*/image_raw": 30\n')
                bad = os.path.join(d, "bad.yaml")
                with open(bad, "w") as f:
                    f.write("nominal_fps: {a: -1}\n")
                self.assertTrue(s.start(d, nominal=bad).startswith("--nominal-fps:"))
                self.assertTrue(s.start(d, declare=os.path.join(d, "none.yaml"))
                                .startswith("--declare:"))
                self.assertEqual(calls, [])
                self.assertEqual(s.start(d), "")
                self.wait(s)
                self.assertEqual(s.start(d, nominal=good, declare=good), "")
                self.wait(s)
        finally:
            check_timestamps.run_check = orig
        self.assertEqual(len(calls), 2)
        self.assertNotIn("nominal", calls[0][1])
        self.assertNotIn("video", calls[0][1])  # local videos are always read
        self.assertEqual((calls[1][1]["nominal"], calls[1][1]["declare"]), (good, good))


if __name__ == "__main__":
    unittest.main()
