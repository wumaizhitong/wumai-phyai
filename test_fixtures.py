"""The fault-injected MCAP samples from make_mcap_fixtures.py must get exactly the
verdicts in their expected.json.  python -m unittest test_fixtures
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import check_timestamps
import make_mcap_fixtures
import mcap_reader
import ts_check


class TestFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        make_mcap_fixtures.make(cls.tmp.name)
        with open(os.path.join(cls.tmp.name, "expected.json")) as f:
            cls.expected = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, name):
        streams, _ = mcap_reader.read_mcap(os.path.join(self.tmp.name, name + ".mcap"))
        return ts_check.check_episode(streams)

    def test_all_verdicts(self):
        self.assertEqual(set(self.expected), set(make_mcap_fixtures.FIXTURES))
        for name, exp in self.expected.items():
            _, _, summary = self.check(name)
            got = {c: summary[c]["verdict"] for c in exp["summary"]}
            self.assertEqual(got, exp["summary"], name)

    def test_offset_pairs(self):
        # T3 compares each stream with the 100 Hz reference only: the 30 ms between the
        # two 10 Hz sensors folds below the blind limit; the receive times flag it
        _, pairs, summary = self.check("offset_10hz")
        self.assertEqual(summary["reference"], "/follower/joint_states")
        p = {q["a"]: q for q in pairs}["/wrist/ft"]
        self.assertEqual(p["T3"]["verdict"], "pass")
        self.assertIn("review: receive times show a constant difference of 30",
                      p["T3"]["note"])
        # with a 10 Hz reference the offset shows, but the slow reference makes it review
        _, pairs, summary = ts_check.check_episode(
            mcap_reader.read_mcap(os.path.join(self.tmp.name, "offset_10hz.mcap"))[0],
            reference="/gripper/state")
        p = {q["a"]: q for q in pairs}["/wrist/ft"]
        self.assertEqual(p["T3"]["verdict"], "review")
        self.assertAlmostEqual(p["median_ms"], 30.0, delta=1.0)
        # the 25 ms camera lag next to 100 Hz joints is folded back below the blind limit
        _, pairs, _ = self.check("offset_hidden")
        p = {q["a"]: q for q in pairs}["/cam/image_raw"]
        self.assertEqual(p["T3"]["verdict"], "pass")
        self.assertAlmostEqual(p["blind_ms"], 5.0, delta=0.1)
        self.assertLessEqual(p["max_ms"], 5.0 + 2.0)
        # the receive times differ by 25 ms, below the camera limit (20 ms + one frame
        # period, a USB camera is normally ~30 ms slower): no review note
        self.assertAlmostEqual(p["lat_diff_ms"], -25.0, delta=1.0)
        self.assertNotIn("review", p["T3"].get("note", ""))
        rows, _, _ = self.check("offset_hidden")
        cam = {r["stream"]: r for r in rows}["/cam/image_raw"]
        self.assertIn("after receipt", cam["T1"]["note"])
        self.assertEqual(cam["T1"]["verdict"], "pass")
        # no review note when the receive times agree
        _, pairs, _ = self.check("clean")
        self.assertTrue(all("review" not in q["T3"].get("note", "") for q in pairs))

    def test_loss_in_t5(self):
        rows, _, _ = self.check("driver_drops")
        cam = {r["stream"]: r for r in rows}["/cam/image_raw"]
        self.assertEqual(cam["T5"]["verdict"], "fail")      # > 0.1 % missing
        self.assertGreater(cam["T5"]["values"]["missing"], 100)
        self.assertEqual(cam["V2"]["verdict"], "fail")      # effective ~12 fps
        rows, _, _ = self.check("drops")
        cam = {r["stream"]: r for r in rows}["/cam/image_raw"]
        self.assertEqual(cam["T5"]["values"]["missing"], 3)

    def test_cli_exit_codes(self):
        for name, code in (("clean", 0), ("zero_cmd", 1)):
            with tempfile.TemporaryDirectory() as out, redirect_stdout(io.StringIO()):
                rc = check_timestamps.main([os.path.join(self.tmp.name, name + ".mcap"),
                                            "--out", out])
            self.assertEqual(rc, code, name)


HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "samples")


class TestSamples(unittest.TestCase):
    """The shipped samples/ must match the generator, and checking them must give the
    shipped reference results (the CSV files users compare with)."""

    def test_samples_match_generator(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            make_mcap_fixtures.make_samples(tmp)
            for sub in ("good", "faulty"):
                names = sorted(os.listdir(os.path.join(tmp, sub)))
                self.assertEqual(names, sorted(os.listdir(os.path.join(SAMPLES, sub))), sub)
                for n in names:
                    with open(os.path.join(tmp, sub, n), "rb") as a, \
                            open(os.path.join(SAMPLES, sub, n), "rb") as b:
                        self.assertTrue(a.read() == b.read(),
                                        f"samples/{sub}/{n} is stale: "
                                        "python make_mcap_fixtures.py --samples samples")

    def test_reference_results(self):
        for sub, extra, code in (("good", ["--declare", os.path.join(SAMPLES, "good",
                                                                     "declare.yaml")], 0),
                                 ("faulty", [], 1)):
            with tempfile.TemporaryDirectory() as out, redirect_stdout(io.StringIO()):
                rc = check_timestamps.main([os.path.join(SAMPLES, sub), "--out", out,
                                            "--no-pdf"] + extra)
                self.assertEqual(rc, code, sub)
                for f in ("ts_summary.csv", "ts_dataset.csv", "ts_streams.csv",
                          "ts_pairs.csv"):
                    with open(os.path.join(out, f)) as a, \
                            open(os.path.join(SAMPLES, "reference", sub, f)) as b:
                        self.assertEqual(a.read(), b.read(), f"reference/{sub}/{f}")


if __name__ == "__main__":
    unittest.main()
