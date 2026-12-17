"""Contract test for interface two: the result file. testdata/
sample_result.json covers every verdict and scope; reading it back and writing it again
must give the same text.  python -m unittest test_result
"""

import os
import unittest

import numpy as np

import ts_report
from result import SCOPES, VERDICTS, DatasetResult, Finding, RecordingResult, from_json, to_json

SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata", "sample_result.json")


class TestResult(unittest.TestCase):
    def setUp(self):
        with open(SAMPLE) as f:
            self.text = f.read()
        self.ds = from_json(self.text)

    def test_round_trip(self):
        self.assertEqual(to_json(self.ds) + "\n", self.text)
        self.assertIsInstance(self.ds.results[0], RecordingResult)
        self.assertIsInstance(self.ds.results[0].findings[0], Finding)

    def test_sample_covers_all(self):
        fs = list(self.ds.all_findings())
        self.assertEqual({f.verdict for f in fs}, set(VERDICTS))
        self.assertEqual({f.scope for f in fs}, set(SCOPES))

    def test_worst(self):
        r1, r2 = self.ds.results
        self.assertEqual(r1.worst("T4").verdict, "fail")
        self.assertEqual(r1.worst("T4").count, 1)
        self.assertEqual(r1.worst("T1").verdict, "pass")
        self.assertEqual(r1.worst("T5").verdict, "info")
        # fail outranks review among the T3 pairs
        self.assertEqual((r1.worst("T3").verdict, r1.worst("T3").count), ("fail", 1))
        # an event-stream info alone still shows; next to an assessed stream it would not
        self.assertEqual(r1.worst("V2").verdict, "info")
        r1.findings.append(Finding("V2", "stream", "/cam/image_raw"))
        self.assertEqual(r1.worst("V2").verdict, "pass")
        self.assertEqual(r2.worst("T0").verdict, "info")
        w = r2.worst("T3")
        self.assertEqual((w.verdict, w.reason), ("info", "no stream"))

    def test_worst_reason_is_highest_loss(self):
        r = RecordingResult("x", "mcap", findings=[
            Finding("T5", "stream", "/a", verdict="fail", reason="a 1%",
                    values={"missing_rate": 0.01}),
            Finding("T5", "stream", "/b", verdict="fail", reason="b 30%",
                    values={"missing_rate": 0.30})])
        w = r.worst("T5")
        self.assertEqual((w.reason, w.count), ("b 30%", 2))

    def test_has_fail(self):
        self.assertTrue(self.ds.has_fail())
        self.assertFalse(DatasetResult([self.ds.results[1]]).has_fail())

    def test_numpy_values(self):
        r = RecordingResult("x", "mcap", streams=[{"n": np.int64(3), "p": np.float64(0.5)}])
        back = from_json(to_json(DatasetResult([r])))
        self.assertEqual(back.results[0].streams[0], {"n": 3, "p": 0.5})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Finding("T1", "stream", verdict="ok")
        with self.assertRaises(ValueError):
            Finding("T1", "episode")
        with self.assertRaises(ValueError):
            from_json(self.text.replace('"schema": 1', '"schema": 99'))


class TestReport(unittest.TestCase):
    """ts_report.py renders the sample result without computing anything."""

    def setUp(self):
        with open(SAMPLE) as f:
            self.ds = from_json(f.read())

    def test_html_has_all(self):
        page = ts_report.build_html(self.ds)
        for r in self.ds.results:
            self.assertIn(r.name, page)
        for word in ts_report.WORDS.values():
            self.assertIn(word, page)
        for f in self.ds.findings:
            self.assertIn(f.check, page)
        self.assertIn(ts_report.FOOTER, page)
        self.assertIn("YD/T 6771", page)
        self.assertIn("SJ/T 12250", page)

    def test_no_footer(self):
        self.assertNotIn("class='credit'", ts_report.build_html(self.ds, footer=""))

    def test_escapes(self):
        self.ds.results[0].name = "<b>x</b>"
        page = ts_report.build_html(self.ds)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", page)
        self.assertNotIn("<b>x</b>", page)

    def test_cli(self):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            out = os.path.join(d, "r.html")
            self.assertEqual(ts_report.main([SAMPLE, "--out", out, "--footer", "ACME",
                                             "--no-pdf"]), 0)
            self.assertFalse(os.path.exists(os.path.join(d, "r.pdf")))
            with open(out, encoding="utf-8") as f:
                self.assertIn("<p class='credit'>ACME</p>", f.read())

    def test_check_descriptions(self):
        page = ts_report.build_html(self.ds)
        self.assertIn("每项检查查的是什么", page)
        for c in ts_report.STREAM_ORDER + ts_report.DATASET_ORDER:
            self.assertIn(c, ts_report.CHECK_DESC)   # every check has a line
            self.assertIn(f"<dt>{c}</dt>", page)
        self.assertLess(page.index(ts_report.FOOTER), page.index("<h2>"))   # credit on top
        self.assertGreater(page.rindex(ts_report.FOOTER), page.rindex("</dl>"))   # and at the end
        for top in ("结论：", "参数："):   # verdict legend and parameters before the summary
            self.assertLess(page.index(top), page.index("<h2>"))
        self.assertNotIn("退出码", page)
        subs = [x.split("</p>")[0] for x in page.split("<p class='sub'>")[1:]]
        self.assertRegex(subs[0], r"^\d+ 条录制，\d+ 条不合格，\d+ 条请核查$")
        self.assertLess(page.index("生成于"), page.index("<p class='sub'>"))   # date under the credit
        self.assertLess(page.index("工具版本"), page.index("质量检查报告生成于"))   # version first
        self.assertEqual(ts_report.beijing_time("2026-12-16T06:58:35+00:00"), "2026-12-16  14:58:35 北京时间")
        self.assertEqual(ts_report.beijing_time("not a date"), "not a date")
        # all stream checks are columns, even ones no recording has; info shows as 不适用
        head = page.split("<tr><th>录制</th>")[1].split("</tr>")[0]
        self.assertEqual(head, "".join(f"<th>{c}</th>" for c in ts_report.STREAM_ORDER))
        self.assertIn(">不适用</span>", page)
        self.assertNotIn(">信息</span>", page)
        bad = {f.check for f in self.ds.findings if f.verdict in ("fail", "review")}
        if bad:
            self.assertTrue(subs[1].startswith("数据集级检查："))
            for c in bad:
                self.assertIn(c, subs[1])
        self.assertIn("数据集来源：", page)
        self.assertNotIn("本项目自加", ts_report.BASIS + ts_report.CHECK_DESC["T5"])
        dts = [p.split("</dt>")[0] for p in page.split("<dt>")[1:]]
        self.assertEqual(dts, sorted(dts))   # checks explained in alphabetical order

    @unittest.skipUnless(ts_report.find_browser(), "no Chrome or Edge on this computer")
    def test_pdf(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.html")
            pdf = ts_report.write_report(self.ds, out, pdf=True)
            self.assertEqual(pdf, os.path.join(d, "r.pdf"))
            with open(pdf, "rb") as f:
                self.assertEqual(f.read(5), b"%PDF-")

    def test_pdf_without_browser(self):
        import tempfile
        old = os.environ.get("PHYAI_DQ_BROWSER")
        os.environ["PHYAI_DQ_BROWSER"] = "/nonexistent/chrome"
        try:
            with tempfile.TemporaryDirectory() as d:
                path, why = ts_report.html_to_pdf(os.path.join(d, "r.html"))
                self.assertIsNone(path)
                self.assertIn("no Chrome or Edge", why)
        finally:
            if old is None:
                del os.environ["PHYAI_DQ_BROWSER"]
            else:
                os.environ["PHYAI_DQ_BROWSER"] = old


if __name__ == "__main__":
    unittest.main()
