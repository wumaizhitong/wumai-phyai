"""HTML report of the timestamp checks: reads the result file (ts_result.json) and writes
one self-contained page. It computes nothing; what it shows is described in README,
"Output".

  python ts_report.py ts_result.json [--out ts_report.html] [--footer TEXT] [--no-pdf]
  wumai-phyai report ts_result.json

Next to the HTML it writes ts_report.pdf, printed by a Chrome or Edge already on the computer
(headless, no extra Python package); without one the PDF is skipped with a note.
"""

import argparse
import html
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone

try:  # installed as the wumai_phyai package, or run from this folder
    from .result import from_json
except ImportError:
    from result import from_json

# credit line under the title and at the end (option name: footer)
FOOTER = "由开源工具 wumai-phyai 生成（苏州物脉智通科技有限公司）· 本报告不是认证 · http://www.wumaizhitong.com"
WORDS = {"pass": "合格", "fail": "不合格", "review": "请核查", "info": "不适用"}
# report order: alphabetical
STREAM_ORDER = ("F1", "Q1", "T0", "T1", "T2", "T3", "T4", "T5", "V1", "V2")
DATASET_ORDER = ("C1", "M1", "M2", "M3", "M4", "M6", "U1")
# what each check looks at, end of the report (keep in step with README "What it checks")
CHECK_DESC = {
    "T0": "时间戳是不是真实的采集时间，还是合成的等间隔时间或写盘时成批打的时间。这一项只写情况，"
          "结论记不适用；不是真实采集时间时，各路流之间的偏差量不准，所以 T3 判请核查",
    "T1": "每条消息都有时间戳（不为 0）；序号可以没有",
    "T2": "各路流的时间戳单位和时钟一致（例如都是 UNIX 纳秒，不能一路是开机时间）",
    "T3": "每路流和参考流（默认第一路关节流）的时间戳偏差小于 20 ms",
    "T4": "同一路流里时间戳不重复、不倒退",
    "T5": "丢帧率（缺失帧 ÷ 期望帧，按每路流、每段算）不超过 0.1%（按 SJ/T 12250 5.2.3 e)，报批稿）",
    "V1": "图像短边不小于 480 像素",
    "V2": "帧率不低于 30 fps，也按实际录下的帧数算一遍",
    "F1": "字段缺失率：一个字段为空或 NaN 的消息不超过 5%；整个数据集都没有的字段记为未采集",
    "Q1": "冻结帧（图像字节和上一帧完全相同）和重复帧；有就请核查",
    "C1": "同一数据集里同名的流在各条录制里编码、字段、数据类型和图像尺寸一致",
    "U1": "同名字段在各条录制里声明的单位一致",
    "M1": "元数据里有传感器参数（相机分辨率、内参、帧率，关节采集频率）和环境信息（场景编号、类型、名称）",
    "M2": "每路流、每个字段有名字，能分出设备来源和数据形式；向量的每一维有名字",
    "M3": "每条录制有自己的唯一标识，没有重复（没有标识时用文件哈希查重）",
    "M4": "注明了坐标系和计量单位",
    "M6": "数据和元数据一致：声明的段数、帧数、每段长度、视频帧数、全局 index 和统计量（stats）"
          "与实际数据相符；数据里没有这些声明时（如 MCAP、AgiBot）记不适用",
}
VERDICTS = ("结论：合格；不合格；请核查（现有数据信息对该条判定不够，需要人工重查；明细里写了原因和"
            "怎么核查）；不适用（这条录制没有这项检查用的数据，或按规则这一项不判，只说明情况，不用处理）。")
BASIS = ("结论按我们对 YD/T 6771（报批稿）的理解给出；T5 丢帧按我们对 SJ/T 12250（报批稿）5.2.3 e) "
         "的理解。本报告不是最终认证。")

CSS = """
:root{--bg:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;
--crit:#dc3c3d;--warn:#b07d00;--good:#0aac23}
@media (prefers-color-scheme:dark){:root{--bg:#0b0b0b;--surface:#191919;--ink:#efefef;
--ink2:#9c9c9c;--grid:#303030;--crit:#eb6263;--warn:#fbb315}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:1100px;margin:0 auto;padding:40px 24px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 12px;padding-top:8px;border-top:1px solid var(--grid)}
h3{font-size:16px;margin:24px 0 8px}
.sub,.muted{color:var(--ink2)}.muted{font-size:13px}.stamp{white-space:pre-wrap}
table{border-collapse:collapse;width:100%;font-size:14px;background:var(--surface)}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:500;font-size:13px;white-space:nowrap}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.v{white-space:nowrap;font-weight:500}.v::before{margin-right:4px}
.v-fail::before{content:"✕";color:var(--crit)}.v-review::before{content:"!";color:var(--warn);font-weight:700}
.v-pass::before{content:"✓";color:var(--good)}.v-info::before{content:"–";color:var(--ink2)}
.credit{margin:0 0 6px;color:var(--ink2);font-size:14px}
.credit.end{margin-top:24px;text-align:center}
dl.checks{display:grid;grid-template-columns:3em 1fr;gap:4px 12px;font-size:14px}
dl.checks dt{font-weight:600}dl.checks dd{margin:0}
@page{size:A4 landscape;margin:12mm}
@media print{body{background:#fff}h2{break-after:avoid}tr{break-inside:avoid}thead{display:table-header-group}}
"""



def beijing_time(iso):
    """'2026-12-16T06:58:35+00:00' -> '2026-12-16  14:58:35 北京时间'; unparsable text is shown as is."""
    try:
        t = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return iso
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    t = t.astimezone(timezone(timedelta(hours=8)))
    return f"{t:%Y-%m-%d}  {t:%H:%M:%S} 北京时间"

def esc(s):
    return html.escape(str(s))


def verdict(v, title=""):
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="v v-{esc(v)}"{t}>{WORDS.get(v, esc(v))}</span>'


def _checks(ds):
    """All stream checks, in report order, plus any other found in the result; a check a
    recording does not have shows 不适用."""
    seen = {f.check for r in ds.results for f in r.findings}
    return list(STREAM_ORDER) + sorted(seen - set(STREAM_ORDER))


def _seconds(ns):
    return "" if ns is None else f"{ns / 1e9:.3f}"


def summary_table(ds, checks):
    head = "".join(f"<th>{c}</th>" for c in checks)
    rows = []
    for res in ds.results:
        cells = "".join(f"<td>{verdict(w.verdict, '；核查：'.join(x for x in (w.reason, w.hint) if x))}</td>"
                        for w in (res.worst(c) for c in checks))
        rows.append(f"<tr><td>{esc(res.name)}</td>{cells}</tr>")
    return f"<table><tr><th>录制</th>{head}</tr>{''.join(rows)}</table>"


def findings_table(fs, with_target=True):
    rows = []
    for f in fs:
        tgt = f"<td>{esc(f.target)}</td>" if with_target else ""
        extra = "；".join(x for x in (f.reason, f.note, f.hint and "核查：" + f.hint) if x)
        rows.append(f"<tr><td>{esc(f.check)}</td>{tgt}<td>{verdict(f.verdict)}</td>"
                    f"<td>{esc(extra)}</td><td class='num'>{_seconds(f.first_ns)}</td>"
                    f"<td class='num'>{'' if f.count is None else esc(f.count)}</td></tr>")
    th = "<th>对象</th>" if with_target else ""
    return (f"<table><tr><th>检查</th>{th}<th>结论</th><th>原因</th><th>首次出现 (s)</th>"
            f"<th>次数</th></tr>{''.join(rows)}</table>")


def build_html(ds, footer=FOOTER, title="遥操作数据集质量检查报告"):
    checks = _checks(ds)
    order = {c: i for i, c in enumerate(sorted(set(checks) | set(DATASET_ORDER)))}
    worst = [{f.verdict for f in r.findings} for r in ds.results]
    n_fail = sum(1 for v in worst if "fail" in v)
    n_rev = sum(1 for v in worst if "review" in v and "fail" not in v)
    sources = sorted({r.source for r in ds.results if r.source})
    counts = f"{len(ds.results)} 条录制，{n_fail} 条不合格，{n_rev} 条请核查"
    ds_lines = []   # dataset-level checks that are not pass, one line under the counts
    for v, name in (("fail", "不合格"), ("review", "请核查")):
        ids = sorted({f.check for f in ds.findings if f.verdict == v}, key=lambda c: order.get(c, 99))
        if ids:
            ds_lines.append(f"{len(ids)} 项{name}（{'、'.join(ids)}）")
    stamp = []
    if ds.tool_version:
        stamp.append(f"工具版本 {ds.tool_version}")
    if ds.created:
        stamp.append(f"质量检查报告生成于 {beijing_time(ds.created)}")
    out = [f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{esc(title)}</title><style>{CSS}</style></head><body><main>",
           f"<h1>{esc(title)}</h1>",
           f"<p class='credit'>{esc(footer)}</p>" if footer else "",
           f"<p class='muted stamp'>{esc('　　'.join(stamp))}</p>" if stamp else "",
           f"<p class='sub'>{esc(counts)}</p>"]
    if ds_lines:
        out.append(f"<p class='sub'>数据集级检查：{esc('，'.join(ds_lines))}</p>")
    if sources:
        out.append(f"<p class='muted'>数据集来源：{esc('；'.join(sources))}</p>")
    out.append(f"<p class='muted'>{esc(BASIS)}</p>")
    out.append(f"<p class='muted'>{esc(VERDICTS)}</p>")
    if ds.params:
        ps = "，".join(f"{k}={v}" for k, v in ds.params.items())
        out.append(f"<p class='muted'>参数：{esc(ps)}</p>")

    out.append("<h2>汇总</h2><p class='muted'>每行一条录制，每列一项检查，取这条录制里最差的结论"
               "（鼠标停在结论上看原因）。</p>")
    out.append(summary_table(ds, checks))

    if ds.findings:
        out.append("<h2>数据集级检查</h2>")
        fs = sorted(ds.findings, key=lambda f: order.get(f.check, 99))
        out.append(findings_table(fs))

    out.append("<h2>每条录制的明细</h2><p class='muted'>只列不是合格的结论。</p>")
    for res in ds.results:
        bad = sorted((f for f in res.findings if f.verdict != "pass"),
                     key=lambda f: (order.get(f.check, 99), f.target))
        out.append(f"<h3>{esc(res.name)}</h3>")
        out.append(f"<p class='muted'>{len(res.streams)} 路流，{len(res.pairs)} 对配对"
                   + (f"，{len(res.skipped)} 个话题没读" if res.skipped else "") + "</p>")
        if bad:
            out.append(findings_table(bad))
        else:
            out.append("<p>全部合格。</p>")
        if res.skipped:
            items = "".join(f"<li>{esc(t)}：{esc(why)}</li>" for t, why in res.skipped.items())
            out.append(f"<p class='muted'>没读的话题：</p><ul class='muted'>{items}</ul>")
    out.append("<h2>每项检查查的是什么</h2>")
    items = "".join(f"<dt>{c}</dt><dd>{esc(CHECK_DESC[c])}</dd>"
                    for c in sorted(STREAM_ORDER + DATASET_ORDER) if c in CHECK_DESC)
    out.append(f"<dl class='checks'>{items}</dl>")
    if footer:
        out.append(f"<p class='credit end'>{esc(footer)}</p>")
    out.append("</main></body></html>")
    return "\n".join(out) + "\n"


BROWSERS = ("chrome", "google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
            "msedge", "microsoft-edge", "microsoft-edge-stable")


def find_browser():
    """A Chrome, Chromium or Edge to print the PDF with: $PHYAI_DQ_BROWSER, then PATH, then the
    usual install folders (Windows, macOS, Playwright's cache). None when there is none."""
    env = os.environ.get("PHYAI_DQ_BROWSER")
    if env:
        return env if os.path.isfile(env) or shutil.which(env) else None
    for name in BROWSERS:
        p = shutil.which(name)
        if p:
            return p
    cands = []
    for base in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"),
                 os.environ.get("LOCALAPPDATA")):
        if base:
            cands += [os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
                      os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")]
    cands += ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
    pw = pathlib.Path.home() / ".cache" / "ms-playwright"
    cands += sorted(str(p) for p in pw.glob("chromium-*/chrome-linux*/chrome"))[::-1]
    return next((c for c in cands if os.path.isfile(c)), None)


def html_to_pdf(html_path, pdf_path=None, timeout=120):
    """Print html_path to a PDF with a headless Chrome/Edge. Returns (pdf_path, None) or
    (None, reason) when no browser is found or printing fails."""
    pdf_path = pdf_path or os.path.splitext(html_path)[0] + ".pdf"
    exe = find_browser()
    if not exe:
        return None, "no Chrome or Edge found (set PHYAI_DQ_BROWSER to its path)"
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    with tempfile.TemporaryDirectory() as prof:  # own profile: works while the user's browser runs
        cmd = [exe, "--headless", "--disable-gpu", "--no-sandbox", "--no-first-run",
               f"--user-data-dir={prof}", "--no-pdf-header-footer",
               f"--print-to-pdf={os.path.abspath(pdf_path)}",
               pathlib.Path(os.path.abspath(html_path)).as_uri()]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, f"printing with {exe} failed: {e}"
    if not os.path.isfile(pdf_path) or os.path.getsize(pdf_path) == 0:
        return None, f"printing with {exe} wrote no PDF"
    return pdf_path, None


def write_report(ds, path, footer=FOOTER, pdf=False):
    """Write the HTML report; with pdf=True also the PDF next to it (a missing browser only
    prints a note). Returns the PDF path or None."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_html(ds, footer=footer))
    if not pdf:
        return None
    out, why = html_to_pdf(path)
    if why:
        print(f"PDF skipped: {why}", file=sys.stderr)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("result", help="result file written by check (ts_result.json)")
    ap.add_argument("--out", default=None, help="HTML file (default: ts_report.html next to it)")
    ap.add_argument("--footer", default=FOOTER, help='footer text; "" for none')
    ap.add_argument("--no-pdf", action="store_true", help="write only the HTML, not the PDF")
    args = ap.parse_args(argv)
    with open(args.result, encoding="utf-8") as f:
        ds = from_json(f.read())
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.result)),
                                   "ts_report.html")
    pdf = write_report(ds, out, footer=args.footer, pdf=not args.no_pdf)
    print(out)
    if pdf:
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
