"""Graphical front end of the checks: a local HTML page that runs `wumai-phyai check`
and shows each recording as soon as it is checked (verdicts come from CheckResult).

  wumai-phyai gui [--web] [--port N] [--out DIR]
      desktop window when pywebview is installed (pip install wumai-phyai[gui]);
      --web (or no pywebview): only the local server, opened in the default browser

Inputs: a local folder, a recording or a ts_result.json (no Hub ids). The server listens
on 127.0.0.1 only and every request carries a random token.
"""

import argparse
import json
import os
import secrets
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:  # installed as the wumai_phyai package, or run from this folder
    from . import __version__, check_timestamps, ts_report
    from .result import from_json
except ImportError:
    import check_timestamps
    import ts_report
    from result import from_json
    __version__ = "dev"

LABELS = {"fail": "FAIL", "review": "REVIEW", "pass": "PASS", "info": "NOT APPLICABLE"}
RANK = {"fail": 0, "review": 1, "pass": 2, "info": 3}
ORDER = tuple(sorted(ts_report.STREAM_ORDER + ts_report.DATASET_ORDER))
FILES = ("ts_report.html", "ts_report.pdf", "ts_result.json", "ts_summary.csv", "ts_streams.csv",
         "ts_pairs.csv", "ts_dataset.csv")
WHOLE = "whole episode"


def _when(f):
    return WHOLE if f.first_ns is None else f"{f.first_ns / 1e9:.3f} s"


def _sorted(fs):
    order = {c: i for i, c in enumerate(ORDER)}
    return sorted(fs, key=lambda f: (RANK[f.verdict], order.get(f.check, 99), f.target))


def finding_row(f):
    return {"check": f.check, "target": f.target, "verdict": f.verdict,
            "label": LABELS[f.verdict], "reason": f.reason, "note": f.note,
            "hint": f.hint, "when": _when(f), "count": f.count}


def overview(res):
    """One table row of a RecordingResult: worst verdict, the finding behind it and where it first occurs."""
    checks = {f.check for f in res.findings}
    worst = [res.worst(c) for c in checks]
    verdict = min((w.verdict for w in worst), key=RANK.get, default="info")
    top = None
    if verdict in ("fail", "review"):
        # the finding itself (target, first time), not the per-check summary
        cand = [f for f in res.findings if f.verdict == verdict
                and res.worst(f.check).verdict == verdict
                and not (f.reason.startswith("event stream") and len(res.of(f.check)) > 1)]
        top = (_sorted(cand) or [None])[0]
    n = {v: sum(1 for w in worst if w.verdict == v) for v in RANK}
    return {"name": res.name, "source": res.source, "verdict": verdict,
            "label": LABELS[verdict], "streams": len(res.streams),
            "check": top.check if top else "", "target": top.target if top else "",
            "reason": top.reason if top else "", "hint": top.hint if top else "",
            "when": _when(top) if top else "",
            "checks_fail": n["fail"], "checks_review": n["review"]}


def detail(res):
    """Every finding of one recording that is not pass, worst first, plus skipped topics."""
    return {"name": res.name, "streams": len(res.streams), "pairs": len(res.pairs),
            "findings": [finding_row(f) for f in _sorted(f for f in res.findings
                                                         if f.verdict != "pass")],
            "skipped": [{"topic": t, "reason": why} for t, why in res.skipped.items()]}


def dataset_rows(ds):
    """Dataset-level findings that are not pass (C1, U1, M1-M4, M6), worst first."""
    return [finding_row(f) for f in _sorted(ds.findings) if f.verdict != "pass"]


class Session:
    """The one check that runs at a time, and what the page polls."""

    def __init__(self, out):
        self.lock = threading.Lock()
        self.out = out
        self.reset()

    def reset(self, src=""):
        self.src, self.results, self.ds = src, [], None
        self.running, self.error, self.stop_flag = False, "", False

    def state(self, since=0):
        with self.lock:
            return {"src": self.src, "out": self.out, "running": self.running,
                    "error": self.error, "total": len(self.results),
                    "rows": [overview(r) for r in self.results[since:]],
                    "since": since,
                    "dataset": dataset_rows(self.ds) if self.ds else None,
                    "files": [n for n in FILES if self.ds and
                              os.path.exists(os.path.join(self.out, n))],
                    "has_fail": bool(self.ds and self.ds.has_fail())}

    def start(self, src, out="", max_episodes=0, nominal="", declare=""):
        """Start a check of a local folder or recording, or open a ts_result.json.
        Returns "" or the error to show; the yaml files are read before anything runs."""
        src, nominal, declare = src.strip(), nominal.strip(), declare.strip()
        if not os.path.exists(src):
            return f"not found: {src} (only local folders and files are checked)"
        opts = {}
        for key, path, load in (("nominal", nominal, check_timestamps.load_nominal_fps),
                                ("declare", declare, check_timestamps.load_declare)):
            if path:
                try:
                    load(path)
                except (ValueError, OSError) as e:
                    flag = "--nominal-fps" if key == "nominal" else "--declare"
                    return f"{flag}: {e}"
                opts[key] = path
        with self.lock:
            if self.running:
                return "a check is running"
            self.reset(src)
            if out:
                self.out = out
            self.running = True
        if src.endswith(".json") and os.path.isfile(src):
            threading.Thread(target=self._open, args=(src,), daemon=True).start()
        else:
            threading.Thread(target=self._check, args=(src, max_episodes, opts),
                             daemon=True).start()
        return ""

    def _append(self, res):
        with self.lock:
            self.results.append(res)

    def _check(self, src, max_episodes, opts=None):
        try:
            ds = check_timestamps.run_check(src, self.out, max_episodes=max_episodes,
                                            on_recording=self._append, pdf=True,
                                            stop=lambda: self.stop_flag, **(opts or {}))
            with self.lock:
                self.ds = ds
                if ds is None:
                    self.error = f"no recording found in {src}"
        except check_timestamps.readers.NoDataError as e:  # a plain message, no traceback
            with self.lock:
                self.error = str(e)
        except Exception as e:  # shown on the page, not lost in a thread
            traceback.print_exc()
            with self.lock:
                self.error = f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                self.running = False

    def _open(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                ds = from_json(f.read())
            with self.lock:
                self.results, self.ds = list(ds.results), ds
                self.out = os.path.dirname(os.path.abspath(path))
        except Exception as e:
            with self.lock:
                self.error = f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                self.running = False

    def detail(self, i):
        with self.lock:
            return detail(self.results[i]) if 0 <= i < len(self.results) else None


def make_handler(session, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False)
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self, q):
            host = (self.headers.get("Host") or "").split(":")[0]
            got = self.headers.get("X-Token") or q.get("t", [""])[0]
            return host in ("127.0.0.1", "localhost") and secrets.compare_digest(got, token)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._allowed(q):
                return self._send(403, {"error": "forbidden"})
            if u.path == "/":
                return self._send(200, PAGE.replace("__TOKEN__", token)
                                  .replace("__VERSION__", __version__)
                                  .replace("__OUT__", json.dumps(session.out)),
                                  "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._send(200, session.state(int(q.get("since", ["0"])[0])))
            if u.path == "/api/detail":
                d = session.detail(int(q.get("i", ["-1"])[0]))
                return self._send(200 if d else 404, d or {"error": "no such recording"})
            if u.path.startswith("/files/"):
                name = u.path[len("/files/"):]
                path = os.path.join(session.out, name)
                if name not in FILES or not os.path.isfile(path):
                    return self._send(404, {"error": "no such file"})
                with open(path, "rb") as f:
                    data = f.read()
                ext = name.rsplit(".", 1)[1]
                ctype = "application/pdf" if ext == "pdf" else \
                    {"html": "text/html", "json": "application/json",
                     "csv": "text/csv"}[ext] + "; charset=utf-8"
                extra = {} if name.endswith(".html") else \
                    {"Content-Disposition": f'attachment; filename="{name}"'}
                return self._send(200, data, ctype, extra)
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            if not self._allowed(parse_qs(u.query)):
                return self._send(403, {"error": "forbidden"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad request"})
            if u.path == "/api/check":
                src = str(body.get("src", "")).strip()
                if not src:
                    return self._send(400, {"error": "enter a folder or a recording"})
                try:
                    mx = int(body.get("max_episodes") or 0)
                except ValueError:
                    return self._send(400, {"error": "max recordings must be a number"})
                err = session.start(src, str(body.get("out", "")).strip(), mx,
                                    str(body.get("nominal_fps") or ""),
                                    str(body.get("declare") or ""))
                return self._send(409 if err else 200, {"error": err})
            if u.path == "/api/stop":
                session.stop_flag = True
                return self._send(200, {"error": ""})
            return self._send(404, {"error": "not found"})

    return Handler


def serve(out, port=0):
    """Start the server in a thread; returns (server, url)."""
    session = Session(out)
    token = secrets.token_urlsafe(16)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session, token))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/?t={token}"


class Api:
    """Exposed to the page in the desktop window: native file and folder pickers."""

    def __init__(self):
        self._window = None  # private: pywebview walks public js_api attributes

    def browse(self, kind):
        import webview
        dialog = {"folder": webview.FOLDER_DIALOG, "file": webview.OPEN_DIALOG}[kind]
        got = self._window.create_file_dialog(dialog)
        return got[0] if got else ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--web", action="store_true",
                    help="no desktop window: serve the page and open it in the browser")
    ap.add_argument("--port", type=int, default=0, help="local port (default: any free one)")
    ap.add_argument("--out", default=os.path.join(os.environ["PHYAI_DATA"], "dataset_quality", "ts_check")
                    if os.environ.get("PHYAI_DATA") else os.path.abspath("ts_check"),
                    help="output folder (default ./ts_check, or $PHYAI_DATA/dataset_quality/ts_check)")
    ap.add_argument("--no-browser", action="store_true", help="with --web: only print the URL")
    args = ap.parse_args(argv)

    webview = None
    if not args.web:
        try:
            import webview
        except ImportError:
            print("pywebview is not installed (pip install wumai-phyai[gui]); "
                  "opening the page in the browser instead", file=sys.stderr)
    srv, url = serve(os.path.abspath(args.out), args.port)
    if webview:
        api = Api()
        api._window = webview.create_window("PhyAI data quality — 苏州物脉智通科技", url, js_api=api,
                                           width=1200, height=800)
        webview.start()
        srv.shutdown()
        return 0
    print(f"PhyAI data quality: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    srv.shutdown()
    return 0


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PhyAI data quality — 苏州物脉智通科技</title><style>
:root{--bg:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;
--crit:#dc3c3d;--warn:#b07d00;--good:#0aac23;--accent:#2f6fde}
@media (prefers-color-scheme:dark){:root{--bg:#0b0b0b;--surface:#191919;--ink:#efefef;
--ink2:#9c9c9c;--grid:#303030;--crit:#eb6263;--warn:#fbb315;--accent:#6b9cf0}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,"Segoe UI",sans-serif}
main{max-width:1200px;margin:0 auto;padding:24px}
h1{font-size:20px;margin:0 0 16px}h2{font-size:16px;margin:24px 0 8px}
.form{display:grid;grid-template-columns:130px 1fr auto;gap:8px;align-items:center;
background:var(--surface);border:1px solid var(--grid);padding:14px;border-radius:6px}
label{color:var(--ink2)}input{font:inherit;padding:6px 8px;border:1px solid var(--grid);
border-radius:4px;background:var(--bg);color:var(--ink);width:100%}
button{font:inherit;padding:6px 14px;border-radius:4px;border:1px solid var(--grid);
background:var(--surface);color:var(--ink);cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button:disabled{opacity:.5;cursor:default}
.bar{display:flex;gap:8px;align-items:center;margin:12px 0;flex-wrap:wrap}
.muted{color:var(--ink2);font-size:13px}.err{color:var(--crit)}
table{border-collapse:collapse;width:100%;background:var(--surface)}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:500;font-size:13px}
tr.rec{cursor:pointer}tr.rec:hover{background:var(--bg)}
td.det{background:var(--bg);padding:8px 18px}
.v{font-weight:600;white-space:nowrap}.v-fail{color:var(--crit)}.v-review{color:var(--warn)}
.v-pass{color:var(--good)}.v-info{color:var(--ink2)}
a{color:var(--accent)}
</style></head><body><main>
<h1>PhyAI data quality <span class="muted">version __VERSION__</span></h1>
<div class="form">
<label for="src">Input</label><input id="src" placeholder="local folder, recording (.mcap / .db3), or ts_result.json">
<span><button id="bf" class="pick" hidden>Folder…</button> <button id="bfile" class="pick" hidden>File…</button></span>
<label for="out">Output folder</label><input id="out"><span><button id="bo" class="pick" hidden>Folder…</button></span>
<label for="max">Max recordings</label><input id="max" type="number" min="0" value="0" style="width:120px"><span class="muted">0 = all</span>
<label for="nominal">Frame rates</label><input id="nominal" placeholder="optional yaml: declared frame rates (--nominal-fps)"><span><button id="bn" class="pick" hidden>File…</button></span>
<label for="declare">Declarations</label><input id="declare" placeholder="optional yaml: frame rates, resolution, intrinsics, frame ids, units, scene (--declare)"><span><button id="bd" class="pick" hidden>File…</button></span>
</div>
<div class="bar"><button id="go" class="primary">Check</button><button id="stop" disabled>Stop</button>
<span id="status" class="muted"></span></div>
<div id="files" class="bar"></div>
<table id="tbl"><thead><tr><th>Result</th><th>Recording</th><th>Worst finding</th>
<th>Stream</th><th>First at</th><th>Reason</th></tr></thead><tbody></tbody></table>
<div id="dataset"></div>
<p class="muted">PASS / FAIL follow our reading of YD/T 6771 (draft) and, for T5 frame loss,
SJ/T 12250 (draft) 5.2.3 e). REVIEW means the check could not be assessed or a person should
look; it is not a failure. This is not a certification. Click a row for every finding.</p>
</main><script>
const T="__TOKEN__", H={"X-Token":T,"Content-Type":"application/json"};
const $=id=>document.getElementById(id);
$("out").value=__OUT__;
let since=0, timer=null, open=new Set();
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const v=(verdict,label)=>`<span class="v v-${esc(verdict)}">${esc(label)}</span>`;
async function api(path,body){const r=await fetch(path,body?{method:"POST",headers:H,body:JSON.stringify(body)}:{headers:H});
 return [r.status,await r.json()];}
function row(i,r){const tr=document.createElement("tr");tr.className="rec";tr.dataset.i=i;
 tr.innerHTML=`<td>${v(r.verdict,r.label)}</td><td>${esc(r.name)}</td><td>${esc(r.check)}</td><td>${esc(r.target)}</td><td>${esc(r.when)}</td><td>${esc([r.reason,r.hint?"check: "+r.hint:""].filter(x=>x).join("; "))}</td>`;
 tr.onclick=()=>toggle(i,tr);return tr;}
function ftable(fs,withWhen=true){if(!fs.length)return "<p>All checks pass.</p>";
 return `<table><tr><th>Check</th><th>Target</th><th>Result</th>${withWhen?"<th>First at</th>":""}<th>Count</th><th>Reason</th></tr>`+
 fs.map(f=>`<tr><td>${esc(f.check)}</td><td>${esc(f.target)}</td><td>${v(f.verdict,f.label)}</td>${withWhen?`<td>${esc(f.when)}</td>`:""}<td>${esc(f.count)}</td><td>${esc([f.reason,f.note,f.hint?"check: "+f.hint:""].filter(x=>x).join("; "))}</td></tr>`).join("")+"</table>";}
async function toggle(i,tr){const nx=tr.nextElementSibling;
 if(open.has(i)){open.delete(i);if(nx&&nx.classList.contains("detrow"))nx.remove();return;}
 const [c,d]=await api("/api/detail?i="+i);if(c!==200)return;open.add(i);
 const dr=document.createElement("tr");dr.className="detrow";
 let h=`<p class="muted">${d.streams} streams, ${d.pairs} pairs</p>`+ftable(d.findings);
 if(d.skipped.length)h+=`<p class="muted">Topics not read:</p><ul class="muted">${d.skipped.map(s=>`<li>${esc(s.topic)}: ${esc(s.reason)}</li>`).join("")}</ul>`;
 dr.innerHTML=`<td colspan="6" class="det">${h}</td>`;tr.after(dr);}
async function poll(){const [c,s]=await api("/api/state?since="+since);if(c!==200)return;
 const tb=document.querySelector("#tbl tbody");s.rows.forEach((r,k)=>tb.appendChild(row(since+k,r)));since=s.total;
 const fail=document.querySelectorAll("#tbl .v-fail").length,rev=document.querySelectorAll("#tbl .v-review").length;
 $("status").innerHTML=s.error?`<span class="err">${esc(s.error)}</span>`:
  `${s.running?"checking… ":""}${s.total} recordings, ${fail} FAIL, ${rev} REVIEW`;
 $("files").innerHTML=s.files.map(n=>`<a href="/files/${n}?t=${T}" target="_blank">${n}</a>`).join(" ");
 $("dataset").innerHTML=s.dataset?"<h2>Whole dataset</h2>"+ftable(s.dataset,false):"";
 $("go").disabled=s.running;$("stop").disabled=!s.running;
 if(!s.running){clearInterval(timer);timer=null;}}
$("go").onclick=async()=>{const [c,r]=await api("/api/check",{src:$("src").value,out:$("out").value,max_episodes:$("max").value,nominal_fps:$("nominal").value,declare:$("declare").value});
 if(c!==200){$("status").innerHTML=`<span class="err">${esc(r.error)}</span>`;return;}
 since=0;open.clear();document.querySelector("#tbl tbody").innerHTML="";$("dataset").innerHTML="";$("files").innerHTML="";
 if(!timer)timer=setInterval(poll,500);poll();};
$("stop").onclick=()=>api("/api/stop",{});
poll().then(()=>{if($("stop").disabled===false&&!timer)timer=setInterval(poll,500);});
$("src").addEventListener("keydown",e=>{if(e.key==="Enter")$("go").click();});
window.addEventListener("pywebviewready",()=>{document.querySelectorAll(".pick").forEach(b=>b.hidden=false);
 const pick=(kind,id)=>async()=>{const p=await window.pywebview.api.browse(kind);if(p)$(id).value=p;};
 $("bf").onclick=pick("folder","src");$("bfile").onclick=pick("file","src");$("bo").onclick=pick("folder","out");
 $("bn").onclick=pick("file","nominal");$("bd").onclick=pick("file","declare");});
</script></body></html>
"""


if __name__ == "__main__":
    sys.exit(main())
