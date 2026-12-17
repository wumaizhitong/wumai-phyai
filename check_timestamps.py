"""Check the recorded timestamps of a dataset against YD/T 6771 (checks in ts_check.py).

  wumai-phyai check <file.mcap | dir of .mcap | ROS 2 bag (.db3 file or folder) |
                  LeRobot dir or Hub id | AgiBot dir>
                  [--out DIR] [--max-episodes N] [--reference STREAM]
                  [--declare FILE.yaml] [--nominal-fps FILE.yaml]

One episode per .mcap file or ROS 2 bag folder. Writes ts_streams.csv, ts_pairs.csv,
ts_summary.csv, ts_dataset.csv to --out (default ./ts_check, or
$PHYAI_DATA/dataset_quality/ts_check) and prints a table. What each format allows:
README, "What it checks". Exit code 1 when a check failed ("review" and "info" are not
failures).
"""

import argparse
import csv
import fnmatch
import os
import re
import sys
from datetime import datetime, timezone

try:  # installed as the wumai_phyai package, or run from this folder
    from . import __version__, readers, ts_check, ts_report
    from .result import DatasetResult, to_json
except ImportError:
    import readers
    import ts_check
    import ts_report
    from result import DatasetResult, to_json
    __version__ = "dev"
Stream = ts_check.Stream

CHECKS = ("T0", "T1", "T2", "T3", "T4", "T5", "V1", "V2", "F1", "Q1")
SUMMARY_ORDER = ("T2", "T1", "T0", "T4", "T5", "V1", "V2", "F1", "Q1", "T3")
VERDICT_WORDS = ("pass", "fail", "review", "info")
SKIPPED_HINT = ("this topic's messages were not decoded: check whether it matters for "
                "training; if so, report its message type")


def load_nominal_fps(path):
    """Declared frame rates from a yaml file (V2): [(name or fnmatch pattern, fps)] in file order; ValueError on a bad file."""
    import yaml  # PyYAML (MIT); only needed with --nominal-fps
    with open(path, encoding="utf-8") as f:
        try:
            doc = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"{path}: not valid yaml: {e}") from None
    if isinstance(doc, dict) and "nominal_fps" in doc:
        doc = doc["nominal_fps"]
    if not isinstance(doc, dict) or not doc:
        raise ValueError(f"{path}: expected a mapping of stream name to fps")
    table = []
    for k, v in doc.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise ValueError(f"{path}: {k}: fps must be a positive number, got {v!r}")
        table.append((str(k), float(v)))
    return table


DECLARE_SECTIONS = ("nominal_fps", "resolution", "intrinsics", "frame_id", "units", "scene")


def load_declare(path):
    """User declarations from a yaml file (V2, M1, M4; format: README): {section: [(key, value)], scene: {..}}; ValueError on a bad file."""
    import yaml  # PyYAML (MIT); only needed with --declare / --nominal-fps
    with open(path, encoding="utf-8") as f:
        try:
            doc = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"{path}: not valid yaml: {e}") from None
    if not isinstance(doc, dict) or not doc:
        raise ValueError(f"{path}: expected a mapping with sections {', '.join(DECLARE_SECTIONS)}")
    bad = [k for k in doc if k not in DECLARE_SECTIONS]
    if bad:
        raise ValueError(f"{path}: unknown section {bad[0]!r}; sections: {', '.join(DECLARE_SECTIONS)}")
    out = {}
    for sec, body in doc.items():
        if body is None:
            continue
        if not isinstance(body, dict):
            raise ValueError(f"{path}: {sec}: expected a mapping")
        if sec == "scene":
            out[sec] = {str(k): v for k, v in body.items()}
            continue
        items = []
        for k, v in body.items():
            if sec == "nominal_fps" and (isinstance(v, bool) or not isinstance(v, (int, float))
                                         or not v > 0):
                raise ValueError(f"{path}: nominal_fps: {k}: fps must be a positive number, got {v!r}")
            if sec == "resolution":
                v = _parse_resolution(v)
                if v is None:
                    raise ValueError(f"{path}: resolution: {k}: expected WIDTHxHEIGHT such as "
                                     f"640x480, got {body[k]!r}")
                items.append((str(k), v))
                continue
            if sec == "intrinsics" and not isinstance(v, bool):
                raise ValueError(f"{path}: intrinsics: {k}: expected true or false, got {v!r}")
            if sec in ("frame_id", "units") and (v is None or isinstance(v, (dict, list))
                                                 or not str(v).strip()):
                raise ValueError(f"{path}: {sec}: {k}: expected a name, got {v!r}")
            items.append((str(k), float(v) if sec == "nominal_fps" else
                          v if sec == "intrinsics" else str(v)))
        out[sec] = items
    return out


def _parse_resolution(v):
    """"640x480" or [640, 480] -> (640, 480); None when not two positive integers."""
    if isinstance(v, str):
        v = re.split(r"\s*[xX×]\s*", v.strip())
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        return None
    try:
        w, h = (int(str(x).strip()) for x in v)
    except ValueError:
        return None
    if any(isinstance(x, bool) or isinstance(x, float) for x in v) or w <= 0 or h <= 0:
        return None
    return w, h


def _match(table, name):
    """Value for a stream name: an exact key wins, then the first matching pattern."""
    v = next((v for p, v in table if p == name), None)
    return v if v is not None else next((v for p, v in table if fnmatch.fnmatchcase(name, p)), None)


def apply_declare(rec, decl):
    """Fill what rec leaves empty from load_declare(); never overrides the data. The
    items filled go to rec.meta["from_yaml"] as "section:item". Returns that list."""
    filled = [f"nominal_fps:{n}" for n in apply_nominal_fps(rec, decl.get("nominal_fps"))]
    for s in rec.streams:
        if s.kind == "camera" and not (s.width or s.height):
            wh = _match(decl.get("resolution") or [], s.name)
            if wh is not None:
                s.width, s.height = wh
                s.size_source = "user yaml"
                filled.append(f"resolution:{s.name}")
        if s.kind == "camera" and s.intrinsics is not True:
            if _match(decl.get("intrinsics") or [], s.name) is True:
                s.intrinsics = True
                filled.append(f"intrinsics:{s.name}")
        fr = _match(decl.get("frame_id") or [], s.name)
        if fr is not None:
            groups = s.frames or {"": ""}
            new = {g: (v if str(v or "").strip() else fr) for g, v in groups.items()}
            if new != s.frames:
                s.frames = new
                filled.append(f"frame_id:{s.name}")
        units = decl.get("units") or []
        if units and s.kind != "camera":
            groups = dict(s.units) or {"": ""}
            changed = False
            for g, u in groups.items():
                if str(u or "").strip():
                    continue
                v = next((v for p, v in units if g and p == f"{s.name}:{g}"), None)
                v = v if v is not None else _match(units, s.name)
                if v is not None:
                    groups[g] = v
                    changed = True
            if changed:
                s.units = groups
                filled.append(f"units:{s.name}")
    scene = decl.get("scene")
    if scene:
        have = rec.meta.get("scene") if isinstance(rec.meta.get("scene"), dict) else {}
        have = dict(have)
        for k, v in scene.items():
            if not str(have.get(k) or "").strip() and str(v or "").strip():
                have[k] = v
                filled.append(f"scene:{k}")
        rec.meta["scene"] = have
    if filled:
        rec.meta["from_yaml"] = list(rec.meta.get("from_yaml") or []) + filled
    return filled


def apply_nominal_fps(rec, table):
    """Fill missing Stream.nominal_fps from the yaml table (exact name before pattern, first pattern wins); returns the names filled."""
    filled = []
    for s in rec.streams:
        if s.nominal_fps or not table:
            continue
        fps = next((f for p, f in table if p == s.name), None)
        if fps is None:
            fps = next((f for p, f in table if fnmatch.fnmatchcase(s.name, p)), None)
        if fps is not None:
            s.nominal_fps = fps
            filled.append(s.name)
    return filled


def flat(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[f"{k}"] = v["verdict"]
            if v.get("reason") and v["verdict"] != "pass":
                out[f"{k}_reason"] = v["reason"]
            if v.get("note"):
                out[f"{k}_note"] = v["note"]
            if v.get("hint"):
                out[f"{k}_hint"] = v["hint"]
        elif isinstance(v, list):
            out[k] = "; ".join(map(str, v))
        elif isinstance(v, float):
            out[k] = round(v, 4)
        else:
            out[k] = v
    return out


def _cell(f):
    return {"verdict": f.verdict, "reason": f.reason, "note": f.note, "hint": f.hint}


def stream_rows(res):
    """ts_streams.csv rows of one RecordingResult, then its skipped topics."""
    out = []
    for st in res.streams:
        fs = {f.check: _cell(f) for f in res.of(scope="stream", target=st["stream"])}
        r = {}
        for k, v in st.items():
            r[k] = v
            if k == "size_source" and "T1" in fs:
                r["T1"] = fs["T1"]
            elif k == "bursty" and "T0" in fs:
                r["T0"] = fs["T0"]
        r.update({k: fs[k] for k in ts_check.STREAM_CHECKS if k in fs and k not in r})
        out.append({"episode": res.name, **flat(r)})
    for topic, why in res.skipped.items():
        out.append({"episode": res.name, "stream": topic, "T1": "review", "T1_reason": why,
                    "T1_hint": SKIPPED_HINT})
    return out


def pair_rows(res):
    out = []
    for p in res.pairs:
        f = res.of("T3", "pair", f"{p['a']}|{p['b']}")[0]
        out.append({"episode": res.name, **flat({**p, "T3": _cell(f)})})
    return out


def summary_row(res):
    r = {k: _cell(res.worst(k)) for k in SUMMARY_ORDER}
    # event streams are left out of T3 / T5 by design: name them, do not hide them
    r["event_streams"] = [s["stream"] for s in res.streams if s.get("event")]
    return {"episode": res.name, "streams": len(res.streams), "skipped": len(res.skipped),
            **flat(r)}


def write_csv(path, rows, keys=()):
    keys = list(keys)
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_check(src, out, max_episodes=0, reference=None, footer=ts_report.FOOTER,
              on_recording=None, stop=None, video=True, nominal=None, declare=None, pdf=False):
    """Check every episode of src, write the result files to out; returns the DatasetResult or None when no episode was found."""
    decl = load_declare(declare) if declare else {}
    if nominal:  # --nominal-fps adds to the declare file's nominal_fps (that comes first)
        decl["nominal_fps"] = list(decl.get("nominal_fps") or []) + load_nominal_fps(nominal)
    ds = DatasetResult(tool_version=__version__,
                       created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       params={"max_episodes": max_episodes, "reference": reference, "video": video,
                               "offset_limit_ms": ts_check.OFFSET_LIMIT_MS,
                               "min_fps": ts_check.MIN_FPS,
                               "max_loss_rate": ts_check.MAX_LOSS_RATE})
    if nominal:
        ds.params["nominal_fps_file"] = os.path.basename(nominal)
    if declare:
        ds.params["declare_file"] = os.path.basename(declare)
    summaries = []
    stopped = False
    for rec in readers.episodes(src, max_episodes=max_episodes, video=video):
        if decl:
            apply_declare(rec, decl)
        res = ts_check.check_recording(rec, {"reference": reference})
        ds.results.append(res)
        summaries.append(ts_check.summarize(rec))
        if on_recording:
            on_recording(res)
        if stop and stop():
            stopped = True
            break
    # F1 is a dataset-level verdict; the files carry it, the GUI callback showed per-recording
    ts_check.f1_dataset(ds.results, summaries)
    ds.findings = (ts_check.check_dataset(summaries) + ts_check.check_units(summaries)
                   + ts_check.check_metadata(summaries))
    if ds.results and not stopped:
        try:
            facts = readers.dataset_facts(src, max_episodes=max_episodes)
            ds.findings += ts_check.check_consistency(facts, summaries)
        except Exception as e:  # M6 must not lose the per-episode results
            ds.findings.append(ts_check._finding("M6", "dataset", "", ts_check._rv(
                f"data files not read: {type(e).__name__}: {e}"[:200],
                "check that the data files can be read; the per-episode results above "
                "are still valid")))

    if not ds.results:
        return None
    s_rows = [r for res in ds.results for r in stream_rows(res)]
    p_rows = [r for res in ds.results for r in pair_rows(res)]
    sum_rows = [summary_row(res) for res in ds.results]
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, "ts_streams.csv"), s_rows)
    # always written, so a stale file from an earlier run is not left behind
    write_csv(os.path.join(out, "ts_pairs.csv"), p_rows,
              keys=() if p_rows else ("episode", "a", "b", "T3", "T3_reason"))
    write_csv(os.path.join(out, "ts_summary.csv"), sum_rows)
    write_csv(os.path.join(out, "ts_dataset.csv"),
              [{"check": f.check, "target": f.target, "verdict": f.verdict, "reason": f.reason,
                "hint": f.hint, "note": f.note, "count": f.count} for f in ds.findings])
    with open(os.path.join(out, "ts_result.json"), "w", encoding="utf-8") as f:
        f.write(to_json(ds) + "\n")
    ts_report.write_report(ds, os.path.join(out, "ts_report.html"), footer=footer, pdf=pdf)
    return ds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("--out", default=os.path.join(os.environ["PHYAI_DATA"], "dataset_quality", "ts_check")
                    if os.environ.get("PHYAI_DATA") else "ts_check",
                    help="output folder (default ./ts_check, or $PHYAI_DATA/dataset_quality/ts_check)")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--no-video", action="store_true",
                    help="LeRobot: do not read the videos (no camera checks, no video download)")
    ap.add_argument("--reference", default=None,
                    help="T3 reference stream name (default: the first joint stream)")
    ap.add_argument("--nominal-fps", default=None, metavar="FILE.yaml",
                    help="V2 declared frame rates: yaml mapping of stream name or pattern "
                         "to fps, for streams the data declares none (MCAP, ROS 2 bags)")
    ap.add_argument("--declare", default=None, metavar="FILE.yaml",
                    help="declarations the data lacks (sections nominal_fps, resolution, "
                         "intrinsics, frame_id, units, scene); fills only what the data leaves empty")
    ap.add_argument("--footer", default=ts_report.FOOTER,
                    help='footer of ts_report.html; "" for none')
    ap.add_argument("--no-pdf", action="store_true",
                    help="do not print ts_report.pdf (it needs a Chrome or Edge on the computer)")
    args = ap.parse_args(argv)

    if args.nominal_fps:
        try:
            load_nominal_fps(args.nominal_fps)
        except (ValueError, OSError) as e:
            print(f"--nominal-fps: {e}", file=sys.stderr)
            return 2
    if args.declare:
        try:
            load_declare(args.declare)
        except (ValueError, OSError) as e:
            print(f"--declare: {e}", file=sys.stderr)
            return 2
    try:
        ds = run_check(args.src, args.out, max_episodes=args.max_episodes,
                       reference=args.reference, footer=args.footer, video=not args.no_video,
                       nominal=args.nominal_fps, declare=args.declare, pdf=not args.no_pdf)
    except readers.NoDataError as e:
        print(e, file=sys.stderr)
        return 2
    if ds is None:
        print(f"no episode found in {args.src}", file=sys.stderr)
        return 2
    sum_rows = [summary_row(res) for res in ds.results]
    w = max(len(r["episode"]) for r in sum_rows)
    print(f"{'episode':<{w}}  " + "  ".join(f"{c:<6}" for c in CHECKS))
    for r in sum_rows:
        print(f"{r['episode']:<{w}}  " + "  ".join(f"{r.get(c, ''):<6}" for c in CHECKS))
    tot = {c: {v: sum(1 for r in sum_rows if r.get(c) == v) for v in VERDICT_WORDS}
           for c in CHECKS}
    for c, t in tot.items():
        print(f"{c}: " + " / ".join(f"{t[v]} {v}" for v in VERDICT_WORDS if t[v]))
    for c in ts_check.DATASET_CHECKS:
        fs = [f for f in ds.findings if f.check == c]
        t = {v: sum(1 for f in fs if f.verdict == v) for v in VERDICT_WORDS}
        bad = next((f for f in fs if f.verdict == "fail"), None)
        print(f"{c} (dataset): " + " / ".join(f"{t[v]} {v}" for v in VERDICT_WORDS if t[v])
              + (f"; {' '.join(x for x in (bad.target, bad.reason) if x)}" if bad else ""))
    print(f"report: {args.out}/ts_report.html; details: ts_result.json, ts_streams.csv, "
          "ts_pairs.csv, ts_summary.csv, ts_dataset.csv")
    return 1 if ds.has_fail() else 0


if __name__ == "__main__":
    sys.exit(main())
