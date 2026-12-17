"""Timestamp checks after YD/T 6771, format-independent.

Uses only the stored timestamps and sequence numbers (integer ns), not picture
content. Per recording: T0-T5, V1, V2, F1, Q1. Per dataset (on summarize() output):
C1, M1-M4, U1 and F1 "not recorded". Rules and limits: README, "What it checks".
Verdicts: pass, fail, review (person checks, with reason), info (no verdict).
"""

import numpy as np

try:  # installed as the wumai_phyai package, or run from this folder
    from .recording import Stream  # noqa: F401
    from .result import Finding, RecordingResult
except ImportError:
    from recording import Stream  # noqa: F401
    from result import Finding, RecordingResult

OFFSET_LIMIT_MS = 20.0
MIN_FPS = 30.0
MIN_SHORT_SIDE = 480
MAX_LOSS_RATE = 0.001        # T5: SJ/T 12250 5.2.3 e) (approval draft), per stream per episode (our reading)
GAP_S = 1.0                  # a gap longer than this is reported in T5, left out of T3
MAX_REF_PERIOD_MS = 40.0     # T3 review: nearest-neighbour error alone may reach 20 ms
GAP_FACTOR = 1.5
PAUSE_PERIODS = 10           # T5, kind "other": a gap this long is a pause, not loss
SYNTH_TOL_NS = 1000          # 1 us: a real clock read jitters far more than this
BURST_GAP_NS = 1_000_000     # two camera frames < 1 ms apart: stamped on write, not capture
BURST_SHARE = 0.10
EPOCH_MIN_NS = int(1e18)     # after 2001-09: a wall-clock (UNIX) stamp
PERIODIC_MIN = 0.5           # share of intervals within 25 % of the median for a periodic stream
FPS_TOL = 0.02               # effective rate within 2 % of MIN_FPS still passes (29.4 fps)
MULT_TOL = 0.1               # interval within 0.1 base periods of an integer multiple
MIN_EVENT_CHECK = 10         # fewer intervals than this: cannot tell periodic, treat as event
MAX_MEDIAN_MULT = 3          # multiple-of-base periodic only if the median interval is <= 3 periods (<= ~67 % loss)
GRID_TOL = 0.25              # interval within 0.25 base periods of an integer multiple (C920 stamps jitter 4 ms)
GRID_SHARE = 0.9             # share of intervals on the integer-multiple grid of the base period
GRID_MIN_ONES = 3            # a base period below the median needs this many one-period intervals
MIN_PAIRS = 30               # T3 needs at least this many pairs
MAX_IN_GAP = 0.5             # T3 review when more samples than this sit in reference gaps
NEG_LAT_MS = -1.0            # P5 of recv - stamp below this: stamped after receipt
MAX_MISSING_FIELD = 0.05     # F1: share of empty / NaN values per field per stream
TICK_MS = 4                  # kernel tick of HZ=250 (Jetson uvcvideo software stamps)
TICK_TOL_NS = 250_000        # interval within 0.25 ms of a tick multiple (random: 12.5 %)
TICK_SHARE = 0.9             # share of intervals on the tick grid
TICK_MIN_VALUE_SHARE = 0.05  # a tick multiple counts as a value when this share of intervals has it
MIN_TICK_INTERVALS = 30
JITTER_SHORT_MAX = 0.02      # kind "other": share of intervals < median/4 above this -> irregular
STANDARD_FPS = (1, 2, 5, 10, 12, 15, 20, 24, 25, 30, 48, 50, 60, 90,
                100, 120, 200, 240, 250, 300, 400, 500, 1000)
EST_FPS_TOL = 0.03           # no declared rate: measured within 3 % of a standard rate -> that rate
CLOCK_GAP_MIN_S = 60.0       # stamp ranges further apart than this: separate clocks




def _v(ok, reason="", **kw):
    return {"verdict": "pass" if ok else "fail", "reason": "" if ok else reason, **kw}


def _rv(reason, hint, **kw):
    """Review: not assessable or to be checked by a person. `hint` says what to check."""
    return {"verdict": "review", "reason": reason, "hint": hint, **kw}


ONE_REC_HINT = "check two or more recordings of the same rig together"


def _info(reason="", **kw):
    return {"verdict": "info", "reason": reason, **kw}


def base_period_ns(d):
    """Frame period from intervals d: median or median / n on the integer-multiple grid, else median."""
    p = float(np.median(d))
    for n in range(1, MAX_MEDIAN_MULT + 1):
        r = d / (p / n)
        k = np.round(r)
        ok = (k >= 1) & (np.abs(r - k) < GRID_TOL)
        if np.mean(ok) < GRID_SHARE:
            continue
        if n > 1 and np.sum(ok & (k == 1)) < GRID_MIN_ONES:
            continue
        return float(np.sum(d[ok]) / np.sum(k[ok]))
    return p


def nominal_period_ns(s):
    if s.nominal_fps:
        return 1e9 / s.nominal_fps
    d = np.diff(np.sort(s.stamps_ns.astype(np.int64)))
    d = d[d > 0]
    if not len(d):
        return None
    if len(d) < MIN_EVENT_CHECK:
        return float(np.median(d))
    return base_period_ns(d.astype(np.float64))


def has_stamps(s):
    """Every message has a non-zero stamp; a first 0 is allowed on a relative clock."""
    t = s.stamps_ns
    if t is None or len(t) < 2:
        return False
    zeros = len(t) - np.count_nonzero(t)
    if zeros == 0:
        return True
    if zeros != 1 or t[0] != 0 or len(t) < 3:
        return False
    rest = np.diff(t[1:].astype(np.int64))
    rest = rest[rest > 0]
    if not len(rest):
        return False
    # P95, not the median: a bursty writer's median is far below its real period
    return bool(0 < t[1] < EPOCH_MIN_NS and t[1] <= GAP_FACTOR * np.percentile(rest, 95))


def is_event_stream(s):
    """Kind "other" stream whose intervals follow no period (events, annotations)."""
    if s.kind != "other":
        return False
    d = np.diff(np.sort(s.stamps_ns.astype(np.int64)))
    d = d[d > 0]
    if len(d) < MIN_EVENT_CHECK:
        return True
    p = np.median(d)
    if np.mean(d < 0.25 * p) > JITTER_SHORT_MAX:
        # stamped on receipt: median below the real period gives false drops
        return True
    if np.mean(np.abs(d - p) < 0.25 * p) >= PERIODIC_MIN:
        return False
    base = np.percentile(d, 25)
    r = d / base
    k = np.round(r)
    if np.median(k) > MAX_MEDIAN_MULT:
        # mostly many periods apart (annotations): not a lossy periodic stream
        return True
    return bool(np.mean((k >= 1) & (np.abs(r - k) < MULT_TOL)) < PERIODIC_MIN)


def clock_kind(s):
    return "wall" if np.median(s.stamps_ns) >= EPOCH_MIN_NS else "monotonic"


def split_clocks(spans):
    """spans {stream: (kind, lo, hi)} -> ({stream: clock label}, {label: lo_ns})."""
    longest = max([hi - lo for _, lo, hi in spans.values()] or [0])
    gap = max(CLOCK_GAP_MIN_S * 1e9, longest)
    labels, starts = {}, {}
    for kind in sorted({k for k, _, _ in spans.values()}):
        groups = []                 # [lo, hi, names]
        for name, (_, lo, hi) in sorted(((n, v) for n, v in spans.items() if v[0] == kind),
                                        key=lambda x: x[1][1]):
            if groups and lo - groups[-1][1] <= gap:
                groups[-1][1] = max(groups[-1][1], hi)
                groups[-1][2].append(name)
            else:
                groups.append([lo, hi, [name]])
        for i, (lo, _, names) in enumerate(groups):
            label = kind if len(groups) == 1 else f"{kind}-{i + 1}"
            starts[label] = lo
            for n in names:
                labels[n] = label
    return labels, starts


def is_synthetic(s):
    """All stamps on a k * period grid from the first one (to SYNTH_TOL_NS)."""
    t = s.stamps_ns.astype(np.int64)
    if len(t) < 3:
        return False
    period = nominal_period_ns(s)
    if not period:
        return False
    tol = SYNTH_TOL_NS
    if s.stamp_source == "synthetic":
        # float32 seconds columns: allow one float32 ulp at the end
        tol = max(tol, float(np.max(np.abs(t))) * 2.0 ** -23)
    rel = (t - t[0]).astype(np.float64)
    k = np.round(rel / period)
    if np.max(np.abs(rel - k * period)) <= tol:
        return True
    # nominal_fps may be a little off: refit the period from the endpoints
    if k[-1] > 0:
        p2 = rel[-1] / k[-1]
        return bool(np.max(np.abs(rel - k * p2)) <= tol)
    return False


def software_tick_ms(s):
    """TICK_MS when camera intervals sit on the kernel-tick grid, else None."""
    if s.kind != "camera" or len(s.stamps_ns) < MIN_TICK_INTERVALS + 1:
        return None
    d = np.diff(np.sort(s.stamps_ns.astype(np.int64)))
    d = d[d > 0].astype(np.float64)
    if len(d) < MIN_TICK_INTERVALS:
        return None
    tick = TICK_MS * 1e6
    k = np.round(d / tick)
    on = (k >= 1) & (np.abs(d - k * tick) <= TICK_TOL_NS)
    if np.mean(on) < TICK_SHARE:
        return None
    vals, cnt = np.unique(k[on], return_counts=True)
    if np.sum(cnt >= TICK_MIN_VALUE_SHARE * len(d)) < 2:
        return None
    return TICK_MS


def is_bursty(s):
    """Share of sub-BURST_GAP_NS intervals of a bursty camera, else 0.0."""
    if s.kind != "camera" or len(s.stamps_ns) < 3:
        return 0.0
    d = np.diff(np.sort(s.stamps_ns.astype(np.int64)))
    d = d[d > 0]
    if not len(d):
        return 0.0
    share = float(np.mean(d < BURST_GAP_NS))
    return share if share > BURST_SHARE else 0.0


def usable_seq(s):
    q = s.seq
    if q is None or len(q) != len(s.stamps_ns) or len(q) < 2:
        return False
    q = np.asarray(q, dtype=np.int64)
    if np.all(q == q[0]):
        return False                   # recorder left it at 0
    return np.mean(np.diff(q) > 0) > 0.99


def estimate_fps(mea):
    """The standard rate (STANDARD_FPS) nearest to a measured rate, if within
    EST_FPS_TOL of it; else None (the measured rate is used as it is)."""
    if not mea or not np.isfinite(mea):
        return None
    best = min(STANDARD_FPS, key=lambda f: abs(mea - f) / f)
    return float(best) if abs(mea - best) / best <= EST_FPS_TOL else None


def loss_stats(s, period=None):
    t = np.sort(s.stamps_ns.astype(np.int64))
    period = period or nominal_period_ns(s)
    d = np.diff(t)
    repeated = int(np.sum(d == 0))
    dd = d[d > 0]
    gaps = dd[dd > GAP_FACTOR * period]
    expected = int(round((t[-1] - t[0]) / period)) + 1
    gap_miss = np.round(gaps / period) - 1
    pauses, pause_ns = 0, 0
    if s.kind == "other":
        long_ = gap_miss >= PAUSE_PERIODS
        pauses, pause_ns = int(np.sum(long_)), int(np.sum(gaps[long_]))
        expected -= int(np.sum(gap_miss[long_]))
        gap_miss = gap_miss[~long_]
    # capped by the count shortfall: a late message plus catch-up is not loss
    missing = max(0, min(int(np.sum(gap_miss)), expected - len(np.unique(t))))
    basis = "duration"
    if usable_seq(s):
        # driver drops show only in stamp gaps: take the larger of the two
        q = np.asarray(s.seq, dtype=np.int64)
        uq = np.unique(q)
        repeated = max(repeated, len(q) - len(uq))
        seq_expected = int(q.max() - q.min() + 1)
        seq_missing = seq_expected - len(uq)
        if seq_missing >= missing:
            expected, missing, basis = seq_expected, seq_missing, "seq"
        else:
            basis = "duration (seq has no gaps)"
    lost = missing + repeated
    return {"expected": expected, "missing": missing, "repeated": repeated,
            "loss_rate": lost / expected if expected > 0 else float("nan"), "loss_basis": basis,
            "pauses": pauses, "pause_s": pause_ns / 1e9}


def rate_stats(s):
    t = s.stamps_ns.astype(np.int64)
    backwards = int(np.sum(np.diff(t) < 0))
    ts = np.unique(t)
    dur = (ts[-1] - ts[0]) / 1e9
    eff = (len(ts) - 1) / dur if dur > 0 else float("nan")
    return {"backwards": backwards, "effective_fps": eff}


def pair_offset(s, ref):
    """T3 deviations (ms) of s against the nearest reference sample, gaps left out."""
    ts = np.sort(s.stamps_ns.astype(np.int64))
    tr = np.sort(ref.stamps_ns.astype(np.int64))
    lo, hi = max(ts[0], tr[0]), min(ts[-1], tr[-1])
    smp = ts[(ts >= lo) & (ts <= hi)]
    if len(smp) == 0 or len(tr) < 2 or hi <= lo:
        return None
    i = np.clip(np.searchsorted(tr, smp), 1, len(tr) - 1)
    in_gap = (tr[i] - tr[i - 1]) > GAP_S * 1e9
    smp, i = smp[~in_gap], i[~in_gap]
    period = nominal_period_ns(ref) or 0.0
    out = {"n": int(len(smp)), "in_gap": int(np.sum(in_gap)),
           "in_gap_share": float(np.mean(in_gap)),
           "ref_period_ms": float(period / 1e6),
           # a constant clock offset larger than this is folded back by the pairing
           "blind_ms": float(period / 2 / 1e6)}
    if len(smp) == 0:
        return out
    dev = np.minimum(np.abs(smp - tr[i - 1]), np.abs(tr[i] - smp)) / 1e6
    over = dev >= OFFSET_LIMIT_MS
    out.update({"median_ms": float(np.median(dev)), "p95_ms": float(np.percentile(dev, 95)),
                "max_ms": float(np.max(dev)), "count_over": int(np.sum(over)),
                "first_over_ns": int(smp[np.argmax(over)]) if over.any() else None})
    return out


def measured_fps(s):
    """Frame rate from the base period of the intervals (base_period_ns), so a stream
    that drops frames evenly is not read as a lower rate."""
    d = np.diff(np.sort(s.stamps_ns.astype(np.int64)))
    d = d[d > 0].astype(np.float64)
    if not len(d):
        return None
    p = base_period_ns(d) if len(d) >= MIN_EVENT_CHECK else float(np.median(d))
    return 1e9 / p


def gap_stats(s, t0):
    """Gaps > GAP_S: count and the first one, relative to t0 (ns)."""
    t = np.sort(s.stamps_ns.astype(np.int64))
    d = np.diff(t)
    big = np.nonzero(d > GAP_S * 1e9)[0]
    return int(len(big)), (int(t[big[0]] - t0) if len(big) else None)


def est_note(r):
    return (f"no declared rate: checked at {r['estimated_fps']:g} fps, the common rate "
            f"nearest the measured {r['measured_fps']:.3f} fps")


def _t5(r, gaps, first_gap):
    vals = {"gaps_over_1s": gaps}
    if r["bursty"]:
        reason = "frames stamped in bursts: nominal period unknown, loss not counted"
    elif r["event"] and r["loss_basis"] != "seq":
        reason = "event stream (irregular intervals, no sequence numbers): loss not counted"
    else:
        rate = r["missing"] / r["expected"] if r["expected"] else 0.0
        vals.update(missing=r["missing"], repeated=r["repeated"], expected=r["expected"],
                    missing_rate=rate, loss_basis=r["loss_basis"])
        reason = (f"{r['missing']} missing ({rate:.2%}), {r['repeated']} repeated of "
                  f"{r['expected']} expected ({r['loss_basis']})")
        if r.get("estimated_fps"):
            vals.update(estimated_fps=r["estimated_fps"], measured_fps=r["measured_fps"])
            reason += "; " + est_note(r)
        if r.get("pauses") and r["loss_basis"] != "seq":
            vals.update(pauses=r["pauses"], pause_s=r["pause_s"])
            reason += (f"; {r['pauses']} pauses >= {PAUSE_PERIODS} periods "
                       f"({r['pause_s']:.1f} s, source not sending) left out")
        if gaps:
            reason += f"; {gaps} gaps > {GAP_S:g} s, first at {first_gap / 1e9:.3f} s"
        if rate > MAX_LOSS_RATE:
            return _v(False, f"{reason}; over {MAX_LOSS_RATE:.1%} (SJ/T 12250 5.2.3 e), approval draft)",
                      first_ns=first_gap, count=r["missing"], values=vals)
        if r.get("synthetic"):   # frame_index / fps: only index skips show, not real gaps
            return _info(f"{reason}; synthetic timestamps (frame_index / fps): only skipped "
                         f"indices are visible, not real time gaps",
                         first_ns=first_gap, count=r["missing"], values=vals)
        return {**_v(True), "note": reason if (r["missing"] or r["repeated"] or gaps
                                               or r.get("pauses")) else
                ("pass; " + est_note(r) if r.get("estimated_fps") else ""),
                "first_ns": first_gap, "count": r["missing"], "values": vals}
    if gaps:
        reason += f"; {gaps} gaps > {GAP_S:g} s, first at {first_gap / 1e9:.3f} s"
    return _info(reason, first_ns=first_gap, count=gaps, values=vals)


def _v1(s):
    sides = [x for x in (s.width, s.height) if x]
    if not sides:
        return _info("resolution not known (not in the message, no CameraInfo, no JPEG SOF / PNG header, no resolution in --declare); not checked")
    short = min(sides)
    note = _join("" if len(sides) == 2 else "only one side stored",
                 "from user yaml" if s.size_source == "user yaml" else "")
    return _v(short >= MIN_SHORT_SIDE, f"short side {short} < {MIN_SHORT_SIDE}",
              values={"short_side": short}, note=note)


def _f1(s):
    """F1 of one recording alone; f1_dataset() re-judges it across the dataset."""
    return _f1_fields(s.fields)


def _f1_fields(fields, others=None, single=False):
    """F1 over {field: (missing, total)}; others: per-field count of other recordings with values."""
    if not fields:
        return _info("fields not read for this format")
    empty = sorted(k for k, (m, n) in fields.items() if n and m >= n)
    lost = [k for k in empty if others and others.get(k, 0) > 0]
    unrec = [k for k in empty if k not in lost]
    if others is None:
        note = f"not recorded (empty in the whole recording): {', '.join(unrec)}" if unrec else ""
    else:
        note = f"not recorded (empty in all recordings): {', '.join(unrec)}" if unrec else ""
    if single:
        note = "; ".join(x for x in (note, "only 1 recording: judged from it alone") if x)
    worst, rate, miss = None, 0.0, 0
    for k, (m, n) in fields.items():
        if n and 0 < m < n and m / n > rate:
            worst, rate, miss = k, m / n, m
    vals = {"worst_field": worst, "missing_rate": rate, "not_recorded": len(unrec)}
    if lost:
        k = lost[0]
        vals.update(worst_field=k, missing_rate=1.0, lost=len(lost))
        return {**_v(False, f"{k}: empty in this recording, other {others[k]} recordings have "
                            f"values" + (f" ({len(lost)} fields)" if len(lost) > 1 else ""),
                     count=len(lost), values=vals), "note": note}
    if rate > MAX_MISSING_FIELD:
        return {**_v(False, f"{worst}: {miss} empty / NaN ({rate:.1%}) > "
                            f"{MAX_MISSING_FIELD:.0%}", count=miss, values=vals), "note": note}
    return {**_v(True, values=vals), "note": note}


def _q1(s, r):
    rep = int(r.get("repeated") or 0)
    frz = s.frozen
    vals = {"frozen": frz, "repeated": rep}
    if (frz or 0) > 0 or rep > 0:
        parts = ([f"{frz} frames byte-identical to the previous one"] if frz else []) + \
                ([f"{rep} repeated sequence numbers / stamps"] if rep else [])
        return _rv("; ".join(parts), "look at the flagged frames: a stalled camera or a "
                   "duplicated write; drop them if they are copies",
                   count=(frz or 0) + rep, values=vals)
    if frz is None:
        return _info("frame content not read (compressed video or format without frame bytes)",
                     values=vals)
    return _v(True, values=vals)


def _v2(r):
    dec, mea = r["declared_fps"], r["measured_fps"]
    eff = r.get("effective_fps")
    eff = None if eff is None or not np.isfinite(eff) else float(eff)
    low = MIN_FPS * (1 - FPS_TOL)
    est = r.get("estimated_fps") if dec is None else None
    vals = {"declared_fps": dec, "measured_fps": mea, "effective_fps": eff}
    if est:
        vals["estimated_fps"] = est
    if dec is not None and dec < MIN_FPS:
        return _v(False, f"declared {dec:g} fps < {MIN_FPS:g}", values=vals)
    if est is not None and est < low:
        return _v(False, f"{est_note(r)} < {MIN_FPS:g}", values=vals)
    if r["bursty"]:
        return _rv("frames stamped in bursts: the rate cannot be measured"
                   + ("" if dec else ", no declared rate"),
                   "the stamps are write times, not capture times: record the camera's "
                   "capture stamps, or check the rate on the rig", values=vals)
    if mea is None:
        return _rv("rate cannot be measured", "too few or too irregular stamps: check "
                   "the stream's rate by hand", values=vals)
    if eff is not None and mea >= low and eff < low:
        # frames lost on the way: effective rate below MIN_FPS
        return _v(False, f"effective {eff:.2f} fps (frames / duration) < {low:g}; "
                         f"base rate {mea:.2f} fps, the rest is lost (T5)", values=vals)
    if dec is not None:
        if mea < low:
            return _rv(f"declared {dec:g} fps, measured {mea:.2f} fps < {low:g}",
                       "check the camera's rate setting and the recorder's load, or "
                       "whether the declared fps is wrong", values=vals)
        return _v(True, values=vals)
    if est is not None:
        if mea < low:
            return _rv(f"{est_note(r)}; measured < {low:g}",
                       "check the camera's rate setting and the recorder's load, or "
                       "declare the rate (--declare)", values=vals)
        return _v(True, values=vals, note="pass; " + est_note(r))
    if mea >= low:
        return _v(True, values=vals, note="pass (measured, no declared rate)")
    return _v(False, f"measured {mea:.2f} fps < {low:g}, no declared rate", values=vals)


def pick_reference(streams, rows, name=None):
    """T3 reference stream: `name`, else joints, else first periodic. Returns (stream, error)."""
    ok = [(s, r) for s, r in zip(streams, rows) if "clock" in r]
    if name:
        for s, r in ok:
            if s.name == name:
                return s, None
        return None, f"reference stream {name!r} not found or without timestamps"
    for test in (lambda s, r: s.kind == "joint" and r["T1"]["verdict"] != "fail",
                 lambda s, r: s.kind != "camera" and not r["event"],
                 lambda s, r: True):
        for s, r in ok:
            if test(s, r):
                return s, None
    return None, None


def _t3(s, r, ref, rr, t2_fail):
    """One T3 pair row (keys a = stream, b = reference) with its verdict under "T3"."""
    p = {"a": s.name, "b": ref.name}
    if "recv_minus_stamp_p5_ms" in r and "recv_minus_stamp_p5_ms" in rr:
        p["lat_diff_ms"] = r["recv_minus_stamp_p5_ms"] - rr["recv_minus_stamp_p5_ms"]
    if r["event"] or rr["event"]:
        p["T3"] = _info("event stream (irregular intervals): not compared")
        return p
    if t2_fail:
        p["T3"] = _rv("streams on different clocks (T2)",
                      "put both streams on one clock (fix T2) and check again")
        return p
    both_grid = r["synthetic"] and rr["synthetic"]
    for x, rx in ((s, r), (ref, rr)):
        if rx["synthetic"] and not both_grid:
            p["T3"] = _rv(f"T0: {x.name} has synthetic timestamps (frame_index / fps)",
                          "lag cannot be measured from frame_index / fps: record real "
                          "capture stamps, or check the lag on the rig")
            return p
        if rx["bursty"]:
            p["T3"] = _rv(f"T0: {x.name} is stamped in bursts (write times)",
                          "lag cannot be measured from write times: record capture "
                          "stamps, or check the lag on the rig")
            return p
    st = pair_offset(s, ref)
    if st is None:
        p["T3"] = _rv("streams do not overlap in time",
                      "check that both streams belong to this recording")
        return p
    p.update(st)
    if st["in_gap_share"] > MAX_IN_GAP:
        p["T3"] = _rv(f"{st['in_gap_share']:.0%} of samples fall in gaps > {GAP_S:g} s "
                      f"of the reference", "check the reference's gaps (T5) first, or "
                      "pick another reference with --reference")
    elif st["n"] < MIN_PAIRS:
        p["T3"] = _rv(f"only {st['n']} pairs (< {MIN_PAIRS})",
                      "too short to judge the lag: check a longer recording")
    elif st["ref_period_ms"] > MAX_REF_PERIOD_MS:
        p["T3"] = _rv(f"reference period {st['ref_period_ms']:.1f} ms > "
                      f"{MAX_REF_PERIOD_MS:g} ms: the nearest sample alone may be "
                      f"{OFFSET_LIMIT_MS:g} ms away",
                      "pick a faster reference stream with --reference")
    else:
        p["T3"] = _v(st["count_over"] == 0,
                     f"max {st['max_ms']:.1f} ms; {st['count_over']} samples >= "
                     f"{OFFSET_LIMIT_MS:g} ms")
        if st["count_over"]:
            p["T3"].update(first_ns=st["first_over_ns"], count=st["count_over"])
    p["T3"]["values"] = {k: st.get(k) for k in ("max_ms", "count_over", "blind_ms")}
    p["T3"]["note"] = (f"alignment residual; a constant clock offset > "
                       f"{st['blind_ms']:.1f} ms is not visible")
    if both_grid:
        # file alignment (e.g. LeRobot video pts vs frame_index / fps), not capture time
        p["T3"]["note"] = ("both on a frame grid (T0): file alignment, not capture time; "
                           + p["T3"]["note"])
    d = p.get("lat_diff_ms")
    if d is not None:
        lim = max(st["blind_ms"], OFFSET_LIMIT_MS)
        cams = [1e3 / x["nominal_fps"] for x, k in ((r, s.kind), (rr, ref.kind))
                if k == "camera" and x.get("nominal_fps")]
        if cams:
            lim += max(cams)
        if abs(d) > lim:
            p["T3"]["note"] += (
                f"; review: receive times show a constant difference of {abs(d):.1f} ms "
                f"(> {lim:.1f} ms; longer stamp-to-receive delay on "
                f"{s.name if d > 0 else ref.name}): a stamp offset or a slower pipeline")
    return p


def check_episode(streams, reference=None):
    """Run T0-T5, V1, V2, F1, Q1 on one episode. Returns (stream_rows, pair_rows, summary);
    each check is a dict {"verdict", "reason", "note", ...} under its id."""
    rows = []
    starts = [int(np.min(s.stamps_ns)) for s in streams
              if s.stamps_ns is not None and len(s.stamps_ns)
              and not (s.kind == "other" and len(s.stamps_ns) == 1)]   # static data
    t0 = min(starts) if starts else 0
    for s in streams:
        r = {"stream": s.name, "kind": s.kind, "messages": int(len(s.stamps_ns)),
             "bad_messages": int(s.bad), "has_seq": usable_seq(s), "height": s.height,
             "width": s.width, "size_source": s.size_source}
        if s.kind == "other" and len(s.stamps_ns) == 1:
            # one message with stamp 0: static data
            r["T1"] = _info("one message only (static data such as parameters): "
                            "no timing to check")
            rows.append(r)
            continue
        if not has_stamps(s):
            r["T1"] = _v(False, s.bad_reason or "no per-message timestamp (missing or zero)")
            rows.append(r)
            continue
        if s.bad:
            r["T1"] = _v(False, f"{s.bad} messages without a usable timestamp; first: "
                                f"{s.bad_reason}", count=int(s.bad))
        else:                       # sequence number optional (has_seq column)
            r["T1"] = _v(True)
        r["clock"] = clock_kind(s)
        r["synthetic"] = is_synthetic(s)
        burst = is_bursty(s)
        r["bursty"] = burst > 0
        if r["synthetic"]:
            r["T0"] = _info("timestamps sit on a frame_index / fps grid (written by "
                            "software, not read from a clock)")
        elif r["bursty"]:
            r["T0"] = _info(f"frames stamped in bursts ({burst:.0%} of intervals < "
                            f"{BURST_GAP_NS / 1e6:g} ms): write times, not capture times")
        else:
            r["T0"] = _info()
        tick = None if (r["synthetic"] or r["bursty"]) else software_tick_ms(s)
        r["sw_tick_ms"] = tick
        if tick:
            r["T0"] = _info(f"frame intervals on a {tick} ms tick: stamps likely taken by the "
                            f"driver in software, about 4-5 ms after the hardware frame time")
        r["event"] = is_event_stream(s)
        r["estimated_fps"] = None
        if not s.nominal_fps and s.kind != "other" and not (
                r["synthetic"] or r["bursty"] or r["event"]):
            r["measured_fps"] = measured_fps(s)
            r["estimated_fps"] = estimate_fps(r["measured_fps"])
        period = 1e9 / r["estimated_fps"] if r["estimated_fps"] else nominal_period_ns(s)
        r["nominal_fps"] = 1e9 / period if period else None
        r.update(rate_stats(s))
        r.update(loss_stats(s, period))
        if r["bursty"]:   # period from burst spacing is meaningless: do not show a fake loss
            r.update(nominal_fps=None, expected=None, missing=None, loss_rate=None,
                     loss_basis="n/a (bursty)")
        if s.recv_ns is not None and len(s.recv_ns) == len(s.stamps_ns):
            lat = (s.recv_ns.astype(np.int64) - s.stamps_ns.astype(np.int64)) / 1e6
            r["recv_minus_stamp_p5_ms"] = float(np.percentile(lat, 5))
            r["recv_minus_stamp_median_ms"] = float(np.median(lat))
            r["recv_minus_stamp_p95_ms"] = float(np.percentile(lat, 95))
            if r["recv_minus_stamp_p5_ms"] < NEG_LAT_MS:
                r["T1"]["note"] = (f"stamped {-r['recv_minus_stamp_p5_ms']:.1f} ms after "
                                   f"receipt (P5 of recv - stamp): the stamp is shifted")
        t = s.stamps_ns.astype(np.int64)
        d = np.diff(t)
        nbad = int(np.sum(d <= 0))
        if nbad:
            k = int(np.argmax(d <= 0)) + 1
            r["T4"] = _v(False, f"{int(np.sum(d < 0))} stamps go backwards, "
                                f"{int(np.sum(d == 0))} repeat the previous one "
                                f"(recording order)", first_ns=int(t[k] - t0), count=nbad)
        else:
            r["T4"] = _v(True)
        r["T5"] = _t5(r, *gap_stats(s, t0))
        if s.kind == "camera":
            r["declared_fps"] = s.nominal_fps
            r["measured_fps"] = measured_fps(s)
            r["V1"] = _v1(s)
            r["V2"] = _v2(r)
            r["Q1"] = _q1(s, r)
        if s.fields or s.kind != "camera":   # image frames have no fields
            r["F1"] = _f1(s)
        rows.append(r)

    spans = {r["stream"]: (r["clock"], int(np.min(s.stamps_ns)), int(np.max(s.stamps_ns)))
             for s, r in zip(streams, rows) if "clock" in r}
    labels, starts = split_clocks(spans)
    for r in rows:
        if "clock" in r:
            r["clock"] = labels[r["stream"]]
    clocks = {r["stream"]: r["clock"] for r in rows if "clock" in r}
    reason = "mixed clocks: " + ", ".join(f"{k}={v}" for k, v in clocks.items())
    split = sorted(l for l in starts if "-" in l)
    if split:
        first = starts[split[0]]
        reason += "; start offsets: " + ", ".join(
            f"{l} {(starts[l] - first) / 1e9:+.0f} s" for l in split[1:])
    t2 = _v(len(set(clocks.values())) <= 1, reason)
    pairs = []
    ref, err = pick_reference(streams, rows, reference)
    if err:
        t3 = _rv(err, "check the stream name given to --reference")
    elif ref is None:
        t3 = _info("no stream with timestamps")
    else:
        rr = rows[streams.index(ref)]
        for s, r in zip(streams, rows):
            if s is ref or "clock" not in r:
                continue
            if ref.kind == "camera" and s.kind == "camera":
                continue            # camera-camera pairs are not compared
            pairs.append(_t3(s, r, ref, rr, t2["verdict"] == "fail"))
        t3 = (_worst([p["T3"] for p in pairs]) if pairs
              else _info(f"only one stream to compare (reference {ref.name})"))
    for p in pairs:                 # first time over the limit, relative to the start
        if p.get("first_over_ns") is not None:
            p["first_over_ns"] -= t0
            p["T3"]["first_ns"] = p["first_over_ns"]

    summary = {"T2": t2, "T3": t3, "reference": ref.name if ref is not None else None}
    for k in STREAM_CHECKS:
        summary[k] = _worst([r[k] for r in rows if k in r])
    summary["event_streams"] = [r["stream"] for r in rows if r.get("event")]
    return rows, pairs, summary


UNREAD_PREFIXES = ("video file missing", "video not readable")   # skipped reasons judged review (T1)
STREAM_CHECKS = ("T0", "T1", "T4", "T5", "V1", "V2", "F1", "Q1")
DATASET_CHECKS = ("C1", "U1", "M1", "M2", "M3", "M4", "M6")
FINDING_KEYS = ("first_ns", "count", "values")


def _finding(check, scope, target, v):
    return Finding(check, scope, target, verdict=v["verdict"], reason=v.get("reason", ""),
                   note=v.get("note", ""), hint=v.get("hint", ""), **{k: v[k] for k in FINDING_KEYS if k in v})


def check_recording(rec, opts=None):
    """Run the per-recording checks; opts {"reference": stream name}. Returns RecordingResult."""
    opts = opts or {}
    rows, pairs, summary = check_episode(rec.streams, opts.get("reference"))
    res = RecordingResult(rec.name, rec.source, skipped=dict(rec.skipped))
    for topic, why in rec.skipped.items():
        if why.startswith(UNREAD_PREFIXES):   # a listed file that is not there: not a design choice
            res.findings.append(_finding("T1", "stream", topic, _rv(
                why, "check that the dataset was copied or downloaded in full and the file opens")))
    for r in rows:
        res.streams.append({k: v for k, v in r.items() if k not in STREAM_CHECKS})
        res.findings += [_finding(k, "stream", r["stream"], r[k]) for k in STREAM_CHECKS if k in r]
    res.findings.append(_finding("T2", "recording", "", summary["T2"]))
    for p in pairs:
        res.pairs.append({k: v for k, v in p.items() if k != "T3"})
        res.findings.append(_finding("T3", "pair", f"{p['a']}|{p['b']}", p["T3"]))
    if not pairs:
        res.findings.append(_finding("T3", "recording", "", summary["T3"]))
    return res


def _worst(vs):
    """fail > review > pass > info; event-stream findings count only when nothing else was assessed."""
    assessed = [v for v in vs if not v.get("reason", "").startswith("event stream")]
    vs = assessed or vs
    if not vs:
        return _info("no stream")
    for word in ("fail", "review", "pass"):
        hit = [v for v in vs if v["verdict"] == word]
        if hit:
            if word == "pass":
                return _v(True)
            out = {"verdict": word, "reason": hit[0].get("reason", ""), "count": len(hit)}
            if hit[0].get("hint"):
                out["hint"] = hit[0]["hint"]
            return out
    return {"verdict": "info", "reason": vs[0].get("reason", "")}


def summarize(rec):
    """Small per-recording summary for the dataset checks."""
    sig = {}
    for s in rec.streams:
        parts = [s.encoding or "?", ",".join(sorted(s.fields))]
        if s.kind == "camera":
            parts.append(f"{s.height or '?'}x{s.width or '?'}")
        sig[s.name] = "|".join(parts)
    frames = {s.name: (len(s.stamps_ns), s.rows) for s in rec.streams if s.rows is not None}
    names = [s.name for s in rec.streams]
    decl = {s.name: {"kind": s.kind, "msg_type": s.msg_type, "units": dict(s.units),
                     "frames": dict(s.frames), "dims": dict(s.dims), "intrinsics": s.intrinsics,
                     "nominal_fps": s.nominal_fps, "height": s.height, "width": s.width,
                     "fields": dict(s.fields)} for s in rec.streams}
    m = rec.meta
    return {"name": rec.name, "signatures": sig, "frames": frames,
            "uid": m.get("uid"), "uid_source": m.get("uid_source", ""),
            "streams": decl, "dup_streams": sorted({n for n in names if names.count(n) > 1}),
            "scene": dict(m.get("scene") or {}), "a1_files": m.get("a1_files"),
            "collect_fps": m.get("collect_fps"), "coordinate": m.get("coordinate"),
            "from_yaml": list(m.get("from_yaml") or [])}


def f1_dataset(results, summaries):
    """Re-judge stream F1 findings across the dataset, in place."""
    have = {}
    for sm in summaries:
        for name, st in (sm.get("streams") or {}).items():
            for k, (m, n) in (st.get("fields") or {}).items():
                if n and m < n:
                    have[(name, k)] = have.get((name, k), 0) + 1
    by_name = {sm["name"]: sm for sm in summaries}
    single = len(summaries) < 2
    for res in results:
        sm = by_name.get(res.name)
        if sm is None:
            continue
        for i, f in enumerate(res.findings):
            st = sm["streams"].get(f.target) if f.check == "F1" and f.scope == "stream" else None
            if st is None or not st.get("fields"):
                continue
            fields = st["fields"]
            others = {k: have.get((f.target, k), 0) - (1 if n and m < n else 0)
                      for k, (m, n) in fields.items()}
            res.findings[i] = _finding("F1", "stream", f.target,
                                       _f1_fields(fields, others, single=single))
    return results


REP103 = "REP 103"           # ROS 2 standard messages: units fixed by REP 103


def _present(x):
    """Declared? None, blank strings, 0 / all-zero placeholders and empty containers: no."""
    if x is None or x is False:
        return False
    if isinstance(x, str):
        return bool(x.strip())
    if isinstance(x, (int, float)):
        return x != 0
    if isinstance(x, dict):
        return any(_present(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_present(v) for v in x)
    return True


def _from_yaml_note(summaries, items):
    used = sorted({y for sm in summaries for y in sm.get("from_yaml", ()) if y.split(":")[0] in items})
    return f"from user yaml: {', '.join(used[:5])}" + (f" (+{len(used) - 5})" if len(used) > 5 else "") if used else ""


def _join(*xs):
    return "; ".join(x for x in xs if x)


def check_units(summaries):
    """U1: the unit declared for one stream and group is the same in every recording."""
    f = lambda v: _finding("U1", "dataset", "", v)
    if len(summaries) < 2:
        return [f(_info("fewer than 2 recordings", hint=ONE_REC_HINT))]
    seen, rep = {}, False
    for sm in summaries:
        for name, st in sorted((sm.get("streams") or {}).items()):
            for g, u in sorted((st.get("units") or {}).items()):
                if not _present(u):
                    continue
                if u == REP103:
                    rep = True
                    continue
                key = f"{name}:{g}" if g else name
                seen.setdefault(key, {}).setdefault(u, []).append(sm["name"])
    if not seen:
        if rep:
            return [f({**_v(True), "note": "ROS 2 standard messages: units per REP 103"})]
        return [f(_info("no unit declared, nothing to compare"))]
    odd = [(k, us) for k, us in sorted(seen.items()) if len(us) > 1]
    note = "ROS 2 standard messages: units per REP 103" if rep else ""
    if not odd:
        return [f({**_v(True, values={"compared": len(seen)}), "note": note})]
    k, us = odd[0]
    common = max(us, key=lambda u: len(us[u]))
    u, recs = next((u, r) for u, r in us.items() if u != common)
    return [f({**_v(False, f"{len(odd)} fields with different units; first {k}: most common "
                           f"{common!r}, {recs[0]} has {u!r}", count=len(odd),
                    values={"fields": len(odd), "common": common}), "note": note})]


GEO_HINT = "add it to the data metadata or the --declare yaml, or confirm it is in external docs"
A1_FILES = ("commit.yaml", "scene_info.json", "coordinate.json", "task_info.json")
SCENE_KEYS = ("scene_id", "scene_type", "scene_name")
SCENE_OPTIONAL = ("light", "lighting", "temperature", "humidity")


def _missing(found, what):
    """found: [(item, first where)] -> reason part 'item (n, first where)'."""
    out = {}
    for item, where in found:
        out.setdefault(item, []).append(where)
    return [f"{item} ({len(w)}, first {w[0]})" for item, w in out.items()], len(found)


def _m1(summaries):
    gaps = []
    for sm in summaries:
        for name, st in sorted(sm["streams"].items()):
            where = f"{sm['name']} {name}"
            if st["kind"] == "camera":
                if not (_present(st["height"]) and _present(st["width"])):
                    gaps.append(("camera resolution", where))
                if st["intrinsics"] is not True:
                    gaps.append(("camera intrinsics", where))
                if not _present(st["nominal_fps"]):
                    gaps.append(("camera frame rate", where))
            elif st["kind"] == "joint" and not (_present(st["nominal_fps"]) or
                                                _present(sm.get("collect_fps"))):
                gaps.append(("joint collection frequency", where))
        for k in SCENE_KEYS:
            if not _present(sm["scene"].get(k)):
                gaps.append((k, sm["name"]))
    opt = sorted({k for sm in summaries for k in SCENE_OPTIONAL if _present(sm["scene"].get(k))})
    note = _join(f"environment also declares: {', '.join(opt)}" if opt else "",
                 _from_yaml_note(summaries, ("nominal_fps", "resolution", "intrinsics", "scene")))
    if not gaps:
        return {**_v(True), "note": note}
    parts, n = _missing(gaps, "")
    return {**_rv("not declared: " + ", ".join(parts), "missing sensor or environment "
                  "parameters: " + GEO_HINT, count=n), "note": note}


def _m2(summaries):
    dup_streams = [(n, sm["name"]) for sm in summaries for n in sm.get("dup_streams", ())]
    dup_dims, no_names = [], []
    for sm in summaries:
        for name, st in sorted(sm["streams"].items()):
            for k, (n, names) in sorted((st.get("dims") or {}).items()):
                if names:
                    names = [str(x) for x in names]
                    d = sorted({x for x in names if names.count(x) > 1})
                    if d:
                        dup_dims.append((f"{k} '{d[0]}'", sm["name"]))
                elif n and n > 1:
                    no_names.append((f"{k} ({n} dims)", sm["name"]))
    present = sorted({f for sm in summaries for f in (sm.get("a1_files") or ())})
    a1 = sorted({sm["a1_files"] is not None for sm in summaries})
    note = (f"Table A.1 files present: {', '.join(present) or 'none'}; missing: "
            f"{', '.join(f for f in A1_FILES if f not in present) or 'none'}") if True in a1 else ""
    if dup_streams or dup_dims:
        what = ([f"stream name {n} used twice in {r}" for n, r in dup_streams[:1]] +
                [f"dim name {d} repeated in {r}" for d, r in dup_dims[:1]])
        return {**_v(False, "names do not tell sources apart: " + "; ".join(what),
                     count=len(dup_streams) + len(dup_dims)), "note": note}
    if no_names:
        parts, n = _missing(no_names, "")
        return {**_rv("vector without dim names: " + ", ".join(parts[:3]) +
                      (f" (+{len(parts) - 3})" if len(parts) > 3 else ""),
                      "name every dim (e.g. LeRobot info.json feature 'names'), or confirm the "
                      "field description is in external docs", count=n), "note": note}
    return {**_v(True), "note": note}


def _m4(summaries):
    nof, nou, rep = [], [], False
    for sm in summaries:
        coord = _present(sm.get("coordinate"))
        for name, st in sorted(sm["streams"].items()):
            for g, fr in sorted((st.get("frames") or {}).items()):
                if not (coord or _present(fr)):
                    nof.append(f"{name}:{g}" if g else name)
            if st["kind"] == "camera":
                continue
            units = st.get("units") or {}
            if not units and st.get("fields") or not units and st.get("msg_type"):
                nou.append(name)
            for g, u in sorted(units.items()):
                if u == REP103:
                    rep = True
                elif not _present(u):
                    nou.append(f"{name}:{g}" if g else name)
    nof, nou = sorted(set(nof)), sorted(set(nou))
    note = _join("ROS 2 standard messages: units per REP 103" if rep else "",
                 _from_yaml_note(summaries, ("frame_id", "units")))
    if not nof and not nou:
        return {**_v(True), "note": note}
    say = lambda what, xs: f"{what} for {len(xs)}: {', '.join(xs[:3])}" + (" ..." if len(xs) > 3 else "")
    parts = ([say("no frame", nof)] if nof else []) + ([say("no unit", nou)] if nou else [])
    return {**_rv("; ".join(parts), "coordinate frame or unit not declared: " + GEO_HINT,
                  count=len(nof) + len(nou), values={"no_frame": len(nof), "no_unit": len(nou)}),
            "note": note}


def check_metadata(summaries):
    """M1, M2, M4 (README, "What it checks"): declared parameters, names and frames / units;
    one dataset finding each. Missing -> review; names that do not tell apart -> M2 fail."""
    if not summaries:
        return [_finding(k, "dataset", "", _info("no recording")) for k in ("M1", "M2", "M4")]
    return [_finding("M1", "dataset", "", _m1(summaries)),
            _finding("M2", "dataset", "", _m2(summaries)),
            _finding("M4", "dataset", "", _m4(summaries))]


def check_dataset(summaries):
    """C1 and M3 over the summaries of one dataset folder; a list of dataset Findings."""
    out = []
    if len(summaries) < 2:
        out.append(_finding("C1", "dataset", "", _info("fewer than 2 recordings", hint=ONE_REC_HINT)))
    else:
        by_stream = {}
        for sm in summaries:
            for name, sig in sm["signatures"].items():
                by_stream.setdefault(name, {}).setdefault(sig, []).append(sm["name"])
        for name, sigs in sorted(by_stream.items()):
            if len(sigs) == 1:
                out.append(_finding("C1", "dataset", name, _v(True)))
                continue
            common = max(sigs, key=lambda k: len(sigs[k]))
            odd = [(sig, recs) for sig, recs in sigs.items() if sig != common]
            n = sum(len(r) for _, r in odd)
            sig, recs = odd[0]
            out.append(_finding("C1", "dataset", name, _v(
                False, f"{len(sigs)} formats in {sum(len(r) for r in sigs.values())} recordings; "
                       f"{n} differ from the most common ({common}), first {recs[0]}: {sig}",
                count=n, values={"formats": len(sigs), "common": common})))
    seen = {}
    for sm in summaries:
        if sm.get("uid"):
            seen.setdefault(sm["uid"], []).append(sm["name"])
    dup = {u: names for u, names in seen.items() if len(names) > 1}
    if not seen:
        out.append(_finding("M3", "dataset", "", _info("no unique id read")))
    elif dup:
        u, names = next(iter(dup.items()))
        src = next(sm["uid_source"] for sm in summaries if sm.get("uid") == u)
        out.append(_finding("M3", "dataset", "", _v(
            False, f"{len(dup)} ids used more than once; first {u} ({src}) in "
                   f"{', '.join(names[:3])}", count=sum(len(v) for v in dup.values()))))
    else:
        srcs = sorted({sm["uid_source"] for sm in summaries if sm.get("uid")})
        out.append(_finding("M3", "dataset", "", {**_v(True), "note": "id from " + ", ".join(srcs)}))
    return out


def check_video_frames(summaries):
    """M6 "video_frames": every video's frame count in an episode equals the episode's
    data rows (one frame per row). Counted from the container packets, not decoded."""
    f = lambda v: _finding("M6", "dataset", "video_frames", v)
    pairs = [(sm["name"], cam, n, rows) for sm in summaries
             for cam, (n, rows) in sorted((sm.get("frames") or {}).items())]
    bad = [p for p in pairs if p[2] != p[3]]
    eps = sorted({p[0] for p in bad})
    say = (f"{len(bad)} of {len(pairs)} videos in {len(eps)} episodes; first {bad[0][0]} "
           f"{bad[0][1]}: {bad[0][2]} frames, {bad[0][3]} rows") if bad else ""
    return [f(_v(not bad, say, count=len(bad) or None))]


def check_consistency(facts, summaries=()):
    """M6: declared counts, index runs, stats and video frames match the data."""
    f = lambda target, v: _finding("M6", "dataset", target, v)
    video = check_video_frames(summaries) if any(sm.get("frames") for sm in summaries) else []
    if facts is None:
        return [f("", _info("format declares no counts"))] + video
    out, eps = video, facts["episodes"]
    if facts["missing_files"]:
        m = facts["missing_files"]
        out.append(f("files", _rv(f"{len(m)} data files not readable, first {m[0]}",
                                  "check the listed files (missing or partly downloaded)",
                                  count=len(m))))
    if facts["partial"]:
        out.append(f("total_episodes", _info("--max-episodes: totals not compared")))
    else:
        for target, decl, got, what in (
                ("total_episodes", facts["declared_episodes"], len(eps), "episodes"),
                ("total_frames", facts["declared_frames"], facts["rows"], "rows")):
            if decl is None:
                out.append(f(target, _info(f"info.json has no {target}")))
            else:
                out.append(f(target, _v(int(decl) == got,
                                        f"info.json {decl}, data has {got} {what}",
                                        values={"declared": int(decl), "actual": got})))
    dup = facts["meta_dup"]
    out.append(f("meta_episodes", _v(
        not dup, f"{len(dup)} episode_index values on more than one meta/episodes row, "
                 f"first {min(dup)} ({dup[min(dup)]} rows)" if dup else "",
        count=len(dup) or None)))
    split = sorted(i for i, e in eps.items() if e["files"] > 1)
    for target, bad, say in (
            ("episode_length", [i for i, e in eps.items()
                                if e["meta_length"] is not None and e["meta_length"] != e["rows"]],
             lambda i: f"meta length {eps[i]['meta_length']}, data {eps[i]['rows']} rows"),
            ("frame_index", [i for i, e in eps.items() if e.get("frame_bad") is not None],
             lambda i: f"row {eps[i]['frame_bad']} has frame_index {eps[i]['frame_value']}"),
            ("timestamp", [i for i, e in eps.items() if e.get("ts_bad") is not None],
             lambda i: f"row {eps[i]['ts_bad']} steps {eps[i]['ts_step'] * 1e3:+.1f} ms")):
        if target != "episode_length" and not any(
                ("frame_bad" if target == "frame_index" else "ts_bad") in e for e in eps.values()):
            out.append(f(target, _info(f"no {target} column")))
            continue
        bad = sorted(bad)
        v = _v(not bad, f"{len(bad)} episodes; first episode {bad[0]}: {say(bad[0])}"
               if bad else "", count=len(bad) or None)
        if bad and set(bad) & set(split):
            v["note"] = f"{len(split)} episodes have rows in more than one data file"
        out.append(f(target, v))
    out.append(f("index", _index_run(eps)))
    out += _stats_findings(facts, f)
    return out


def _index_run(eps):
    """M6 index: global index runs on without gaps; renumber-only faults are review."""
    if not any("index_bad" in e for e in eps.values()):
        return _info("no index column")
    bad, rows = [], 0
    for i in sorted(eps):
        e = eps[i]
        if "index_bad" not in e:
            rows += e["rows"]
            continue
        if e["index_first"] != rows:
            bad.append((i, f"starts at {e['index_first']}, expected {rows}",
                        e["index_first"] - rows if e["index_bad"] is None else None,
                        e["index_first"]))
        elif e["index_bad"] is not None:
            k = e["index_bad"]
            bad.append((i, f"row {k} has index {e['index_value']}, expected {rows + k}",
                        None, None))
        rows += e["rows"]
    if not bad:
        return _v(True)
    say = f"{len(bad)} episodes; first episode {bad[0][0]}: {bad[0][1]}"
    if all(b[2] is not None for b in bad):
        if all(b[3] == 0 for b in bad):
            return _rv(f"index restarts at 0 in {len(bad)} episodes (kept per episode, "
                       f"not global); first episode {bad[0][0]}: {bad[0][1]}",
                       "rows are intact: training by episode_index / frame_index is not "
                       "affected, but a loader that looks rows up by index reads the wrong "
                       "rows; renumber index = rows before the episode + frame_index, or "
                       "confirm the loader does not use index", count=len(bad))
        if len({b[2] for b in bad}) == 1:
            d = bad[0][2]
            return _rv(f"index shifted by a fixed offset {d:+d} from episode {bad[0][0]} "
                       f"on ({len(bad)} episodes)",
                       f"rows are intact, the index is off by {d:+d} (e.g. episodes cut or "
                       f"merged off by one): subtract {d:+d} from index, or confirm the "
                       f"loader does not use index", count=len(bad), values={"offset": d})
    return _v(False, say, count=len(bad))


STATS_OFFSET_HINT = ("the declared stats are shifted, the data rows are not: normalisation "
                     "reads these numbers, so recompute the stats from the data or find "
                     "where the offset came from")
STATS_MISSING_HINT = ("recompute the stats for these episodes, or check whether they "
                      "belong in the dataset")


STATS_MEAN_HINT = ("count, min and max match the data, only the mean does not: the whole-"
                   "dataset mean is often merged from episode means (weighting, float32), so "
                   "check how stats.json was built, or recompute it from the data")


def _offset_summary(o):
    """{feature: declared - data} per episode -> (text, {feature: fixed offset or None})."""
    same = {}
    for k in sorted(set().union(*o)):
        v = [x.get(k) for x in o]
        same[k] = (v[0] if None not in v and all(abs(a - v[0]) <= 1e-6 * max(1.0, abs(v[0]))
                                                  for a in v) else None)
    fixed = ", ".join(f"{k} {v:+.6g}" for k, v in same.items() if v is not None)
    span = lambda k: [x[k] for x in o if k in x]
    vary = ", ".join(f"{k} {min(span(k)):+.6g} to {max(span(k)):+.6g}"
                     for k, v in same.items() if v is None)
    text = "; ".join(x for x in (fixed and f"fixed offset {fixed}",
                                 vary and f"offset differs between episodes: {vary}") if x)
    return text, same


def _stats_findings(facts, f):
    """M6 stats: declared count, min, max, mean match the data."""
    src = facts.get("stats_source")
    if not src:
        return [f("stats", _info("no stats file"))]
    out, eps = [], facts["episodes"]
    if any("stats_bad" in e for e in eps.values()):
        bad = sorted(i for i, e in eps.items() if e.get("stats_bad"))
        off = [i for i in bad if eps[i].get("stats_offsets")]
        miss = [i for i in bad if eps[i].get("stats_missing")]
        hard = [i for i in bad if i not in off and i not in miss]
        if not bad:
            v = _v(True)
        elif hard:
            v = _v(False, f"{len(hard)} episodes; first episode {hard[0]}: "
                   f"{eps[hard[0]]['stats_bad']}", count=len(hard))
        elif off and None in _offset_summary([eps[i]["stats_offsets"] for i in off])[1].values():
            text = _offset_summary([eps[i]["stats_offsets"] for i in off])[0]
            v = _v(False, f"{len(off)} episodes: declared stats shifted from the data, {text}; "
                   f"first episode {off[0]}", count=len(off))
        else:
            parts, hints, vals = [], [], {}
            if off:
                text, same = _offset_summary([eps[i]["stats_offsets"] for i in off])
                parts.append(f"{len(off)} episodes: declared stats shifted from the data, "
                             f"{text}; first episode {off[0]}")
                vals["offsets"] = same
                hints.append(STATS_OFFSET_HINT)
            if miss:
                parts.append(f"{len(miss)} episodes have no stats, first episode {miss[0]}")
                hints.append(STATS_MISSING_HINT)
            v = _rv("; ".join(parts), "; ".join(hints), count=len(bad), values=vals)
        others = [f"{n} {w}" for n, w in ((0 if not hard else len(off), "with shifted stats"),
                                          (len(miss), "without stats"))
                  if n and (hard or v["verdict"] == "fail")]
        v["note"] = f"from {src}" + ("; also " + ", ".join(others) + " episodes" if others else "")
        out.append(f("episode_stats", v))
    if facts["partial"]:
        out.append(f("stats", _info("--max-episodes: whole-dataset stats not compared")))
    elif "stats_bad" in facts:
        bad = facts["stats_bad"]
        if bad and facts.get("stats_offsets"):
            v = _rv(f"meta/stats.json {bad}", STATS_OFFSET_HINT,
                    values={"offsets": facts["stats_offsets"]})
        elif bad and facts.get("stats_mean_only"):
            v = _rv(f"meta/stats.json {bad}", STATS_MEAN_HINT)
        else:
            v = _v(not bad, f"meta/stats.json {bad}" if bad else "")
        out.append(f("stats", v))
    else:
        out.append(f("stats", _info("no meta/stats.json")))
    return out
