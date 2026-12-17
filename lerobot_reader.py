"""LeRobot reader for the timestamp checks: one Recording per episode.

LeRobot stores one shared `timestamp` column (frame_index / fps) and no capture time per
camera. A Recording holds that column as the stream "timestamp" plus, per camera, the
video's container timestamps (packet pts, read without decoding; stamp_source
"container"), so T5 / V1 / V2 / T3 see the video itself. dataset_facts() reads the
declared counts (info.json, meta/episodes) and the data parquet files for M6.
"""

import glob
import json
import os


import numpy as np

try:  # installed as the wumai_phyai package, or run from this folder
    from .recording import Recording, Stream
except ImportError:
    from recording import Recording, Stream


def missing_fields(prefix, arr):
    """{prefix[i]: (missing, total)} per column of a 2-D float array: missing = NaN."""
    if arr is None:
        return {}
    a = np.asarray(arr, dtype=np.float64)
    a = a.reshape(len(a), -1) if a.ndim != 2 else a
    nan = np.isnan(a).sum(axis=0)
    return {f"{prefix}[{i}]": (int(n), len(a)) for i, n in enumerate(nan)}


def feature_encoding(ds):
    """dtype and shape of the state and action features from info.json, for C1."""
    feats = (getattr(ds, "info", None) or {}).get("features", {})
    parts = []
    for k in (getattr(ds, "state_key", None), getattr(ds, "action_key", None)):
        if k and k in feats:
            parts.append(f"{k}:{feats[k].get('dtype')}{list(feats[k].get('shape', []))}")
    return "lerobot:" + ",".join(parts)


def dim_names(feat):
    """(n_dims, [names] or None) of a vector feature from info.json; names may be a list
    or {"motors": [...]} (LeRobot v2)."""
    shape = feat.get("shape") or []
    n = int(np.prod(shape)) if shape else 0
    names = feat.get("names")
    if isinstance(names, dict):
        names = [x for v in names.values() for x in (v if isinstance(v, list) else [v])]
    return n, (list(names) if isinstance(names, list) and names else None)


def declared(ds):
    """What the dataset declares for U1 / M1 / M2 / M4 (README, "What it checks"): dims and
    units of state / action, scene and Table A.1 files of the folder."""
    try:
        from .mcap_reader import folder_declared
    except ImportError:
        from mcap_reader import folder_declared
    feats = (getattr(ds, "info", None) or {}).get("features") or {}
    dims, units = {}, {}
    for k in (getattr(ds, "state_key", None), getattr(ds, "action_key", None)):
        if k and k in feats:
            dims[k] = dim_names(feats[k])
            units[k] = str(feats[k].get("unit") or "")
    root = getattr(ds, "root", None)
    meta = folder_declared(root) if root and os.path.isdir(root) else {"a1_files": []}
    sub = folder_declared(os.path.join(root, "meta")) if root and os.path.isdir(root) else {}
    meta["a1_files"] = sorted(set(meta["a1_files"]) | set(sub.get("a1_files", [])))
    for key in ("scene", "coordinate"):
        if key not in meta and key in sub:
            meta[key] = sub[key]
    info = getattr(ds, "info", None) or {}
    scene = dict(meta.get("scene") or {}) if isinstance(meta.get("scene"), dict) else {}
    for k in ("scene_id", "scene_type", "scene_name"):
        if info.get(k) and not scene.get(k):
            scene[k] = info[k]
    meta["scene"] = scene
    meta["collect_fps"] = getattr(ds, "fps", None)
    return dims, units, meta


def video_size(feat):
    """(height, width) of a video feature from info.json: the "info" block, else the
    shape with its names (["height", "width", "channels"] in LeRobot)."""
    vi = feat.get("info") or {}
    h, w = vi.get("video.height"), vi.get("video.width")
    if h and w:
        return int(h), int(w)
    shape, names = feat.get("shape") or [], feat.get("names") or []
    if len(shape) == len(names) and "height" in names and "width" in names:
        return int(shape[names.index("height")]), int(shape[names.index("width")])
    if len(shape) == 3:                         # (H, W, C) is the LeRobot default
        return int(shape[0]), int(shape[1])
    return None, None


def video_stream(ds, ep, key, n_rows):
    """Stream of one camera's container timestamps in this episode, relative to the
    episode's start in the video file (from_timestamp in v3, 0 in v2)."""
    feat = ((getattr(ds, "info", None) or {}).get("features") or {}).get(key) or {}
    vi = feat.get("info") or {}
    _, t0, _ = ep["videos"][key]
    pts = np.asarray(ds.video_pts(ep, key), dtype=np.float64)
    ts = np.round((pts - (t0 or 0.0)) * 1e9).astype(np.int64)
    if len(ts) and ts[0] == 0:
        ts = ts + 1                             # same shift as the "timestamp" stream
    h, w = video_size(feat)
    fps = float(vi.get("video.fps") or ds.fps)
    codec = vi.get("video.codec") or "?"
    s = Stream(name=key, kind="camera", stamps_ns=ts, nominal_fps=fps, height=h, width=w,
               size_source="info.json" if h else "", stamp_source="container",
               encoding=f"video:{codec}", rows=n_rows, intrinsics=False)
    if n_rows is not None and len(ts) != n_rows:
        s.notes.append(f"{len(ts)} video frames, {n_rows} data rows")
    return s


def from_dataset(ds, video=True):
    """Recordings of an opened lerobot_dataset.Dataset; Hub videos are read only from the local HF cache, never downloaded."""
    hub = getattr(ds, "local", True) is False
    enc = feature_encoding(ds)
    dims, units, decl = declared(ds)
    for ep in ds.episodes:
        _, t, state, action = ds.frame_data(ep)
        ts = np.round(np.asarray(t) * 1e9).astype(np.int64) if t is not None else None
        s = Stream(name="timestamp", kind="other", stamps_ns=ts, nominal_fps=ds.fps,
                   stamp_source="synthetic", encoding=enc)
        s.fields = {**missing_fields("state", state), **missing_fields("action", action)}
        s.dims, s.units = dict(dims), dict(units)
        if ts is not None and len(ts) and ts[0] == 0:
            # frame_index / fps starts at 0: shift so only T0 reports it, not T1
            s.stamps_ns = ts + 1
        streams, skipped = [s], {}
        for k in ds.video_keys:
            if not video:
                skipped[k] = "video not read (--no-video)"
            elif k not in (ep.get("videos") or {}):
                skipped[k] = "no video file listed for this episode in meta/episodes"
            elif hub and not ds.cached(ep["videos"][k][0]):
                skipped[k] = "video of a Hub dataset not downloaded (download the dataset and give its folder)"
            else:
                try:
                    streams.append(video_stream(ds, ep, k, None if t is None else len(t)))
                except FileNotFoundError:  # listed in meta/episodes but not on disk
                    skipped[k] = f"video file missing: {ep['videos'][k][0]}"
                except Exception as e:  # unreadable file: say so, check the rest
                    skipped[k] = f"video not readable: {ep['videos'][k][0]}: {type(e).__name__}: {e}"[:300]
        yield Recording(f"episode_{ep['index']}", "lerobot", streams, skipped,
                        meta={"fps": ds.fps, "uid": str(ep["index"]),
                              "uid_source": "episode_index", **decl})


def _dataset_cls():
    try:
        from .lerobot_dataset import Dataset
    except ImportError:
        from lerobot_dataset import Dataset
    return Dataset


def episodes(src, max_episodes=0, video=True):
    """src: a local LeRobot folder or a Hugging Face Hub id."""
    yield from from_dataset(_dataset_cls()(src, max_episodes, with_video=False), video=video)


def _first_bad(ok):
    """Index of the first False in ok, or None."""
    bad = np.flatnonzero(~ok)
    return None if not len(bad) else int(bad[0])


def dataset_facts(src, max_episodes=0):
    """What M6 compares: declared counts, index and stats from meta/ vs what the data parquet files hold, per episode."""
    import pyarrow.parquet as pq
    ds = _dataset_cls()(src, 0, with_video=False)
    info = ds.info
    all_eps = ds.episodes
    meta_len, meta_rows = {}, {}
    for e in all_eps:
        meta_len[e["index"]] = meta_len.get(e["index"], 0) + int(e["length"] or 0)
        meta_rows[e["index"]] = meta_rows.get(e["index"], 0) + 1
    chosen = sorted(meta_len)[:max_episodes] if max_episodes else None
    rels = {e["data"] for e in all_eps if chosen is None or e["index"] in chosen}
    if ds.local and chosen is None:
        # meta paths use "/"; relpath gives "\\" on Windows, which would count each file twice
        rels |= {os.path.relpath(p, ds.root).replace(os.sep, "/") for p in
                 glob.glob(os.path.join(ds.root, "data", "**", "*.parquet"), recursive=True)}
    facts = {"declared_episodes": info.get("total_episodes"),
             "declared_frames": info.get("total_frames"),
             "meta_rows": len(all_eps), "meta_dup": {i: n for i, n in meta_rows.items() if n > 1},
             "partial": chosen is not None, "files": 0, "missing_files": [],
             "rows": 0, "episodes": {}, "columns_missing": []}
    epi, fi, ts, fno, gi = [], [], [], [], []
    want = ("episode_index", "frame_index", "timestamp")
    num = _numeric_features(info)
    vals = {k: [] for k in num}
    for k, rel in enumerate(sorted(rels)):
        path = os.path.join(ds.root, rel) if ds.local else None
        try:
            path = path or ds._fetch(rel)
            schema = pq.read_schema(path)
            cols = [c for c in dict.fromkeys(want + ("index",) + tuple(num)) if c in schema.names]
            tab = pq.read_table(path, columns=cols)
        except Exception as e:
            facts["missing_files"].append(f"{rel}: {type(e).__name__}")
            continue
        facts["files"] += 1
        n = tab.num_rows
        facts["rows"] += n
        get = (lambda c: tab.column(c).to_numpy() if c in cols else np.full(n, np.nan))
        epi.append(get("episode_index")); fi.append(get("frame_index"))
        ts.append(get("timestamp")); fno.append(np.full(n, k)); gi.append(get("index"))
        for c in num:
            vals[c].append(_matrix(tab.column(c), n) if c in cols else None)
        facts["columns_missing"] = sorted(set(facts["columns_missing"]) | (set(want) - set(cols)))
    if not epi:
        return facts
    epi, fi, ts, fno, gi = (np.concatenate(a) for a in (epi, fi, ts, fno, gi))
    order = np.argsort(epi, kind="stable")      # file order, then row order inside a file
    epi, fi, ts, fno, gi = epi[order], fi[order], ts[order], fno[order], gi[order]
    vals = _stack(vals, order)
    decl_eps, decl_all, facts["stats_source"] = _declared_stats(ds, info)
    cuts = np.flatnonzero(np.diff(epi)) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(epi)]):
        if epi.dtype.kind == "f" and np.isnan(epi[a]):
            continue
        i = int(epi[a])
        if chosen is not None and i not in chosen:
            continue
        f, t = fi[a:b], ts[a:b]
        e = {"rows": int(b - a), "files": int(len(np.unique(fno[a:b]))),
             "meta_length": meta_len.get(i)}
        if not np.isnan(f.astype(np.float64)).all():
            k = _first_bad(f == np.arange(b - a))
            e["frame_bad"] = k
            if k is not None:
                e["frame_value"] = int(f[k])
        if not np.isnan(t.astype(np.float64)).all() and len(t) > 1:
            k = _first_bad(np.diff(t) > 0)
            k = None if k is None else k + 1      # row whose timestamp is not above the previous
            e["ts_bad"] = k
            if k is not None:
                e["ts_step"] = float(t[k] - t[k - 1])
        g = gi[a:b]
        if not np.isnan(g.astype(np.float64)).all():
            e["index_first"] = int(g[0])
            k = _first_bad(g == g[0] + np.arange(b - a))
            e["index_bad"] = k
            if k is not None:
                e["index_value"] = int(g[k])
        if decl_eps is not None:
            if i in decl_eps:
                _put_stats(e, _stats_diff(decl_eps[i], {c: v[a:b] for c, v in vals.items()}))
            else:
                e["stats_bad"], e["stats_missing"] = "no stats for this episode", True
        facts["episodes"][i] = e
    if decl_all is not None and chosen is None:
        _put_stats(facts, _stats_diff(decl_all, vals))
    return facts


def _put_stats(d, diff):
    """Store a _stats_diff result: stats_bad (message or None), stats_offsets if fixed,
    stats_mean_only when only means disagree."""
    d["stats_bad"] = diff and diff[0]
    if diff and diff[1]:
        d["stats_offsets"] = diff[1]
    if diff and len(diff) > 2 and diff[2] == "mean":
        d["stats_mean_only"] = True


STATS_DTYPES = ("float", "int", "uint", "bool")   # dtype prefixes; video / image / string skipped
STATS_RTOL = 1e-4      # min / max: stored as float32 in the data, so near-exact
STATS_MEAN_STD = 1e-3  # mean: within this fraction of the data's std (plus STATS_RTOL)


def _numeric_features(info):
    return [k for k, v in (info.get("features") or {}).items()
            if str(v.get("dtype", "")).startswith(STATS_DTYPES)]


def _matrix(col, n):
    """A parquet column (scalar or list of numbers) as an n x d float64 array; None when
    the rows are not one fixed-length vector each."""
    import pyarrow as pa
    arr = col.combine_chunks()
    try:
        if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) \
                or pa.types.is_fixed_size_list(arr.type):
            flat = np.asarray(arr.flatten().to_numpy(zero_copy_only=False), dtype=np.float64)
            return flat.reshape(n, -1) if n and len(flat) % n == 0 else None
        return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64).reshape(n, 1)
    except (TypeError, ValueError, pa.ArrowException):
        return None


def _stack(vals, order):
    """Per feature: the rows of all files in `order`, or drop the feature when a file
    lacks it or the vector length differs between files."""
    out = {}
    for c, parts in vals.items():
        if parts and all(p is not None for p in parts) and len({p.shape[1] for p in parts}) == 1:
            out[c] = np.concatenate(parts)[order]
    return out


def _declared_stats(ds, info):
    """(per-episode {episode_index: {feature: {stat: list}}} or None,
    whole-dataset {feature: {stat: list}} or None, where they came from)."""
    import pyarrow.parquet as pq
    num = set(_numeric_features(info))
    keep = lambda st: {k: v for k, v in (st or {}).items() if k in num and isinstance(v, dict)}
    eps, src = None, []
    p = os.path.join(ds.root, "meta/episodes_stats.jsonl")
    if os.path.exists(p):
        eps = {}
        with open(p) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    eps[int(r["episode_index"])] = keep(r.get("stats"))
        src.append("meta/episodes_stats.jsonl")
    else:
        files = sorted(glob.glob(os.path.join(ds.root, "meta/episodes/**/*.parquet"),
                                 recursive=True))
        cols = [c for c in (pq.read_schema(files[0]).names if files else [])
                if c.startswith("stats/")]
        if cols:
            eps = {}
            for f in files:
                for r in pq.read_table(f, columns=["episode_index"] + cols).to_pylist():
                    st = {}
                    for c in cols:
                        _, feat, stat = c.split("/", 2)
                        st.setdefault(feat, {})[stat] = r[c]
                    eps[int(r["episode_index"])] = keep(st)
            src.append("meta/episodes stats/*")
    p = os.path.join(ds.root, "meta/stats.json")
    whole = None
    if os.path.exists(p):
        with open(p) as fh:
            whole = keep(json.load(fh))
    if whole is not None:
        src.append("meta/stats.json")
    return eps, whole, ", ".join(src)


def _flat(x):
    try:
        return np.asarray(x, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None


def _stats_diff(declared, data):
    """None when declared stats agree with the data, else (message, offsets[, "mean"]); offsets set when every mismatch is one constant shift."""
    offs, means = {}, []
    for c in sorted(set(declared or {}) & set(data)):
        x, st = data[c], declared[c]
        if not len(x):
            continue
        cnt = _flat(st.get("count"))
        if cnt is not None and len(cnt) and int(cnt[0]) != len(x):
            return f"{c} count: declared {int(cnt[0])}, data {len(x)} rows", None
        got = {"min": x.min(axis=0), "max": x.max(axis=0), "mean": x.mean(axis=0)}
        sd = x.std(axis=0)
        dec, tol, ok = {}, {}, {}
        for stat in ("min", "max", "mean"):
            d = _flat(st.get(stat))
            if d is None or len(d) != len(got[stat]):
                continue
            g = got[stat]
            dec[stat] = d
            tol[stat] = STATS_RTOL * np.maximum(1.0, np.abs(g)) + (STATS_MEAN_STD * sd if stat == "mean" else 0)
            ok[stat] = np.abs(d - g) <= tol[stat]
        if not ok:
            continue
        for j in np.flatnonzero(~np.logical_and.reduce(list(ok.values()))):
            j = int(j)
            dim = f"[{j}]" if len(got["min"]) > 1 else ""
            ds = [float(dec[s][j] - got[s][j]) for s in dec]
            t = max(float(tol[s][j]) for s in dec)
            if len(ds) >= 2 and not any(ok[s][j] for s in ok) and max(ds) - min(ds) <= 2 * t:
                offs[f"{c}{dim}"] = float(np.mean(ds))
                continue
            s = next(s for s in ok if not ok[s][j])
            msg = f"{c}{dim} {s}: declared {dec[s][j]:.6g}, data {got[s][j]:.6g}"
            if s == "mean" and all(ok[t][j] for t in ok if t != "mean"):
                means.append(msg)       # only the mean is off: kept, the rest still compared
                continue
            return msg, None
    if means:
        return (f"only the mean differs ({len(means)} values), first {means[0]}", None, "mean")
    if offs:
        return ("declared stats shifted from the data by a fixed offset: "
                + ", ".join(f"{k} {v:+.6g}" for k, v in offs.items()), offs)
    return None
