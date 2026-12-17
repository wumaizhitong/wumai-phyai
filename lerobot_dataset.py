"""Reading LeRobot datasets (Hub id or local folder, v2.x and v3.0) and decoding their
videos to small grayscale thumbnails; AgiBot World folders go to agibot.py.

Used by the timestamp check (lerobot_reader.py, agibot.py). Needs numpy and pyarrow;
PyAV only when frames or packet times are read.
"""
import glob
import json
import os
import re

import numpy as np
import pyarrow.parquet as pq

THUMB_W, THUMB_H = 64, 48
THUMB_KEY = f"{THUMB_W}x{THUMB_H}a"   # cache folder; "a" = numpy area average
def _area_sums(a, m):
    """Exact integer area sums of the n rows of a into m cells (each cell weighs n)."""
    n = a.shape[0]
    i = np.arange(m)
    lo = i * n // m                       # first row touching cell i
    hi = ((i + 1) * n - 1) // m           # last row touching cell i
    s = np.add.reduceat(a, lo, axis=0, dtype=np.int64)
    # reduceat stops before the next start: add the row a cell shares with the next one
    end = np.append(np.maximum(lo[1:] - 1, lo[:-1]), n - 1)
    shared = hi > end
    s[shared] += a[hi[shared]]
    s *= m
    s -= (i * n - lo * m)[:, None] * a[lo]               # part of row lo before the cell
    s -= ((hi + 1) * m - (i + 1) * n)[:, None] * a[hi]    # part of row hi after the cell
    return s


def thumb(gray):
    """Area-average a grayscale frame to THUMB_W x THUMB_H in exact integer numpy (same bits on x86 and ARM)."""
    h, w = gray.shape
    t = _area_sums(_area_sums(gray, THUMB_H).T, THUMB_W).T
    return (t / float(h * w)).astype(np.float32)


# ---------------------------------------------------------------- dataset access
class Dataset:
    def __init__(self, src, max_episodes, with_video):
        self.src = src
        self.local = os.path.isdir(src)
        # "owner/name/sub/dir": a dataset in a subfolder of a Hub repo (e.g. owner/repo/task_a)
        parts = src.split("/")
        self.repo_id = "/".join(parts[:2])
        self.prefix = "/".join(parts[2:])
        self.root = src if self.local else self._download_meta()
        self.info = json.load(open(os.path.join(self.root, "meta/info.json")))
        self.fps = float(self.info["fps"])
        self.version = self.info.get("codebase_version", "?")
        feats = self.info["features"]
        self.video_keys = [k for k, v in feats.items() if v.get("dtype") == "video"]
        self.state_key = "observation.state" if "observation.state" in feats else None
        self.action_key = "action" if "action" in feats else None
        self.state_idx = self._position_dims(feats)
        names = feats.get(self.state_key, {}).get("names") if self.state_key else None
        if isinstance(names, dict):
            names = next(iter(names.values()), None)
        if isinstance(names, list) and self.state_idx is not None:
            names = [names[i] for i in self.state_idx]
        self.state_names = [str(x) for x in names] if isinstance(names, list) else None
        self.episodes = self._load_episodes()[:max_episodes] if max_episodes else self._load_episodes()
        self.with_video = with_video
        self._data_cache = {}

    def _position_dims(self, feats):
        """Rich state vectors (e.g. positions + forces + velocities + poses)
        mix units. Keep only the position entries when they pair one-to-one with the action."""
        if not (self.state_key and self.action_key):
            return None
        names = feats[self.state_key].get("names")
        if isinstance(names, dict):  # older layout: {"motors": [...]}
            names = next(iter(names.values()), None)
        n_act = (feats[self.action_key].get("shape") or [0])[0]
        if not isinstance(names, list) or len(names) <= n_act:
            return None
        idx = [i for i, nm in enumerate(names) if str(nm).endswith((".pos", ".position"))]
        return idx if len(idx) == n_act else None

    # -- download
    def _hub_path(self, rel):
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def _download_meta(self):
        from huggingface_hub import snapshot_download
        snap = snapshot_download(self.repo_id, repo_type="dataset",
                                 allow_patterns=[self._hub_path("meta/*"), self._hub_path("meta/**")])
        return os.path.join(snap, self.prefix) if self.prefix else snap

    def cached(self, rel):
        """Local path of rel, or None: for a Hub id only a file already in the Hugging
        Face cache counts (nothing is downloaded)."""
        path = os.path.join(self.root, rel)
        if os.path.exists(path):
            return path
        if self.local:
            return None
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(self.repo_id, self._hub_path(rel), repo_type="dataset")
        return hit if isinstance(hit, str) else None

    def _fetch(self, rel):
        path = os.path.join(self.root, rel)
        if os.path.exists(path) or self.local:
            return path
        hit = self.cached(rel)
        if hit:
            return hit
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.repo_id, self._hub_path(rel), repo_type="dataset")

    # -- episode table
    def _load_episodes(self):
        eps = []
        if self.version.startswith("v3"):
            files = sorted(glob.glob(os.path.join(self.root, "meta/episodes/**/*.parquet"), recursive=True))
            for f in files:
                for r in pq.read_table(f).to_pylist():
                    e = {"index": r["episode_index"], "length": r["length"],
                         "data": self.info["data_path"].format(chunk_index=r["data/chunk_index"],
                                                               file_index=r["data/file_index"]),
                         "videos": {}}
                    for k in self.video_keys:
                        if f"videos/{k}/chunk_index" in r:
                            e["videos"][k] = (
                                self.info["video_path"].format(video_key=k,
                                                               chunk_index=r[f"videos/{k}/chunk_index"],
                                                               file_index=r[f"videos/{k}/file_index"]),
                                r[f"videos/{k}/from_timestamp"], r[f"videos/{k}/to_timestamp"])
                    eps.append(e)
        else:  # v2.x: one parquet / mp4 per episode
            chunks = int(self.info.get("chunks_size", 1000))
            for line in open(os.path.join(self.root, "meta/episodes.jsonl")):
                r = json.loads(line)
                i, ch = r["episode_index"], r["episode_index"] // chunks
                e = {"index": i, "length": r["length"],
                     "data": self.info["data_path"].format(episode_chunk=ch, episode_index=i),
                     "videos": {k: (self.info["video_path"].format(episode_chunk=ch, video_key=k,
                                                                  episode_index=i), None, None)
                                for k in self.video_keys}}
                eps.append(e)
        eps.sort(key=lambda e: e["index"])
        return eps

    # -- per-episode data
    def frame_data(self, ep):
        path = self._fetch(ep["data"])
        if path not in self._data_cache:
            cols = [c for c in ("episode_index", "frame_index", "timestamp", self.state_key, self.action_key) if c]
            self._data_cache = {path: pq.read_table(path, columns=cols)}  # keep one file in memory
        t = self._data_cache[path]
        epi = t.column("episode_index").to_numpy()
        t = t.filter(epi == ep["index"]) if (epi != ep["index"]).any() else t

        def arr(name):
            return None if name is None else np.asarray(t.column(name).to_pylist(), dtype=np.float64)
        state = arr(self.state_key)
        if state is not None and self.state_idx is not None:
            state = state[:, self.state_idx]
        return arr("frame_index"), arr("timestamp"), state, arr(self.action_key)

    def video_thumbs(self, ep, key):
        """Grayscale 64x48 thumbnails of this episode's frames, in order."""
        import av
        rel, t0, t1 = ep["videos"][key]
        path = self._fetch(rel)
        half = 0.5 / self.fps
        thumbs = []
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            if t0 is not None and t0 > 0:
                c.seek(int(max(t0 - 1.0, 0) / s.time_base), stream=s, backward=True)
            for fr in c.decode(s):
                ft = fr.time if fr.time is not None else 0.0
                if t0 is not None:
                    if ft < t0 - half:
                        continue
                    if ft >= t1 - half:
                        break
                thumbs.append(thumb(fr.reformat(format="gray").to_ndarray()))
        return np.stack(thumbs) if thumbs else np.zeros((0, THUMB_H, THUMB_W), np.float32)

    def video_pts(self, ep, key):
        """Container timestamps (seconds, sorted) of this episode's frames, read from the
        packets without decoding. Same window as video_thumbs."""
        rel, t0, t1 = ep["videos"][key]
        return container_pts(self._fetch(rel), t0, t1, self.fps)


def container_pts(path, t0=None, t1=None, fps=30.0):
    """Sorted packet timestamps (s) of the first video stream; with t0/t1 only those in
    [t0 - half a frame, t1 - half a frame), like the decoded frames. No decoding."""
    import av
    half = 0.5 / fps
    out = []
    with av.open(path) as c:
        s = c.streams.video[0]
        if t0 is not None and t0 > 0:
            c.seek(int(max(t0 - 1.0, 0) / s.time_base), stream=s, backward=True)
        for p in c.demux(s):
            if p.pts is None:
                continue
            t = float(p.pts * s.time_base)
            if t1 is not None and t >= t1 + 2.0:   # packets are in decode order: stop well past the end
                break
            out.append(t)
    out = np.sort(np.array(out))
    if t0 is not None:
        out = out[(out >= t0 - half) & (out < t1 - half)]
    return out


THUMB_CACHE = os.path.join(os.environ.get("PHYAI_DATA", os.path.expanduser("~/phyai_data")), "cache", "thumbs")


def open_dataset(src, max_episodes, with_video, cache=True):
    """Open a LeRobot (Hub id or local dir) or AgiBot World dataset; cache keeps decoded thumbnails in THUMB_CACHE."""
    ds = None
    if os.path.isdir(src) and not os.path.exists(os.path.join(src, "meta/info.json")):
        try:
            from . import agibot
        except ImportError:
            import agibot
        if agibot.is_agibot_dir(src):
            ds = agibot.AgiBotDataset(src, max_episodes, with_video)
    ds = ds or Dataset(src, max_episodes, with_video)
    if cache and with_video:
        decode = ds.video_thumbs
        d = os.path.join(THUMB_CACHE, THUMB_KEY, re.sub(r"[^A-Za-z0-9_.-]+", "_", src.strip("/")))

        def cached(ep, key):
            f = os.path.join(d, f"{ep['index']}__{key.split('.')[-1]}.npy")
            if os.path.exists(f):
                return np.load(f)
            th = decode(ep, key)
            os.makedirs(d, exist_ok=True)
            np.save(f + ".tmp.npy", th)
            os.replace(f + ".tmp.npy", f)
            return th
        ds.video_thumbs = cached
    return ds
