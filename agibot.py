"""Reader for AgiBot World datasets (proprio_stats.h5 + mp4 per camera), for lerobot_dataset.py.

Layout of the AgiBot World format (from its dataset card): /timestamp (ns per row),
/state/joint/position and /action/joint/position [N, 14] (left arm :7, right 7:).
fps from the median timestamp interval; every mp4 in videos/ is a camera (left/right in
the name: wrist camera of that arm); video frame i is taken as row i.
"""

import glob
import os

import numpy as np

STATE_KEY = "state/joint/position"
ACTION_KEY = "action/joint/position"


def is_agibot_dir(path):
    return os.path.isdir(path) and bool(glob.glob(os.path.join(path, "**", "proprio_stats.h5"), recursive=True))


class AgiBotDataset:
    def __init__(self, src, max_episodes, with_video):
        import h5py  # noqa: F401  (fail early with a clear ImportError)
        self.src = src
        self.root = src
        self.version = "AgiBot World"
        self.real_timestamps = True  # /timestamp is a capture clock, even when perfectly even
        self.with_video = with_video
        self.state_key, self.action_key = STATE_KEY, ACTION_KEY
        self.state_idx = None
        h5s = sorted(glob.glob(os.path.join(src, "**", "proprio_stats.h5"), recursive=True))
        eps = []
        for h in h5s:
            ep_dir = os.path.dirname(h)
            ep_id, task_id = os.path.basename(ep_dir), os.path.basename(os.path.dirname(ep_dir))
            vids = self._find_videos(src, h, task_id, ep_id)
            eps.append({"index": int(ep_id) if ep_id.isdigit() else ep_id, "task": task_id, "h5": h,
                        "videos": vids, "length": None})
        eps.sort(key=lambda e: (e["task"], str(e["index"]).zfill(12)))
        self._all = eps
        self.episodes = eps[:max_episodes] if max_episodes else eps
        if not self.episodes:
            raise FileNotFoundError(f"no proprio_stats.h5 under {src}")
        for e in self.episodes:
            e["length"] = self._length(e)
        ts = self._read(self.episodes[0], ["timestamp"])[0]
        dt = np.diff(ts.astype(np.float64)) / 1e9
        dt = dt[dt > 0]
        self.fps = float(round(1.0 / np.median(dt), 1)) if dt.size else 30.0
        self.video_keys = sorted({k for e in self.episodes for k in e["videos"]})
        width = self._read(self.episodes[0], [STATE_KEY])[0].shape[1]
        if width % 2 == 0:
            half = width // 2
            self.state_names = [f"left_joint{i + 1}" for i in range(half)] + \
                               [f"right_joint{i + 1}" for i in range(half)]
        else:
            self.state_names = [f"joint{i + 1}" for i in range(width)]

    def _load_episodes(self):  # same name as the LeRobot reader, used for "N of M episodes"
        return self._all

    @staticmethod
    def _find_videos(root, h5, task_id, ep_id):
        cands = [os.path.join(root, "observations", task_id, ep_id, "videos"),
                 os.path.join(os.path.dirname(h5), "videos")]
        cands += glob.glob(os.path.join(root, "**", "observations", task_id, ep_id, "videos"), recursive=True)
        for d in cands:
            files = sorted(glob.glob(os.path.join(d, "*.mp4")))
            if files:
                return {os.path.splitext(os.path.basename(f))[0]: f for f in files}
        return {}

    @staticmethod
    def _read(ep, keys):
        import h5py
        with h5py.File(ep["h5"], "r") as f:
            return [np.asarray(f[k]) for k in keys]

    def _length(self, ep):
        import h5py
        with h5py.File(ep["h5"], "r") as f:
            return int(f["timestamp"].shape[0])

    def frame_data(self, ep):
        ts, state, action = self._read(ep, ["timestamp", STATE_KEY, ACTION_KEY])
        n = len(ts)
        ts = (ts.astype(np.float64) - float(ts[0])) / 1e9
        return (np.arange(n, dtype=np.float64), ts, state.reshape(n, -1).astype(np.float64),
                action.reshape(n, -1).astype(np.float64))

    def video_thumbs(self, ep, key):
        import av
        try:
            from .lerobot_dataset import THUMB_W, THUMB_H, thumb
        except ImportError:
            from lerobot_dataset import THUMB_W, THUMB_H, thumb
        path = ep["videos"][key]
        thumbs = []
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for fr in c.decode(s):
                thumbs.append(thumb(fr.reformat(format="gray").to_ndarray()))
        return np.stack(thumbs) if thumbs else np.zeros((0, THUMB_H, THUMB_W), np.float32)

    def video_pts(self, ep, key):
        """Container timestamps (s, sorted) of all frames of this episode's video, no decoding."""
        try:
            from .lerobot_dataset import container_pts
        except ImportError:
            from lerobot_dataset import container_pts
        return container_pts(ep["videos"][key], fps=self.fps)


def h5_declared(ep, keys):
    """Per key: (n_dims, None) and the `unit` attribute of the h5 dataset (empty when
    absent). The h5 files carry no per-dimension names."""
    import h5py
    dims, units = {}, {}
    with h5py.File(ep["h5"], "r") as f:
        for k in keys:
            if k not in f:
                continue
            d = f[k]
            dims[k] = (int(np.prod(d.shape[1:])) if d.ndim > 1 else 1, None)
            u = d.attrs.get("unit", d.attrs.get("units", ""))
            units[k] = u.decode() if isinstance(u, bytes) else str(u)
    return dims, units


def from_dataset(ds):
    """Recordings of an opened AgiBotDataset, for the timestamp checks: one joint stream
    (proprio_stats/timestamp); the videos carry no per-frame time and go to `skipped`."""
    try:
        from .recording import Recording, Stream
        from .lerobot_reader import missing_fields
    except ImportError:
        from recording import Recording, Stream
        from lerobot_reader import missing_fields
    try:
        from .mcap_reader import folder_declared
    except ImportError:
        from mcap_reader import folder_declared
    decl = folder_declared(ds.root)
    decl["collect_fps"] = None  # estimated from the timestamps, not declared
    for ep in ds.episodes:
        ts, state, action = ds._read(ep, ["timestamp", ds.state_key, ds.action_key])
        enc = (f"hdf5:{ds.state_key}:{state.dtype}{list(state.shape[1:])},"
               f"{ds.action_key}:{action.dtype}{list(action.shape[1:])}")
        s = Stream(name="proprio_stats/timestamp", kind="joint", stamps_ns=ts.astype(np.int64),
                   stamp_source="header", encoding=enc)
        s.fields = {**missing_fields("state", state), **missing_fields("action", action)}
        s.dims, s.units = h5_declared(ep, [ds.state_key, ds.action_key])
        skipped = {k: "video has no per-frame capture time" for k in ep["videos"]}
        yield Recording(f"episode_{ep['index']}", "agibot", [s], skipped,
                        meta={"uid": f"{ep['task']}/{ep['index']}", "uid_source": "task/episode", **decl})


def episodes(src, max_episodes=0):
    yield from from_dataset(AgiBotDataset(src, max_episodes, with_video=False))
