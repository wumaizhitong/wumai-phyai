#!/usr/bin/env python3
"""Build a small AgiBot World-layout dataset from a LeRobot v2.x dataset, to test agibot.py.

--gap EPISODE:ROW:MS stretches the clock before ROW (rows and video unchanged).

  python dataset_quality/make_agibot_fixture.py \
      <user>/<dataset> OUT_DIR --episodes 5 --gap 2:100:120
"""

import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lerobot_dataset as ld  # noqa: E402

TASK_ID = "900"  # a made-up task id


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", help="LeRobot v2.x dataset (Hub id or local dir)")
    ap.add_argument("out")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--gap", action="append", default=[], help="EPISODE:ROW:MS, may repeat")
    args = ap.parse_args()
    import h5py

    ds = ld.Dataset(args.dataset, args.episodes, with_video=True)
    if not ds.version.startswith("v2"):
        sys.exit("only LeRobot v2.x (one mp4 per episode and camera) is supported")
    gaps = {}
    for g in args.gap:
        e, r, ms = g.split(":")
        gaps.setdefault(int(e), []).append((int(r), float(ms)))
    t0 = 1_700_000_000_000_000_000
    for ep in ds.episodes:
        fi, _, state, action = ds.frame_data(ep)
        n = len(fi)
        ts = t0 + np.round(np.arange(n) * 1e9 / ds.fps).astype(np.int64)
        for row, ms in gaps.get(ep["index"], []):
            ts[row:] += int(ms * 1e6) - int(1e9 / ds.fps)
        ep_id = str(1000 + ep["index"])
        h5dir = os.path.join(args.out, "proprio_stats", TASK_ID, ep_id)
        os.makedirs(h5dir, exist_ok=True)
        with h5py.File(os.path.join(h5dir, "proprio_stats.h5"), "w") as f:
            f["timestamp"] = ts
            f["state/joint/position"] = state
            f["action/joint/position"] = action
            f["action/joint/index"] = np.arange(n)
        vdir = os.path.join(args.out, "observations", TASK_ID, ep_id, "videos")
        os.makedirs(vdir, exist_ok=True)
        for key in ds.video_keys:
            cam = key.split(".")[-1]
            src = ds._fetch(ep["videos"][key][0])
            shutil.copyfile(src, os.path.join(vdir, f"{cam}_color.mp4"))
        print(f"episode {ep['index']} -> {ep_id}: {n} rows, gaps {gaps.get(ep['index'], [])}")


if __name__ == "__main__":
    main()
