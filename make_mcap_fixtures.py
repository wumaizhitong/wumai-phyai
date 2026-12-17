"""Write small ROS2 (CDR) MCAP recordings with one known timing fault each, plus expected.json.

    python make_mcap_fixtures.py --out DIR      # writes DIR/<name>.mcap + DIR/expected.json
    python make_mcap_fixtures.py --samples DIR  # the shipped samples/: good/ and faulty/

Each: 30 fps 640x480 camera (/cam/image_raw, payload is a 4-byte frame counter, so frames
differ but carry no picture), follower and leader joints at 100 Hz, 10 s.
Generated data, free to share.
"""

import argparse
import json
import os
import sys

import numpy as np

DEPS = """
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""
IMAGE = "std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\n" \
        "uint8 is_bigendian\nuint32 step\nuint8[] data" + DEPS
JOINT = "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\n" \
        "float64[] effort" + DEPS

EPOCH = 1_765_000_000 * 10**9          # 2025-12, a wall-clock stamp
BOOT = 12_345 * 10**9                  # 3.4 h after boot, a monotonic stamp
CHECKS = ("T0", "T1", "T2", "T3", "T4", "T5", "V1", "V2", "Q1")
# verdict of a check the fixture does not target
DEFAULT = {"T0": "info"}
CAM, FOL, LEAD = "/cam/image_raw", "/follower/joint_states", "/leader/joint_states"


def jittered(n, fps, start, rng, jitter_us=300, drop=(), offset_ms=0.0):
    """n stamps at fps with Gaussian jitter (a real clock), minus the indices in drop."""
    k = np.arange(n)
    t = start + k * 1e9 / fps + offset_ms * 1e6 + rng.normal(0, jitter_us * 1e3, n)
    keep = np.setdiff1d(k, np.asarray(drop, dtype=int))
    return t[keep].astype(np.int64), keep


def write_bag(path, topics):
    """topics: list of dicts {topic, type ("image"|"joint"|"float"), stamps, seq?, h?, w?,
    recv?, payload?}; messages are logged in recv order (default: stamp + 2 ms). Image data
    is a 4-byte counter from payload (default 0, 1, 2, ...): frames differ, no picture."""
    from mcap_ros2.writer import Writer
    with open(path, "wb") as f:
        w = Writer(f)
        schemas = {"image": w.register_msgdef("sensor_msgs/msg/Image", IMAGE),
                   "joint": w.register_msgdef("sensor_msgs/msg/JointState", JOINT),
                   "float": w.register_msgdef("std_msgs/msg/Float64", "float64 data")}
        msgs = []
        for tp in topics:
            st = tp["stamps"]
            recv = tp.get("recv", st + 2_000_000)
            seq = tp.get("seq", np.zeros(len(st), dtype=np.int64))
            for i in range(len(st)):
                sec, nsec = divmod(int(st[i]), 10**9)
                hdr = {"stamp": {"sec": sec, "nanosec": nsec}, "frame_id": tp.get("frame", "cam")}
                if tp["type"] == "image":
                    m = {"header": hdr, "height": tp.get("h", 480), "width": tp.get("w", 640),
                         "encoding": "mono8", "is_bigendian": 0, "step": 0,
                         # frame counter as payload: every frame differs (Q1 pass) and the
                         # file stays small; not a full image
                         "data": int(tp.get("payload", range(len(st)))[i]).to_bytes(4, "little")}
                elif tp["type"] == "joint":
                    m = {"header": hdr, "name": ["j1"], "position": [0.0], "velocity": [],
                         "effort": []}
                else:
                    m = {"data": float(i)}
                msgs.append((int(recv[i]), tp["topic"], schemas[tp["type"]], m, int(seq[i])))
        for recv, topic, schema, m, seq in sorted(msgs, key=lambda x: x[0]):
            w.write_message(topic, schema, m, log_time=recv, publish_time=recv, sequence=seq)
        w.finish()


def base(rng, cam_fps=30, cam_drop=(), cam_off=0.0, fol_start=EPOCH, h=480, w=640):
    cam, k = jittered(10 * cam_fps, cam_fps, EPOCH, rng, drop=cam_drop, offset_ms=cam_off)
    fol, _ = jittered(1000, 100, fol_start, rng)
    lead, _ = jittered(1000, 100, EPOCH, rng, offset_ms=-3)
    return [{"topic": CAM, "type": "image", "stamps": cam, "seq": k, "h": h, "w": w},
            {"topic": FOL, "type": "joint", "stamps": fol, "frame": "base"},
            {"topic": LEAD, "type": "joint", "stamps": lead, "frame": "base"}]


def _frozen(rng):
    t = base(rng)
    p = np.arange(len(t[0]["stamps"]))
    p[100:110] = 99                         # camera stalls: frames 100-109 repeat frame 99
    t[0]["payload"] = p
    return t


def _offset_hidden(rng):
    t = base(rng, cam_off=25.0)             # next to 100 Hz joints: folded back to <= 5 ms
    t[0]["recv"] = t[0]["stamps"] - 23_000_000   # received 2 ms after the true capture time
    return t


def _offset_10hz(rng):
    t = base(rng)
    g, _ = jittered(100, 10, EPOCH, rng)
    f, _ = jittered(100, 10, EPOCH, rng, offset_ms=30)
    return t + [{"topic": "/gripper/state", "type": "joint", "stamps": g, "frame": "base"},
                {"topic": "/wrist/ft", "type": "joint", "stamps": f, "frame": "base",
                 "recv": f - 28_000_000}]           # received 2 ms after the true time


def _drops(rng):
    return base(rng, cam_drop=[100, 200, 201])                  # 3 of 300 frames: 1 %


def _driver_drops(rng):
    # driver drops every 2nd-3rd frame before publishing: seq has no holes, only stamps show it
    t = base(rng)
    steps = rng.choice([2, 3], size=130)
    steps[[10, 50, 90, 120]] = 1
    keep = np.concatenate([[0], np.cumsum(steps)])
    keep = keep[keep < 300]
    t[0]["stamps"] = t[0]["stamps"][keep]
    t[0]["seq"] = np.arange(1, len(keep) + 1)
    return t


def _backwards(rng):
    t = base(rng)
    c = t[0]
    c["stamps"] = c["stamps"].copy()
    c["stamps"][[150, 151]] = c["stamps"][[151, 150]]           # two frames stamped swapped
    c["recv"] = np.sort(c["stamps"]) + 2_000_000                # recorder sees them in time order
    return t


def _mixed_clock(rng):
    return base(rng, fol_start=BOOT)                            # follower on the boot clock


def _synthetic(rng):
    t = base(rng)
    t[0]["stamps"] = EPOCH + np.round(np.arange(300) * 1e9 / 30).astype(np.int64)
    return t                                                    # frame index * period


def _bursty(rng):
    t = base(rng)
    b = (np.arange(1, 75)[:, None] * 133_333_333 + np.arange(4) * 100_000).ravel()
    t[0]["stamps"] = EPOCH + b                                  # 4 frames per 133 ms write
    t[0]["seq"] = np.arange(len(b))
    return t


def _low_fps(rng):
    return base(rng, cam_fps=15)


def _low_res(rng):
    return base(rng, h=240, w=320)


def _zero_cmd(rng):
    t = base(rng)
    t[2]["stamps"] = np.zeros(1000, dtype=np.int64)             # leader never fills header.stamp
    t[2]["recv"] = EPOCH + np.arange(1000) * 10_000_000
    return t


# name -> (builder, injected fault, expected verdict per check; unlisted: DEFAULT, else pass)
FIXTURES = {
    "clean":       (base, "no fault", {}),
    # known limit: T3 cannot see a constant offset over half the reference period
    "offset_hidden": (_offset_hidden, "camera stamped 25 ms after 100 Hz joints "
                      "(T3 cannot see it: blind beyond 5 ms)", {}),
    # T3 misses the 30 ms between two 10 Hz sensors (folds below 5 ms); receive times flag it
    "offset_10hz": (_offset_10hz, "two 10 Hz sensors, one stamped 30 ms late "
                    "(T3 pass with a receive-time note)", {}),
    "drops":       (_drops, "3 camera frames lost (1 %), seq has the holes", {"T5": "fail"}),
    "driver_drops": (_driver_drops, "camera driver drops every 2nd-3rd frame, seq has no "
                     "holes (T5 counts the missing frames from the stamps)",
                     {"T5": "fail", "V2": "fail"}),
    "backwards":   (_backwards, "two camera stamps swapped", {"T4": "fail"}),
    "mixed_clock": (_mixed_clock, "follower on the boot clock, others on wall",
                    {"T2": "fail", "T3": "review"}),
    "synthetic":   (_synthetic, "camera stamps = frame index x period", {"T3": "review"}),
    "bursty":      (_bursty, "camera written 4 frames at a time",
                    {"T3": "review", "V2": "review"}),
    "low_fps":     (_low_fps, "camera at 15 fps", {"V2": "fail"}),
    "low_res":     (_low_res, "camera 320x240", {"V1": "fail"}),
    "frozen":      (_frozen, "camera stalls: 10 frames repeat the previous image, stamps "
                    "still advance", {"Q1": "review"}),
    "zero_cmd":    (_zero_cmd, "leader command header.stamp always 0", {"T1": "fail"}),
}


def expected_summary(fault):
    return {c: fault.get(c, DEFAULT.get(c, "pass")) for c in CHECKS}


def make(out, names=None, seed=7):
    """Write the recordings and expected.json into out; return the expected dict."""
    os.makedirs(out, exist_ok=True)
    exp = {}
    for name, (build, what, fault) in FIXTURES.items():
        if names and name not in names:
            continue
        write_bag(os.path.join(out, name + ".mcap"), build(np.random.default_rng(seed)))
        exp[name] = {"fault": what, "summary": expected_summary(fault)}
    with open(os.path.join(out, "expected.json"), "w") as f:
        json.dump(exp, f, indent=1)
    return exp


# what a real rig would record in its metadata; written next to the good recordings
DECLARE = """\
# Declarations for the generated recordings (make_mcap_fixtures.py): what a real rig would
# record in its metadata. Use: check_timestamps.py DIR --declare DIR/declare.yaml
nominal_fps: {/cam/image_raw: 30, /follower/joint_states: 100, /leader/joint_states: 100}
intrinsics: {/cam/image_raw: true}
scene: {scene_id: synthetic-001, scene_type: generated test data, scene_name: make_mcap_fixtures}
"""
GOOD_SEEDS = (1, 2, 3)


def make_samples(out):
    """The shipped samples: out/good (3 fault-free recordings + declare.yaml, every check
    passes) and out/faulty (one known fault each + expected.json). Return the expected dict."""
    good = os.path.join(out, "good")
    os.makedirs(good, exist_ok=True)
    for i, seed in enumerate(GOOD_SEEDS, 1):
        write_bag(os.path.join(good, f"episode_{i:02d}.mcap"),
                  FIXTURES["clean"][0](np.random.default_rng(seed)))
    with open(os.path.join(good, "declare.yaml"), "w") as f:
        f.write(DECLARE)
    return make(os.path.join(out, "faulty"), [n for n in FIXTURES if n != "clean"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="write every fixture and expected.json here")
    g.add_argument("--samples", help="write the shipped samples (good/, faulty/) here")
    ap.add_argument("--only", nargs="*", help="fixture names (default: all; with --out)")
    args = ap.parse_args(argv)
    if args.samples:
        exp = make_samples(args.samples)
        print(f"{len(GOOD_SEEDS)} good recordings + declare.yaml in {args.samples}/good")
        args.out = os.path.join(args.samples, "faulty")
    else:
        exp = make(args.out, args.only)
    for n, e in exp.items():
        print(f"{n:14s} {e['fault']}")
    print(f"{len(exp)} recordings + expected.json in {args.out}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
