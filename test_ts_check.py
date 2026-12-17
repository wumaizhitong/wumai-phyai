"""Tests for ts_check / mcap_reader / check_timestamps: MCAP bags written with known
offsets, drops, repeats, reordering, synthetic stamps and mixed clocks; the checks must
report exactly what was injected.  python -m unittest test_ts_check
"""

import io
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

import check_timestamps
import cli
import mcap_reader
import ts_check
from recording import Recording
from ts_check import Stream

from make_mcap_fixtures import BOOT, DEPS, EPOCH, IMAGE, JOINT, jittered, write_bag  # noqa: F401


def by_name(rows, key="stream"):
    return {r[key]: r for r in rows}


class TestCDR(unittest.TestCase):
    def test_header_both_endians(self):
        for enc, e in ((b"\x00\x01\x00\x00", "<"), (b"\x00\x00\x00\x00", ">")):
            fid = b"camera_link\x00"                          # 12 bytes: no padding
            data = enc + struct.pack(e + "iII", 7, 250, len(fid)) + fid + struct.pack(e + "II", 480, 640)
            self.assertEqual(mcap_reader.parse_header(data, True), (7_000_000_250, 480, 640))
            fid = b"cam\x00\x00"                               # 5 bytes: 3 bytes padding
            data = enc + struct.pack(e + "iII", 1, 2, len(fid)) + fid + b"\0\0\0" + \
                struct.pack(e + "II", 720, 1280)
            self.assertEqual(mcap_reader.parse_header(data, True), (1_000_000_002, 720, 1280))

    def test_has_header(self):
        class S:
            encoding = "ros2msg"

            def __init__(self, text):
                self.data = text.encode()
        self.assertTrue(mcap_reader.has_header(S(IMAGE)))
        self.assertTrue(mcap_reader.has_header(S("# comment\n\nHeader header\nfloat64 x")))
        self.assertFalse(mcap_reader.has_header(S("float64 data")))
        self.assertFalse(mcap_reader.has_header(S("geometry_msgs/Pose pose\n" + DEPS)))


class TestBag(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rng = np.random.default_rng(1)

    def tearDown(self):
        self.tmp.cleanup()

    def run_bag(self, topics, name="ep.mcap"):
        p = os.path.join(self.tmp.name, name)
        write_bag(p, topics)
        streams, skipped = mcap_reader.read_mcap(p)
        rows, pairs, summary = ts_check.check_episode(streams)
        return by_name(rows), pairs, summary, skipped, streams

    def test_clean_bag_passes(self):
        cam, k = jittered(300, 30, EPOCH, self.rng)
        jnt, kj = jittered(300, 30, EPOCH, self.rng, offset_ms=10)
        rows, pairs, summary, skipped, streams = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam, "seq": k},
            {"topic": "/joints", "type": "joint", "stamps": jnt},
            {"topic": "/cmd", "type": "float", "stamps": jnt}])
        self.assertEqual(skipped, {"/cmd": "std_msgs/msg/Float64 has no std_msgs/Header "
                                           "(no per-message timestamp)"})
        for c in ("T2", "T3", "T4", "V1", "V2"):
            self.assertEqual(summary[c]["verdict"], "pass", (c, summary[c]))
        self.assertEqual(summary["T1"]["verdict"], "pass")      # sequence number is optional
        self.assertEqual(summary["T0"]["verdict"], "info")
        self.assertEqual(summary["T5"]["verdict"], "pass")      # nothing missing
        self.assertEqual(summary["reference"], "/joints")
        c = rows["/cam"]
        self.assertEqual((c["height"], c["width"], c["kind"], c["clock"]), (480, 640, "camera", "wall"))
        self.assertTrue(c["has_seq"])
        self.assertFalse(rows["/joints"]["has_seq"])            # recorder left sequence at 0
        self.assertEqual((c["missing"], c["repeated"], c["backwards"]), (0, 0, 0))
        self.assertAlmostEqual(c["recv_minus_stamp_median_ms"], 2.0, places=6)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["a"], pairs[0]["b"]), ("/cam", "/joints"))
        self.assertEqual(pairs[0]["T3"]["verdict"], "pass")
        self.assertAlmostEqual(pairs[0]["median_ms"], 10.0, delta=0.5)
        self.assertLess(pairs[0]["max_ms"], 20)

    def test_offset_over_limit_fails(self):
        # 100 Hz joints lose 0.3 s (below the 1 s gap limit): camera frames in that hole
        # have no joint sample within 20 ms
        cam, k = jittered(300, 30, EPOCH, self.rng)
        jnt, _ = jittered(1000, 100, EPOCH, self.rng, drop=list(range(400, 430)))
        _, pairs, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam, "seq": k},
            {"topic": "/joints", "type": "joint", "stamps": jnt}])
        p = pairs[0]
        self.assertEqual(summary["T3"]["verdict"], "fail")
        self.assertGreater(p["count_over"], 0)
        self.assertGreaterEqual(p["max_ms"], 20)
        self.assertIn("samples >= 20 ms", p["T3"]["reason"])
        # first time over the limit, relative to the recording start: in the joint hole
        hole = (jnt[399] - cam[0], jnt[430] - cam[0])
        self.assertEqual(p["T3"]["first_ns"], p["first_over_ns"])
        self.assertTrue(hole[0] <= p["first_over_ns"] <= hole[1], (p["first_over_ns"], hole))

    def test_recv_latency_difference(self):
        # camera stamps right but delivered 40 ms late (slow pipeline), next to 100 Hz
        # joints: T3 cannot see it (blind 5 ms), the receive times can, as a review note
        cam, k = jittered(300, 30, EPOCH, self.rng)
        jnt, _ = jittered(1000, 100, EPOCH, self.rng)
        # with a camera involved the limit is 20 ms plus one frame period (33.3 ms)
        for lag_ms, flagged in ((80, True), (10, False)):
            rows, pairs, summary, _, _ = self.run_bag([
                {"topic": "/cam", "type": "image", "stamps": cam, "seq": k,
                 "recv": cam + lag_ms * 1_000_000},
                {"topic": "/joints", "type": "joint", "stamps": jnt}], name=f"lat{lag_ms}.mcap")
            p = pairs[0]
            self.assertEqual(p["T3"]["verdict"], "pass")
            self.assertAlmostEqual(p["lat_diff_ms"], lag_ms - 2.0, delta=0.01)
            self.assertEqual("review" in p["T3"]["note"], flagged, lag_ms)
            self.assertAlmostEqual(rows["/cam"]["recv_minus_stamp_p5_ms"], lag_ms, delta=0.01)
            self.assertNotIn("note", rows["/cam"]["T1"])     # positive latency is normal
        # a stamp later than the receive time is certainly shifted: T1 note, verdict kept
        rows, _, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam, "seq": k, "recv": cam - 5_000_000},
            {"topic": "/joints", "type": "joint", "stamps": jnt}], name="neg.mcap")
        self.assertIn("5.0 ms after receipt", rows["/cam"]["T1"]["note"])
        self.assertEqual(rows["/cam"]["T1"]["verdict"], "pass")
        self.assertEqual(summary["T1"]["verdict"], "pass")      # sequence number is optional

    def test_drops_counted_by_seq_and_by_gaps(self):
        drop = [100, 200, 201]
        cam, k = jittered(300, 30, EPOCH, self.rng, drop=drop)
        jnt, _ = jittered(300, 30, EPOCH, self.rng, drop=drop)
        rows, _, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam, "seq": k},     # seq basis
            {"topic": "/joints", "type": "joint", "stamps": jnt}])           # gap basis
        for name, basis in (("/cam", "seq"), ("/joints", "duration")):
            r = rows[name]
            self.assertEqual((r["missing"], r["expected"], r["loss_basis"]), (3, 300, basis), name)
            self.assertAlmostEqual(r["loss_rate"], 0.01)
            self.assertEqual(r["T5"]["verdict"], "fail")         # 1 % > 0.1 % (SJ/T 12250)
            self.assertIn("SJ/T 12250", r["T5"]["reason"])
            self.assertEqual(r["T5"]["values"]["missing"], 3)

    def test_loss_limit(self):
        # 0.1 % of 3000 frames: 3 missing passes (with a note), 4 fails
        for n_drop, word in ((3, "pass"), (4, "fail")):
            cam, k = jittered(3000, 30, EPOCH, self.rng, drop=[500 + 7 * i for i in range(n_drop)])
            rows, _, _, _, _ = self.run_bag([{"topic": "/cam", "type": "image",
                                              "stamps": cam, "seq": k}])
            r = rows["/cam"]["T5"]
            self.assertEqual(r["verdict"], word, (n_drop, r))
            self.assertEqual(r["values"]["missing"], n_drop)
            if word == "pass":
                self.assertIn(f"{n_drop} missing", r["note"])

    def test_t5_reports_repeats(self):
        # requirements T5: repeated frames are reported in T5 too (judged in T4)
        cam, k = jittered(300, 30, EPOCH, self.rng)
        cam = np.insert(cam, 100, cam[100])
        k = np.insert(k, 100, k[100])
        rows, _, _, _, _ = self.run_bag([{"topic": "/cam", "type": "image",
                                          "stamps": cam, "seq": k}])
        r = rows["/cam"]["T5"]
        self.assertEqual(r["values"]["repeated"], 1, r)
        self.assertIn("1 repeated", r["note"])

    def test_loss_pauses(self):
        # IK-like 60 Hz stream sent only while a clutch is held: 3 bursts, 2 pauses of
        # 30 and 120 periods, plus 2 single drops inside a burst
        rng = np.random.default_rng(7)
        per = 1e9 / 60
        idx = np.r_[np.arange(0, 1000), np.arange(1030, 2000), np.arange(2120, 3000)]
        idx = np.delete(idx, [500, 1500])
        t = np.round(EPOCH + idx * per + rng.normal(0, 2e5, len(idx))).astype(np.int64)
        r = ts_check.loss_stats(Stream("ik", t))
        self.assertEqual((r["pauses"], r["missing"]), (2, 2))
        self.assertEqual(r["expected"], 3000 - 150)
        self.assertAlmostEqual(r["pause_s"], 152 / 60, places=1)
        rows, _, _ = ts_check.check_episode([Stream("ik", t)])
        t5 = rows[0]["T5"]
        self.assertEqual(t5["verdict"], "pass", t5)            # 2 of 2850 < 0.1 %
        self.assertIn("2 pauses", t5["note"])
        # requirements T5: a time break > 1 s is reported (the 120-period pause is 2 s)
        self.assertEqual(t5["values"]["gaps_over_1s"], 1)
        self.assertIn("1 gaps > 1 s", t5["note"])
        # cameras are never excused: the same stamps on a camera count every gap
        r = ts_check.loss_stats(Stream("c", t, kind="camera"))
        self.assertEqual((r["pauses"], r["missing"]), (0, 152))

    def test_base_period_alternating_jitter(self):
        # C920 driver stamps alternate 32/36 ms: median says 32, true period is 33.33
        d = np.tile([32e6, 36e6, 32e6], 100)
        self.assertAlmostEqual(ts_check.base_period_ns(d) / 1e6, 33.33, places=1)

    def test_base_period_even_loss(self):
        # every 2nd-3rd frame lost: intervals are 2 or 3 periods, a few single ones
        steps = self.rng.choice([2, 3], 200)
        steps[[10, 50, 90, 150]] = 1
        d = steps * 33.33e6
        self.assertAlmostEqual(ts_check.base_period_ns(d) / 1e6, 33.33, places=1)

    def test_base_period_too_few_single_intervals(self):
        # all intervals are 2 periods: no evidence of a shorter period, keep the median
        d = np.full(200, 66.7e6)
        self.assertAlmostEqual(ts_check.base_period_ns(d) / 1e6, 66.7, places=1)

    def test_seq_without_holes_uses_gaps(self):
        # driver dropped frames before the recorder numbered them: seq is complete
        drop = list(range(100, 130))
        cam, _ = jittered(300, 30, EPOCH, self.rng, drop=drop)
        rows, _, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam,
             "seq": np.arange(1, len(cam) + 1)}])
        r = rows["/cam"]
        self.assertEqual((r["missing"], r["expected"]), (30, 300))
        self.assertEqual(r["loss_basis"], "duration (seq has no gaps)")
        self.assertIn("30 missing", r["T5"]["reason"])

    def test_repeat_and_backwards(self):
        cam, k = jittered(300, 30, EPOCH, self.rng)
        cam = np.insert(cam, 50, cam[50])                      # one message sent twice
        k = np.insert(k, 50, k[50])
        recv = cam + 2_000_000
        recv[51] += 1                                          # keep the copy after the original
        cam2 = cam.copy()
        jnt, _ = jittered(300, 30, EPOCH, self.rng)
        jrecv = jnt + 2_000_000
        jrecv[[120, 121]] = jrecv[[121, 120]]                  # arrive swapped: stamps go back once
        rows, _, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam2, "seq": k, "recv": recv},
            {"topic": "/joints", "type": "joint", "stamps": jnt, "recv": jrecv}])
        self.assertEqual((rows["/cam"]["repeated"], rows["/cam"]["missing"]), (1, 0))
        self.assertAlmostEqual(rows["/cam"]["loss_rate"], 1 / 300)
        self.assertEqual(rows["/joints"]["backwards"], 1)
        self.assertEqual(rows["/joints"]["T4"]["verdict"], "fail")
        self.assertEqual(rows["/cam"]["T4"]["verdict"], "fail")     # the copy repeats the stamp
        self.assertEqual(summary["T4"]["verdict"], "fail")

    def test_synthetic_stamps_not_assessable(self):
        synth = (EPOCH + np.round(np.arange(300) * 1e9 / 30)).astype(np.int64)
        jnt, _ = jittered(300, 30, EPOCH, self.rng)
        rows, pairs, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": synth},
            {"topic": "/joints", "type": "joint", "stamps": jnt}])
        self.assertTrue(rows["/cam"]["synthetic"])
        self.assertFalse(rows["/joints"]["synthetic"])
        self.assertIn("frame_index", rows["/cam"]["T0"]["reason"])
        self.assertEqual(pairs[0]["T3"]["verdict"], "review")
        self.assertIn("synthetic", pairs[0]["T3"]["reason"])
        self.assertEqual(summary["T3"]["verdict"], "review")
        self.assertEqual(rows["/cam"]["T5"]["verdict"], "info")     # indices only, not time
        self.assertIn("synthetic", rows["/cam"]["T5"]["reason"])

    def test_both_on_frame_grid(self):
        # LeRobot: video pts vs the frame_index / fps column, both on a grid; T3 compares
        # them (file alignment) instead of sending every episode to review
        grid = (1 + np.round(np.arange(300) * 1e9 / 30)).astype(np.int64)
        cam = Stream(name="cam", kind="camera", stamps_ns=grid.copy(), nominal_fps=30.0,
                     height=480, width=640, stamp_source="container")
        col = Stream(name="timestamp", kind="other", stamps_ns=grid.copy(), nominal_fps=30.0,
                     stamp_source="synthetic")
        _, pairs, summary = ts_check.check_episode([col, cam])
        self.assertEqual(pairs[0]["T3"]["verdict"], "pass")
        self.assertIn("both on a frame grid", pairs[0]["T3"]["note"])

    def test_float32_time_column_is_grid(self):
        # LeRobot v2.1 stores `timestamp` as float32 seconds: 3-4 us off the grid after
        # 80 s; still the frame_index / fps grid, so T3 compares the two grids
        n = 3000
        f32 = (np.arange(n, dtype=np.float32) / np.float32(30)).astype(np.float64)
        col_t = np.round(f32 * 1e9).astype(np.int64) + 1
        grid = (1 + np.round(np.arange(n) * 1e9 / 30)).astype(np.int64)
        self.assertGreater(np.max(np.abs(col_t - grid)), ts_check.SYNTH_TOL_NS)
        col = Stream(name="timestamp", kind="other", stamps_ns=col_t, nominal_fps=30.0,
                     stamp_source="synthetic")
        cam = Stream(name="cam", kind="camera", stamps_ns=grid, nominal_fps=30.0,
                     height=480, width=640, stamp_source="container")
        self.assertTrue(ts_check.is_synthetic(col))
        _, pairs, _ = ts_check.check_episode([col, cam])
        self.assertEqual(pairs[0]["T3"]["verdict"], "pass")
        # the same offsets on a real clock stay "not synthetic"
        col.stamp_source = "header"
        self.assertFalse(ts_check.is_synthetic(col))

    def test_effective_rate_fails_v2(self):
        # 30 fps camera, slow copy keeps 4 frames of every 10: base rate 30, effective 12
        cam, _ = jittered(600, 30, EPOCH, self.rng)
        lossy = cam[np.arange(600) % 10 < 4]
        rows, _, _, _, _ = self.run_bag([{"topic": "/cam", "type": "image", "stamps": lossy}])
        v2 = rows["/cam"]["V2"]
        self.assertGreater(v2["values"]["measured_fps"], 29.4)
        self.assertLess(v2["values"]["effective_fps"], 13)
        self.assertEqual(v2["verdict"], "fail")
        self.assertIn("effective", v2["reason"])

    def test_mixed_clocks(self):
        cam, _ = jittered(300, 30, EPOCH, self.rng)
        jnt, _ = jittered(300, 30, BOOT, self.rng)
        rows, pairs, summary, _, _ = self.run_bag([
            {"topic": "/cam", "type": "image", "stamps": cam, "recv": cam + 1_000_000},
            {"topic": "/joints", "type": "joint", "stamps": jnt, "recv": cam + 1_000_000}])
        self.assertEqual((rows["/cam"]["clock"], rows["/joints"]["clock"]), ("wall", "monotonic"))
        self.assertEqual(summary["T2"]["verdict"], "fail")
        self.assertEqual(pairs[0]["T3"]["verdict"], "review")

    def test_low_rate_and_resolution(self):
        cam, _ = jittered(150, 15, EPOCH, self.rng)
        small, _ = jittered(300, 30, EPOCH, self.rng)
        rows, _, summary, _, _ = self.run_bag([
            {"topic": "/slow", "type": "image", "stamps": cam},
            {"topic": "/small", "type": "image", "stamps": small, "h": 240, "w": 320}])
        self.assertIn("checked at 15 fps, the common rate nearest the measured 15.0", rows["/slow"]["V2"]["reason"])
        self.assertIn("fps < 30", rows["/slow"]["V2"]["reason"])
        self.assertEqual(rows["/slow"]["V2"]["verdict"], "fail")
        self.assertIn("short side 240 < 480", rows["/small"]["V1"]["reason"])
        self.assertEqual(rows["/small"]["V1"]["verdict"], "fail")
        self.assertEqual(rows["/slow"]["V1"]["verdict"], "pass")

    def test_missing_stamps(self):
        s = Stream("x", np.zeros(100, dtype=np.int64))
        rows, pairs, summary = ts_check.check_episode([s])
        self.assertEqual(summary["T1"]["verdict"], "fail")
        self.assertEqual(pairs, [])

    def test_cli(self):
        cam, k = jittered(300, 30, EPOCH, self.rng)
        jnt, _ = jittered(300, 30, EPOCH, self.rng, offset_ms=5)
        write_bag(os.path.join(self.tmp.name, "good.mcap"), [
            {"topic": "/cam", "type": "image", "stamps": cam, "seq": k},
            {"topic": "/joints", "type": "joint", "stamps": jnt}])
        out = os.path.join(self.tmp.name, "out")
        with redirect_stdout(io.StringIO()) as so:
            rc = check_timestamps.main([self.tmp.name, "--out", out])
        self.assertEqual(rc, 0, so.getvalue())
        self.assertIn("T3: 1 pass", so.getvalue())
        write_bag(os.path.join(self.tmp.name, "bad.mcap"), [
            {"topic": "/cam", "type": "image", "stamps": cam, "seq": k, "h": 240, "w": 320}])
        with redirect_stdout(io.StringIO()):
            rc = check_timestamps.main([self.tmp.name, "--out", out])
        self.assertEqual(rc, 1)
        for f in ("ts_streams.csv", "ts_pairs.csv", "ts_summary.csv"):
            self.assertTrue(os.path.exists(os.path.join(out, f)), f)


# ---- protobuf (Foxglove schemas, as in public MCAP bags) -----------------------------

def _pv(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def pb_key(num, wt):
    return _pv(num << 3 | wt)


def pb_len(num, payload):
    return pb_key(num, 2) + _pv(len(payload)) + payload


def pb_int(num, v):
    return pb_key(num, 0) + _pv(v & (1 << 64) - 1)


def pb_fixed32(num, v):
    return pb_key(num, 5) + struct.pack("<I", v)


def pb_ts(num, ns):
    """google.protobuf.Timestamp; ns == 0 gives an empty sub-message, as proto3 does."""
    sec, nsec = divmod(ns, 10**9)
    body = (pb_int(1, sec) if sec else b"") + (pb_int(2, nsec) if nsec else b"")
    return pb_len(num, body)


def pb_fds(package, messages):
    """FileDescriptorSet with one file: messages = {name: [(field, number, type_name)]}."""
    msgs = b""
    for name, fields in messages.items():
        body = pb_len(1, name.encode())
        for fname, num, tname in fields:
            fd = pb_len(1, fname.encode()) + pb_int(3, num)
            if tname:
                fd += pb_len(6, tname.encode())
            body += pb_len(2, fd)
        msgs += pb_len(4, body)
    return pb_len(1, pb_len(1, b"x.proto") + pb_len(2, package.encode()) + msgs)


TS = ("timestamp", 1, ".google.protobuf.Timestamp")
FOXGLOVE = pb_fds("foxglove", {
    "CompressedVideo": [TS, ("frame_id", 2, ""), ("data", 3, ""), ("format", 4, "")],
    "CameraCalibration": [TS, ("frame_id", 9, ""), ("width", 2, ""), ("height", 3, "")]})
DEMO = pb_fds("demo", {
    "ArmState": [TS, ("position", 2, "")],
    "Note": [TS, ("text", 2, "")],
    "NoStamp": [("text", 1, "")]})


def write_pb_bag(path, topics):
    """topics: list of (topic, schema name, list of (stamp_ns, payload bytes after the
    timestamp)); logged at stamp + 2 ms."""
    from mcap.writer import Writer
    with open(path, "wb") as f:
        w = Writer(f)
        w.start()
        msgs = []
        for topic, sname, items in topics:
            data = FOXGLOVE if sname.startswith("foxglove.") else DEMO
            sid = w.register_schema(name=sname, encoding="protobuf", data=data)
            cid = w.register_channel(topic=topic, message_encoding="protobuf", schema_id=sid)
            for it in items:
                if len(it) == 3:                # (log_ns, raw bytes, None): written as-is
                    msgs.append((it[0], cid, it[1]))
                else:
                    st, extra = it
                    msgs.append((st + 2_000_000, cid, pb_ts(1, st) + extra))
        for i, (t, cid, data) in enumerate(sorted(msgs, key=lambda x: x[0])):
            w.add_message(channel_id=cid, log_time=t, data=data, publish_time=t, sequence=0)
        w.finish()


class TestProtobuf(unittest.TestCase):
    def test_wire_types(self):
        b = pb_int(1, 300) + pb_len(2, b"ab") + pb_fixed32(3, 1080) + \
            pb_key(4, 1) + struct.pack("<Q", 2**40)
        self.assertEqual(list(mcap_reader.pb_fields(b)),
                         [(1, 0, 300), (2, 2, b"ab"), (3, 5, 1080), (4, 1, 2**40)])
        with self.assertRaises(ValueError):
            list(mcap_reader.pb_fields(pb_fixed32(3, 1080)[:-1]))

    def test_stamp_and_schema(self):
        self.assertEqual(mcap_reader.pb_stamp(pb_ts(1, 0), 1), 0)
        self.assertEqual(mcap_reader.pb_stamp(pb_ts(1, 12 * 10**9 + 5), 1), 12 * 10**9 + 5)
        self.assertEqual(mcap_reader.pb_stamp(pb_ts(1, -3 * 10**9), 1), -3 * 10**9)
        self.assertIsNone(mcap_reader.pb_stamp(pb_len(2, b"x"), 1))
        f = mcap_reader.pb_message_fields(FOXGLOVE, "foxglove.CameraCalibration")
        self.assertEqual(f["timestamp"], (1, ".google.protobuf.Timestamp"))
        self.assertEqual((f["height"][0], f["width"][0]), (3, 2))
        self.assertIsNone(mcap_reader.pb_message_fields(FOXGLOVE, "foxglove.Nope"))

    def test_bag(self):
        rng = np.random.default_rng(2)
        cam = np.round(np.arange(300) * 1e9 / 30 + rng.normal(0, 3e5, 300)).astype(np.int64)
        cam[0] = 0                              # clock counts from the start of recording
        arm = np.round(1e6 + np.arange(1000) * 1e7 + rng.normal(0, 1e5, 1000)).astype(np.int64)
        notes = [int(x * 1e9) for x in (0.5, 1.7, 2.0, 4.4, 6.1, 9.0)]
        cal = pb_len(9, b"cam") + pb_fixed32(2, 1920) + pb_fixed32(3, 1080)
        p = os.path.join(tempfile.mkdtemp(), "pb.mcap")
        write_pb_bag(p, [
            ("/cam/image", "foxglove.CompressedVideo", [(int(t), pb_len(4, b"h264")) for t in cam]),
            ("/cam/camera-info", "foxglove.CameraCalibration", [(0, cal)]),
            ("/arm", "demo.ArmState", [(int(t), b"") for t in arm]),
            ("/note", "demo.Note", [(t, pb_len(2, b"pick")) for t in notes]),
            ("/raw", "demo.NoStamp", [(10**9, pb_len(1, b"x"))])])
        streams, skipped = mcap_reader.read_mcap(p)
        rows, pairs, summary = ts_check.check_episode(streams)
        rows = by_name(rows)
        self.assertEqual(set(skipped), {"/cam/camera-info", "/raw"})
        self.assertEqual(set(rows), {"/cam/image", "/arm", "/note"})
        c = rows["/cam/image"]
        self.assertEqual((c["kind"], c["height"], c["width"]), ("camera", 1080, 1920))
        self.assertEqual(rows["/arm"]["kind"], "joint")
        self.assertTrue(rows["/note"]["event"])
        self.assertEqual(rows["/note"]["T5"]["verdict"], "info")
        self.assertIn("event stream", rows["/note"]["T5"]["reason"])
        for c in ("T2", "T3", "T4", "V1", "V2"):
            self.assertEqual(summary[c]["verdict"], "pass", (c, summary[c]))
        self.assertEqual(summary["event_streams"], ["/note"])
        pv = {(p["a"], p["b"]): p["T3"]["verdict"] for p in pairs}
        self.assertEqual(pv[("/cam/image", "/arm")], "pass")
        self.assertEqual(pv[("/note", "/arm")], "info")

    def test_bad_messages_fail_t1_and_are_counted(self):
        arm = [int(1e6 + k * 1e7) for k in range(200)]
        items = [(t, b"") for t in arm]
        items[50] = (arm[50] + 2_000_000, pb_len(2, b"no stamp"), None)   # field absent
        items[120] = (arm[120] + 2_000_000, b"\x0a\x7f\x01", None)       # truncated
        p = os.path.join(tempfile.mkdtemp(), "bad.mcap")
        write_pb_bag(p, [("/arm", "demo.ArmState", items)])
        streams, skipped = mcap_reader.read_mcap(p)
        self.assertEqual(skipped, {})
        s = streams[0]
        self.assertEqual((s.bad, len(s.stamps_ns)), (2, 198))   # the rest is kept
        self.assertIn("message 50", s.bad_reason)
        rows, pairs, summary = ts_check.check_episode(streams)
        r = rows[0]
        self.assertEqual(r["T1"]["verdict"], "fail")
        self.assertIn("2 messages without a usable timestamp", r["T1"]["reason"])
        self.assertEqual(r["bad_messages"], 2)

    def test_size_source(self):
        cal = pb_len(9, b"cam") + pb_fixed32(2, 640) + pb_fixed32(3, 480)
        cam = [int(k * 1e9 / 30) + 1 for k in range(60)]
        p = os.path.join(tempfile.mkdtemp(), "sz.mcap")
        write_pb_bag(p, [
            ("/cam/image", "foxglove.CompressedVideo", [(t, pb_len(4, b"h264")) for t in cam]),
            ("/cam/camera-info", "foxglove.CameraCalibration", [(1, cal)])])
        streams, _ = mcap_reader.read_mcap(p)
        s = [x for x in streams if x.name == "/cam/image"][0]
        self.assertEqual((s.height, s.size_source), (480, "camera-info"))


class TestRules(unittest.TestCase):
    def test_zero_stamps(self):
        t = np.arange(1, 11, dtype=np.int64) * 10**8
        self.assertTrue(ts_check.has_stamps(Stream("a", np.r_[0, t])))
        self.assertFalse(ts_check.has_stamps(Stream("a", np.r_[0, 0, t])))
        self.assertFalse(ts_check.has_stamps(Stream("a", np.r_[t, 0])))
        # wall clock with an unfilled first header: 0 then 1.7e18 is not a relative clock
        self.assertFalse(ts_check.has_stamps(Stream("a", np.r_[0, EPOCH + t])))
        # first relative stamp far later than one period is not "counting from start"
        self.assertFalse(ts_check.has_stamps(Stream("a", np.r_[0, 10**10 + t])))
        # bursty writer: 4 stamps 0.1 ms apart every 66.7 ms, first stamp 0
        b = (np.arange(1, 50)[:, None] * 66_666_666 + np.arange(4) * 100_000).ravel()
        self.assertTrue(ts_check.has_stamps(Stream("a", np.r_[0, b])))

    def test_static_single_message(self):
        # a static parameter topic: one message, stamp 0
        j = Stream("/joint", np.arange(1, 300, dtype=np.int64) * 10_000_000 + 10**9, kind="joint")
        rows, pairs, summ = ts_check.check_episode([Stream("/dh", np.array([0])), j])
        self.assertEqual(rows[0]["T1"]["verdict"], "info")
        self.assertEqual(summ["T1"]["verdict"], "pass")
        self.assertEqual(summ["T2"]["verdict"], "pass")

    def test_jittery_stream_is_irregular(self):
        # 200 Hz stamped on receipt: intervals 0.5-9 ms around a 5 ms period, no loss
        rng = np.random.default_rng(3)
        t = np.sort(np.arange(2000) * 5_000_000 + rng.uniform(-4e6, 4e6, 2000)).astype(np.int64)
        self.assertTrue(ts_check.is_event_stream(Stream("/tool/state", t + 10**9)))
        # a clean periodic stream with 10 % loss stays periodic (its loss is measured)
        keep = rng.random(2000) > 0.1
        clean = np.arange(2000, dtype=np.int64)[keep] * 5_000_000 + 10**9
        self.assertFalse(ts_check.is_event_stream(Stream("/x", clean)))

    def test_separate_monotonic_clocks(self):
        cam = Stream("/cam", np.arange(300, dtype=np.int64) * 33_333_333 + 2_000 * 10**9,
                     kind="camera")
        rob = Stream("/joint", np.arange(2000, dtype=np.int64) * 5_000_000 + 500_000 * 10**9,
                     kind="joint")
        late = Stream("/late", np.arange(100, dtype=np.int64) * 10**8 + 2_005 * 10**9)
        rows, pairs, summ = ts_check.check_episode([cam, rob, late])
        r = by_name(rows)
        self.assertEqual((r["/cam"]["clock"], r["/late"]["clock"], r["/joint"]["clock"]),
                         ("monotonic-1", "monotonic-1", "monotonic-2"))
        self.assertEqual(summ["T2"]["verdict"], "fail")
        self.assertIn("monotonic-2 +498000 s", summ["T2"]["reason"])
        # one clock: no split, T2 passes
        rows, pairs, summ = ts_check.check_episode([cam, late])
        self.assertEqual(summ["T2"]["verdict"], "pass")
        self.assertEqual(by_name(rows)["/cam"]["clock"], "monotonic")

    def test_software_tick_camera(self):
        rng = np.random.default_rng(1)
        hw = np.cumsum(33_333_333 + rng.normal(0, 200_000, 300)).astype(np.int64) + 10**9
        sw = (np.ceil(hw / 4_000_000) * 4_000_000).astype(np.int64)     # 4 ms kernel tick
        j = Stream("/joint", np.arange(1, 3000, dtype=np.int64) * 3_333_333 + 10**9 + 77)
        for stamps, tick in ((sw, 4), (hw, None)):
            rows, pairs, summ = ts_check.check_episode([Stream("/cam", stamps, kind="camera"), j])
            r = rows[0]
            self.assertEqual(r["sw_tick_ms"], tick)
            self.assertEqual(r["T0"]["verdict"], "info")
            self.assertEqual("4 ms tick" in r["T0"]["reason"], bool(tick))
            self.assertEqual(r["T5"]["verdict"], "pass")
        steady = Stream("/cam", np.arange(300, dtype=np.int64) * 40_000_000 + 10**9 + 5_000,
                        kind="camera")                                  # 25 fps: one value only
        self.assertIsNone(ts_check.software_tick_ms(steady))

    def test_bursty_camera(self):
        b = (np.arange(1, 200)[:, None] * 66_666_666 + np.arange(4) * 100_000).ravel()
        cam = Stream("/cam", np.r_[0, b], kind="camera")
        j = Stream("/joint", np.arange(1, 3000, dtype=np.int64) * 4_000_000 + 1234)
        rows, pairs, summ = ts_check.check_episode([cam, j])
        r = rows[0]
        self.assertTrue(r["bursty"])
        self.assertEqual(r["T1"]["verdict"], "pass")            # sequence number is optional
        self.assertIn("bursts", r["T0"]["reason"])
        self.assertEqual(r["T5"]["verdict"], "info")
        self.assertIn("bursts", r["T5"]["reason"])
        self.assertIsNone(r["loss_rate"])                       # no fake 99% loss in the CSV
        self.assertIsNone(r["nominal_fps"])
        self.assertEqual(r["V2"]["verdict"], "review")          # rate not measurable from bursts
        self.assertEqual(r["T4"]["verdict"], "pass")            # 0.1 ms steps are T0, not T4
        self.assertEqual(pairs[0]["T3"]["verdict"], "review")
        # a normal 30 fps camera with jitter is not bursty
        t = np.arange(300, dtype=np.int64) * 33_333_333 + np.random.default_rng(0).integers(0, 2_000_000, 300)
        self.assertEqual(ts_check.is_bursty(Stream("/c", np.sort(t), kind="camera")), 0.0)

    def test_offset_skips_gap_of_reference(self):
        a = np.arange(300, dtype=np.int64) * 10**7              # 100 Hz, 3 s
        b = np.arange(150, dtype=np.int64) * 33_333_333 + 2 * 10**6   # 30 Hz, the ref
        b = b[(b < 10**9) | (b > 25 * 10**8)]                   # 1.5 s gap in the ref
        st = ts_check.pair_offset(Stream("a", a), Stream("b", b))
        self.assertEqual(st["in_gap"], 154)       # a samples inside the ref's gap: not paired
        self.assertEqual(st["n"], 145)
        self.assertLess(st["max_ms"], 20)

    def test_event_stream(self):
        per = Stream("p", np.arange(100, dtype=np.int64) * 10**7)
        ev = Stream("e", np.array([5, 17, 20, 44, 61, 90], dtype=np.int64) * 10**8)
        self.assertFalse(ts_check.is_event_stream(per))
        self.assertTrue(ts_check.is_event_stream(ev))
        rng = np.random.default_rng(3)
        grid = np.arange(2000, dtype=np.int64) * 10**7                    # 100 Hz
        lossy = Stream("l", grid[rng.random(2000) > 0.6])                 # 60 % loss
        self.assertFalse(ts_check.is_event_stream(lossy))
        jit = Stream("j", grid + rng.normal(0, 0.2e7, 2000).astype(np.int64))  # 20 % jitter
        self.assertFalse(ts_check.is_event_stream(jit))
        # annotations snapped to 30 fps frame times (an annotation topic)
        ann = Stream("n", np.cumsum([1, 1, 2, 2, 12, 17, 22, 36, 66, 118, 134]) * 33_000_000)
        self.assertTrue(ts_check.is_event_stream(ann))
        pois = Stream("q", np.cumsum(rng.exponential(1e7, 2000)).astype(np.int64))
        self.assertTrue(ts_check.is_event_stream(pois))
        ev.kind = "camera"
        self.assertFalse(ts_check.is_event_stream(ev))     # cameras are never excused

    def t3(self, fa, fb, off_ms, dur_s=10):
        rng = np.random.default_rng(4)          # 0.1 ms jitter: a perfect grid is synthetic
        na, nb = int(fa * dur_s), int(fb * dur_s)
        a = np.round(EPOCH + np.arange(na) * 1e9 / fa + rng.normal(0, 1e5, na)).astype(np.int64)
        b = np.round(EPOCH + off_ms * 1e6 + np.arange(nb) * 1e9 / fb
                     + rng.normal(0, 1e5, nb)).astype(np.int64)
        _, pairs, _ = ts_check.check_episode([Stream("a", a, kind="camera"),
                                              Stream("b", b, kind="joint")])
        return pairs[0]

    def test_t3_blind_to_constant_offset(self):
        """Documents the limit of the method: a constant offset above blind_ms passes."""
        p = self.t3(30, 30, 20)
        self.assertAlmostEqual(p["blind_ms"], 16.67, places=1)
        self.assertAlmostEqual(p["p95_ms"], 13.33, delta=0.5)       # 33.3 - 20, not 20
        self.assertEqual(p["T3"]["verdict"], "pass")
        self.assertIn("not visible", p["T3"]["note"])
        self.assertLess(self.t3(30, 30, 30)["p95_ms"], 4)           # folded back to 3.3 ms
        p = self.t3(30, 250, 30)
        self.assertAlmostEqual(p["blind_ms"], 2.0, places=1)
        self.assertEqual(p["T3"]["verdict"], "pass")
        p = self.t3(30, 30, 10)                                      # inside the window: seen
        self.assertAlmostEqual(p["p95_ms"], 10.0, delta=0.5)

    def test_t3_too_few_pairs_or_mostly_gap(self):
        self.assertEqual(self.t3(30, 30, 5, dur_s=0.5)["T3"]["verdict"], "review")   # 15 pairs
        rng = np.random.default_rng(5)
        a = np.round(EPOCH + np.arange(300) * 1e9 / 30 + rng.normal(0, 1e5, 300)).astype(np.int64)
        b = np.round(EPOCH + np.arange(2500) * 4e6 + rng.normal(0, 1e5, 2500)).astype(np.int64)
        b = b[(b < EPOCH + 10**9) | (b > EPOCH + 9 * 10**9)]       # 250 Hz b lost 8 s of 10
        # a (300 msgs) is paired against b (500): 80 % of a falls in b's gap
        _, pairs, _ = ts_check.check_episode([Stream("a", a, kind="camera"),
                                              Stream("b", b, kind="joint")])
        self.assertEqual(pairs[0]["T3"]["verdict"], "review")
        self.assertIn("gaps", pairs[0]["T3"]["reason"])


    def test_t3_no_overlap_or_slow_reference(self):
        p = self.t3(30, 30, 100_000)                                # 90 s apart: > 60 s, T2 first
        self.assertIn("different clocks (T2)", p["T3"]["reason"])
        p = self.t3(30, 30, 30_000)                                 # 20 s apart: same clock, no overlap
        self.assertEqual(p["T3"]["verdict"], "review")
        self.assertIn("do not overlap", p["T3"]["reason"])
        self.assertTrue(p["T3"]["hint"])
        p = self.t3(30, 20, 5)                                      # 20 Hz reference: 50 ms
        self.assertEqual(p["T3"]["verdict"], "review")
        self.assertIn("reference period 50.0 ms", p["T3"]["reason"])
        self.assertIn("--reference", p["T3"]["hint"])
        self.assertEqual(self.t3(30, 30, 5)["T3"]["verdict"], "pass")   # 33 ms reference: judged

class TestCommand(unittest.TestCase):
    """The wumai-phyai command: default output folder, and the installed console script
    (skipped when the package is not installed, e.g. when run from this folder only)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(2)
        self.bags = os.path.join(self.tmp.name, "bags")
        os.makedirs(self.bags)
        cam, k = jittered(300, 30, EPOCH, rng)
        write_bag(os.path.join(self.bags, "bad.mcap"),       # 240 px: V1 fails
                  [{"topic": "/cam", "type": "image", "stamps": cam, "seq": k, "h": 240, "w": 320}])
        self.env = {k: v for k, v in os.environ.items() if k != "PHYAI_DATA"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_out_is_cwd(self):
        cwd, old = os.getcwd(), os.environ.pop("PHYAI_DATA", None)
        try:
            os.chdir(self.tmp.name)
            with redirect_stdout(io.StringIO()):
                rc = cli.main(["check", self.bags])
        finally:
            os.chdir(cwd)
            if old is not None:
                os.environ["PHYAI_DATA"] = old
        self.assertEqual(rc, 1)
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "ts_check", "ts_summary.csv")))

    def test_usage(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main([]), 2)
            self.assertEqual(cli.main(["nope"]), 2)

    def test_empty_folder(self):
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), \
                redirect_stderr(err):
            self.assertEqual(cli.main(["check", d, "--out", os.path.join(d, "o")]), 2)
            self.assertEqual(cli.main(["check", os.path.join(d, "missing"), "--out",
                                       os.path.join(d, "o")]), 2)
        self.assertIn("no recording found", err.getvalue())
        self.assertIn("not found", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    @unittest.skipUnless(shutil.which("wumai-phyai"), "wumai-phyai not installed")
    def test_installed_command(self):
        r = subprocess.run(["wumai-phyai", "check", self.bags], cwd=self.tmp.name, env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("V1: 1 fail", r.stdout)
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "ts_check", "ts_streams.csv")))


class TestNominalFps(unittest.TestCase):
    """V2 declared rate from a user yaml (--nominal-fps): MCAP and ROS 2 bags declare none."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(5)
        self.bags = os.path.join(self.tmp.name, "bags")
        os.makedirs(self.bags)
        cam, k = jittered(300, 30, EPOCH, rng)
        write_bag(os.path.join(self.bags, "ep.mcap"),
                  [{"topic": "/cam_left/image_raw", "type": "image", "stamps": cam, "seq": k},
                   {"topic": "/cam_right/image_raw", "type": "image", "stamps": cam, "seq": k}])

    def tearDown(self):
        self.tmp.cleanup()

    def yaml(self, text):
        p = os.path.join(self.tmp.name, "fps.yaml")
        with open(p, "w") as f:
            f.write(text)
        return p

    def v2(self, nominal):
        out = os.path.join(self.tmp.name, "out")
        ds = check_timestamps.run_check(self.bags, out, nominal=nominal)
        return {f.target: f for f in ds.results[0].of("V2")}, ds

    def test_without_yaml_measured_rate(self):
        v, ds = self.v2(None)
        self.assertEqual(v["/cam_left/image_raw"].verdict, "pass")
        self.assertRegex(v["/cam_left/image_raw"].note, r"^pass; no declared rate: checked at 30 fps, the common rate nearest the measured 29\.\d+ fps$")
        self.assertNotIn("nominal_fps_file", ds.params)

    def test_yaml_declares_rate(self):
        # exact name wins over the pattern; the pattern fills the other camera
        p = self.yaml("nominal_fps:\n  \"/cam_*\": 25\n  /cam_left/image_raw: 30\n")
        v, ds = self.v2(p)
        self.assertEqual(v["/cam_left/image_raw"].verdict, "pass")
        self.assertFalse(v["/cam_left/image_raw"].note)
        self.assertEqual(v["/cam_right/image_raw"].verdict, "fail")
        self.assertIn("declared 25 fps < 30", v["/cam_right/image_raw"].reason)
        self.assertEqual(ds.params["nominal_fps_file"], "fps.yaml")

    def test_top_level_mapping_and_no_match(self):
        v, _ = self.v2(self.yaml("/other: 30\n"))
        self.assertRegex(v["/cam_left/image_raw"].note, r"^pass; no declared rate: checked at 30 fps, the common rate nearest the measured 29\.\d+ fps$")

    def test_data_declared_rate_comes_first(self):
        rec = Recording(name="ep", source="x", streams=[
            Stream("/cam", np.arange(10, dtype=np.int64), kind="camera", nominal_fps=30.0),
            Stream("/cam2", np.arange(10, dtype=np.int64), kind="camera")])
        filled = check_timestamps.apply_nominal_fps(rec, [("/cam*", 15.0)])
        self.assertEqual(filled, ["/cam2"])
        self.assertEqual([s.nominal_fps for s in rec.streams], [30.0, 15.0])

    def test_bad_yaml(self):
        for text in ("/cam: 0\n", "/cam: -5\n", "/cam: abc\n", "/cam: true\n",
                     "- 30\n", "", "a: [1\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                check_timestamps.load_nominal_fps(self.yaml(text))

    def test_cli_option(self):
        out = os.path.join(self.tmp.name, "out")
        with redirect_stdout(io.StringIO()) as so:
            rc = cli.main(["check", self.bags, "--out", out,
                           "--nominal-fps", self.yaml("/cam_*: 25\n")])
        self.assertEqual(rc, 1)
        self.assertIn("V2: 1 fail", so.getvalue())
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as se:
            rc = cli.main(["check", self.bags, "--out", out,
                           "--nominal-fps", os.path.join(self.tmp.name, "missing.yaml")])
        self.assertEqual(rc, 2)
        self.assertIn("--nominal-fps", se.getvalue())


class TestEstimatedFps(unittest.TestCase):
    """No declared rate: the nearest standard rate within 3 % is used for T5 and V2."""

    def test_estimate_fps(self):
        self.assertEqual(ts_check.estimate_fps(29.895), 30)
        self.assertEqual(ts_check.estimate_fps(30.4), 30)
        self.assertEqual(ts_check.estimate_fps(14.8), 15)
        self.assertEqual(ts_check.estimate_fps(199.0), 200)
        self.assertEqual(ts_check.estimate_fps(59.9), 60)
        self.assertEqual(ts_check.estimate_fps(23.9), 24)
        self.assertIsNone(ts_check.estimate_fps(37.0))
        self.assertIsNone(ts_check.estimate_fps(None))
        self.assertIsNone(ts_check.estimate_fps(0))

    def check(self, stamps, kind="camera", nominal=None):
        rec = Recording(name="ep", source="x", streams=[
            Stream("/s", np.asarray(stamps, dtype=np.int64), kind=kind, nominal_fps=nominal)])
        return {f.check: f for f in ts_check.check_recording(rec).of(target="/s")}

    def test_slow_clock_counts_loss_against_estimate(self):
        rng = np.random.default_rng(3)
        # 32 fps measured: 30 is 6 % away, no estimate, measured rate as before
        f = self.check(jittered(300, 32, EPOCH, rng)[0])
        self.assertNotIn("common rate", f["T5"].note + f["T5"].reason)
        # 29.85 fps measured -> checked as the common 30 (not NTSC 29.97); the note gives both
        f = self.check(jittered(300, 29.85, EPOCH, rng)[0])
        self.assertIn("checked at 30 fps, the common rate nearest the measured 29.8", f["T5"].note)
        self.assertEqual(f["T5"].verdict, "pass")  # steady spacing: no gaps, no false loss
        self.assertIn("checked at 30 fps", f["V2"].note)

    def test_estimate_finds_drops(self):
        # 30 fps with every 10th frame missing: loss counted against 30
        st, _ = jittered(600, 30, EPOCH, np.random.default_rng(4), drop=range(5, 600, 10))
        f = self.check(st)
        self.assertEqual(f["T5"].verdict, "fail")
        self.assertIn("checked at 30 fps", f["T5"].reason)

    def test_declared_rate_is_not_estimated(self):
        f = self.check(np.arange(300) * 33_333_333, nominal=30.0)
        self.assertNotIn("common rate", f["T5"].note + f["T5"].reason + f["V2"].note)


class TestContentChecks(unittest.TestCase):
    """V1 without a size, F1, Q1, and the dataset checks C1 and M3 (refactor step 3)."""

    def cam(self, **kw):
        return Stream("cam", np.arange(10, dtype=np.int64) * 33_000_000, kind="camera", **kw)

    def test_v1_unknown_size_is_info(self):
        self.assertEqual(ts_check._v1(self.cam())["verdict"], "info")
        self.assertEqual(ts_check._v1(self.cam(height=480, width=640))["verdict"], "pass")
        self.assertEqual(ts_check._v1(self.cam(height=120, width=160))["verdict"], "fail")
        v = ts_check._v1(self.cam(height=480, width=640, size_source="user yaml"))
        self.assertEqual((v["verdict"], v["note"]), ("pass", "from user yaml"))

    def test_v2_cases(self):
        """Every V2 branch of the V2 rule, on the summary dict _v2 reads."""
        v2 = lambda dec, mea, eff=None, bursty=False: ts_check._v2(
            {"declared_fps": dec, "measured_fps": mea, "effective_fps": eff, "bursty": bursty})
        cases = [
            ((30, 30.0, 30.0), "pass", None),
            ((25, 25.0), "fail", "declared 25 fps < 30"),
            ((30, 30.0, None, True), "review", "bursts"),
            ((30, None), "review", "cannot be measured"),
            ((30, 30.0, 20.0), "fail", "effective 20.00 fps"),
            ((30, 25.0, 25.0), "review", "measured 25.00 fps"),
            ((None, 30.0, 30.0), "pass", None),
            ((None, 25.0, 25.0), "fail", "no declared rate"),
        ]
        for args, verdict, text in cases:
            with self.subTest(args):
                v = v2(*args)
                self.assertEqual(v["verdict"], verdict, v.get("reason"))
                if text:
                    self.assertIn(text, v["reason"])
                if verdict == "review":
                    self.assertTrue(v["hint"])
        self.assertEqual(v2(None, 30.0, 30.0)["note"], "pass (measured, no declared rate)")

    def test_f1(self):
        self.assertEqual(ts_check._f1(self.cam())["verdict"], "info")
        v = ts_check._f1(self.cam(fields={"a": (0, 100), "b": (3, 100), "c": (100, 100)}))
        self.assertEqual(v["verdict"], "pass")
        self.assertIn("c", v["note"])
        v = ts_check._f1(self.cam(fields={"a": (0, 100), "b": (6, 100)}))
        self.assertEqual(v["verdict"], "fail")
        self.assertEqual(v["values"]["worst_field"], "b")
        self.assertEqual(v["count"], 6)

    def test_q1(self):
        self.assertEqual(ts_check._q1(self.cam(), {"repeated": 0})["verdict"], "info")
        self.assertEqual(ts_check._q1(self.cam(frozen=0), {"repeated": 0})["verdict"], "pass")
        self.assertEqual(ts_check._q1(self.cam(frozen=2), {"repeated": 0})["verdict"], "review")
        self.assertEqual(ts_check._q1(self.cam(), {"repeated": 1})["verdict"], "review")

    def test_check_episode_adds_f1_q1(self):
        rows, _, _ = ts_check.check_episode([self.cam(frozen=0, fields={"a": (0, 10)})])
        self.assertEqual(rows[0]["F1"]["verdict"], "pass")
        self.assertEqual(rows[0]["Q1"]["verdict"], "pass")

    def rec(self, name, uid, h=480, enc="jpeg"):
        return Recording(name, "mcap", streams=[self.cam(height=h, width=640, encoding=enc)],
                         meta={"uid": uid, "uid_source": "metadata"})

    def test_summarize(self):
        sm = ts_check.summarize(self.rec("a", "1"))
        self.assertEqual(sm["signatures"]["cam"], "jpeg||480x640")
        self.assertEqual(sm["uid"], "1")

    def verdicts(self, recs):
        return {f.check: f.verdict for f in ts_check.check_dataset([ts_check.summarize(r) for r in recs])}

    def test_c1_m3(self):
        self.assertEqual(self.verdicts([self.rec("a", "1")]), {"C1": "info", "M3": "pass"})
        self.assertEqual(self.verdicts([self.rec("a", "1"), self.rec("b", "2")]),
                         {"C1": "pass", "M3": "pass"})
        v = self.verdicts([self.rec("a", "1"), self.rec("b", "1", h=720), self.rec("c", "3")])
        self.assertEqual(v, {"C1": "fail", "M3": "fail"})
        self.assertEqual(self.verdicts([self.rec("a", None), self.rec("b", None)])["M3"], "info")

    def test_c1_type_fields_dtype(self):
        """C1 (6.2.1 b, 8.2 c): message type / encoding, field names and dtype must match too."""
        same = lambda **kw: Recording("x", "mcap", streams=[self.cam(height=480, width=640, **kw)],
                                      meta={"uid": None})
        cases = [  # (first, second) differ in one part of the signature only
            (dict(encoding="jpeg"), dict(encoding="png")),
            (dict(encoding="jpeg", fields={"a": (0, 10), "b": (0, 10)}),
             dict(encoding="jpeg", fields={"a": (0, 10), "c": (0, 10)})),
            (dict(encoding="hdf5:state:float32[14]"), dict(encoding="hdf5:state:float64[14]")),
        ]
        for a, b in cases:
            self.assertEqual(self.verdicts([same(**a), same(**a)])["C1"], "pass", a)
            self.assertEqual(self.verdicts([same(**a), same(**b)])["C1"], "fail", (a, b))

    def test_image_size(self):
        png = b"\x89PNG\r\n\x1a\n" + b"\0\0\0\rIHDR" + struct.pack(">II", 640, 480)
        self.assertEqual(mcap_reader.image_size(png), (480, 640, "png-ihdr"))
        app0 = b"\xff\xe0" + struct.pack(">H", 4) + b"JF"
        sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 720, 1280, 3)
        self.assertEqual(mcap_reader.image_size(b"\xff\xd8" + app0 + sof), (720, 1280, "jpeg-sof"))
        self.assertIsNone(mcap_reader.image_size(b"not an image"))


def _st(name, kind="other", **kw):
    return Stream(name, np.arange(10, dtype=np.int64) * 33_000_000, kind=kind, **kw)


def _good_cam(**kw):
    a = dict(height=480, width=640, intrinsics=True, nominal_fps=30.0, frames={"": "cam_link"})
    a.update(kw)
    return _st("/cam", "camera", **a)


def _good_joint(**kw):
    a = dict(nominal_fps=100.0, units={"": "rad"}, frames={"": "base_link"},
             fields={"position": (0, 10)}, dims={"position": (2, ["j1", "j2"])})
    a.update(kw)
    return _st("/joints", "joint", **a)


SCENE = {"scene_id": "s01", "scene_type": "kitchen", "scene_name": "lab"}


def _sm(name="ep0", streams=None, **meta):
    meta.setdefault("scene", dict(SCENE))
    rec = Recording(name, "mcap", streams=streams if streams is not None else
                    [_good_cam(), _good_joint()], meta=meta)
    return ts_check.summarize(rec)


class TestMetadataChecks(unittest.TestCase):
    """U1, M1, M2, M4 and F1 across the dataset (README, "What it checks"): a pass, review and
    fail sample for every sub-rule, on summaries built from synthetic Recordings."""

    def m(self, sms):
        return {f.check: f for f in ts_check.check_metadata(sms)}

    def u1(self, sms):
        (f,) = ts_check.check_units(sms)
        return f

    # ---- F1 across the dataset
    def f1(self, fields_per_rec):
        recs = [Recording(f"ep{i}", "mcap", streams=[_st("/j", fields=fl)])
                for i, fl in enumerate(fields_per_rec)]
        results = [ts_check.check_recording(r) for r in recs]
        ts_check.f1_dataset(results, [ts_check.summarize(r) for r in recs])
        return [next(f for f in r.findings if f.check == "F1") for r in results]

    def test_f1_lost_field_fails(self):
        a, b = self.f1([{"x": (0, 10), "y": (0, 10)}, {"x": (0, 10), "y": (10, 10)}])
        self.assertEqual(a.verdict, "pass")
        self.assertEqual(b.verdict, "fail")
        self.assertIn("y: empty in this recording, other 1 recordings have values", b.reason)
        self.assertEqual(b.values["lost"], 1)

    def test_f1_empty_everywhere_is_not_recorded(self):
        for f in self.f1([{"x": (0, 10), "y": (10, 10)}, {"x": (0, 10), "y": (10, 10)}]):
            self.assertEqual(f.verdict, "pass")
            self.assertIn("not recorded (empty in all recordings): y", f.note)

    def test_f1_single_recording(self):
        (f,) = self.f1([{"x": (0, 10), "y": (10, 10)}])
        self.assertEqual(f.verdict, "pass")
        self.assertIn("not recorded", f.note)
        self.assertIn("only 1 recording: judged from it alone", f.note)

    def test_f1_partial_missing_still_rate_limited(self):
        a, b = self.f1([{"x": (0, 10)}, {"x": (5, 10)}])
        self.assertEqual(a.verdict, "pass")
        self.assertEqual(b.verdict, "fail")
        self.assertIn("empty / NaN", b.reason)

    # ---- U1
    def test_u1_cases(self):
        j = lambda u: _good_joint(units={"": u})
        self.assertEqual(self.u1([_sm()]).verdict, "info")                      # < 2 recordings
        self.assertEqual(self.u1([_sm("a"), _sm("b")]).verdict, "pass")
        bad = self.u1([_sm("a"), _sm("b"), _sm("c", [_good_cam(), j("deg")])])
        self.assertEqual(bad.verdict, "fail")
        self.assertEqual(bad.values, {"fields": 1, "common": "rad"})
        self.assertIn("c has 'deg'", bad.reason)
        rep = self.u1([_sm(n, [_good_cam(), j(ts_check.REP103)]) for n in "ab"])
        self.assertEqual(rep.verdict, "pass")
        self.assertIn("REP 103", rep.note)
        none = self.u1([_sm(n, [_good_cam(), _good_joint(units={})]) for n in "ab"])
        self.assertEqual(none.verdict, "info")

    def test_u1_per_group(self):
        g = lambda u: _good_joint(units={"state": "rad", "effort": u})
        self.assertEqual(self.u1([_sm("a", [g("N*m")]), _sm("b", [g("N*m")])]).verdict, "pass")
        f = self.u1([_sm("a", [g("N*m")]), _sm("b", [g("A")])])
        self.assertEqual(f.verdict, "fail")
        self.assertIn("/joints:effort", f.reason)

    # ---- M1
    def test_m1_pass_and_info(self):
        self.assertEqual(self.m([_sm()])["M1"].verdict, "pass")
        self.assertEqual({f.verdict for f in ts_check.check_metadata([])}, {"info"})

    def test_m1_each_missing_item_is_review(self):
        cases = {"camera resolution": [_good_cam(height=None), _good_joint()],
                 "camera intrinsics": [_good_cam(intrinsics=None), _good_joint()],
                 "camera frame rate": [_good_cam(nominal_fps=None), _good_joint()],
                 "joint collection frequency": [_good_cam(), _good_joint(nominal_fps=None)]}
        for item, streams in cases.items():
            with self.subTest(item=item):
                f = self.m([_sm("a", streams)])["M1"]
                self.assertEqual(f.verdict, "review")
                self.assertIn(item, f.reason)
                self.assertTrue(f.hint)
        f = self.m([_sm("a", scene={"scene_id": "s", "scene_type": "", "scene_name": "x"})])["M1"]
        self.assertEqual(f.verdict, "review")
        self.assertIn("scene_type", f.reason)
        f = self.m([_sm("a", scene={})])["M1"]
        self.assertEqual(f.count, 3)

    def test_m1_collect_fps_covers_joints_and_notes(self):
        f = self.m([_sm("a", [_good_cam(), _good_joint(nominal_fps=None)], collect_fps=30)])["M1"]
        self.assertEqual(f.verdict, "pass")
        f = self.m([_sm("a", scene={**SCENE, "lighting": "led"},
                        from_yaml=["scene:scene_id", "units:/joints"])])["M1"]
        self.assertEqual(f.verdict, "pass")
        self.assertIn("environment also declares: lighting", f.note)
        self.assertIn("from user yaml: scene:scene_id", f.note)
        self.assertNotIn("units:", f.note)

    # ---- M2
    def test_m2_cases(self):
        self.assertEqual(self.m([_sm()])["M2"].verdict, "pass")
        f = self.m([_sm("a", [_good_cam(), _good_joint(), _good_joint()])])["M2"]
        self.assertEqual(f.verdict, "fail")
        self.assertIn("stream name /joints used twice in a", f.reason)
        f = self.m([_sm("a", [_good_joint(dims={"position": (2, ["j1", "j1"])})])])["M2"]
        self.assertEqual(f.verdict, "fail")
        self.assertIn("dim name position 'j1' repeated", f.reason)
        f = self.m([_sm("a", [_good_joint(dims={"position": (7, None)})])])["M2"]
        self.assertEqual(f.verdict, "review")
        self.assertIn("position (7 dims)", f.reason)
        self.assertTrue(f.hint)
        # a scalar needs no dim name
        self.assertEqual(self.m([_sm("a", [_good_joint(dims={"g": (1, None)})])])["M2"].verdict, "pass")

    def test_m2_a1_files_note(self):
        self.assertEqual(self.m([_sm()])["M2"].note, "")              # format without folder files
        f = self.m([_sm(a1_files=["scene_info.json"])])["M2"]
        self.assertIn("Table A.1 files present: scene_info.json", f.note)
        self.assertIn("missing: commit.yaml", f.note)

    # ---- M4
    def test_m4_cases(self):
        self.assertEqual(self.m([_sm()])["M4"].verdict, "pass")
        f = self.m([_sm("a", [_good_cam(frames={"": ""}), _good_joint()])])["M4"]
        self.assertEqual(f.verdict, "review")
        self.assertEqual(f.values, {"no_frame": 1, "no_unit": 0})
        self.assertIn("no frame for 1: /cam", f.reason)
        f = self.m([_sm("a", [_good_cam(), _good_joint(units={})])])["M4"]
        self.assertEqual(f.values, {"no_frame": 0, "no_unit": 1})
        f = self.m([_sm("a", [_good_cam(), _good_joint(units={"state": "rad", "effort": " "})])])["M4"]
        self.assertIn("/joints:effort", f.reason)
        # camera needs no unit; a stream with no fields and no type is not asked for one
        self.assertEqual(self.m([_sm("a", [_good_cam(), _st("/x")])])["M4"].verdict, "pass")

    def test_m4_coordinate_and_rep103(self):
        no_fr = [_good_cam(frames={"": ""}), _good_joint(frames={"": ""})]
        self.assertEqual(self.m([_sm("a", no_fr, coordinate={"base": "x"})])["M4"].verdict, "pass")
        self.assertEqual(self.m([_sm("a", no_fr, coordinate={})])["M4"].verdict, "review")
        f = self.m([_sm("a", [_good_joint(units={"": ts_check.REP103}, msg_type="sensor_msgs/msg/Imu")],
                        from_yaml=["frame_id:/joints"])])["M4"]
        self.assertEqual(f.verdict, "pass")
        self.assertIn("REP 103", f.note)
        self.assertIn("from user yaml: frame_id:/joints", f.note)

    def test_present(self):
        for x in (None, False, "", "  ", 0, 0.0, [], {}, [0, 0], {"a": ""}):
            self.assertFalse(ts_check._present(x), x)
        for x in ("a", 1, 2.5, [0, 1], {"a": "b"}, True):
            self.assertTrue(ts_check._present(x), x)


class TestDeclareYaml(unittest.TestCase):
    """--declare: what the user declares for data that carries no such metadata."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def yaml(self, text, name="d.yaml"):
        p = os.path.join(self.tmp.name, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    GOOD = ("nominal_fps: {\"/cam*\": 30}\nresolution: {\"/cam*\": 640x480}\nintrinsics: {\"/cam*\": true}\n"
            "frame_id: {\"/imu\": imu_link, \"/cam*\": cam_link}\n"
            "units: {\"/imu\": \"m/s^2\", \"/j:effort\": \"N*m\", \"/j\": rad}\n"
            "scene: {scene_id: s01, scene_type: kitchen, scene_name: lab}\n")

    def test_load_good(self):
        d = check_timestamps.load_declare(self.yaml(self.GOOD))
        self.assertEqual(d["nominal_fps"], [("/cam*", 30.0)])
        self.assertEqual(d["intrinsics"], [("/cam*", True)])
        self.assertEqual(d["resolution"], [("/cam*", (640, 480))])
        for text in ("resolution: {a: [1280, 720]}\n", "resolution: {a: 1280 X 720}\n"):
            self.assertEqual(check_timestamps.load_declare(self.yaml(text))["resolution"][0][1],
                             (1280, 720))
        self.assertEqual(d["scene"]["scene_id"], "s01")
        self.assertIn(("/j:effort", "N*m"), d["units"])

    def test_load_bad(self):
        for text in ("", "- 1\n", "fps: {a: 1}\n", "units: [a]\n", "nominal_fps: {a: 0}\n",
                     "nominal_fps: {a: true}\n", "intrinsics: {a: yes please}\n",
                     "frame_id: {a: \"\"}\n", "units: {a: [m]}\n", "units: {a: [1\n",
                     "resolution: {a: big}\n", "resolution: {a: [0, 480]}\n",
                     "resolution: {a: 640}\n", "resolution: {a: [640.5, 480]}\n",
                     "resolution: {a: 640x480x3}\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                check_timestamps.load_declare(self.yaml(text))

    def test_apply_fills_only_empty(self):
        d = check_timestamps.load_declare(self.yaml(self.GOOD))
        rec = Recording("ep", "mcap", meta={"scene": {"scene_id": "mine"}}, streams=[
            _st("/cam", "camera", nominal_fps=15.0, intrinsics=True, frames={"": ""},
                width=320, height=240, size_source="jpeg-sof"),
            _st("/cam2", "camera", frames={"": "own"}),
            _st("/imu", units={"": ts_check.REP103}),
            _st("/j", "joint", units={"state": "", "effort": ""})])
        filled = check_timestamps.apply_declare(rec, d)
        cam, cam2, imu, j = rec.streams
        self.assertEqual((cam.nominal_fps, cam.intrinsics, cam.frames), (15.0, True, {"": "cam_link"}))
        self.assertEqual((cam2.nominal_fps, cam2.intrinsics, cam2.frames), (30.0, True, {"": "own"}))
        self.assertEqual((cam.width, cam.height, cam.size_source), (320, 240, "jpeg-sof"))
        self.assertEqual((cam2.width, cam2.height, cam2.size_source), (640, 480, "user yaml"))
        self.assertEqual(imu.units, {"": ts_check.REP103})          # data wins
        self.assertEqual(imu.frames, {"": "imu_link"})
        self.assertEqual(j.units, {"state": "rad", "effort": "N*m"})  # group key before plain key
        self.assertEqual(rec.meta["scene"]["scene_id"], "mine")
        self.assertEqual(rec.meta["scene"]["scene_type"], "kitchen")
        self.assertEqual(rec.meta["from_yaml"], filled)
        for item in ("nominal_fps:/cam2", "resolution:/cam2", "intrinsics:/cam2", "frame_id:/cam", "units:/j",
                     "scene:scene_type"):
            self.assertIn(item, filled)
        for item in ("nominal_fps:/cam", "resolution:/cam", "intrinsics:/cam", "frame_id:/cam2", "units:/imu",
                     "scene:scene_id"):
            self.assertNotIn(item, filled)

    def test_exact_key_before_pattern(self):
        self.assertEqual(check_timestamps._match([("/c*", 1), ("/cam", 2)], "/cam"), 2)
        self.assertEqual(check_timestamps._match([("/c*", 1), ("/*", 3)], "/cam"), 1)
        self.assertIsNone(check_timestamps._match([("/x", 1)], "/cam"))

    def test_run_check_and_cli(self):
        rng = np.random.default_rng(3)
        bags = os.path.join(self.tmp.name, "bags")
        os.makedirs(bags)
        cam, k = jittered(150, 30, EPOCH, rng)
        for n in ("a", "b"):
            write_bag(os.path.join(bags, f"{n}.mcap"),
                      [{"topic": "/cam/image_raw", "type": "image", "stamps": cam, "seq": k}])
        out = os.path.join(self.tmp.name, "out")
        ds = check_timestamps.run_check(bags, out, declare=self.yaml(self.GOOD))
        got = {f.check: f for f in ds.findings}
        for c in ("C1", "U1", "M1", "M2", "M3", "M4"):
            self.assertIn(c, got)
        self.assertEqual(ds.params["declare_file"], "d.yaml")
        self.assertIn("from user yaml", got["M1"].note)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as se:
            rc = cli.main(["check", bags, "--out", out, "--declare", self.yaml("bad: 1\n", "b.yaml")])
        self.assertEqual(rc, 2)
        self.assertIn("--declare", se.getvalue())


if __name__ == "__main__":
    unittest.main()
