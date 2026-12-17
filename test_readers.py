"""Contract test for interface one: every reader yields Recordings
whose streams hold int64 nanosecond stamps, and check_recording gives the same verdicts
as check_episode.  python -m unittest test_readers
"""

import os
import tempfile
import types
import unittest

import numpy as np

import agibot
import db3_reader
import lerobot_reader
import make_mcap_fixtures
import mcap_reader
import readers
import ts_check
from recording import Recording
from result import RecordingResult


def assert_recording(tc, rec, source):
    tc.assertIsInstance(rec, Recording)
    tc.assertEqual(rec.source, source)
    tc.assertTrue(rec.name)
    tc.assertIsInstance(rec.skipped, dict)
    for s in rec.streams:
        tc.assertEqual(s.stamps_ns.dtype, np.int64, s.name)
        for arr in (s.seq, s.recv_ns):
            if arr is not None:
                tc.assertEqual(len(arr), len(s.stamps_ns), s.name)
        tc.assertIn(s.stamp_source, ("header", "log_time", "synthetic", "container", ""))


class TestNoData(unittest.TestCase):
    def test_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(readers.NoDataError, "no recording found"):
                readers.detect(d)
            junk = os.path.join(d, "notes.txt")
            open(junk, "w").close()
            with self.assertRaisesRegex(readers.NoDataError, "not a recording"):
                readers.detect(junk)
            for missing in (os.path.join(d, "nope"), "nope", "./a/b"):
                with self.assertRaisesRegex(readers.NoDataError, "not found"):
                    readers.detect(missing)
        # Hub ids (org/name, also deeper) still go to the LeRobot reader
        self.assertEqual(readers.detect("someone/some_dataset"), "lerobot")
        self.assertEqual(readers.detect("org/name/sub"), "lerobot")


class TestMcapReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        make_mcap_fixtures.make(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_detect(self):
        self.assertEqual(readers.detect(self.tmp.name), "mcap")
        one = os.path.join(self.tmp.name, "clean.mcap")
        self.assertEqual(readers.detect(one), "mcap")

    def test_recordings(self):
        recs = list(readers.episodes(self.tmp.name))
        self.assertEqual(len(recs), len(make_mcap_fixtures.FIXTURES))
        for rec in recs:
            assert_recording(self, rec, "mcap")
        self.assertEqual(len(list(readers.episodes(self.tmp.name, max_episodes=2))), 2)

    def test_result_matches_check_episode(self):
        for rec in readers.episodes(self.tmp.name):
            _, _, summary = ts_check.check_episode(rec.streams)
            res = ts_check.check_recording(rec)
            self.assertIsInstance(res, RecordingResult)
            for c, v in summary.items():
                if c in ("reference", "event_streams"):
                    continue
                self.assertEqual(res.worst(c).verdict, v["verdict"], f"{rec.name} {c}")
            for row in res.streams:  # verdicts live in findings only
                self.assertFalse(set(row) & {"T0", "T1", "T4", "T5", "V1", "V2"})


def mcap_to_db3(mcap_path, bag_dir, definitions=False, zstd_topic=None):
    """Copy the CDR bytes of an MCAP file into a rosbag2 sqlite3 bag (Humble layout,
    plus the Jazzy message_definitions table if definitions)."""
    import sqlite3
    from mcap.reader import make_reader
    os.makedirs(bag_dir, exist_ok=True)
    con = sqlite3.connect(os.path.join(bag_dir, os.path.basename(bag_dir) + "_0.db3"))
    con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT, "
                "serialization_format TEXT, offered_qos_profiles TEXT)")
    con.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, "
                "timestamp INTEGER, data BLOB)")
    if definitions:
        con.execute("CREATE TABLE message_definitions(id INTEGER PRIMARY KEY, "
                    "topic_type TEXT, encoding TEXT, encoded_message_definition TEXT, "
                    "type_description_hash TEXT)")
    ids, defs = {}, {}
    with open(mcap_path, "rb") as f:
        for schema, ch, msg in make_reader(f).iter_messages(log_time_order=False):
            if ch.topic not in ids:
                ids[ch.topic] = len(ids) + 1
                con.execute("INSERT INTO topics VALUES (?,?,?,?,?)",
                            (ids[ch.topic], ch.topic, schema.name, "cdr", ""))
                defs[schema.name] = schema.data.decode()
            data = msg.data
            if ch.topic == zstd_topic:
                data = db3_reader.ZSTD_MAGIC + data
            con.execute("INSERT INTO messages(topic_id, timestamp, data) VALUES (?,?,?)",
                        (ids[ch.topic], msg.log_time, data))
    if definitions:
        con.executemany("INSERT INTO message_definitions(topic_type, encoding, "
                        "encoded_message_definition) VALUES (?,?,?)",
                        [(t, "ros2msg", d) for t, d in defs.items()])
    con.commit()
    con.close()


class TestDb3Reader(unittest.TestCase):
    """The MCAP fault fixtures copied into .db3 bags must read and judge the same."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.mcap = os.path.join(cls.tmp.name, "mcap")
        cls.db3 = os.path.join(cls.tmp.name, "db3")
        make_mcap_fixtures.make(cls.mcap)
        for i, name in enumerate(make_mcap_fixtures.FIXTURES):
            mcap_to_db3(os.path.join(cls.mcap, name + ".mcap"),
                        os.path.join(cls.db3, name), definitions=bool(i % 2))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_detect(self):
        self.assertEqual(readers.detect(self.db3), "db3")
        bag = os.path.join(self.db3, "clean")
        self.assertEqual(readers.detect(bag), "db3")
        self.assertEqual(readers.detect(os.path.join(bag, "clean_0.db3")), "db3")
        self.assertEqual(len(list(readers.episodes(bag))), 1)

    def test_locked_file_still_reads(self):
        # stands in for a network share that refuses SQLite's locks
        import sqlite3, db3_reader
        path = os.path.join(self.db3, "clean", "clean_0.db3")
        holder = sqlite3.connect(path)
        holder.execute("BEGIN EXCLUSIVE")
        try:
            con = db3_reader._connect(path)
            self.assertGreater(len(db3_reader._tables(con)), 0)
            con.close()
        finally:
            holder.rollback()
            holder.close()

    def test_same_as_mcap(self):
        recs = {r.name: r for r in readers.episodes(self.db3)}
        self.assertEqual(set(recs), set(make_mcap_fixtures.FIXTURES))
        for m in readers.episodes(self.mcap):
            name = m.name.removesuffix(".mcap")
            d = recs[name]
            assert_recording(self, d, "db3")
            self.assertEqual(set(d.skipped), set(m.skipped), name)
            ms = {s.name: s for s in m.streams}
            self.assertEqual([s.name for s in d.streams], [s.name for s in m.streams])
            for s in d.streams:
                t = ms[s.name]
                np.testing.assert_array_equal(s.stamps_ns, t.stamps_ns)
                np.testing.assert_array_equal(s.recv_ns, t.recv_ns)
                self.assertEqual((s.height, s.width, s.stamp_source),
                                 (t.height, t.width, t.stamp_source), f"{name} {s.name}")
            rd, rm = ts_check.check_recording(d), ts_check.check_recording(m)
            for c in make_mcap_fixtures.CHECKS:
                self.assertEqual(rd.worst(c).verdict, rm.worst(c).verdict, f"{name} {c}")
            self.assertEqual(d.meta["uid_source"], "content")

    def test_unknown_type_and_compressed(self):
        bag = os.path.join(self.tmp.name, "odd")
        mcap_to_db3(os.path.join(self.mcap, "clean.mcap"), bag, zstd_topic="/follower/joint_states")
        import sqlite3
        con = sqlite3.connect(os.path.join(bag, "odd_0.db3"))
        con.execute("UPDATE topics SET type='my_msgs/msg/Custom' WHERE id=1")
        con.commit()
        con.close()
        (rec,) = readers.episodes(bag)
        reasons = " ".join(rec.skipped.values())
        self.assertIn("Humble", reasons)
        self.assertIn("decompress", reasons)


class TestMcapMetadataUid(unittest.TestCase):
    def test_uid_from_metadata(self):
        from mcap.writer import Writer
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.mcap")
            with open(p, "wb") as f:
                w = Writer(f)
                w.start()
                w.add_metadata("info", {"uid": "abc"})
                w.finish()
            (rec,) = mcap_reader.episodes(p)
            self.assertEqual((rec.meta["uid"], rec.meta["uid_source"]), ("abc", "metadata"))


class TestMcapCameraInfoSize(unittest.TestCase):
    """V1 (6.1.3 d): a CompressedImage whose bytes give no size takes it from CameraInfo."""

    def write(self, path, info_hw):
        from mcap_ros2.writer import Writer
        deps = make_mcap_fixtures.DEPS
        with open(path, "wb") as f:
            w = Writer(f)
            img = w.register_msgdef("sensor_msgs/msg/CompressedImage",
                                    "std_msgs/Header header\nstring format\nuint8[] data" + deps)
            info = w.register_msgdef("sensor_msgs/msg/CameraInfo",
                                     "std_msgs/Header header\nuint32 height\nuint32 width" + deps)
            for i in range(30):
                t = make_mcap_fixtures.EPOCH + i * 33_333_333
                hdr = {"stamp": {"sec": t // 10**9, "nanosec": t % 10**9}, "frame_id": "cam"}
                w.write_message("/cam/image_raw/compressed", img,
                                {"header": hdr, "format": "jpeg", "data": b"not a jpeg"},
                                log_time=t + 2_000_000, publish_time=t + 2_000_000, sequence=i)
                w.write_message("/cam/image_raw/camera_info", info,
                                {"header": hdr, "height": info_hw[0], "width": info_hw[1]},
                                log_time=t + 2_000_000, publish_time=t + 2_000_000, sequence=i)
            w.finish()

    def test_size_from_camera_info(self):
        for hw, verdict in (((720, 1280), "pass"), ((120, 160), "fail")):
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "c.mcap")
                self.write(p, hw)
                (rec,) = mcap_reader.episodes(p)
                cams = [s for s in rec.streams if s.kind == "camera"]
                self.assertEqual(len(cams), 1)
                self.assertEqual((cams[0].height, cams[0].width, cams[0].size_source),
                                 (*hw, "camera-info"))
                self.assertEqual(ts_check.check_recording(rec).worst("V1").verdict, verdict)


class TestMcapContentUid(unittest.TestCase):
    """M3 (6.4.2): without a uid in the metadata, a copied file is still found by content."""

    def test_copy_is_duplicate(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            make_mcap_fixtures.make(d, names=["clean", "drops"])
            shutil.copy(os.path.join(d, "clean.mcap"), os.path.join(d, "clean_copy.mcap"))
            sums = {}
            for n in ("clean", "clean_copy", "drops"):
                (rec,) = mcap_reader.episodes(os.path.join(d, n + ".mcap"))
                self.assertEqual(rec.meta["uid_source"], "content")
                self.assertTrue(rec.meta["uid"].startswith("content:"))
                sums[n] = ts_check.summarize(rec)
            self.assertEqual(sums["clean"]["uid"], sums["clean_copy"]["uid"])
            self.assertNotEqual(sums["clean"]["uid"], sums["drops"]["uid"])
            m3 = lambda names: [f.verdict for f in ts_check.check_dataset([sums[n] for n in names])
                                if f.check == "M3"]
            self.assertEqual(m3(["clean", "drops"]), ["pass"])
            self.assertEqual(m3(["clean", "clean_copy", "drops"]), ["fail"])


class TestAgiBotReader(unittest.TestCase):
    def test_recordings(self):
        h5py = __import__("h5py")
        with tempfile.TemporaryDirectory() as tmp:
            for ep in ("1000", "1001"):
                d = os.path.join(tmp, "proprio_stats", "900", ep)
                os.makedirs(d)
                n = 50
                jitter = np.random.default_rng(int(ep)).integers(-2_000_000, 2_000_000, n)
                with h5py.File(os.path.join(d, "proprio_stats.h5"), "w") as f:
                    f["timestamp"] = 1_700_000_000_000_000_000 + np.arange(n, dtype=np.int64) * 33_333_333 + jitter
                    f["state/joint/position"] = np.zeros((n, 14))
                    f["action/joint/position"] = np.zeros((n, 14))
            self.assertEqual(readers.detect(tmp), "agibot")
            recs = list(agibot.episodes(tmp))
            self.assertEqual([r.name for r in recs], ["episode_1000", "episode_1001"])
            # M3 (requirements): AgiBot ids come from task / episode
            self.assertEqual([(r.meta["uid"], r.meta["uid_source"]) for r in recs],
                             [("900/1000", "task/episode"), ("900/1001", "task/episode")])
            for rec in recs:
                assert_recording(self, rec, "agibot")
                self.assertEqual(rec.streams[0].stamp_source, "header")
                t0 = ts_check.check_recording(rec).worst("T0")  # real stamps: no T0 reason
                self.assertEqual((t0.verdict, t0.reason), ("info", ""))

    def test_f1_fields(self):
        """F1 (8.1 a) on AgiBot h5: state/action columns read as fields, NaN counted."""
        h5py = __import__("h5py")
        n = 100
        for nan_rows, col_all, verdict in ((3, False, "pass"), (6, False, "fail"), (0, True, "pass")):
            with tempfile.TemporaryDirectory() as tmp:
                d = os.path.join(tmp, "proprio_stats", "900", "1000")
                os.makedirs(d)
                state = np.zeros((n, 14))
                state[:nan_rows, 2] = np.nan
                if col_all:
                    state[:, 5] = np.nan
                with h5py.File(os.path.join(d, "proprio_stats.h5"), "w") as f:
                    f["timestamp"] = 1_700_000_000_000_000_000 + np.arange(n, dtype=np.int64) * 33_333_333
                    f["state/joint/position"] = state
                    f["action/joint/position"] = np.zeros((n, 14))
                (rec,) = agibot.episodes(tmp)
                self.assertEqual(len(rec.streams[0].fields), 28)
                res = ts_check.check_recording(rec)
                self.assertEqual(res.worst("F1").verdict, verdict, (nan_rows, col_all))
                if col_all:   # a column empty in the whole recording is listed as not recorded
                    (f1,) = res.of("F1")
                    self.assertIn("state[5]", f1.note)


class TestLeRobotReader(unittest.TestCase):
    def test_from_dataset(self):
        n, fps = 60, 30.0
        ds = types.SimpleNamespace(
            fps=fps, video_keys=["observation.images.top"],
            episodes=[{"index": 0}, {"index": 1}],
            frame_data=lambda ep: (np.arange(n), np.arange(n) / fps, None, None))
        recs = list(lerobot_reader.from_dataset(ds))
        self.assertEqual(len(recs), 2)
        # M3 (requirements): LeRobot ids are the episode_index
        self.assertEqual([r.meta["uid_source"] for r in recs], ["episode_index"] * 2)
        self.assertEqual(len({str(r.meta["uid"]) for r in recs}), 2)
        for rec in recs:
            assert_recording(self, rec, "lerobot")
            self.assertEqual(rec.streams[0].stamp_source, "synthetic")
            self.assertIn("observation.images.top", rec.skipped)
            self.assertGreater(rec.streams[0].stamps_ns[0], 0)  # shifted off 0, see reader

    def test_video_stream(self):
        n, fps, key = 30, 30.0, "observation.images.top"
        ds = types.SimpleNamespace(
            fps=fps, video_keys=[key],
            info={"features": {key: {"dtype": "video", "shape": [480, 640, 3],
                                     "names": ["height", "width", "channels"],
                                     "info": {"video.fps": 30.0, "video.codec": "av1"}}}},
            episodes=[{"index": 0, "videos": {key: ("v.mp4", 2.0, 3.0)}}],
            video_pts=lambda ep, k: 2.0 + np.arange(n - 1) / fps,
            frame_data=lambda ep: (np.arange(n), np.arange(n) / fps, None, None))
        rec = next(lerobot_reader.from_dataset(ds))
        assert_recording(self, rec, "lerobot")
        cam = rec.streams[1]
        self.assertEqual((cam.kind, cam.stamp_source, cam.height, cam.width),
                         ("camera", "container", 480, 640))
        self.assertEqual(cam.encoding, "video:av1")
        self.assertGreater(cam.stamps_ns[0], 0)             # from_timestamp taken off, then shifted
        self.assertLess(cam.stamps_ns[0], 1000)
        self.assertIn("29 video frames, 30 data rows", cam.notes)
        self.assertEqual(rec.skipped, {})
        rec = next(lerobot_reader.from_dataset(ds, video=False))
        self.assertEqual(len(rec.streams), 1)
        self.assertIn("--no-video", rec.skipped[key])
        ds.local = False                                    # a Hub id: only cached videos
        ds.cached = lambda rel: None
        rec = next(lerobot_reader.from_dataset(ds))
        self.assertEqual(len(rec.streams), 1)
        self.assertIn("Hub dataset", rec.skipped[key])
        ds.cached = lambda rel: "/cache/" + rel
        rec = next(lerobot_reader.from_dataset(ds))
        self.assertEqual((len(rec.streams), rec.skipped), (2, {}))

    def test_video_unreadable(self):
        key = "cam"
        def boom(ep, k):
            raise FileNotFoundError("v.mp4")
        ds = types.SimpleNamespace(
            fps=30.0, video_keys=[key], info={"features": {}},
            episodes=[{"index": 0, "videos": {key: ("v.mp4", None, None)}}], video_pts=boom,
            frame_data=lambda ep: (np.arange(5), np.arange(5) / 30.0, None, None))
        rec = next(lerobot_reader.from_dataset(ds))
        self.assertIn("video file missing: v.mp4", rec.skipped[key])
        res = ts_check.check_recording(rec)                 # a listed file not on disk: T1 review
        hit = [f for f in res.findings if f.check == "T1" and f.target == key]
        self.assertEqual([f.verdict for f in hit], ["review"])
        self.assertIn("v.mp4", hit[0].reason)
        ds.video_pts = lambda ep, k: (_ for _ in ()).throw(ValueError("bad moov"))
        rec = next(lerobot_reader.from_dataset(ds))
        self.assertIn("video not readable: v.mp4: ValueError", rec.skipped[key])
        res = ts_check.check_recording(rec)
        self.assertIn("review", [f.verdict for f in res.findings if f.target == key])
        rec = next(lerobot_reader.from_dataset(ds, video=False))   # chosen skip: no verdict
        res = ts_check.check_recording(rec)
        self.assertEqual([f for f in res.findings if f.target == key], [])

    def test_dataset_facts(self):
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/meta/episodes/chunk-000")
            os.makedirs(f"{d}/data/chunk-000")
            json.dump({"codebase_version": "v3.0", "fps": 10, "total_episodes": 3,
                       "total_frames": 99, "features": {},
                       "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                       "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"},
                      fh := open(f"{d}/meta/info.json", "w"))
            fh.close()
            # episode 0 in file 0; episode 1 split over file 0 and file 1 (frame_index restarts)
            rows0 = {"episode_index": [0] * 4 + [1] * 3, "frame_index": [0, 1, 2, 3, 0, 1, 2],
                     "timestamp": [0, .1, .2, .3, 0, .1, .2]}
            rows1 = {"episode_index": [1] * 2, "frame_index": [0, 1], "timestamp": [0, .1]}
            pq.write_table(pa.table(rows0), f"{d}/data/chunk-000/file-000.parquet")
            pq.write_table(pa.table(rows1), f"{d}/data/chunk-000/file-001.parquet")
            meta = {"episode_index": [0, 1, 1], "length": [4, 3, 2],
                    "data/chunk_index": [0, 0, 0], "data/file_index": [0, 0, 1]}
            pq.write_table(pa.table(meta), f"{d}/meta/episodes/chunk-000/file-000.parquet")
            f = lerobot_reader.dataset_facts(d)
            self.assertEqual((f["declared_episodes"], f["declared_frames"]), (3, 99))
            self.assertEqual((f["files"], f["rows"], f["meta_dup"]), (2, 9, {1: 2}))
            self.assertEqual(f["episodes"][0]["frame_bad"], None)
            e1 = f["episodes"][1]
            self.assertEqual((e1["rows"], e1["files"], e1["meta_length"]), (5, 2, 5))
            self.assertEqual((e1["frame_bad"], e1["frame_value"], e1["ts_bad"]), (3, 0, 3))
            byt = {x.target: x for x in ts_check.check_consistency(f)}
            self.assertEqual(byt["total_episodes"].verdict, "fail")
            self.assertEqual(byt["total_frames"].verdict, "fail")
            self.assertEqual(byt["meta_episodes"].verdict, "fail")
            self.assertEqual(byt["episode_length"].verdict, "pass")
            self.assertEqual(byt["frame_index"].verdict, "fail")
            self.assertIn("more than one data file", byt["timestamp"].note)
            self.assertEqual((byt["index"].verdict, byt["stats"].verdict), ("info", "info"))
            part = lerobot_reader.dataset_facts(d, max_episodes=1)
            self.assertTrue(part["partial"])
            self.assertEqual(list(part["episodes"]), [0])
            # --max-episodes: totals and whole-dataset stats are not compared (info)
            byp = {x.target: x for x in ts_check.check_consistency(part)}
            self.assertEqual(byp["total_episodes"].verdict, "info")
            self.assertIn("--max-episodes", byp["total_episodes"].reason)
            self.assertNotIn("total_frames", byp)
            self.assertEqual(byp["stats"].verdict, "info")
            self.assertIsNone(readers.dataset_facts(d, fmt="mcap"))

    def _stats_dataset(self, d, v21, index, ep_max, whole_count):
        """Two episodes of 3 rows, action of 2 dims; declared per-episode stats with
        ep_max as episode 1's action max, stats.json with whole_count as the count."""
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        act = np.arange(12, dtype=np.float32).reshape(6, 2)
        os.makedirs(f"{d}/meta/episodes/chunk-000")
        os.makedirs(f"{d}/data/chunk-000")
        feats = {"action": {"dtype": "float32", "shape": [2]},
                 "index": {"dtype": "int64", "shape": [1]},
                 "cam": {"dtype": "video", "shape": [4, 4, 3]}}
        st = lambda x, mx: {"min": x.min(0).tolist(), "max": mx, "mean": x.mean(0).tolist(),
                            "std": x.std(0).tolist(), "count": [len(x)]}
        ep_st = [st(act[:3], act[:3].max(0).tolist()), st(act[3:], ep_max)]
        info = {"fps": 10, "total_episodes": 2, "total_frames": 6, "features": feats}
        rows = lambda a, b: {"episode_index": [a // 3] * 3, "frame_index": [0, 1, 2],
                             "timestamp": [0, .1, .2], "index": index[a:b],
                             "action": act[a:b].tolist()}
        if v21:
            info.update(codebase_version="v2.1", chunks_size=1000,
                        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
            for i in (0, 1):
                pq.write_table(pa.table(rows(3 * i, 3 * i + 3)),
                               f"{d}/data/chunk-000/episode_{i:06d}.parquet")
            with open(f"{d}/meta/episodes.jsonl", "w") as fh:
                fh.writelines(json.dumps({"episode_index": i, "tasks": ["t"], "length": 3}) + "\n"
                              for i in (0, 1))
            with open(f"{d}/meta/episodes_stats.jsonl", "w") as fh:
                fh.writelines(json.dumps({"episode_index": i, "stats": {"action": ep_st[i]}}) + "\n"
                              for i in (0, 1))
        else:
            info.update(codebase_version="v3.0",
                        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
            r = rows(0, 3)
            r1 = rows(3, 6)
            pq.write_table(pa.table({k: r[k] + r1[k] for k in r}),
                           f"{d}/data/chunk-000/file-000.parquet")
            meta = {"episode_index": [0, 1], "length": [3, 3],
                    "data/chunk_index": [0, 0], "data/file_index": [0, 0]}
            for stat in ("min", "max", "mean", "std", "count"):
                meta[f"stats/action/{stat}"] = [ep_st[0][stat], ep_st[1][stat]]
            pq.write_table(pa.table(meta), f"{d}/meta/episodes/chunk-000/file-000.parquet")
        with open(f"{d}/meta/info.json", "w") as fh:
            json.dump(info, fh)
        whole = st(act, act.max(0).tolist())
        whole["count"] = [whole_count]
        with open(f"{d}/meta/stats.json", "w") as fh:
            json.dump({"action": whole, "cam": {"min": [[[0]]]}}, fh)

    def test_index_and_stats(self):
        for v21 in (False, True):
            with self.subTest(v21=v21), tempfile.TemporaryDirectory() as d:
                self._stats_dataset(d, v21, list(range(6)), [10.0, 11.0], 6)
                byt = {x.target: x for x in ts_check.check_consistency(lerobot_reader.dataset_facts(d))}
                for t in ("total_episodes", "total_frames", "meta_episodes", "episode_length",
                          "frame_index", "timestamp", "index", "episode_stats", "stats"):
                    self.assertEqual(byt[t].verdict, "pass", (t, byt[t].reason))
            with self.subTest(v21=v21, bad=True), tempfile.TemporaryDirectory() as d:
                # index restarts in episode 1, episode 1 max off, stats.json count off
                self._stats_dataset(d, v21, [0, 1, 2, 0, 1, 2], [10.0, 11.5], 7)
                f = lerobot_reader.dataset_facts(d)
                byt = {x.target: x for x in ts_check.check_consistency(f)}
                self.assertEqual(byt["index"].verdict, "review")
                self.assertIn("index restarts at 0 in 1 episodes", byt["index"].reason)
                self.assertIn("frame_index", byt["index"].hint)
                self.assertEqual(byt["episode_stats"].verdict, "fail")
                self.assertIn("action[1] max: declared 11.5, data 11", byt["episode_stats"].reason)
                self.assertEqual(byt["stats"].verdict, "fail")
                self.assertIn("action count: declared 7, data 6", byt["stats"].reason)
                part = lerobot_reader.dataset_facts(d, max_episodes=1)
                byt = {x.target: x for x in ts_check.check_consistency(part)}
                self.assertEqual((byt["index"].verdict, byt["episode_stats"].verdict,
                                  byt["stats"].verdict), ("pass", "pass", "info"))

    def test_m6_counter_examples(self):
        """M6 fail / review / info cases not covered above, each on a small v3.0 dataset."""
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        data = "data/chunk-000/file-000.parquet"
        meta = "meta/episodes/chunk-000/file-000.parquet"
        check = lambda d: {x.target: x for x in
                           ts_check.check_consistency(lerobot_reader.dataset_facts(d))}

        def edit(d, rel, **cols):
            t = pq.read_table(f"{d}/{rel}")
            for k, v in cols.items():
                t = t.set_column(t.schema.get_field_index(k), k, pa.array(v, t.schema.field(k).type))
            pq.write_table(t, f"{d}/{rel}")

        cases = {
            # index jumps inside episode 1 (row 1 is 7, expected 4)
            "index_jump": ([0, 1, 2, 3, 7, 5], None, {"index": ("fail", "row 1 has index 7")}),
            # index offset +1 in episode 0, +5 in episode 1: not one renumbering
            "index_offsets": ([1, 2, 3, 8, 9, 10], None, {"index": ("fail", "starts at 1")}),
            # episode 1 has 3 rows, meta says 4
            "length": (None, lambda d: edit(d, meta, length=[3, 4]),
                       {"episode_length": ("fail", "meta length 4, data 3 rows")}),
            # episode 1 timestamp steps back at row 2
            "ts_back": (None, lambda d: edit(d, data, timestamp=[0, .1, .2, 0, .1, .05]),
                        {"timestamp": ("fail", "row 2 steps -50.0 ms")}),
        }
        for name, (index, change, want) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                self._stats_dataset(d, False, index or list(range(6)), [10.0, 11.0], 6)
                if change:
                    change(d)
                byt = check(d)
                for t, (verdict, text) in want.items():
                    self.assertEqual(byt[t].verdict, verdict, (t, byt[t].reason))
                    self.assertIn(text, byt[t].reason)
        with self.subTest("stats_shift"), tempfile.TemporaryDirectory() as d:
            self._stats_dataset(d, False, list(range(6)), [10.0, 11.0], 6)
            with open(f"{d}/meta/stats.json") as fh:
                st = json.load(fh)
            for k in ("min", "max", "mean"):
                st["action"][k] = [v + 2.0 for v in st["action"][k]]
            with open(f"{d}/meta/stats.json", "w") as fh:
                json.dump(st, fh)
            byt = check(d)
            self.assertEqual(byt["stats"].verdict, "review", byt["stats"].reason)
            self.assertEqual(byt["stats"].values["offsets"], {"action[0]": 2.0, "action[1]": 2.0})
            self.assertTrue(byt["stats"].hint)
        with self.subTest("no_stats_json"), tempfile.TemporaryDirectory() as d:
            self._stats_dataset(d, False, list(range(6)), [10.0, 11.0], 6)
            os.remove(f"{d}/meta/stats.json")
            byt = check(d)
            self.assertEqual(byt["stats"].verdict, "info")
            self.assertEqual(byt["episode_stats"].verdict, "pass")
        with self.subTest("unreadable_file"), tempfile.TemporaryDirectory() as d:
            self._stats_dataset(d, False, list(range(6)), [10.0, 11.0], 6)
            with open(f"{d}/{data}", "wb") as fh:
                fh.write(b"not parquet")
            byt = check(d)
            self.assertEqual(byt["files"].verdict, "review", byt["files"].reason)
            self.assertIn("file-000.parquet", byt["files"].reason)
            self.assertTrue(byt["files"].hint)

    def test_index_stats_review(self):
        """Fixed offsets and missing episode stats are review, each with a hint."""
        for v21 in (False, True):
            with self.subTest(v21=v21, case="offset"), tempfile.TemporaryDirectory() as d:
                # index shifted by +5 from episode 1 on; episode 1 stats all +1 on action[1]
                self._stats_dataset(d, v21, [0, 1, 2, 8, 9, 10], [10.0, 11.0], 6)
                f = lerobot_reader.dataset_facts(d)
                byt = {x.target: x for x in ts_check.check_consistency(f)}
                self.assertEqual(byt["index"].verdict, "review")
                self.assertIn("fixed offset +5", byt["index"].reason)
                self.assertEqual(byt["index"].values["offset"], 5)
                self.assertTrue(byt["index"].hint)
        diff = lerobot_reader._stats_diff(
            {"episode_index": {"min": [1], "max": [1], "mean": [1.0], "std": [0], "count": [3]}},
            {"episode_index": np.zeros((3, 1))})
        self.assertIn("episode_index +1", diff[0])
        self.assertEqual(diff[1], {"episode_index": 1.0})
        facts = {"stats_source": "meta", "partial": True, "episodes": {0: {"stats_bad": diff[0], "stats_offsets": diff[1]},
                              1: {"stats_bad": "no stats for this episode", "stats_missing": True},
                              2: {"stats_bad": "x", "stats_offsets": {"episode_index": 1.0,
                                                                      "index": 300.0}}}}
        st = [x for x in ts_check._stats_findings(
            facts, lambda t, v: ts_check._finding("M6", "dataset", t, v)) if x.target == "episode_stats"][0]
        # index shifted in one episode, not the other: offsets differ -> fail (2026-12-15)
        self.assertEqual(st.verdict, "fail")
        self.assertIn("fixed offset episode_index +1; offset differs between episodes: index +300 to +300",
                      st.reason)
        self.assertIn("1 without stats", st.note)
        del facts["episodes"][2]["stats_offsets"]["index"]
        st = [x for x in ts_check._stats_findings(
            facts, lambda t, v: ts_check._finding("M6", "dataset", t, v)) if x.target == "episode_stats"][0]
        self.assertEqual(st.verdict, "review")
        self.assertEqual(st.values["offsets"], {"episode_index": 1.0})
        self.assertIn("1 episodes have no stats", st.reason)
        self.assertTrue(st.hint)
        # whole dataset: only the mean off -> review with its own hint; min off -> fail
        data = {"a": np.array([[0.0], [1.0], [2.0]])}
        decl = {"a": {"min": [0.0], "max": [2.0], "mean": [1.5], "count": [3]}}
        diff = lerobot_reader._stats_diff(decl, data)
        self.assertEqual(diff[2], "mean")
        self.assertIn("only the mean differs", diff[0])
        whole = {"stats_source": "meta", "partial": False, "episodes": {}}
        lerobot_reader._put_stats(whole, diff)
        st = [x for x in ts_check._stats_findings(
            whole, lambda t, v: ts_check._finding("M6", "dataset", t, v)) if x.target == "stats"][0]
        self.assertEqual(st.verdict, "review")
        self.assertIn("only the mean", st.hint)
        decl["a"]["min"] = [0.5]
        self.assertEqual(len(lerobot_reader._stats_diff(decl, data)), 2)

    def test_video_frames(self):
        sm = [{"name": "ep0", "frames": {"cam_a": (10, 10), "cam_b": (9, 10)}},
              {"name": "ep1", "frames": {"cam_a": (10, 10)}}]
        v = [x for x in ts_check.check_consistency(None, sm) if x.target == "video_frames"]
        self.assertEqual(len(v), 1)
        self.assertEqual(v[0].verdict, "fail")
        self.assertIn("1 of 3 videos in 1 episodes; first ep0 cam_b: 9 frames, 10 rows", v[0].reason)
        sm[0]["frames"]["cam_b"] = (10, 10)
        v = [x for x in ts_check.check_consistency(None, sm) if x.target == "video_frames"]
        self.assertEqual(v[0].verdict, "pass")
        nofr = [{"name": "ep0", "frames": {}}]
        self.assertFalse([x for x in ts_check.check_consistency(None, nofr)
                          if x.target == "video_frames"])

    def test_detect_default(self):
        self.assertEqual(readers.detect("someone/some_dataset"), "lerobot")


class TestDeclaredMetadata(unittest.TestCase):
    """What the readers take for U1 / M1 / M2 / M4: frame_id, CameraInfo K, units,
    dim names, scene and Table A.1 files (README, "What it checks")."""

    def write_mcap(self, path, k_set):
        from mcap_ros2.writer import Writer
        deps = make_mcap_fixtures.DEPS
        with open(path, "wb") as f:
            w = Writer(f)
            img = w.register_msgdef("sensor_msgs/msg/Image", make_mcap_fixtures.IMAGE)
            info = w.register_msgdef("sensor_msgs/msg/CameraInfo",
                                     "std_msgs/Header header\nuint32 height\nuint32 width\n"
                                     "string distortion_model\nfloat64[] d\nfloat64[9] k" + deps)
            joint = w.register_msgdef("sensor_msgs/msg/JointState", make_mcap_fixtures.JOINT)
            own = w.register_msgdef("my_msgs/msg/Grip", "std_msgs/Header header\nfloat64 width" + deps)
            pt = w.register_msgdef("geometry_msgs/msg/PointStamped",      # flat stand-in, same name
                                   "std_msgs/Header header\nfloat64 x" + deps)
            w.add_metadata("scene", {"scene_id": "s7", "lighting": "led"})
            for i in range(30):
                t = make_mcap_fixtures.EPOCH + i * 33_333_333
                hdr = lambda fr: {"stamp": {"sec": t // 10**9, "nanosec": t % 10**9}, "frame_id": fr}
                kw = dict(log_time=t + 1_000_000, publish_time=t + 1_000_000, sequence=i)
                w.write_message("/cam/image_raw", img, {"header": hdr("cam_optical"), "height": 4,
                                "width": 4, "encoding": "mono8", "is_bigendian": 0, "step": 4,
                                "data": bytes(16)}, **kw)
                w.write_message("/cam/camera_info", info, {"header": hdr("cam_optical"), "height": 4,
                                "width": 4, "distortion_model": "plumb_bob", "d": [0.0] * 5,
                                "k": [500.0, 0, 2, 0, 500.0, 2, 0, 0, 1.0] if k_set else [0.0] * 9}, **kw)
                w.write_message("/joint_states", joint, {"header": hdr(""), "name": ["j1"],
                                "position": [0.1], "velocity": [0.0], "effort": [0.0]}, **kw)
                w.write_message("/grip", own, {"header": hdr("hand"), "width": 0.02}, **kw)
                w.write_message("/tip", pt, {"header": hdr("base_link"), "x": 0.1}, **kw)
                w.write_message("/tip_raw", pt, {"header": hdr(""), "x": 0.1}, **kw)
            w.finish()

    def test_mcap(self):
        for k_set in (True, False):
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "ep.mcap")
                self.write_mcap(p, k_set)
                with open(os.path.join(d, "scene_info.json"), "w") as f:
                    f.write('{"scene_id": "folder", "scene_type": "kitchen"}')
                (rec,) = mcap_reader.episodes(p)
                st = {s.name: s for s in rec.streams}
                cam = st["/cam/image_raw"]
                self.assertEqual(cam.frames, {})        # M4 asks frames of geometric streams only
                self.assertEqual(st["/tip"].frames, {"": "base_link"})
                self.assertEqual(st["/tip_raw"].frames, {"": ""})       # declared empty: no frame
                self.assertIs(cam.intrinsics, k_set)
                self.assertEqual(st["/joint_states"].units, {"": "REP 103"})
                self.assertEqual(st["/joint_states"].frames, {})        # joint space: no frame
                self.assertEqual(st["/grip"].frames, {})
                self.assertEqual(st["/grip"].units, {"": ""})          # custom type: no unit
                self.assertEqual(st["/grip"].msg_type, "my_msgs/msg/Grip")
                # folder file first, MCAP metadata fills what it lacks
                self.assertEqual(rec.meta["scene"], {"scene_id": "folder", "scene_type": "kitchen",
                                                     "lighting": "led"})
                self.assertEqual(rec.meta["a1_files"], ["scene_info.json"])

    def test_folder_declared(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(mcap_reader.folder_declared(d), {"a1_files": []})
            for n, text in (("commit.yaml", "a: 1"), ("coordinate.json", '{"base": "z up"}'),
                            ("scene_info.json", "not json")):
                with open(os.path.join(d, n), "w") as f:
                    f.write(text)
            out = mcap_reader.folder_declared(d)
            self.assertEqual(out["a1_files"], ["commit.yaml", "scene_info.json", "coordinate.json"])
            self.assertEqual(out["coordinate"], {"base": "z up"})
            self.assertNotIn("scene", out)                       # unreadable file: not declared

    def test_lerobot(self):
        self.assertEqual(lerobot_reader.dim_names({"shape": [3], "names": ["a", "b", "c"]}),
                         (3, ["a", "b", "c"]))
        self.assertEqual(lerobot_reader.dim_names({"shape": [2], "names": {"motors": ["a", "b"]}}),
                         (2, ["a", "b"]))
        self.assertEqual(lerobot_reader.dim_names({"shape": [6], "names": None}), (6, None))
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "meta"))
            with open(os.path.join(root, "meta", "scene_info.json"), "w") as f:
                f.write('{"scene_type": "lab"}')
            ds = types.SimpleNamespace(
                root=root, fps=30, state_key="observation.state", action_key="action",
                info={"scene_id": "s1", "features": {
                    "observation.state": {"shape": [2], "names": ["j1", "j2"], "unit": "rad"},
                    "action": {"shape": [2]}}})
            dims, units, meta = lerobot_reader.declared(ds)
            self.assertEqual(dims, {"observation.state": (2, ["j1", "j2"]), "action": (2, None)})
            self.assertEqual(units, {"observation.state": "rad", "action": ""})
            self.assertEqual(meta["scene"], {"scene_type": "lab", "scene_id": "s1"})
            self.assertEqual(meta["a1_files"], ["scene_info.json"])
            self.assertEqual(meta["collect_fps"], 30)

    def test_agibot_units(self):
        h5py = __import__("h5py")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "p.h5")
            with h5py.File(p, "w") as f:
                f["state/joint/position"] = np.zeros((5, 14))
                f["state/joint/position"].attrs["unit"] = "rad"
                f["action/effector/position"] = np.zeros((5, 2))
                f["state/x"] = np.zeros(5)
                f["state/x"].attrs["units"] = b"m"
            dims, units = agibot.h5_declared({"h5": p}, ["state/joint/position",
                                                         "action/effector/position", "state/x", "nope"])
            self.assertEqual(dims, {"state/joint/position": (14, None),
                                    "action/effector/position": (2, None), "state/x": (1, None)})
            self.assertEqual(units, {"state/joint/position": "rad",
                                     "action/effector/position": "", "state/x": "m"})


if __name__ == "__main__":
    unittest.main()
