"""Read a ROS 2 rosbag2 sqlite3 bag (.db3) with the standard library's sqlite3.

src: a bag folder, one .db3 file, or a folder of bags. Only CDR topics starting with a
std_msgs/Header are read (message_definitions when present, else HEADER_TYPES); others go
to `skipped` with the reason. seq is 0 (not stored); recv_ns is the bag timestamp.
Per-message compressed and .db3.zstd bags are not read: `ros2 bag decompress` first.
"""

import glob
import os
import re
import sqlite3
import types
import urllib.request

try:
    from .mcap_reader import read_messages, recording_uid, folder_declared
    from .recording import Recording
except ImportError:
    from mcap_reader import read_messages, recording_uid, folder_declared
    from recording import Recording

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
# ROS 2 types starting with std_msgs/Header (Humble .db3 files carry no definitions)
HEADER_TYPES = frozenset(
    [f"sensor_msgs/msg/{t}" for t in (
        "Image", "CompressedImage", "CameraInfo", "JointState", "Imu", "PointCloud",
        "PointCloud2", "LaserScan", "MultiEchoLaserScan", "Range", "Temperature",
        "FluidPressure", "MagneticField", "NavSatFix", "Joy", "BatteryState",
        "Illuminance", "RelativeHumidity", "MultiDOFJointState", "TimeReference")]
    + [f"geometry_msgs/msg/{t}" for t in (
        "PoseStamped", "TwistStamped", "WrenchStamped", "TransformStamped",
        "PointStamped", "Vector3Stamped", "QuaternionStamped", "AccelStamped",
        "PoseWithCovarianceStamped", "TwistWithCovarianceStamped",
        "AccelWithCovarianceStamped", "PolygonStamped", "InertiaStamped")]
    + [f"nav_msgs/msg/{t}" for t in ("Odometry", "Path", "OccupancyGrid", "GridCells")]
    + ["trajectory_msgs/msg/JointTrajectory", "trajectory_msgs/msg/MultiDOFJointTrajectory",
       "stereo_msgs/msg/DisparityImage", "visualization_msgs/msg/Marker"])
HEADER_DEF = b"std_msgs/Header header\n"


def _connect(path):
    uri = "file:" + urllib.request.pathname2url(os.path.abspath(path)) + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=1)
    try:
        con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.OperationalError:
        # read without locking: network shares often refuse SQLite's locks
        con.close()
        con = sqlite3.connect(uri + "&immutable=1", uri=True)
    return con


def _split_index(path):
    m = re.search(r"_(\d+)\.db3$", path)
    return (int(m.group(1)) if m else -1, path)


def find_bags(src):
    """[(name, [db3 files in split order])]; empty if src holds no .db3."""
    if os.path.isfile(src):
        return [(os.path.basename(src), [src])] if src.endswith(".db3") else []
    if not os.path.isdir(src):
        return []
    groups = {}
    for f in glob.glob(os.path.join(src, "**", "*.db3"), recursive=True):
        groups.setdefault(os.path.dirname(f), []).append(f)
    out = []
    for d in sorted(groups):
        rel = os.path.relpath(d, src).replace(os.sep, "/")  # same name on Windows and Linux
        name = os.path.basename(os.path.abspath(src)) if rel == "." else rel
        out.append((name, sorted(groups[d], key=_split_index)))
    return out


def _tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _schemas(con):
    """{type name: schema or None}: from message_definitions (Jazzy+) when present,
    else a header-only definition for HEADER_TYPES (Humble)."""
    defs = {}
    if "message_definitions" in _tables(con):
        for typ, enc, text in con.execute(
                "SELECT topic_type, encoding, encoded_message_definition "
                "FROM message_definitions"):
            if enc == "ros2msg" and text:
                defs[typ] = types.SimpleNamespace(name=typ, encoding="ros2msg",
                                                  data=text.encode())
    for typ in HEADER_TYPES:
        defs.setdefault(typ, types.SimpleNamespace(name=typ, encoding="ros2msg",
                                                   data=HEADER_DEF))
    return defs


def _messages(files, skipped):
    """Yield read_messages tuples from the split files in order; topics of unknown type
    or with compressed messages go into skipped."""
    for path in files:
        con = _connect(path)
        try:
            defs = _schemas(con)
            topics = {}
            for tid, name, typ, fmt in con.execute(
                    "SELECT id, name, type, serialization_format FROM topics"):
                if name in skipped:
                    continue
                schema = defs.get(typ)
                if fmt == "cdr" and schema is None:
                    skipped[name] = (f"{typ}: no message definition in the bag (Humble "
                                     "db3) and not a known type with a std_msgs/Header")
                    continue
                if schema is None:
                    schema = types.SimpleNamespace(name=typ, encoding="", data=b"")
                topics[tid] = (name, schema, fmt)
            checked = set()
            for tid, ts, data in con.execute(
                    "SELECT topic_id, timestamp, data FROM messages ORDER BY id"):
                t = topics.get(tid)
                if t is None or t[0] in skipped:
                    continue
                name, schema, fmt = t
                if name not in checked:
                    checked.add(name)
                    if bytes(data[:4]) == ZSTD_MAGIC:
                        skipped[name] = ("messages compressed (zstd, compression_mode "
                                         "MESSAGE): run `ros2 bag decompress` first")
                        continue
                yield name, name, schema, fmt, bytes(data), int(ts), 0
        finally:
            con.close()


def read_db3(files):
    """(streams, skipped, meta) of one bag (its .db3 split files in order)."""
    skipped = {}
    streams, skipped2, frame_hashes = read_messages(_messages(files, skipped))
    skipped.update(skipped2)
    uid, src = recording_uid(None, streams, frame_hashes)
    meta = {"uid": uid, "uid_source": src}
    meta.update(folder_declared(os.path.dirname(os.path.abspath(files[0]))))
    return streams, skipped, meta


def episodes(src, max_episodes=0):
    """One Recording per bag (folder of .db3 split files, or one .db3 file)."""
    for n, (name, files) in enumerate(find_bags(src)):
        if max_episodes and n >= max_episodes:
            return
        streams, skipped, meta = read_db3(files)
        yield Recording(name, "db3", streams, skipped, meta=meta)
