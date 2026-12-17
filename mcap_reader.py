"""Read per-message timestamps from an MCAP file for ts_check.py.

Reads ROS 2 CDR messages starting with a std_msgs/Header and protobuf messages with a
top-level `timestamp` (Foxglove schemas), from the raw bytes, without decoding images.
Per channel: one Stream with stamps_ns (sender stamp), recv_ns (log_time), seq, image
size (message, CameraInfo, JPEG SOF / PNG IHDR), encoding and byte-identical frozen
frames. Unparsable messages count in Stream.bad; channels without a stamp go to
`skipped`. Meta holds a unique id for M3 (metadata record, else a content hash).
"""

import glob
import hashlib
import json
import os
import struct

import numpy as np

try:
    from .recording import Recording, Stream
except ImportError:
    from recording import Recording, Stream

CAMERA_TYPES = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage")
JOINT_TYPES = ("sensor_msgs/msg/JointState",)
PB_CAMERA_TYPES = ("foxglove.CompressedVideo", "foxglove.CompressedImage", "foxglove.RawImage")
PB_CALIBRATION = "foxglove.CameraCalibration"
PB_TIMESTAMP = ".google.protobuf.Timestamp"
CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
PB_HASHED = ("foxglove.CompressedImage", "foxglove.RawImage")  # not CompressedVideo
UID_KEYS = ("uid", "uuid", "episode_id", "recording_id")
# M4: geometric messages that need a coordinate frame (header.frame_id)
GEO_WORDS = ("Pose", "Imu", "Wrench", "Odometry", "Transform", "Twist", "Accel",
             "NavSatFix", "MagneticField", "PointStamped", "Vector3Stamped")
PB_GEO_FRAME = {"foxglove.PoseInFrame": "frame_id", "foxglove.PosesInFrame": "frame_id",
                "foxglove.FrameTransform": "parent_frame_id", "foxglove.LocationFix": "frame_id"}
REP103_PKGS = ("sensor_msgs/", "geometry_msgs/", "nav_msgs/", "std_msgs/")
SCENE_META = ("scene_id", "scene_type", "scene_name", "light", "lighting",
              "temperature", "humidity")
A1_FILES = ("commit.yaml", "scene_info.json", "coordinate.json", "task_info.json", "task.yaml")


# --- protobuf wire format -------------------------------------------------------------

def _varint(b, i):
    v = shift = 0
    while True:
        if i >= len(b):
            raise ValueError("truncated varint")
        c = b[i]
        i += 1
        v |= (c & 0x7F) << shift
        if not c & 0x80:
            return v, i
        shift += 7


def pb_fields(b):
    """Yield (field_number, wire_type, value) of one protobuf message."""
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            n, i = _varint(b, i)
            if i + n > len(b):
                raise ValueError("truncated field")
            v, i = bytes(b[i:i + n]), i + n
        elif wt in (1, 5):
            n = 8 if wt == 1 else 4
            if i + n > len(b):
                raise ValueError("truncated field")
            v, i = int.from_bytes(b[i:i + n], "little"), i + n
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield num, wt, v


def pb_message_fields(fds_bytes, full_name):
    """{field name: (number, type_name)} of message `full_name` (package.Name) in a
    FileDescriptorSet; None if not found. Nested messages are not searched."""
    for num, _, fdp in pb_fields(fds_bytes):
        if num != 1:                                   # FileDescriptorSet.file
            continue
        package, messages = "", []
        for n, _, v in pb_fields(fdp):
            if n == 2:                                 # FileDescriptorProto.package
                package = v.decode()
            elif n == 4:                               # .message_type
                messages.append(v)
        for m in messages:
            name, fields = None, {}
            for n, _, v in pb_fields(m):
                if n == 1:                             # DescriptorProto.name
                    name = v.decode()
                elif n == 2:                           # .field
                    fname, fnum, ftype = None, None, ""
                    for k, _, x in pb_fields(v):
                        if k == 1:
                            fname = x.decode()
                        elif k == 3:
                            fnum = x
                        elif k == 6:
                            ftype = x.decode()
                    fields[fname] = (fnum, ftype)
            if (package + "." + name if package else name) == full_name:
                return fields
    return None


def pb_timestamp_field(schema):
    """Field number of a top-level google.protobuf.Timestamp named `timestamp`, else None."""
    if schema is None or schema.encoding != "protobuf":
        return None
    try:
        fields = pb_message_fields(schema.data, schema.name)
    except (ValueError, UnicodeDecodeError, TypeError):
        return None
    f = (fields or {}).get("timestamp")
    return f[0] if f and f[1] == PB_TIMESTAMP else None


def pb_stamp(data, field_no):
    """Timestamp (ns) in field `field_no` of a protobuf message; None if absent."""
    for num, wt, v in pb_fields(data):
        if num == field_no and wt == 2:
            sec = nsec = 0
            for k, _, x in pb_fields(v):
                if k == 1:
                    sec = x - (1 << 64) if x >= 1 << 63 else x
                elif k == 2:
                    nsec = x
            return sec * 1_000_000_000 + nsec
    return None


def pb_size_fields(schema):
    """(height field number, width field number) from the schema, or (None, None)."""
    try:
        f = pb_message_fields(schema.data, schema.name) or {}
    except (ValueError, UnicodeDecodeError, TypeError):
        f = {}
    return (f.get("height") or (None,))[0], (f.get("width") or (None,))[0]


def pb_size(data, h_field, w_field):
    h = w = None
    for num, wt, v in pb_fields(data):
        if wt in (0, 5) and num == h_field:       # foxglove: fixed32; others: varint
            h = v
        elif wt in (0, 5) and num == w_field:
            w = v
    return h, w



def _first_field(msgdef):
    for line in msgdef.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("=") or line.startswith("MSG:"):
            return None
        return line.split()[:2]
    return None


def has_header(schema):
    if schema is None or schema.encoding != "ros2msg":
        return False
    ff = _first_field(schema.data.decode("utf-8", "replace"))
    return bool(ff) and len(ff) == 2 and ff[1] == "header" and \
        ff[0] in ("std_msgs/Header", "std_msgs/msg/Header", "Header")


def parse_header(data, with_image_size=False):
    """(stamp_ns, height, width) from raw CDR bytes; height/width None unless asked."""
    if len(data) < 16:
        raise ValueError("message shorter than a header")
    e = "<" if data[1] & 1 else ">"
    sec, nsec, slen = struct.unpack_from(e + "iII", data, 4)
    stamp = sec * 1_000_000_000 + nsec
    if not with_image_size:
        return stamp, None, None
    off = 16 + slen                      # absolute offset after frame_id
    rel = off - 4
    off += (-rel) % 4
    h, w = struct.unpack_from(e + "II", data, off)
    return stamp, h, w


def cdr_after_frame_id(data):
    """(endian, offset) just after header.frame_id, aligned to 4."""
    e = "<" if data[1] & 1 else ">"
    slen = struct.unpack_from(e + "I", data, 12)[0]
    off = 16 + slen
    return e, off + (-(off - 4)) % 4


def cdr_frame_id(data):
    """header.frame_id of a CDR message with a std_msgs/Header first."""
    e = "<" if data[1] & 1 else ">"
    slen = struct.unpack_from(e + "I", data, 12)[0]
    return bytes(data[16:16 + slen]).split(b"\0", 1)[0].decode("utf-8", "replace")


def cdr_camera_info_k_set(data):
    """True if CameraInfo K (intrinsic matrix) has a non-zero value."""
    e, off = cdr_after_frame_id(data)
    off += 8                                     # height, width
    n = struct.unpack_from(e + "I", data, off)[0]
    off += 4 + n                                 # distortion_model
    off += (-(off - 4)) % 4
    nd = struct.unpack_from(e + "I", data, off)[0]
    off += 4
    off += (-(off - 4)) % 8                      # doubles aligned to 8
    off += 8 * nd
    k = struct.unpack_from(e + "9d", data, off)
    return any(v != 0 for v in k)


def cdr_compressed_data(data):
    """Image bytes of a CDR sensor_msgs/msg/CompressedImage (after header and format)."""
    e, off = cdr_after_frame_id(data)
    flen = struct.unpack_from(e + "I", data, off)[0]
    off += 4 + flen
    off += (-(off - 4)) % 4
    n = struct.unpack_from(e + "I", data, off)[0]
    return data[off + 4:off + 4 + n]


def image_size(b):
    """(height, width, source) from a JPEG SOF or PNG IHDR header; None if neither."""
    b = bytes(b[:65536]) if len(b) > 65536 else bytes(b)
    if b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) >= 24:
        w, h = struct.unpack_from(">II", b, 16)
        return h, w, "png-ihdr"
    if b[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(b):
        if b[i] != 0xFF:
            return None
        m = b[i + 1]
        if m == 0xFF:                       # fill byte
            i += 1
            continue
        if 0xD0 <= m <= 0xD9 or m == 0x01:  # markers without a length
            i += 2
            continue
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            if i + 9 > len(b):
                return None
            h, w = struct.unpack_from(">HH", b, i + 5)
            return h, w, "jpeg-sof"
        i += 2 + struct.unpack_from(">H", b, i + 2)[0]
    return None


def pb_bytes_field(data, field_no):
    for num, wt, v in pb_fields(data):
        if num == field_no and wt == 2:
            return v
    return None


def _hash(b):
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=True)


def kind_of(schema_name):
    if schema_name in CAMERA_TYPES or schema_name in PB_CAMERA_TYPES:
        return "camera"
    if schema_name in JOINT_TYPES or schema_name.endswith(("JointState", "ArmState")):
        return "joint"
    return "other"


def _is_geo(msg_type):
    return msg_type.startswith(("geometry_msgs/", "sensor_msgs/", "nav_msgs/")) and \
        any(w in msg_type for w in GEO_WORDS)


def _topic_dir(topic):
    return topic.rsplit("/", 1)[0]


def _calib_for(topic, calib):
    """Size from the nearest calibration topic in the same or a parent namespace."""
    d = _topic_dir(topic)
    while d:
        if d in calib:
            return calib[d]
        d = _topic_dir(d) if "/" in d else ""
    return None


def recording_uid(reader, streams, frame_hashes=None):
    """(uid, source) for M3: from MCAP metadata if it carries an id, else a content hash."""
    try:
        for m in (reader.iter_metadata() if reader is not None else ()):
            for k in UID_KEYS:
                if m.metadata.get(k):
                    return str(m.metadata[k]), "metadata"
    except Exception:  # noqa: BLE001  (no summary / metadata index: fall back)
        pass
    h = hashlib.blake2b(digest_size=12)
    for s in streams:  # every stamp, the image size and the frame contents: a copy
        # of the file matches, a file with the same timing but other frames does not
        h.update(f"{s.name}|{s.height}x{s.width};".encode())
        h.update(np.ascontiguousarray(s.stamps_ns, dtype=np.int64).tobytes())
        h.update((frame_hashes or {}).get(s.name, b""))
    return "content:" + h.hexdigest(), "content"


def read_messages(msgs):
    """Per-message loop shared by the MCAP and db3 readers; returns (streams, skipped, frame_hashes)."""
    acc, skipped, calib, has_k = {}, {}, {}, {}
    for key, topic, schema, enc, data, log_time, sequence in msgs:
        if topic in skipped:
            continue
        a = acc.get(key)
        if a is None:
            name = schema.name if schema else "?"
            if enc == "protobuf" and name == PB_CALIBRATION:
                try:
                    calib[_topic_dir(topic)] = pb_size(data, *pb_size_fields(schema))
                except (ValueError, TypeError):
                    pass
                has_k[_topic_dir(topic)] = True         # K not parsed for protobuf
                skipped[topic] = "camera calibration (size used for the image stream)"
                continue
            if enc == "cdr":
                if not has_header(schema):
                    skipped[topic] = f"{name} has no std_msgs/Header (no per-message timestamp)"
                    continue
                pb_field = None
            elif enc == "protobuf":
                pb_field = pb_timestamp_field(schema)
                if pb_field is None:
                    skipped[topic] = (f"{name} has no top-level google.protobuf.Timestamp "
                                      "field 'timestamp' (no per-message timestamp)")
                    continue
            else:
                skipped[topic] = f"message encoding {enc}, not cdr or protobuf"
                continue
            a = acc[key] = {"topic": topic, "type": name, "stamp": [], "recv": [],
                            "seq": [], "hw": None, "pb": pb_field, "n": 0,
                            "bad": 0, "bad_reason": "", "enc": f"{enc}:{name}",
                            "size": pb_size_fields(schema) if pb_field else None,
                            "hash": None, "data_field": None, "frame": None,
                            "frame_field": None}
            if enc == "protobuf" and name in PB_GEO_FRAME:
                try:
                    ff = (pb_message_fields(schema.data, schema.name) or {}).get(PB_GEO_FRAME[name])
                except (ValueError, UnicodeDecodeError, TypeError):
                    ff = None
                a["frame_field"] = ff[0] if ff else -1
            if enc == "cdr" and name in CAMERA_TYPES:
                a["hash"] = []
            elif enc == "protobuf" and name in PB_HASHED:
                try:
                    df = (pb_message_fields(schema.data, schema.name) or {}).get("data")
                except (ValueError, UnicodeDecodeError, TypeError):
                    df = None
                if df:
                    a["data_field"], a["hash"] = df[0], []
        idx = a["n"]
        a["n"] += 1
        h = w = None
        src, img = "message", None
        try:
            if a["pb"] is not None:
                st = pb_stamp(data, a["pb"])
                if st is None:
                    raise ValueError("timestamp field absent")
                if a["hw"] is None and a["size"][0] is not None:
                    h, w = pb_size(data, *a["size"])
                if a["data_field"] is not None:
                    img = pb_bytes_field(data, a["data_field"]) or b""
            else:
                is_img = a["type"] in ("sensor_msgs/msg/Image", CAMERA_INFO)
                st, h, w = parse_header(data, with_image_size=is_img and a["hw"] is None)
                if a["hash"] is not None:
                    img = data[cdr_after_frame_id(data)[1]:]
        except (struct.error, ValueError, TypeError, IndexError) as ex:
            a["bad"] += 1                       # left out, fails A1 with the reason
            if not a["bad_reason"]:
                a["bad_reason"] = f"message {idx}: {ex}"
            continue
        if a["hw"] is None and h is None and img is not None and \
                a["type"] in ("sensor_msgs/msg/CompressedImage", "foxglove.CompressedImage"):
            try:
                b = cdr_compressed_data(data) if a["pb"] is None else img
                r = image_size(b)
            except (struct.error, IndexError):
                r = None
            if r:
                h, w, src = r
        if a["frame"] is None and (_is_geo(a["type"]) or a["frame_field"] is not None):
            try:
                if a["pb"] is None:
                    a["frame"] = cdr_frame_id(data)
                elif a["frame_field"] and a["frame_field"] > 0:
                    a["frame"] = (pb_bytes_field(data, a["frame_field"]) or b"").decode("utf-8", "replace")
                else:
                    a["frame"] = ""
            except (struct.error, IndexError, UnicodeDecodeError):
                a["frame"] = ""
        if a["type"] == CAMERA_INFO:
            if not has_k.get(_topic_dir(topic)):
                try:
                    has_k[_topic_dir(topic)] = cdr_camera_info_k_set(data)
                except (struct.error, IndexError):
                    pass
            if h:
                calib[_topic_dir(topic)] = (h, w)
            h = w = None                        # the CameraInfo stream itself has no size
        if h is not None:
            a["hw"] = (h, w)
            a["hw_src"] = src
        if img is not None:
            a["hash"].append(_hash(img))
        a["stamp"].append(st)
        a["recv"].append(log_time)
        a["seq"].append(sequence)
    streams, frame_hashes = [], {}
    for a in sorted(acc.values(), key=lambda a: a["topic"]):
        order = np.argsort(np.asarray(a["recv"], dtype=np.int64), kind="stable")
        s = Stream(name=a["topic"], kind=kind_of(a["type"]),
                   stamps_ns=np.asarray(a["stamp"], dtype=np.int64)[order],
                   recv_ns=np.asarray(a["recv"], dtype=np.int64)[order],
                   seq=np.asarray(a["seq"], dtype=np.int64)[order])
        s.bad, s.bad_reason = a["bad"], a["bad_reason"]
        s.encoding = a["enc"]
        s.msg_type = a["type"]
        if a["frame"] is not None:
            s.frames = {"": a["frame"]}
        if s.kind == "camera":
            s.intrinsics = bool(_calib_for(a["topic"], has_k))
        else:
            s.units = {"": "REP 103" if a["enc"].startswith("cdr:") and
                       a["type"].startswith(REP103_PKGS) else ""}
        if a["hw"] and a["hw"][0] and a["hw_src"] == "message":
            s.height, s.width = a["hw"]
            s.size_source = "message"
        else:
            hw = _calib_for(a["topic"], calib) if s.kind == "camera" else None
            if hw and hw[0]:
                s.height, s.width = hw
                s.size_source = "camera-info"
            elif a["hw"] and a["hw"][0]:
                s.height, s.width = a["hw"]
                s.size_source = a["hw_src"]
        if a["hash"] is not None:
            hs = np.asarray(a["hash"], dtype=np.int64)[order]
            s.frozen = int(np.count_nonzero(hs[1:] == hs[:-1])) if len(hs) > 1 else 0
            frame_hashes[s.name] = hs.tobytes()
        streams.append(s)
    return streams, skipped, frame_hashes


def read_mcap(path, with_meta=False):
    """Returns (streams, skipped): skipped = {topic: reason}; with_meta: also the
    Recording meta (uid, uid_source)."""
    from mcap.reader import make_reader
    with open(path, "rb") as f:
        reader = make_reader(f)
        streams, skipped, frame_hashes = read_messages(
            (c.id, c.topic, s, c.message_encoding, m.data, m.log_time, m.sequence)
            for s, c, m in reader.iter_messages(log_time_order=False))
        if not with_meta:
            return streams, skipped
        uid, src = recording_uid(reader, streams, frame_hashes)  # file still open
        meta = {"uid": uid, "uid_source": src}
        meta.update(mcap_declared(reader, os.path.dirname(os.path.abspath(path))))
    return streams, skipped, meta


def folder_declared(folder):
    """M1 / M2 / M4 declarations from files in the recording folder: Table A.1 files
    present, scene_info.json, coordinate.json."""
    out = {"a1_files": [f for f in A1_FILES if os.path.isfile(os.path.join(folder, f))]}
    for f, key in (("scene_info.json", "scene"), ("coordinate.json", "coordinate")):
        try:
            with open(os.path.join(folder, f), encoding="utf-8") as fh:
                out[key] = json.load(fh)
        except (OSError, ValueError):
            pass
    return out


def mcap_declared(reader, folder):
    """Scene parameters from MCAP metadata records, plus folder_declared()."""
    out = folder_declared(folder)
    scene = dict(out.get("scene") or {}) if isinstance(out.get("scene"), dict) else {}
    try:
        for m in reader.iter_metadata():
            for k in SCENE_META:
                if m.metadata.get(k) and not scene.get(k):
                    scene[k] = m.metadata[k]
    except Exception:  # noqa: BLE001  (no summary / metadata index)
        pass
    out["scene"] = scene
    return out


def find_files(src):
    if os.path.isfile(src):
        return [src] if src.endswith(".mcap") else []
    return sorted(glob.glob(os.path.join(src, "**", "*.mcap"), recursive=True))


def episodes(src, max_episodes=0):
    """One Recording per .mcap file (src: a file or a folder searched recursively).
    The name is the path relative to the folder, or the file name."""
    for n, f in enumerate(find_files(src) if os.path.isdir(src) else [src]):
        if max_episodes and n >= max_episodes:
            return
        streams, skipped, meta = read_mcap(f, with_meta=True)
        name = os.path.relpath(f, src).replace(os.sep, "/") if os.path.isdir(src) else os.path.basename(f)
        yield Recording(name, "mcap", streams, skipped, meta=meta)
