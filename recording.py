"""Reader output (interface one): one Recording per episode / file.

Readers turn a file into per-stream timestamps + sequence numbers + a little metadata.
They draw no conclusion: what they saw goes into bad_reason, notes and skipped.
All times are int64 nanoseconds; stamps_ns is in arrival order (not sorted, so stamps
that go backwards stay visible); seq and recv_ns, when present, have the same length.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Stream:
    name: str
    stamps_ns: np.ndarray                       # per-message timestamp (header / capture)
    kind: str = "other"                         # "camera", "joint", "other"
    seq: Optional[np.ndarray] = None            # per-message sequence number, if stored
    recv_ns: Optional[np.ndarray] = None        # time the recorder logged the message
    nominal_fps: Optional[float] = None
    height: Optional[int] = None
    width: Optional[int] = None
    size_source: str = ""                       # "message", "camera-info", "jpeg-sof", "png-ihdr", "user yaml" or ""
    bad: int = 0                                # messages without a usable stamp (left out)
    bad_reason: str = ""                        # first such reason, with message index
    notes: list = field(default_factory=list)
    stamp_source: str = ""                      # "header", "log_time", "synthetic" or ""
    fields: dict = field(default_factory=dict)  # {field: (missing, total)}, for F1
    encoding: str = ""                          # encoding and message type / dtype, for C1
    frozen: Optional[int] = None                # messages whose payload is byte-identical to
                                                # the previous one (Q1); None = not read
    rows: Optional[int] = None                  # video stream: data rows of the episode, which
                                                # should equal its frame count (M6); None = n/a
    # declarations, for U1 / M1 / M2 / M4 (README, "What it checks"); "" or None = not declared
    msg_type: str = ""                          # e.g. "sensor_msgs/msg/Imu" (MCAP / db3)
    units: dict = field(default_factory=dict)   # {group: unit or ""}; group "" = whole stream
    frames: dict = field(default_factory=dict)  # {geometric group: frame_id or ""} (M4)
    dims: dict = field(default_factory=dict)    # {vector field: (n_dims, [names] or None)} (M2)
    intrinsics: Optional[bool] = None           # camera intrinsics present? None = not read (M1)


@dataclass
class Recording:
    name: str                                   # relative path in the folder, or episode_<n>
    source: str                                 # "mcap", "db3", "lerobot", "agibot"
    streams: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)  # {topic: reason a user can read}
    meta: dict = field(default_factory=dict)    # nominal fps, unique id, format signature
