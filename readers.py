"""Pick the reader for a source and yield Recordings (interface one).

  mcap     a .mcap file, or a folder holding .mcap files (searched recursively)
  db3      a ROS 2 rosbag2 sqlite3 bag: a .db3 file, a bag folder, or a folder of bags
  agibot   an AgiBot World folder (proprio_stats.h5 per episode)
  lerobot  a LeRobot folder (meta/info.json) or a Hugging Face Hub id (Hub videos only from the local cache)
Every reader module has episodes(src, max_episodes=0) -> Iterator[Recording]; lerobot
also takes video= and has dataset_facts() for M6.
"""

import os

try:  # installed as the wumai_phyai package, or run from this folder
    from . import agibot, db3_reader, lerobot_reader, mcap_reader
except ImportError:
    import agibot
    import db3_reader
    import lerobot_reader
    import mcap_reader

READERS = {"mcap": mcap_reader, "db3": db3_reader, "agibot": agibot, "lerobot": lerobot_reader}


class NoDataError(ValueError):
    """The input is missing, empty, or holds no recording this tool can read."""


def detect(src):
    """Name of the reader for src; NoDataError when nothing is recognized or a missing path cannot be a Hub id."""
    if mcap_reader.find_files(src):
        return "mcap"
    if db3_reader.find_bags(src):
        return "db3"
    if os.path.isdir(src) and not os.path.exists(os.path.join(src, "meta", "info.json")) \
            and agibot.is_agibot_dir(src):
        return "agibot"
    if os.path.isdir(src) and not os.path.exists(os.path.join(src, "meta", "info.json")):
        raise NoDataError(f"no recording found in {src}: the folder has no MCAP file, ROS 2 bag "
                          "(.db3), AgiBot World episode or LeRobot dataset (meta/info.json)")
    if os.path.isfile(src):
        raise NoDataError(f"{src} is not a recording this tool reads (.mcap or ROS 2 .db3 bag)")
    if not os.path.exists(src) and ("/" not in src or os.path.isabs(src)
                                    or src.startswith((".", "~"))):
        raise NoDataError(f"{src} not found (no such file or folder, and not a "
                          "Hugging Face Hub id like org/name)")
    return "lerobot"


def episodes(src, fmt=None, max_episodes=0, video=True):
    fmt = fmt or detect(src)
    kw = {} if fmt != "lerobot" else {"video": video}
    yield from READERS[fmt].episodes(src, max_episodes, **kw)


def dataset_facts(src, fmt=None, max_episodes=0):
    """Declared counts vs data for M6, or None when the format declares none."""
    mod = READERS[fmt or detect(src)]
    return mod.dataset_facts(src, max_episodes) if hasattr(mod, "dataset_facts") else None
