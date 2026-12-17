English | [中文](README_zh.md)

# wumai-phyai: quality checks for robot teleoperation datasets

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/wumaizhitong/wumai-phyai/actions/workflows/ci.yml/badge.svg)](https://github.com/wumaizhitong/wumai-phyai/actions/workflows/ci.yml)

`wumai-phyai` reads a recorded robot dataset and checks its timestamps: are the
camera and joint streams monotonic, at the frame rate they claim, aligned with
each other, and without lost frames. It also checks the recording metadata
(sensor parameters, units, ids). It runs offline on your own computer and
uploads nothing.

![Report of the synthetic test recordings](images/report_sample.png)

*The HTML report for `samples/faulty/`, the synthetic recordings with known
faults that come with the tool.*

Status: 0.1.0, the first release.

## Install and use

Python 3.9 or newer (tested on 3.12 on Windows 11, and on 3.10 and 3.12 on
Ubuntu). Get the code first: `git clone https://github.com/wumaizhitong/wumai-phyai.git`,
or download the ZIP from the GitHub page and unpack it.

### Windows

**Desktop window.** Double-click `run_gui.cmd` in the unpacked folder. The first
time it finds Python (if there is none, it offers to install Python 3.12 with
winget, or tells you where to get it), asks for a name for the virtual
environment (Enter keeps `wumai-phyai`), creates it under `%USERPROFILE%\venvs\`,
installs the tool with the `[gui,video]` extras (needs internet) and opens the
window. Later starts open the window right away and reinstall only when the files
in the folder changed.

In the window, pick a file or folder, optionally an output folder and a declarations file (`--declare`, see below),
and press Check. Each recording's result is shown as soon as it is checked; the
window runs the same checks as `wumai-phyai check`, writes the same output files
(see [Output](#output)) and reads only files on your computer.

`run_gui.cmd -Web` opens the page in your browser instead of a window;
`run_gui.cmd -Reinstall` reinstalls; `run_gui.cmd -SetupOnly` installs without
opening the window.

### Ubuntu

```bash
python3 -m venv .venv
.venv/bin/pip install .            # the wumai-phyai command
.venv/bin/pip install ".[video]"   # also PyAV, for decoding LeRobot videos
.venv/bin/pip install ".[gui]"     # also pywebview, for the desktop window
```

`.venv/bin/wumai-phyai check <input>` checks a dataset;
`.venv/bin/wumai-phyai gui` opens the desktop window (without pywebview, or
with `--web`, a page in your browser).

### Commands and options

```bash
wumai-phyai check <input> [--out DIR] [--max-episodes N] [--reference STREAM]
                       [--no-video] [--nominal-fps FILE.yaml] [--declare FILE.yaml]
                       [--footer TEXT] [--no-pdf]
wumai-phyai report <ts_result.json> [--out FILE] [--footer TEXT] [--no-pdf]
wumai-phyai gui [--web] [--port PORT] [--out DIR] [--no-browser]
wumai-phyai --version
```

- `--max-episodes N`: check only the first N episodes (useful for large Hub datasets).
- `--reference STREAM`: the stream T3 compares against (default: the first joint stream).
- `--no-video`: LeRobot only, do not read or download the videos (faster; the
  camera checks are skipped).
- `--nominal-fps FILE.yaml`: MCAP and ROS 2 bags, the frame rate each stream
  should have (for V2), when the data does not say it.
- `--declare FILE.yaml`: metadata that the data leaves empty. It only fills
  gaps; a value written in the data always wins. Keys may use `*` wildcards:

  ```yaml
  nominal_fps: {"/cam_*/image_raw": 30}
  resolution:  {"/cam_*/image_raw": 640x480}
  intrinsics:  {"/cam_*/image_raw": true}
  frame_id:    {/imu: imu_link}
  units:       {/imu: m/s^2, "/joints:effort": N*m, observation.state: rad}
  scene:       {scene_id: s01, scene_type: kitchen, scene_name: lab kitchen}
  ```

  A YAML file that cannot be read stops the run with exit code 2.

For datasets on the Hugging Face Hub that need a login, run
`huggingface-cli login` on your own computer; do not put tokens into commands
or config files.

## Quick start

After [installing](#install-and-use), check the two small sample data sets that
come with the repository (in `samples/`, synthetic ROS 2 MCAP recordings, about
1 MB), so you know what a good result and a bad result look like.

**Windows desktop window**: pick the folder `samples\good`, the declarations file
`samples\good\declare.yaml` and the output folder `good_check`, and press Check;
then pick `samples\faulty` with the output folder `faulty_check` and no
declarations file, and press Check.

**Command line** (Ubuntu):

```bash
.venv/bin/wumai-phyai check samples/good --declare samples/good/declare.yaml --out good_check
.venv/bin/wumai-phyai check samples/faulty --out faulty_check
```

Then open `good_check/ts_report.html` (every check passes) and
`faulty_check/ts_report.html` (each recording has one known fault). The results
we got are in `samples/reference/`; see [Sample data](#sample-data) for what each
sample shows and how to compare.

For your own data, replace `samples/good` with a file, a folder or a Hugging Face
Hub dataset name; see [Inputs](#inputs) and [Install and use](#install-and-use).

## What it checks

The checks follow our reading of the Chinese industry standard YD/T 6771
(《人工智能 关键基础技术 具身智能数据集质量要求及评价方法》, quality requirements and
evaluation methods for embodied-AI datasets),
the clauses on timestamps and video. The results are not a certification.

Version 0.1 follows the approval drafts (报批稿) of YD/T 6771 and SJ/T 12250.

| Check | What it asks |
|---|---|
| T0 | Precondition: are the timestamps real capture times, or synthetic (evenly spaced) or batch-written ones? Only describes the timestamps, its result is not applicable; when they are not real capture times, the offset between streams cannot be measured, so T3 becomes `review` (except when both streams are synthetic frame grids: T3 passes, noting that this is only file alignment) |
| T1 | Every message has a timestamp (a sequence number is optional) |
| T2 | All streams use the same time unit and clock (for example all UNIX nanoseconds) |
| T3 | Each stream stays within 20 ms of the reference stream (default: the first joint stream) |
| T4 | Within a stream, no timestamp is repeated or goes backwards |
| T5 | Lost frames are at most 0.1% of the expected frames per stream and episode (limit from SJ/T 12250 5.2.3 e, draft for approval; added by this project, YD/T 6771 has no frame-loss clause) |
| V1 | Image short side is at least 480 pixels |
| V2 | Frame rate is at least 30 fps, also counting only the frames actually recorded |
| F1 | No field is empty or NaN in more than 5% of the messages (a field empty in the whole recording is noted as not recorded) |
| Q1 | No frozen frames (image bytes identical to the previous frame) and no repeated frames; `review` when found |
| C1 | Across recordings, streams with the same name have the same encoding, fields and image size (dataset level) |
| U1 | Fields with the same name declare the same unit in every recording (dataset level) |
| M1 | The metadata gives sensor parameters (camera resolution, intrinsics, frame rate; joint sampling rate) and the environment (scene id, type, name) |
| M2 | Every stream and field has a name that tells its device and data form; every dimension of a vector is named |
| M3 | Every recording has its own id; no id is used twice (dataset level) |
| M4 | Coordinate frames and units are stated |
| M6 | Data and metadata agree (added by this project; not applicable when the data declares none of these, e.g. MCAP, AgiBot): declared episode and frame counts, episode lengths, video frames, the global index and the stored statistics. Per-episode statistics shifted to other episodes by a varying offset are `fail`; whole-dataset statistics where only the mean differs are `review` |

Each check gives `pass`, `fail`, `review` (not enough data, or a precondition
does not hold; the reason is written next to it) or not applicable (the check
does not apply to this data; written as `info` in the CSV and JSON files).

## Inputs

| Input | Example |
|---|---|
| One MCAP file (ROS 2 CDR or Foxglove protobuf messages) | `rec_001.mcap` |
| One ROS 2 bag in the SQLite format, or its folder | `rosbag2_2026_12_01/` |
| A folder of MCAP files or bags | `recordings/` |
| A LeRobot dataset folder or Hugging Face Hub name | `<user>/<dataset>` |
| An AgiBot World folder | `agibot_task_327/` |

## Output

The output folder (default `./ts_check`, or `$PHYAI_DATA/dataset_quality/ts_check` when that variable is set) gets four CSV files, the full result
`ts_result.json`, an HTML report `ts_report.html` and the same report as
`ts_report.pdf` (`wumai-phyai report` rebuilds both from the JSON). The end of the
report explains what each check (T0, T1, ...) looks at.

The PDF is printed by a Chrome, Edge or Chromium already installed on the
computer, run without a window; no extra Python package is needed. If none is
found the PDF is skipped with a message and the HTML is still written. Set
`PHYAI_DQ_BROWSER` to the browser's path if it is installed somewhere unusual;
`--no-pdf` turns the PDF off.

| File | One row per | Contents |
|---|---|---|
| `ts_streams.csv` | stream of a recording | T0, T1, T4, T5, V1, V2, F1, Q1 results and reasons; frame rates, lost frames, resolution |
| `ts_pairs.csv` | stream and reference stream | T3 result, largest offset, number of samples over 20 ms |
| `ts_summary.csv` | recording | the worst result of each check over all streams |
| `ts_dataset.csv` | dataset check and stream name | C1, U1, M1, M2, M3, M4, M6 results and reasons |

The exit code is 1 if any check is `fail`, otherwise 0 (`review` is not a
failure), so `wumai-phyai check` can stop a collection pipeline.

To try it without real data, check the folders in `samples/` (see
[Sample data](#sample-data)).

## Sample data

The only sample data shipped with the tool are its own synthetic recordings in
`samples/` (CC BY 4.0, see Licences). Each is 10 s of ROS 2 messages: a 30 fps
640x480 camera (`/cam/image_raw`; the image data is a 4-byte frame counter, so
frames differ but carry no picture) and follower and leader joints at 100 Hz.

| Folder | What it is | Expected result |
|---|---|---|
| `samples/good/` | 3 recordings with no fault, plus `declare.yaml` (frame rates, camera intrinsics, scene: what a real rig records in its metadata) | every check `pass`; T0, F1, M6 not applicable |
| `samples/faulty/` | 12 recordings with one known fault each, plus `expected.json` (the fault and the expected verdicts of each) | the table below |
| `samples/reference/good/`, `samples/reference/faulty/` | our results for the two folders: `ts_report.html` and the CSV files | |

| Sample in `samples/faulty/` | Fault | Checks it trips |
|---|---|---|
| `zero_cmd.mcap` | leader command header.stamp always 0 | T1 fail |
| `mixed_clock.mcap` | follower on the boot clock, the others on wall time | T2 fail, T3 review |
| `synthetic.mcap` | camera stamps = frame index x period | T3 review |
| `bursty.mcap` | camera written 4 frames at a time | T3 review, V2 review |
| `offset_hidden.mcap` | camera 25 ms late, hidden below the 100 Hz joint period | T3 pass with a note |
| `offset_10hz.mcap` | two 10 Hz sensors 30 ms apart | T3 pass with a receive-time note |
| `backwards.mcap` | two camera stamps swapped | T4 fail |
| `drops.mcap` | 3 camera frames lost, the sequence numbers have the holes | T5 fail |
| `driver_drops.mcap` | the camera driver drops every 2nd-3rd frame, no holes in the sequence numbers | T5 fail, V2 fail |
| `low_res.mcap` | camera 320x240 | V1 fail (and C1 fail for the folder) |
| `low_fps.mcap` | camera at 15 fps | V2 fail |
| `frozen.mcap` | 10 frames repeat the previous image, stamps still advance | Q1 review |

Checked without a declare file, `samples/faulty/` also gets M1 `review` (sensor
parameters not declared): that is what your own data gets when its metadata does
not carry them.

How to use them:

- **After installing**: check both folders. Your `ts_summary.csv`, `ts_streams.csv`,
  `ts_pairs.csv` and `ts_dataset.csv` should equal the ones in `samples/reference/`.
  If they differ, the install is wrong (or the tool version differs from the
  samples), not the data.
- **When your own data fails a check**: find that check in the table above, open the
  same check in `samples/reference/faulty/ts_report.html` and compare the numbers and
  the reason. The sample shows what the fault looks like with nothing else wrong.
- **To regenerate them**: `python make_mcap_fixtures.py --samples samples` (needs
  the `[test]` extra) writes the same files byte for byte;
  `python make_mcap_fixtures.py --out DIR` writes the single fixtures used by the
  tests, including a fault-free `clean.mcap`.

The tool reads the formats listed under Inputs; bring your own data in one of
them.

## Limitations: what it is not

- It checks timing and recording metadata only, not what the data shows, and
  not labels.
- It is not a standard certification; see "What it checks" above.
- LeRobot datasets store computed timestamps (frame index / fps), not capture
  times. On them T3 cannot measure the real offset between camera and joints;
  T0 says so and T3 becomes `review`.
- T3 sees the offset that varies over time. A fixed clock offset larger than
  half a frame period cannot be told apart from a frame shift; when an MCAP
  file also stores receive times, the report gives a hint.
- Q1 compares image bytes; it does not judge H.264/H.265 video streams.
- `.db3` bags were tested only with ROS 2 Humble recordings.
- The desktop window is in English only; the HTML and PDF reports are in Chinese.
- Not tested yet: Windows 10, and macOS.
- It is an offline check of finished recordings, not a live monitor of a
  collection rig.

## FAQ

**Does it send my data anywhere?** No. It reads files on your computer and
writes the results to a local folder (default `./ts_check`). Only a Hugging Face Hub name as input makes it
download that dataset from the Hub.

**Does it need ROS 2?** No. It reads MCAP files and `.db3` bags with plain
Python packages; ROS 2 does not have to be installed.

**What is the difference between `fail` and `review`?** `fail` means a check
found a fault in the data (for example lost frames or timestamps that go back);
`review` means a person should look: there was not enough data, or a
precondition does not hold, and the reason is written next to it. Only `fail` makes the exit code 1.

**Why is T3 `review` on my LeRobot dataset?** LeRobot stores timestamps
computed from the frame index, not capture times, so the real offset between
camera and joints cannot be measured from them (see Limitations).

## Support

Questions, bugs and requests: open an issue at
https://github.com/wumaizhitong/wumai-phyai/issues. Please include the command you
ran, the output of `wumai-phyai --version`, and, if you can share it, a small
recording that shows the problem (remove anything private first).

## Licences

- Code: [Apache-2.0](LICENSE), see also [NOTICE](NOTICE).
- Documentation, sample reports, the screenshot above and the synthetic test
  recordings: CC BY 4.0.
- Documentation licence text: https://creativecommons.org/licenses/by/4.0/
- If you use the tool or its reports in your work, we ask you to cite it
  ([CITATION.cff](CITATION.cff)); this is a request, not a licence condition.
  The HTML reports carry the line
  "由开源工具 wumai-phyai 生成（苏州物脉智通科技有限公司）· 本报告不是认证 · http://www.wumaizhitong.com"
  ("generated by the open-source tool wumai-phyai (Suzhou Wumai Zhitong Technology Co., Ltd.);
  shows only the timestamp check results of the data checked, not a certification")
  under the title and at the end by default; `--footer ""` removes it.
- A report is not a certification: it cannot be used to claim that a dataset
  conforms to YD/T 6771 or any other standard.
- Datasets keep their own licences; the tool being free does not make a
  dataset free to use. Check each dataset's licence before you use it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Every commit is signed off
(`git commit -s`, Developer Certificate of Origin); no CLA.

## Roadmap

- 0.1: the checks above for MCAP, ROS 2 `.db3`, LeRobot and AgiBot World;
  command line, CSV, HTML and PDF report, desktop window.
- Offline: image-based checks of the time synchronization between more data
  sources, and timing correction of recorded data.
- Online: live checks on the collection rig while recording (camera frame
  timing), with real-time correction.
- Support for more vendor data formats.

Plans and bugs are tracked in GitHub Issues, grouped by milestone.
