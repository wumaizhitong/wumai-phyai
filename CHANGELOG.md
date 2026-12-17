# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-16

First public version.

### Added

- `wumai-phyai check`: stream checks T0-T5 (timestamps), V1 (resolution),
  V2 (frame rate), F1 (missing values), Q1 (stuck readings), U1 (units), and
  dataset checks C1, F1, M1-M4, M6. Every result is pass, fail, review
  (a person must look) or info (does not apply). Exit code 1 on any fail,
  2 on a bad yaml file.
- `samples/`: a good and a faulty synthetic sample set with our reference
  results, to check an install and to compare your own results with.
- Inputs: MCAP (ROS 2 CDR and Foxglove protobuf), ROS 2 `.db3` bags
  (tested on Humble), LeRobot datasets (local folder or Hub name)
  and AgiBot World folders.
- `--declare FILE.yaml` to add frame rates, resolutions, camera intrinsics,
  frames, units and scene that the data does not state; `--nominal-fps`
  for frame rates of MCAP and ROS 2 bags; `--no-video` to skip reading
  LeRobot videos; `--max-episodes` for a quick look.
- Report: CSV, HTML and PDF (printed by a local Chrome, Edge or Chromium;
  no new dependency); `wumai-phyai report` rebuilds it from the CSV.
- `wumai-phyai gui`: desktop window (pywebview) or browser page for local
  files, with a Stop button that keeps the results so far.
- Synthetic recordings with known faults for every check, used by the tests.
- Tested on Windows 11 with Python 3.12 (command line and GUI); file paths
  inside datasets are compared with "/" on every system.
