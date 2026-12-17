[English](README.md) | 中文

# wumai-phyai：机器人遥操作数据集质量检查

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/wumaizhitong/wumai-phyai/actions/workflows/ci.yml/badge.svg)](https://github.com/wumaizhitong/wumai-phyai/actions/workflows/ci.yml)

`wumai-phyai` 读取录好的机器人数据集，检查时间戳：相机流和关节流是否单调、是否达到声明的帧率、
彼此是否对齐、有没有丢帧。它也检查录制的元数据（传感器参数、单位、编号）。
全部在你自己的电脑上离线运行，不上传任何数据。

![合成测试录制的检查报告](images/report_sample.png)

*`samples/faulty/` 的 HTML 报告：工具自带的合成录制，每条带一种已知故障。*

状态：0.1.0，第一个正式版本。

## 安装和使用

Python 3.9 或更新（在 Windows 11 上测过 3.12，在 Ubuntu 上测过 3.10 和 3.12）。
先取得代码：`git clone https://github.com/wumaizhitong/wumai-phyai.git`，
或在 GitHub 页面下载 ZIP 并解压。

### Windows

**桌面窗口。** 双击解压后文件夹里的 `run_gui.cmd`。第一次运行时它会：找到 Python
（没有时提示用 winget 安装 Python 3.12，或告诉你去哪里下载）；问虚拟环境的名字
（直接回车用 `wumai-phyai`）；在 `%USERPROFILE%\venvs\` 下建虚拟环境；安装本工具和
`[gui,video]` 额外依赖（需要联网）；然后打开窗口。以后再双击直接打开窗口，只有文件夹里的文件
改过时才重新安装。

在窗口里选择文件或文件夹，可选填输出文件夹和声明文件
（`--declare`，见下文），按 Check。每条录制查完就显示结果。窗口和 `wumai-phyai check`
跑同样的检查，写同样的输出文件（见[输出](#输出)），只读你电脑上的文件。

`run_gui.cmd -Web` 在浏览器里打开页面而不是窗口；`run_gui.cmd -Reinstall` 重新安装；
`run_gui.cmd -SetupOnly` 只安装不打开窗口。

### Ubuntu

```bash
python3 -m venv .venv
.venv/bin/pip install .            # wumai-phyai 命令
.venv/bin/pip install ".[video]"   # 另装 PyAV，用于解码 LeRobot 视频
.venv/bin/pip install ".[gui]"     # 另装 pywebview，用于桌面窗口
```

`.venv/bin/wumai-phyai check <输入>` 检查数据集；`.venv/bin/wumai-phyai gui` 打开桌面窗口
（没装 pywebview 或加 `--web` 时，在浏览器里打开页面）。

### 命令和选项

```bash
wumai-phyai check <输入> [--out 目录] [--max-episodes N] [--reference 流名]
                     [--no-video] [--nominal-fps 文件.yaml] [--declare 文件.yaml]
                     [--footer 文字] [--no-pdf]
wumai-phyai report <ts_result.json> [--out 文件] [--footer 文字] [--no-pdf]
wumai-phyai gui [--web] [--port 端口] [--out 目录] [--no-browser]
wumai-phyai --version
```

- `--max-episodes N`：只查前 N 个片段（Hub 上的大数据集有用）。
- `--reference 流名`：T3 对比的参考流（默认第一条关节流）。
- `--no-video`：仅 LeRobot，不读也不下载视频（更快；跳过相机检查）。
- `--nominal-fps 文件.yaml`：MCAP 和 ROS 2 bag，数据里没写帧率时，给出每条流应有的帧率（用于 V2）。
- `--declare 文件.yaml`：补充数据里空着的元数据。只填空缺，数据里写了的值优先。键可以用 `*` 通配：

  ```yaml
  nominal_fps: {"/cam_*/image_raw": 30}
  resolution:  {"/cam_*/image_raw": 640x480}
  intrinsics:  {"/cam_*/image_raw": true}
  frame_id:    {/imu: imu_link}
  units:       {/imu: m/s^2, "/joints:effort": N*m, observation.state: rad}
  scene:       {scene_id: s01, scene_type: kitchen, scene_name: lab kitchen}
  ```

  YAML 文件读不了时，程序停止，退出码为 2。

需要登录的 Hugging Face Hub 数据集，请在自己电脑上运行 `huggingface-cli login`；
不要把 token 写进命令或配置文件。

## 快速上手

[安装](#安装和使用)之后，先检查仓库自带的两套样例数据（`samples/` 里，合成的 ROS 2 MCAP 录制，
约 1 MB），了解合格和不合格的结果分别是什么样。

**Windows 桌面窗口**：选择文件夹 `samples\good`，声明文件选 `samples\good\declare.yaml`，
输出文件夹填 `good_check`，按 Check；再选择 `samples\faulty`，输出文件夹填 `faulty_check`，
不选声明文件，按 Check。

**命令行**（Ubuntu）：

```bash
.venv/bin/wumai-phyai check samples/good --declare samples/good/declare.yaml --out good_check
.venv/bin/wumai-phyai check samples/faulty --out faulty_check
```

然后打开 `good_check/ts_report.html`（全部合格）和 `faulty_check/ts_report.html`
（每条录制带一种已知故障）。我们得到的结果在 `samples/reference/`；每个样例说明什么、
怎么比对，见[样例数据](#样例数据)。

检查自己的数据时，把 `samples/good` 换成文件、文件夹或 Hugging Face Hub 数据集名，见[输入](#输入)和[安装和使用](#安装和使用)。

## 检查什么

检查项依据我们对行业标准 YD/T 6771（《人工智能 关键基础技术 具身智能数据集质量要求及评价方法》）中时间戳和视频条款的理解。
结果不是认证。

0.1 版依据 YD/T 6771 和 SJ/T 12250 的报批稿。

| 检查 | 问什么 |
|---|---|
| T0 | 前提：时间戳是真实采集时刻，还是合成的（等间隔）或批量写入的？只写情况，结论记不适用；不是真实采集时间时，各路流之间的偏差量不准，T3 改为 `review`（两路都是合成的帧格子时除外：T3 合格，注明只是文件对齐） |
| T1 | 每条消息都有时间戳（序号可选） |
| T2 | 所有流使用同一时间单位和时钟（例如都是 UNIX 纳秒） |
| T3 | 每条流与参考流（默认第一条关节流）的偏差不超过 20 ms |
| T4 | 同一条流内，时间戳不重复、不倒退 |
| T5 | 每条流每个片段的丢帧不超过应有帧数的 0.1%（限值取自 SJ/T 12250 5.2.3 e，报批稿；本项目补充，YD/T 6771 没有丢帧条款） |
| V1 | 图像短边至少 480 像素 |
| V2 | 帧率至少 30 fps，只按实际录到的帧计算也要满足 |
| F1 | 任何字段在超过 5% 的消息里为空或 NaN 即不合格（整条录制都为空的字段记为"未录制"） |
| Q1 | 没有冻结帧（图像字节与上一帧相同）和重复帧；发现时为 `review` |
| C1 | 跨录制，同名流的编码、字段和图像尺寸一致（数据集级） |
| U1 | 同名字段在每条录制里声明的单位一致（数据集级） |
| M1 | 元数据给出传感器参数（相机分辨率、内参、帧率；关节采样率）和环境（场景编号、类型、名称） |
| M2 | 每条流和字段的名称能看出设备和数据形式；向量的每一维都有名称 |
| M3 | 每条录制有自己的编号，编号不重复（数据集级） |
| M4 | 写明坐标系和单位 |
| M6 | 数据与元数据一致（本项目补充；数据里没有这些声明时记不适用，如 MCAP、AgiBot）：声明的片段数和帧数、片段长度、视频帧、全局索引和存储的统计量。逐片段统计量错位到其他片段且偏移不固定为 `fail`；整个数据集的统计量只有均值不同为 `review` |

每项检查给出 `pass`（合格）、`fail`（不合格）、`review`（请核查：数据不够或前提不成立，旁边写明原因）
或不适用（这项检查不适用于这份数据；CSV 和 JSON 文件里写作 `info`）。

## 输入

| 输入 | 例子 |
|---|---|
| 一个 MCAP 文件（ROS 2 CDR 或 Foxglove protobuf 消息） | `rec_001.mcap` |
| 一个 SQLite 格式的 ROS 2 bag（`.db3`）或它所在的文件夹 | `rosbag2_2026_12_01/` |
| 一个装有 MCAP 文件或 bag 的文件夹 | `recordings/` |
| LeRobot 数据集文件夹或 Hugging Face Hub 名称 | `<用户>/<数据集>` |
| AgiBot World 文件夹 | `agibot_task_327/` |

## 输出

输出文件夹（默认 `./ts_check`；设了环境变量 `PHYAI_DATA` 时是 `$PHYAI_DATA/dataset_quality/ts_check`）里有四个 CSV 文件、完整结果 `ts_result.json`、HTML 报告 `ts_report.html`
和同样内容的 `ts_report.pdf`（`wumai-phyai report` 可以从 JSON 重新生成这两个）。报告末尾说明每项检查（T0、T1……）看什么。

PDF 由电脑上已装的 Chrome、Edge 或 Chromium 在无窗口模式下打印，不需要另装 Python 包。
找不到浏览器时跳过 PDF 并提示，HTML 照常生成。浏览器装在不常见的位置时，
把 `PHYAI_DQ_BROWSER` 设为它的路径；`--no-pdf` 关掉 PDF。

| 文件 | 每行是 | 内容 |
|---|---|---|
| `ts_streams.csv` | 一条录制里的一条流 | T0、T1、T4、T5、V1、V2、F1、Q1 结论和原因；帧率、丢帧、分辨率 |
| `ts_pairs.csv` | 一条流和参考流 | T3 结论、最大偏差、超过 20 ms 的样本数 |
| `ts_summary.csv` | 一条录制 | 每项检查在所有流上的最差结论 |
| `ts_dataset.csv` | 一项数据集检查和一个流名 | C1、U1、M1、M2、M3、M4、M6 结论和原因 |

有任何检查为 `fail` 时退出码为 1，否则为 0（`review` 不算失败），所以 `wumai-phyai check` 可以用来拦住采集流水线。

没有真实数据也能试：检查 `samples/` 里的文件夹（见[样例数据](#样例数据)）。

## 样例数据

工具只自带自己生成的合成录制，放在 `samples/`（CC BY 4.0，见许可证）。每条是 10 秒的
ROS 2 消息：30 fps、640x480 的相机（`/cam/image_raw`；图像数据是 4 字节的帧计数，
每帧不同，但没有画面内容），以及 100 Hz 的从臂和主臂关节。

| 文件夹 | 内容 | 预期结果 |
|---|---|---|
| `samples/good/` | 3 条无故障录制，加 `declare.yaml`（帧率、相机内参、场景：真实采集台会写进元数据的内容） | 全部 `pass`；T0、F1、M6 不适用 |
| `samples/faulty/` | 12 条录制，每条带一种已知故障，加 `expected.json`（每条的故障和预期结论） | 见下表 |
| `samples/reference/good/`、`samples/reference/faulty/` | 我们对这两个文件夹的检查结果：`ts_report.html` 和各 CSV 文件 | |

| `samples/faulty/` 里的样例 | 故障 | 触发的检查 |
|---|---|---|
| `zero_cmd.mcap` | 主臂指令的 header.stamp 一直是 0 | T1 fail |
| `mixed_clock.mcap` | 从臂用开机时钟，其他流用系统时间 | T2 fail，T3 review |
| `synthetic.mcap` | 相机时间戳 = 帧序号 x 周期 | T3 review |
| `bursty.mcap` | 相机每 4 帧一批写入 | T3 review，V2 review |
| `offset_hidden.mcap` | 相机晚 25 ms，被 100 Hz 关节周期掩盖 | T3 pass，带说明 |
| `offset_10hz.mcap` | 两个 10 Hz 传感器相差 30 ms | T3 pass，带接收时间说明 |
| `backwards.mcap` | 两个相机时间戳对调 | T4 fail |
| `drops.mcap` | 丢 3 帧相机，序号里有空缺 | T5 fail |
| `driver_drops.mcap` | 相机驱动每 2-3 帧丢一帧，序号没有空缺 | T5 fail，V2 fail |
| `low_res.mcap` | 相机 320x240 | V1 fail（文件夹级 C1 也 fail） |
| `low_fps.mcap` | 相机 15 fps | V2 fail |
| `frozen.mcap` | 10 帧重复上一帧图像，时间戳照常前进 | Q1 review |

不带声明文件检查 `samples/faulty/` 时还会得到 M1 `review`（没有声明传感器参数）：
元数据里没有这些参数的自有数据也会得到这个结果。

怎么用：

- **安装之后**：检查这两个文件夹。你得到的 `ts_summary.csv`、`ts_streams.csv`、
  `ts_pairs.csv`、`ts_dataset.csv` 应和 `samples/reference/` 里的完全相同。
  不同说明安装有问题（或工具版本和样例不一致），不是数据的问题。
- **自己的数据某项检查不合格时**：在上表找到这项检查，打开
  `samples/reference/faulty/ts_report.html` 里同一项，比对数字和原因。样例展示的是
  只有这一种故障时的样子。
- **重新生成**：`python make_mcap_fixtures.py --samples samples`（需要 `[test]` 额外依赖）
  逐字节生成相同的文件；`python make_mcap_fixtures.py --out 目录` 生成测试用的单个样例，
  包括无故障的 `clean.mcap`。

工具能读的格式见[输入](#输入)，请用其中一种格式的自己的数据。

## 局限：它不做什么

- 只查时间和录制元数据，不看数据内容，不查标注。
- 不是标准认证；见上文"检查什么"。
- LeRobot 数据集存的是算出来的时间戳（帧序号 / fps），不是采集时刻。在 LeRobot 上 T3 测不出相机与关节之间的真实偏差；
  T0 会写明这一点，T3 为 `review`。
- T3 看到的是随时间变化的偏差。大于半个帧周期的固定时钟偏差和整帧错位区分不开；
  MCAP 文件里也存了接收时间时，报告会给出提示。
- Q1 比较图像字节，不判断 H.264/H.265 视频流。
- `.db3` bag 只用 ROS 2 Humble 的录制测过。
- 桌面窗口只有英文界面；HTML 和 PDF 报告是中文。
- 还没测过：Windows 10、macOS。
- 它离线检查录好的数据，不是采集现场的实时监控。

## 常见问题

**会把我的数据传出去吗？** 不会。它只读你电脑上的文件，结果写到本地文件夹（默认 `./ts_check`）。只有输入是 Hugging Face Hub 数据集名时，才会从 Hub 下载那个数据集。

**需要装 ROS 2 吗？** 不需要。MCAP 文件和 `.db3` 包用普通 Python 包读取，不用装 ROS 2。

**`fail` 和 `review` 有什么区别？** `fail` 表示检查在数据里发现了问题（例如丢帧、时间戳倒退）；`review` 表示需要人看一下：数据不够，或前提条件不成立，原因写在旁边。只有 `fail` 会让退出码为 1。

**为什么我的 LeRobot 数据集 T3 是 `review`？** LeRobot 存的时间戳是按帧序号算出来的，不是采集时刻，所以从中量不出相机和关节之间的真实偏差（见"局限"）。

## 支持

问题、缺陷和需求：请在 https://github.com/wumaizhitong/wumai-phyai/issues 提 issue。
请附上运行的命令、`wumai-phyai --version` 的输出，能分享的话再附一段能复现问题的小录制（先去掉隐私内容）。

## 许可证

- 代码：[Apache-2.0](LICENSE)，另见 [NOTICE](NOTICE)。
- 文档、示例报告、上面的截图和合成测试录制：CC BY 4.0。
- 文档许可证全文：https://creativecommons.org/licenses/by/4.0/
- 在工作中用到本工具或它的报告，请引用（[CITATION.cff](CITATION.cff)）；这是请求，不是许可条件。
  HTML 报告标题下和最后默认各有一行
  "由开源工具 wumai-phyai 生成（苏州物脉智通科技有限公司）· 本报告不是认证 · http://www.wumaizhitong.com"；`--footer ""` 可以去掉。
- 报告不是认证，不能用来声称数据集符合 YD/T 6771 或其他标准。
- 数据集保留各自的许可证；工具免费不等于数据集可以随便用。使用前请核对每个数据集的许可证。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。每个提交都要签署（`git commit -s`，Developer Certificate of Origin）；不需要 CLA。

## 路线图

- 0.1：上述检查，支持 MCAP、ROS 2 `.db3`、LeRobot 和 AgiBot World；命令行、CSV、HTML 和 PDF 报告、桌面窗口。
- 离线：基于画面检查更多数据源之间的时间同步，并对录好的数据做时间校正。
- 在线：采集过程中在采集台上实时检查（相机帧时间），并实时校正。
- 支持更多厂商的数据格式。

计划和缺陷在 GitHub Issues 里跟踪，按里程碑分组。
