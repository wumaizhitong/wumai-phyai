"""Command line entry point: wumai-phyai <command> ...

  wumai-phyai check <src> [--out DIR] [--max-episodes N] [--reference S] [--declare F.yaml] [--nominal-fps F.yaml]
                 timestamp checks; writes ts_result.json, ts_report.html and CSV
  wumai-phyai report <ts_result.json> [--out FILE] [--footer TEXT]
                 HTML report from a result file again (e.g. another footer)
  wumai-phyai gui [--web] [--out DIR]
                 window (or browser page) that runs the check and shows the results
"""

import sys

try:  # installed as the wumai_phyai package, or run from this folder
    from . import __version__, check_timestamps, ts_report
except ImportError:
    import check_timestamps
    import ts_report
    __version__ = "dev"

def _gui(argv):  # imported on use: the check does not need the GUI code
    try:
        from . import gui
    except ImportError:
        import gui
    return gui.main(argv)


COMMANDS = {"check": check_timestamps.main, "report": ts_report.main, "gui": _gui}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-V", "--version"):
        print(f"wumai-phyai {__version__}")
        return 0
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.strip(), file=sys.stderr)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
