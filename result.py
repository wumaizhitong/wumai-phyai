"""Checker output (interface two): findings per recording and dataset, saved as one JSON.

Verdicts: "pass", "fail" (exit code 1), "review" (always with a `hint`) and "info".
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

SCHEMA = 1
VERDICTS = ("pass", "fail", "review", "info")
SCOPES = ("stream", "pair", "recording", "dataset")


@dataclass
class Finding:
    check: str                      # T0-T5, V1, V2, F1, Q1; C1, U1, M1-M4, M6 (dataset)
    scope: str                      # stream, pair, recording, dataset
    target: str = ""                # stream name, or "stream|reference"; "" above stream level
    verdict: str = "pass"
    reason: str = ""                # one sentence; required for anything but pass / info
    first_ns: Optional[int] = None  # first occurrence, relative to the recording start
    count: Optional[int] = None
    values: dict = field(default_factory=dict)
    note: str = ""
    hint: str = ""                  # review: what to check (required for review)

    def __post_init__(self):
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict {self.verdict!r} not in {VERDICTS}")
        if self.scope not in SCOPES:
            raise ValueError(f"scope {self.scope!r} not in {SCOPES}")


@dataclass
class RecordingResult:
    name: str
    source: str
    skipped: dict = field(default_factory=dict)   # {topic: reason}
    streams: list = field(default_factory=list)   # per-stream statistics rows (no verdicts)
    pairs: list = field(default_factory=list)     # per-pair statistics rows, keys a, b, ...
    findings: list = field(default_factory=list)

    def of(self, check=None, scope=None, target=None):
        return [f for f in self.findings if (check is None or f.check == check)
                and (scope is None or f.scope == scope)
                and (target is None or f.target == target)]

    def worst(self, check):
        """Recording-level verdict of one check: fail > review > pass > info; event-stream findings count only when nothing else was assessed."""
        fs = self.of(check)
        assessed = [f for f in fs if not f.reason.startswith("event stream")]
        fs = assessed or fs
        if not fs:
            return Finding(check, "recording", verdict="info", reason="no stream")
        for word in ("fail", "review"):
            bad = [f for f in fs if f.verdict == word]
            if bad:   # the reason of the worst one (highest loss rate for T5), else the first
                top = max(bad, key=lambda f: f.values.get("missing_rate", -1.0))
                return Finding(check, "recording", verdict=word, reason=top.reason,
                               count=len(bad), hint=top.hint)
        if any(f.verdict == "pass" for f in fs):
            return Finding(check, "recording")
        return Finding(check, "recording", verdict="info", reason=fs[0].reason)


@dataclass
class DatasetResult:
    results: list = field(default_factory=list)   # RecordingResult
    findings: list = field(default_factory=list)  # dataset scope (C1, U1, M1-M4, M6)
    tool_version: str = ""
    params: dict = field(default_factory=dict)    # thresholds and options used
    created: str = ""                             # ISO time
    schema: int = SCHEMA

    def all_findings(self):
        for r in self.results:
            yield from r.findings
        yield from self.findings

    def has_fail(self):
        return any(f.verdict == "fail" for f in self.all_findings())


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def to_json(res, indent=1):
    return json.dumps(asdict(res), default=_plain, indent=indent, ensure_ascii=False)


def from_json(text):
    d = json.loads(text)
    if d.get("schema") != SCHEMA:
        raise ValueError(f"result schema {d.get('schema')!r}, this tool reads {SCHEMA}")
    recs = [RecordingResult(**{**r, "findings": [Finding(**f) for f in r["findings"]]})
            for r in d.pop("results")]
    fs = [Finding(**f) for f in d.pop("findings")]
    return DatasetResult(results=recs, findings=fs, **d)
