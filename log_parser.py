"""
log_parser.py
-------------
Parses raw log lines into structured records with numeric features
suitable for ML anomaly detection.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional


LOG_PATTERN = re.compile(
    r"(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+"
    r"(?P<level>\w+)\s+"
    r"service=(?P<service>\S+)\s+"
    r"cpu=(?P<cpu>[\d.]+)\s+"
    r"mem=(?P<mem>[\d.]+)\s+"
    r"latency_ms=(?P<latency>[\d.]+)\s+"
    r"status=(?P<status>\d+)"
)

LEVEL_MAP = {"INFO": 0, "DEBUG": 0, "WARN": 1, "WARNING": 1, "ERROR": 2, "CRITICAL": 3}


@dataclass
class LogRecord:
    raw: str
    timestamp: datetime
    level: str
    service: str
    cpu: float
    mem: float
    latency_ms: float
    status: int
    level_numeric: int = field(init=False)

    def __post_init__(self):
        self.level_numeric = LEVEL_MAP.get(self.level.upper(), 0)

    def to_features(self) -> List[float]:
        """Return numeric feature vector for ML model."""
        return [self.cpu, self.mem, self.latency_ms, float(self.status), float(self.level_numeric)]

    def feature_names(self) -> List[str]:
        return ["cpu", "mem", "latency_ms", "status", "level_numeric"]


def parse_line(line: str) -> Optional[LogRecord]:
    """Parse a single log line. Returns None if unrecognized format."""
    line = line.strip()
    if not line:
        return None
    match = LOG_PATTERN.match(line)
    if not match:
        return None
    g = match.groupdict()
    return LogRecord(
        raw=line,
        timestamp=datetime.strptime(g["timestamp"], "%Y-%m-%d %H:%M:%S"),
        level=g["level"],
        service=g["service"],
        cpu=float(g["cpu"]),
        mem=float(g["mem"]),
        latency_ms=float(g["latency"]),
        status=int(g["status"]),
    )


def parse_file(path: str) -> List[LogRecord]:
    """Parse all lines from a log file, skipping unparseable lines."""
    records = []
    for line in Path(path).read_text().splitlines():
        rec = parse_line(line)
        if rec:
            records.append(rec)
    return records


def parse_text(text: str) -> List[LogRecord]:
    """Parse log records from a raw string (used by the API)."""
    records = []
    for line in text.splitlines():
        rec = parse_line(line)
        if rec:
            records.append(rec)
    return records
