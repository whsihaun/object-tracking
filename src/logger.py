"""Run logger for the Jetson control loop: CSV rows written by a separate thread + a JSON run header.

AGENTS.md section 8 minimum fields come first in every CSV; extra fields (docs/design/09 list) follow.
docs/design/09: logging stays out of the control loop -- log() only puts the row on a queue (a full
queue drops the row and counts it, it never blocks the loop); a writer thread writes the rows and
flushes once a second. The CSV has one header row and no comment lines, so
`python3 tools/check_log.py <csv> --rate 100` reads it directly (AGENTS.md 4-5).

The header `<run_id>-orin.json` is written when the run starts (so a crash still leaves it) and
rewritten at close. It records actual values, not hashes: git commit and uncommitted files, Python,
`nvpmodel -q`, one `tegrastats` line (AGENTS.md section 8), the CPU frequency settings per cluster
(`cpu_clocks`: governor, min / max, `fixed` after `sudo jetson_clocks`), the run settings as given,
and at close the rows written / dropped, a caller summary (e.g. laser OFF counts per reason,
docs/design/08) and the CPU frequency settings again (`cpu_clocks_end`).

Files: logs/runs/<run_id>-orin.csv / .json (assumption: same folder as the target mover logs,
docs/design/16 section 8). An existing run is never overwritten. Written for this project: none of
the base repositories (third_party/) has a logger.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_FIELDS = ("t", "tick", "frame_ts", "u_px", "v_px", "detected", "pan_deg", "tilt_deg", "laser_on", "proc_ms")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_STOP = object()


def _command(cmd, timeout=5.0) -> str:
    """Output of a short read-only command, or 'unavailable: …' (never raises)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable: {type(e).__name__}: {e}"
    out = (p.stdout + p.stderr).strip()
    return out if p.returncode == 0 else f"unavailable: exit {p.returncode}: {out}"


def tegrastats_line() -> str:
    """One tegrastats sample (tegrastats runs until stopped, so run it under `timeout`)."""
    try:
        p = subprocess.run(["timeout", "2", "tegrastats", "--interval", "500"],
                           capture_output=True, text=True, timeout=5.0)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable: {type(e).__name__}: {e}"
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return lines[0].strip() if lines else f"unavailable: exit {p.returncode}: {p.stderr.strip()}"


CPUFREQ = Path("/sys/devices/system/cpu/cpufreq")


def cpu_clocks(root=CPUFREQ) -> dict:
    """CPU frequency settings per cluster, read from sysfs without sudo (AGENTS.md 4-4).

    A tegrastats line is one instant: under the schedutil governor it can show every core at the
    maximum (the 2026-12-13 0358 run did), so it cannot tell a fixed clock from a free one.
    `sudo jetson_clocks` raises scaling_min_freq to the maximum; `fixed` is True when every cluster's
    min equals its max. Values in kHz as sysfs gives them. Never raises.
    """
    root = Path(root)
    policies = sorted(root.glob("policy*")) if root.is_dir() else []
    if not policies:
        return {"fixed": None, "policies": {}, "error": f"no cpufreq policy under {root}"}
    out = {}
    for p in policies:
        entry = {}
        for key, name in (("cpus", "related_cpus"), ("governor", "scaling_governor"),
                          ("min_khz", "scaling_min_freq"), ("max_khz", "scaling_max_freq"),
                          ("hw_max_khz", "cpuinfo_max_freq"), ("cur_khz", "scaling_cur_freq")):
            try:
                text = (p / name).read_text().strip()
            except OSError as e:
                entry[key] = f"unavailable: {type(e).__name__}"
                continue
            entry[key] = int(text) if key.endswith("_khz") and text.isdigit() else text
        out[p.name] = entry
    mins = [e.get("min_khz") for e in out.values()]
    maxs = [e.get("max_khz") for e in out.values()]
    known = all(isinstance(v, int) for v in mins + maxs)
    return {"fixed": all(a == b for a, b in zip(mins, maxs)) if known else None, "policies": out}


def git_state() -> dict:
    sha = _command(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    status = _command(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    if status.startswith("unavailable"):
        return {"git_sha": sha, "git_dirty": None, "git_dirty_files": [status]}
    files = status.splitlines()
    return {"git_sha": sha, "git_dirty": bool(files), "git_dirty_files": files[:50]}


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and not math.isfinite(v):
        return ""                 # NaN / inf would break the numeric checks; an empty cell is visible
    return v


class RunLogger:
    def __init__(self, run_id: str, out_dir=None, extra_fields=(), settings=None,
                 queue_size: int = 10000, flush_s: float = 1.0) -> None:
        if not _RUN_ID.match(run_id or ""):
            raise ValueError(f"run_id {run_id!r}: use letters, digits, '.', '_', '-' (e.g. 2026-12-01-r01)")
        self.fields = MIN_FIELDS + tuple(extra_fields)
        if len(set(self.fields)) != len(self.fields):
            raise ValueError(f"duplicate field names in {self.fields}")
        out = Path(out_dir) if out_dir is not None else ROOT / "logs" / "runs"
        out.mkdir(parents=True, exist_ok=True)
        self.csv_path = out / f"{run_id}-orin.csv"
        self.json_path = out / f"{run_id}-orin.json"
        for p in (self.csv_path, self.json_path):
            if p.exists():
                raise FileExistsError(f"{p} exists; a run is never overwritten (AGENTS.md 4-5)")
        self.rows_written = 0
        self.rows_dropped = 0
        self._flush_s = flush_s
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.header = {
            "run_id": run_id, "board": "jetson", "csv": self.csv_path.name, "fields": list(self.fields),
            "start_wall": time.strftime("%Y-%m-%d %H:%M:%S %z"), "start_monotonic_s": time.monotonic(),
            "python": sys.version.split()[0], "platform": platform.platform(),
            **git_state(),
            "nvpmodel": _command(["nvpmodel", "-q"]), "tegrastats": tegrastats_line(),
            "cpu_clocks": cpu_clocks(),
            "settings": dict(settings or {}), "status": "running",
        }
        self._write_header()
        self._file = open(self.csv_path, "x", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(self.fields)
        self._thread = threading.Thread(target=self._writer, name="run-logger", daemon=True)
        self._thread.start()
        self._closed = False

    def log(self, row: dict) -> bool:
        """Queue one row (control-loop side, never blocks). Returns False if the row was dropped."""
        unknown = set(row) - set(self.fields)
        if unknown:
            raise ValueError(f"unknown log fields {sorted(unknown)}; declare them in extra_fields")
        try:
            self._q.put_nowait([_cell(row.get(f)) for f in self.fields])
            return True
        except queue.Full:
            self.rows_dropped += 1
            return False

    def _write_row(self, cells) -> None:
        self._csv.writerow(cells)

    def _writer(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                item = None
            if item is _STOP:
                break
            if item is not None:
                self._write_row(item)
                self.rows_written += 1
            if time.monotonic() - last_flush >= self._flush_s:
                self._file.flush()
                last_flush = time.monotonic()
        self._file.flush()

    def _write_header(self) -> None:
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.header, indent=2, ensure_ascii=False, default=str) + "\n")
        tmp.replace(self.json_path)

    def close(self, summary=None) -> None:
        """Write every queued row, close the CSV and finish the header. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._q.put(_STOP)
        self._thread.join()
        self._file.close()
        self.header.update({
            "status": "closed", "end_wall": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "end_monotonic_s": time.monotonic(), "rows_written": self.rows_written,
            "rows_dropped": self.rows_dropped, "summary": dict(summary or {}),
            "cpu_clocks_end": cpu_clocks(),         # a change during the run shows as a difference
        })
        self._write_header()

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close({"exit": f"exception {exc_type.__name__}" if exc_type else "normal"})
        return False
