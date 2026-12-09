# Copyright (c) 2026 Muddassir Rizwan, Faiz Hussain, Qaim Mehdi. Licensed under the MIT License.
"""Per-frame timestamps for a raw recording (the timestamp sidecar).

A raw recording on its own does not preserve true timing: the display
thread records the frames it happens to see, and for a webcam it writes
at the 25 FPS fallback because ``source_fps`` is 0 — so a recording
plays back at the wrong speed when the display thread falls behind.
The sidecar fixes that: one JSONL line per recorded frame,
``{"frame_index": i, "ts": <monotonic seconds>}``, written next to the
recording as ``<recording>.timestamps.jsonl``. The detection log joins
on ``frame_index`` (its ``monotonic_s`` is the same packet timestamp),
so the sidecar lets the replay benchmark tag intervals against the
exact video frames.

Shared by the UI runner's display thread and the CLI demo's recording
loop, so both recording paths write the same format. Like the
detection log, a sidecar failure (unwritable path, full disk) only
disables the sidecar with one WARNING — recording continues.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable


def sidecar_path_for(recording_path: str | Path) -> Path:
    """``<recording>.timestamps.jsonl`` for a recording path."""
    return Path(f"{recording_path}.timestamps.jsonl")


# Buffered writes are flushed every N lines, mirroring
# _DetectionLog's LOG_FLUSH_EVERY_LINES in demo_worker.py: a crash
# must not truncate the sidecar to whatever fit in the buffer.
SIDECAR_FLUSH_EVERY_LINES = 50


class TimestampSidecar:
    """One JSONL line per recorded frame: frame_index + monotonic ts."""

    def __init__(
        self, recording_path: str | Path, *, on_warning: Callable[[str], None] | None = None,
    ) -> None:
        self.path = sidecar_path_for(recording_path)
        self._on_warning = on_warning
        self._handle: object | None = None
        self._broken = False
        self._lines_since_flush = 0
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.path, "w", encoding="utf-8", buffering=8192)
        except Exception as exc:
            self._report_failure(f"Timestamp sidecar open failed for {self.path}: {exc}")

    def __enter__(self) -> "TimestampSidecar":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def disabled(self) -> bool:
        """True after an I/O failure disables the sidecar."""
        return self._broken

    def write(self, frame_index: int, ts: float) -> None:
        """Append one line for a recorded frame (no-op if disabled)."""
        if self._broken or self._handle is None:
            return
        try:
            line = json.dumps(
                {"frame_index": int(frame_index), "ts": round(float(ts), 6)}
            ) + "\n"
            if self._handle.write(line) != len(line):
                raise OSError("short write")
            self._lines_since_flush += 1
            if self._lines_since_flush >= SIDECAR_FLUSH_EVERY_LINES:
                self.flush()
        except Exception as exc:
            self._report_failure(
                f"Timestamp sidecar write failed at frame {frame_index} for {self.path}: {exc}"
            )
            self.close()

    def _report_failure(self, message: str) -> None:
        if self._broken:
            return
        self._broken = True
        print(f"WARNING: {message}", file=sys.stderr)
        if self._on_warning is not None:
            self._on_warning(message)

    def flush(self) -> None:
        if self._handle is None or self._broken:
            return
        try:
            self._handle.flush()
            self._lines_since_flush = 0
        except Exception as exc:
            try:
                self._report_failure(f"Timestamp sidecar flush failed for {self.path}: {exc}")
            finally:
                self._close_handle()

    def close(self) -> None:
        self.flush()
        self._close_handle()

    def _close_handle(self) -> None:
        handle, self._handle = self._handle, None
        self._lines_since_flush = 0
        if handle is None:
            return
        try:
            handle.close()
        except Exception as exc:
            self._report_failure(f"Timestamp sidecar close failed for {self.path}: {exc}")
