# Copyright (c) 2026 Muddassir Rizwan, Faiz Hussain, Qaim Mehdi. Licensed under the MIT License.
"""Threaded frame capture (FR-01).

Wraps OpenCV ``VideoCapture`` (webcam index, video file path, or RTSP URL)
in a background thread that always keeps only the *latest* frame. Inference
therefore never falls behind a live stream: if processing is slower than
the camera, stale frames are dropped instead of queued.

OpenCV is imported lazily in :meth:`FrameSource.start`, so importing this
module (and running ``--help`` / unit tests) works without cv2 installed.
"""

from __future__ import annotations

import threading
import time
from types import TracebackType
from typing import Literal, Optional, Tuple, Union
from urllib.parse import urlsplit

# A frame is an OpenCV/numpy image. Typed loosely so this module needs no
# numpy import at module level.
Frame = object
FramePacket = Tuple[int, float, Frame]  # (frame_index, monotonic_ts, frame)
EndReason = Literal["eof", "read_failures", "rewind_failed"]
_NETWORK_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")

# Fallback frame rate for recording when the source reports no FPS
# (live cameras, or files OpenCV cannot probe). Shared by the runner
# and the CLI so both record at the same rate.
FALLBACK_FPS = 25.0
# How long release() waits for the reader thread before giving up.
READER_JOIN_TIMEOUT_S = 2.0
# Idle sleep in the reader loop (paused, or between failed reads).
READER_IDLE_SLEEP_S = 0.02


def source_label(source: str) -> str:
    """Show a camera's endpoint without credentials or URL path/query data."""
    if not source.lower().startswith(_NETWORK_PREFIXES):
        return source
    try:
        url = urlsplit(source)
        endpoint = url.netloc.rsplit("@", 1)[-1]
    except ValueError:
        return "<camera URL>"
    return f"{url.scheme}://{endpoint}" if endpoint else "<camera URL>"


class FrameSource:
    """Latest-frame video source running on its own thread.

    ``source`` is a webcam index (``0``), a video file path, or an RTSP URL;
    OpenCV accepts all three unchanged.

    Termination contract for the dashboard runner and CLI:

    * Read the terminal values after ``ended`` becomes true.
    * ``end_reason == "eof"`` means a non-looping file delivered its
      reported frame count and reached the reported end position.
    * ``"read_failures"`` means the retry budget was exhausted before
      proven EOF, or capture raised an exception. This includes live
      disconnects and files with unknown or incomplete frame counts.
    * ``"rewind_failed"`` means seeking at EOF failed, or reading the
      first frame after an accepted seek failed within the retry budget.
    * ``None`` with ``ended`` true means deliberate release. Releasing
      an ended reader preserves its reason. Startup failures raise
      without starting a reader, so ``ended`` remains false.
    * ``end_error`` is optional diagnostic text. ``read()`` retains
      the last packet. Present it if unseen, then handle termination
      regardless of the requested loop setting.
    """

    def __init__(
        self,
        source: Union[int, str],
        *,
        loop_file: bool = False,
        pace_file: bool = True,
        max_consecutive_failures: int = 50,
    ) -> None:
        self.source = source
        self.loop_file = loop_file
        self.pace_file = pace_file
        self.max_consecutive_failures = max_consecutive_failures
        self.source_fps: float = 0.0  # native FPS of a file source (0 = n/a)
        # Frames successfully read from the source (the inference
        # worker reports this in the detection log's run summary, so a
        # log can say how many frames the capture saw vs processed).
        self.frames_seen: int = 0
        # Generations of the looped file: incremented on every
        # successful rewind (``loop_file``). Consumers watch this to
        # reset per-clip state (tracker, voter) when a clip restarts
        # — otherwise end-of-clip tracks bleed into frame 1.
        self.loop_generation: int = 0
        self._cap: Optional[object] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None
        self._running = False
        self._ended = False
        self._end_reason: EndReason | None = None
        self._end_error: Optional[str] = None
        self._paused = threading.Event()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "FrameSource":
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - environment issue
            raise RuntimeError(
                "opencv-python is not installed; run: pip install opencv-python"
            ) from exc
        try:
            self._cap = cv2.VideoCapture(self.source)
            opened = self._cap.isOpened()
        except Exception as exc:
            self.release()
            detail = (
                "OpenCV could not initialize the network capture"
                if self._is_network_source() else str(exc)
            )
            raise RuntimeError(f"Could not open video source: {detail}") from None
        if not opened:
            self.release()
            raise RuntimeError(
                f"Could not open video source: {source_label(str(self.source))!r}"
            )
        if self._is_file_source():
            fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.source_fps = fps if 1.0 <= fps <= 240.0 else 0.0
        self._running = True
        self._thread = threading.Thread(
            target=self._reader_loop, name="sentinel-capture", daemon=True
        )
        self._thread.start()
        return self

    def release(self) -> None:
        self._running = False
        self._paused.clear()
        if self._thread is not None:
            self._thread.join(timeout=READER_JOIN_TIMEOUT_S)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def pause(self) -> None:
        """Freeze frame capture (holds file position; keeps live camera open)."""
        self._paused.set()

    def resume(self) -> None:
        """Resume frame capture from the paused position."""
        self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def __enter__(self) -> "FrameSource":
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    # -- reading -----------------------------------------------------------

    @property
    def ended(self) -> bool:
        """True after the reader exits, including after deliberate release."""
        return self._ended

    @property
    def end_reason(self) -> EndReason | None:
        """Terminal reason documented on :class:`FrameSource`."""
        return self._end_reason

    @property
    def end_error(self) -> Optional[str]:
        """Optional failure detail safe to include in application logs."""
        return self._end_error

    @property
    def is_live(self) -> bool:
        """True for webcams and network streams (which never EOF — if
        one ends, it died); False for video files."""
        return not self._is_file_source()

    def read(self) -> Optional[FramePacket]:
        """Return the newest ``(frame_index, timestamp, frame)`` or None.

        The frame is shared, not copied — copy it before drawing on it.
        ``frame_index`` increases by 1 per captured frame, so callers can
        skip packets they have already processed.
        """
        with self._lock:
            return self._latest

    # -- internals ----------------------------------------------------------

    def _is_network_source(self) -> bool:
        return isinstance(self.source, str) and self.source.lower().startswith(
            _NETWORK_PREFIXES
        )

    def _is_file_source(self) -> bool:
        return isinstance(self.source, str) and not self._is_network_source()

    def _reader_loop(self) -> None:
        import cv2

        # The try/finally guarantees _ended is set even if read()
        # raises (e.g. after release() timed out joining this thread):
        # without it the display loop would wait forever on a dead
        # reader with _ended still False.
        awaiting_rewind_frame = False
        try:
            assert self._cap is not None
            index = 0
            frames_in_pass = 0
            failures = 0
            while self._running:
                if self._paused.is_set():
                    if not self._is_file_source():
                        # Keep live camera/RTSP buffer drained while frozen so
                        # resuming immediately delivers fresh frames.
                        self._cap.grab()
                    time.sleep(READER_IDLE_SLEEP_S)
                    continue
                tick = time.monotonic()
                ok, frame = self._cap.read()
                if not self._running:
                    break
                if not ok or frame is None:
                    if self._is_at_eof(cv2, frames_in_pass):
                        if not self.loop_file:
                            self._end_reason = "eof"
                            break
                        awaiting_rewind_frame = True
                        if not self._rewind(cv2):
                            self._end_reason = "rewind_failed"
                            self._end_error = "OpenCV rejected the seek to frame 0."
                            break
                        frames_in_pass = 0
                        failures = 0
                        continue
                    failures += 1
                    if failures >= self.max_consecutive_failures:
                        if awaiting_rewind_frame:
                            self._end_reason = "rewind_failed"
                            self._end_error = "No frame decoded after the seek to frame 0."
                        else:
                            self._end_reason = "read_failures"
                        break
                    time.sleep(READER_IDLE_SLEEP_S)
                    continue
                awaiting_rewind_frame = False
                failures = 0
                index += 1
                frames_in_pass += 1
                self.frames_seen += 1
                with self._lock:
                    self._latest = (index, time.monotonic(), frame)
                # A file would otherwise be decoded as fast as the CPU allows;
                # pace it to its native frame rate so playback looks like video.
                # Live sources (webcam/RTSP) arrive at their own rate already.
                if self.pace_file and self.source_fps > 0 and self._is_file_source():
                    remaining = (1.0 / self.source_fps) - (time.monotonic() - tick)
                    if remaining > 0:
                        time.sleep(remaining)
        except Exception as exc:
            if self._running:
                self._end_reason = (
                    "rewind_failed" if awaiting_rewind_frame else "read_failures"
                )
                self._end_error = (
                    "OpenCV raised while reading the network capture."
                    if self._is_network_source() else str(exc)
                )
        finally:
            self._ended = True

    def _is_at_eof(self, cv2_module: object, frames_in_pass: int) -> bool:
        """Require both the decoded count and the reported end position.

        Live sources never EOF. Anything that cannot be probed (no
        frame count, a failed ``get``) answers False — an unprovable
        EOF is treated as a read failure, the safer direction.
        """
        if not self._is_file_source() or self._cap is None:
            return False
        try:
            total = float(self._cap.get(cv2_module.CAP_PROP_FRAME_COUNT) or 0)
            pos = float(self._cap.get(cv2_module.CAP_PROP_POS_FRAMES) or 0)
        except Exception:
            return False
        return 0 < total <= frames_in_pass and pos >= total

    def _rewind(self, cv2_module: object) -> bool:
        """Restart a file source at frame 0 (used when ``loop_file``)."""
        assert self._cap is not None
        rewound = bool(self._cap.set(cv2_module.CAP_PROP_POS_FRAMES, 0))
        if rewound:
            self.loop_generation += 1
        return rewound
