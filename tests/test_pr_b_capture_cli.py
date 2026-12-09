"""PR-B regression tests using private capture and storage fixtures."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.inference import run_weapon_demo as cli
from src.pipeline.capture import FrameSource
from src.pipeline.demo_worker import _DetectionLog
from src.pipeline.timestamp_sidecar import TimestampSidecar
from src.pipeline.track_voting import TrackClassVoter


class FakeCapture:
    def __init__(
        self,
        frames: int,
        *,
        total: int = 1,
        rewind: str = "reject",
        opened: bool = True,
        read_error: Exception | None = None,
    ) -> None:
        self.frames = frames
        self.total = total
        self.rewind = rewind
        self.opened = opened
        self.read_error = read_error
        self.position = 0
        self.failed_reads = 0
        self.seeks = 0

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, object | None]:
        if self.position < self.frames:
            self.position += 1
            return True, object()
        self.failed_reads += 1
        if self.read_error is not None:
            raise self.read_error
        return False, None

    def get(self, prop: int) -> float:
        return {1: float(self.position), 5: 0.0, 7: float(self.total)}[prop]

    def set(self, prop: int, value: int) -> bool:
        self.seeks += 1
        if self.rewind == "raise":
            raise OSError("seek failed")
        if self.rewind == "stall":
            self.frames = 0
            self.position = value
            return True
        return False

    def release(self) -> None:
        self.opened = False


def fake_cv2(capture: FakeCapture) -> SimpleNamespace:
    return SimpleNamespace(
        VideoCapture=Mock(return_value=capture),
        CAP_PROP_POS_FRAMES=1,
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_COUNT=7,
        WND_PROP_VISIBLE=0,
        imshow=Mock(),
        getWindowProperty=Mock(return_value=1),
        waitKey=Mock(return_value=-1),
        destroyAllWindows=Mock(),
        error=RuntimeError,
    )


class CaptureTerminationTest(unittest.TestCase):
    def run_capture(
        self, capture: FakeCapture, *, loop_file: bool = False
    ) -> FrameSource:
        with patch.dict(sys.modules, {"cv2": fake_cv2(capture)}):
            with FrameSource(
                "clip.mp4", loop_file=loop_file, pace_file=False,
                max_consecutive_failures=2,
            ) as source:
                deadline = time.monotonic() + 3
                while not source.ended and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertTrue(source.ended)
            return source

    def test_clean_eof_keeps_final_packet_and_reason_after_release(self) -> None:
        capture = FakeCapture(1)
        source = self.run_capture(capture)
        self.assertEqual(source.end_reason, "eof")
        self.assertIsNone(source.end_error)
        self.assertEqual(capture.failed_reads, 1)
        packet = source.read()
        self.assertIsNotNone(packet)
        assert packet is not None
        self.assertEqual(packet[0], 1)

    def test_near_end_decode_failure_is_retried_without_rewind(self) -> None:
        capture = FakeCapture(1, total=2)
        source = self.run_capture(capture, loop_file=True)
        self.assertEqual(source.end_reason, "read_failures")
        self.assertEqual(capture.failed_reads, 2)
        self.assertEqual(capture.seeks, 0)

    def test_backend_end_position_alone_is_not_eof(self) -> None:
        capture = FakeCapture(1, total=2)
        read = capture.read

        def read_with_advanced_position() -> tuple[bool, object | None]:
            result = read()
            if not result[0]:
                capture.position = 2
            return result

        with patch.object(capture, "read", side_effect=read_with_advanced_position):
            self.assertEqual(self.run_capture(capture).end_reason, "read_failures")

    def test_rewind_rejection_exception_and_stall_are_terminal(self) -> None:
        for behavior, detail in (
            ("reject", "rejected the seek"), ("raise", "seek failed"),
            ("stall", "No frame decoded"),
        ):
            with self.subTest(behavior=behavior):
                capture = FakeCapture(1, rewind=behavior)
                source = self.run_capture(capture, loop_file=True)
                self.assertEqual(source.end_reason, "rewind_failed")
                self.assertIn(detail, source.end_error or "")
                self.assertEqual(capture.seeks, 1)
                self.assertEqual(source.loop_generation, int(behavior == "stall"))

    def test_release_preserves_a_deliberate_stop_as_none(self) -> None:
        with patch.dict(sys.modules, {"cv2": fake_cv2(FakeCapture(1))}):
            source = FrameSource("clip.mp4")
            source.pause()
            with source:
                self.assertFalse(source.ended)
            self.assertTrue(source.ended)
            self.assertIsNone(source.end_reason)
            self.assertIsNone(source.end_error)


class CliTerminationTest(unittest.TestCase):
    def run_cli(
        self, capture: FakeCapture, source: str, *extra: str
    ) -> tuple[int, str, str, list[dict], str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        cv2 = fake_cv2(capture)
        detector = SimpleNamespace(warmup=Mock(), track=Mock(return_value=[]))
        with tempfile.TemporaryDirectory() as temp:
            argv = ["run_weapon_demo.py", "--source", source, "--device", "cpu",
                    "--no-snapshots", "--log-dir", temp, *extra]
            # Fail promptly if the CLI ever returns to waiting on an ended
            # capture. A real q key would hide that regression.
            cv2.waitKey.side_effect = [-1] * 20 + [AssertionError("CLI did not exit")]
            with (
                patch.dict(sys.modules, {"cv2": cv2}),
                patch.object(sys, "argv", argv),
                patch.object(cli, "WeaponDetector", return_value=detector),
                patch.object(cli, "draw_annotations"),
                patch.object(cli, "draw_hud"),
                patch.object(cli, "fit_for_display"),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                result = cli.main()
            cv2.VideoCapture.assert_called_once_with(source)
            logs = "".join(
                path.read_text(encoding="utf-8") for path in Path(temp).glob("*.jsonl")
            )
        return result, stdout.getvalue(), stderr.getvalue(), [
            json.loads(line) for line in logs.splitlines()
        ], logs

    def test_cli_exits_on_failed_rewind_with_loop_enabled(self) -> None:
        result, stdout, stderr, _, _ = self.run_cli(FakeCapture(1), "clip.mp4", "--loop")
        self.assertEqual(result, 1)
        self.assertIn("rewind_failed", stderr)
        self.assertNotIn("Demo ended.", stdout)

    def test_cli_reports_decode_failure_after_showing_a_frame(self) -> None:
        capture = FakeCapture(1, total=2, read_error=OSError("decode stalled"))
        result, stdout, stderr, _, _ = self.run_cli(capture, "clip.mp4")
        self.assertEqual(result, 1)
        self.assertIn("video decoding stopped before EOF [read_failures]", stderr)
        self.assertIn("decode stalled", stderr)
        self.assertNotIn("Demo ended.", stdout)

    def test_camera_credentials_absent_from_console_and_jsonl(self) -> None:
        source = "rtsp://fixture-user:fixture-password@camera.invalid:554/private-path?token=fixture-token"
        capture = FakeCapture(1, read_error=OSError(f"capture failed for {source}"))
        result, stdout, stderr, records, logs = self.run_cli(capture, source)
        self.assertEqual(result, 1)
        self.assertIn("camera disconnected", stderr)
        self.assertEqual(records[0]["source"], "rtsp://camera.invalid:554")
        self.assertIn("rtsp://camera.invalid:554", stdout)
        for secret in ("fixture-user", "fixture-password", "private-path", "fixture-token"):
            self.assertNotIn(secret, stdout + stderr + logs)

    def test_camera_open_failure_redacts_console(self) -> None:
        source = "rtsp://fixture-user:fixture-password@camera.invalid"
        result, stdout, stderr, records, _ = self.run_cli(FakeCapture(0, opened=False), source)
        self.assertEqual(result, 1)
        self.assertIn("Could not open video source", stderr)
        self.assertNotIn("fixture-user", stdout + stderr)
        self.assertNotIn("fixture-password", stdout + stderr)
        self.assertEqual(records, [])


class BufferedWriteTest(unittest.TestCase):
    def test_sidecar_warns_once_and_disables_writes_after_short_write(self) -> None:
        handle = Mock()
        handle.write.return_value = 0
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as temp, redirect_stderr(stderr):
            with patch("src.pipeline.timestamp_sidecar.open", return_value=handle):
                sidecar = TimestampSidecar(Path(temp) / "recording.mp4")
            sidecar.write(14, 10.0)
            sidecar.write(15, 11.0)
            self.assertTrue(sidecar.disabled)
            self.assertEqual(handle.write.call_count, 1)
            self.assertIn("write failed at frame 14", stderr.getvalue())
            self.assertIn("short write", stderr.getvalue())

    def test_sidecar_flush_or_close_failure_warns_once_and_disables_writes(self) -> None:
        for operation in ("flush", "close"):
            with self.subTest(operation=operation):
                handle = Mock()
                getattr(handle, operation).side_effect = OSError("disk full")
                # Closing may itself retry the failed flush.
                if operation == "flush":
                    handle.close.side_effect = OSError("close also failed")
                stderr = io.StringIO()
                on_warning = Mock()
                with (
                    tempfile.TemporaryDirectory() as temp,
                    patch("src.pipeline.timestamp_sidecar.open", return_value=handle),
                    redirect_stderr(stderr),
                ):
                    sidecar = TimestampSidecar(Path(temp) / "recording.mp4", on_warning=on_warning)
                    getattr(sidecar, operation)()
                    sidecar.close()
                    sidecar.write(1, 10.0)
                self.assertTrue(sidecar.disabled)
                self.assertEqual(stderr.getvalue().count("WARNING:"), 1)
                self.assertIn(f"Timestamp sidecar {operation} failed", stderr.getvalue())
                on_warning.assert_called_once()
                handle.flush.assert_called_once()
                handle.close.assert_called_once()
                handle.write.assert_not_called()

    def test_detection_log_reports_buffered_detection_and_summary_write_failures(self) -> None:
        for record_type in ("detection", "run_summary"):
            with self.subTest(record_type=record_type):
                handle = Mock()

                def write(line: str) -> int:
                    if json.loads(line)["type"] == record_type:
                        raise OSError("buffer write failed")
                    return len(line)

                handle.write.side_effect = write
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    tempfile.TemporaryDirectory() as temp,
                    patch("src.pipeline.demo_worker.open", return_value=handle),
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                ):
                    log = _DetectionLog(
                        Path(temp), detector=object(), voter=TrackClassVoter(),
                        tracker="bytetrack.yaml",
                    )
                    if record_type == "detection":
                        handle.flush.side_effect = OSError("cleanup flush failed")
                        handle.close.side_effect = OSError("cleanup close failed")
                        self.assertFalse(log._write_line({"type": "detection"}))
                    log.close()
                    log.close()
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(stderr.getvalue().count("WARNING:"), 1)
                self.assertIn("buffer write failed", stderr.getvalue())
                handle.close.assert_called_once()

    def test_detection_log_final_flush_or_close_failure_warns_on_stderr(self) -> None:
        for operation, message in (
            ("flush", "detection log final flush failed"),
            ("close", "detection log close failed"),
        ):
            with self.subTest(operation=operation):
                handle = Mock()
                handle.write.side_effect = len
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    tempfile.TemporaryDirectory() as temp,
                    patch("src.pipeline.demo_worker.open", return_value=handle),
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                ):
                    log = _DetectionLog(
                        Path(temp), detector=object(), voter=TrackClassVoter(),
                        tracker="bytetrack.yaml",
                    )
                    getattr(handle, operation).side_effect = OSError("disk full")
                    log.close()
                    log.close()
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(stderr.getvalue().count("WARNING:"), 1)
                self.assertIn(message, stderr.getvalue())
                handle.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
