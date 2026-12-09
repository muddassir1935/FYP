"""PR-C web runner regressions with private capture and storage fixtures."""

from __future__ import annotations

import io
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backend.runner import DemoRunner, RunConfig


class WebLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runner = DemoRunner(
            videos_dir=self.root, weights_dir=self.root,
            snapshots_dir=self.root / "snapshots",
            save_video_dir=self.root / "recordings", log_dir=self.root / "logs",
        )
        self.config = RunConfig(source_type="video", source="clip.mp4", weights_id="best.pt")

    def drive_display(
        self, reason: str, detail: str | None = None, *, encode_ok: bool = True,
        draw_error: Exception | None = None, recording: bool = False,
    ) -> tuple[Mock, Mock]:
        # The reader already ended just before the display saw its last
        # packet. Limit read calls so a reintroduced wait cannot hang tests.
        frame = SimpleNamespace(shape=(8, 8, 3))
        packet = (1, 1.0, frame)
        stream = Mock(
            ended=True, is_live=False, end_reason=reason, end_error=detail, source_fps=30,
        )
        stream.read.side_effect = [packet, packet, AssertionError("display polled past EOF")]
        worker = Mock(error=None)
        worker.is_alive.return_value = False
        worker.latest.return_value = ([], [], 0.0)
        cv2 = Mock()
        cv2.imencode.return_value = (encode_ok, Mock(tobytes=Mock(return_value=b"frame")))
        self.runner._config = RunConfig(
            source_type="video", source="clip.mp4", weights_id="best.pt",
            loop=reason != "eof", save_video=recording,
        )
        self.runner._state = "running"
        self.runner._worker = worker
        self.runner._stream = stream
        self.runner._display_thread = threading.current_thread()
        self.runner._planned_recording_path = str(self.root / "recordings" / "demo.mp4")
        self.runner._stop_event.clear()
        with patch(
            "src.backend.runner.draw_annotations", return_value=frame, side_effect=draw_error
        ):
            self.runner._display_loop(cv2)
        return stream, cv2

    def test_drains_retained_frame_then_stops_or_reports_capture_error(self) -> None:
        for reason, detail in (
            ("eof", None),
            ("rewind_failed", "seek rejected"),
            ("read_failures", "decoder failed near the end"),
        ):
            with self.subTest(reason=reason):
                stream, cv2 = self.drive_display(reason, detail)
                status = self.runner.status()
                self.assertEqual(self.runner.latest_frame()[1], b"frame")
                self.assertEqual(status.frames, 1)
                cv2.imencode.assert_called_once()
                stream.release.assert_called_once()
                self.assertEqual(stream.read.call_count, 2)
                if reason == "eof":
                    self.assertEqual(status.state, "stopped")
                    self.assertIsNone(status.error)
                else:
                    self.assertEqual(status.state, "error")
                    self.assertIn(reason, status.error or "")
                    self.assertIn(detail or "", status.error or "")

    def test_jpeg_rejection_and_exception_fail_explicitly(self) -> None:
        self.drive_display("eof", encode_ok=False)
        self.assertEqual(self.runner.state, "error")
        self.assertIn("JPEG encoder rejected", self.runner.status().error or "")
        self.drive_display("eof", draw_error=OSError("annotation failed"))
        self.assertEqual(self.runner.state, "error")
        self.assertEqual(self.runner.status().error, "Display failed: annotation failed")

    def test_sidecar_final_flush_failure_warns_and_closes(self) -> None:
        handle = Mock()
        handle.write.side_effect = len
        handle.flush.side_effect = OSError("disk full")
        stderr = io.StringIO()
        with (
            patch("src.pipeline.timestamp_sidecar.open", return_value=handle),
            redirect_stderr(stderr),
        ):
            self.drive_display("eof", recording=True)
        status = self.runner.status()
        self.assertEqual(status.state, "stopped")
        self.assertIn("Timestamp sidecar flush failed", status.warning or "")
        self.assertIn("disk full", stderr.getvalue())
        self.assertEqual(stderr.getvalue().count("WARNING:"), 1)
        handle.close.assert_called_once()

    def test_uploaded_video_is_protected_until_stopping_finishes(self) -> None:
        upload = self.root / "uploads" / "clip.mp4"
        upload.parent.mkdir()
        upload.write_bytes(b"fixture")
        self.runner._config = RunConfig(
            source_type="video", source="uploads/clip.mp4", weights_id="best.pt",
        )
        self.runner._state = "stopping"
        with self.assertRaisesRegex(RuntimeError, "used by an active run"):
            self.runner.delete_uploaded_video("uploads/clip.mp4")
        self.assertEqual(upload.read_bytes(), b"fixture")

    def test_partial_snapshot_deletion_reports_failure(self) -> None:
        blocked = self.runner.snapshots_dir / "threat_Gun_20261121_120000_t1.jpg"
        removed = self.runner.snapshots_dir / "threat_Gun_20261121_120000_t2.jpg"
        for path in (blocked, removed):
            path.write_text("fixture", encoding="utf-8")
        unlink = Path.unlink

        def delete(path: Path) -> None:
            if path == blocked:
                raise PermissionError("file in use")
            unlink(path)

        with (
            patch.object(Path, "unlink", delete),
            self.assertLogs("sentinel.demo_runner", "WARNING") as logs,
        ):
            self.assertEqual(self.runner.clear_snapshots(), 1)
        self.assertTrue(blocked.is_file())
        self.assertFalse(removed.exists())
        self.assertIn("file in use", "\n".join(logs.output))
        self.assertIn("Could not delete 1 snapshot", self.runner.status().warning or "")
        self.assertEqual(self.runner.status().snapshots, 0)

    def test_source_validation_and_status_use_redacted_label(self) -> None:
        self.runner._config = RunConfig(
            source_type="video", weights_id="best.pt",
            source="rtsp://fixture-user:fixture-password@camera.invalid/private?token=fixture-token",
        )
        with self.assertRaises(ValueError) as error:
            self.runner._resolve_source(self.runner._config)
        self.assertEqual(self.runner.status().source_label, "rtsp://camera.invalid")
        self.assertIn("rtsp://camera.invalid", str(error.exception))
        self.assertNotIn("fixture-", str(error.exception))

    def test_warmup_does_not_start_monitoring_or_open_capture(self) -> None:
        warmup_entered, finish_warmup = threading.Event(), threading.Event()
        failures: list[Exception] = []

        def warm_up(*args) -> None:
            warmup_entered.set()
            if not finish_warmup.wait(3):
                raise TimeoutError("test did not release warmup")
            raise RuntimeError("fixture warmup failure")

        def start() -> None:
            try:
                self.runner.start(self.config)
            except Exception as exc:
                failures.append(exc)

        with (
            patch.object(self.runner, "_resolve_weights", return_value=self.root / "best.pt"),
            patch.object(self.runner, "_resolve_source", return_value=str(self.root / "clip.mp4")),
            patch.object(self.runner, "_get_or_load_detector", side_effect=warm_up),
            patch("src.backend.runner.FrameSource") as capture,
        ):
            thread = threading.Thread(target=start, daemon=True)
            thread.start()
            try:
                self.assertTrue(warmup_entered.wait(3))
                self.assertEqual(self.runner.status().state, "starting")
                self.assertIsNone(self.runner.status().started_at)
                capture.assert_not_called()
            finally:
                finish_warmup.set()
                thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertIn("fixture warmup failure", str(failures[0]))
        self.assertEqual(self.runner.status().state, "error")

    def test_worker_setup_failure_releases_capture_and_leaves_starting(self) -> None:
        cv2 = Mock()
        with (
            patch.dict(sys.modules, {"cv2": cv2}),
            patch.object(self.runner, "_resolve_weights", return_value=self.root / "best.pt"),
            patch.object(self.runner, "_resolve_source", return_value=str(self.root / "clip.mp4")),
            patch.object(self.runner, "_get_or_load_detector"),
            patch("src.backend.runner.FrameSource") as capture,
            patch("src.backend.runner.InferenceWorker", side_effect=OSError("setup failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "Could not initialize the inference worker"):
                self.runner.start(self.config)
        capture.return_value.release.assert_called_once()
        self.assertEqual(self.runner.status().state, "error")


if __name__ == "__main__":
    unittest.main()
