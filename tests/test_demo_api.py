"""API tests for the demo web UI (FastAPI TestClient).

Skipped when FastAPI is not installed (e.g. a minimal checkout without
the web dependencies) — run `pip install -r requirements.txt` first.

Run from the repo root:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from fastapi.testclient import TestClient

    from src.backend import create_app

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

try:
    from helpers import CV2_AVAILABLE, make_tiny_video
except ImportError:  # pragma: no cover - helpers missing
    CV2_AVAILABLE = False
    make_tiny_video = None  # type: ignore[assignment]


class LauncherTestCase(unittest.TestCase):
    def test_launcher_rejects_non_loopback_host(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", "scripts/run_demo_ui.py", "--host", "0.0.0.0",
             "--no-browser"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("invalid choice: '0.0.0.0'", result.stderr)


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi not installed")
class ApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.videos = root / "videos"
        self.weights = root / "weights"
        self.snaps = root / "snaps"
        self.videos.mkdir()
        self.weights.mkdir()
        (self.weights / "best.pt").write_bytes(b"not a model")
        (self.videos / "clip.mp4").write_bytes(b"not a video")
        # Real playable bytes for the upload-accept tests (the upload
        # endpoint probes content with OpenCV now, so fake bytes 400).
        self.video_bytes: bytes | None = None
        if CV2_AVAILABLE and make_tiny_video is not None:
            src = make_tiny_video(root / "upload_src.mp4")
            self.video_bytes = src.read_bytes()
        app = create_app(
            videos_dir=self.videos,
            weights_dir=self.weights,
            snapshots_dir=self.snaps,
            save_video_dir=root / "rec",
        )
        self.app = app
        self.client = self._client_for_peer("127.0.0.1")
        self.runner = app.state.runner

    def _client_for_peer(self, host: str) -> TestClient:
        # Set the ASGI peer independently of the Host header. Older Starlette
        # TestClient versions don't have a client-address constructor argument.
        async def app_with_peer(scope: dict, receive, send) -> None:
            await self.app({**scope, "client": (host, 50000)}, receive, send)

        return TestClient(app_with_peer, base_url="http://127.0.0.1")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_index_serves_the_console(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("SENTINEL", res.text)
        self.assertIn("Start run", res.text)

    def test_static_files_served(self) -> None:
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/styles.css").status_code, 200)

    def test_health(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["n_weights"], 1)
        self.assertEqual(body["n_videos"], 1)

    def test_sources_and_weights(self) -> None:
        sources = self.client.get("/api/sources").json()
        self.assertEqual([s["name"] for s in sources], ["clip.mp4"])
        weights = self.client.get("/api/weights").json()
        self.assertEqual(weights[0]["id"], "best.pt")
        self.assertEqual(weights[0]["kind"], "pytorch")

    def test_defaults_endpoint(self) -> None:
        res = self.client.get("/api/defaults")
        self.assertEqual(res.status_code, 200)
        # The shipped operating point (src/pipeline/thresholds.py).
        self.assertEqual(
            res.json(),
            {"conf_gun": 0.44, "conf_knife": 0.43, "conf_fallback": 0.40},
        )

    def test_upload_rejects_fake_video_bytes(self) -> None:
        # Fake bytes with a video extension used to upload with 201
        # and fail only at run start; the upload is probed now.
        res = self.client.post(
            "/api/upload",
            files={"file": ("fake.mp4", b"fake video bytes", "video/mp4")},
        )
        self.assertEqual(res.status_code, 400)
        self.assertFalse((self.videos / "uploads" / "fake.mp4").exists())

        res = self.client.post(
            "/api/upload",
            files={"file": ("evil.txt", b"nope", "text/plain")},
        )
        self.assertEqual(res.status_code, 400)

    def test_concurrent_same_name_uploads_isolate_contents_and_cleanup(self) -> None:
        uploads = self.videos / "uploads"
        uploads.mkdir()
        (uploads / "shared.mp4").write_bytes(b"existing")
        at_probe = Barrier(3, timeout=5)

        def probe(path: Path) -> float | None:
            at_probe.wait()
            self.assertEqual(path.suffix, ".part")
            return None if path.read_bytes() == b"rejected" else 1.0

        def upload(payload: bytes) -> tuple[bytes, int, dict]:
            with self._client_for_peer("127.0.0.1") as client:
                response = client.post(
                    "/api/upload", files={"file": ("shared.mp4", payload, "video/mp4")}
                )
            return payload, response.status_code, response.json()

        with patch("src.backend.app.DemoRunner._probe_duration", side_effect=probe):
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(upload, (b"first", b"second", b"rejected")))

        published = {"shared.mp4"}
        for payload, status, body in results:
            if payload == b"rejected":
                self.assertEqual(status, 400, body)
                continue
            self.assertEqual(status, 201, body)
            path = self.videos / body["name"]
            self.assertNotIn(path.name, published)
            published.add(path.name)
            self.assertEqual(path.read_bytes(), payload)
        self.assertEqual((uploads / "shared.mp4").read_bytes(), b"existing")
        self.assertEqual({entry.name for entry in uploads.iterdir()}, published)

    @unittest.skipUnless(CV2_AVAILABLE, "cv2 not installed")
    def test_upload_accepts_real_video(self) -> None:
        assert self.video_bytes is not None
        res = self.client.post(
            "/api/upload",
            files={"file": ("new.mp4", self.video_bytes, "video/mp4")},
        )
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.json()["name"], "uploads/new.mp4")
        self.assertTrue((self.videos / "uploads" / "new.mp4").is_file())
        self.assertIsNotNone(res.json()["duration_s"])

    @unittest.skipUnless(CV2_AVAILABLE, "cv2 not installed")
    def test_upload_strips_directory_parts(self) -> None:
        assert self.video_bytes is not None
        res = self.client.post(
            "/api/upload",
            files={"file": ("../escape.mp4", self.video_bytes, "video/mp4")},
        )
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.json()["name"], "uploads/escape.mp4")
        self.assertFalse((self.videos.parent / "escape.mp4").exists())

    @unittest.skipUnless(CV2_AVAILABLE, "cv2 not installed")
    def test_delete_uploaded_video_flow_and_guards(self) -> None:
        assert self.video_bytes is not None
        # Upload a clip first.
        res = self.client.post(
            "/api/upload",
            files={"file": ("dup.mp4", self.video_bytes, "video/mp4")},
        )
        self.assertEqual(res.status_code, 201)
        self.assertTrue((self.videos / "uploads" / "dup.mp4").is_file())

        # Non-uploads clip in videos/ is protected (400).
        self.assertEqual(
            self.client.delete("/api/sources/clip.mp4").status_code, 400
        )
        # Path traversal is rejected (400).
        self.assertEqual(
            self.client.delete("/api/sources/uploads/..%2Fclip.mp4").status_code,
            400,
        )
        # Missing file inside uploads/ -> 404.
        self.assertEqual(
            self.client.delete("/api/sources/uploads/ghost.mp4").status_code, 404
        )
        # Conflict (409) while an active run is running.
        self.runner._state = "running"
        self.assertEqual(
            self.client.delete("/api/sources/uploads/dup.mp4").status_code, 409
        )
        self.runner._state = "idle"

        # Valid deletion succeeds and removes file from disk and listing.
        res = self.client.delete("/api/sources/uploads/dup.mp4")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"deleted": "uploads/dup.mp4"})
        self.assertFalse((self.videos / "uploads" / "dup.mp4").exists())
        names = [v["name"] for v in self.client.get("/api/sources").json()]
        self.assertNotIn("uploads/dup.mp4", names)

    def test_run_start_validation_errors(self) -> None:
        # Unknown weights -> 400.
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "ghost.pt"},
        )
        self.assertEqual(res.status_code, 400)
        # Bad confidence -> 422 (Pydantic).
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "best.pt", "conf_gun": 1.5},
        )
        self.assertEqual(res.status_code, 422)
        # Bad source type -> 422 (Pydantic pattern).
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "rtsp", "source": "x",
                  "weights_id": "best.pt"},
        )
        self.assertEqual(res.status_code, 422)

    def test_run_start_bad_source_is_400_not_500(self) -> None:
        # clip.mp4 exists but is not a playable video: the source
        # cannot be opened, which is a client error (400), not a
        # server error. The detector is mocked so the failure is
        # purely the source open.
        from unittest.mock import MagicMock, patch

        with patch(
            "src.backend.runner.WeaponDetector",
            side_effect=lambda *a, **k: MagicMock(),
        ):
            res = self.client.post(
                "/api/run/start",
                json={"source_type": "video", "source": "clip.mp4",
                      "weights_id": "best.pt", "tracker": "bytetrack.yaml",
                      "record_raw": True},
            )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Could not open source", res.json()["detail"])

    def test_run_start_conflict_when_running(self) -> None:
        self.runner._state = "running"
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "best.pt"},
        )
        self.assertEqual(res.status_code, 409)

    def test_run_start_conflict_when_stopping(self) -> None:
        self.runner._state = "stopping"
        with patch.object(self.runner, "start", wraps=self.runner.start) as start:
            res = self.client.post(
                "/api/run/start",
                json={"source_type": "video", "source": "clip.mp4", "weights_id": "best.pt"},
            )
        self.assertEqual(res.status_code, 409)
        start.assert_not_called()

    def test_runner_start_conflict_after_api_precheck_is_409(self) -> None:
        start = self.runner.start

        def start_after_state_change(config):
            self.runner._state = "stopping"
            return start(config)

        with patch.object(self.runner, "start", side_effect=start_after_state_change):
            res = self.client.post(
                "/api/run/start",
                json={"source_type": "video", "source": "clip.mp4", "weights_id": "best.pt"},
            )
        self.assertEqual(res.status_code, 409)

    def test_run_start_passes_confirm_knobs_to_runner(self) -> None:
        # The voter knobs must reach RunConfig, not just validate.
        from src.backend.runner import RunInfo

        captured: list = []
        self.runner.start = lambda config: (  # type: ignore[method-assign]
            captured.append(config), RunInfo(state="running")
        )[1]
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "best.pt",
                  "confirm_window_s": 2.5, "confirm_min_span_s": 0.8},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].confirm_window_s, 2.5)
        self.assertEqual(captured[0].confirm_min_span_s, 0.8)

    def test_run_start_confirm_knobs_default(self) -> None:
        from src.backend.runner import RunInfo

        captured: list = []
        self.runner.start = lambda config: (  # type: ignore[method-assign]
            captured.append(config), RunInfo(state="running")
        )[1]
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "best.pt"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].confirm_window_s, 1.0)
        self.assertEqual(captured[0].confirm_min_span_s, 0.4)

    def test_run_start_confirm_knobs_validation(self) -> None:
        base = {"source_type": "video", "source": "clip.mp4",
                "weights_id": "best.pt"}
        # Window must be > 0 (the voter raises at <= 0) and <= 5.
        for bad_window in (0.0, 0.05, 10.0):
            res = self.client.post(
                "/api/run/start",
                json={**base, "confirm_window_s": bad_window},
            )
            self.assertEqual(res.status_code, 422, bad_window)
        # Span must be >= 0 and <= 2.
        for bad_span in (-0.1, 3.0):
            res = self.client.post(
                "/api/run/start",
                json={**base, "confirm_min_span_s": bad_span},
            )
            self.assertEqual(res.status_code, 422, bad_span)
        # Span longer than the window can never be observed (the voter
        # prunes hits older than the window before computing span_s),
        # so it is rejected here instead of running a demo that can
        # never alarm.
        for window, span in ((1.0, 1.5), (0.5, 0.6), (2.0, 2.0 + 0.1)):
            res = self.client.post(
                "/api/run/start",
                json={**base, "confirm_window_s": window,
                      "confirm_min_span_s": span},
            )
            self.assertEqual(res.status_code, 422, (window, span))
        # Span equal to the window is allowed (boundary is inclusive).
        # Stub the runner so the valid request stops at validation
        # instead of starting a real run (as the passing-knobs tests do).
        from src.backend.runner import RunInfo

        self.runner.start = lambda config: RunInfo(state="running")  # type: ignore[method-assign]
        res = self.client.post(
            "/api/run/start",
            json={**base, "confirm_window_s": 1.0,
                  "confirm_min_span_s": 1.0},
        )
        self.assertEqual(res.status_code, 200)

    def test_run_start_conflict_when_starting(self) -> None:
        self.runner._state = "starting"
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "best.pt"},
        )
        self.assertEqual(res.status_code, 409)
        self.assertEqual(self.client.get("/api/run/status").json()["state"], "starting")

    def test_run_stop_when_idle(self) -> None:
        res = self.client.post("/api/run/stop")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["state"], "idle")

    def test_pause_resume_endpoints(self) -> None:
        # Idle -> 409 for both pause and resume.
        self.assertEqual(self.client.post("/api/run/pause").status_code, 409)
        self.assertEqual(self.client.post("/api/run/resume").status_code, 409)

        self.runner._state = "running"
        res = self.client.post("/api/run/pause")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["state"], "paused")

        # Cannot start a new run while paused.
        res = self.client.post(
            "/api/run/start",
            json={"source_type": "video", "source": "clip.mp4",
                  "weights_id": "best.pt"},
        )
        self.assertEqual(res.status_code, 409)

        # Cannot pause twice.
        self.assertEqual(self.client.post("/api/run/pause").status_code, 409)

        # Resume -> running.
        res = self.client.post("/api/run/resume")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["state"], "running")

        # Stop while paused works.
        self.client.post("/api/run/pause")
        res = self.client.post("/api/run/stop")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["state"], "stopped")

    def test_stream_without_run_is_503(self) -> None:
        self.assertEqual(self.client.get("/api/stream").status_code, 503)

    def test_loopback_stream_serves_a_frame(self) -> None:
        self.runner._state = "running"

        def latest_frame() -> tuple[int, bytes]:
            self.runner._state = "stopped"
            return 1, b"jpeg-test-frame"

        with patch.object(self.runner, "latest_frame", side_effect=latest_frame):
            response = self.client.get("/api/stream")
        self.assertEqual(response.status_code, 200)
        self.assertIn("multipart/x-mixed-replace", response.headers["content-type"])
        self.assertIn(b"jpeg-test-frame", response.content)

    def test_shutdown_without_server_is_409(self) -> None:
        # create_app leaves uvicorn_server None (the plain
        # `uvicorn ...:main_app` launch): nothing to signal.
        res = self.client.post("/api/server/shutdown")
        self.assertEqual(res.status_code, 409)

    def test_shutdown_signals_attached_server(self) -> None:
        class FakeServer:
            should_exit = False

        server = FakeServer()
        self.app.state.uvicorn_server = server
        self.runner._state = "running"
        res = self.client.post("/api/server/shutdown")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "shutdown_requested"})
        self.assertTrue(server.should_exit)
        # The active run is stopped first.
        self.assertEqual(self.runner.state, "stopped")

    def test_snapshots_flow(self) -> None:
        self.assertEqual(self.client.get("/api/snapshots").json(), [])
        self.snaps.mkdir(exist_ok=True)
        (self.snaps / "threat_Gun_20261121_120000_t1.jpg").write_bytes(b"x")
        snaps = self.client.get("/api/snapshots").json()
        self.assertEqual(len(snaps), 1)
        self.assertEqual(snaps[0]["class"], "Gun")
        res = self.client.get("/snapshots/threat_Gun_20261121_120000_t1.jpg")
        self.assertEqual(res.status_code, 200)
        res = self.client.post("/api/snapshots/clear")
        self.assertEqual(res.json(), {"removed": 1})
        self.assertEqual(self.client.get("/api/snapshots").json(), [])

    def test_origin_host_same_origin_post_allowed(self) -> None:
        # Same-origin POST: Origin host matches the Host header
        # (ports are ignored — the launcher picks a free port).
        res = self.client.post(
            "/api/run/stop",
            headers={"Origin": "http://127.0.0.1:8000"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["state"], "idle")

    def test_origin_host_cross_origin_post_rejected(self) -> None:
        # A foreign page triggering a bodiless POST must be refused.
        res = self.client.post(
            "/api/run/stop",
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("Origin", res.json()["detail"])

    def test_origin_host_missing_origin_loopback_allowed(self) -> None:
        # Curl-style request: no Origin header, loopback Host.
        res = self.client.post("/api/run/stop")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["state"], "idle")

    def test_origin_host_foreign_host_rejected(self) -> None:
        # DNS-rebinding defence: a non-local Host is refused even
        # with no Origin header at all.
        res = self.client.post(
            "/api/run/stop",
            headers={"Host": "evil.example"},
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("Host", res.json()["detail"])

    def test_origin_host_health_get_passes_through(self) -> None:
        # Health is outside the protected media routes.
        res = self.client.get(
            "/api/health",
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(res.status_code, 200)

    def test_media_gets_reject_foreign_host_origin_and_peer(self) -> None:
        with self._client_for_peer("192.0.2.1") as remote:
            for path in ("/api/stream", "/api/snapshots",
                         "/snapshots/threat_Gun_20261121_120000_t1.jpg"):
                with self.subTest(path=path):
                    for headers in ({"Host": "foreign.example"},
                                    {"Origin": "http://foreign.example"}):
                        response = self.client.get(path, headers=headers)
                        self.assertEqual(response.status_code, 403)
                    # Even a loopback Host header cannot make the peer local.
                    self.assertEqual(remote.get(path).status_code, 403)

    def test_snapshot_traversal_is_404(self) -> None:
        self.assertEqual(
            self.client.get("/snapshots/..%2Fsecret.jpg").status_code, 404
        )
        self.assertEqual(
            self.client.get("/snapshots/nope.jpg").status_code, 404
        )

    def test_snapshot_serving_limited_to_threat_files(self) -> None:
        # A stray .jpg in the snapshots dir lists nowhere and serves
        # nowhere: only threat_<class>_<stamp>_t<id>.jpg is served.
        self.snaps.mkdir(exist_ok=True)
        (self.snaps / "random.jpg").write_bytes(b"x")
        self.assertEqual(
            self.client.get("/snapshots/random.jpg").status_code, 404
        )


if __name__ == "__main__":
    unittest.main()
