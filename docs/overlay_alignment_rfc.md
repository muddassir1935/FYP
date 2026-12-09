# Overlay alignment RFC

**Proposed.** The web runner draws the inference worker's latest detections on the latest captured frame. These can be from different frames. PR-C preserves that behavior and handles display and capture termination separately. The live FPS results measure throughput. Overlay age on real footage is **not measured**.

| Option | Drawing rule | Tradeoff |
|---|---|---|
| Strict frame-ID matching | Draw only if the detection result and display frame have the same capture frame ID and belong to the same run and file-loop generation. Show the video without boxes when no match is available. | Every drawn box corresponds to its source frame. Even steady inference lag can make boxes disappear on successive frames. |
| Bounded staleness | Draw the newest result from the same run and generation only if its frame is no newer than the displayed frame and its age is within agreed frame-count and capture-time limits. Show the video without boxes past either limit. | More continuous overlays during small delays. Fast motion can still produce visibly displaced boxes within the allowed age. |

Both options require inference results to carry the source frame ID and capture timestamp. Discard results across starts, rewinds, and future source reconnects. Keep the video moving independently of inference. Keep the alert and snapshot decisions tied to the frames inference actually processed.

Before deciding, measure overlay age and missing-overlay frequency during normal playback, quick motion, simulated inference lag, and loop transitions. Record display FPS and alert delay separately. Set any age limits from the measurements and operator review after finals, then test the selected policy against both the same-frame and stale-frame cases.

[Display loop](../src/backend/runner.py) · [Capture frame IDs and timestamps](../src/pipeline/capture.py)
