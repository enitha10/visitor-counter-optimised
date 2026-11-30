# Visitor Counter

**Demo video:**  https://www.loom.com/share/7d2b99d38a154313b2c7b07ab0e503c9

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: face detection (YOLOv8n-face, with 5 landmarks) → IoU tracking → ArcFace alignment & quality gating (`w600k_mbf`) → vectorized cosine matching against known faces, or registering a new visitor → crash-safe entry and exit persistence. Everything runs strictly on **CPU** with ONNX Runtime and OpenCV.

---

## Setup

Python 3.11+ (tested on Python 3.14.3; see [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md)).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py    # verifies/downloads pinned ONNX weights into models/
```

The exact original model weights (`models/yolov8n-face.onnx` and `models/w600k_mbf.onnx`) are already included in `models/`.

---

## How to Run

### Video File
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

Optional stage timing breakdown (`--profile` or `VCOUNT_PROFILE=1`):
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --profile
```

### Live RTSP Stream
```bash
python run.py --source rtsp://user:pass@camera-ip:554/stream --config config.json --out out/
```
- Uses TCP transport (`rtsp_transport;tcp|fflags;nobuffer|flags;low_delay`) and `CAP_PROP_BUFFERSIZE=1` so stale frames are dropped rather than queuing lag.
- Reconnects automatically on stream drops with exponential backoff (`0.25s` -> `5.0s`), preserving monotonic timestamps.
- `SIGINT` / `SIGTERM` stops cleanly and drains the writer queue before writing `metrics.json`.
- Rerunning into an existing `--out` directory loads known faces from `visitors.db` and resumes seamlessly.

### Scorecard & Crash Tests (`eval.py`)
```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```
Compare against a saved baseline or run mid-run `SIGKILL` recovery verification:
```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline_results/record_20250620_190324_baseline.json
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --kill-after 2.0
```

### Optional Live Dashboard & Benchmark Tools
- **Live Web Dashboard** (off by default, separate read-only process, zero impact on pipeline):
  ```bash
  python dashboard/app.py --out out/ --port 8080
  ```
- **Parity & Benchmark Tools**:
  ```bash
  python tools/compare_outputs.py --baseline baseline_results/record_20250620_190324_events.jsonl --candidate out/events.jsonl
  python tools/benchmark.py
  ```

---

## Final Configuration (`config.json`)

```json
{
  "num_threads": 0,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "mirror_on_empty": false,
  "motion_gate": true,
  "motion_heartbeat_s": 0.5,
  "jpeg_quality": 85,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

| Key | Meaning |
| --- | --- |
| `num_threads` | CPU threads for ONNX Runtime and OpenCV (`0` = auto-select `min(logical, max(physical, 2/3 * logical))` to avoid SMT spin contention with background decode). |
| `detection_frame_skip` | Run detection on every N-th frame (`2` = every 2nd frame; skipped frames use `cv2.grab()` to avoid YUV->BGR decoding). |
| `det_input_size` | Longest-side target pixels for YOLOv8n-face (multiple of 32). Dynamic rectangular padding keeps full `640` width resolution without wasting compute on blank letterbox rows. |
| `det_conf` | Minimum detector confidence (`0.5`). |
| `min_face_px` | Ignore faces whose shorter side is below this pixel threshold (`32`). |
| `track_max_age_s` | Seconds an IoU track survives without a matching detection (`1.0`). |
| `exit_grace_s` | Grace period before closing a visit and emitting an exit event (`2.0`). |
| `registration_min_quality` | Minimum crop quality in `[0, 1]` (`min(score, size, sharpness, frontalness)`). |
| `match_threshold` | Cosine similarity threshold for matching a known visitor (`0.4`). |
| `mirror_on_empty` | Whether to re-run detection on a horizontally flipped frame when 0 faces are found (`false` eliminates double YOLO runs on empty frames). |
| `motion_gate` | When no tracks or open visits are active, skip YOLO on static frames using a `160x90` grayscale diff (`true`). |
| `motion_heartbeat_s` | Maximum seconds between idle-scene YOLO heartbeats when `motion_gate` is enabled (`0.5`). |
| `jpeg_quality` | JPEG quality (`1–100`) used for entry/exit face crops (`85`). |
| `models` | Paths to the detector and recognizer ONNX files, relative to `config.json`. |

---

## Machine Specs (`docs/MACHINE.md`)

- **CPU:** AMD Ryzen 5 7535HS with Radeon Graphics (6 physical cores / 12 logical threads)
- **RAM:** 15,557 MB (~15.19 GiB)
- **GPU:** Integrated Radeon Graphics only; **no GPU used** (`CPUExecutionProvider` strictly)
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`, `AMD64`)

---

## Architecture & Key Optimizations

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PROFILE.md](docs/PROFILE.md), and [RESULTS.md](RESULTS.md) for full details.

1. **Single Persistent ONNX Sessions + CPU Threading (`vcount/models.py`, `vcount/detector.py`):** Eliminated reloading `yolov8n-face.onnx` on every frame (which accounted for 54–60% of baseline runtime), switched to `ORT_SEQUENTIAL` + `ORT_ENABLE_ALL`, and sized intra-op threads to leave headroom for background video decode.
2. **Dynamic Rectangular Letterbox Padding (`vcount/detector.py`):** Exploits the model's dynamic H/W input axes to pad 16:9 frames only to the next multiple of 32 (`640x384` instead of `640x640`), cutting YOLO FLOPs ~40% with zero loss in pixel resolution.
3. **Pre-Filter Logit Check & Pre-Allocated Buffers (`vcount/detector.py`):** Filters raw confidence scores against `logit(conf)` before transposing/decoding DFL boxes, and reuses the letterbox canvas across frames.
4. **Vectorized Pre-Allocated `Gallery` + Bug Fix (`vcount/recognition.py`):** Fixed the `Gallery.add` slice-rebinding bug that caused unbounded embedding growth and `-18%` throughput decay over time; replaced per-add `np.stack` with a pre-allocated float32 matrix that grows geometrically.
5. **Exact Pre-Quality Gating & Batched Recognition (`vcount/align.py`, `vcount/pipeline.py`):** Evaluates cheap geometry (`det.score`, `det.size`, `frontalness`) before `warpAffine` + `Laplacian`, and batches multi-face ArcFace calls with `embed_batch`.
6. **`cv2.grab()` Frame Skipping & Idle Motion Gate (`vcount/source.py`, `vcount/pipeline.py`):** Skips YUV->BGR decoding on skipped frames, reduces `Prefetcher` depth from `48 -> 2` (cutting peak RAM by 65% and p50 latency from ~10.6s -> ~65 ms), removes undocumented full-frame PNG dumps, and gates idle-scene YOLO behind a `160x90` motion check.

---

## Crash-Safe Logging & Recovery (`vcount/store.py`)

All persistence runs on a dedicated single writer thread using a strict commit order per event:
1. Encode JPEG crop -> write `<crop>.tmp` -> `flush()` + `os.fsync()` -> atomic `os.replace()` to final `.jpg` path.
2. Insert into SQLite `events` (WAL mode, `UNIQUE(face_id, event, video_time_s)`, `INSERT OR IGNORE`) and commit.
3. Append the `events.log` line (flushed) and `events.jsonl` line (`flush()` + `os.fsync()`).

On startup, `Store._recover()` deletes orphan `.tmp` / `.init` files, validates that every committed DB row points to a decodable crop, deletes orphan unreferenced `.jpg` crops, drops any torn last line in `events.jsonl`, and reconciles missing committed DB rows into `events.jsonl` and `events.log`. Initial database schema creation is also atomic (`visitors.db.init` -> `os.replace`) so `visitors.db` never appears schema-less under `SIGKILL`.

---

## Testing

```bash
pytest tests/ -v
```
Includes:
- `tests/test_crash_consistency.py`: kills `run.py` mid-run across 4 randomized rounds, injects a torn `events.jsonl` line and orphan `.tmp` crop, recovers, and verifies 100% DB/JSONL/log/crop consistency.
- `tests/test_rtsp_live.py`: simulated live stream with frame-dropping lag protection, stream drops, exponential backoff reconnects, and clean shutdown.
- `tests/test_unit.py`: `Gallery` eviction/capacity growth, `Tracker` IoU/expiry, `crop_face` clamping, config validation, and `Store` idempotency.

---

## Assumptions & Limitations

- **Assumptions:** Documented in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) (Python 3.14 `.venv`, CPU-only `CPUExecutionProvider`, `logs/frames/` PNG dumps excluded as undocumented).
- **Limitations:**
  - `motion_gate` assumes a stationary camera; for moving/handheld cameras, set `"motion_gate": false` in `config.json`.
  - `min_face_px=32` and `det_input_size=640` prioritize full parity with the baseline on small distant faces; lowering `det_input_size` increases FPS further at the expense of distant-face recall.
  - Pretrained weights carry their upstream non-commercial (`w600k_mbf.onnx`) and GPL-3.0 (`yolov8n-face.onnx`) licenses.

This project is a part of a hackathon run by https://katomaran.com
