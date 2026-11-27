# Performance & Parity Results (`RESULTS.md`)

Evaluated on CPU-only hardware (`AMD Ryzen 5 7535HS`, 6 physical / 12 logical cores, 15.19 GiB RAM, Windows 11, ONNX Runtime `CPUExecutionProvider`) using `eval.py` against golden baseline outputs generated from the unmodified `baseline` tag (`config.json`: `detection_frame_skip=2`, `det_input_size=640`).

## 1. Baseline vs. Final Scorecard (4 Golden Reference Videos)

| Video | Metric | Baseline | Final (Optimized) | Improvement |
| --- | --- | ---: | ---: | ---: |
| **`video_sample1.mp4`** (8.0s, 3840x2160, 240f, crowded) | Throughput (FPS / xRT) | 7.35 fps (0.25x) | **29.06 fps (0.97x)** | **3.95x faster** |
| | Total Wall Time | 34.18 s | **9.87 s** | **3.46x faster** |
| | Median Latency (p50 / p95) | 6415.5 / 7353.4 ms | **82.4 / 204.0 ms** | **77.9x lower p50** |
| | CPU Time | 145.6 CPU-s | **85.3 CPU-s** | **41% less CPU** |
| | Peak RSS Memory | 1706 MB | **568 MB** | **67% less RAM** |
| | Events / Visitors (Parity) | 12 / 6 | **12 / 6 (PASS)** | **100% match (0.00s dt, 0.9985 IoU)** |
| **`record_20250620_190324.mp4`** (60.0s, 2688x1520, 1502f) | Throughput (FPS / xRT) | 5.49 fps (0.22x) | **48.28 fps (1.93x)** | **8.79x faster** |
| | Total Wall Time | 275.05 s | **32.58 s** | **8.44x faster** |
| | Median Latency (p50 / p95) | 10662.2 / 11046.1 ms | **65.4 / 146.4 ms** | **163.0x lower p50** |
| | CPU Time | 1161.1 CPU-s | **280.5 CPU-s** | **76% less CPU** |
| | Peak RSS Memory | 909 MB | **334 MB** | **63% less RAM** |
| | Events / Visitors (Parity) | 6 / 3 | **6 / 3 (PASS)** | **100% match (0.00s dt, 0.9979 IoU)** |
| **`record_20250620_183903.mp4`** (60.0s, 2688x1520, 1502f) | Throughput (FPS / xRT) | 5.55 fps (0.22x) | **38.19 fps (1.53x)** | **6.88x faster** |
| | Total Wall Time | 272.02 s | **40.86 s** | **6.66x faster** |
| | Median Latency (p50 / p95) | 10445.7 / 11114.9 ms | **66.2 / 239.8 ms** | **157.8x lower p50** |
| | CPU Time | 1241.6 CPU-s | **385.3 CPU-s** | **69% less CPU** |
| | Peak RSS Memory | 908 MB | **327 MB** | **64% less RAM** |
| | Events / Visitors (Parity) | 12 / 6 | **12 / 6 (PASS)** | **100% match (0.00s dt, 0.9994 IoU)** |
| **`record_20250620_184302.mp4`** (60.0s, 2688x1520, 1502f, sparse) | Throughput (FPS / xRT) | 5.04 fps (0.20x) | **59.03 fps (2.36x)** | **11.71x faster** |
| | Total Wall Time | 299.22 s | **26.93 s** | **11.11x faster** |
| | Median Latency (p50 / p95) | 10577.5 / 10893.1 ms | **61.9 / 163.1 ms** | **170.9x lower p50** |
| | CPU Time | 1257.2 CPU-s | **239.0 CPU-s** | **81% less CPU** |
| | Peak RSS Memory | 907 MB | **321 MB** | **65% less RAM** |
| | Events / Visitors (Parity) | 2 / 1 | **2 / 1 (PASS)** | **100% match (0.04s mean dt, 0.8889 IoU)** |
| **4-Video Average** | **Mean FPS / Speedup** | **5.86 fps** | **43.64 fps** | **7.83x avg speedup** |
| | **Mean p50 Latency** | **9,525.2 ms** | **69.0 ms** | **138x lower latency** |
| | **Mean Peak RAM** | **1,107.5 MB** | **387.5 MB** | **65% less RAM** |

> Note: Across **all 23 videos** in `data/`, the final pipeline averages **50.83 fps** (`29.06–68.48 fps`), running up to `2.74x` real time on CPU. On the two 0-visitor recordings (`record_20250620_184605.mp4` and `record_20250620_185008.mp4`), baseline settings also produce 0 events; all 21 recordings with visitors pass `eval.py` output checks cleanly (`PASS`).

![Baseline vs Final Comparison](docs/benchmark_comparison.png)

## 2. Measured Individual Impact of Each Optimization

Measured sequentially on the 4 golden reference videos (`eval.py --baseline`), retaining only changes that preserved 100% event parity:

| Step | Optimization | Avg FPS (4 videos) | Avg Speedup vs Baseline | Key Impact | Parity Status |
| --- | --- | ---: | ---: | --- | --- |
| 0 | **Unmodified Baseline** | 5.86 fps | 1.00x | `Detector` reloads ORT session per frame; 48-frame prefetch; PNG frame dumps | Reference |
| 1 | **Reuse Detector ORT Session + CPU Thread Tuning** (`ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, physical cores) | 15.86 fps | 2.74x | Eliminated 54–60% runtime spent reloading `yolov8n-face.onnx` every frame | **100% PASS** |
| 2 | **Remove Undocumented Full-Frame PNG Dumps + `Prefetcher(depth=4)`** | 18.08 fps | 3.06x | Cut `video_sample1` wall time by 11.6%, dropped p50 latency ~10x (3.7s -> 424 ms) & RAM >2.5x | **100% PASS** |
| 3 | **Vectorized Logit Pre-Filter, Pre-allocated Canvas, Fixed `Gallery` `max_per_id` Cap + Float32 Matrix** | 18.01 fps | 3.05x | Fixed `Gallery.add` unbounded growth bug (eliminated `-18%` throughput decay over long runs) | **100% PASS** |
| 4 | **`cv2.grab()` Frame-Skip Decode + `pre_quality` Exact Gate + Batched `embed_batch()` + `Prefetcher(depth=2)`** | 18.87 fps | 3.18x | Skipped YUV->BGR decode on skipped frames; cut p50 latency to 114–282 ms & RAM to 340–580 MB | **100% PASS** |
| 5a | **Dynamic Rectangular Letterbox Padding (`(pad_h, pad_w)` multiple of 32) + ORT SMT/Spin Tuning** | 22.84 fps | 3.88x | Removed 40% blank gray padding rows from 16:9 YOLO inputs (54 ms -> 22.7 ms/call) at full `640` scale | **100% PASS** |
| 5b | **Disable Empty-Frame Mirror Retry (`mirror_on_empty: false`) + Idle `motion_gate` (`0.5s` heartbeat)** | **45.59 fps** | **8.21x** | Eliminated redundant 2nd YOLO pass & idle-scene inference while waking immediately on motion | **100% PASS** |
| 6 | **Crash-Safe Async Writer Thread + SQLite WAL + Atomic Crop/DB/Log Protocol + Recovery** | **43.64–50.83 fps** | **7.83x (4v) / 50.83 fps (23v)** | Offloaded JPEG encoding, fsync & SQLite commits off hot path; passed `--kill-after` & 4-round `SIGKILL` tests | **100% PASS** |

### Rejected Optimizations (Reverted for Breaking Parity)
- **`det_input_size` 512 / 480:** Speedup to ~24–37 fps, but delayed entry timestamps on distant 34–36 px faces (`video_sample1` dropped to `2/12` matched events within 0.25s) and caused a split visitor ID (`4/3`) on `190324`. Reverted to `640`.
- **`cv2.INTER_LINEAR` resize:** Dropped small distant faces (`video_sample1` `5/6` visitors, `183903` `5/6` visitors). Kept `cv2.INTER_AREA`.
- **`detection_frame_skip=3`:** Caused IoU tracking misses on fast-moving faces in `video_sample1` (`3/6` visitors). Kept `detection_frame_skip=2`.
- **Throttling ArcFace gallery updates on active tracks (`0.5s` interval):** Missed intermediate head-turn embeddings in `184302`, splitting 1 visitor into 2. Removed throttle while keeping exact `pre_quality` gating and batched inference.

## 3. Parity Verification Details (`tools/compare_outputs.py`, ±0.5s tolerance)

| Video | Matched Events | Visitors (Final / Baseline) | Precision | Recall | Mean \|dt\| | Max \|dt\| | Mean BBox IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video_sample1.mp4` | 12 / 12 | 6 / 6 | 1.000 | 1.000 | 0.00 s | 0.00 s | 0.9985 |
| `record_20250620_190324.mp4` | 6 / 6 | 3 / 3 | 1.000 | 1.000 | 0.00 s | 0.00 s | 0.9979 |
| `record_20250620_183903.mp4` | 12 / 12 | 6 / 6 | 1.000 | 1.000 | 0.00 s | 0.00 s | 0.9994 |
| `record_20250620_184302.mp4` | 2 / 2 | 1 / 1 | 1.000 | 1.000 | 0.04 s | 0.08 s | 0.8889 |

## 4. Crash Consistency & Live RTSP Verification

- `eval.py --kill-after 0.5`, `--kill-after 2.5`, and `--kill-after 5.0`: **PASS** (`visitors.db`, `events.jsonl`, `events.log`, and JPEG crops remain 100% consistent after mid-run process termination and recovery).
- `pytest tests/ -v`: **9 / 9 PASSED** (`test_random_sigkill_and_recovery`, `test_live_source_reconnect_and_zero_lag`, `test_live_pipeline_end_to_end`, plus 6 unit tests for `Gallery`, `Tracker`, `crop_face`, `validate_config`, and `Store` idempotency).
