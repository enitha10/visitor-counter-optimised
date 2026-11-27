# Baseline Stage-by-Stage Profile (Phase 1)

Profiled on the unmodified `baseline` code (`config.json`: `detection_frame_skip=2`, `det_input_size=640`, `num_threads=0`) using wall-clock instrumentation around each stage.

## 1. Baseline Scorecard Summary (4 Representative Videos)

| Video | Resolution | Duration | Frames | FPS | x Real-Time | Latency p50 / p95 / Max (ms) | Peak RSS (MB) | CPU-s | Events | Visitors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `video_sample1.mp4` | 3840x2160 | 8.0s | 240 | 7.35 | 0.25x | 6415.5 / 7353.4 / 7759.8 | 1706 | 145.6 | 12 | 6 |
| `record_20250620_190324.mp4` | 2688x1520 | 60.0s | 1502 | 5.49 | 0.22x | 10662.2 / 11046.1 / 11251.5 | 909 | 1161.1 | 6 | 3 |
| `record_20250620_183903.mp4` | 2688x1520 | 60.0s | 1502 | 5.55 | 0.22x | 10445.7 / 11114.9 / 11369.9 | 908 | 1241.6 | 12 | 6 |
| `record_20250620_184302.mp4` | 2688x1520 | 60.0s | 1502 | 5.04 | 0.20x | 10577.5 / 10893.1 / 11053.7 | 907 | 1257.2 | 2 | 1 |

> Note: `record_20250620_190324.mp4` slowed down by `-18%` from first tenth (`5.90 fps`) to last tenth (`4.85 fps`), and `record_20250620_183903.mp4` slowed down by `-10%` (`5.70 fps` -> `5.14 fps`), due to unbounded `Gallery.embs` growth (`vcount/recognition.py:37` bug) and increasing face/mirror work.

## 2. Per-Stage Timing Breakdown

### A. `data/video_sample1.mp4` (240 frames, crowded 4K, 32.61s total wall, 7.38 fps)

| Stage | Total Time (s) | % of Wall | Calls | Avg / Call (ms) | Notes |
| --- | --- | --- | --- | --- | --- |
| `detect_total` | 26.085 | 80.0% | 120 | 217.37 | Includes session init + preprocess + ORT + postprocess |
| └─ `detector_session_init` | 17.622 | 54.0% | 121 | 145.64 | `ort.InferenceSession` recreated on every `detect()` call |
| └─ `detect` (preprocess + infer + NMS) | 8.463 | 26.0% | 120 | 70.53 | Full 4K `INTER_AREA` resize + canvas alloc + 640x640 YOLO |
| `decode_read` (background thread) | 4.808 | 14.7% | 241 | 19.95 | Decodes all 240 4K frames even when `skip=2` |
| `save_frame_png` | 3.797 | 11.6% | 9 | 421.86 | Undocumented full-frame 4K PNG writes on main thread |
| `align` | 0.531 | 1.6% | 1527 | 0.35 | Runs on every detection even when score/size/pose fails or track already matched |
| `db_add_face` | 0.400 | 1.2% | 6 | 66.71 | Synchronous SQLite commit per new face |
| `embed` | 0.361 | 1.1% | 15 | 24.08 | ArcFace `w600k_mbf` inference |
| `quality` | 0.260 | 0.8% | 1527 | 0.17 | Full `Laplacian` on 112x112 grayscale crop |
| `db_add_event` | 0.193 | 0.6% | 12 | 16.05 | Synchronous SQLite commit before crop write |
| `flush_jsonl_crops` | 0.149 | 0.5% | 122 | 1.22 | `jsonl` fsync + synchronous JPEG `cv2.imwrite` |
| `load_models` | 0.099 | 0.3% | 1 | 98.88 | Embedder ORT session init |
| `match` | 0.061 | 0.2% | 15 | 4.07 | Rebuilds stacked matrix on cache invalidation |
| `track` | 0.034 | 0.1% | 120 | 0.28 | Greedy IoU matching |
| `crop_copy` | 0.013 | 0.0% | 419 | 0.03 | Copies crop every frame for `visits.seen()` |

### B. `data/record_20250620_190324.mp4` (1502 frames, 2688x1520, 273.96s total wall, 5.48 fps)

| Stage | Total Time (s) | % of Wall | Calls | Avg / Call (ms) | Notes |
| --- | --- | --- | --- | --- | --- |
| `detect_total` | 254.516 | 92.9% | 1264 | 201.36 | 751 primary + **513 mirror-image retries** on empty frames |
| └─ `detector_session_init` | 165.032 | 60.2% | 1265 | 130.46 | Dominant bottleneck |
| └─ `detect` (preprocess + infer + NMS) | 89.484 | 32.7% | 1264 | 70.80 | Second biggest bottleneck (~53 ms/call actual ORT + ~17 ms resize/blob/post) |
| `decode_read` (background thread) | 12.201 | 4.5% | 1503 | 8.12 | Overlapped in `Prefetcher` |
| `save_frame_png` | 1.212 | 0.4% | 6 | 201.99 | Undocumented full-frame PNG writes |
| `embed` | 1.155 | 0.4% | 46 | 25.10 | Runs on every high-quality frame of already-identified tracks |
| `flush_jsonl_crops` | 0.174 | 0.1% | 753 | 0.23 | `jsonl` fsync + JPEG write |
| `align` | 0.156 | 0.1% | 327 | 0.48 | Runs before cheap size/score/frontalness checks |
| `db_add_event` | 0.138 | 0.1% | 6 | 23.06 | Synchronous SQLite commit |
| `db_add_face` | 0.110 | 0.0% | 3 | 36.78 | Synchronous SQLite commit |
| `quality` | 0.066 | 0.0% | 327 | 0.20 | Laplacian variance |
| `load_models` | 0.064 | 0.0% | 1 | 63.86 | Embedder ORT session init |
| `track` | 0.047 | 0.0% | 751 | 0.06 | IoU tracking |
| `match` | 0.007 | 0.0% | 46 | 0.15 | Cosine similarity |

## 3. Key Optimization Priorities

1. **Reuse `Detector` ONNX Runtime session** (eliminates 54–60% of baseline runtime immediately) + tune ORT session options (`ORT_SEQUENTIAL`, `intra_op_num_threads = physical_cores`, `ORT_ENABLE_ALL`).
2. **Eliminate redundant `save_frame_png`** (eliminates 11.6% of `video_sample1.mp4` runtime) and move disk I/O (JPEG crops, `events.log`, `events.jsonl`) to a crash-safe writer / atomic commit order.
3. **Reduce `Prefetcher` queue depth** (from 48 frames -> e.g. 4 frames): slashes peak RAM from 1,706 MB down to ~150–250 MB and reduces per-frame `read -> finished` latency from **6,400–10,600 ms** down to **<100 ms**!
4. **Optimize detector throughput & input size**: avoid double-running YOLO on empty frames (or run mirror only selectively / verify parity!), optimize letterbox resize (`INTER_LINEAR` vs `INTER_AREA` check parity, preallocated buffers, vectorized post-processing), and evaluate `det_input_size` (e.g., 480 or 512 vs 640) and `detection_frame_skip` with parity check!
5. **Fix `Gallery.add` bug & optimize recognition**: fix `self.embs[face_id]` cap (`max_per_id`), pre-allocate float32 normalized gallery matrix, gate `align_face`/`sharpness` behind cheap checks (`det.score`, `det.size`, `frontalness`), cache/skip redundant ArcFace embedding calls on already-identified tracks (periodic re-verification / best quality), and batch embeddings when multiple faces in a frame need recognition.
6. **Optimize video decode on skipped frames**: use `cap.grab()` for skipped frames (when `skip > 1`) to skip unnecessary YUV->BGR decoding!
