# Baseline Architecture Map

## 1. Module Overview

| Module | Responsibility |
| --- | --- |
| `run.py` | CLI entry point (`--source`, `--config`, `--out`), signal handling (`SIGINT`/`SIGTERM`), `Store` / `Detector` / `Embedder` / `Pipeline` / `Source` lifecycle, atomic `metrics.json` write. |
| `eval.py` | External harness that clears `--out`, spawns `run.py`, samples child RSS and CPU via `psutil`, optionally performs `--kill-after` crash test, checks output consistency, and prints/saves `scorecard.json`. |
| `vcount/source.py` | `VideoSource` (sequential `cv2.VideoCapture` reads for files) and `LiveSource` (background reader thread keeping latest frame for `rtsp://` URLs with reconnect). |
| `vcount/models.py` | Sets OpenCV threads (`cv2.setNumThreads`) and creates the `Embedder` ONNX Runtime session (`ORT_PARALLEL`). Passes detector path (not session) to `Detector`. |
| `vcount/detector.py` | `Detector`: YOLOv8n-face letterbox preprocessing, ONNX Runtime inference, DFL box + 5-landmark decoding, and `cv2.dnn.NMSBoxes`. |
| `vcount/align.py` | Umeyama 5-point similarity transform (`112x112` affine warp), frontalness heuristic, Laplacian variance sharpness, and `face_quality`. |
| `vcount/recognition.py` | `Embedder` (ArcFace `w600k_mbf.onnx`, L2-normalized 512-d float32 vector) and `Gallery` (cosine similarity matching against stored embeddings). |
| `vcount/tracker.py` | Greedy IoU tracker matching detections to active tracks, creating new tracks, and expiring tracks after `track_max_age_s`. |
| `vcount/visits.py` | Tracks open visits per `face_id`; emits `"entry"` on first recognition and `"exit"` when unseen for `exit_grace_s` or at `finish()`. |
| `vcount/pipeline.py` | `Prefetcher` (threaded bounded queue of 48 decoded frames) and `Pipeline.process` per-frame orchestration (`detect -> track -> recognise -> visit -> store`). |
| `vcount/store.py` | Persistence layer: SQLite `visitors.db` (`faces`, `events`), `events.jsonl` (+ startup `_reconcile_jsonl`), `events.log`, JPEG face crops, and full-frame PNG `save_frame`. |

## 2. Data Flow

```text
VideoSource / LiveSource
   │  (frame BGR, video_time_s, read_time)
   ▼
Prefetcher (background thread, Queue maxsize=48)
   │
   ▼
Pipeline.process(frame, t)
   ├─► Skip check: (frame_idx - 1) % detection_frame_skip != 0 -> return
   ├─► Detector.detect(frame) [if empty: detect(flipped_frame) + unmirror]
   ├─► Filter detections: d.size >= min_face_px
   ├─► Tracker.update(dets, t) -> matched, new, removed
   ├─► For each tr in matched + new:
   │      ├─► align_face(frame, tr.det) -> 112x112
   │      ├─► face_quality(tr.det, aligned)
   │      ├─► if quality >= registration_min_quality:
   │      │      ├─► Embedder.embed(aligned) -> 512-d float32
   │      │      ├─► Gallery.match(emb) -> (best_id, sim)
   │      │      └─► Register new face in Store / update Gallery / switch ID
   │      └─► Visits.seen(...) -> entry Event (if first sighting)
   ├─► Visits.expire(t) -> exit Events
   └─► Store.add_event + Store.save_frame + Store.flush
```

## 3. Identified Baseline Bottlenecks & Bugs (Hot Path)

1. **`Detector.detect` reloads the ONNX model on every frame** (`vcount/detector.py:51`): `ort.InferenceSession(self.model_path, ...)` is constructed inside `detect()` instead of once in `__init__` / `models.py`.
2. **Synchronous full-frame PNG saving** (`vcount/store.py:123`, `vcount/pipeline.py:79,82`): `save_frame()` writes full 4MP/4K PNGs to `logs/frames/` on every entry and exit on the main thread.
3. **Double detection on empty frames** (`vcount/pipeline.py:58-61`): When `dets` is empty, it allocates a contiguous horizontally flipped full-res frame and runs full YOLO inference a second time.
4. **Unbounded `Gallery` growth & `fps_by_tenth` slowdown** (`vcount/recognition.py:36-37`): `lst = lst[:1] + lst[2:]` rebinds a local variable instead of `self.embs[face_id]`, so the gallery grows every frame instead of staying capped at `max_per_id=8`.
5. **ArcFace embedding runs on every matched track on every detection frame** (`vcount/pipeline.py:70-111`): Even already-identified tracks run `align_face`, `Laplacian`, `Embedder.embed()`, and `Gallery.match()` every detection frame, with no caching or periodic re-verification interval.
6. **Thread oversubscription in ONNX Runtime** (`vcount/models.py:18-21`): `ORT_PARALLEL` with `intra_op=12` and `inter_op=12` causes thread contention on 6 physical cores.
7. **Memory bloat and high per-frame latency from `Prefetcher(depth=48)`** (`vcount/pipeline.py:120`): Queuing 48 4K/4MP frames holds >1 GB of raw BGR buffers and inflates `read_time -> finished` latency to seconds.
8. **Crash-inconsistency in `Store` (`--kill-after` failure)** (`vcount/store.py:84-114`): `add_event` commits the SQLite row before `flush()` writes `events.jsonl` and JPEG crops. A `kill -9` after DB commit leaves DB rows without crops on disk.
9. **Redundant per-frame crops & image allocations**: `crop_face(frame, tr.det.bbox)` copies a BGR patch on every frame for `visits.seen` even though crops are only written on entry/exit; `Detector` creates a fresh `114`-filled canvas and uses `INTER_AREA` on full 4K/4MP frames every cycle.
