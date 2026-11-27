# Demo Video Script (3–4 Minutes, Loom / YouTube)

**Target Duration:** ~3 min 30 sec  
**Setup before recording:** Open terminal in `visitor-counter/` with `.venv` activated (`source .venv/bin/activate` or `.venv\Scripts\activate`).

---

## 0:00 – 0:25 | Introduction & Problem Statement
- **Show:** `README.md` / repo folder + `docs/MACHINE.md`.
- **Say:**
  > "Hi, this is my submission for the Katomaran Visitor Counter Challenge. Everything runs strictly on CPU (`AMD Ryzen 5 7535HS`, no GPU). The baseline pipeline detected and tracked faces accurately, but ran at only **5–7 FPS** with **6–10 seconds per-frame latency** and up to **1.7 GB peak RAM**."

---

## 0:25 – 1:10 | Baseline vs. Final Scorecard Demo
- **Run (or show saved baseline vs live final eval):**
  ```bash
  # Baseline reference (already saved from unmodified baseline tag)
  cat baseline_results/record_20250620_190324.txt

  # Run final optimized pipeline against baseline
  python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline_results/record_20250620_190324_baseline.json
  ```
- **Show:** Terminal output printing `48–53 fps (1.9–2.1x real time)`, `~8.8–9.6x speedup`, `p50 latency ~65 ms` (down from `10,662 ms`), `RAM 330 MB` (down from `909 MB`), and `PASS: 6 of 6 baseline events matched; output unchanged`.
- **Also show:** `RESULTS.md` and `docs/benchmark_comparison.png` showing **7.83x average speedup** across the 4 reference videos and **50.83 fps average** across all 23 dataset videos.

---

## 1:10 – 2:10 | Walkthrough of Key Optimizations
- **Show:** `vcount/detector.py`, `vcount/recognition.py`, `vcount/pipeline.py`, `vcount/source.py`.
- **Say:**
  > "We profiled every stage and fixed the bottlenecks systematically without changing model weights or breaking event parity:
  > 1. **Persistent ORT Sessions & CPU Threading:** Baseline reloaded `yolov8n-face.onnx` on every detection frame (54–60% of total time). We load it once with `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, and SMT-aware thread sizing.
  > 2. **Dynamic Rectangular Letterbox Padding:** Exploiting YOLOv8n-face's dynamic H/W axes, 16:9 frames pad to `640x384` instead of `640x640` — cutting YOLO FLOPs ~40% at the exact same pixel scale (`22.7 ms/call`).
  > 3. **Prefetcher Depth & Skipped-Frame `cv2.grab()`:** Reduced `Prefetcher` from 48 to 2 frames (cutting peak RAM 65% and p50 latency 138x), removed undocumented full-frame PNG dumps, and used `cv2.grab()` on skipped frames.
  > 4. **Idle Motion Gate & No Redundant Mirror Retry:** When no faces are tracked, a `160x90` motion check skips static frames with a `0.5s` heartbeat, and `mirror_on_empty: false` removes double YOLO passes.
  > 5. **Gallery Bug Fix & Exact Quality Gating:** Fixed `Gallery.add` where local list rebinding caused unbounded embedding growth and `-18%` slowdown over time, added pre-allocated float32 gallery buffers, pre-alignment quality checks, and batched `embed_batch()`."

---

## 2:10 – 2:50 | Crash-Safe Persistence (`kill -9`) & Sample Outputs
- **Run live crash recovery test:**
  ```bash
  python eval.py --source data/video_sample1.mp4 --config config.json --out out/ --kill-after 2.0 --baseline baseline_results/video_sample1_baseline.json
  ```
- **Show:** `kill test: killed right after a database write; output checked, then rerun into the same --out` -> `Output check PASS`, `12 of 12 baseline events matched`.
- **Inspect `sample_output/`:**
  ```bash
  python sample_output/inspect_db.py
  ```
  Show `sample_output/events.jsonl`, `sample_output/events.log`, and `sample_output/logs/entries/` + `exits/` face crops. Explain atomic `crop.tmp -> fsync -> os.replace -> SQLite WAL UNIQUE -> events.log/jsonl fsync` and startup `_recover()`.

---

## 2:50 – 3:25 | Live RTSP Resilience & Optional Dashboard
- **Run:**
  ```bash
  pytest tests/ -v
  ```
- **Highlight:** `test_live_source_reconnect_and_zero_lag` and `test_live_pipeline_end_to_end` verifying TCP low-latency RTSP (`CAP_PROP_BUFFERSIZE=1`, stale frame dropping, exponential backoff reconnects) plus `test_random_sigkill_and_recovery`.
- **Optional:** Launch `python dashboard/app.py --out sample_output/ --port 8080` briefly in a browser tab showing live visitor count, metrics, and face crop thumbnails.

---

## 3:25 – 3:40 | Closing
- **Show:** `README.md` final line (`This project is a part of a hackathon run by https://katomaran.com`).
- **Say:** "Thank you! Everything is reproducible on CPU with the exact pinned weights and commands in `README.md`."
