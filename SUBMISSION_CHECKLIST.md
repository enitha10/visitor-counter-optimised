# Submission Checklist (`Katomaran Hackathon.pdf`)

Mapping every requirement from `Katomaran Hackathon.pdf` to its verified location in the repository:

| Requirement | Status | Where Satisfied |
| --- | --- | --- |
| Keep existing model weights in repo (no swapping to bigger/different model) | [x] | `models/yolov8n-face.onnx`, `models/w600k_mbf.onnx` (tracked in git, SHA-256 verified via `scripts/download_models.py`) |
| Keep existing CLI commands and output format working | [x] | `run.py`, `eval.py`, `README.md` (verified by running both commands end-to-end) |
| `out/events.jsonl` fields unchanged (`face_id`, `event`, `video_time_s`, `bbox`, `crop`) | [x] | `vcount/store.py`, verified by `eval.py` and `sample_output/events.jsonl` |
| No video-specific special-casing or hard-coding | [x] | Generic config-driven logic in `vcount/` (`config.json`); verified across all 23 videos |
| Output parity preserved at submitted `config.json` | [x] | `tools/compare_outputs.py` + `eval.py --baseline` (`100%` precision & recall across all 4 golden baselines; `RESULTS.md`) |
| Build on existing code (modular, scalable, clearly commented) | [x] | Incremental commits on top of `baseline` tag in `vcount/` |
| Runs on CPU-only laptop (no GPU required) | [x] | Strictly `CPUExecutionProvider` (`vcount/models.py`), `docs/MACHINE.md` |
| Works on live RTSP stream without lag accumulation | [x] | `vcount/source.py` (`LiveSource`, TCP low-delay, `BUFFERSIZE=1`, exponential backoff), verified in `tests/test_rtsp_live.py` |
| Complete logging: crop (`logs/entries|exits/YYYY-MM-DD/`), DB row (`visitors.db`), `events.log`, `events.jsonl` | [x] | `vcount/store.py`, verified by `eval.py` across 21 visitor-containing videos and `sample_output/` |
| Resilient to unexpected interruptions (`kill -9` / `SIGKILL`) | [x] | Atomic commit protocol + startup `Store._recover()` (`vcount/store.py`), verified by `eval.py --kill-after` and `tests/test_crash_consistency.py` |
| `RESULTS.md`: unmodified vs final scorecards & per-optimization impacts | [x] | [RESULTS.md](RESULTS.md) + `docs/benchmark_comparison.png` + `baseline_results/` + `final_results/` |
| `README.md`: setup, assumptions, final `config.json`, CPU/GPU/RAM, required ending line | [x] | [README.md](README.md) (ends with `"This project is a part of a hackathon run by https://katomaran.com"`) |
| `sample_output/` from one video (logs, face crops, DB) | [x] | `sample_output/` (from `record_20250620_190324.mp4`, includes `inspect_db.py`) |
| Optional frontend UI (added advantage) | [x] | `dashboard/app.py` (zero-dependency read-only live web UI, off by default) |
| Loom/YouTube video script prepared for user recording | [x] | [VIDEO_SCRIPT.md](VIDEO_SCRIPT.md) |
