"""Unique visitor counter.

    python run.py --source <video file | rtsp://...> --config config.json --out <dir>
"""
import argparse
import json
import os
import signal
import threading
from pathlib import Path

from vcount.models import load_models
from vcount.pipeline import Pipeline, run
from vcount.source import open_source
from vcount.store import Store

DEFAULTS = {
    "num_threads": 0,
    "detection_frame_skip": 2,
    "det_input_size": 640,
    "det_conf": 0.5,
    "min_face_px": 32,
    "track_max_age_s": 1.0,
    "exit_grace_s": 2.0,
    "registration_min_quality": 0.5,
    "match_threshold": 0.4,
    "mirror_on_empty": False,
    "motion_gate": True,
    "motion_heartbeat_s": 0.5,
    "jpeg_quality": 85,
}


def validate_config(cfg):
    merged = {**DEFAULTS, **cfg}
    if "models" not in merged or "detector" not in merged["models"] or "recognizer" not in merged["models"]:
        raise ValueError("config.json must define models.detector and models.recognizer")
    if int(merged["detection_frame_skip"]) < 1:
        raise ValueError("detection_frame_skip must be >= 1")
    if int(merged["det_input_size"]) <= 0 or int(merged["det_input_size"]) % 32 != 0:
        raise ValueError("det_input_size must be a positive multiple of 32")
    if not (0.0 < float(merged["det_conf"]) < 1.0):
        raise ValueError("det_conf must be in (0, 1)")
    if int(merged["min_face_px"]) < 1:
        raise ValueError("min_face_px must be >= 1")
    if float(merged["track_max_age_s"]) < 0 or float(merged["exit_grace_s"]) < 0:
        raise ValueError("track_max_age_s and exit_grace_s must be >= 0")
    if not (0.0 <= float(merged["registration_min_quality"]) <= 1.0):
        raise ValueError("registration_min_quality must be in [0, 1]")
    if not (-1.0 <= float(merged["match_threshold"]) <= 1.0):
        raise ValueError("match_threshold must be in [-1, 1]")
    if not (1 <= int(merged["jpeg_quality"]) <= 100):
        raise ValueError("jpeg_quality must be in [1, 100]")
    return merged


def load_config(path):
    cfg = validate_config(json.loads(Path(path).read_text(encoding="utf-8")))
    base = Path(path).resolve().parent
    cfg["models"] = {k: str(base / v) for k, v in cfg["models"].items()}
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file or rtsp:// URL")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", required=True, help="output directory (rerunning into it continues it)")
    ap.add_argument("--profile", action="store_true", help="print per-stage timing breakdown at exit")
    args = ap.parse_args()

    profile = args.profile or os.environ.get("VCOUNT_PROFILE", "").lower() in ("1", "true", "yes")
    cfg = load_config(args.config)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    store = Store(args.out, jpeg_quality=cfg["jpeg_quality"])
    detector, embedder = load_models(cfg)
    pipeline = Pipeline(cfg, detector, embedder, store, profile=profile)
    source = open_source(args.source, grab_skip=pipeline.skip)
    try:
        metrics = run(pipeline, source, stop)
    finally:
        source.close()
        store.flush()
        visitors = store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        store.close()

    tmp = Path(args.out) / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=2))
    os.replace(tmp, Path(args.out) / "metrics.json")
    if profile and pipeline.stage_times:
        print("Stage timings (s):", {k: round(v, 3) for k, v in sorted(pipeline.stage_times.items(), key=lambda kv: -kv[1])})
    print(f"{metrics['frames_processed']} frames at {metrics['fps']} fps, {visitors} unique visitors")


if __name__ == "__main__":
    main()
