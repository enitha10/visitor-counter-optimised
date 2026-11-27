"""Simulated live RTSP stream tests: real-time pacing, frame dropping, reconnect backoff, clean stop."""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = ROOT / "data" / "video_sample1.mp4"

import sys
sys.path.insert(0, str(ROOT))

from run import load_config
from vcount.models import load_models
from vcount.pipeline import Pipeline, run
from vcount.source import LiveSource
from vcount.store import Store


class SimulatedLiveCapture:
    """Mimics an RTSP cv2.VideoCapture: emits frames at target FPS and drops once to test reconnect."""

    def __init__(self, frames, fps=25.0, drop_after=None):
        self.frames = frames
        self.interval = 1.0 / fps
        self.drop_after = drop_after
        self.idx = 0
        self.start = time.perf_counter()
        self.opened = True

    def isOpened(self):
        return self.opened

    def set(self, prop, val):
        return True

    def read(self):
        if not self.opened:
            return False, None
        if self.drop_after is not None and self.idx >= self.drop_after:
            self.opened = False
            return False, None
        target = self.start + self.idx * self.interval
        now = time.perf_counter()
        if target > now:
            time.sleep(target - now)
        frame = self.frames[self.idx % len(self.frames)]
        self.idx += 1
        return True, frame

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return (self.idx - 1) * self.interval * 1000.0
        return 0.0

    def release(self):
        self.opened = False


def test_live_source_reconnect_and_zero_lag(tmp_path):
    # Create synthetic frames (no video file needed for unit-level LiveSource test)
    frames = [np.full((240, 320, 3), i * 15 % 255, dtype=np.uint8) for i in range(10)]
    attempts = {"count": 0}

    def fake_open(_url):
        attempts["count"] += 1
        # Drop first connection after 5 frames; keep second connection open
        drop = 5 if attempts["count"] == 1 else None
        return SimulatedLiveCapture(frames, fps=30.0, drop_after=drop)

    src = LiveSource("rtsp://simulated/stream", open_capture=fake_open, reconnect_s=0.05, max_reconnect_s=0.2)
    try:
        times = []
        deadline = time.monotonic() + 5.0
        while len(times) < 12 and time.monotonic() < deadline:
            item = src.read(timeout=0.5)
            if item is None:
                continue
            frame, video_t, read_t = item
            assert frame.shape == (240, 320, 3)
            times.append(video_t)
            if len(times) == 6:
                # Simulate slow consumer: LiveSource should drop stale frames without growing lag
                time.sleep(0.25)
        assert attempts["count"] >= 2, "expected stream drop + reconnect"
        assert len(times) >= 12
        # Monotonic video timestamps across reconnect
        assert all(b >= a for a, b in zip(times, times[1:]))
        # Latest-frame semantics: frames_read >= frames returned
        assert src.frames_read >= len(times)
    finally:
        src.close()


@pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="sample video not present in data/")
def test_live_pipeline_end_to_end(tmp_path):
    cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    frames = []
    for _ in range(90):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    assert len(frames) >= 30

    cfg = load_config(ROOT / "config.json")
    store = Store(tmp_path / "live_out", jpeg_quality=cfg["jpeg_quality"])
    det, emb = load_models(cfg)
    pipeline = Pipeline(cfg, det, emb, store)
    src = LiveSource(
        "rtsp://simulated/live",
        open_capture=lambda _url: SimulatedLiveCapture(frames, fps=25.0),
        reconnect_s=0.05,
    )
    stop = threading.Event()
    timer = threading.Timer(4.0, stop.set)
    timer.start()
    try:
        metrics = run(pipeline, src, stop)
    finally:
        timer.cancel()
        src.close()
        store.flush()
        visitors = store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        store.close()

    assert metrics["frames_processed"] > 0
    assert visitors >= 1
    assert metrics["latency_ms_p95"] < 1000.0
