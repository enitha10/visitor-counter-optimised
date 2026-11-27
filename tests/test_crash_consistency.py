"""Crash-consistency tests: kill run.py mid-run over multiple random rounds, recover, and verify parity."""
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = ROOT / "data" / "video_sample1.mp4"


def _assert_clean_state(out_dir: Path):
    # No leftover .tmp or .init artifacts after recovery
    assert not (out_dir / "visitors.db.init").exists()
    logs_dir = out_dir / "logs"
    if logs_dir.exists():
        assert list(logs_dir.rglob("*.tmp")) == []

    # Parse events.jsonl cleanly
    jsonl_path = out_dir / "events.jsonl"
    events = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            events.append(json.loads(line))

    # Every event has a decodable crop
    referenced = set()
    for ev in events:
        crop_path = out_dir / ev["crop"]
        assert crop_path.exists(), f"missing crop {ev['crop']}"
        assert cv2.imread(str(crop_path)) is not None, f"corrupt crop {ev['crop']}"
        referenced.add(crop_path.resolve())

    # No orphan .jpg files
    for sub in ("entries", "exits"):
        sub_dir = logs_dir / sub
        if sub_dir.exists():
            for jpg in sub_dir.rglob("*.jpg"):
                assert jpg.resolve() in referenced, f"orphan crop {jpg}"

    # DB rows match events.jsonl exactly
    db = sqlite3.connect(out_dir / "visitors.db")
    try:
        rows = db.execute("SELECT face_id, event, video_time_s, crop FROM events").fetchall()
        faces_count = db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    finally:
        db.close()

    in_jsonl = Counter((e["face_id"], e["event"], round(float(e["video_time_s"]), 2), e["crop"]) for e in events)
    in_db = Counter((r[0], r[1], round(float(r[2]), 2), r[3]) for r in rows)
    assert in_jsonl == in_db
    if events:
        assert faces_count >= len({e["face_id"] for e in events})

    # Every event has a line in events.log
    log_text = (out_dir / "events.log").read_text(encoding="utf-8") if (out_dir / "events.log").exists() else ""
    for ev in events:
        assert f"crop={ev['crop']}" in log_text

    return events


@pytest.mark.skipif(not SAMPLE_VIDEO.exists(), reason="sample video not present in data/")
def test_random_sigkill_and_recovery(tmp_path):
    rng = random.Random(42)
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable,
        str(ROOT / "run.py"),
        "--source",
        str(SAMPLE_VIDEO),
        "--config",
        str(ROOT / "config.json"),
        "--out",
        str(out_dir),
    ]

    # Kill mid-run across 4 rounds at random delays
    for round_idx in range(4):
        proc = subprocess.Popen(cmd, cwd=ROOT)
        delay = rng.uniform(0.6, 2.5)
        time.sleep(delay)
        if proc.poll() is None:
            proc.kill()
            proc.wait()

        # Simulate a torn last line in events.jsonl & an orphan .tmp crop file before recovery
        if round_idx == 1:
            jsonl = out_dir / "events.jsonl"
            if jsonl.exists():
                with open(jsonl, "a", encoding="utf-8") as f:
                    f.write('{"face_id": 999, "event": "entry", "torn": ')
            orphan_tmp = out_dir / "logs" / "entries" / "orphan.jpg.tmp"
            orphan_tmp.parent.mkdir(parents=True, exist_ok=True)
            orphan_tmp.write_bytes(b"partial")

    # Final clean run into the same --out triggers Store._recover() and completes all visits
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    events = _assert_clean_state(out_dir)
    assert len(events) > 0

    # Every entry/exit pair is balanced and closes cleanly at EOF
    open_faces = {}
    for ev in events:
        fid = ev["face_id"]
        if ev["event"] == "entry":
            assert not open_faces.get(fid), f"duplicate open entry for face {fid}"
            open_faces[fid] = True
        elif ev["event"] == "exit":
            assert open_faces.get(fid), f"exit without open entry for face {fid}"
            open_faces[fid] = False
        else:
            pytest.fail(f"unexpected event type {ev['event']}")
    assert not any(open_faces.values()), f"unclosed visits at EOF: {open_faces}"
