"""Unit tests for Gallery, Tracker, crop_face, config validation, and Store idempotency."""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import load_config, validate_config
from vcount.detector import Detection
from vcount.pipeline import crop_face
from vcount.recognition import Gallery
from vcount.store import Store
from vcount.tracker import Tracker, iou
from vcount.visits import Event


def _unit_vec(seed, dim=512):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_gallery_eviction_and_geometric_growth():
    g = Gallery(threshold=0.5, max_per_id=4, emb_dim=16)
    # Add more than initial capacity (64) across multiple IDs to force matrix growth
    for fid in range(1, 25):
        for k in range(6):
            v = np.zeros(16, dtype=np.float32)
            v[fid % 16] = 1.0
            v[(fid + 1) % 16] = 0.05 * k
            v /= np.linalg.norm(v)
            g.add(fid, v)
        assert len(g.embs[fid]) == 4  # max_per_id enforced in-place

    q = np.zeros(16, dtype=np.float32)
    q[3] = 1.0
    best_id, sim = g.match(q)
    assert best_id == 3
    assert sim > 0.9


def test_gallery_empty_and_threshold():
    g = Gallery(threshold=0.8, max_per_id=4, emb_dim=8)
    v = np.ones(8, dtype=np.float32) / np.sqrt(8)
    assert g.match(v) == (None, -1.0)
    g.add(1, v)
    orth = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float32) / np.sqrt(8)
    best_id, sim = g.match(orth)
    assert best_id is None
    assert abs(sim) < 1e-5


def test_tracker_iou_and_expiry():
    tr = Tracker(max_age_s=1.0, iou_threshold=0.3)
    d1 = Detection(np.array([10, 10, 50, 50], np.float32), 0.9, np.zeros((5, 2), np.float32))
    matched, new, removed = tr.update([d1], 0.0)
    assert len(new) == 1 and not matched and not removed

    d1_moved = Detection(np.array([12, 12, 52, 52], np.float32), 0.9, np.zeros((5, 2), np.float32))
    matched, new, removed = tr.update([d1_moved], 0.5)
    assert len(matched) == 1 and matched[0].track_id == 1 and not new and not removed

    matched, new, removed = tr.update([], 1.6)
    assert len(removed) == 1 and removed[0].track_id == 1
    assert iou([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] == pytest.approx(1.0)


def test_crop_face_clamps_out_of_bounds_and_zero_size():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    c1 = crop_face(frame, np.array([-50, -50, -10, -10], np.float32))
    assert c1.shape[0] >= 1 and c1.shape[1] >= 1
    c2 = crop_face(frame, np.array([115, 95, 130, 110], np.float32))
    assert c2.shape[0] >= 1 and c2.shape[1] >= 1


def test_config_validation(tmp_path):
    bad = {"det_input_size": 600, "models": {"detector": "a", "recognizer": "b"}}
    with pytest.raises(ValueError, match="multiple of 32"):
        validate_config(bad)

    bad_conf = {"det_conf": 1.5, "models": {"detector": "a", "recognizer": "b"}}
    with pytest.raises(ValueError, match="det_conf"):
        validate_config(bad_conf)

    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(json.dumps({"models": {"detector": "m1.onnx", "recognizer": "m2.onnx"}}))
    loaded = load_config(cfg_path)
    assert loaded["detection_frame_skip"] == 2
    assert loaded["jpeg_quality"] == 85


def test_store_idempotent_events_and_recovery(tmp_path):
    out_dir = tmp_path / "out"
    crop = np.full((40, 40, 3), 128, dtype=np.uint8)
    s = Store(out_dir)
    fid = s.add_face(_unit_vec(1), 1.0)
    ev = Event(fid, "entry", 1.0, np.array([10, 10, 50, 50], np.float32), crop)
    s.add_event(ev)
    s.add_event(ev)  # duplicate replay event must be ignored idempotently
    s.close()

    # Corrupt jsonl with a torn line and verify recovery restores exact clean state
    with open(out_dir / "events.jsonl", "a", encoding="utf-8") as f:
        f.write('{"face_id": 99')
    s2 = Store(out_dir)
    s2.close()

    lines = (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    db = sqlite3.connect(out_dir / "visitors.db")
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    db.close()
