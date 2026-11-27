"""Crash-safe persistence layer: visitors.db (SQLite WAL), events.jsonl, events.log, and face crops.

Commit protocol per event (runs on a dedicated single writer thread):
  1. Encode JPEG -> write <crop>.tmp -> flush + os.fsync -> atomic os.replace to final path.
  2. Insert into SQLite `events` (UNIQUE(face_id, event, video_time_s)) inside a transaction and commit.
  3. If newly inserted, write events.log line (flushed) and events.jsonl line (flushed + os.fsync).

On startup, Store._recover() cleans orphan .tmp files, verifies DB rows have decodable crops,
deletes orphan unreferenced crops, drops any torn last line of events.jsonl, and reconciles
missing committed DB rows into events.jsonl and events.log.
"""
import json
import logging
import os
import queue
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(
    face_id INTEGER PRIMARY KEY,
    created_video_s REAL,
    created_at TEXT,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY,
    face_id INTEGER,
    event TEXT,
    video_time_s REAL,
    x1 INTEGER,
    y1 INTEGER,
    x2 INTEGER,
    y2 INTEGER,
    crop TEXT,
    created_at TEXT,
    UNIQUE(face_id, event, video_time_s)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_unique ON events(face_id, event, video_time_s);
CREATE INDEX IF NOT EXISTS idx_events_face_id ON events(face_id);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _configure_sqlite(conn):
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA busy_timeout=5000")


class Store:
    def __init__(self, out_dir, jpeg_quality=85):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = int(jpeg_quality)

        db_path = self.out / "visitors.db"
        if not db_path.exists() or db_path.stat().st_size == 0:
            init_path = self.out / "visitors.db.init"
            init_path.unlink(missing_ok=True)
            init_db = sqlite3.connect(init_path, timeout=30.0)
            init_db.executescript(SCHEMA)
            init_db.commit()
            _configure_sqlite(init_db)
            init_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            init_db.close()
            os.replace(init_path, db_path)

        self.db = sqlite3.connect(db_path, timeout=30.0)
        _configure_sqlite(self.db)
        self.db.executescript(SCHEMA)
        self.db.commit()

        self._recover()

        row = self.db.execute("SELECT COALESCE(MAX(face_id), 0) FROM faces").fetchone()
        self._next_face_id = int(row[0]) + 1

        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        for h in list(self.log.handlers):
            self.log.removeHandler(h)
            h.close()
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

        self._queue = queue.Queue()
        self._closed = False
        self._writer_err = None
        self._writer = threading.Thread(target=self._writer_loop, daemon=True, name="vcount-store-writer")
        self._writer.start()

    def _recover(self):
        """Reconcile crops, visitors.db, events.jsonl, and events.log after an unexpected kill."""
        (self.out / "visitors.db.init").unlink(missing_ok=True)
        logs_dir = self.out / "logs"
        if logs_dir.exists():
            for tmp_file in logs_dir.rglob("*.tmp"):
                tmp_file.unlink(missing_ok=True)

        rows = self.db.execute(
            "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id"
        ).fetchall()

        valid_rows = []
        bad_ids = []
        referenced_crops = set()
        for row_id, face_id, event, t, x1, y1, x2, y2, crop in rows:
            crop_path = self.out / crop
            if crop_path.exists() and crop_path.stat().st_size > 0 and cv2.imread(str(crop_path)) is not None:
                valid_rows.append((face_id, event, round(float(t), 2), x1, y1, x2, y2, crop))
                referenced_crops.add(crop_path.resolve())
            else:
                bad_ids.append((row_id,))

        if bad_ids:
            self.db.executemany("DELETE FROM events WHERE id = ?", bad_ids)
            self.db.commit()

        # Remove orphan crop files written just before a crash before DB commit.
        for sub in ("entries", "exits"):
            sub_dir = logs_dir / sub
            if sub_dir.exists():
                for jpg in sub_dir.rglob("*.jpg"):
                    if jpg.resolve() not in referenced_crops:
                        jpg.unlink(missing_ok=True)

        # Reconcile events.jsonl: keep valid complete lines matching committed DB rows, append any missing.
        valid_keys = {(r[0], r[1], r[2]): r for r in valid_rows}
        jsonl_path = self.out / "events.jsonl"
        kept_lines = []
        seen_keys = set()
        if jsonl_path.exists():
            for raw in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
                if not raw.endswith("\n"):
                    continue
                try:
                    d = json.loads(raw)
                    key = (d["face_id"], d["event"], round(float(d["video_time_s"]), 2))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                if key in valid_keys and key not in seen_keys:
                    kept_lines.append(raw)
                    seen_keys.add(key)

        missing_lines = []
        for key, (face_id, event, t, x1, y1, x2, y2, crop) in valid_keys.items():
            if key not in seen_keys:
                obj = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": [x1, y1, x2, y2], "crop": crop}
                missing_lines.append(json.dumps(obj) + "\n")

        if jsonl_path.exists() or missing_lines:
            tmp = jsonl_path.with_name(jsonl_path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("".join(kept_lines) + "".join(missing_lines))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, jsonl_path)

        # Reconcile events.log: ensure every committed DB row has its crop=... log line.
        log_path = self.out / "events.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        missing_log = []
        for face_id, event, t, x1, y1, x2, y2, crop in valid_rows:
            if f"crop={crop}" not in log_text:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S,000")
                missing_log.append(f"{ts} t={t:.2f} {event} face_id={face_id} bbox={[x1, y1, x2, y2]} crop={crop}\n")
        if missing_log:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write("".join(missing_log))
                f.flush()
                os.fsync(f.fileno())

    def _writer_loop(self):
        wdb = sqlite3.connect(self.out / "visitors.db", timeout=30.0)
        _configure_sqlite(wdb)
        try:
            while True:
                item = self._queue.get()
                kind = item[0]
                try:
                    if kind == "stop":
                        break
                    elif kind == "barrier":
                        item[1].set()
                    elif kind == "face":
                        _, face_id, video_s, ts, emb_bytes = item
                        wdb.execute(
                            "INSERT OR IGNORE INTO faces(face_id, created_video_s, created_at, embedding) VALUES (?, ?, ?, ?)",
                            (face_id, video_s, ts, emb_bytes),
                        )
                        wdb.commit()
                    elif kind == "event":
                        _, face_id, event, t, bbox, rel, crop, ts = item
                        self._commit_event(wdb, face_id, event, t, bbox, rel, crop, ts)
                except Exception as exc:
                    self._writer_err = exc
                    if kind == "barrier":
                        item[1].set()
                finally:
                    self._queue.task_done()
        finally:
            wdb.close()

    def _commit_event(self, wdb, face_id, event, t, bbox, rel, crop, ts):
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if crop is None or crop.size == 0:
            crop = np.zeros((16, 16, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError(f"failed to encode JPEG crop for {rel}")

        tmp_path = path.with_name(path.name + ".tmp")
        with open(tmp_path, "wb") as f:
            f.write(buf.tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

        cur = wdb.execute(
            "INSERT OR IGNORE INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (face_id, event, t, *bbox, rel, ts),
        )
        wdb.commit()
        if cur.rowcount == 1:
            self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, event, face_id, bbox, rel)
            self._handler.flush()
            line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": bbox, "crop": rel}
            self.jsonl.write(json.dumps(line) + "\n")
            self.jsonl.flush()
            os.fsync(self.jsonl.fileno())

    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        face_id = self._next_face_id
        self._next_face_id += 1
        self._queue.put(("face", face_id, round(float(video_s), 2), now_iso(), emb.astype(np.float32).tobytes()))
        return face_id

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        folder = "entries" if ev.event == "entry" else "exits"
        rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        self._queue.put(("event", ev.face_id, ev.event, t, bbox, rel, ev.crop, now_iso()))

    def flush(self):
        """Wait until all queued faces and events have been persisted to disk and SQLite."""
        if self._closed or not self._writer.is_alive():
            return
        done = threading.Event()
        self._queue.put(("barrier", done))
        done.wait()
        if self._writer_err is not None:
            raise self._writer_err

    def close(self):
        if self._closed:
            return
        self.flush()
        self._closed = True
        self._queue.put(("stop",))
        self._writer.join(timeout=10)
        try:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        """Optional debug helper (disabled by default in Pipeline)."""
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)
