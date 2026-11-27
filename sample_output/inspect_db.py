"""Print rows from sample_output/visitors.db for quick verification."""
import sqlite3
from pathlib import Path

db_path = Path(__file__).resolve().parent / "visitors.db"
conn = sqlite3.connect(db_path)
print("=== faces ===")
for fid, t_s, created_at, blob in conn.execute(
    "SELECT face_id, created_video_s, created_at, length(embedding) FROM faces ORDER BY face_id"
):
    print(f"face_id={fid} created_video_s={t_s} created_at={created_at} emb_bytes={blob}")

print("\n=== events ===")
for row in conn.execute(
    "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at FROM events ORDER BY id"
):
    print(row)
conn.close()
