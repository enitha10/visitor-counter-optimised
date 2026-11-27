"""Lightweight, zero-dependency web dashboard for Visitor Counter output.

Off by default; runs as a separate process reading --out in read-only mode so it never slows the pipeline:
    python dashboard/app.py --out out/ --port 8080
"""
import argparse
import html
import json
import mimetypes
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


def read_dashboard_state(out_dir: Path):
    visitors_count = 0
    open_visits = set()
    recent_events = []

    db_path = out_dir / "visitors.db"
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            visitors_count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            rows = conn.execute(
                "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at FROM events ORDER BY id ASC"
            ).fetchall()
            for fid, ev, t, x1, y1, x2, y2, crop, created_at in rows:
                if ev == "entry":
                    open_visits.add(fid)
                else:
                    open_visits.discard(fid)
            recent_events = list(reversed(rows[-24:]))
        finally:
            conn.close()

    metrics = {}
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    return {
        "visitors_count": visitors_count,
        "currently_inside": len(open_visits),
        "recent_events": recent_events,
        "metrics": metrics,
    }


def render_html(state):
    m = state["metrics"]
    fps = m.get("fps", "n/a")
    p50 = m.get("latency_ms_p50", "n/a")
    cards = []
    for fid, ev, t, x1, y1, x2, y2, crop, created_at in state["recent_events"]:
        badge_bg = "#16a34a" if ev == "entry" else "#dc2626"
        cards.append(
            f'<div class="card">'
            f'<img src="/media/{html.escape(crop)}" alt="face {fid}"/>'
            f'<div class="meta">'
            f'<span class="badge" style="background:{badge_bg}">{html.escape(ev.upper())}</span> '
            f'<strong>Face #{fid}</strong><br/>'
            f't = {t:.2f}s &bull; [{x1},{y1},{x2},{y2}]<br/>'
            f'<small>{html.escape(str(created_at))}</small>'
            f'</div></div>'
        )
    cards_html = "\n".join(cards) if cards else "<p>No events recorded yet.</p>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="refresh" content="2"/>
<title>Visitor Counter Dashboard</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  .stats {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }}
  .stat {{ background: #1e293b; padding: 16px 22px; border-radius: 10px; min-width: 150px; }}
  .stat .val {{ font-size: 28px; font-weight: 700; color: #38bdf8; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }}
  .card {{ display: flex; gap: 12px; align-items: center; background: #1e293b; padding: 10px; border-radius: 10px; }}
  .card img {{ width: 64px; height: 64px; object-fit: cover; border-radius: 8px; background: #334155; }}
  .badge {{ color: #fff; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 700; }}
  small {{ color: #94a3b8; }}
</style>
</head>
<body>
  <h1>Visitor Counter &mdash; Live Dashboard</h1>
  <div class="stats">
    <div class="stat"><div>Unique Visitors</div><div class="val">{state['visitors_count']}</div></div>
    <div class="stat"><div>Currently Active</div><div class="val">{state['currently_inside']}</div></div>
    <div class="stat"><div>Pipeline FPS</div><div class="val">{fps}</div></div>
    <div class="stat"><div>p50 Latency (ms)</div><div class="val">{p50}</div></div>
  </div>
  <h2>Recent Events</h2>
  <div class="grid">{cards_html}</div>
</body>
</html>"""


def make_handler(out_dir: Path):
    out_resolved = out_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = render_html(read_dashboard_state(out_dir)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/state"):
                body = json.dumps(read_dashboard_state(out_dir), default=str).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/media/"):
                rel = unquote(self.path[len("/media/"):]).lstrip("/")
                target = (out_resolved / rel).resolve()
                if not str(target).startswith(str(out_resolved)) or not target.is_file():
                    self.send_error(404)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out/", help="pipeline output directory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    out_dir = Path(args.out)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(out_dir))
    print(f"Dashboard serving {out_dir.resolve()} at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
