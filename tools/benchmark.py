"""Compare baseline vs final scorecards and generate a before/after table + PNG chart.

Usage:
    python tools/benchmark.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_pairs(base_dir: Path, final_dir: Path):
    pairs = []
    for base_file in sorted(base_dir.glob("*_baseline.json")):
        stem = base_file.name.replace("_baseline.json", "")
        fin_file = final_dir / f"{stem}_scorecard.json"
        if not fin_file.exists():
            continue
        base_sc = json.loads(base_file.read_text(encoding="utf-8"))["scorecard"]
        fin_sc = json.loads(fin_file.read_text(encoding="utf-8"))
        pairs.append((stem, base_sc, fin_sc))
    return pairs


def draw_chart(pairs, out_png: Path):
    w, h = 1280, 560
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(img, "Visitor Counter: Baseline vs Final (CPU-Only)", (40, 42), font, 0.9, (25, 30, 40), 2, cv2.LINE_AA)
    # Legend
    cv2.rectangle(img, (860, 22), (882, 42), (170, 175, 185), -1)
    cv2.putText(img, "Baseline", (892, 39), font, 0.55, (60, 65, 75), 1, cv2.LINE_AA)
    cv2.rectangle(img, (1010, 22), (1032, 42), (46, 139, 87), -1)
    cv2.putText(img, "Final (Optimized)", (1042, 39), font, 0.55, (30, 90, 55), 1, cv2.LINE_AA)

    panels = [
        ("Throughput (FPS) - higher is better", lambda s: s["speed"]["fps"] or 0.0, "{:.1f}", 40),
        ("Median Latency (p50 ms) - lower is better", lambda s: s["latency_ms"]["p50"] or 0.0, "{:.0f}ms", 455),
        ("Peak Memory (MB) - lower is better", lambda s: float(s["memory_mb"]["peak"] or 0), "{:.0f}MB", 870),
    ]

    short_names = [p[0].replace("record_20250620_", "rec_") for p in pairs]
    for title, getter, fmt, x0 in panels:
        pw, ph = 375, 420
        y0 = 85
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (235, 238, 242), 1)
        cv2.putText(img, title, (x0 + 10, y0 + 26), font, 0.5, (40, 45, 55), 1, cv2.LINE_AA)

        vals_b = [getter(b) for _, b, _ in pairs]
        vals_f = [getter(f) for _, _, f in pairs]
        vmax = max(max(vals_b, default=1.0), max(vals_f, default=1.0), 1.0) * 1.18

        base_y = y0 + ph - 55
        usable_h = ph - 105
        slot_w = (pw - 30) // max(len(pairs), 1)
        bar_w = max(14, slot_w // 3)

        cv2.line(img, (x0 + 15, base_y), (x0 + pw - 15, base_y), (180, 185, 195), 1)
        for idx, (name, vb, vf) in enumerate(zip(short_names, vals_b, vals_f)):
            cx = x0 + 25 + idx * slot_w
            hb = int(round((vb / vmax) * usable_h))
            hf = int(round((vf / vmax) * usable_h))
            cv2.rectangle(img, (cx, base_y - hb), (cx + bar_w, base_y), (170, 175, 185), -1)
            cv2.rectangle(img, (cx + bar_w + 4, base_y - hf), (cx + 2 * bar_w + 4, base_y), (46, 139, 87), -1)

            cv2.putText(img, fmt.format(vb), (cx - 2, base_y - hb - 6), font, 0.36, (90, 95, 105), 1, cv2.LINE_AA)
            cv2.putText(img, fmt.format(vf), (cx + bar_w + 2, base_y - hf - 6), font, 0.36, (25, 95, 55), 1, cv2.LINE_AA)
            cv2.putText(img, name, (cx, base_y + 20), font, 0.38, (50, 55, 65), 1, cv2.LINE_AA)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-dir", default=str(ROOT / "baseline_results"))
    ap.add_argument("--final-dir", default=str(ROOT / "final_results"))
    ap.add_argument("--chart", default=str(ROOT / "docs" / "benchmark_comparison.png"))
    args = ap.parse_args()

    pairs = load_pairs(Path(args.baseline_dir), Path(args.final_dir))
    if not pairs:
        raise SystemExit("No matching baseline/final scorecard pairs found.")

    draw_chart(pairs, Path(args.chart))
    print("| Video | Base FPS | Final FPS | Speedup | Base p50 (ms) | Final p50 (ms) | Base RAM (MB) | Final RAM (MB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for stem, b, f in pairs:
        bfps, ffps = b["speed"]["fps"], f["speed"]["fps"]
        spd = ffps / bfps if bfps else 0.0
        print(
            f"| `{stem}` | {bfps:.2f} | {ffps:.2f} | {spd:.2f}x | "
            f"{b['latency_ms']['p50']:.1f} | {f['latency_ms']['p50']:.1f} | "
            f"{b['memory_mb']['peak']} | {f['memory_mb']['peak']} |"
        )
    print(f"\nSaved chart: {args.chart}")


if __name__ == "__main__":
    main()
