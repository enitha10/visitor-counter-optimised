"""Compare optimized events.jsonl against a golden baseline events.jsonl.

Usage:
    python tools/compare_outputs.py --baseline baseline_results/video_sample1_events.jsonl --candidate out/events.jsonl
"""
import argparse
import json
import sys
from pathlib import Path


def bbox_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def load_events(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare(baseline_events, candidate_events, time_tol_s=0.5):
    """Match events of the same type greedily by lowest |dt| (breaking ties with highest bbox IoU)."""
    pairs = []
    for ev_type in ("entry", "exit"):
        base_idx = [i for i, e in enumerate(baseline_events) if e["event"] == ev_type]
        cand_idx = [j for j, e in enumerate(candidate_events) if e["event"] == ev_type]
        cands = []
        for bi in base_idx:
            be = baseline_events[bi]
            for cj in cand_idx:
                ce = candidate_events[cj]
                dt = abs(float(be["video_time_s"]) - float(ce["video_time_s"]))
                if dt <= time_tol_s:
                    iou = bbox_iou(be["bbox"], ce["bbox"])
                    cands.append((dt, -iou, bi, cj))
        cands.sort()
        used_b, used_c = set(), set()
        for dt, neg_iou, bi, cj in cands:
            if bi in used_b or cj in used_c:
                continue
            used_b.add(bi)
            used_c.add(cj)
            pairs.append((bi, cj, dt, -neg_iou))

    matched_b = {p[0] for p in pairs}
    matched_c = {p[1] for p in pairs}
    lost = [baseline_events[i] for i in range(len(baseline_events)) if i not in matched_b]
    extra = [candidate_events[j] for j in range(len(candidate_events)) if j not in matched_c]

    n_base = len(baseline_events)
    n_cand = len(candidate_events)
    n_match = len(pairs)
    precision = n_match / n_cand if n_cand else (1.0 if n_base == 0 else 0.0)
    recall = n_match / n_base if n_base else (1.0 if n_cand == 0 else 0.0)

    id_pairs = {
        (baseline_events[bi]["face_id"], candidate_events[cj]["face_id"]) for bi, cj, _, _ in pairs
    }
    return {
        "baseline_events": n_base,
        "candidate_events": n_cand,
        "baseline_entries": sum(1 for e in baseline_events if e["event"] == "entry"),
        "candidate_entries": sum(1 for e in candidate_events if e["event"] == "entry"),
        "baseline_exits": sum(1 for e in baseline_events if e["event"] == "exit"),
        "candidate_exits": sum(1 for e in candidate_events if e["event"] == "exit"),
        "baseline_visitors": len({e["face_id"] for e in baseline_events}),
        "candidate_visitors": len({e["face_id"] for e in candidate_events}),
        "matched": n_match,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mean_abs_dt_s": round(sum(p[2] for p in pairs) / n_match, 4) if n_match else None,
        "max_abs_dt_s": round(max(p[2] for p in pairs), 4) if n_match else None,
        "mean_bbox_iou": round(sum(p[3] for p in pairs) / n_match, 4) if n_match else None,
        "id_mappings": sorted(id_pairs),
        "lost_events": lost,
        "extra_events": extra,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="golden baseline events.jsonl")
    ap.add_argument("--candidate", required=True, help="optimized candidate events.jsonl")
    ap.add_argument("--tol", type=float, default=0.5, help="timing tolerance in seconds (default 0.5)")
    ap.add_argument("--json", action="store_true", help="print full JSON report")
    args = ap.parse_args()

    res = compare(load_events(args.baseline), load_events(args.candidate), time_tol_s=args.tol)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Matched {res['matched']}/{res['baseline_events']} (cand={res['candidate_events']}) | "
            f"Visitors: {res['candidate_visitors']}/{res['baseline_visitors']} | "
            f"P={res['precision']:.3f} R={res['recall']:.3f} | "
            f"mean_dt={res['mean_abs_dt_s']}s max_dt={res['max_abs_dt_s']}s mean_IoU={res['mean_bbox_iou']}"
        )
        if res["lost_events"]:
            print("  LOST:", res["lost_events"])
        if res["extra_events"]:
            print("  EXTRA:", res["extra_events"])
    ok = res["matched"] == res["baseline_events"] == res["candidate_events"] and res["baseline_visitors"] == res["candidate_visitors"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
