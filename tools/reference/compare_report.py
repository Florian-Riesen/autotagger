"""Phase 3e: compare our ``--dry-run --report`` JSON with upstream's.

Usage (Windows venv):
    autotagger.exe --dry-run -q --report OURS.json testdata\\tracks
    python.exe tools\\reference\\compare_report.py OURS.json [testdata\\reference\\upstream_report.json]
Pass: identical written genres and moods for every track, and every shared raw
confidence within 0.01 (1 percentage point).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root

TOLERANCE = 0.01


def _by_name(records: list[dict]) -> dict[str, dict]:
    # Upstream ran in WSL (/tmp/...), we run on Windows: match on the file name.
    return {Path(r["path"].replace("\\", "/")).name: r for r in records}


def _conf(items: list[dict]) -> dict[str, float]:
    return {i["label"]: i["confidence"] for i in items}


def main() -> int:
    ours = _by_name(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    ref_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "testdata/reference/upstream_report.json"
    ref = _by_name(json.loads(ref_path.read_text(encoding="utf-8")))

    ok = True
    worst = 0.0
    missing = sorted(set(ref) ^ set(ours))
    if missing:
        print(f"tracks only in one report: {missing}")
        ok = False
    for name in sorted(set(ref) & set(ours)):
        o, r = ours[name], ref[name]
        same_g = o["written_genres"] == r["written_genres"]
        same_m = o["written_moods"] == r["written_moods"]
        diffs = []
        for key in ("genres", "moods"):
            oc, rc = _conf(o[key]), _conf(r[key])
            diffs += [abs(oc[k] - rc[k]) for k in oc.keys() & rc.keys()]
            only = sorted(oc.keys() ^ rc.keys())
            if only:
                # Labels near a threshold may cross it; show their confidences.
                detail = ", ".join(f"{k} (ours {oc.get(k, 0):.4f} / up {rc.get(k, 0):.4f})" for k in only)
                print(f"    {name}: raw {key} only in one report: {detail}")
        track_worst = max(diffs, default=0.0)
        worst = max(worst, track_worst)
        good = same_g and same_m and track_worst <= TOLERANCE
        ok &= good
        print(
            f"{'ok  ' if good else 'FAIL'} {name[:55]:55s} genres={'same' if same_g else 'DIFF'} "
            f"moods={'same' if same_m else 'DIFF'} max conf diff={track_worst * 100:.3f} pp"
        )
        if not (same_g and same_m):
            print(f"       ours: {o['written_genres']} | {o['written_moods']}")
            print(f"       up  : {r['written_genres']} | {r['written_moods']}")
    print(f"worst confidence diff {worst * 100:.3f} pp -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
