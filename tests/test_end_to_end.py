"""Phase 3e acceptance: a dry run over the test tracks must reproduce upstream's report.

Needs the (gitignored) test tracks, upstream report and bundled models; skipped otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from essentia_autotagger import paths, pipeline
from essentia_autotagger.config import Config

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ROOT / "testdata" / "tracks"
UPSTREAM = ROOT / "testdata" / "reference" / "upstream_report.json"
MODEL_DIR = paths.bundled_model_dir()


@pytest.mark.skipif(
    MODEL_DIR is None or not TRACKS.is_dir() or not UPSTREAM.is_file(), reason="test tracks/models not present"
)
def test_dry_run_matches_upstream_report(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    counters = pipeline.run([TRACKS], Config(dry_run=True, report=str(report)), model_dir=MODEL_DIR)
    assert counters.errors == 0

    def by_name(records: list[dict]) -> dict[str, dict]:
        return {Path(r["path"].replace("\\", "/")).name: r for r in records}

    ours = by_name(json.loads(report.read_text(encoding="utf-8")))
    ref = by_name(json.loads(UPSTREAM.read_text(encoding="utf-8")))
    assert ours.keys() == ref.keys()
    for name, r in ref.items():
        o = ours[name]
        assert o["written_genres"] == r["written_genres"], name
        assert o["written_moods"] == r["written_moods"], name
        for key in ("genres", "moods"):
            oc = {i["label"]: i["confidence"] for i in o[key]}
            for item in r[key]:
                if item["label"] in oc:
                    assert oc[item["label"]] == pytest.approx(item["confidence"], abs=0.01), (name, item["label"])
