#!/usr/bin/env bash
# Run dump_reference.py and upstream's own CLI (dry run + JSON report) on testdata/tracks.
set -euo pipefail
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # repo root, wherever it is checked out
NOISE='dso_loader|cudart|cuda_|cuInit|cpu_feature|oneDNN|rebuild TensorFlow|kernel driver|MusicExtractorSVM'

"$MM" run -n essentia-autotagger python "$P/tools/reference/dump_reference.py" \
  "$P/testdata/tracks" "$P/testdata/reference" 2>&1 | grep -v -E "$NOISE" || true

# Upstream end-to-end result on a scratch copy (dry run never writes, but be safe).
rm -rf /tmp/at_tracks && cp -r "$P/testdata/tracks" /tmp/at_tracks
"$MM" run -n essentia-autotagger essentia-autotagger /tmp/at_tracks --dry-run \
  --report "$P/testdata/reference/upstream_report.json" 2>&1 | grep -v -E "$NOISE" || true
