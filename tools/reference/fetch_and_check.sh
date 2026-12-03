#!/usr/bin/env bash
# Download the published ONNX models + label JSONs into models/, then convert and check.
set -euo pipefail
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # repo root, wherever it is checked out
UP="$HOME/.local/share/essentia-autotagger/models"
B=https://essentia.upf.edu/models
mkdir -p "$P/models"
cd "$P/models"
for url in \
  "$B/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx" \
  "$B/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json" \
  "$B/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.onnx" \
  "$B/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json" \
  "$B/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json"; do
  f=$(basename "$url")
  [ -s "$f" ] || curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -o "$f.part" "$url" && mv -f "$f.part" "$f" 2>/dev/null || true
  [ -s "$f" ] || { echo "download failed: $f"; exit 1; }
done
ls -la "$P/models"
"$MM" run -n convert python "$P/tools/reference/convert_and_check.py" "$P/models" "$P/testdata/reference" "$UP" 2>&1 \
  | grep -v -E 'cuda|TF-TRT|oneDNN|cpu_feature|rebuild TensorFlow|tensorrt' || true
