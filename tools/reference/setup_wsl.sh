#!/usr/bin/env bash
# One-off setup of the upstream (Linux-only) reference environment inside WSL.
# Installs micromamba to ~/bin (no sudo), clones upstream to ~/ref, creates the
# conda env from upstream's environment.yml plus tf2onnx/onnxruntime for model
# conversion and checks, and downloads the upstream models.
set -euo pipefail

MM="$HOME/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"

if [ ! -x "$MM" ]; then
  mkdir -p "$HOME/bin"
  curl -Ls -o /tmp/mm.tar.bz2 https://micro.mamba.pm/api/micromamba/linux-64/latest
  python3 - <<'PY'
import tarfile, os
with tarfile.open("/tmp/mm.tar.bz2") as t:
    m = t.getmember("bin/micromamba")
    m.name = "micromamba"
    t.extract(m, os.path.expanduser("~/bin"))
PY
  rm /tmp/mm.tar.bz2
  chmod +x "$MM"
fi
"$MM" --version

mkdir -p "$HOME/ref"
cd "$HOME/ref"
[ -d essentia-autotagger ] || git clone -q --depth 1 https://github.com/cookiephone/essentia-autotagger
cd essentia-autotagger

if ! "$MM" env list | grep -q essentia-autotagger; then
  "$MM" create -y -f environment.yml
fi

# Upstream env must keep numpy<2 (essentia is built against numpy 1.x).
"$MM" run -n essentia-autotagger pip uninstall -y -q tf2onnx onnx onnxruntime 2>/dev/null || true
"$MM" run -n essentia-autotagger pip install -q "numpy<2"

# Separate env for Phase 1 model conversion and ONNX checks (needs real TensorFlow).
if ! "$MM" env list | grep -q ' convert '; then
  "$MM" create -y -n convert -c conda-forge python=3.11 pip
fi
"$MM" run -n convert pip install -q "tensorflow-cpu==2.15.*" "tf2onnx==1.16.1" "onnx==1.16.2" "onnxruntime==1.18.1" "numpy<2"
"$MM" run -n convert python -c "import tensorflow as tf, tf2onnx, onnxruntime as ort; print('tf', tf.__version__, 'tf2onnx', tf2onnx.__version__, 'ort', ort.__version__)"

"$MM" run -n essentia-autotagger python -c "import essentia, essentia.standard as es; print('essentia', essentia.__version__); print('has EffnetDiscogs:', hasattr(es, 'TensorflowPredictEffnetDiscogs'))"
"$MM" run -n essentia-autotagger essentia-autotagger download-models
