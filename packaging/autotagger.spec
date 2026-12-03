# PyInstaller spec: one-file, windowed Autotagger.exe
# Build (from the repo root):  .venv\Scripts\python.exe -m PyInstaller packaging\autotagger.spec --noconfirm
# Output: dist\Autotagger.exe
# ruff: noqa

import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

ROOT = Path(SPECPATH).parent
MODELS = ROOT / "models"
MODEL_FILES = [
    "discogs-effnet-bsdynamic-1.onnx",
    "discogs-effnet-bsdynamic-1.json",
    "mtg_jamendo_moodtheme-discogs-effnet-1.onnx",
    "mtg_jamendo_moodtheme-discogs-effnet-1.json",
]
missing = [f for f in MODEL_FILES if not (MODELS / f).is_file()]
if missing:
    raise SystemExit(f"Missing model files in {MODELS}: {missing}")

# Licences and notices (GPL, third-party, models): embedded as licenses/ and copied next to the exe.
sys.path.insert(0, str(ROOT / "packaging"))
from collect_licenses import collect, source_text  # noqa: E402

LICENSES = collect(ROOT / "build" / "licenses")

datas = [(str(MODELS / f), "models") for f in MODEL_FILES]
datas += [(str(LICENSES), "licenses")]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=collect_dynamic_libs("av") + collect_dynamic_libs("onnxruntime"),
    datas=datas,
    hiddenimports=["samplerate"],
    excludes=["pytest", "PIL", "IPython", "matplotlib", "pandas", "scipy", "setuptools", "pip"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Autotagger",
    console=False,
    upx=False,
    runtime_tmpdir=None,
    version=None,
    icon=None,
)

# --- after the build: ship the notices next to the exe as well ------------------------------
DIST = Path(DISTPATH)
shutil.rmtree(DIST / "licenses", ignore_errors=True)
shutil.copytree(LICENSES, DIST / "licenses")
for name in ("NOTICE.md", "SOURCE.txt"):
    shutil.copy2(LICENSES / name, DIST / name)
if "SOURCE ADDRESS NOT SET" in source_text():
    print(
        "*** WARNING: SOURCE_URL is empty (src/essentia_autotagger/__init__.py). This exe contains GPL "
        "components and must NOT be given to anyone else until the source is published and SOURCE_URL is set. ***"
    )
