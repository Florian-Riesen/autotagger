"""Assemble the licences/notices folder that ships with Autotagger.exe.

Usage: python packaging/collect_licenses.py OUT_DIR
(The PyInstaller spec calls :func:`collect` itself.)

OUT_DIR receives:
  LICENSE, NOTICE.md, THIRD-PARTY-NOTICES.md, SOURCE.txt
  texts/        full licence texts (GPL-3.0, LGPL-*, GCC exception, CC BY-NC-SA 4.0)   [committed]
  components/   licence files of native libraries bundled by PyAV/samplerate           [committed]
  packages/     licence files of the installed Python packages + Python itself         [generated]
"""

from __future__ import annotations

import importlib.metadata as md
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "packaging" / "licenses"

# distribution name -> files inside it to copy (None = every licence-like file in its metadata)
PACKAGES: dict[str, list[str] | None] = {
    "mutagen": None,
    "onnxruntime": ["onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"],
    "numpy": None,
    "av": None,
    "samplerate": None,
    "platformdirs": None,
    "pyinstaller": None,
}
_LICENCE_WORDS = ("LICEN", "COPYING", "NOTICE", "PATENT")


def _package_files(dist_name: str, wanted: list[str] | None) -> list[tuple[Path, str]]:
    dist = md.distribution(dist_name)
    out: list[tuple[Path, str]] = []
    for f in dist.files or []:
        posix = f.as_posix()
        if wanted is not None:
            if posix not in wanted:
                continue
        elif not any(w in f.name.upper() for w in _LICENCE_WORDS) or "/licenses/" not in f"/{posix}":
            continue
        src = Path(dist.locate_file(f))
        if not src.is_file():
            continue
        # Flatten "numpy-2.5.5.dist-info/licenses/numpy/fft/pocketfft/LICENSE.md" -> readable unique names.
        rel = posix.split("/licenses/", 1)[1] if "/licenses/" in posix else f.name
        name = rel.replace("/", "_")
        if not name.upper().startswith(dist_name.upper()):
            name = f"{dist_name}-{name}"
        if "." not in name.rsplit("_", 1)[-1]:
            name += ".txt"
        out.append((src, name))
    if not out:
        raise RuntimeError(f"no licence files found for {dist_name}")
    return out


def source_text() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from essentia_autotagger import SOURCE_URL, __version__

    lines = [f"Autotagger {__version__}", ""]
    if SOURCE_URL:
        lines += [
            "Complete corresponding source code of this program (GPL-3.0-or-later):",
            f"  {SOURCE_URL}",
        ]
    else:
        lines += [
            "SOURCE ADDRESS NOT SET.",
            "This build is for personal use only and must not be given to anyone else",
            "until SOURCE_URL in src/essentia_autotagger/__init__.py points to its source.",
        ]
    lines += ["", "Third-party sources: see NOTICE.md and THIRD-PARTY-NOTICES.md.", ""]
    return "\n".join(lines)


def collect(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "packages").mkdir(parents=True)
    for name in ("LICENSE", "NOTICE.md", "THIRD-PARTY-NOTICES.md"):
        shutil.copy2(ROOT / name, out_dir / name)
    shutil.copytree(STATIC / "texts", out_dir / "texts")
    shutil.copytree(STATIC / "components", out_dir / "components")

    python_licence = Path(sys.base_prefix) / "LICENSE.txt"
    if not python_licence.is_file():
        raise RuntimeError(f"Python licence not found at {python_licence}")
    shutil.copy2(python_licence, out_dir / "packages" / "python-LICENSE.txt")
    for dist_name, wanted in PACKAGES.items():
        for src, name in _package_files(dist_name, wanted):
            shutil.copy2(src, out_dir / "packages" / name)

    (out_dir / "SOURCE.txt").write_text(source_text(), encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    target = collect(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "licenses")
    for p in sorted(target.rglob("*")):
        if p.is_file():
            print(p.relative_to(target))
