"""Find audio files and detect whether they are already tagged.

The existing-tag check is deliberately cheap (a single mutagen open) so the
pipeline can skip files before paying for expensive ML analysis. Field names
here mirror the writers in :mod:`essentia_autotagger.tagging`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import mutagen

# All formats Essentia's MonoLoader can decode (via FFmpeg) and that we have a
# tag writer for. See essentia_autotagger.tagging for the per-format mapping.
AUDIO_EXTENSIONS = frozenset(
    {
        ".flac",
        ".mp3",
        ".ogg",
        ".oga",
        ".opus",
        ".m4a",
        ".m4b",
        ".mp4",
        ".aac",
        ".wma",
        ".aiff",
        ".aif",
        ".wav",
        ".wv",
        ".ape",
        ".mpc",
        ".mp+",
        ".dsf",
    }
)


def is_audio_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS


def iter_audio_files(root: Path, *, recursive: bool = True) -> Iterator[Path]:
    """Yield audio files under ``root`` (or ``root`` itself if it is a file).

    With ``recursive=False`` only the folder's own files are yielded, not those
    in its subfolders. An explicitly given file is always yielded.
    """
    if root.is_file():
        if is_audio_file(root):
            yield root
        return
    for path in sorted(root.rglob("*") if recursive else root.glob("*")):
        if is_audio_file(path):
            yield path


def _field_presence(path: Path) -> tuple[bool, bool]:
    """Return ``(has_genre, has_mood)`` for a file, by format family."""
    audio = mutagen.File(path)
    if audio is None:
        return (False, False)
    tags = audio.tags
    ext = path.suffix.lower()

    if ext in (".flac", ".ogg", ".oga", ".opus"):
        if not tags:
            return (False, False)
        return ("genre" in tags, "mood" in tags)  # Vorbis keys are case-insensitive

    if ext in (".mp3", ".aiff", ".aif", ".wav", ".dsf"):
        if not tags:
            return (False, False)
        return (bool(tags.getall("TCON")), bool(tags.getall("TMOO")))

    if ext in (".m4a", ".m4b", ".mp4", ".aac"):
        if not tags:
            return (False, False)
        return ("\xa9gen" in tags, "----:com.apple.iTunes:MOOD" in tags)

    if ext == ".wma":
        if not tags:
            return (False, False)
        return ("WM/Genre" in tags, "WM/Mood" in tags)

    if ext in (".wv", ".ape", ".mpc", ".mp+"):
        if not tags:
            return (False, False)
        return ("Genre" in tags, "Mood" in tags)

    return (False, False)


def has_existing_tags(path: Path, *, enable_genres: bool, enable_moods: bool) -> bool:
    """True when the file already has every tag we were asked to write.

    Lets the pipeline skip work cheaply. On any read error we return False so the
    file is still processed rather than silently skipped.
    """
    try:
        has_genre, has_mood = _field_presence(path)
    except Exception:
        return False

    if enable_genres and enable_moods:
        return has_genre and has_mood
    if enable_genres:
        return has_genre
    if enable_moods:
        return has_mood
    return False
