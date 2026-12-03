"""Write genre/mood as discrete, multi-value, player-compatible tags.

Design goals:

* **Discrete multi-values, not a joined blob.** Each genre/mood is written as a
  separate value (repeated Vorbis comments, null-separated ID3v2.4 frames, MP4
  value lists, ...) so Picard and Navidrome treat them as individual,
  browsable tags.
* **Non-destructive.** Only the genre and mood fields are touched; comments and
  other tags are left untouched.
* **One overwrite policy** applied to both genre and mood across every format.
* **Optional joined mode** (``join_separator``, e.g. ``"; "``): each field is
  written as ONE value joined with the separator, in every format, and ID3 is
  saved as v2.3. Some players (e.g. Mixxx) display separate values joined with
  plain spaces, which makes them hard to read and search; one "; "-joined
  value displays as written. ID3v2.3 keeps files in the version most of the
  user's library already uses. (TMOO is officially v2.4-only, but mutagen
  keeps it in a v2.3 tag and TagLib-based readers read it.)

Field mapping follows the MusicBrainz Picard tag map:

    Format            Genre        Mood
    FLAC/OGG/Opus     GENRE        MOOD
    MP3/AIFF/WAV/DSF  TCON         TMOO        (ID3v2.4; v2.3 in joined mode)
    M4A/MP4/AAC       ©gen         ----:com.apple.iTunes:MOOD
    WMA/ASF           WM/Genre     WM/Mood
    WavPack/APE/MPC   Genre        Mood
"""

from __future__ import annotations

import logging
from pathlib import Path

import mutagen
from mutagen.asf import ASF, ASFUnicodeAttribute
from mutagen.flac import FLAC
from mutagen.id3 import TCON, TMOO
from mutagen.mp4 import MP4, AtomDataType, MP4FreeForm
from mutagen.oggopus import OggOpus
from mutagen.oggvorbis import OggVorbis

log = logging.getLogger("essentia_autotagger.tagging")


class UnsupportedFormatError(ValueError):
    pass


def _apply_field(present: bool, values: list[str], overwrite: bool, field: str, setter) -> bool:
    """Decide whether to write one field, log a skip if appropriate, and apply.

    ``present`` is evaluated by the caller *before* any mutation, so writing one
    field never makes a later check think the field already existed.
    Returns True when the field was written.
    """
    if not values:
        return False
    if present and not overwrite:
        log.debug("   skip %s (already set; use --overwrite to replace)", field)
        return False
    setter()
    return True


def write_tags(
    path: Path,
    *,
    genres: list[str],
    moods: list[str],
    overwrite: bool = False,
    join_separator: str | None = None,
) -> list[str]:
    """Write genre/mood tags to ``path``. Returns the list of fields written.

    With ``join_separator`` (e.g. ``"; "``) each field is written as a single
    joined value, and ID3 tags are saved as v2.3 instead of v2.4.
    """
    ext = path.suffix.lower()
    if join_separator:
        genres = [join_separator.join(genres)] if genres else []
        moods = [join_separator.join(moods)] if moods else []

    if ext == ".flac":
        return _write_vorbis(FLAC(path), genres, moods, overwrite)
    if ext in (".ogg", ".oga"):
        return _write_vorbis(OggVorbis(path), genres, moods, overwrite)
    if ext == ".opus":
        return _write_vorbis(OggOpus(path), genres, moods, overwrite)
    if ext in (".mp3", ".aiff", ".aif", ".wav", ".dsf"):
        return _write_id3(path, genres, moods, overwrite, v23=bool(join_separator))
    if ext in (".m4a", ".m4b", ".mp4", ".aac"):
        return _write_mp4(MP4(path), genres, moods, overwrite)
    if ext == ".wma":
        return _write_asf(ASF(path), genres, moods, overwrite)
    if ext in (".wv", ".ape", ".mpc", ".mp+"):
        return _write_apev2(path, genres, moods, overwrite)

    raise UnsupportedFormatError(ext)


def read_tags(path: Path) -> tuple[list[str], list[str]]:
    """Return the file's current ``(genres, moods)`` tag values.

    Same per-format field mapping as the writers; missing fields yield ``[]``.
    Used by the dry-run diff to show existing -> proposed.
    """
    ext = path.suffix.lower()
    audio = mutagen.File(path)
    if audio is None or audio.tags is None:
        return [], []
    tags = audio.tags

    if ext in (".flac", ".ogg", ".oga", ".opus"):
        return list(tags.get("genre", [])), list(tags.get("mood", []))

    if ext in (".mp3", ".aiff", ".aif", ".wav", ".dsf"):
        genres = list(tags.getall("TCON")[0].text) if tags.getall("TCON") else []
        moods = list(tags.getall("TMOO")[0].text) if tags.getall("TMOO") else []
        return genres, moods

    if ext in (".m4a", ".m4b", ".mp4", ".aac"):
        genres = list(tags.get("\xa9gen", []))
        moods = [bytes(v).decode("utf-8", "replace") for v in tags.get("----:com.apple.iTunes:MOOD", [])]
        return genres, moods

    if ext == ".wma":
        return [str(v) for v in tags.get("WM/Genre", [])], [str(v) for v in tags.get("WM/Mood", [])]

    if ext in (".wv", ".ape", ".mpc", ".mp+"):
        genres = list(tags["Genre"]) if "Genre" in tags else []
        moods = list(tags["Mood"]) if "Mood" in tags else []
        return genres, moods

    return [], []


def _write_vorbis(audio, genres, moods, overwrite) -> list[str]:
    written: list[str] = []

    def set_genre() -> None:
        audio["genre"] = genres  # list -> repeated GENRE comments

    def set_mood() -> None:
        audio["mood"] = moods

    if _apply_field("genre" in audio, genres, overwrite, "GENRE", set_genre):
        written.append("GENRE")
    if _apply_field("mood" in audio, moods, overwrite, "MOOD", set_mood):
        written.append("MOOD")

    if written:
        audio.save()
    return written


def _write_id3(path, genres, moods, overwrite, v23: bool = False) -> list[str]:
    audio = mutagen.File(path)
    if audio is None:
        raise UnsupportedFormatError(path.suffix)
    if audio.tags is None:
        audio.add_tags()
    tags = audio.tags

    def set_genre() -> None:
        tags.delall("TCON")
        tags.add(TCON(encoding=3, text=genres))  # multi-value -> null-separated in v2.4

    def set_mood() -> None:
        tags.delall("TMOO")
        tags.add(TMOO(encoding=3, text=moods))

    written: list[str] = []
    if _apply_field(bool(tags.getall("TCON")), genres, overwrite, "TCON", set_genre):
        written.append("TCON")
    if _apply_field(bool(tags.getall("TMOO")), moods, overwrite, "TMOO", set_mood):
        written.append("TMOO")

    if written:
        # mutagen's ID3.save defaults to v2.4, so multiple values are stored
        # natively (null-separated). In joined mode (single values) save v2.3.
        # Some container types' .save() may not accept v2_version; fall back.
        if v23:
            try:
                audio.save(v2_version=3)
            except TypeError:
                log.debug("   %s: cannot save ID3v2.3, saving v2.4", path.name)
                audio.save()
        else:
            audio.save()
    return written


def _mp4_freeform(values: list[str]) -> list[MP4FreeForm]:
    return [MP4FreeForm(v.encode("utf-8"), dataformat=AtomDataType.UTF8) for v in values]


def _write_mp4(audio, genres, moods, overwrite) -> list[str]:
    if audio.tags is None:
        audio.add_tags()

    mood_key = "----:com.apple.iTunes:MOOD"

    def set_genre() -> None:
        audio["\xa9gen"] = genres

    def set_mood() -> None:
        audio[mood_key] = _mp4_freeform(moods)

    written: list[str] = []
    if _apply_field("\xa9gen" in audio, genres, overwrite, "genre", set_genre):
        written.append("\xa9gen")
    if _apply_field(mood_key in audio, moods, overwrite, "MOOD", set_mood):
        written.append("MOOD")

    if written:
        audio.save()
    return written


def _write_asf(audio, genres, moods, overwrite) -> list[str]:
    def set_genre() -> None:
        audio["WM/Genre"] = [ASFUnicodeAttribute(g) for g in genres]

    def set_mood() -> None:
        audio["WM/Mood"] = [ASFUnicodeAttribute(m) for m in moods]

    written: list[str] = []
    if _apply_field("WM/Genre" in audio, genres, overwrite, "WM/Genre", set_genre):
        written.append("WM/Genre")
    if _apply_field("WM/Mood" in audio, moods, overwrite, "WM/Mood", set_mood):
        written.append("WM/Mood")

    if written:
        audio.save()
    return written


def _write_apev2(path, genres, moods, overwrite) -> list[str]:
    audio = mutagen.File(path)
    if audio is None:
        raise UnsupportedFormatError(path.suffix)
    if audio.tags is None:
        audio.add_tags()
    tags = audio.tags

    def set_genre() -> None:
        tags["Genre"] = genres  # APEv2 stores this as a multi-value text item

    def set_mood() -> None:
        tags["Mood"] = moods

    written: list[str] = []
    if _apply_field("Genre" in tags, genres, overwrite, "Genre", set_genre):
        written.append("Genre")
    if _apply_field("Mood" in tags, moods, overwrite, "Mood", set_mood):
        written.append("Mood")

    if written:
        audio.save()
    return written
