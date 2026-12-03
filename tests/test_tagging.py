"""Round-trip tests: write tags, reopen, assert discrete multi-values.

Core invariants:
  * multiple genres come back as *separate values*, never one joined string;
  * writing tags does not disturb unrelated fields (e.g. comments).
"""

from __future__ import annotations

import mutagen
import pytest
from mutagen.id3 import COMM

from essentia_autotagger import discovery
from essentia_autotagger.tagging import read_tags, write_tags

GENRES = ["Rock", "Alternative Rock"]
MOODS = ["Happy", "Energetic"]

ALL_EXTS = ["flac", "mp3", "ogg", "opus", "m4a", "wav", "wma", "wv"]
VORBIS = {"flac", "ogg", "opus"}
ID3 = {"mp3", "wav"}


def _read(path, *, genre: bool):
    """Read back the genre or mood values as a plain list of strings."""
    ext = path.suffix.lower().lstrip(".")
    audio = mutagen.File(path)
    if ext in VORBIS:
        return list(audio.get("genre" if genre else "mood", []))
    if ext in ID3:
        frames = audio.tags.getall("TCON" if genre else "TMOO")
        return list(frames[0].text) if frames else []
    if ext == "m4a":
        if genre:
            return list(audio.get("\xa9gen", []))
        return [bytes(v).decode("utf-8") for v in audio.get("----:com.apple.iTunes:MOOD", [])]
    if ext == "wma":
        key = "WM/Genre" if genre else "WM/Mood"
        return [str(v) for v in audio.get(key, [])]
    if ext == "wv":
        key = "Genre" if genre else "Mood"
        return list(audio.tags[key]) if audio.tags and key in audio.tags else []
    raise AssertionError(ext)


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_genre_written_as_discrete_values(audio_file):
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    assert _read(audio_file, genre=True) == GENRES


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_mood_written_as_discrete_values(audio_file):
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    assert _read(audio_file, genre=False) == MOODS


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_not_joined_into_single_string(audio_file):
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    values = _read(audio_file, genre=True)
    assert len(values) == 2
    assert "; " not in values[0] and " - " not in values[0]


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_overwrite_policy(audio_file):
    write_tags(audio_file, genres=["Jazz"], moods=["Calm"], overwrite=True)
    # Without overwrite, existing genre is kept.
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=False)
    assert _read(audio_file, genre=True) == ["Jazz"]
    # With overwrite, it is replaced.
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    assert _read(audio_file, genre=True) == GENRES


@pytest.mark.parametrize("audio_file", ["mp3"], indirect=True)
def test_mp3_saved_as_id3v24(audio_file):
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    audio = mutagen.File(audio_file)
    assert audio.tags.version[:2] == (2, 4)


@pytest.mark.parametrize("audio_file", ["flac", "mp3", "m4a"], indirect=True)
def test_comment_field_preserved(audio_file):
    """Writing genre/mood must leave an existing comment untouched."""
    ext = audio_file.suffix.lower().lstrip(".")
    sentinel = "do not touch"

    audio = mutagen.File(audio_file)
    if ext == "flac":
        audio["comment"] = [sentinel]
    elif ext == "mp3":
        if audio.tags is None:
            audio.add_tags()
        audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=[sentinel]))
    elif ext == "m4a":
        audio["\xa9cmt"] = [sentinel]
    audio.save()

    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)

    audio = mutagen.File(audio_file)
    if ext == "flac":
        assert audio["comment"] == [sentinel]
    elif ext == "mp3":
        assert any(sentinel in c.text[0] for c in audio.tags.getall("COMM"))
    elif ext == "m4a":
        assert audio["\xa9cmt"] == [sentinel]


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_has_existing_tags_detects_written(audio_file):
    assert not discovery.has_existing_tags(audio_file, enable_genres=True, enable_moods=True)
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    assert discovery.has_existing_tags(audio_file, enable_genres=True, enable_moods=True)


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_read_tags_empty_then_roundtrip(audio_file):
    assert read_tags(audio_file) == ([], [])
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True)
    assert read_tags(audio_file) == (GENRES, MOODS)


# --- joined mode (join_separator): one "; "-joined value per field ------------------


@pytest.mark.parametrize("audio_file", ALL_EXTS, indirect=True)
def test_joined_mode_writes_single_values(audio_file):
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True, join_separator="; ")
    assert _read(audio_file, genre=True) == ["Rock; Alternative Rock"]
    assert _read(audio_file, genre=False) == ["Happy; Energetic"]
    assert read_tags(audio_file) == (["Rock; Alternative Rock"], ["Happy; Energetic"])


@pytest.mark.parametrize("audio_file", ["mp3", "wav"], indirect=True)
def test_joined_mode_saves_id3v23_and_keeps_tmoo(audio_file):
    from mutagen.id3 import ID3 as ID3Tags

    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True, join_separator="; ")
    tags = mutagen.File(audio_file).tags
    if audio_file.suffix == ".mp3":
        assert ID3Tags(audio_file).version == (2, 3, 0)
    # TMOO is officially v2.4-only; mutagen must still keep it in a v2.3 tag.
    assert tags.getall("TMOO")[0].text == ["Happy; Energetic"]


@pytest.mark.parametrize("audio_file", ["mp3"], indirect=True)
def test_joined_mode_preserves_other_frames(audio_file):
    from mutagen.id3 import TIT2, TPE1

    audio = mutagen.File(audio_file)
    if audio.tags is None:
        audio.add_tags()
    audio.tags.add(TIT2(encoding=3, text=["Title"]))
    audio.tags.add(TPE1(encoding=3, text=["Artist"]))
    audio.save()
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=True, join_separator="; ")
    tags = mutagen.File(audio_file).tags
    assert tags["TIT2"].text == ["Title"] and tags["TPE1"].text == ["Artist"]


@pytest.mark.parametrize("audio_file", ["mp3"], indirect=True)
def test_joined_mode_overwrite_policy(audio_file):
    write_tags(audio_file, genres=["Jazz"], moods=["Calm"], overwrite=True)
    write_tags(audio_file, genres=GENRES, moods=MOODS, overwrite=False, join_separator="; ")
    assert _read(audio_file, genre=True) == ["Jazz"]
