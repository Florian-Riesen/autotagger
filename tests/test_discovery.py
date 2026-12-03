"""Tests for file discovery (no audio decoding involved)."""

from essentia_autotagger import discovery


def test_audio_extension_filtering(tmp_path):
    (tmp_path / "song.flac").write_bytes(b"")
    (tmp_path / "song.mp3").write_bytes(b"")
    (tmp_path / "cover.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    sub = tmp_path / "disc1"
    sub.mkdir()
    (sub / "track.opus").write_bytes(b"")

    found = {p.name for p in discovery.iter_audio_files(tmp_path)}
    assert found == {"song.flac", "song.mp3", "track.opus"}


def test_iter_single_file(tmp_path):
    audio = tmp_path / "x.wav"
    audio.write_bytes(b"")
    assert [p.name for p in discovery.iter_audio_files(audio)] == ["x.wav"]

    non_audio = tmp_path / "x.txt"
    non_audio.write_bytes(b"")
    assert list(discovery.iter_audio_files(non_audio)) == []
