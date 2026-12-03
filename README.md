# Autotagger

Autotagger listens to your music files and writes **genre** and **mood**
tags into them. It is a portable Windows program: a single
`Autotagger.exe` with nothing to install and no internet connection
needed. The models are built in.

It is a Windows port of
[essentia-autotagger](https://github.com/cookiephone/essentia-autotagger) by
cookiephone. It uses the same models and writes the same tags; Essentia and
TensorFlow, which only run on Linux, were replaced with ONNX Runtime and
FFmpeg (via PyAV).

> **Autotagger writes to your files.** Try it on a copy first, and keep a
> backup of your library.

## Quick start

1. Run `Autotagger.exe` (or drag files or a folder onto it).
2. Click **Add files…** or **Add folder…**.
3. Leave **Preview only** selected and click **Start**. The log shows the
   tags it would write for each file; nothing is changed.
4. When you like the result, choose **Write tags** and click **Start**
   again.

The window remembers your settings between runs. **Restore defaults** resets
them.

## What it writes

**Genres** come from the 400 Discogs styles, e.g. `Electronic---Drum n Bass`.
By default the parent and the style are written as two values (`Electronic`,
`Drum n Bass`); tick **Leaf genre only** to write just the style.

**Moods** come from the 56 MTG-Jamendo mood/theme labels (e.g. `energetic`,
`dark`, `melodic`). Moods and genres are predicted independently; turning
moods off does not change the genres.

| Format | Genre field | Mood field |
|---|---|---|
| MP3, AIFF, WAV, DSF | `TCON` | `TMOO` |
| FLAC, Ogg Vorbis, Opus | `GENRE` | `MOOD` |
| M4A, MP4, AAC | `©gen` | `----:com.apple.iTunes:MOOD` |
| WMA | `WM/Genre` | `WM/Mood` |
| WavPack, APE, Musepack | `Genre` | `Mood` |

Files shorter than about 2 seconds are skipped.

## Settings

| Setting in the window | What it does | Default |
|---|---|---|
| Include subfolders | Tag files in subfolders of a chosen folder too | on |
| Preview only / Write tags | Preview changes nothing | Preview |
| Overwrite existing genre/mood tags | Off: a file that already has a genre (or mood) keeps it | off |
| Join multiple values into one | On: one value per field, `"Electronic; Drum n Bass"`, and MP3s are saved as ID3v2.3. Off: separate values, MP3s saved as ID3v2.4 | off |
| Top predictions considered | How many of the best genre guesses to look at | 3 |
| Minimum confidence (%) — genres | Drop genres the model is less sure about | 15 |
| Max values written — genres | Cap after parent/style expansion (0 = no limit) | 5 |
| Leaf genre only | Write `Drum n Bass` instead of `Electronic`, `Drum n Bass` | off |
| Minimum confidence (%) — moods | Mood scores are much lower than genre scores | 0.5 |
| Max values written — moods | 0 = no limit | 3 |
| Never write | Comma-separated values to leave out, e.g. `Non-Music` | empty |

**Which "join" setting should I use?** Most modern players (Mixxx, foobar2000,
MusicBee, Mp3tag) read separate values fine; leave it off. Turn it on only for
older software that shows just the first of several values or does not read
ID3v2.4.

## Command line

The same exe works on the command line with `--cli`:

```
Autotagger.exe --cli --dry-run "D:\Music\New"
Autotagger.exe --cli --overwrite --leaf-only --max-genres 2 "D:\Music\New"
Autotagger.exe --cli --help
```

Useful options: `--dry-run`, `--overwrite`, `--no-recursive`,
`--join-values`, `--no-moods`, `--genre-threshold PCT`, `--max-genres N`,
`--report FILE` (writes every prediction with its confidence as JSON),
`--log-dir DIR`, `--workers N`. Run `--help` for the full list.

### Config file

Optional. A `config.toml` file sets the defaults for both the command line and
the window. The window's own remembered settings, and **Restore defaults**,
start from it. The first file found is used:

1. the file given with `--config FILE`;
2. `config.toml` next to `Autotagger.exe`;
3. `%LOCALAPPDATA%\essentia-autotagger\config.toml`;
4. `config.toml` in the current folder.

[config.example.toml](config.example.toml) lists every key with its default.
In the file, thresholds are fractions (`0.15` = 15 %). It also offers
`genre_map`, which renames or merges genre labels (e.g. `"Hip Hop" = "Hip-Hop"`)
and has no equivalent in the window but applies there too. Command-line
options override the file.

## Speed

The first 5 minutes of each track are analysed (`max_audio_duration`).
Files are processed in parallel, by default on half of the CPU cores.

## Building from source

Requirements: Windows, Python 3.12.

```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .[dev]
.venv\Scripts\python.exe -m essentia_autotagger.cli download-models --model-dir models
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m PyInstaller packaging\autotagger.spec --noconfirm
```

The exe is written to `dist\Autotagger.exe`, with its licence files next to
it. From a source checkout, `autotagger` (no arguments) opens the window and
`autotagger [options] PATH…` runs on the command line.

Layout:

- `src/essentia_autotagger/`: the program. `audio.py` (decoding and
  resampling), `features.py` (mel spectrogram), `inference.py` (ONNX
  models), `analysis.py`, `pipeline.py`, `tagging.py`, `cli.py`, `gui.py`.
- `tests/`: the test suite.
- `tools/reference/`: scripts that check the port against Essentia's own
  output (need WSL with Essentia; only for development).
- `packaging/`: the PyInstaller spec, the launcher and the licence collector.

The port matches Essentia closely: on the test tracks it writes the same tags
as the original, with confidences within 0.1 percentage points.

## Licence

- The source code is under the [MIT License](LICENSE).
- The program in `Autotagger.exe` bundles GPL components (mutagen;
  x264/x265 in FFmpeg), so **the program as a whole is under
  GPL-3.0-or-later**.
- The models it ships with are a separate work: © Music Technology Group,
  Universitat Pompeu Fabra, under **CC BY-NC-SA 4.0**. Because of them, the
  exe may only be used and passed on **non-commercially**.

See [NOTICE.md](NOTICE.md) and
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for details. In the program,
the same information is under **About**.

Autotagger is not affiliated with or endorsed by the Music Technology Group /
Universitat Pompeu Fabra or the author of essentia-autotagger.
