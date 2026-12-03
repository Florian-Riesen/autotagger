# Autotagger: notices

Autotagger tags music files with genre and mood information. It is a Windows
port of **essentia-autotagger** by cookiephone
(https://github.com/cookiephone/essentia-autotagger, commit `7b8226a`). The
port replaces Essentia/TensorFlow with ONNX Runtime and PyAV, and adds a
Windows GUI and a one-file exe.

## Copyright and licences

- **The source code in this repository** (`src/`, `tests/`, `tools/`,
  `packaging/`) is under the **MIT License**, see [LICENSE](LICENSE):
  - Copyright (c) 2026 oogie (the original essentia-autotagger code);
  - Copyright (c) 2026 the autotagger-wrapper contributors (the Windows
    port and its additions).
- **The program in `Autotagger.exe`** combines that code with third-party
  libraries, some of them under the GNU GPL (mutagen; x264 and x265 via
  FFmpeg/PyAV). **The program as a whole is therefore licensed under the GNU
  General Public License, version 3 or later** (GPL-3.0-or-later). Each
  bundled library also stays available under its own licence. The full
  list, with versions and licence files, is in
  [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
- **The machine-learning models** that `Autotagger.exe` also contains are a
  **separate work**, not part of the GPL-licensed program. They are data files
  that the program loads, shipped alongside it (an "aggregate" in the sense of
  section 5 of the GPL-3.0). They are © Music Technology Group, Universitat
  Pompeu Fabra (https://essentia.upf.edu/models.html), licensed under
  **CC BY-NC-SA 4.0**, and that licence applies to them alone.
  - Its NonCommercial term means that the exe, because it contains the
    models, may **not be used or passed on for commercial purposes**.
  - This limit comes from the models' licence. It does not restrict your
    rights under the GPL in the program itself: for example, you may use the
    program's code with other models under the GPL's terms.

## No warranty

This program is distributed in the hope that it will be useful, but
**WITHOUT ANY WARRANTY**; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
Public License for more details. Autotagger writes to your audio files' tags:
try it on a copy first and keep backups.

## Source code (GPL "Corresponding Source")

If you received `Autotagger.exe`, you are entitled to its complete
corresponding source code, at no charge:

- **This program** (including the build recipe `packaging/autotagger.spec`
  and the exact dependency versions): see the source address shown in the
  program under **About**, and in the `SOURCE.txt` file next to the exe.
- **Third-party components**, in the versions listed in
  THIRD-PARTY-NOTICES.md:
  - mutagen 1.48.1: https://pypi.org/project/mutagen/1.48.1/#files (sdist)
  - PyAV 19.0.2 and the FFmpeg 9.0.2 / x264 / x265 / other native
    libraries in its Windows wheels: https://pypi.org/project/av/19.0.2/#files
    (sdist), https://github.com/PyAV-Org/PyAV (wheel build scripts),
    https://ffmpeg.org/releases/, https://code.videolan.org/videolan/x264,
    https://bitbucket.org/multicoreware/x265_git
  - all other components: the project addresses in THIRD-PARTY-NOTICES.md.

## No affiliation

Autotagger is an independent project. It is not affiliated with or endorsed
by the Music Technology Group or Universitat Pompeu Fabra (the makers of
Essentia and of the models), or by the author of essentia-autotagger. The
name "Essentia" appears only to identify the software this project is based
on.

## Not included

Essentia (AGPL-3.0) is not included or linked. The audio feature extraction
is an independent reimplementation of the algorithm Essentia documents
(`TensorflowInputMusiCNN`), checked against Essentia's output.
