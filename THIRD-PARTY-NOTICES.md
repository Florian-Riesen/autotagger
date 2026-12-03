# Third-party notices for Autotagger.exe

`Autotagger.exe` bundles the software and data listed below. Each component
stays under its own licence. The licence texts are in the `licenses/` folder.
That folder ships next to the exe, is embedded in it, and can be opened from
**About → Show licence files** in the program.

The versions listed are the ones bundled in the current build. The
`licenses/packages/` folder is generated at build time from the installed
packages, so it always matches the build.

## Combined licence of the exe

Some bundled components are licensed under the GNU GPL: mutagen
(GPL-2.0-or-later), and x264 and x265 (GPL-2.0-or-later). OpenSSL 3 is
under Apache-2.0, which is compatible only with GPL version 3. **The program
as a whole is therefore distributed under the GNU General Public License,
version 3 or later** (`licenses/texts/GPL-3.0.txt`). This does not change the
licences of the individual components, which remain usable under their own
terms. See [NOTICE.md](NOTICE.md) for how to get the corresponding source code.

The machine-learning models (see "Data" below) are not part of the
GPL-licensed program. They are a separate work shipped alongside it under
their own licence.

## Program code

| Component | Version | Licence | Licence file(s) |
|---|---|---|---|
| Autotagger (this program; a Windows port of essentia-autotagger) | see About | MIT (our code), GPL-3.0-or-later (the program as a whole) | `LICENSE`, `texts/GPL-3.0.txt` |
| essentia-autotagger by cookiephone (the original program), https://github.com/cookiephone/essentia-autotagger | commit 7b8226a | MIT | `LICENSE` |
| Python (CPython), https://www.python.org | 3.12.2 | PSF License 2.0 (and the licences of the parts Python includes: libffi, OpenSSL 3.0.13 (Apache-2.0), Tcl/Tk 8.6.13, bzip2, and others) | `packages/python-LICENSE.txt` |
| Tcl/Tk (tkinter's GUI toolkit) | 8.6.13 | Tcl/Tk licence (BSD-style) | in `packages/python-LICENSE.txt` |
| PyInstaller bootloader, https://pyinstaller.org | 6.22.3 | GPL-2.0-or-later with the PyInstaller bootloader exception (allows any licence for the bundled program) | `packages/pyinstaller-COPYING.txt` |
| Microsoft Visual C++ runtime (msvcp140, vcruntime140) | 14.x | Microsoft Visual C++ Redistributable licence (redistribution permitted) | none (system runtime) |

## Python packages

| Component | Version | Licence | Licence file(s) |
|---|---|---|---|
| mutagen (tag reading/writing), https://github.com/quodlibet/mutagen | 1.48.1 | **GPL-2.0-or-later** | `packages/mutagen-COPYING.txt` |
| ONNX Runtime, https://github.com/microsoft/onnxruntime | 1.32.0 | MIT (+ the bundled components in its third-party notices) | `packages/onnxruntime-LICENSE.txt`, `packages/onnxruntime-ThirdPartyNotices.txt` |
| NumPy, https://numpy.org | 2.5.5 | BSD-3-Clause, plus the bundled OpenBLAS/LAPACK (BSD-3-Clause) and the GCC runtime (GPL-3.0 with the GCC Runtime Library Exception) | `packages/numpy-LICENSE.txt` (and the files next to it), `texts/GCC-exception-3.1.txt` |
| PyAV, https://github.com/PyAV-Org/PyAV | 19.0.2 | BSD-3-Clause | `packages/av-LICENSE.txt` |
| python-samplerate, https://github.com/tuxu/python-samplerate | 0.2.4 | MIT | `packages/samplerate-LICENSE.rst` |
| platformdirs, https://github.com/tox-dev/platformdirs | see build | MIT | `packages/platformdirs-LICENSE.txt` |

## Native libraries bundled with PyAV (FFmpeg and its dependencies)

| Component | Version | Licence | Licence file(s) |
|---|---|---|---|
| FFmpeg (libavcodec, libavformat, libavutil, libswresample, libswscale, libavfilter, libavdevice), https://ffmpeg.org | 9.0.2 (libavcodec 63.1.102), built with `--enable-version3`; it reports "LGPL version 3 or later" | LGPL-3.0-or-later | `components/ffmpeg-LICENSE.md`, `texts/LGPL-3.0.txt`, `texts/GPL-3.0.txt` |
| x264 (H.264 encoder), https://code.videolan.org/videolan/x264 | API 165 | **GPL-2.0-or-later** | `components/x264-COPYING.txt` |
| x265 (HEVC encoder), https://bitbucket.org/multicoreware/x265_git | as bundled by PyAV | **GPL-2.0-or-later** | `components/x265-COPYING.txt` |
| LAME (MP3 encoder), https://lame.sourceforge.io | as bundled by PyAV | LGPL-2.0-or-later | `components/lame-COPYING.txt`, `texts/LGPL-2.0.txt` |
| libiconv, https://www.gnu.org/software/libiconv/ | as bundled by PyAV | LGPL-2.1-or-later | `texts/LGPL-2.1.txt` |
| dav1d (AV1 decoder), https://code.videolan.org/videolan/dav1d | as bundled by PyAV | BSD-2-Clause | `components/dav1d-COPYING.txt` |
| SVT-AV1, https://gitlab.com/AOMediaCodec/SVT-AV1 | as bundled by PyAV | BSD-3-Clause-Clear, with the AOM patent licence | `components/SVT-AV1-LICENSE.md`, `components/SVT-AV1-PATENTS.md` |
| libvpx, https://chromium.googlesource.com/webm/libvpx | as bundled by PyAV | BSD-3-Clause, with an additional patent grant | `components/libvpx-LICENSE.txt`, `components/libvpx-PATENTS.txt` |
| libwebp, https://chromium.googlesource.com/webm/libwebp | as bundled by PyAV | BSD-3-Clause, with an additional patent grant | `components/libwebp-COPYING.txt`, `components/libwebp-PATENTS.txt` |
| Opus, https://opus-codec.org | as bundled by PyAV | BSD-3-Clause | `components/opus-COPYING.txt` |
| VMAF, https://github.com/Netflix/vmaf | as bundled by PyAV | BSD-2-Clause-Patent | `components/vmaf-LICENSE.txt` |
| Intel VPL dispatcher (libvpl), https://github.com/intel/libvpl | as bundled by PyAV | MIT | `components/libvpl-LICENSE.txt` |
| zlib, https://zlib.net | 1.3.1 | zlib licence | `components/zlib-LICENSE.txt` |
| OpenSSL (libssl, libcrypto) | 3.0.13 | Apache-2.0 | in `packages/python-LICENSE.txt` |
| libffi | as bundled with Python | MIT | in `packages/python-LICENSE.txt` |
| MinGW-w64 runtime (libgcc_s_seh, libstdc++, libwinpthread) | as bundled by PyAV | GPL-3.0 with the GCC Runtime Library Exception (libgcc, libstdc++); MIT/ZPL (winpthreads) | `texts/GPL-3.0.txt`, `texts/GCC-exception-3.1.txt`, `components/winpthreads-COPYING.txt` |
| libsamplerate (inside python-samplerate), https://github.com/libsndfile/libsamplerate | as bundled | BSD-2-Clause | `components/libsamplerate-COPYING.txt` |

For components marked "as bundled", the exact version is the one in the
listed PyAV or python-samplerate release. Their build recipes are part of
those projects' published sources.

## Data: machine-learning models

| Component | Licence |
|---|---|
| Discogs-EffNet (`discogs-effnet-bsdynamic-1.onnx`, including the genre_discogs400 activations) and the MTG-Jamendo mood/theme classifier (`mtg_jamendo_moodtheme-discogs-effnet-1.onnx`), with their label metadata (`.json`). Made by the Music Technology Group, Universitat Pompeu Fabra, https://essentia.upf.edu/models.html | **CC BY-NC-SA 4.0**, **non-commercial use only** (`texts/CC-BY-NC-SA-4.0.txt`) |

The models are included unmodified. Attribution: "Essentia models © Music
Technology Group, Universitat Pompeu Fabra, licensed under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/)."

The models are a separate work: data files that the program loads, shipped
alongside it as an aggregate (GPL-3.0, section 5). Their licence applies only
to them. Because of its NonCommercial term, **Autotagger.exe, which contains
the models, may not be used or passed on for commercial purposes.** This
limit comes from the models alone and does not restrict anyone's GPL rights
in the program.

## Not included

Essentia itself (AGPL-3.0) is **not** included and not linked. The audio
feature extraction is an independent reimplementation of the algorithm that
Essentia documents, checked against Essentia's output. TensorFlow is not
included.
