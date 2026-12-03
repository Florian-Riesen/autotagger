"""Entry script for the PyInstaller exe (windowed, no console).

* ``Autotagger.exe`` (double-click)        -> the window.
* ``Autotagger.exe <file/folder> ...``     -> the window, pre-filled (drag-and-drop onto the exe).
* ``Autotagger.exe --cli <args>``          -> the command-line interface (``autotagger --help``),
  printing to the calling console if there is one. Note that cmd/PowerShell do not wait for a
  windowed exe; use ``start /wait`` or ``Start-Process -Wait`` and ``--report``/``--log-dir``.
"""

import multiprocessing
import os
import sys


def _attach_console() -> None:
    """Give a windowed exe working stdout/stderr: the parent's console if any, else devnull."""
    if sys.platform == "win32":
        try:
            import ctypes

            if ctypes.windll.kernel32.AttachConsole(-1):  # ATTACH_PARENT_PROCESS
                sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")  # noqa: SIM115
                sys.stderr = sys.stdout
                return
        except Exception:
            pass
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = sys.stdout


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--cli":
        _attach_console()
        from essentia_autotagger.cli import main as cli_main

        return cli_main(argv[1:])

    if sys.stdout is None or sys.stderr is None:  # windowed: keep stray writes from failing
        devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        sys.stdout = sys.stdout or devnull
        sys.stderr = sys.stderr or devnull
    from essentia_autotagger.gui import main as gui_main

    return gui_main(argv)


if __name__ == "__main__":
    # Must run first: in the exe, spawned analysis workers re-launch this file.
    multiprocessing.freeze_support()
    raise SystemExit(main())
