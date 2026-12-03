"""A small tkinter window: pick files or folders, set options, run, watch the log.

Started by the ``autotagger-gui`` entry point, by ``autotagger`` without
arguments, and (later) by double-clicking the exe. Paths given on the command
line (e.g. a folder dropped onto the exe) are pre-filled.

The analysis runs in a background thread via :func:`pipeline.run` with
:class:`pipeline.RunHooks` for progress and cancel; log records and progress
are passed to the Tk thread through a queue.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import SOURCE_URL, __version__, paths, pipeline
from .config import Config, load_config
from .discovery import AUDIO_EXTENSIONS
from .models import missing_models

log = logging.getLogger("essentia_autotagger.gui")

# Config fields the window shows and remembers between runs.
GUI_FIELDS = (
    "recursive",
    "dry_run",
    "overwrite_existing",
    "join_values",
    "enable_genres",
    "top_n_genres",
    "genre_threshold",
    "max_genres",
    "leaf_only",
    "exclude_genres",
    "enable_moods",
    "mood_threshold",
    "max_moods",
    "exclude_moods",
)


def settings_path() -> Path:
    return paths.config_dir() / "gui_settings.json"


def default_config() -> Config:
    """Defaults for the window: config.toml (if any) over built-ins, but start in preview mode."""
    cfg = load_config(None)
    cfg.dry_run = True
    return cfg


def load_settings(cfg: Config, path: Path) -> Config:
    """Overlay remembered window settings onto ``cfg``; unknown or bad values are ignored."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    if not isinstance(data, dict):
        return cfg
    for key in GUI_FIELDS:
        if key not in data:
            continue
        value, current = data[key], getattr(cfg, key)
        if isinstance(current, bool):
            ok = isinstance(value, bool)
        elif isinstance(current, (int, float)):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
            value = type(current)(value) if ok else value
        elif isinstance(current, list):
            ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        else:
            ok = False
        if ok:
            setattr(cfg, key, value)
    return cfg


def save_settings(cfg: Config, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: getattr(cfg, k) for k in GUI_FIELDS}, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("Could not save settings: %s", exc)


def _split_list(text: str) -> list[str]:
    return [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]


class _QueueHandler(logging.Handler):
    def __init__(self, q: queue.Queue) -> None:
        super().__init__(logging.INFO)
        self.q = q
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.q.put(("log", record.levelno, self.format(record)))


class App:
    POLL_MS = 100

    def __init__(self, root: tk.Tk, *, initial_paths: list[str] | None = None, settings_file: Path | None = None):
        self.root = root
        self.settings_file = settings_file or settings_path()
        self.queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.cancel = threading.Event()
        self.last_counters: pipeline.Counters | None = None
        self._close_requested = False

        root.title(f"Autotagger {__version__}")
        root.minsize(760, 640)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._make_vars()
        self._build()
        self._load_into_widgets(load_settings(default_config(), self.settings_file))
        for p in initial_paths or []:
            self._add_target(Path(p))

        self._handler = _QueueHandler(self.queue)
        logger = logging.getLogger("essentia_autotagger")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(self._handler)
        root.after(self.POLL_MS, self._poll)

    # --- widgets ------------------------------------------------------------------

    def _make_vars(self) -> None:
        self.v = {
            "recursive": tk.BooleanVar(),
            "dry_run": tk.BooleanVar(),
            "overwrite_existing": tk.BooleanVar(),
            "join_values": tk.BooleanVar(),
            "enable_genres": tk.BooleanVar(),
            "top_n_genres": tk.StringVar(),
            "genre_threshold": tk.StringVar(),  # percent
            "max_genres": tk.StringVar(),
            "leaf_only": tk.BooleanVar(),
            "exclude_genres": tk.StringVar(),
            "enable_moods": tk.BooleanVar(),
            "mood_threshold": tk.StringVar(),  # percent
            "max_moods": tk.StringVar(),
            "exclude_moods": tk.StringVar(),
        }
        self.status = tk.StringVar(value="Add files or a folder, then press Start.")

    def _build(self) -> None:
        pad = {"padx": 6, "pady": 3}
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(4, weight=1)

        # Targets
        tf = ttk.LabelFrame(main, text="Files and folders", padding=6)
        tf.grid(row=0, column=0, sticky="nsew")
        tf.columnconfigure(0, weight=1)
        self.targets = tk.Listbox(tf, height=5, selectmode="extended", activestyle="none")
        self.targets.grid(row=0, column=0, rowspan=4, sticky="nsew")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.targets.yview)
        sb.grid(row=0, column=1, rowspan=4, sticky="ns")
        self.targets.configure(yscrollcommand=sb.set)
        self.btn_files = ttk.Button(tf, text="Add files…", command=self._pick_files)
        self.btn_folder = ttk.Button(tf, text="Add folder…", command=self._pick_folder)
        self.btn_remove = ttk.Button(tf, text="Remove", command=self._remove_selected)
        self.btn_clear = ttk.Button(tf, text="Clear", command=lambda: self.targets.delete(0, "end"))
        for i, b in enumerate((self.btn_files, self.btn_folder, self.btn_remove, self.btn_clear)):
            b.grid(row=i, column=2, sticky="ew", padx=(6, 0), pady=1)
        self.chk_recursive = ttk.Checkbutton(tf, text="Include subfolders", variable=self.v["recursive"])
        self.chk_recursive.grid(row=4, column=0, sticky="w", pady=(4, 0))

        # Options
        of = ttk.LabelFrame(main, text="Options", padding=6)
        of.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Radiobutton(
            of, text="Preview only (show proposed tags, change nothing)", variable=self.v["dry_run"], value=True
        ).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(of, text="Write tags", variable=self.v["dry_run"], value=False).grid(
            row=0, column=1, sticky="w", padx=(20, 0)
        )
        ttk.Checkbutton(of, text="Overwrite existing genre/mood tags", variable=self.v["overwrite_existing"]).grid(
            row=1, column=0, columnspan=2, sticky="w"
        )
        ttk.Checkbutton(
            of,
            text='Join multiple values into one ("Rock; Indie Rock"); MP3 saved as ID3v2.3 instead of v2.4',
            variable=self.v["join_values"],
        ).grid(row=2, column=0, columnspan=2, sticky="w")

        # Genres / moods side by side
        gm = ttk.Frame(main)
        gm.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        gm.columnconfigure(0, weight=1)
        gm.columnconfigure(1, weight=1)

        gf = ttk.LabelFrame(gm, text="Genres", padding=6)
        gf.grid(row=0, column=0, sticky="nsew", padx=(0, 3))
        ttk.Checkbutton(gf, text="Write genres", variable=self.v["enable_genres"]).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        self._spin(gf, 1, "Top predictions considered", "top_n_genres", 1, 20, 1)
        self._spin(gf, 2, "Minimum confidence (%)", "genre_threshold", 1, 100, 1)
        self._spin(gf, 3, "Max values written (0 = no limit)", "max_genres", 0, 20, 1)
        ttk.Checkbutton(
            gf, text='Leaf genre only ("Psy-Trance", not "Electronic, Psy-Trance")', variable=self.v["leaf_only"]
        ).grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(gf, text="Never write (comma-separated)").grid(row=5, column=0, sticky="w", **pad)
        ttk.Entry(gf, textvariable=self.v["exclude_genres"], width=24).grid(row=5, column=1, sticky="ew", **pad)

        mf = ttk.LabelFrame(gm, text="Moods", padding=6)
        mf.grid(row=0, column=1, sticky="nsew", padx=(3, 0))
        ttk.Checkbutton(mf, text="Write moods", variable=self.v["enable_moods"]).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        self._spin(mf, 1, "Minimum confidence (%)", "mood_threshold", 0.1, 100, 0.1)
        self._spin(mf, 2, "Max values written (0 = no limit)", "max_moods", 0, 20, 1)
        ttk.Label(mf, text="Never write (comma-separated)").grid(row=3, column=0, sticky="w", **pad)
        ttk.Entry(mf, textvariable=self.v["exclude_moods"], width=24).grid(row=3, column=1, sticky="ew", **pad)

        # Run controls
        rf = ttk.Frame(main)
        rf.grid(row=3, column=0, sticky="ew", pady=(8, 4))
        rf.columnconfigure(3, weight=1)
        self.btn_start = ttk.Button(rf, text="Start", command=self._start)
        self.btn_cancel = ttk.Button(rf, text="Cancel", command=self._cancel, state="disabled")
        self.btn_defaults = ttk.Button(rf, text="Restore defaults", command=self._restore_defaults)
        self.btn_about = ttk.Button(rf, text="About", command=self.show_about)
        self.btn_start.grid(row=0, column=0)
        self.btn_cancel.grid(row=0, column=1, padx=(6, 0))
        self.btn_defaults.grid(row=0, column=2, padx=(6, 12))
        self.progress = ttk.Progressbar(rf, mode="determinate")
        self.progress.grid(row=0, column=3, sticky="ew")
        self.btn_about.grid(row=0, column=4, padx=(12, 0))
        ttk.Label(main, textvariable=self.status).grid(row=5, column=0, sticky="w")

        self.log_box = ScrolledText(main, height=14, state="disabled", wrap="none", font=("Consolas", 9))
        self.log_box.grid(row=4, column=0, sticky="nsew")
        self.log_box.tag_configure("warn", foreground="#a15c00")
        self.log_box.tag_configure("error", foreground="#b00020")

        self._inputs = [
            w
            for frame in (tf, of, gf, mf)
            for w in frame.winfo_children()
            if isinstance(w, (ttk.Button, ttk.Checkbutton, ttk.Radiobutton, ttk.Entry, ttk.Spinbox))
        ] + [self.btn_defaults]

    def _spin(self, parent, row: int, label: str, key: str, lo: float, hi: float, step: float) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=self.v[key], width=7).grid(
            row=row, column=1, sticky="w", padx=6, pady=3
        )

    # --- settings <-> widgets ---------------------------------------------------------

    def _load_into_widgets(self, cfg: Config) -> None:
        for key in GUI_FIELDS:
            value = getattr(cfg, key)
            if key in ("genre_threshold", "mood_threshold"):
                value = f"{value * 100:g}"
            elif isinstance(value, list):
                value = ", ".join(value)
            elif isinstance(value, int) and not isinstance(value, bool):
                value = str(value)
            self.v[key].set(value)

    def config_from_widgets(self) -> Config:
        """Build the run Config; raises ValueError with a readable message on bad input."""
        cfg = load_config(None)

        def number(key: str, kind, lo: float, hi: float, label: str):
            try:
                value = kind(self.v[key].get().strip().replace(",", "."))
            except ValueError:
                raise ValueError(f"{label}: not a number") from None
            if not lo <= value <= hi:
                raise ValueError(f"{label}: must be between {lo:g} and {hi:g}")
            return value

        for key in ("recursive", "dry_run", "overwrite_existing", "join_values", "enable_genres", "leaf_only"):
            setattr(cfg, key, bool(self.v[key].get()))
        cfg.enable_moods = bool(self.v["enable_moods"].get())
        cfg.top_n_genres = number("top_n_genres", int, 1, 400, "Genres: top predictions")
        cfg.genre_threshold = number("genre_threshold", float, 0, 100, "Genres: minimum confidence") / 100
        cfg.max_genres = number("max_genres", int, 0, 400, "Genres: max values")
        cfg.mood_threshold = number("mood_threshold", float, 0, 100, "Moods: minimum confidence") / 100
        cfg.max_moods = number("max_moods", int, 0, 56, "Moods: max values")
        cfg.exclude_genres = _split_list(self.v["exclude_genres"].get())
        cfg.exclude_moods = _split_list(self.v["exclude_moods"].get())
        cfg.report = None
        cfg.validate()
        return cfg

    def _restore_defaults(self) -> None:
        self._load_into_widgets(default_config())

    # --- about / licences (GPLv3 "Appropriate Legal Notices") ------------------------------

    def show_about(self) -> tk.Toplevel:
        win = tk.Toplevel(self.root)
        win.title("About Autotagger")
        win.resizable(False, False)
        win.transient(self.root)
        frame = ttk.Frame(win, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=f"Autotagger {__version__}", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(frame, text=about_text(), justify="left", wraplength=520).pack(anchor="w", pady=(8, 10))
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        lic = paths.licenses_dir()
        ttk.Button(
            buttons,
            text="Show licence files",
            command=lambda: _open(lic),
            state="normal" if lic else "disabled",
        ).pack(side="left")
        if SOURCE_URL:
            ttk.Button(buttons, text="Source code", command=lambda: _open(SOURCE_URL)).pack(side="left", padx=6)
        ttk.Button(buttons, text="Close", command=win.destroy).pack(side="right")
        return win

    # --- targets ----------------------------------------------------------------------

    def target_paths(self) -> list[Path]:
        return [Path(p) for p in self.targets.get(0, "end")]

    def _add_target(self, path: Path) -> None:
        path = path.expanduser().resolve()
        text = str(path)
        if path.exists() and text not in self.targets.get(0, "end"):
            self.targets.insert("end", text)

    def _pick_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(AUDIO_EXTENSIONS))
        chosen = filedialog.askopenfilenames(
            parent=self.root, title="Choose audio files", filetypes=[("Audio files", patterns), ("All files", "*.*")]
        )
        for name in chosen:
            self._add_target(Path(name))

    def _pick_folder(self) -> None:
        chosen = filedialog.askdirectory(parent=self.root, title="Choose a folder", mustexist=True)
        if chosen:
            self._add_target(Path(chosen))

    def _remove_selected(self) -> None:
        for index in reversed(self.targets.curselection()):
            self.targets.delete(index)

    # --- running ----------------------------------------------------------------------

    def _set_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        for widget in self._inputs:
            widget.configure(state=state)
        self.targets.configure(state=state)
        self.btn_start.configure(state=state)
        self.btn_cancel.configure(state="normal" if running else "disabled")

    def _append_log(self, text: str, level: int = logging.INFO) -> None:
        tag = "error" if level >= logging.ERROR else "warn" if level >= logging.WARNING else ""
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n", tag)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _start(self, *, confirm: bool = True) -> bool:
        """Validate and start a run. Returns True if a run was started."""
        targets = self.target_paths()
        if not targets:
            messagebox.showinfo("Nothing selected", "Add files or a folder first.", parent=self.root)
            return False
        try:
            cfg = self.config_from_widgets()
        except ValueError as exc:
            messagebox.showerror("Invalid setting", str(exc), parent=self.root)
            return False
        model_dir = paths.resolve_model_dir(cfg.model_dir)
        if missing_models(model_dir):
            messagebox.showerror("Models missing", f"The model files were not found in:\n{model_dir}", parent=self.root)
            return False

        files = pipeline.collect_files(targets, recursive=cfg.recursive)
        if not files:
            messagebox.showinfo("No audio files", "No supported audio files were found.", parent=self.root)
            return False
        if confirm and not cfg.dry_run:
            what = "replacing existing genre/mood tags" if cfg.overwrite_existing else "keeping existing tags"
            if not messagebox.askokcancel(
                "Write tags?",
                f"Write tags to {len(files)} file(s), {what}?\n\nThis modifies the files.",
                parent=self.root,
            ):
                return False

        save_settings(cfg, self.settings_file)
        self.cancel.clear()
        self.last_counters = None
        self.progress.configure(maximum=len(files), value=0)
        self.status.set(f"Working… 0 / {len(files)}")
        self._append_log(f"--- {'Preview' if cfg.dry_run else 'Writing tags'}: {len(files)} file(s) ---")
        self._set_running(True)
        hooks = pipeline.RunHooks(progress=lambda d, t: self.queue.put(("progress", d, t)), cancel=self.cancel)

        def work() -> None:
            try:
                counters = pipeline.run(targets, cfg, model_dir=model_dir, hooks=hooks)
            except Exception as exc:  # report, never crash the window
                logging.getLogger("essentia_autotagger").exception("Run failed: %s", exc)
                counters = None
            self.queue.put(("done", counters))

        self.worker = threading.Thread(target=work, name="autotagger-run", daemon=True)
        self.worker.start()
        return True

    def _cancel(self) -> None:
        self.cancel.set()
        self.btn_cancel.configure(state="disabled")
        self.status.set("Cancelling after the current file(s)…")

    def _poll(self) -> None:
        try:
            while True:
                item = self.queue.get_nowait()
                if item[0] == "log":
                    self._append_log(item[2], item[1])
                elif item[0] == "progress":
                    _, done, total = item
                    self.progress.configure(maximum=total, value=done)
                    self.status.set(f"Working… {done} / {total}")
                elif item[0] == "done":
                    self._finish(item[1])
        except queue.Empty:
            pass
        if self._close_requested and self.worker is None:
            self.root.destroy()
            return
        self.root.after(self.POLL_MS, self._poll)

    def _finish(self, counters: pipeline.Counters | None) -> None:
        self.worker = None
        self.last_counters = counters
        self._set_running(False)
        if counters is None:
            self.status.set("Failed - see the log.")
        else:
            verb = "Cancelled" if counters.cancelled else "Done"
            self.status.set(
                f"{verb}: {counters.processed} analysed, {counters.written} written, "
                f"{counters.skipped} skipped, {counters.errors} error(s)."
            )

    def _on_close(self) -> None:
        if self.worker is not None:
            if not messagebox.askokcancel("Quit?", "A run is in progress. Cancel it and quit?", parent=self.root):
                return
            self._cancel()
            self._close_requested = True
            return
        self.root.destroy()

    def close(self) -> None:
        logging.getLogger("essentia_autotagger").removeHandler(self._handler)


def about_text() -> str:
    source = SOURCE_URL or "not published (this build is for personal use only and must not be passed on)"
    paragraphs = [
        "Tags music files with genre and mood information. A Windows port of essentia-autotagger by cookiephone (MIT).",
        "Copyright (c) 2026 oogie; (c) 2026 the autotagger-wrapper contributors.\n"
        "The program is free software under the GNU General Public License, version 3 or later, "
        "because it includes GPL components (mutagen; x264/x265 via FFmpeg). Each bundled "
        "component keeps its own licence; see the licence files.",
        "It comes with ABSOLUTELY NO WARRANTY. It writes to your audio files: keep backups.",
        "The genre/mood models are a separate work shipped with the program: (c) Music Technology "
        "Group, Universitat Pompeu Fabra, licensed under CC BY-NC-SA 4.0. Their licence allows "
        "non-commercial use only, so this exe, which contains them, may not be used or passed on "
        "commercially. That limit comes from the models alone, not from the GPL.",
        "Not affiliated with or endorsed by the Music Technology Group / Universitat Pompeu Fabra "
        "or the author of essentia-autotagger.",
        f"Source code: {source}",
    ]
    return "\n\n".join(paragraphs)


def _open(target) -> None:
    """Open a folder or URL with the system default handler."""
    if target is None:
        return
    import os
    import webbrowser

    if isinstance(target, Path):
        os.startfile(target)  # noqa: S606 - Windows only, opens Explorer
    else:
        webbrowser.open(str(target))


def _enable_dpi_awareness() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    argv = list(sys.argv[1:] if argv is None else argv)
    _enable_dpi_awareness()
    root = tk.Tk()
    app = App(root, initial_paths=argv)
    try:
        root.mainloop()
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
