"""Command-line interface.

Usage:
    essentia-autotagger [PATH ...] [options]      analyse & tag (automation-friendly)
    essentia-autotagger download-models [opts]    fetch the Essentia models
    essentia-autotagger                           open the window (no arguments)
    essentia-autotagger interactive               console prompts (upstream's no-argument mode)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__, paths
from .config import Config, apply_overrides, load_config
from .logging_setup import setup_logging
from .models import ModelsNotFoundError, download_models, missing_models
from .pipeline import run

log = logging.getLogger("essentia_autotagger.cli")


# --- argument parsing -----------------------------------------------------------


def _build_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="essentia-autotagger",
        description="Analyse audio with Essentia and write genre/mood tags.",
    )
    parser.add_argument("paths", nargs="*", help="File(s) or directory(ies) to process")

    parser.add_argument("--config", metavar="FILE", help="Path to a config TOML file")
    parser.add_argument("--model-dir", metavar="DIR", help="Directory containing the Essentia models")
    parser.add_argument("--log-dir", metavar="DIR", help="Write a detailed run log to this directory")
    parser.add_argument("--report", metavar="FILE", help="Write a JSON predictions sidecar to FILE")

    parser.add_argument("--dry-run", action="store_true", help="Analyse but do not modify files")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing genre/mood tags")
    parser.add_argument(
        "--no-recursive", action="store_true", help="Do not descend into subfolders of the given folder(s)"
    )
    parser.add_argument(
        "--join-values",
        action="store_true",
        help="Write each field as one '; '-joined value (MP3: ID3v2.3) instead of separate values (MP3: ID3v2.4)",
    )

    # Genre: --top-genres = predictions considered; --max-genres = values written.
    parser.add_argument("--no-genres", action="store_true", help="Disable genre tagging")
    parser.add_argument("--top-genres", type=int, metavar="N", help="How many top genre predictions to consider")
    parser.add_argument("--genre-threshold", type=float, metavar="PCT", help="Genre confidence floor (percent)")
    parser.add_argument("--max-genres", type=int, metavar="N", help="Cap on genre values written (0 = no cap)")
    parser.add_argument("--leaf-only", action="store_true", help="Write only the leaf genre, not its parent")

    # Mood: --max-moods = values written.
    parser.add_argument("--no-moods", action="store_true", help="Disable mood tagging")
    parser.add_argument("--mood-threshold", type=float, metavar="PCT", help="Mood confidence floor (percent)")
    parser.add_argument("--max-moods", type=int, metavar="N", help="Cap on mood values written (0 = no cap)")

    parser.add_argument("--max-duration", type=int, metavar="SECS", help="Seconds of audio to analyse (0 = all)")
    parser.add_argument("--workers", type=int, metavar="N", help="Parallel workers (0 = auto, 1 = sequential)")

    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose (debug) console output")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only warnings and errors")
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    config = load_config(args.config)
    overrides = {
        "dry_run": True if args.dry_run else None,
        "overwrite_existing": True if args.overwrite else None,
        "recursive": False if args.no_recursive else None,
        "join_values": True if args.join_values else None,
        "enable_genres": False if args.no_genres else None,
        "enable_moods": False if args.no_moods else None,
        "top_n_genres": args.top_genres,
        "genre_threshold": args.genre_threshold / 100.0 if args.genre_threshold is not None else None,
        "max_genres": args.max_genres,
        "leaf_only": True if args.leaf_only else None,
        "mood_threshold": args.mood_threshold / 100.0 if args.mood_threshold is not None else None,
        "max_moods": args.max_moods,
        "max_audio_duration": args.max_duration,
        "workers": args.workers,
        "model_dir": args.model_dir,
        "log_dir": args.log_dir,
        "report": args.report,
    }
    return apply_overrides(config, overrides)


# --- commands -------------------------------------------------------------------


def _cmd_run(argv: list[str]) -> int:
    parser = _build_run_parser()
    args = parser.parse_args(argv)
    config = _config_from_args(args)

    setup_logging(verbose=args.verbose, quiet=args.quiet, log_dir=config.log_dir)

    try:
        config.validate()
    except ValueError as exc:
        parser.error(str(exc))

    targets = args.paths or ([config.library_path] if config.library_path else [])
    if not targets:
        parser.error("No path given (and no library_path in config).")

    model_dir = paths.resolve_model_dir(config.model_dir)
    if missing_models(model_dir):
        log.error("Models not found in %s. Run 'essentia-autotagger download-models' first.", model_dir)
        return 1

    mode = "DRY RUN" if config.dry_run else "LIVE"
    log.info("essentia-autotagger [%s] - models: %s", mode, model_dir)

    try:
        counters = run([Path(t).expanduser() for t in targets], config, model_dir=model_dir)
    except KeyboardInterrupt:
        log.warning("Interrupted.")
        return 130
    except ModelsNotFoundError as exc:
        log.error("%s", exc)
        return 1

    return 1 if counters.errors and not counters.written else 0


def _cmd_download(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="essentia-autotagger download-models",
        description="Download the Essentia model files.",
    )
    parser.add_argument("--model-dir", metavar="DIR", help="Where to place the models")
    parser.add_argument("--from-dir", metavar="DIR", help="Copy from this local directory instead of downloading")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if files already exist")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(quiet=args.quiet)
    model_dir = paths.resolve_model_dir(args.model_dir)
    from_dir = Path(args.from_dir).expanduser() if args.from_dir else None

    log.info("Model directory: %s", model_dir)
    try:
        download_models(model_dir, force=args.force, from_dir=from_dir)
    except Exception as exc:
        log.error("Download failed: %s", exc)
        return 1
    log.info("All models present in %s", model_dir)
    return 0


def _interactive() -> int:
    setup_logging()
    print("essentia-autotagger - interactive mode (Ctrl-C to quit)\n")
    config = load_config(None)

    raw = input("Path to a file or folder to tag: ").strip().strip("'\"")
    if not raw:
        print("No path given.")
        return 1
    target = Path(raw).expanduser()
    if not target.exists():
        print(f"Path does not exist: {target}")
        return 1

    answer = input("Dry run (analyse only, no writes)? [Y/n]: ").strip().lower()
    config.dry_run = answer in ("", "y", "yes")

    model_dir = paths.resolve_model_dir(config.model_dir)
    if missing_models(model_dir):
        print(f"Models missing in {model_dir}. Run: essentia-autotagger download-models")
        return 1

    run([target], config, model_dir=model_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] in ("--version", "-V"):
        print(f"essentia-autotagger {__version__}")
        return 0
    if argv and argv[0] == "download-models":
        return _cmd_download(argv[1:])
    if argv and argv[0] == "run":
        return _cmd_run(argv[1:])
    if not argv:
        # Windows port: no arguments opens the window (upstream: console prompts,
        # still available as "autotagger interactive").
        from .gui import main as gui_main

        return gui_main([])
    if argv[0] == "interactive":
        try:
            return _interactive()
        except (KeyboardInterrupt, EOFError):
            print()
            return 130
    return _cmd_run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
