"""Orchestrate scanning, analysis, and tag writing (sequential or parallel).

Analysis can run across multiple processes; tag *writing* always happens in the
main process (safe, sequential file I/O). Both modes call the same
:mod:`essentia_autotagger.analysis` functions, so results are identical regardless of
worker count.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

from . import analysis, discovery, formatting, tagging
from .config import Config
from .models import load_bundle

log = logging.getLogger("essentia_autotagger.pipeline")


@dataclass
class Counters:
    processed: int = 0
    written: int = 0
    skipped: int = 0
    errors: int = 0
    cancelled: bool = False


@dataclass
class RunHooks:
    """Optional hooks for a front end (the GUI); the CLI uses none.

    ``progress(done, total)`` is called from the thread running :func:`run`
    whenever a file is finished (analysed, skipped or failed). Setting ``cancel``
    stops the run after the files currently being analysed; nothing is
    half-written, since tags are only written after a file's analysis completes.
    """

    progress: Callable[[int, int], None] | None = None
    cancel: threading.Event | None = None

    def tick(self, done: int, total: int) -> None:
        if self.progress is not None:
            self.progress(done, total)

    def cancelled(self) -> bool:
        return self.cancel is not None and self.cancel.is_set()


def _analysis_kwargs(config: Config) -> dict:
    # Prediction-pool controls only; output caps/excludes are applied in _to_values.
    return {
        "top_n_genres": config.top_n_genres,
        "genre_threshold": config.genre_threshold,
        "mood_threshold": config.mood_threshold,
        "max_seconds": config.max_seconds(),
    }


def collect_files(paths: list[Path], *, recursive: bool = True) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for root in paths:
        for path in discovery.iter_audio_files(root, recursive=recursive):
            if path not in seen:
                seen.add(path)
                files.append(path)
    return files


def run(paths: list[Path], config: Config, *, model_dir: Path, hooks: RunHooks | None = None) -> Counters:
    config.validate()
    hooks = hooks or RunHooks()
    files = collect_files(paths, recursive=config.recursive)
    if not files:
        log.warning("No audio files found.")
        return Counters()

    log.info("Found %d audio file(s)", len(files))
    records: list[dict] | None = [] if config.report else None

    workers = config.resolved_workers()
    # Analyse in worker subprocess(es) whenever there's more than one file - even
    # with a single worker. The subprocess isolates *native* crashes: a corrupt or
    # unsupported file can segfault Essentia's C++ decoder, which no Python
    # try/except can catch. Isolation lets us skip that one file instead of losing
    # the whole run. A lone file stays in-process (its blast radius is just itself).
    if len(files) > 1:
        counters = _run_parallel(files, config, model_dir, workers, records, hooks)
    else:
        counters = _run_sequential(files, config, model_dir, records, hooks)

    if config.report and records is not None:
        report_path = Path(config.report).expanduser()
        _write_report(report_path, records)
        log.info("Wrote report: %s", report_path)
    return counters


# --- result handling (shared) ---------------------------------------------------


def _to_values(prediction: analysis.Prediction, config: Config) -> tuple[list[str], list[str]]:
    genres = (
        formatting.genre_values(
            (label for label, _ in prediction.genres),
            leaf_only=config.leaf_only,
            mapping=config.genre_map,
            exclude=config.exclude_genres,
            limit=config.max_genres,
        )
        if config.enable_genres
        else []
    )
    moods = (
        formatting.mood_values(
            (label for label, _ in prediction.moods),
            exclude=config.exclude_moods,
            limit=config.max_moods,
        )
        if config.enable_moods
        else []
    )
    return genres, moods


def _fmt(values: list[str]) -> str:
    return ", ".join(values) if values else "(none)"


def _log_prediction(label: str, prediction: analysis.Prediction) -> None:
    """Log the filename and (at debug level) the raw predictions with confidence."""
    log.info("%s", label)
    if prediction.genres:
        raw = ", ".join(f"{g} ({c:.1%})" for g, c in prediction.genres)
        log.debug("   genres (raw): %s", raw)
    if prediction.moods:
        raw = ", ".join(f"{m} ({c:.1%})" for m, c in prediction.moods)
        log.debug("   moods (raw): %s", raw)


def _record(path: Path, prediction: analysis.Prediction, genres: list[str], moods: list[str]) -> dict:
    return {
        "path": str(path),
        "genres": [{"label": g, "confidence": c} for g, c in prediction.genres],
        "moods": [{"label": m, "confidence": c} for m, c in prediction.moods],
        "written_genres": genres,
        "written_moods": moods,
    }


def _handle(
    path: Path,
    prediction: analysis.Prediction,
    config: Config,
    counters: Counters,
    records: list[dict] | None = None,
) -> None:
    genres, moods = _to_values(prediction, config)
    _log_prediction(path.name, prediction)
    counters.processed += 1

    if records is not None:
        records.append(_record(path, prediction, genres, moods))

    if config.dry_run:
        # Show existing -> proposed so the run can be reviewed before going live.
        current_genres, current_moods = tagging.read_tags(path)
        if config.enable_genres:
            log.info("   genres: %s  ->  %s", _fmt(current_genres), _fmt(genres))
        if config.enable_moods:
            log.info("   moods : %s  ->  %s", _fmt(current_moods), _fmt(moods))
        return

    if config.enable_genres and genres:
        log.info("   genres: %s", _fmt(genres))
    if config.enable_moods and moods:
        log.info("   moods : %s", _fmt(moods))

    try:
        written = tagging.write_tags(
            path,
            genres=genres,
            moods=moods,
            overwrite=config.overwrite_existing,
            join_separator=config.resolved_join_separator(),
        )
    except Exception as exc:
        log.error("   failed to write tags: %s", exc)
        counters.errors += 1
        return

    if written:
        log.info("   wrote: %s", ", ".join(written))
        counters.written += 1
    else:
        log.debug("   nothing to write")


def _write_report(path: Path, records: list[dict]) -> None:
    """Write per-file predictions + proposed/written values as a JSON list."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)


def _early_skip(path: Path, config: Config) -> bool:
    if config.overwrite_existing or config.dry_run:
        return False
    return discovery.has_existing_tags(path, enable_genres=config.enable_genres, enable_moods=config.enable_moods)


# --- sequential -----------------------------------------------------------------


def _run_sequential(
    files: list[Path],
    config: Config,
    model_dir: Path,
    records: list[dict] | None = None,
    hooks: RunHooks | None = None,
) -> Counters:
    hooks = hooks or RunHooks()
    counters = Counters()
    bundle = load_bundle(model_dir, enable_genres=config.enable_genres, enable_moods=config.enable_moods)
    kwargs = _analysis_kwargs(config)
    total = len(files)

    for index, path in enumerate(files, 1):
        if hooks.cancelled():
            counters.cancelled = True
            log.warning("Cancelled.")
            break
        prefix = f"[{index}/{total}]"
        try:
            if _early_skip(path, config):
                log.info("%s %s (already tagged)", prefix, path.name)
                counters.skipped += 1
                continue
            try:
                prediction = analysis.analyze(bundle, path, **kwargs)
            except Exception as exc:
                log.error("%s %s: analysis failed: %s", prefix, path.name, exc)
                counters.errors += 1
                continue
            log.debug("%s", prefix)
            _handle(path, prediction, config, counters, records)
        finally:
            hooks.tick(index, total)

    _log_summary(counters)
    return counters


# --- parallel -------------------------------------------------------------------

_WORKER: dict = {}


def _init_worker(model_dir: str, enable_genres: bool, enable_moods: bool, kwargs: dict) -> None:
    # One ONNX Runtime thread per worker: the pool already uses the cores, and
    # more threads per worker would only oversubscribe the CPU.
    _WORKER["bundle"] = load_bundle(Path(model_dir), enable_genres=enable_genres, enable_moods=enable_moods, threads=1)
    _WORKER["kwargs"] = kwargs


def _worker_analyze(path_str: str) -> dict:
    try:
        prediction = analysis.analyze(_WORKER["bundle"], path_str, **_WORKER["kwargs"])
        return {"path": path_str, "ok": True, "genres": prediction.genres, "moods": prediction.moods}
    except Exception as exc:
        return {"path": path_str, "ok": False, "error": str(exc)}


def _run_parallel(
    files: list[Path],
    config: Config,
    model_dir: Path,
    workers: int,
    records: list[dict] | None = None,
    hooks: RunHooks | None = None,
) -> Counters:
    hooks = hooks or RunHooks()
    counters = Counters()
    num_workers = min(workers, len(files))
    log.info("Analysing with %d parallel workers", num_workers)

    # Existing-tag skips are cheap; do them up front so workers only see real work.
    pending: list[Path] = []
    for path in files:
        if _early_skip(path, config):
            log.info("%s (already tagged)", path.name)
            counters.skipped += 1
        else:
            pending.append(path)
    hooks.tick(counters.skipped, len(files))
    if not pending:
        _log_summary(counters)
        return counters

    total = len(pending)
    state = {"done": 0}
    completed: set[str] = set()  # paths fully accounted for (handled, failed, or crashed)

    def _consume(result: dict) -> None:
        completed.add(result["path"])
        state["done"] += 1
        hooks.tick(counters.skipped + state["done"], len(files))
        path = Path(result["path"])
        prefix = f"[{state['done']}/{total}]"
        if not result["ok"]:
            log.error("%s %s: analysis failed: %s", prefix, path.name, result["error"])
            counters.errors += 1
            return
        prediction = analysis.Prediction(genres=result["genres"], moods=result["moods"])
        log.debug("%s", prefix)
        _handle(path, prediction, config, counters, records)

    def _note_crash(path: Path) -> None:
        completed.add(str(path))
        state["done"] += 1
        hooks.tick(counters.skipped + state["done"], len(files))
        log.error(
            "[%d/%d] %s: worker crashed while decoding/analysing this file - it is "
            "likely corrupt or unsupported and crashes the decoder; skipping.",
            state["done"],
            total,
            path.name,
        )
        counters.errors += 1

    # A native crash (segfault/OOM-kill) in a worker breaks the whole pool and is
    # reported as BrokenProcessPool on *every* in-flight future, so we can't tell
    # which file did it. Strategy: run in parallel until a crash, then drop to a
    # single worker (one file in flight at a time) to pinpoint and skip the exact
    # culprit, then resume parallel for the rest. Each crash drops >=1 file, so the
    # loop always makes progress and terminates.
    ctx = multiprocessing.get_context("spawn")
    remaining = list(pending)
    isolate = False
    try:
        while remaining:
            workers_now = 1 if isolate else min(num_workers, len(remaining))
            executor = ProcessPoolExecutor(
                max_workers=workers_now,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(str(model_dir), config.enable_genres, config.enable_moods, _analysis_kwargs(config)),
            )
            crashed = False
            try:
                not_done = {executor.submit(_worker_analyze, str(p)) for p in remaining}
                # Poll with a timeout (rather than as_completed) so a cancel request
                # is noticed promptly even while a long file is being analysed.
                while not_done and not crashed:
                    if hooks.cancelled():
                        counters.cancelled = True
                        break
                    done, not_done = wait(not_done, timeout=0.25, return_when=FIRST_COMPLETED)
                    for future in done:
                        try:
                            result = future.result()
                        except BrokenProcessPool:
                            crashed = True
                            break
                        _consume(result)
            except KeyboardInterrupt:
                log.warning("Interrupted - cancelling workers...")
                raise
            finally:
                # wait=False keeps Ctrl-C responsive; cancel_futures drops not-yet-started work.
                executor.shutdown(wait=False, cancel_futures=True)

            remaining = [p for p in remaining if str(p) not in completed]
            if counters.cancelled:
                log.warning("Cancelled - %d file(s) not processed.", len(remaining))
                break
            if not crashed:
                break
            if workers_now == 1:
                # Only one file was ever in flight, so the head of the queue is the culprit.
                _note_crash(remaining.pop(0))
                isolate = False  # resume parallel mode for the rest
            else:
                # One of several in-flight workers died; isolate to find which file.
                log.warning("A worker crashed - switching to single-file mode to isolate the bad file.")
                isolate = True
    except KeyboardInterrupt:
        raise

    _log_summary(counters)
    return counters


def _log_summary(counters: Counters) -> None:
    log.info(
        "Done. processed=%d written=%d skipped=%d errors=%d",
        counters.processed,
        counters.written,
        counters.skipped,
        counters.errors,
    )
