"""Turn raw Essentia labels into clean, multi-value tag strings.

Genre labels from the Discogs-400 model are hierarchical, e.g.
``"Rock---Alternative Rock"``. We expand them into discrete values so players
(Picard, Navidrome) see them as separate, individually browsable genres rather
than one opaque string.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

HIERARCHY_SEP = "---"


def _casefold_map(mapping: Mapping[str, str] | None) -> dict[str, str]:
    """Build a case-insensitive lookup, preserving the target's given casing."""
    return {k.casefold(): v for k, v in mapping.items()} if mapping else {}


def _casefold_set(exclude: Iterable[str] | None) -> set[str]:
    return {x.casefold() for x in exclude} if exclude else set()


def _dedup_filter_cap(values: Iterable[str], *, exclude: set[str], limit: int) -> list[str]:
    """Order-preserving de-dup, drop excluded values, then cap to ``limit`` (0 = no cap)."""
    out: list[str] = []
    for value in values:
        if not value or value.casefold() in exclude or value in out:
            continue
        out.append(value)
        if limit and len(out) >= limit:
            break
    return out


def expand_genre(raw: str, *, leaf_only: bool = False) -> list[str]:
    """Split a hierarchical Discogs genre into discrete values.

    ``"Rock---Alternative Rock"`` -> ``["Rock", "Alternative Rock"]``
    (or ``["Alternative Rock"]`` when ``leaf_only``). A label without the
    hierarchy separator yields a single value.
    """
    parts = [p.strip() for p in raw.split(HIERARCHY_SEP)]
    parts = [p for p in parts if p]
    if not parts:
        return []
    if leaf_only:
        return [parts[-1]]
    return parts


def genre_values(
    raw_genres: Iterable[str],
    *,
    leaf_only: bool = False,
    mapping: Mapping[str, str] | None = None,
    exclude: Iterable[str] | None = None,
    limit: int = 0,
) -> list[str]:
    """Flatten predicted genre labels into the final, ordered list of tag values.

    Pipeline: expand hierarchy -> apply ``mapping`` (case-insensitive
    canonicalize/merge) -> de-duplicate (order follows confidence) -> drop
    ``exclude`` (case-insensitive) -> cap to ``limit`` (0 = no cap). Example:
    ``["Rock---Alternative Rock", "Rock---Indie Rock"]``
    -> ``["Rock", "Alternative Rock", "Indie Rock"]``.
    """
    lookup = _casefold_map(mapping)

    def mapped() -> Iterable[str]:
        for raw in raw_genres:
            for value in expand_genre(raw, leaf_only=leaf_only):
                yield lookup.get(value.casefold(), value)

    return _dedup_filter_cap(mapped(), exclude=_casefold_set(exclude), limit=limit)


def mood_values(
    raw_moods: Iterable[str],
    *,
    exclude: Iterable[str] | None = None,
    limit: int = 0,
) -> list[str]:
    """Title-case mood labels into the final, ordered list of tag values.

    Title-case -> de-duplicate -> drop ``exclude`` (case-insensitive) -> cap to
    ``limit`` (0 = no cap).
    """
    titled = (raw.replace("_", " ").strip().title() for raw in raw_moods)
    return _dedup_filter_cap(titled, exclude=_casefold_set(exclude), limit=limit)
