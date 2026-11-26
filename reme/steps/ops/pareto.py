"""Shared Pareto navigation primitives (one dominance definition, all sites).

Harmony §6: every generation plots all offspring on the front. The repo had
grown two separate dominance implementations — ``replay_score``'s
quality/cost sweep frontier and ``ranking_calib``'s objective/boost front —
and a third would inevitably drift from them. This module is the single
definition: both existing call sites are thin wrappers over
:func:`non_dominated` and their outputs are byte-identical to the inline
logic they replaced (pinned by the round-5 golden fixtures). Pure functions,
no I/O, no LLM.
"""

from collections.abc import Iterable


def _dominates(other: dict, item: dict, maximize_keys, minimize_keys) -> bool:
    """True when ``other`` is >= on every maximize key, <= on every minimize
    key, and strictly better on at least one. Equal items do not dominate
    each other (so ties all stay on the front and an item never dominates
    itself)."""
    strictly_better = False
    for key in maximize_keys:
        if other.get(key) < item.get(key):
            return False
        if other.get(key) > item.get(key):
            strictly_better = True
    for key in minimize_keys:
        if other.get(key) > item.get(key):
            return False
        if other.get(key) < item.get(key):
            strictly_better = True
    return strictly_better


def non_dominated(
    items: Iterable[dict],
    *,
    maximize_keys: tuple[str, ...] = (),
    minimize_keys: tuple[str, ...] = (),
    tie_keys: tuple[str, ...] = (),
) -> list[dict]:
    """Filter ``items`` down to the non-dominated set, ordered by ``tie_keys``.

    An item is dominated when some other item is >= on every ``maximize_keys``
    entry, <= on every ``minimize_keys`` entry, and strictly better on at
    least one. ``tie_keys`` specs are key names, ``-`` prefixed for
    descending; ordering applies a multi-pass stable sort, so any comparable
    values work and the result is deterministic.
    """
    items = list(items)
    kept = [
        item for item in items
        if not any(_dominates(other, item, maximize_keys, minimize_keys) for other in items)
    ]
    for spec in reversed(tie_keys):
        descending = isinstance(spec, str) and spec.startswith("-")
        name = spec[1:] if descending else spec
        kept.sort(key=lambda item, name=name: item.get(name), reverse=descending)
    return kept
