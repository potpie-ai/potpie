"""Hierarchical scope matching for retrieval (R4).

Scope is a hierarchy — ``repo › service › path-prefix › symbol`` (plus
``environment`` for infra). A repo-wide preference must surface for a file in
that repo; a ``src/payments/**`` rule must surface for ``src/payments/client.py``.
Flat exact-string equality (the old ``_scope_overlap``) misses all of that.

This is the single shared scope matcher, used by the readers (and, later, the
unified retriever) so scope logic lives in one place. It scores how well a
*rule's* scope applies to a *task's* scope in [0, 1]:

- a rule dimension that conflicts with the task (``service=ledger`` vs
  ``service=payments``) drives the score down — the rule does not apply;
- a rule dimension the task does not constrain is neutral (the rule *may* apply);
- ``file_path`` matches by prefix, containment or glob, not equality;
- a rule with no scope at all is global (neutral 0.5).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

# ``path``/``file_path`` and ``symbol`` use containment; every other dimension
# (language / framework / repo / service / audience / environment) is exact.
_PATH_KEYS = ("file_path", "path")
_SYMBOL_KEYS = ("symbol", "function_name")
# ``[`` is matched literally, so a path such as ``app/[id]/page.tsx`` is a path.
_GLOB_CHARS = frozenset("*?")


def _values(value: Any) -> tuple[str, ...] | None:
    """Every value one scope key accepts, or ``None`` when it can't be read."""
    if isinstance(value, str):
        items: Iterable[Any] = (value,)
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = value
    else:
        return None
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            return None
        if item.strip():
            out.append(item.strip().lower())
    return tuple(dict.fromkeys(out)) or None


def _norm(scope: Mapping[str, Any]) -> tuple[dict[str, tuple[str, ...]], bool]:
    """Scope keys to the values each accepts, and whether every key parsed.

    A plural key (``services``) means the same as its singular, and a list
    means any of its values.
    """
    out: dict[str, tuple[str, ...]] = {}
    parsed = True
    for key, value in scope.items():
        key = str(key)
        if key.endswith("s") and key[:-1] in {
            "repo",
            "service",
            "path",
            "file_path",
            "language",
            "framework",
            "environment",
            "audience",
            "symbol",
        }:
            key = key[:-1]
        values = _values(value)
        if values is None:
            # An empty string is "not set"; anything else unreadable is a scope
            # we cannot honour, which must not read as "applies everywhere".
            if not (isinstance(value, str) or value is None):
                parsed = False
            continue
        out[key] = tuple(dict.fromkeys(out.get(key, ()) + values))
    return out, parsed


def normalize_path(path: str) -> str:
    """POSIX, lowercase, relative: ``./src//a/`` and ``/src/a`` become ``src/a``."""
    clean = path.strip().lower().replace("\\", "/")
    parts = [part for part in clean.split("/") if part and part != "."]
    return "/".join(parts)


def _glob_tokens(pattern: str) -> list[str]:
    """Split a glob into ``**/``, ``/**`` (at the end), ``**``, ``*``, ``?`` and
    single literal characters."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("**/")
            i += 3
        elif pattern.startswith("/**", i) and i + 3 == len(pattern):
            out.append("/**")
            i += 3
        elif pattern.startswith("**", i):
            out.append("**")
            i += 2
        else:
            out.append(pattern[i])
            i += 1
    return out


def _glob_match(pattern: str, text: str) -> bool:
    """Whether the whole of ``text`` matches ``pattern``.

    ``*`` and ``?`` stay within one path segment, ``**`` crosses segments,
    ``**/`` matches zero or more leading directories, a trailing ``/**`` matches
    the directory and everything under it, and every other character is
    literal. It tracks the set of text positions each step can reach instead of
    backtracking, so a glob with many ``*`` costs at most
    ``len(pattern) * len(text) ** 2`` steps rather than exponential time.
    """
    n = len(text)
    reach = {0}
    for token in _glob_tokens(pattern):
        nxt: set[int] = set()
        for p in reach:
            if token == "*":
                q = p
                nxt.add(q)
                while q < n and text[q] != "/":
                    q += 1
                    nxt.add(q)
            elif token == "**":
                nxt.update(range(p, n + 1))
            elif token == "**/":
                nxt.add(p)
                nxt.update(q + 1 for q in range(p, n) if text[q] == "/")
            elif token == "/**":
                nxt.add(p)
                if p < n and text[p] == "/":
                    nxt.update(range(p + 1, n + 1))
            elif token == "?":
                if p < n and text[p] != "/":
                    nxt.add(p + 1)
            elif p < n and text[p] == token:
                nxt.add(p + 1)
        if not nxt:
            return False
        reach = nxt
    return n in reach


def path_contains(rule_path: str, task_path: str) -> bool:
    """True iff ``rule_path`` (a dir / prefix / glob) contains ``task_path``.

    A glob covers a path when it matches the path or one of its parent
    directories, so ``src/pay*`` covers ``src/payments/client.py``.
    """
    rule = normalize_path(rule_path)
    task = normalize_path(task_path)
    if not rule or rule in {"*", "**"}:
        return True  # a bare glob == repo-wide
    if not _GLOB_CHARS & set(rule):
        return task == rule or task.startswith(rule + "/")
    parts = task.split("/")
    return any(
        _glob_match(rule, "/".join(parts[:end])) for end in range(len(parts), 0, -1)
    )


def hierarchical_scope_overlap(
    task_scope: Mapping[str, Any], rule_scope: Mapping[str, Any]
) -> float:
    """Score how well ``rule_scope`` applies to ``task_scope`` in [0, 1].

    A broader rule (fewer / higher dimensions) that is consistent with the task
    scores high; a rule that conflicts on any concrete dimension scores low.
    A dimension with several values matches when any of them does. A rule
    whose scope cannot be read scores 0: it is not global.
    """
    rule, rule_parsed = _norm(rule_scope)
    task, _ = _norm(task_scope)
    if not rule_parsed:
        return 0.0
    if not rule:
        return 0.5  # global rule — applies neutrally everywhere

    matched = 0.0
    total = 0.0
    for key, rule_vals in rule.items():
        total += 1.0
        if key in _PATH_KEYS:
            task_vals = task.get("file_path") or task.get("path")
            same = path_contains
        elif key in _SYMBOL_KEYS:
            task_vals = task.get("symbol") or task.get("function_name")
            same = str.__eq__
        else:  # exact-match dimensions
            task_vals = task.get(key)
            same = str.__eq__
        if not task_vals:
            matched += 0.5  # task doesn't constrain it — rule may still apply
        elif any(same(r, t) for r in rule_vals for t in task_vals):
            matched += 1.0
        # else 0: a conflicting concrete dimension.
    return matched / total if total else 0.5


__all__ = ["hierarchical_scope_overlap", "normalize_path", "path_contains"]
