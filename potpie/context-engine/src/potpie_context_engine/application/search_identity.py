"""Small, deterministic identity matching for the read surface.

This is deliberately not a search engine.  It recognizes the identifiers users
expect to be exact (PR/issue numbers and ticket keys) and lets readers perform a
bounded exact pass before asking a similarity index.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping


_PR = re.compile(r"(?i)\b(?:pr|pull\s+request)\s*#?\s*(\d+)\b")
# "bug" alone is prose ("bug 500" is usually an HTTP status); only "bug #N"
# names an issue.
_ISSUE = re.compile(r"(?i)\b(?:issue\s*#?|bug\s*#)\s*(\d+)\b")
_PR_URL = re.compile(r"(?i)(?:/pull/|:pr[/:\-])(\d+)(?:\b|$)")
_ISSUE_URL = re.compile(r"(?i)(?:/issues/|:issue[/:\-])(\d+)(?:\b|$)")
# Case-sensitive with a 2+ letter prefix, so "utf-8", "python-3", and "x86-64"
# are not tickets. Uppercase prose such as "UTF-8" or "SHA-256" still has the
# shape, so a ticket only becomes an exact lookup when it is the whole query.
_TICKET = re.compile(r"\b([A-Z]{2}[A-Z0-9]{0,14}-\d+)\b")
_WHOLE_TICKET = re.compile(r"#?([A-Z]{2}[A-Z0-9]{0,14}-\d+)[?.!]*")


@dataclass(frozen=True, slots=True)
class ExactIdentity:
    kind: str
    value: str
    display: str


def exact_identity(query: str | None) -> ExactIdentity | None:
    """The identifier a query asks for exactly, which readers may hard-filter on.

    Explicit PR/issue references count anywhere in the query. A ticket key
    counts only as the entire query; see :func:`mentioned_identities`.
    """
    text = (query or "").strip()
    match = _PR.search(text)
    if match:
        number = match.group(1)
        return ExactIdentity("pull_request", number, f"PR #{number}")
    match = _PR_URL.search(text)
    if match:
        number = match.group(1)
        return ExactIdentity("pull_request", number, f"PR #{number}")
    match = _ISSUE.search(text)
    if match:
        number = match.group(1)
        return ExactIdentity("issue", number, f"issue #{number}")
    match = _ISSUE_URL.search(text)
    if match:
        number = match.group(1)
        return ExactIdentity("issue", number, f"issue #{number}")
    match = _WHOLE_TICKET.fullmatch(text)
    if match:
        key = match.group(1)
        return ExactIdentity("ticket", key, key)
    return None


def mentioned_identities(query: str | None) -> tuple[ExactIdentity, ...]:
    """The exact identity, or else every ticket key mentioned inside prose.

    A mention is only a ranking hint: "UTF-8 decoding error for ENG-123" must
    still find decoding errors, and must not let UTF-8 hide ENG-123.
    """
    identity = exact_identity(query)
    if identity is not None:
        return (identity,)
    keys = dict.fromkeys(_TICKET.findall(query or ""))
    return tuple(ExactIdentity("ticket", key, key) for key in keys)


def record_identity_matches(
    identity: ExactIdentity,
    *,
    canonical_key: Any = None,
    explicit_identity: Any = None,
) -> bool:
    """Match with identity precedence, rejecting incidental cross-references.

    A canonical ``...:pr-1073`` key wins over a title saying "Revert PR
    #1074". Opaque keys have no such identity, so an external id or permalink
    can establish it. Prose alone does not establish an exact identity.
    """
    canonical_values = _identities_of_kind(identity.kind, canonical_key)
    if canonical_values:
        return identity.value.lower() in canonical_values
    explicit_values = _identities_of_kind(identity.kind, explicit_identity)
    if explicit_values:
        return identity.value.lower() in explicit_values
    return False


def canonical_identity_conflicts(identity: ExactIdentity, canonical_key: Any) -> bool:
    """Whether ``canonical_key`` names other records of this kind, and not this one.

    ``record_identity_matches`` then rejects the record whatever else it
    carries, so a reader can drop it before hydrating anything for it.
    """
    canonical_values = _identities_of_kind(identity.kind, canonical_key)
    return bool(canonical_values) and identity.value.lower() not in canonical_values


def payload_identity_matches(
    identity: ExactIdentity, payload: Mapping[str, Any], candidate_key: Any
) -> bool:
    """Whether a reader item's payload is the record ``identity`` names."""
    return record_identity_matches(
        identity,
        # Timeline items name their Activity in activity_key; for PERFORMED and
        # AUTHORED edges subject_key is the actor, not the record.
        canonical_key=(
            payload.get("activity_key")
            or payload.get("subject_key")
            or payload.get("entity_key")
            or candidate_key
        ),
        explicit_identity=(
            payload.get("source_ref"),
            payload.get("source_refs"),
            payload.get("properties"),
        ),
    )


def _identities_of_kind(kind: str, values: Any) -> set[str]:
    text = " ".join(_strings((values,)))
    if kind == "pull_request":
        patterns = (
            r"(?i)\b(?:pr|pull\s+request)\s*#?\s*(\d+)\b",
            r"(?i)(?:/pull/|:pr[/:\-])(\d+)(?:\b|$)",
        )
    elif kind == "issue":
        patterns = (
            r"(?i)\b(?:issue\s*#?|bug\s*#)\s*(\d+)\b",
            r"(?i)(?:/issues/|:issue[/:\-])(\d+)(?:\b|$)",
        )
    else:
        patterns = (r"(?i)\b([A-Z][A-Z0-9]{1,15}-\d+)\b",)
    return {
        match.group(1).lower()
        for pattern in patterns
        for match in re.finditer(pattern, text)
    }


def exact_text_needles(identity: ExactIdentity) -> tuple[str, ...]:
    """Stored-text variants safe to apply before a backend result limit."""
    value = identity.value.lower()
    if identity.kind == "pull_request":
        return (
            f"pr #{value}",
            f"pr {value}",
            f"pr:{value}",
            f"pr-{value}",
            f"pr/{value}",
            f"/pull/{value}",
        )
    if identity.kind == "issue":
        return (
            f"issue #{value}",
            f"issue {value}",
            f"issue:{value}",
            f"issue-{value}",
            f"issue/{value}",
            f"/issues/{value}",
        )
    return (value,)


def exact_text_pattern(identity: ExactIdentity) -> str:
    """Lowercase full-string regex used by graph backends before LIMIT."""
    value = re.escape(identity.value.lower())
    if identity.kind == "pull_request":
        token = rf"(?:pr\s*#?\s*{value}|pr[:/\-]{value}|pull/{value})"
        return rf".*(?:^|[^a-z0-9]){token}(?:[^0-9]|$).*"
    if identity.kind == "issue":
        token = rf"(?:issue\s*#?\s*{value}|issue[:/\-]{value}|issues/{value})"
        return rf".*(?:^|[^a-z0-9]){token}(?:[^0-9]|$).*"
    return rf".*(?:^|[^a-z0-9]){value}(?:[^a-z0-9]|$).*"


def repositories_in(values: Any) -> tuple[str, ...]:
    repos: list[str] = []
    for text in _strings((values,)):
        for match in re.finditer(
            r"activity:github:([^:\s]+/[^:\s]+):(?:pr|issue)[:-]\d+", text, re.I
        ):
            repo = f"repo:github.com/{match.group(1)}"
            if repo not in repos:
                repos.append(repo)
        for match in re.finditer(
            r"repo:github\.com/[^\s,'\"\]}:]+/[^\s,'\"\]}:]+", text, re.I
        ):
            repo = match.group(0).rstrip(".,;)")
            if repo not in repos:
                repos.append(repo)
        for match in re.finditer(
            r"github\.com/([^/\s]+/[^/#\s]+)/(?:pull|issues)/\d+", text, re.I
        ):
            repo = f"repo:github.com/{match.group(1)}".rstrip(".,;)")
            if repo not in repos:
                repos.append(repo)
    return tuple(repos)


def _strings(values: Iterable[Any]) -> Iterable[str]:
    for value in values:
        if isinstance(value, str):
            yield value
        elif isinstance(value, Mapping):
            yield from _strings(value.keys())
            yield from _strings(value.values())
        elif isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
            yield from _strings(value)


__all__ = [
    "ExactIdentity",
    "canonical_identity_conflicts",
    "exact_identity",
    "exact_text_needles",
    "exact_text_pattern",
    "mentioned_identities",
    "payload_identity_matches",
    "record_identity_matches",
    "repositories_in",
]
