"""Local JSON-file pot store — the POC control-plane persistence.

Backs ``LocalPotManagementService`` so the active pot, pot list, and source
registry survive across CLI invocations (each ``potpie`` call is a fresh
process). State lives at ``<home>/pots.json`` where ``<home>`` is
``$CONTEXT_ENGINE_HOME`` or ``~/.potpie``.

This is intentionally a flat-file POC. The real control plane is the local
state DB (SQLite + migrations) per ``cli-flow.md``.

    TODO(stage-N): replace with the local state DB + migrations.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from potpie_context_engine.domain.git_probe import current_remote_repository
from potpie.config.local_paths import default_home
from potpie.config.local_state import local_json_transaction
from potpie_context_engine.core.repository_identity import (
    normalize_repo_ref,
    repo_identity_key,
)


def _empty_state() -> dict[str, Any]:
    return {"pots": {}, "active": None, "sources": {}, "repo_defaults": {}}


def _repository_of(location: str) -> str | None:
    """The repository a registered source names now, as writes record it.

    A remote reference names it directly. A checkout path names the
    checkout's git remote, which is what a write from inside it records; a
    checkout with no remote, or a path for a remote, names nothing.
    """
    path = Path(location).expanduser()
    if path.is_absolute():
        # Never the path itself: a path key would not match what writes
        # record, and would fold checkouts that differ only by case.
        return current_remote_repository(path) if path.is_dir() else None
    return normalize_repo_ref(location)


def _repositories_of(row: dict[str, Any]) -> set[str]:
    """Every repository a source row names: the one saved when it was
    registered, and the one its checkout names now. A checkout that moved or
    changed its remote still names what its earlier writes recorded."""
    names = {
        row.get("repository"),
        _repository_of(str(row.get("location") or "")),
        *row.get("written", ()),
    }
    return {name for name in names if isinstance(name, str) and name}


def _removal(record: Any) -> dict[str, set[str]]:
    """A saved removal: every name the source had, and those it hid. An
    earlier draft saved only the hidden names, as a list."""
    if isinstance(record, dict):
        return {
            "names": set(record.get("names", ())),
            "hidden": set(record.get("hidden", ())),
        }
    return {"names": set(record or ()), "hidden": set(record or ())}


def _set_hidden(
    state: dict[str, Any], pot_id: str, repos: set[str], *, hidden: bool
) -> None:
    names = set(state.setdefault("hidden_repositories", {}).get(pot_id, []))
    names = names | repos if hidden else names - repos
    state["hidden_repositories"][pot_id] = sorted(names)


@dataclass(slots=True)
class LocalPotStore:
    """Flat-file persistence for pots + sources + the active-pot pointer."""

    home: Path = field(default_factory=default_home)

    @property
    def _path(self) -> Path:
        return self.home / "pots.json"

    # --- raw state ----------------------------------------------------------
    def _load(self) -> dict[str, Any]:
        try:
            with open(self._path, encoding="utf-8") as fh:
                return json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            return _empty_state()

    # --- pots ---------------------------------------------------------------
    def list_pots(self) -> list[dict[str, Any]]:
        state = self._load()
        active = state.get("active")
        return [
            {**row, "active": pid == active}
            for pid, row in state.get("pots", {}).items()
        ]

    def active(self) -> dict[str, Any] | None:
        state = self._load()
        active = state.get("active")
        if not active:
            return None
        row = state.get("pots", {}).get(active)
        return {**row, "active": True} if row else None

    def create(
        self, *, name: str, repo: str | None = None, use: bool = False
    ) -> dict[str, Any]:
        """Create a pot. Repo registration belongs on ``add_source`` via the CLI."""
        _ = repo
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            # Reuse an existing pot by name (idempotent setup), but never an
            # archived one: reuse would hand back a pot whose graph state was
            # cleared, under a name the caller expected to be fresh, and quietly
            # make it active again.
            for pid, row in state.get("pots", {}).items():
                if row.get("name") == name and not row.get("archived"):
                    if use:
                        state["active"] = pid
                    return {
                        **row,
                        "active": state.get("active") == pid,
                        "created": False,
                    }
            pot_id = f"pot_{uuid.uuid4().hex[:12]}"
            row = {"pot_id": pot_id, "name": name, "archived": False}
            state.setdefault("pots", {})[pot_id] = row
            if use or state.get("active") is None:
                state["active"] = pot_id
            return {**row, "active": state.get("active") == pot_id, "created": True}

    def _resolve_ref(
        self, state: dict[str, Any], ref: str, *, include_archived: bool = False
    ) -> str | None:
        """The pot id a ref names; a live pot always wins over an archived one.

        Archived pots are excluded unless ``include_archived``: they cannot be
        selected, written or routed to, so leaving them in the id/name space
        would let a retired pot shadow a live one that reuses its name. The
        lookup that decides which refusal to raise opts in to see them.
        """
        pots = state.get("pots", {})
        live = [pid for pid, row in pots.items() if not row.get("archived")]
        archived = [pid for pid, row in pots.items() if row.get("archived")]
        for candidates in (live, archived if include_archived else []):
            if ref in candidates:
                return ref
            for pid in candidates:
                if pots[pid].get("name") == ref:
                    return pid
        return None

    def find(self, *, ref: str, include_archived: bool = True) -> dict[str, Any] | None:
        """The row a ref names, without selecting or changing anything."""
        state = self._load()
        pid = self._resolve_ref(state, ref, include_archived=include_archived)
        if pid is None:
            return None
        return {**state["pots"][pid], "active": state.get("active") == pid}

    def names_in_use(self) -> dict[str, str]:
        """``name -> pot_id`` for every live pot, for uniqueness checks."""
        return {
            str(row.get("name")): pid
            for pid, row in self._load().get("pots", {}).items()
            if not row.get("archived") and row.get("name")
        }

    def pot_ids(self) -> frozenset[str]:
        """Every pot id, archived ones included (ids are never reused)."""
        return frozenset(self._load().get("pots", {}))

    def use(self, *, ref: str) -> dict[str, Any] | None:
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            pid = self._resolve_ref(state, ref)
            if pid is None:
                return None
            state["active"] = pid
            return {**state["pots"][pid], "active": True}

    def rename(self, *, ref: str, new_name: str) -> dict[str, Any] | None:
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            pid = self._resolve_ref(state, ref)
            if pid is None:
                return None
            state["pots"][pid]["name"] = new_name
            return {**state["pots"][pid], "active": state.get("active") == pid}

    def archive(self, *, ref: str) -> dict[str, Any] | None:
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            pid = self._resolve_ref(state, ref)
            if pid is None:
                return None
            state["pots"][pid]["archived"] = True
            if state.get("active") == pid:
                state["active"] = None
            return {**state["pots"][pid], "active": False}

    # --- sources ------------------------------------------------------------
    def add_source(
        self, *, pot_id: str, kind: str, location: str, name: str | None = None
    ) -> dict[str, Any]:
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            row = {
                "source_id": f"src_{uuid.uuid4().hex[:8]}",
                "kind": kind,
                "name": name or location,
                "location": location,
            }
            if kind == "repo":
                # Saved, so removal still names it after the checkout moves
                # or changes its remote.
                repository = _repository_of(location)
                if repository:
                    row["repository"] = repository
                # Added back at the location it was removed from: everything
                # that removal hid shows again, and stays on the source so a
                # later removal hides it again. Only the exact location
                # restores: a checkout added from a new path is a new source,
                # and never brings back another removal's history. A key an
                # earlier preview saved is cleared too.
                removed = state.get("removed_repositories", {}).get(pot_id, {})
                names = _repositories_of(row)
                earlier: set[str] = set()
                record = _removal(removed.get(location))
                # Restored when that location still holds the same repository,
                # or holds nothing any more (the checkout moved away). A
                # different repository now in the same directory is a new
                # source and restores nothing.
                if location in removed and (
                    names & record["names"] or not Path(location).expanduser().exists()
                ):
                    removed.pop(location)
                    earlier = record["names"] | record["hidden"]
                if earlier:
                    row["written"] = sorted(earlier)
                legacy = normalize_repo_ref(location)
                _set_hidden(
                    state,
                    pot_id,
                    names | earlier | ({legacy} if legacy else set()),
                    hidden=False,
                )
            state.setdefault("sources", {}).setdefault(pot_id, []).append(row)
            return row

    def list_sources(self, *, pot_id: str) -> list[dict[str, Any]]:
        return self._load().get("sources", {}).get(pot_id, [])

    def list_repo_sources(self) -> list[dict[str, Any]]:
        """Repo sources of every live pot, joined to their pot, from one load.

        Pot order follows :meth:`list_pots`, so a caller picking "the single
        matching pot" sees the order the per-pot walk produced. Archived pots
        are left out: they are not routing candidates for a repo.
        """
        state = self._load()
        sources = state.get("sources", {})
        rows: list[dict[str, Any]] = []
        for pot_id, pot in state.get("pots", {}).items():
            if pot.get("archived"):
                continue
            for row in sources.get(pot_id, []):
                if row.get("kind") != "repo":
                    continue
                rows.append(
                    {
                        "pot_id": pot_id,
                        "pot_name": pot.get("name", pot_id),
                        "name": row.get("name", row.get("location", "")),
                        "location": row.get("location"),
                    }
                )
        return rows

    def remove_source(self, *, pot_id: str, source_id: str) -> None:
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            rows = state.get("sources", {}).get(pot_id, [])
            kept = [r for r in rows if r.get("source_id") != source_id]
            state.setdefault("sources", {})[pot_id] = kept
            for removed in rows:
                if (
                    removed.get("source_id") != source_id
                    or removed.get("kind") != "repo"
                ):
                    continue
                # What the repository recorded is hidden from the pot's reads
                # unless another of its sources still names it.
                still_named = set().union(
                    *(_repositories_of(r) for r in kept if r.get("kind") == "repo")
                )
                names = _repositories_of(removed)
                hidden = names - still_named
                _set_hidden(state, pot_id, hidden, hidden=True)
                # Remembered by location with every name the source had, not
                # only those it hid: a checkout that moved is matched by one
                # of them even when another source still shows it.
                if names:
                    removed_here = state.setdefault("removed_repositories", {})
                    by_location = removed_here.setdefault(pot_id, {})
                    location = str(removed.get("location") or "")
                    before = _removal(by_location.get(location))
                    by_location[location] = {
                        "names": sorted(before["names"] | names),
                        "hidden": sorted(before["hidden"] | hidden),
                    }

    def note_repository_written(self, *, pot_id: str, repo: str) -> None:
        """Remember that a write into the pot recorded ``repo``, on each of the
        pot's repository sources that names it now, so removing the source
        hides that write even after its checkout moves or changes remote."""

        def unnoted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                r
                for r in rows
                if r.get("kind") == "repo"
                and repo not in r.get("written", ())
                and repo in _repositories_of(r)
            ]

        if not unnoted(self._load().get("sources", {}).get(pot_id, [])):
            return
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            for row in unnoted(state.get("sources", {}).get(pot_id, [])):
                row["written"] = sorted({*row.get("written", ()), repo})

    def hidden_repositories(self, *, pot_id: str) -> list[str]:
        """Repositories removed from the pot, as ``host/owner/repo``."""
        return list(self._load().get("hidden_repositories", {}).get(pot_id, []))

    # --- repo defaults ------------------------------------------------------
    def repo_default(self, *, repo: str) -> str | None:
        key = _repo_identity_key(repo)
        if not key:
            return None
        defaults = self._load().get("repo_defaults", {})
        value = defaults.get(key)
        if value is None:
            value = next(
                (
                    pot_id
                    for stored, pot_id in defaults.items()
                    if _legacy_key_identity(str(stored)) == key
                ),
                None,
            )
        return str(value) if value else None

    def set_repo_default(self, *, repo: str, pot_id: str) -> None:
        key = _repo_identity_key(repo)
        if not key:
            return
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            defaults = state.setdefault("repo_defaults", {})
            _drop_legacy_keys(defaults, key)
            defaults[key] = pot_id

    def clear_repo_default(self, *, repo: str) -> bool:
        key = _repo_identity_key(repo)
        if not key:
            return False
        with local_json_transaction(self._path, default_factory=_empty_state) as state:
            defaults = state.setdefault("repo_defaults", {})
            existed = key in defaults
            defaults.pop(key, None)
            return _drop_legacy_keys(defaults, key) or existed

    def list_repo_defaults(self) -> dict[str, str]:
        defaults = self._load().get("repo_defaults", {})
        listed: dict[str, str] = {}
        for repo, pot_id in defaults.items():
            listed.setdefault(_legacy_key_identity(str(repo)), str(pot_id))
        # A key already in canonical form wins over a legacy one for the same repo.
        for repo, pot_id in defaults.items():
            if _legacy_key_identity(str(repo)) == str(repo):
                listed[str(repo)] = str(pot_id)
        return listed


def _repo_identity_key(value: str) -> str | None:
    # Routing looks defaults up by the clone's normalized origin, so writes use
    # the canonical normalizer too. A private copy kept the URL's user and any
    # token (``git@`` in ``ssh://git@host/...``), storing keys no lookup matched.
    return repo_identity_key(value)


def _legacy_key_identity(key: str) -> str:
    # Keys saved by the old copy could start with the URL's user or token
    # (``git@github.com/acme/api``). Drop that part to get the canonical key.
    host, sep, path = key.partition("/")
    if "@" in host:
        host = host.rsplit("@", 1)[1]
    return f"{host}{sep}{path}"


def _drop_legacy_keys(defaults: dict[str, Any], key: str) -> bool:
    stale = [
        stored
        for stored in defaults
        if stored != key and _legacy_key_identity(str(stored)) == key
    ]
    for stored in stale:
        del defaults[stored]
    return bool(stale)


__all__ = ["LocalPotStore"]
