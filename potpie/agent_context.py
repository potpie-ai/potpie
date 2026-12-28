"""Potpie agent-context composition over graph, pot, and skill services.

This is the public four-tool surface. ``resolve``/``search``/``record`` delegate
to ``GraphService``; ``status`` is the only composite — it joins graph status,
pot/source status, open graph-quality findings and a ``SkillManager`` nudge into
one ``StatusReport``.

The agent-facing door is also where an unset intent is filled: ``resolve``
infers it from the task text and ``search`` asks for the definition intent when
the query names an acronym. The graph service's internal callers pick their own
includes and never see that heuristic.

The root local-runtime composition binds here. The standalone Context Engine
HTTP surface owns its own delivery composition and must not import this root
composition or define new agent tools through it.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TypeVar

from potpie_context_engine.core.agent_context_port import (
    includes_for_request,
    infer_context_intent,
    normalize_context_intent,
    normalize_context_values,
)
from potpie_context_engine.core.agent_envelope import AgentEnvelope
from potpie_context_engine.core.definition_query import definition_subject
from potpie_context_engine.core.errors import (
    CapabilityNotImplemented,
    PotArchived,
    PotNotFound,
)
from potpie_context_engine.core.ports.agent_context import (
    RecordReceipt,
    RecordRequest,
    ResolveRequest,
    SearchRequest,
    StatusReport,
    StatusRequest,
)
from potpie_context_engine.core.ports.graph_service import GraphService
from potpie_context_engine.core.repository_identity import repo_identity_key
from potpie_context_engine.domain.git_probe import current_git_remote
from potpie.pots.contracts import (
    PotManagementService,
)
from potpie.pots.resolution import (
    ARCHIVED_POT_NEXT_ACTION,
    archived_pot_message,
    match_pot_ref,
)
from potpie.skills.contracts import SkillManager

_RequestT = TypeVar("_RequestT", ResolveRequest, SearchRequest)

#: Intents whose work is usually in the code, so ``search.code=auto`` searches it.
CODE_INTENTS = frozenset({"feature", "debugging", "refactor", "test", "review"})
_CODE_LIKE = re.compile(r"[\w./:#-]+")
_CODE_MARK = re.compile(r"[_/]|\.\w|[a-z][A-Z]|::|\(\)")

QUALITY_SUMMARY_LIMIT = 20
LOW_CONFIDENCE_THRESHOLD = 0.5


@dataclass(slots=True)
class AgentContextService:
    """The 4-tool agent contract, composed over the three services.

    ``resolve``, ``search`` and ``record`` need only the graph service. An
    embedding host, which keeps pots and skills itself, builds this door with
    :meth:`for_graph_runtime`; ``status`` then refuses, because pot status is
    the host's own answer (``host.pot_status``).
    """

    graph: GraphService
    pots: PotManagementService | None = None
    skills: SkillManager | None = None
    profile: str = "local"
    workbench: Any = None
    """Optional graph workbench used to report open graph-quality findings.

    The backend's analytics projection only knows counts, so without it
    ``status`` reports a healthy graph however many findings ``graph quality``
    has open. When it is wired, status asks the same summary question the
    quality command asks."""
    daemon: Any = None
    """Optional local daemon service whose ``status()`` reports ``daemon_up``.

    Without it, status reports the daemon as down rather than guessing."""
    settings: Any = None
    """Resolves the ``search.*`` settings: ``resolve(key, pot_id=...)`` returns
    a ``value`` and its ``source``. Without it code is searched only when a request asks."""

    @classmethod
    def for_graph_runtime(
        cls, runtime: Any, *, profile: str = "managed"
    ) -> AgentContextService:
        """The agent door over one graph runtime, with no pot or skill service.

        This is ``EngineServices.agent_context`` for an embedding host:
        ``runtime`` is the ``GraphRuntime`` from ``build_graph_runtime``.
        """

        return cls(
            graph=runtime.graph,
            pots=None,
            skills=None,
            profile=profile,
            workbench=runtime.workbench,
        )

    def resolve(self, request: ResolveRequest) -> AgentEnvelope:
        request = _with_document_includes(_with_effective_intent(request))
        return self.graph.resolve(
            self._with_code_plan(request, request.task, "search.code.resolve_max_share")
        )

    def search(self, request: SearchRequest) -> AgentEnvelope:
        explicit = (request.intent or "").strip()
        intent = explicit or (
            "definition" if definition_subject(request.query) else "unknown"
        )
        request = _with_document_includes(
            _with_intent(request, intent, explicit=bool(explicit))
        )
        return self.graph.search(
            self._with_code_plan(request, request.query, "search.code.max_share")
        )

    def _setting(self, key: str, pot_id: str) -> str | None:
        if self.settings is None:
            return None
        return self.settings.resolve(key, pot_id=pot_id).value

    def _with_code_plan(self, request: _RequestT, query: str | None, share_key: str):
        """Decide whether ``code`` runs, which checkouts it reads, and how it merges.

        An explicit ``code`` flag wins, then ``code`` named in ``include``, then
        the ``search.code`` setting (pot, env, global, default). The decision
        and its reason ride in ``metadata.sources`` so nobody has to guess why
        code did or did not appear.
        """
        include = tuple(request.include)
        named = "code" in normalize_context_values(include)
        if request.code is not None:
            enabled, reason = request.code, "request"
        elif named:
            enabled, reason = True, "include"
        else:
            mode = self._setting("search.code", request.pot_id) or "off"
            source = (
                self.settings.resolve("search.code", pot_id=request.pot_id).source
                if self.settings is not None
                else "default"
            )
            if mode == "auto":
                enabled = request.intent in CODE_INTENTS or _looks_like_code(query)
                reason = (
                    f"auto:{'intent' if request.intent in CODE_INTENTS else 'query'}"
                )
                if not enabled:
                    reason = "auto:no_match"
            else:
                enabled, reason = mode == "on", source
        families = includes_for_request(request.intent, list(include), [])
        if enabled and "code" not in families:
            include = (*families, "code")
        elif not enabled and named:
            include = tuple(f for f in families if f != "code")
        roots = self._code_roots(request.pot_id, request.code_roots) if enabled else ()
        code_source: dict[str, Any] = {"enabled": enabled, "reason": reason}
        if enabled:
            code_source["roots"] = len(roots)
        metadata: dict[str, Any] = {
            **dict(request.metadata),
            "sources": {"code": code_source},
        }
        if enabled:
            share = self._setting(share_key, request.pot_id)
            metadata["family_max_share"] = {"code": float(share or 0.33)}
        fusion = self._setting("search.fusion", request.pot_id)
        if fusion and fusion != "score":
            metadata["fusion"] = fusion
        return dataclasses.replace(
            request, include=include, code_roots=roots, metadata=metadata
        )

    def _code_roots(self, pot_id: str, candidates: tuple[str, ...]) -> tuple[str, ...]:
        """Checkouts of this pot's registered repos, and nothing else.

        A source registered by path is searched where it is. A source
        registered by remote is searched only in a candidate checkout (the
        caller's working tree) whose ``origin`` is that remote.
        """
        if self.pots is None:
            return ()
        sources = [s for s in self.pots.list_sources(pot_id=pot_id) if s.kind == "repo"]
        allowed = {repo_identity_key(s.location or "") for s in sources} - {None}
        roots = [
            s.location
            for s in sources
            if s.location
            and Path(s.location).is_absolute()
            and Path(s.location).is_dir()
        ]
        for candidate in candidates:
            path = Path(candidate)
            if not path.is_dir():
                continue
            keys = {repo_identity_key(str(path)), current_git_remote(path)}
            if keys & allowed:
                roots.append(str(path.resolve()))
        return tuple(dict.fromkeys(roots))

    def record(self, request: RecordRequest) -> RecordReceipt:
        return self.graph.record(request)

    def status(self, request: StatusRequest) -> StatusReport:
        if self.pots is None:
            raise CapabilityNotImplemented(
                "agent_context.status",
                detail="this host keeps pots itself and reports their status",
                recommended_next_action=(
                    "ask the host for pot status ('host.pot_status')"
                ),
            )
        # Strip only to spot a blank ref: names match exactly, so " shop " and
        # "shop" can be two different pots.
        ref = request.pot_id if (request.pot_id or "").strip() else None
        pot = _live_pot(self.pots, ref) if ref else None
        agg = self.pots.aggregate_status(pot_id=pot.pot_id if pot else None)
        # Name the pot whose sources and counts this reports, which is not
        # the active pot when the request names another one.
        pot = pot or agg.active_pot
        pot_id = pot.pot_id if pot else ""
        data_plane = self.graph.data_plane_status(pot_id) if pot_id else None
        nudge = (
            self.skills.nudge(agent=request.harness)
            if request.harness and self.skills is not None
            else None
        )
        backend_ready = bool(data_plane and data_plane.backend_ready)
        quality = quality_block(
            dict(data_plane.quality) if data_plane is not None else {},
            summary=_workbench_quality_summary(self.workbench, pot_id=pot_id),
        )
        return StatusReport(
            pot_id=pot_id,
            profile=self.profile,
            daemon_up=_daemon_up(self.daemon),
            active_pot=pot.name if pot else None,
            backend_ready=backend_ready,
            data_plane=_data_plane_dict(data_plane, quality=quality),
            pot_summary={
                "pot_count": agg.pot_count,
                "sources": [s.name for s in agg.sources],
            },
            skills=nudge,
            recommended_next_action=status_next_action(
                has_pot=pot is not None,
                backend_ready=backend_ready,
                quality=quality,
            ),
            metadata={"intent": normalize_context_intent(request.intent)},
        )


def _live_pot(pots: PotManagementService, ref: str) -> Any:
    """The live pot ``ref`` names, refusing a missing or archived one."""
    live, archived = match_pot_ref(pots.list_pots(), ref)
    if archived is not None:
        raise PotArchived(
            archived_pot_message(archived, verb="be reported on"),
            recommended_next_action=ARCHIVED_POT_NEXT_ACTION,
        )
    if live is None:
        raise PotNotFound(f"No pot matching '{ref}'.")
    return live


def _looks_like_code(query: str | None) -> bool:
    """One identifier or path, such as ``retry_budget`` or ``refunds/retry.py``."""
    text = (query or "").strip()
    return bool(_CODE_LIKE.fullmatch(text) and _CODE_MARK.search(text))


def _with_document_includes(request: _RequestT) -> _RequestT:
    include = _document_includes(request.include)
    if include == tuple(request.include):
        return request
    return dataclasses.replace(request, include=include)


def _document_includes(include: tuple[str, ...]) -> tuple[str, ...]:
    """The agent-facing ``docs`` filter searches section summaries *and* text.

    ``docs`` alone answers from agent-written section summaries, so a phrase
    that appears in a document but in no summary was unreachable through it.
    Adding ``resources`` reaches the chunk text itself. Named graph views keep
    their precise summary/passage split, and an explicit ``resources``-only
    request stays text-only.
    """
    normalized = tuple(normalize_context_values(include))
    if "docs" in normalized and "resources" not in normalized:
        return (*normalized, "resources")
    return tuple(include)


def _with_effective_intent(request: ResolveRequest) -> ResolveRequest:
    """Fill an unset intent from the task text, and say which happened.

    An explicit intent passes through untouched; an unset or blank one is
    inferred from the task (``infer_context_intent``). Either way the envelope
    metadata carries ``intent_source``, so an agent that sees ``inferred`` next
    to a surprising intent knows to name one.

    This lives on the agent-facing door rather than in ``GraphService.resolve``
    on purpose: internal callers of the graph service (graph reads, the
    reconciliation tools) pick their own includes and must not have their
    family set moved by a heuristic over the query text.
    """
    explicit = (request.intent or "").strip()
    intent = explicit or infer_context_intent(request.task)
    return _with_intent(request, intent, explicit=bool(explicit))


def _with_intent(request, intent: str, *, explicit: bool):
    return dataclasses.replace(
        request,
        intent=intent,
        metadata={
            **dict(request.metadata),
            "intent_source": "explicit" if explicit else "inferred",
        },
    )


def _data_plane_dict(dp, *, quality: Mapping[str, Any] | None = None) -> dict:
    if dp is None:
        return {}
    return {
        "backend_profile": dp.backend_profile,
        "backend_ready": dp.backend_ready,
        "reader_backed_includes": list(dp.reader_backed_includes),
        "counts": dict(dp.counts),
        "freshness": dict(dp.freshness),
        "quality": dict(quality if quality is not None else dp.quality),
    }


@dataclass(frozen=True, slots=True)
class QualitySummaryUnavailable:
    """The quality summary could not be read; ``detail`` says why."""

    detail: str


def _daemon_up(daemon: Any) -> bool:
    """Whether the local daemon runs; an unreadable lock file counts as down.

    The pot and graph reads have already answered by now, so a local
    filesystem error here should not cost the caller the whole report.
    """
    if daemon is None:
        return False
    try:
        return bool(daemon.status().get("up"))
    except OSError:
        return False


def _workbench_quality_summary(workbench: Any, *, pot_id: str):
    """Ask the workbench for its quality summary, or report why it could not."""
    report = getattr(workbench, "quality", None) if workbench is not None else None
    if report is None or not pot_id:
        return None
    try:
        return report(
            pot_id=pot_id,
            report="summary",
            subgraph=None,
            limit=QUALITY_SUMMARY_LIMIT,
            confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
        )
    except CapabilityNotImplemented as exc:
        return QualitySummaryUnavailable(detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - status must survive a bad probe
        return QualitySummaryUnavailable(detail=f"quality summary unavailable: {exc}")


def quality_block(base: Mapping[str, Any], *, summary: Any = None) -> dict[str, Any]:
    """Join the backend's quality projection with the open quality findings.

    ``summary`` is a graph-quality summary result (anything with ``to_dict``),
    a :class:`QualitySummaryUnavailable`, or ``None`` when no summary was asked
    for. Shared by this service and the CLI's ``status`` so both report the
    same block.
    """
    block: dict[str, Any] = dict(base)
    if summary is None:
        return block
    if isinstance(summary, QualitySummaryUnavailable):
        return {**block, "findings_status": "unavailable", "detail": summary.detail}
    body = summary.to_dict()
    metrics = dict(body.get("metrics") or {})
    return {
        **block,
        "status": body.get("status") or block.get("status"),
        "findings_status": body.get("status"),
        "source": "quality_summary",
        "open_findings": int(
            metrics.get("total_findings") or body.get("finding_count") or 0
        ),
        "quality_counts": dict(metrics.get("quality_counts") or {}),
    }


def status_next_action(
    *,
    has_pot: bool,
    backend_ready: bool,
    quality: Mapping[str, Any] | None = None,
) -> str:
    """The one next step ``status`` recommends, naming open findings first."""
    if not has_pot:
        return "Run 'potpie setup' to create and activate a pot."
    if not backend_ready:
        return "Backend not ready — run 'potpie backend doctor'."
    if quality and int(quality.get("open_findings") or 0) > 0:
        return (
            f"{quality['open_findings']} open graph quality finding(s) — run "
            "'potpie graph quality summary --json'."
        )
    return "Run 'potpie resolve \"<task>\"' to pull context for your work."


__all__ = [
    "AgentContextService",
    "QualitySummaryUnavailable",
    "quality_block",
    "status_next_action",
]
