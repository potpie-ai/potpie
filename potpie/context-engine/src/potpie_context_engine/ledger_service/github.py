"""Read merge history using one repository-scoped GitHub App installation token."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated

import httpx
from pydantic import AwareDatetime, BaseModel, Field

from potpie_context_engine.ledger_service.store import Binding, ScanJob


class MergedPR(BaseModel):
    id: Annotated[int, Field(strict=True, gt=0)]
    number: Annotated[int, Field(strict=True, gt=0)]
    merged_at: AwareDatetime


def repository_name(repo: dict) -> str:
    name = repo.get("full_name")
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name
    ):
        raise ValueError("invalid repository name")
    return name


def merge_event(source: str, name: str, pr: MergedPR) -> dict:
    return {
        "event_id": f"{source}:pr:{pr.id}:merge",
        "kind": "pr.merged",
        "provider": "github",
        "source_id": source,
        "occurred_at": pr.merged_at.isoformat(),
        "payload": {
            "repository": name,
            "pr_id": pr.id,
            "number": pr.number,
            "citation": f"https://github.com/{name}/pull/{pr.number}",
        },
    }


class WithdrawnGrant(Exception):
    """The authenticated installation no longer exposes the selected public repo."""


class RateLimit(Exception):
    def __init__(self, until: datetime):
        self.until = until
        super().__init__("GitHub rate limit")


def check_response(response: httpx.Response) -> None:
    if response.status_code in (403, 429):
        remaining = response.headers.get("x-ratelimit-remaining")
        retry = response.headers.get("retry-after", "")
        primary = remaining == "0"
        secondary = "secondary rate limit" in response.text.lower()
        if primary or retry or secondary or response.status_code == 429:
            now = datetime.now(UTC)
            waits = []
            if retry.isdigit():
                waits.append(int(retry))
            reset = response.headers.get("x-ratelimit-reset", "")
            if primary and reset.isdigit():
                waits.append(int(reset) - int(now.timestamp()))
            raise RateLimit(now + timedelta(seconds=max(1, max(waits, default=60))))
    response.raise_for_status()


def _repository_grant_rejected(response: httpx.Response) -> bool:
    # The request names one repository. A generic 422 or a permission error
    # cannot establish that the installation lost its grant to that repository.
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    message = str(body.get("message", "")).strip().lower().rstrip(".")
    if message == (
        "there is at least one repository that does not exist or "
        "is not accessible to the parent installation"
    ):
        return True
    errors = body.get("errors")
    return isinstance(errors, list) and any(
        isinstance(error, dict)
        and error.get("field") in ("repository_ids", "repositories")
        and error.get("code") == "missing_resource"
        for error in errors
    )


@dataclass(frozen=True)
class ProviderPage:
    events: list[dict]
    more: bool


class GitHubCollector:
    def __init__(
        self, http: httpx.AsyncClient, binding: Binding, app_id: str, private_key: str
    ):
        self.http = http
        self.source = binding.source
        self.repository_id = int(binding.source.removeprefix("github:"))
        self.installation_id = int(binding.account.removeprefix("github:"))
        self.app_id = app_id
        self.private_key = private_key
        self._token = ""
        self._expires = datetime.min.replace(tzinfo=UTC)

    async def _authorization(self):
        import jwt

        now = datetime.now(UTC)
        if now + timedelta(minutes=2) >= self._expires:
            signed = jwt.encode(
                {
                    "iat": now - timedelta(seconds=60),
                    "exp": now + timedelta(minutes=9),
                    "iss": self.app_id,
                },
                self.private_key,
                algorithm="RS256",
            )
            result = await self.http.post(
                f"/app/installations/{self.installation_id}/access_tokens",
                headers={"Authorization": f"Bearer {signed}"},
                json={
                    "repository_ids": [self.repository_id],
                    "permissions": {"pull_requests": "read"},
                },
            )
            if result.status_code == 404:
                # GitHub authenticated the App but cannot find this installation for it.
                raise WithdrawnGrant()
            if result.status_code == 422 and _repository_grant_rejected(result):
                raise WithdrawnGrant()
            check_response(result)
            grant = result.json()
            self._token = grant["token"]
            self._expires = datetime.fromisoformat(grant["expires_at"])
        return {"Authorization": f"Bearer {self._token}"}

    async def _get(self, path, params, headers):
        response = await self.http.get(path, params=params, headers=headers)
        if response.status_code == 401:
            self._expires = datetime.min.replace(tzinfo=UTC)
        check_response(response)
        return response

    async def fetch_page(self, job: ScanJob) -> ProviderPage:
        headers = await self._authorization()
        # Public GitHub endpoints alone cannot prove an installation still grants access.
        grant = await self._get("/installation/repositories", {"per_page": 1}, headers)
        listing = grant.json()
        repos = listing["repositories"]
        if not isinstance(repos, list):
            raise ValueError("invalid installation response")
        if not repos:
            raise WithdrawnGrant()
        if (
            listing["total_count"] != 1
            or len(repos) != 1
            or repos[0]["id"] != self.repository_id
        ):
            raise ValueError(
                "installation token was not scoped to the requested repository"
            )
        repo = repos[0]
        if repo["private"] is not False or repo.get("visibility", "public") != "public":
            raise WithdrawnGrant()
        name = repository_name(repo)
        result = await self._get(
            f"/repos/{name}/pulls",
            {
                "state": "closed",
                "sort": "updated",
                "direction": "desc",
                "per_page": 100,
                "page": job.page,
            },
            headers,
        )
        floor = job.history_from
        if job.kind == "follow":
            floor = max(floor, job.watermark - timedelta(minutes=10))
        rows = result.json()
        if not isinstance(rows, list):
            raise ValueError("expected a pull request page")
        events = []
        for row in rows:
            # A transfer or rename between the authorization check and the list request
            # must never turn another repository's PR into evidence for this binding.
            base = row["base"]["repo"]
            if base["id"] != self.repository_id:
                raise ValueError("repository identity changed during scan")
            if (
                base["private"] is not False
                or base.get("visibility", "public") != "public"
            ):
                raise WithdrawnGrant()
            if datetime.fromisoformat(row["updated_at"]) < floor:
                return ProviderPage(events, False)
            if row["merged_at"] is not None:
                pr = MergedPR.model_validate(row)
                if pr.merged_at >= job.history_from:
                    events.append(merge_event(self.source, repository_name(base), pr))
        # Only use the presence of a next page. Credentials always go to the fixed GitHub API.
        return ProviderPage(events, "next" in result.links)
