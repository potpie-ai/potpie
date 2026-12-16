from __future__ import annotations

import pytest
from potpie_context_engine.core.repository_identity import (
    normalize_repo_ref as engine_normalize_repo_ref,
)

from potpie.cli.repo_location import normalize_repo_ref


def test_normalize_repo_ref_strips_url_credentials() -> None:
    assert (
        normalize_repo_ref("https://user:token@github.com/potpie-ai/potpie.git")
        == "github.com/potpie-ai/potpie"
    )


def test_normalize_repo_ref_keeps_port_without_credentials() -> None:
    assert (
        normalize_repo_ref("https://user:token@git.example.com:8443/acme/repo.git")
        == "git.example.com:8443/acme/repo"
    )


@pytest.mark.parametrize(
    "remote",
    [
        "https://github.com/acme/shop.git/",
        "https://github.com/acme/shop.git///",
        "git@github.com:acme/shop.git/",
    ],
)
def test_normalize_repo_ref_strips_git_suffix_before_trailing_slash(
    remote: str,
) -> None:
    assert normalize_repo_ref(remote) == "github.com/acme/shop"
    assert normalize_repo_ref(remote) == engine_normalize_repo_ref(remote)
