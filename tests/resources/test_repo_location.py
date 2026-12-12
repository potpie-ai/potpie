from __future__ import annotations

import pytest
from potpie_context_engine.core.repository_identity import normalize_repo_ref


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
    "value",
    (
        "https://github.com:443/acme/shop",
        "ssh://git@github.com:22/acme/shop.git",
        "org-123@github.com:acme/shop.git",
        "repo:github.com/acme/shop.git",
    ),
)
def test_spellings_of_one_remote_share_one_identity(value: str) -> None:
    assert normalize_repo_ref(value) == "github.com/acme/shop"


@pytest.mark.parametrize(
    "value", ("user:token@github.com/acme/shop", "https://user:token@github.com")
)
def test_credentials_without_a_repository_path_are_not_an_identity(
    value: str,
) -> None:
    assert normalize_repo_ref(value) is None


@pytest.mark.parametrize(
    ("value", "identity"),
    (
        ("https://github.com:22/acme/shop", "github.com:22/acme/shop"),
        ("ssh://git@github.com:443/acme/shop", "github.com:443/acme/shop"),
        ("github.com:443/acme/shop", "github.com:443/acme/shop"),
    ),
)
def test_a_port_that_is_not_the_schemes_default_is_another_endpoint(
    value: str, identity: str
) -> None:
    assert normalize_repo_ref(value) == identity
