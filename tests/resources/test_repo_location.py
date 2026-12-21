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


def test_normalize_repo_ref_strips_git_suffix_before_trailing_slash() -> None:
    assert (
        normalize_repo_ref("https://github.com/potpie-ai/potpie.git/")
        == "github.com/potpie-ai/potpie"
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


@pytest.mark.parametrize(
    ("origin", "stored"),
    [
        # A port makes the bare key ambiguous, so the scheme is kept (and
        # credentials are not).
        ("ssh://git@git.example.com:443/o/r.git", "ssh://git.example.com:443/o/r"),
        (
            "https://u:tok@git.example.com:8443/o/r.git",
            "https://git.example.com:8443/o/r",
        ),
        # Without a port the canonical key is unambiguous and stays as before.
        ("https://github.com/acme/shop.git", "github.com/acme/shop"),
        ("git@github.com:acme/shop.git", "github.com/acme/shop"),
    ],
)
def test_registering_the_current_checkout_keeps_the_scheme_when_a_port_is_set(
    monkeypatch, tmp_path, origin: str, stored: str
) -> None:
    from potpie.cli import repo_location
    from potpie_context_engine.core.repository_identity import repo_ref_matches

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repo_location, "run_git_probe", lambda *_a, **_k: origin)

    assert repo_location.resolve_repo_location(".") == stored
    # A registered ``ssh://host:443`` checkout never matches an HTTPS clone.
    https_443 = repo_location.repo_ref_spellings("https://git.example.com:443/o/r")
    assert not repo_ref_matches(stored, https_443)
