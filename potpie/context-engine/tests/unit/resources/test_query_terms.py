from __future__ import annotations

from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
    fts_match_expression,
    query_terms,
    term_coverage,
)


def test_a_repeated_term_counts_once_in_coverage():
    # FTS5 folds case, so "Redis redis" is one term to the index; counting it
    # twice would score a chunk that only mentions failover at 1/3, not 1/2.
    assert query_terms("Redis redis failover") == ("Redis", "failover")
    assert (
        term_coverage("the failover runbook", query_terms("Redis redis failover"))
        == 0.5
    )


def test_a_repeated_term_is_searched_once():
    assert fts_match_expression("deploy deploy DEPLOY") == '"deploy"*'


def test_coverage_only_counts_the_terms_the_expression_searched():
    words = [f"term{i:03d}" for i in range(80)]
    query = " ".join(words)
    searched = fts_match_expression(query).split(" OR ")
    assert len(searched) == len(query_terms(query)) == 64
    # a chunk holding every searched term is fully covered, not 64/80
    chunk = " ".join(words[:64])
    assert term_coverage(chunk, query_terms(query)) == 1.0
