//! Which entity a query names.
//!
//! Enforces `FND-1`, `FND-2` and `FND-4` from
//! `spec/rust-port/core-invariants.md`.

use std::collections::{BTreeSet, HashSet};

use serde_json::Value;

const MIN_POOL: usize = 100;
/// A ticket key starts with this many letters and digits, such as `ENG` in
/// `ENG-123`.
const TICKET_PREFIX: std::ops::RangeInclusive<usize> = 2..=16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    PullRequest,
    Issue,
    Ticket,
}

/// The one record that a query asks for (FND-1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactIdentity {
    pub kind: RecordKind,
    /// A number, or a ticket key in lowercase.
    value: String,
}

impl ExactIdentity {
    pub fn parse(query: &str) -> Option<Self> {
        let query = query.trim();
        let folded = query.to_ascii_lowercase();
        for kind in [RecordKind::PullRequest, RecordKind::Issue] {
            let first = named(kind, &folded)
                .next()
                .or_else(|| linked(kind, &folded).next());
            if let Some(number) = first {
                let value = number.to_owned();
                return Some(Self { kind, value });
            }
        }
        // `utf-8` is no ticket, so the prefix must be in capitals.
        let key = query.strip_prefix('#').unwrap_or(query);
        let key = key.trim_end_matches(['?', '.', '!']);
        let capitals = key.len() > 2
            && key.as_bytes()[..2].iter().all(u8::is_ascii_uppercase)
            && !key.contains(|c: char| c.is_ascii_lowercase());
        (capitals && ticket(key) == Some(key)).then(|| Self {
            kind: RecordKind::Ticket,
            value: key.to_ascii_lowercase(),
        })
    }

    /// Whether `text` names this record.
    pub fn is_in(&self, text: &str) -> bool {
        let folded = text.to_ascii_lowercase();
        let mut found = records(self.kind, &folded);
        found.any(|value| value == self.value)
    }

    /// Whether an entity is this record. Its key decides, or else what
    /// `details` say about it (FND-1).
    pub fn is_entity<'a>(&self, key: &str, details: impl IntoIterator<Item = &'a str>) -> bool {
        let folded = key.to_ascii_lowercase();
        let mut of_key = records(self.kind, &folded).peekable();
        if of_key.peek().is_some() {
            return of_key.any(|value| value == self.value);
        }
        details.into_iter().any(|text| self.is_in(text))
    }
}

/// Every record of `kind` that `text` names. `text` is in lowercase.
fn records(kind: RecordKind, text: &str) -> Box<dyn Iterator<Item = &str> + '_> {
    match kind {
        RecordKind::Ticket => Box::new(words(text).filter_map(ticket)),
        _ => Box::new(named(kind, text).chain(linked(kind, text))),
    }
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The rest of `text` from the start of each of its words.
fn words(text: &str) -> impl Iterator<Item = &str> {
    let mut inside = false;
    text.char_indices().filter_map(move |(at, c)| {
        let starts = is_word(c) && !inside;
        inside = is_word(c);
        starts.then(|| &text[at..])
    })
}

/// The number that `text` starts with, if it ends where a word ends (FND-2).
fn number(text: &str) -> Option<&str> {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let (digits, rest) = text.split_at(end);
    (!digits.is_empty() && !rest.starts_with(is_word)).then_some(digits)
}

/// The ticket key that `text` starts with.
fn ticket(text: &str) -> Option<&str> {
    let (prefix, rest) = text.split_once('-')?;
    let named = TICKET_PREFIX.contains(&prefix.len())
        && prefix.starts_with(|c: char| c.is_ascii_alphabetic())
        && prefix.bytes().all(|byte| byte.is_ascii_alphanumeric());
    let digits = number(rest).filter(|_| named)?;
    Some(&text[..prefix.len() + 1 + digits.len()])
}

/// The numbers in `PR 42`, `pull request #42`, `issue 42` and `bug #42`.
///
/// `bug 500` is prose, so a bug needs its `#`.
fn named(kind: RecordKind, text: &str) -> impl Iterator<Item = &str> {
    words(text).filter_map(move |word| {
        let rest = if kind == RecordKind::PullRequest {
            word.strip_prefix("pr").or_else(|| {
                let rest = word.strip_prefix("pull")?;
                let next = rest.trim_start();
                let spaced = next.len() < rest.len();
                next.strip_prefix("request").filter(|_| spaced)
            })
        } else {
            word.strip_prefix("issue").or_else(|| {
                let rest = word.strip_prefix("bug")?.trim_start();
                rest.starts_with('#').then_some(rest)
            })
        };
        let rest = rest?.trim_start();
        number(rest.strip_prefix('#').unwrap_or(rest).trim_start())
    })
}

/// The numbers in links such as `/pull/42` and keys such as `...:pr-42`.
fn linked(kind: RecordKind, text: &str) -> impl Iterator<Item = &str> {
    let (path, key) = match kind {
        RecordKind::PullRequest => ("/pull", ":pr"),
        _ => ("/issues", ":issue"),
    };
    let paths = after(text, path).filter_map(|rest| rest.strip_prefix('/'));
    let keys = after(text, key).filter_map(|rest| rest.strip_prefix(['/', ':', '-']));
    paths.chain(keys).filter_map(number)
}

/// What follows each `marker` in `text`.
fn after<'a>(text: &'a str, marker: &'static str) -> impl Iterator<Item = &'a str> {
    text.match_indices(marker)
        .map(move |(at, _)| &text[at + marker.len()..])
}

/// The GitHub repositories that `texts` name, as entity keys.
pub fn repositories<'a>(texts: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut add = |slug: &str| {
        let slug = slug.trim_end_matches(['.', ',', ';', ')']);
        found.insert(format!("repo:github.com/{slug}"));
    };
    let is_slug = |text: &str| {
        text.split_once('/')
            .is_some_and(|(owner, name)| !owner.is_empty() && !name.is_empty())
    };
    for text in texts {
        let text = text.to_lowercase();
        for rest in after(&text, "activity:github:") {
            let Some((slug, record)) = rest.split_once(':') else {
                continue;
            };
            let numbered = ["pr", "issue"].iter().any(|kind| {
                record
                    .strip_prefix(kind)
                    .and_then(|rest| rest.strip_prefix([':', '-']))
                    .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
            });
            if numbered && is_slug(slug) && !slug.contains(char::is_whitespace) {
                add(slug);
            }
        }
        for rest in after(&text, "repo:github.com/") {
            let ends =
                |c: char| c.is_whitespace() || matches!(c, ',' | '\'' | '"' | ']' | '}' | ':');
            let slug = rest.split(ends).next().unwrap_or_default();
            if is_slug(slug) {
                add(slug);
            }
        }
        for rest in after(&text, "github.com/") {
            let mut parts = rest.splitn(4, '/');
            let (Some(owner), Some(name), Some(kind), Some(record)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let plain = |part: &str| !part.is_empty() && !part.contains(char::is_whitespace);
            if plain(owner)
                && plain(name)
                && !name.contains('#')
                && matches!(kind, "pull" | "issues")
                && record.starts_with(|c: char| c.is_ascii_digit())
            {
                add(&format!("{owner}/{name}"));
            }
        }
    }
    found
}

/// Every text inside `value`, with the names of its fields.
pub fn texts(value: &Value) -> Vec<&str> {
    let mut found = Vec::new();
    let mut open = vec![value];
    while let Some(value) = open.pop() {
        match value {
            Value::String(text) => found.push(text.as_str()),
            Value::Array(items) => open.extend(items),
            Value::Object(fields) => {
                found.extend(fields.keys().map(String::as_str));
                open.extend(fields.values());
            }
            _ => {}
        }
    }
    found
}

/// How alike two texts are by their words, for a pot without an embedder.
pub fn word_similarity(query: &str, fact: &str) -> f64 {
    let (query, fact) = (query.to_lowercase(), fact.to_lowercase());
    let query: HashSet<&str> = query.split_whitespace().collect();
    let fact: HashSet<&str> = fact.split_whitespace().collect();
    let shared = query.intersection(&fact).count();
    if shared == 0 {
        return 0.0;
    }
    let all = query.len() + fact.len() - shared;
    (shared as f64 / all as f64).sqrt()
}

/// The words of a query, to find the texts that have all of them (RET-3).
#[derive(Debug, Clone)]
pub struct QueryWords(HashSet<String>);

impl QueryWords {
    pub fn new(query: &str) -> Self {
        Self(
            whole_words(&query.to_lowercase())
                .map(str::to_owned)
                .collect(),
        )
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    /// Whether each word of the query is a word of `text`, in any case. A query
    /// without words is in no text.
    pub fn all_in(&self, text: &str) -> bool {
        let text = text.to_lowercase();
        let mut missing: HashSet<&str> = self.0.iter().map(String::as_str).collect();
        !missing.is_empty()
            && whole_words(&text).any(|word| missing.remove(word) && missing.is_empty())
    }
}

fn whole_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|word| !word.is_empty())
}

/// How many claims a search for `limit` entities considers (FND-4).
pub const fn pool_size(limit: usize) -> usize {
    let wanted = limit.saturating_mul(10);
    if wanted > MIN_POOL {
        wanted
    } else {
        MIN_POOL
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn parse(query: &str) -> Option<(RecordKind, String)> {
        ExactIdentity::parse(query).map(|one| (one.kind, one.value))
    }

    proptest! {
        /// FND-2: a record number stops at punctuation, not inside a Unicode word.
        #[test]
        fn exact_numbers_require_a_word_boundary(number in "[0-9]{1,24}", next in any::<char>()) {
            for label in ["PR #", "issue ", "ENG-"] {
                let query = format!("{label}{number}");
                let wanted = ExactIdentity::parse(&query).unwrap();
                let text = format!("{query}{next}");
                prop_assert_eq!(wanted.is_in(&text), !(next.is_alphanumeric() || next == '_'));
            }
        }
    }

    /// RET-3: whole words in any order, so `12` is not in `123`.
    #[test]
    fn a_query_is_in_a_text_with_all_its_words() {
        let has = |query: &str, text: &str| QueryWords::new(query).all_in(text);
        assert!(has("webhook ENG-123", "eng-123: Webhook retries"));
        assert!(has("PR #12", "fix:pr-12"));
        assert!(!has("PR #12", "fix:pr-123"));
        assert!(!has("ENG-123 billing", "ENG-123: webhooks"));
        assert!(has("café café", "Das CAFÉ"));
        assert!(!has("get_user", "get user"));
        assert!(!has("?!", "?!"));
        assert!(!has("", ""));
    }

    /// FND-1.
    #[test]
    fn a_query_names_a_record_only_in_a_known_form() {
        use RecordKind::{Issue, PullRequest, Ticket};
        for (query, kind, value) in [
            ("PR 42", PullRequest, "42"),
            ("what did pull  request #42 change?", PullRequest, "42"),
            ("https://github.com/a/b/pull/42/files", PullRequest, "42"),
            ("https://github.com/a/pull/pull/42", PullRequest, "42"),
            ("activity:github:a/b:pr-42", PullRequest, "42"),
            ("issue 7 and PR 8", PullRequest, "8"),
            ("issue#7", Issue, "7"),
            ("Bug #7", Issue, "7"),
            ("x:issue:7", Issue, "7"),
            (" #ENG-123?! ", Ticket, "eng-123"),
            ("A1-2 PR3", PullRequest, "3"),
        ] {
            assert_eq!(parse(query), Some((kind, value.to_owned())), "{query}");
        }
        for query in [
            "",
            "bug 500",
            "PR 42a",
            "PR 42_1",
            "xpr 42",
            "pullrequest 42",
            "utf-8",
            "Eng-123",
            "A1-2",
            "ENG-123 fails",
            "ENG-",
            "ABCDEFGHIJKLMNOPQ-1",
            "É-1",
            "PR ☕",
        ] {
            assert_eq!(parse(query), None, "{query}");
        }
    }

    /// FND-1 and FND-2.
    #[test]
    fn the_key_of_an_entity_decides_before_its_details() {
        let wanted = ExactIdentity::parse("PR 107").unwrap();
        assert!(wanted.is_entity("activity:github:a/b:pr-107", []));
        assert!(!wanted.is_entity("activity:github:a/b:pr-1073", ["Reverts PR 107"]));
        assert!(!wanted.is_entity("activity:github:a/b:pr-1070", []));
        assert!(wanted.is_entity("activity:x", ["https://github.com/a/b/pull/107"]));
        assert!(!wanted.is_entity("activity:x", ["https://github.com/a/b/pull/1071"]));
        // An issue in the key says nothing about a pull request.
        assert!(wanted.is_entity("activity:github:a/b:issue-9", ["PR #107"]));

        let ticket = ExactIdentity::parse("ENG-12").unwrap();
        assert!(ticket.is_entity("activity:jira:eng-12", []));
        assert!(!ticket.is_entity("activity:jira:eng-123", ["ENG-12"]));
    }

    #[test]
    fn repositories_are_named_by_keys_and_links() {
        let named = repositories([
            "activity:github:Acme/web:pr-1",
            "see https://github.com/acme/api/issues/3, or repo:github.com/acme/web.",
            "https://github.com/acme/none and activity:github:acme/none:commit-1",
        ]);
        let expected = ["repo:github.com/acme/api", "repo:github.com/acme/web"];
        assert_eq!(named, expected.map(str::to_owned).into());
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// FND-4, for every limit, without overflow.
    #[kani::proof]
    fn the_pool_holds_ten_claims_for_each_entity() {
        let limit: usize = kani::any();
        let expected = (limit as u128 * 10).clamp(100, usize::MAX as u128);
        assert!(pool_size(limit) as u128 == expected);
    }
}
