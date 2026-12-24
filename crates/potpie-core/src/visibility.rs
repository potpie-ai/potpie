//! Which sources know a record, and which records a reader may see.
//!
//! Enforces `VIS-1` to `VIS-3` from `spec/rust-port/core-invariants.md`. A pot
//! can be filled from several repositories, or from other sources that a host
//! numbers. Every entity and claim keeps the sources that wrote it, and a host
//! says for each request which of them the reader may see.

use std::collections::BTreeMap;

use serde_json::Value;
use thiserror::Error;

use crate::repository::RepositoryIdentity;

pub const REPOSITORIES: &str = "prov_repositories";
pub const SOURCES: &str = "prov_sources";
/// Marks what is known outside of all sources, such as a person's own note.
/// No repository is written in upper case.
const NO_SOURCE: &str = "NONE";
/// The most sources of one kind that a host can allow.
pub const MAX_ALLOWED: usize = 10_000;

type Properties = BTreeMap<String, Value>;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VisibilityError {
    #[error("a source ID must be a positive integer")]
    SourceId,
    #[error("{0:?} does not name a repository")]
    Repository(String),
    #[error("a reader can be allowed at most {MAX_ALLOWED} sources of one kind")]
    TooMany,
}

/// Everything, or only some values.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Limit<T> {
    All,
    /// Sorted, each once.
    Only(Vec<T>),
}

impl<T: Ord> Limit<T> {
    fn only(mut values: Vec<T>) -> Self {
        values.sort_unstable();
        values.dedup();
        Self::Only(values)
    }

    fn allows<Q: Ord + ?Sized>(&self, value: &Q) -> bool
    where
        T: std::borrow::Borrow<Q>,
    {
        match self {
            Self::All => true,
            Self::Only(values) => values
                .binary_search_by(|one| one.borrow().cmp(value))
                .is_ok(),
        }
    }

    /// What both allow (VIS-3).
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::All, limit) | (limit, Self::All) => limit,
            (Self::Only(mut values), other) => {
                values.retain(|value| other.allows(value));
                Self::Only(values)
            }
        }
    }
}

/// The sources that a reader may see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allowed {
    ids: Limit<i64>,
    repositories: Limit<String>,
    /// Removed from the pot, whatever else is allowed.
    hidden: Vec<String>,
}

/// An [`Allowed`] as the parameters of a query (`VIS-9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllowedParts<'a> {
    /// The allowed source IDs, sorted. Every ID if it is nothing.
    pub ids: Option<&'a [i64]>,
    /// The allowed repositories, sorted. Every repository if it is nothing.
    pub repositories: Option<&'a [String]>,
    /// Repositories that are hidden, whatever else is allowed.
    pub hidden: &'a [String],
}

impl Allowed {
    /// The lists that a store sends with a query, so that it filters where the
    /// records are. Together with [`known_by`] they decide `VIS-2`.
    pub fn parts(&self) -> AllowedParts<'_> {
        fn listed<T>(limit: &Limit<T>) -> Option<&[T]> {
            match limit {
                Limit::All => None,
                Limit::Only(values) => Some(values),
            }
        }
        AllowedParts {
            ids: listed(&self.ids),
            repositories: listed(&self.repositories),
            hidden: &self.hidden,
        }
    }

    /// Only these sources. Two empty lists allow no source.
    pub fn only(ids: Vec<i64>, repositories: &[String]) -> Result<Self, VisibilityError> {
        if ids.len() > MAX_ALLOWED {
            return Err(VisibilityError::TooMany);
        }
        if ids.iter().any(|&id| id <= 0) {
            return Err(VisibilityError::SourceId);
        }
        Ok(Self {
            ids: Limit::only(ids),
            repositories: Limit::only(names(repositories)?),
            hidden: Vec::new(),
        })
    }

    /// Everything but these repositories.
    pub fn except(repositories: &[String]) -> Result<Self, VisibilityError> {
        let mut hidden = names(repositories)?;
        hidden.sort_unstable();
        Ok(Self {
            ids: Limit::All,
            repositories: Limit::All,
            hidden,
        })
    }

    /// What both allow (VIS-3).
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        let mut hidden = self.hidden;
        hidden.extend(other.hidden);
        hidden.sort_unstable();
        hidden.dedup();
        Self {
            ids: self.ids.and(other.ids),
            repositories: self.repositories.and(other.repositories),
            hidden,
        }
    }

    fn allows_repository(&self, name: &str) -> bool {
        let is_hidden = self
            .hidden
            .binary_search_by(|one| one.as_str().cmp(name))
            .is_ok();
        !is_hidden && self.repositories.allows(name)
    }

    /// Whether a reader sees a record with these properties (VIS-2).
    pub fn shows(&self, properties: &Properties) -> bool {
        match known_by(properties) {
            None => false,
            Some(known) => known.elsewhere || self.allows_all(&known),
        }
    }

    /// Whether only allowed sources ever knew the record. This is stricter
    /// than [`Self::shows`], which also accepts what is known elsewhere.
    pub fn knows_all(&self, properties: &Properties) -> bool {
        known_by(properties).is_some_and(|known| self.allows_all(&known))
    }

    fn allows_all(&self, known: &Known<'_>) -> bool {
        known.ids.iter().all(|id| self.ids.allows(id))
            && known
                .repositories
                .iter()
                .all(|name| self.allows_repository(name))
    }

    /// Whether a reader sees what `origin` planned.
    pub fn shows_origin(&self, origin: &Origin) -> bool {
        origin.source_id.is_none_or(|id| self.ids.allows(&id))
            && origin
                .repository
                .as_deref()
                .is_none_or(|name| self.allows_repository(name))
    }
}

/// The names by which stored records can know these repositories.
fn names(repositories: &[String]) -> Result<Vec<String>, VisibilityError> {
    if repositories.len() > MAX_ALLOWED {
        return Err(VisibilityError::TooMany);
    }
    let mut names = Vec::with_capacity(repositories.len());
    for text in repositories {
        let one = RepositoryIdentity::parse(text);
        let one = one.ok_or_else(|| VisibilityError::Repository(text.clone()))?;
        names.extend(one.spellings().map(str::to_owned));
    }
    Ok(names)
}

/// The sources that a record keeps.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Known<'a> {
    pub ids: Vec<i64>,
    pub repositories: Vec<std::borrow::Cow<'a, str>>,
    /// Also known outside of all sources.
    pub elsewhere: bool,
}

/// Reads the sources of a record, or nothing if they cannot be read. A record
/// that cannot be read is hidden from every restricted reader.
///
/// Some older stores kept a list as its JSON text. A store that filters in a
/// query therefore writes these fields beside the record, and does not compare
/// the raw properties (`VIS-9`).
pub fn known_by(properties: &Properties) -> Option<Known<'_>> {
    let mut known = Known::default();
    let parsed;
    match properties.get(SOURCES) {
        None | Some(Value::Null) => {}
        Some(Value::Array(ids)) => {
            known.ids = ids.iter().map(Value::as_i64).collect::<Option<_>>()?;
        }
        Some(Value::String(text)) => known.ids = serde_json::from_str(text).ok()?,
        Some(_) => return None,
    }
    match properties.get(REPOSITORIES) {
        None | Some(Value::Null) => {}
        Some(Value::Array(names)) => {
            let names = names.iter().map(|name| Some(name.as_str()?.into()));
            known.repositories = names.collect::<Option<_>>()?;
        }
        Some(Value::String(text)) => {
            parsed = serde_json::from_str::<Vec<String>>(text).ok()?;
            known.repositories = parsed.into_iter().map(Into::into).collect();
        }
        Some(_) => return None,
    }
    known.repositories.retain(|name| {
        known.elsewhere |= name == NO_SOURCE;
        name != NO_SOURCE
    });
    Some(known)
}

/// Where a write comes from.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Origin {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repository: Option<String>,
}

impl Origin {
    pub fn new(source_id: Option<i64>, repository: Option<&str>) -> Result<Self, VisibilityError> {
        if source_id.is_some_and(|id| id <= 0) {
            return Err(VisibilityError::SourceId);
        }
        let repository = match repository {
            None => None,
            Some(text) => {
                let one = RepositoryIdentity::parse(text);
                let one = one.ok_or_else(|| VisibilityError::Repository(text.to_owned()))?;
                Some(one.key().to_owned())
            }
        };
        Ok(Self {
            source_id,
            repository,
        })
    }

    /// Adds this origin to a record that a write is about to change (VIS-1).
    /// `stored` has the properties that the record has now, if there is one.
    pub fn mark(&self, written: &mut Properties, stored: Option<&Properties>) {
        let old = stored.map(known_by);
        let Some(known) = old.unwrap_or_else(|| Some(Known::default())) else {
            // Nobody can read who knows it, so it stays as it is.
            for name in [SOURCES, REPOSITORIES] {
                written.remove(name);
                let value = stored.and_then(|stored| stored.get(name));
                written.extend(value.map(|value| (name.to_owned(), value.clone())));
            }
            return;
        };
        let is_older = stored.is_some()
            && known.ids.is_empty()
            && known.repositories.is_empty()
            && !known.elsewhere;
        let is_nowhere = self.source_id.is_none() && self.repository.is_none();
        let mut ids = known.ids;
        ids.extend(self.source_id);
        ids.sort_unstable();
        ids.dedup();
        let mut names: Vec<String> = known
            .repositories
            .into_iter()
            .map(std::borrow::Cow::into_owned)
            .collect();
        names.extend(self.repository.clone());
        if known.elsewhere || is_older || is_nowhere {
            names.push(NO_SOURCE.to_owned());
        }
        names.sort_unstable();
        names.dedup();
        for (name, value) in [
            (SOURCES, (!ids.is_empty()).then(|| ids.into())),
            (REPOSITORIES, (!names.is_empty()).then(|| names.into())),
        ] {
            written.remove(name);
            written.extend(value.map(|value: Value| (name.to_owned(), value)));
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn record(ids: Value, repositories: Value) -> Properties {
        [
            (SOURCES.to_owned(), ids),
            (REPOSITORIES.to_owned(), repositories),
        ]
        .into()
    }

    fn only(ids: &[i64], repositories: &[&str]) -> Allowed {
        let names: Vec<_> = repositories.iter().map(|&name| name.to_owned()).collect();
        Allowed::only(ids.to_vec(), &names).unwrap()
    }

    #[test]
    fn a_reader_sees_what_only_allowed_sources_know() {
        let reader = only(&[1, 2], &["https://github.com/Acme/web.git"]);
        let nobody = only(&[], &[]);
        let web = "github.com/acme/web";
        for (ids, names, shown, to_nobody) in [
            (json!([1, 2]), json!([web]), true, false),
            (json!([1, 3]), json!([web]), false, false),
            (
                json!([1]),
                json!([web, "github.com/acme/api"]),
                false,
                false,
            ),
            // Another source also knows it, but so does someone outside them.
            (json!([3]), json!(["NONE"]), true, true),
            // From before sources were kept.
            (json!(null), json!(null), true, true),
            (
                json!("[1]"),
                json!("[\"github.com/acme/web\"]"),
                true,
                false,
            ),
            // Nobody can tell who knows these.
            (json!("1,2"), json!(null), false, false),
            (json!([1.5]), json!(null), false, false),
            (json!(1), json!(null), false, false),
            (json!(null), json!([web, 7]), false, false),
        ] {
            let record = record(ids, names);
            assert_eq!(reader.shows(&record), shown, "{record:?}");
            assert_eq!(nobody.shows(&record), to_nobody, "{record:?}");
        }
        let port = only(&[], &["https://git.acme.dev:443/a/b"]);
        assert!(port.shows(&record(json!([]), json!(["git.acme.dev:443/a/b"]))));
        assert!(port.shows(&record(json!([]), json!(["git.acme.dev/a/b"]))));

        let hidden = Allowed::except(&[web.to_owned()]).unwrap();
        assert!(!hidden.shows(&record(json!([9]), json!([web]))));
        assert!(hidden.shows(&record(json!([9]), json!(["github.com/acme/api"]))));
        assert!(Allowed::only(vec![0], &[]).is_err());
        assert!(Allowed::only(vec![1; MAX_ALLOWED + 1], &[]).is_err());
        assert!(Allowed::except(&[" ".to_owned()]).is_err());
    }

    #[test]
    fn a_write_adds_its_origin_and_keeps_the_others() {
        let mark = |id, repository, stored: Option<&Properties>| {
            // A payload cannot choose its own sources.
            let mut written = record(json!([99]), json!(["github.com/x/y"]));
            Origin::new(id, repository)
                .unwrap()
                .mark(&mut written, stored);
            written
        };
        let first = mark(Some(2), Some("Acme/web"), None);
        assert_eq!(first, record(json!([2]), json!(["acme/web"])));
        let second = mark(Some(1), None, Some(&first));
        assert_eq!(second, record(json!([1, 2]), json!(["acme/web"])));
        let note = mark(None, None, Some(&second));
        assert_eq!(note, record(json!([1, 2]), json!(["NONE", "acme/web"])));
        let older = mark(Some(1), None, Some(&Properties::new()));
        assert_eq!(older, record(json!([1]), json!(["NONE"])));
        let unreadable = record(json!("1,2"), json!(["a/b"]));
        assert_eq!(mark(Some(1), None, Some(&unreadable)), unreadable);
    }

    /// VIS-9: the rule that a query expresses, written out from the parts alone.
    #[test]
    fn the_parts_decide_as_the_reader_does() {
        let web = "github.com/acme/web";
        let readers = [
            only(&[], &[]),
            only(&[1, 2], &[web]),
            Allowed::except(&[web.to_owned()]).unwrap(),
            only(&[1], &[web, "github.com/acme/api"])
                .and(Allowed::except(&[web.to_owned()]).unwrap()),
        ];
        let ids = [
            json!(null),
            json!([1]),
            json!([1, 3]),
            json!("[2]"),
            json!("1"),
        ];
        let names = [
            json!(null),
            json!([web]),
            json!([web, "github.com/acme/api"]),
            json!(["github.com/acme/api"]),
            json!([web, "NONE"]),
            json!(7),
        ];
        let mut answers = [0; 2];
        for reader in &readers {
            let parts = reader.parts();
            for (ids, names) in ids.iter().flat_map(|id| names.iter().map(move |n| (id, n))) {
                let record = record(ids.clone(), names.clone());
                let shown = known_by(&record).is_some_and(|known| {
                    let in_ids = |id: &i64| parts.ids.is_none_or(|all| all.contains(id));
                    let in_names = |name: &str| {
                        parts
                            .repositories
                            .is_none_or(|all| all.iter().any(|one| one == name))
                            && !parts.hidden.iter().any(|one| one == name)
                    };
                    known.elsewhere
                        || known.ids.iter().all(in_ids)
                            && known.repositories.iter().all(|name| in_names(name))
                });
                assert_eq!(shown, reader.shows(&record), "{parts:?} {record:?}");
                answers[usize::from(shown)] += 1;
            }
        }
        assert!(answers.iter().all(|&count| count > 20), "{answers:?}");
    }

    /// VIS-3, for every pair of limits on three repositories and three IDs.
    #[test]
    fn two_limits_allow_exactly_what_both_allow() {
        let names = ["a/one", "a/two", "a/three"].map(str::to_owned);
        let pick = |bits: usize| -> Vec<usize> { (0..3).filter(|n| bits >> n & 1 == 1).collect() };
        let named = |bits| -> Vec<_> { pick(bits).into_iter().map(|n| names[n].clone()).collect() };
        let ids = |bits| pick(bits).into_iter().map(|n| n as i64 + 1).collect();
        let mut limits: Vec<_> = (0..8)
            .map(|bits| Allowed::except(&named(bits)).unwrap())
            .collect();
        for bits in 0..64 {
            limits.push(Allowed::only(ids(bits & 7), &named(bits >> 3)).unwrap());
        }
        for host in &limits {
            for asked in &limits {
                let both = host.clone().and(asked.clone());
                for (n, name) in names.iter().enumerate() {
                    let id = Origin::new(Some(n as i64 + 1), None).unwrap();
                    let name = Origin::new(None, Some(name)).unwrap();
                    for origin in [id, name] {
                        let expected = host.shows_origin(&origin) && asked.shows_origin(&origin);
                        assert_eq!(both.shows_origin(&origin), expected);
                    }
                }
            }
        }
    }
}
