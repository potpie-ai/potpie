//! Which claims hold where a request asks.
//!
//! Enforces `SCP-1` to `SCP-6` from `spec/rust-port/core-invariants.md`.

use crate::claims::ClaimRow;
use crate::identity::{short_name, slugify};
use crate::repository::RepositoryIdentity;

const POLICY: &str = "POLICY_APPLIES_TO";

/// The code that a request asks about, or that a claim holds for.
///
/// Each kind can have several values. An empty one says nothing.
#[derive(Debug, Default)]
pub struct CodeScope {
    repositories: Vec<RepositoryIdentity>,
    services: Vec<String>,
    projects: Vec<String>,
    paths: Vec<String>,
    languages: Vec<String>,
    frameworks: Vec<String>,
    audiences: Vec<String>,
    environments: Vec<String>,
    /// Whether it names a place of another kind.
    elsewhere: bool,
}

impl CodeScope {
    /// Adds one value of a request's or a claim's scope. Returns whether
    /// `kind` is one that scopes match on.
    pub fn add(&mut self, kind: &str, value: &str) -> bool {
        let value = value.trim();
        let word = || value.to_lowercase();
        let name = |prefix: &str| slugify(value.strip_prefix(prefix).unwrap_or(value)).ok();
        match kind {
            _ if !Self::takes(kind) => return false,
            _ if value.is_empty() => {}
            "repo" => self.repositories.extend(RepositoryIdentity::parse(value)),
            "service" => self.services.extend(name("service:")),
            "project" => self.projects.extend(name("project:")),
            "path" | "file_path" => self.paths.push(folder(value)),
            "language" => self.languages.push(word()),
            "framework" => self.frameworks.push(word()),
            "audience" => self.audiences.push(word()),
            _ => self.environments.push(short_name(&word())),
        }
        true
    }

    /// Checks whether the scope accepts this kind of selector.
    pub fn takes(kind: &str) -> bool {
        matches!(
            kind,
            "repo"
                | "service"
                | "project"
                | "path"
                | "file_path"
                | "language"
                | "framework"
                | "audience"
                | "environment"
        )
    }

    /// Where `claim` holds, from its ends and its `code_scope`.
    pub fn of(claim: &ClaimRow) -> Self {
        let mut found = Self::default();
        let known = found.add_place(&claim.subject_key, &claim.pot_id)
            | found.add_place(&claim.object_key, &claim.pot_id);
        found.elsewhere = !known;
        if let Some(environment) = &claim.environment {
            found.add("environment", environment);
        }
        let explicit = claim.properties.get("code_scope");
        for (kind, value) in explicit
            .and_then(|one| one.as_object())
            .into_iter()
            .flatten()
        {
            let Some(value) = value.as_str() else {
                continue;
            };
            match kind.as_str() {
                // The key of an end is what the claim is about, whatever its
                // `code_scope` repeats.
                "repo" if !found.repositories.is_empty() => {}
                "service" if !found.services.is_empty() => {}
                "project" if !found.projects.is_empty() => {}
                "environment" if !found.environments.is_empty() => {}
                "file_path" => found.paths = vec![folder(value)],
                _ => {
                    found.add(kind, value);
                }
            }
        }
        found
    }

    /// Adds the place that an entity key names. Returns whether it names one,
    /// or everything (SCP-3).
    fn add_place(&mut self, key: &str, pot_id: &str) -> bool {
        let Some((kind, rest)) = key.split_once(':') else {
            return false;
        };
        match kind {
            "scope" => rest == "any",
            "repo" if slugify(pot_id).is_ok_and(|pot| pot == rest) => true,
            "repo" | "service" | "project" => self.add(kind, rest),
            // The key of its repository, such as `repo:acme-web`, no longer
            // says where the owner ends.
            "activity" => match rest.strip_prefix("github:pr:") {
                Some(pull) => pull
                    .rsplit_once(':')
                    .is_some_and(|(name, _)| self.add("repo", &format!("github.com/{name}"))),
                None => false,
            },
            "code" => {
                let rest = rest.strip_prefix("repo:").unwrap_or(rest);
                match rest.split_once(':') {
                    None => false,
                    Some(("project", project)) => self.add("project", project),
                    Some(("service", asset)) => match asset.split_once(':') {
                        Some((service, path)) => {
                            self.add("service", service) & self.add("path", path)
                        }
                        None => false,
                    },
                    Some((repository, path)) => {
                        self.add("repo", repository) & self.add("path", path)
                    }
                }
            }
            _ => false,
        }
    }

    /// Returns true when the caller supplied no scope constraints.
    pub fn is_empty(&self) -> bool {
        !self.names_place()
            && [
                &self.languages,
                &self.frameworks,
                &self.audiences,
                &self.environments,
            ]
            .iter()
            .all(|values| values.is_empty())
    }

    /// Whether it names a repository, a service, a project or a path.
    pub fn names_place(&self) -> bool {
        !(self.repositories.is_empty()
            && self.services.is_empty()
            && self.projects.is_empty()
            && self.paths.is_empty())
    }

    /// The canonical names used by a service-only request.
    pub fn into_services(self) -> Vec<String> {
        self.services
    }

    /// The services for which `fit` would accept this claim, and the overlap
    /// for any one of them. An empty list means a rule for every service.
    pub fn service_membership(claim: &ClaimRow) -> Option<(Vec<String>, f64)> {
        let stated = Self::of(claim);
        let service = if stated.services.is_empty() {
            Kind::Asked
        } else {
            Kind::Agreed
        };
        let fit = Self::default().overlap(&stated, claim.predicate == POLICY, service)?;
        Some((stated.services, fit))
    }

    /// How well `claim` fits what this request asks about, or nothing if it
    /// does not hold there.
    pub fn fit(&self, claim: &ClaimRow) -> Option<f64> {
        let is_rule = claim.predicate == POLICY;
        let stated = Self::of(claim);
        let service = compare(&self.services, &stated.services, String::eq);
        self.overlap(&stated, is_rule, service)
    }

    fn overlap(&self, stated: &Self, is_rule: bool, service: Kind) -> Option<f64> {
        let equal = |a: &String, b: &String| a == b;
        if is_rule {
            let audience = |a: &String, b: &String| a == b || a == "global" || b == "global";
            let filters = [
                compare(&self.audiences, &stated.audiences, audience),
                compare(&self.environments, &stated.environments, equal),
            ];
            if filters.contains(&Kind::Contrary) {
                return None;
            }
        }
        let owners = [
            compare(
                &self.repositories,
                &stated.repositories,
                RepositoryIdentity::agrees,
            ),
            service,
            compare(&self.projects, &stated.projects, equal),
        ];
        let details = [
            compare(&self.paths, &stated.paths, |a, b| overlaps(a, b)),
            compare(&self.languages, &stated.languages, equal),
            compare(&self.frameworks, &stated.frameworks, equal),
        ];
        let elsewhere = is_rule && stated.elsewhere && !stated.names_place();
        let (agreed, named) = judge(owners, details, is_rule, elsewhere)?;
        Some(match named {
            0 => 0.5,
            _ => 0.5 + 0.5 * f64::from(agreed) / f64::from(named),
        })
    }
}

/// What a request and a claim say about one kind of scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unnamed,
    /// Only the request names it.
    Asked,
    /// Only the claim names it.
    Stated,
    Agreed,
    Contrary,
}

fn compare<T>(asked: &[T], stated: &[T], agree: impl Fn(&T, &T) -> bool) -> Kind {
    match (asked, stated) {
        ([], []) => Kind::Unnamed,
        (_, []) => Kind::Asked,
        ([], _) => Kind::Stated,
        _ if asked.iter().any(|a| stated.iter().any(|b| agree(a, b))) => Kind::Agreed,
        _ => Kind::Contrary,
    }
}

/// Decides SCP-1 and SCP-2. Returns on how many kinds the two agree, and how
/// many kinds either names.
///
/// `owners` are the repository, the service and the project. `details` are the
/// path, the language and the framework.
fn judge(
    owners: [Kind; 3],
    details: [Kind; 3],
    is_rule: bool,
    elsewhere: bool,
) -> Option<(u8, u8)> {
    let any = |kinds: &[Kind], one: Kind| kinds.contains(&one);
    let path = &details[..1];
    if any(&owners, Kind::Contrary) || any(&details, Kind::Contrary) {
        return None;
    }
    if !any(&owners, Kind::Agreed) && !any(path, Kind::Agreed) {
        let asks_owner = any(&owners, Kind::Asked);
        let misses = if is_rule {
            asks_owner && (elsewhere || any(&owners, Kind::Stated))
        } else {
            asks_owner || any(path, Kind::Asked)
        };
        if misses {
            return None;
        }
    }
    let count = |keep: fn(Kind) -> bool| {
        let kinds = owners.iter().chain(&details);
        kinds.fold(0, |sum, &kind| sum + u8::from(keep(kind)))
    };
    Some((
        count(|kind| kind == Kind::Agreed),
        count(|kind| kind != Kind::Unnamed),
    ))
}

/// The folder or file that a path or a pattern names, as `a/b` (SCP-4).
fn folder(path: &str) -> String {
    let segments = path.trim().split(['/', '\\']);
    let named = segments
        .filter(|one| !matches!(*one, "" | "."))
        .take_while(|one| !one.contains(['*', '?', '[', '{']));
    named.collect::<Vec<_>>().join("/").to_lowercase()
}

/// Whether one of two folders holds the other.
fn overlaps(a: &str, b: &str) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    match long.strip_prefix(short) {
        Some(rest) => short.is_empty() || rest.is_empty() || rest.starts_with('/'),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::claims::tests::sample_row;

    fn asked(scope: &[(&str, &str)]) -> CodeScope {
        let mut found = CodeScope::default();
        for (kind, value) in scope {
            assert!(found.add(kind, value), "{kind}");
        }
        found
    }

    fn claim(predicate: &str, object: &str, scope: serde_json::Value) -> ClaimRow {
        ClaimRow {
            pot_id: "pot_1A2b".to_owned(),
            subject_key: "subject:x".to_owned(),
            predicate: predicate.to_owned(),
            properties: [("code_scope".to_owned(), scope)].into(),
            ..sample_row("record", object, 0, None)
        }
    }

    fn rule(object: &str, scope: serde_json::Value) -> ClaimRow {
        claim(POLICY, object, scope)
    }

    #[test]
    fn a_pull_request_belongs_to_the_repository_in_its_key() {
        let merge = ClaimRow {
            subject_key: "activity:github:pr:acme/web-app:42".to_owned(),
            ..claim("TOUCHED", "repo:acme-web-app", serde_json::json!({}))
        };
        for (repository, expected) in [
            ("repo:github.com/acme/web-app", true),
            ("https://github.com/Acme/Web-App.git", true),
            ("acme/web-app", true),
            ("repo:acme-web-app", true),
            // It has the same slug.
            ("github.com/acme-web/app", false),
            ("gitlab.com/acme/web-app", false),
        ] {
            let holds = asked(&[("repo", repository)]).fit(&merge).is_some();
            assert_eq!(holds, expected, "{repository}");
        }
    }

    #[test]
    fn a_rule_holds_unless_the_request_rules_it_out() {
        let none = serde_json::json!({});
        let web = "repo:github.com/acme/web";
        let holds = |scope: &[(&str, &str)], object: &str, stated: &serde_json::Value| {
            asked(scope).fit(&rule(object, stated.clone())).is_some()
        };
        for (scope, object, expected) in [
            (&[("repo", "acme/web")][..], "scope:any", true),
            (&[("repo", "acme/web")], "repo:pot-1a2b", true),
            (&[("repo", "acme/web")], web, true),
            (&[("repo", "git@github.com:Acme/web.git")], web, true),
            (&[("repo", "acme/webhooks")], web, false),
            (
                &[("repo", "acme/web")],
                "code:github.com/acme/web:src/a.py",
                true,
            ),
            (
                &[("repo", "acme/web")],
                "code:repo:github.com/acme/api:src/a.py",
                false,
            ),
            (&[("repo", "acme/web")], "service:web", false),
            (&[("repo", "acme/web")], "datastore:main", false),
            (&[("path", "src/a.py")], web, true),
            (&[("path", "src/pay/a.py")], "code:acme/web:src/pay", true),
            (
                &[("path", "src/payments/a.py")],
                "code:acme/web:src/pay",
                false,
            ),
            (&[("path", "src")], "code:acme/web:src/pay/**", true),
            (&[("service", "Pay API")], "code:service:pay-api:a.py", true),
            (
                &[("service", "pay"), ("path", "b.py")],
                "code:service:pay:a.py",
                false,
            ),
            (&[("project", "Core Libs")], "code:project:core-libs", true),
            (&[("project", "core")], "code:project:core-libs", false),
        ] {
            assert_eq!(holds(scope, object, &none), expected, "{scope:?} {object}");
        }
        for (kind, value, same, other) in [
            ("language", "Python", "python", "rust"),
            ("framework", "django", "Django", "flask"),
            ("audience", "team", "global", "service"),
            ("environment", "prod", "Prod", "staging"),
        ] {
            let scope = [(kind, value), ("repo", "acme/web")];
            assert!(holds(&scope, web, &none), "{kind}");
            assert!(
                holds(&scope, web, &serde_json::json!({ kind: same })),
                "{kind}"
            );
            assert!(
                !holds(&scope, web, &serde_json::json!({ kind: other })),
                "{kind}"
            );
        }
    }

    #[test]
    fn another_claim_must_share_a_place() {
        let bug = |object, scope| claim("REPRODUCES", object, scope);
        let web = asked(&[("repo", "acme/web"), ("path", "src/a.py")]);
        let none = serde_json::json!({});
        assert!(web.fit(&bug("service:pay", none.clone())).is_none());
        assert!(web.fit(&bug("scope:any", none.clone())).is_none());
        let whole = web.fit(&bug("repo:acme/web", none.clone())).unwrap();
        let file = serde_json::json!({ "file_path": "./src/a.py" });
        assert_eq!(web.fit(&bug("repo:acme/web", file)), Some(1.0));
        assert!((0.5..1.0).contains(&whole));
        let other = serde_json::json!({ "file_path": "src/b.py" });
        assert!(web.fit(&bug("repo:acme/web", other)).is_none());
        // The root path in `code_scope` wins over the one in the key.
        let asset = "code:acme/web:a.py";
        assert!(web.fit(&bug(asset, none)).is_none());
        let root = serde_json::json!({ "file_path": "src/a.py" });
        assert_eq!(web.fit(&bug(asset, root)), Some(1.0));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    fn kind() -> Kind {
        match kani::any::<u8>() % 5 {
            0 => Kind::Unnamed,
            1 => Kind::Asked,
            2 => Kind::Stated,
            3 => Kind::Agreed,
            _ => Kind::Contrary,
        }
    }

    /// SCP-1, SCP-2 and the bounds of SCP-6, for every combination of kinds.
    #[kani::proof]
    #[kani::unwind(8)]
    fn a_claim_is_kept_only_where_it_holds() {
        let [repo, service, project, path] = [kind(), kind(), kind(), kind()];
        let (language, framework) = (kind(), kind());
        let (is_rule, elsewhere): (bool, bool) = (kani::any(), kani::any());
        let kept = judge(
            [repo, service, project],
            [path, language, framework],
            is_rule,
            elsewhere,
        );

        let contrary = repo == Kind::Contrary
            || service == Kind::Contrary
            || project == Kind::Contrary
            || path == Kind::Contrary
            || language == Kind::Contrary
            || framework == Kind::Contrary;
        let shares = repo == Kind::Agreed
            || service == Kind::Agreed
            || project == Kind::Agreed
            || path == Kind::Agreed;
        let asks = repo == Kind::Asked || service == Kind::Asked || project == Kind::Asked;
        let states = repo == Kind::Stated || service == Kind::Stated || project == Kind::Stated;
        assert!(!contrary || kept.is_none());
        if !contrary && !is_rule {
            assert_eq!(kept.is_some(), shares || !(asks || path == Kind::Asked));
        }
        if !contrary && is_rule {
            assert_eq!(kept.is_some(), shares || !asks || !(states || elsewhere));
        }
        if let Some((agreed, named)) = kept {
            assert!(agreed <= named && named <= 6);
        }
        kani::cover!(kept.is_none() && !contrary && is_rule);
        kani::cover!(kept == Some((0, 0)));
    }
}
