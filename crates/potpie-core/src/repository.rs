//! Repository identity, and which pot a repository routes to.
//!
//! Enforces `SEL-3` and `SEL-6` from `spec/rust-port/protocol.md`, matching
//! `core/repository_identity.py` and `runtime/selection.py`.

use std::net::Ipv6Addr;

/// The identity of a repository, as `host/owner/repo` in lower case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryIdentity {
    key: String,
    /// What older releases stored for a URL that spells out its default port,
    /// and for a local path.
    older_key: Option<String>,
}

impl RepositoryIdentity {
    /// Reads a git remote or a stored key. Text that carries credentials
    /// outside a URL has no identity.
    pub fn parse(text: &str) -> Option<Self> {
        let key = normalize(text, false)?;
        let older_key = normalize(text, true).filter(|older| *older != key);
        Some(Self { key, older_key })
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    /// Every name under which a release stored this repository.
    pub fn spellings(&self) -> impl Iterator<Item = &str> {
        std::iter::once(&self.key)
            .chain(&self.older_key)
            .map(String::as_str)
    }

    /// Whether the stored `reference` names this repository.
    ///
    /// A URL says which scheme it means, so only its current key counts. A bare
    /// reference may be the older spelling.
    pub fn matches(&self, reference: &str) -> bool {
        normalize(reference, false).is_some_and(|key| {
            key == self.key || (!reference.contains("://") && Some(&key) == self.older_key.as_ref())
        })
    }

    /// Whether a scope that names one can mean the other: they are equal, or
    /// one is `owner/name` and the other adds only a host (SCP-5).
    pub fn agrees(&self, other: &Self) -> bool {
        let adds_host = |long: &str, short: &str| {
            let host = long
                .strip_suffix(short)
                .and_then(|one| one.strip_suffix('/'));
            short.contains('/') && host.is_some_and(|host| !host.contains('/'))
        };
        self.key == other.key
            || adds_host(&self.key, &other.key)
            || adds_host(&other.key, &self.key)
    }
}

/// Whether text is an absolute path on some system: `/a`, `C:\a`, `C:/a` or
/// `\\host\a`. Such a path can contain `@` and `:`, and is no remote.
pub fn is_local_path(text: &str) -> bool {
    let text = text.trim();
    let is_drive = matches!(
        text.as_bytes(),
        [letter, b':', b'/' | b'\\', ..] if letter.is_ascii_alphabetic()
    );
    is_drive || text.starts_with(['/', '\\'])
}

/// `older` gives what releases up to 2.2.0 stored.
fn normalize(text: &str, older: bool) -> Option<String> {
    let text = text.trim();
    let text = text.strip_prefix("repo:").unwrap_or(text);
    if !older && is_local_path(text) {
        // Two paths that differ in their case can be two folders.
        let path = text.trim_end_matches(['/', '\\']);
        return (!path.is_empty()).then(|| path.to_owned());
    }
    let text = text.trim_end_matches('/');
    let text = text.strip_suffix(".git").unwrap_or(text);
    let key = if text.contains("://") {
        url_key(text, older)?
    } else if let Some((host, path)) = split_scp(text) {
        format!("{host}/{}", path.trim_matches('/'))
    } else if text
        .split('/')
        .next()
        .is_some_and(|host| host.contains('@'))
    {
        return None;
    } else {
        text.trim_matches('/').to_owned()
    };
    (!key.is_empty()).then(|| key.to_lowercase())
}

/// Splits `user@host:path` into its host and path.
fn split_scp(text: &str) -> Option<(&str, &str)> {
    let word = |part: &str| {
        !part.is_empty()
            && !part.contains(|c: char| matches!(c, '@' | '/' | ':') || c.is_whitespace())
    };
    let (user, rest) = text.split_once('@')?;
    let (host, path) = rest.split_once(':')?;
    (word(user) && word(host) && !path.is_empty() && !path.contains('\n')).then_some((host, path))
}

fn url_key(url: &str, keep_default_port: bool) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let named = scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'));
    if !named {
        return None;
    }
    let scheme = scheme.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "http" => Some(80),
        "https" => Some(443),
        "ssh" | "git+ssh" => Some(22),
        "git" => Some(9418),
        _ => None,
    };

    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, path) = rest.split_at(end);
    let mut path = path.split(['?', '#']).next().unwrap_or_default();
    if matches!(scheme.as_str(), "http" | "https" | "ftp" | "sftp") {
        // The last segment may end in `;parameters`.
        let segment = path.rfind('/').unwrap_or(0);
        if let Some(found) = path[segment..].find(';') {
            path = &path[..segment + found];
        }
    }
    let path = path.trim_matches('/');

    let address = authority.rsplit('@').next().unwrap_or_default();
    let (host, port) = if let Some(rest) = address.strip_prefix('[') {
        let (host, after) = rest.split_once(']')?;
        host.split('%').next()?.parse::<Ipv6Addr>().ok()?;
        (host, after.strip_prefix(':').unwrap_or_default())
    } else {
        address.split_once(':').unwrap_or((address, ""))
    };
    if host.is_empty() || path.is_empty() || host.contains(['[', ']']) {
        return None;
    }
    let port = port
        .bytes()
        .all(|byte| byte.is_ascii_digit())
        .then(|| port.parse::<u16>().ok())
        .flatten()
        .filter(|port| *port != 0 && (keep_default_port || Some(*port) != default_port));
    Some(match port {
        Some(port) => format!("{host}:{port}/{path}"),
        None => format!("{host}/{path}"),
    })
}

/// Where a repository's requests go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepositoryRoute<T> {
    Pot(T),
    /// Several pots have the repository, and none of them is the active one.
    Ambiguous,
    /// No pot has the repository, and no pot is active.
    Nowhere,
}

/// Chooses the pot of a repository (SEL-3).
///
/// `default` is the repository's default pot if it is live, and `matches` is
/// each live pot that has the repository as a source, once.
pub fn route_repository<T: Copy + PartialEq>(
    default: Option<T>,
    matches: &[T],
    active: Option<T>,
) -> RepositoryRoute<T> {
    let chosen = match (default, matches) {
        (Some(default), _) => Some(default),
        (None, []) => active,
        (None, [only]) => Some(*only),
        (None, several) => match active {
            Some(active) if several.contains(&active) => Some(active),
            _ => return RepositoryRoute::Ambiguous,
        },
    };
    chosen.map_or(RepositoryRoute::Nowhere, RepositoryRoute::Pot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// SEL-6: neither credentials nor a default port become part of the current key.
        #[test]
        fn a_remote_keeps_only_its_host_nondefault_port_and_path(
            user in "[a-z]{1,12}", password in "[A-Za-z0-9._%-]{1,24}",
            path in "[a-zA-Z]{1,10}/[a-zA-Z0-9_-]{1,16}", port in 1u16..=u16::MAX,
        ) {
            let key = format!("git.dev/{}", path.to_ascii_lowercase());
            let remote = |port| RepositoryIdentity::parse(
                &format!("https://{user}:{password}@GIT.dev:{port}/{path}.git")
            ).unwrap();
            let default = remote(443);
            prop_assert_eq!(default.key(), &key);
            let ssh = format!("git@git.dev:{path}.git");
            prop_assert!(default.matches(&ssh));
            let with_port = format!("git.dev:{port}/{}", path.to_ascii_lowercase());
            let expected = if port == 443 { key } else { with_port };
            let actual = remote(port);
            prop_assert_eq!(actual.key(), expected);
        }
    }

    #[test]
    fn spellings_of_one_remote_are_equal() {
        let expected = RepositoryIdentity::parse("github.com/acme/api").unwrap();
        for same in [
            "https://github.com/Acme/API.git",
            "https://user:token@github.com/acme/api/",
            "https://github.com:443/acme/api",
            "ssh://git@github.com:22/acme/api.git",
            "git@github.com:acme/api.git",
            "repo:github.com/acme/api",
            "https://github.com/acme/api?tab=readme#top",
        ] {
            assert!(expected.matches(same), "{same}");
        }
        for other in [
            "github.com/acme/api2",
            "https://github.com:22/acme/api",
            "token@github.com/acme/api",
            "https://github.com",
            "",
        ] {
            assert!(!expected.matches(other), "{other}");
        }
    }

    #[test]
    fn a_local_path_keeps_its_root_and_its_case() {
        for path in [
            "/dev@team/repo",
            "/Work/Api",
            r"C:\Work\Widget",
            "C:/Work/Widget",
            r"\\server\Share\api",
            "/srv/a:b@c/Repo",
        ] {
            let identity = RepositoryIdentity::parse(path).unwrap();
            assert_eq!(identity.key(), path);
        }
        let path = RepositoryIdentity::parse("/Work/Api").unwrap();
        assert!(!path.matches("/work/api"));
        // Older releases stored it as if it was a remote.
        let path = RepositoryIdentity::parse("/srv/Git/api.git").unwrap();
        assert!(path.matches("srv/git/api"));
        assert!(!is_local_path("git@github.com:acme/api") && !is_local_path("c:api"));
    }

    #[test]
    fn only_a_bare_reference_can_be_the_older_spelling() {
        let https = RepositoryIdentity::parse("https://git.acme.dev:443/o/r").unwrap();
        assert_eq!(https.key(), "git.acme.dev/o/r");
        assert!(https.matches("git.acme.dev:443/o/r"));
        assert!(!https.matches("ssh://git.acme.dev:443/o/r"));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// SEL-3 for up to three matching pots.
    #[kani::proof]
    #[kani::unwind(5)]
    fn verify_repository_route() {
        let pots: [u8; 3] = kani::any();
        kani::assume(pots[0] != pots[1] && pots[1] != pots[2] && pots[0] != pots[2]);
        let count: usize = kani::any();
        kani::assume(count <= 3);
        let matches = &pots[..count];
        let (default, active): (Option<u8>, Option<u8>) = (kani::any(), kani::any());

        let route = route_repository(default, matches, active);

        let has = |pot: u8| {
            (count > 0 && pots[0] == pot)
                || (count > 1 && pots[1] == pot)
                || (count > 2 && pots[2] == pot)
        };
        match route {
            RepositoryRoute::Pot(pot) => {
                // Never the active pot while another pot has the repository.
                assert!(default == Some(pot) || has(pot) || (count == 0 && active == Some(pot)));
                assert!(default.is_none() || default == Some(pot));
                assert!(count < 2 || default.is_some() || active == Some(pot));
            }
            RepositoryRoute::Ambiguous => {
                assert!(default.is_none() && count > 1 && !active.is_some_and(has));
            }
            RepositoryRoute::Nowhere => {
                assert!(default.is_none() && count == 0 && active.is_none());
            }
        }
        kani::cover!(route == RepositoryRoute::Ambiguous && active.is_some());
        kani::cover!(route == RepositoryRoute::Nowhere);
        kani::cover!(count == 3 && default.is_none() && matches!(route, RepositoryRoute::Pot(_)));
    }
}
