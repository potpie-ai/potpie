//! Where a command runs: on which host, and in which pot (HOST-1 to HOST-3).

use std::path::PathBuf;

use potpie_cli::runtime::config::LocalPotCatalog;
use potpie_core::protocol::{decode_payload, Operation, OperationResult, Payload, Selector};
use potpie_core::repository::{is_local_path, RepositoryIdentity};
use serde_json::Value;
use tokio::sync::OnceCell;

use crate::client::{Client, ClientError, Daemon, Remote};
use crate::documents::git;
use crate::hosts::{split_ref, Origin, Registry};

pub struct Session {
    pub home: PathBuf,
    pub hosts: Registry,
    pub origin: Origin,
    /// The pot that the user named, without its host.
    pub pot: Option<String>,
    /// Whether a program reads the answer, so nobody can be asked.
    pub json: bool,
    client: OnceCell<Client>,
}

impl Session {
    /// A pot such as `managed:api` names its host. Otherwise `--host` does, and
    /// then the host that `potpie host use` saved.
    pub fn new(
        home: PathBuf,
        host: Option<Origin>,
        pot: Option<&str>,
        json: bool,
    ) -> Result<Self, ClientError> {
        let hosts = Registry::new(&home);
        // A script that passes `--pot "$POT"` without a value must not change
        // the active pot.
        if pot.is_some_and(|pot| pot.trim().is_empty()) {
            return Err(
                ClientError::validation("validation_error", "The pot ref is empty.")
                    .next("pass a pot id or name, or omit --pot to use the current pot"),
            );
        }
        let (named, pot) = match pot.map(|pot| split_ref(pot.trim())) {
            Some((origin, pot)) => (origin, Some(pot.to_owned())),
            None => (None, None),
        };
        let origin = match named.or(host) {
            Some(origin) => origin,
            None => hosts.default_origin()?,
        };
        if origin == Origin::Managed {
            hosts.require_managed()?;
        }
        Ok(Self {
            home,
            hosts,
            origin,
            pot,
            json,
            client: OnceCell::new(),
        })
    }

    /// A new connection to the same host and pot.
    pub fn again(&self) -> Result<Self, ClientError> {
        let client = match self.client.get() {
            // Its address and key can have changed in the meantime.
            Some(Client::Remote(remote)) => Some(Client::Remote(remote.again()?)),
            _ => None,
        };
        Ok(Self {
            home: self.home.clone(),
            hosts: Registry::new(&self.home),
            origin: self.origin,
            pot: self.pot.clone(),
            json: self.json,
            client: OnceCell::new_with(client),
        })
    }

    /// The same session for the pot with this ID, whatever pot is active later.
    pub fn pinned(&self, pot_id: String) -> Result<Self, ClientError> {
        Ok(Self {
            pot: Some(pot_id),
            ..self.again()?
        })
    }

    pub fn pots(&self) -> LocalPotCatalog {
        LocalPotCatalog::new(&self.home)
    }

    async fn client(&self) -> Result<&Client, ClientError> {
        let connect = || async {
            Ok(match self.origin {
                Origin::Local => Client::Daemon(Daemon::connect(&self.home, true).await?),
                Origin::Managed => Client::Remote(Remote::new(self.hosts.require_managed()?)?),
            })
        };
        self.client.get_or_try_init(connect).await
    }

    /// The pot of a command: the named one, or that of the repository in the
    /// working directory, or the active one (SEL-3).
    ///
    /// Only this machine can match a folder. A managed host gets the remote,
    /// and never a local path.
    pub async fn selector(&self) -> Result<Selector, ClientError> {
        if let Some(pot) = &self.pot {
            return Ok(Selector::Explicit(pot.clone()));
        }
        let remote = current_remote().await;
        Ok(match self.origin {
            Origin::Managed => remote
                .filter(|remote| !is_local_path(remote))
                .map_or(Selector::Active, Selector::Repository),
            Origin::Local => {
                let pot = self
                    .pots()
                    .checkout(remote.as_deref(), &working_folder()?)?;
                Selector::Explicit(pot.pot_id)
            }
        })
    }

    pub async fn run(&self, payload: Payload) -> Result<OperationResult, ClientError> {
        // The contract of the graph is the same in every pot.
        let selector = match &payload {
            Payload::Describe(_) => Selector::Active,
            _ => self.selector().await?,
        };
        self.client().await?.run(selector, payload, false).await
    }

    pub async fn run_in(
        &self,
        selector: Selector,
        payload: Payload,
        confirmed: bool,
    ) -> Result<OperationResult, ClientError> {
        self.client().await?.run(selector, payload, confirmed).await
    }

    pub async fn call(&self, operation: Operation, payload: Value) -> Result<Value, ClientError> {
        to_json(self.run(decode(operation, &payload)?).await?)
    }

    /// Runs a destructive operation that the user has confirmed.
    pub async fn call_confirmed(
        &self,
        operation: Operation,
        payload: Value,
    ) -> Result<Value, ClientError> {
        let selector = self.selector().await?;
        let payload = decode(operation, &payload)?;
        to_json(self.run_in(selector, payload, true).await?)
    }

    /// Asks the host about its pots. This machine keeps its own in the home, so
    /// they need no daemon.
    pub async fn ask(
        &self,
        selector: Selector,
        payload: Payload,
    ) -> Result<OperationResult, ClientError> {
        match self.origin {
            Origin::Local => Ok(self.pots().answer(&selector, payload)?),
            Origin::Managed => self.run_in(selector, payload, false).await,
        }
    }
}

fn decode(operation: Operation, payload: &Value) -> Result<Payload, ClientError> {
    // The user's own argument is wrong, whatever the host serves.
    decode_payload(operation, &payload.to_string()).map_err(|error| ClientError {
        exit_code: crate::EXIT_VALIDATION,
        ..ClientError::from_protocol(error)
    })
}

pub fn to_json(value: impl serde::Serialize) -> Result<Value, ClientError> {
    serde_json::to_value(value).map_err(|e| ClientError::validation("encode_error", e.to_string()))
}

pub fn working_folder() -> Result<PathBuf, ClientError> {
    std::env::current_dir()
        .and_then(|folder| folder.canonicalize())
        .map_err(|e| ClientError::validation("io_error", format!("no working directory: {e}")))
}

/// The `origin` remote of the working directory, without credentials.
pub async fn current_remote() -> Option<String> {
    let folder = working_folder().ok()?;
    public_remote(&git(&folder, &["remote", "get-url", "origin"]).await?)
}

/// A remote as it may be stored and sent. A URL keeps its scheme, which says
/// what its port means.
pub fn public_remote(remote: &str) -> Option<String> {
    if is_local_path(remote) {
        return Some(remote.trim().to_owned());
    }
    let identity = RepositoryIdentity::parse(remote)?;
    let Some((scheme, rest)) = remote.trim().split_once("://") else {
        return Some(identity.key().to_owned());
    };
    let rest = rest.split(['?', '#']).next()?;
    let (authority, path) = rest.split_once('/')?;
    let host = authority.rsplit('@').next()?;
    let has_port = host.rsplit(']').next()?.contains(':');
    Some(match has_port {
        true => format!("{scheme}://{host}/{path}"),
        false => identity.key().to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remote_loses_its_credentials_and_keeps_its_port() {
        let public = |remote| public_remote(remote).unwrap_or_default();
        assert_eq!(
            public("https://u:p@github.com/Acme/api.git"),
            "github.com/acme/api"
        );
        assert_eq!(public("git@github.com:acme/api.git"), "github.com/acme/api");
        assert_eq!(
            public("ssh://git:p@host.example:443/acme/api"),
            "ssh://host.example:443/acme/api"
        );
        assert_eq!(
            public("https://u:p@[::1]:8443/a/b?t=x"),
            "https://[::1]:8443/a/b"
        );
        assert_eq!(public("https://github.com"), "");
    }

    #[test]
    fn a_pot_that_names_nothing_is_refused() {
        let home = tempfile::tempdir().unwrap();
        let open = |pot| Session::new(home.path().to_owned(), None, pot, true);
        assert!(open(Some("  ")).is_err());
        let session = open(Some("local:api")).unwrap();
        assert_eq!(session.pot.as_deref(), Some("api"));
    }
}
