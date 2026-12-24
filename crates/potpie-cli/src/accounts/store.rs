//! The two files with the accounts of the user (ACC-1 in `interfaces.md`).
//!
//! The Python release reads and writes them too: `credentials.json` says who
//! is signed in, and `integration_secrets.json` has the tokens by name.

use std::fs;
use std::path::{Path, PathBuf};

use potpie_protocol::JsonMap;
use potpie_runtime::config::atomic_write_file;
use serde_json::Value;

use crate::client::ClientError;

const METADATA_FILE: &str = "credentials.json";
const SECRETS_FILE: &str = "integration_secrets.json";

/// `$XDG_CONFIG_HOME/potpie`, or `~/.config/potpie`.
pub fn config_dir() -> PathBuf {
    let set = std::env::var_os("XDG_CONFIG_HOME").filter(|folder| !folder.is_empty());
    let home = || std::env::home_dir().unwrap_or_default().join(".config");
    set.map_or_else(home, PathBuf::from).join("potpie")
}

pub struct Store {
    folder: PathBuf,
}

/// What both files hold.
#[derive(Clone, Default, PartialEq)]
pub struct Accounts {
    pub metadata: JsonMap,
    secrets: JsonMap,
}

impl Accounts {
    /// What is known about a provider, without its tokens.
    pub fn provider(&self, name: &str) -> JsonMap {
        let entry = self
            .metadata
            .get("integrations")
            .and_then(|all| all.get(name));
        entry
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_provider(&mut self, name: &str, entry: JsonMap) {
        let all = self.metadata.entry("integrations").or_insert(Value::Null);
        if !all.is_object() {
            *all = Value::Object(JsonMap::new());
        }
        all[name] = Value::Object(entry);
    }

    pub fn forget_provider(&mut self, name: &str) {
        let all = self.metadata.get_mut("integrations");
        if let Some(Value::Object(all)) = all {
            all.remove(name);
            if all.is_empty() {
                self.metadata.remove("integrations");
            }
        }
    }

    pub fn secret(&self, name: &str) -> Option<String> {
        let secret = self.secrets.get(name)?.as_str()?.trim();
        (!secret.is_empty()).then(|| secret.to_owned())
    }

    pub fn set_secret(&mut self, name: &str, secret: &str) {
        self.secrets.insert(name.to_owned(), secret.trim().into());
    }

    pub fn forget_secret(&mut self, name: &str) {
        self.secrets.remove(name);
    }
}

impl Store {
    pub fn open() -> Self {
        Self::at(config_dir())
    }

    pub fn at(folder: PathBuf) -> Self {
        Self { folder }
    }

    pub fn path(&self) -> PathBuf {
        self.folder.join(METADATA_FILE)
    }

    pub fn load(&self) -> Result<Accounts, ClientError> {
        Ok(Accounts {
            metadata: read(&self.path())?,
            secrets: read(&self.folder.join(SECRETS_FILE))?,
        })
    }

    /// Changes the accounts under a lock. An error leaves both files alone.
    ///
    /// The tokens go first. If the second write fails, a token stays that no
    /// account names, and never an account without its token.
    pub fn change<T>(
        &self,
        change: impl FnOnce(&mut Accounts) -> Result<T, ClientError>,
    ) -> Result<T, ClientError> {
        let lock_path = self.folder.join("credentials.json.lock");
        let lock = fs::create_dir_all(&self.folder)
            .and_then(|()| {
                let mut options = fs::File::options();
                options.create(true).append(true).open(&lock_path)
            })
            .and_then(|file| file.lock().map(|()| file));
        let _lock = lock.map_err(|error| failed(&lock_path, &error.to_string()))?;
        let before = self.load()?;
        let mut after = before.clone();
        let changed = change(&mut after)?;
        if after.secrets != before.secrets {
            write(&self.folder.join(SECRETS_FILE), &after.secrets)?;
        }
        if after.metadata != before.metadata {
            write(&self.path(), &after.metadata)?;
        }
        Ok(changed)
    }
}

fn failed(path: &Path, reason: &str) -> ClientError {
    ClientError::auth(
        "credential_storage_failed",
        format!("{}: {reason}", path.display()),
    )
    .next(format!("repair {} or move it aside", path.display()))
}

fn read(path: &Path) -> Result<JsonMap, ClientError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(JsonMap::new()),
        Err(error) => return Err(failed(path, &error.to_string())),
    };
    // The text of a JSON error can quote the file.
    serde_json::from_slice(&bytes).map_err(|_| failed(path, "it is not a JSON object"))
}

fn write(path: &Path, content: &JsonMap) -> Result<(), ClientError> {
    if content.is_empty() {
        return match fs::remove_file(path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                Err(failed(path, &error.to_string()))
            }
            _ => Ok(()),
        };
    }
    let mut bytes =
        serde_json::to_vec_pretty(content).map_err(|error| failed(path, &error.to_string()))?;
    bytes.push(b'\n');
    // A linked file stays a link.
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    atomic_write_file(&target, &bytes, true).map_err(|error| failed(path, &error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_change_keeps_what_it_does_not_know_and_never_replaces_a_broken_file() {
        let folder = tempfile::tempdir().unwrap();
        let store = Store::at(folder.path().join("potpie"));
        let old = json!({ "active_pot_id": "p", "integrations": { "linear": { "a": 1 } } });
        fs::create_dir_all(folder.path().join("potpie")).unwrap();
        fs::write(store.path(), old.to_string()).unwrap();
        let sign_in = |accounts: &mut Accounts| {
            accounts.set_secret("github_token", " t0 ");
            accounts.set_provider("github", JsonMap::from_iter([("x".to_owned(), json!(2))]));
            Ok(())
        };
        store.change(sign_in).unwrap();
        let now = store.load().unwrap();
        assert_eq!(now.secret("github_token").as_deref(), Some("t0"));
        assert_eq!(now.metadata["active_pot_id"], "p");
        assert_eq!(now.provider("linear")["a"], 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let secrets = folder.path().join("potpie").join(SECRETS_FILE);
            let mode = fs::metadata(secrets).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }

        fs::write(store.path(), "{ broken").unwrap();
        assert!(store.change(sign_in).is_err());
        assert_eq!(fs::read_to_string(store.path()).unwrap(), "{ broken");
    }

    #[test]
    fn the_last_sign_out_leaves_no_file() {
        let folder = tempfile::tempdir().unwrap();
        let store = Store::at(folder.path().to_owned());
        let sign_in = |accounts: &mut Accounts| {
            accounts.set_secret("t", "s");
            accounts.set_provider("github", JsonMap::new());
            Ok(())
        };
        store.change(sign_in).unwrap();
        let sign_out = |accounts: &mut Accounts| {
            accounts.forget_secret("t");
            accounts.forget_provider("github");
            Ok(())
        };
        store.change(sign_out).unwrap();
        assert!(!store.path().exists() && !folder.path().join(SECRETS_FILE).exists());
    }
}
