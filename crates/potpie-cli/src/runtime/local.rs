//! The stores of a Potpie home.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use potpie_engine::embed::{ConfigurableEmbedder, EmbedderMode};
use potpie_engine::Stores;
use potpie_store::{Embedder, LocalStoreOptions, StoreError};
use potpie_store_local::{LmdbStore, SqliteResourceStore};

use crate::runtime::config::ConfigStore;

/// Opens the stores under `home`, and makes them if they are not there. A home
/// of an older release is refused (`UPG-1`).
pub fn open_stores(
    home: &Path,
    options: LocalStoreOptions,
    embedder: Option<ConfigurableEmbedder>,
) -> Result<Stores, StoreError> {
    let folder = crate::runtime::upgrade::stores_folder(home)
        .map_err(|error| StoreError::Validation(error.to_string()))?;
    let store = Arc::new(LmdbStore::open(folder.join("graphs"), options)?);
    Ok(Stores {
        graph: store.clone(),
        plans: store.clone(),
        inbox: Some(store),
        resources: Some(Arc::new(SqliteResourceStore::open(
            folder.join("documents"),
            options,
        )?)),
        embedder: embedder.map(|one| Arc::new(one) as Arc<dyn Embedder>),
        profile: "lmdb",
    })
}

/// Resolve the active `ConfigurableEmbedder` from `ConfigStore` (`embedder`,
/// `embedding_model`, `embedding_cache`).
pub fn build_embedder_from_config(
    config: &ConfigStore,
) -> Result<Option<ConfigurableEmbedder>, StoreError> {
    let mode_raw = setting(config, "embedder")?.unwrap_or_else(|| "auto".to_string());
    let mode = EmbedderMode::parse(&mode_raw).ok_or_else(|| {
        StoreError::Validation(format!(
            "invalid embedder setting '{mode_raw}'; expected auto, onnx, local, or none"
        ))
    })?;
    let model = setting(config, "embedding_model")?;
    ConfigurableEmbedder::resolve(mode, model.as_deref(), &embedding_cache(config))
}

/// A default is for a setting that is absent, and not for a file that nobody
/// can read.
fn setting(config: &ConfigStore, key: &str) -> Result<Option<String>, StoreError> {
    let found = config.resolve(key, None, None);
    found
        .map(|found| found.value)
        .map_err(|error| StoreError::Validation(error.to_string()))
}

/// Where the files of the embedding model are.
pub fn embedding_cache(config: &ConfigStore) -> PathBuf {
    let chosen = config.resolve("embedding_cache", None, None).ok();
    let chosen = chosen.and_then(|found| found.value);
    let beside = || config.path().with_file_name("models").join("onnx");
    chosen.map_or_else(beside, PathBuf::from)
}

/// Resolve `LocalStoreOptions` from `ConfigStore` (including optional
/// `storage.memory_budget_mb` for bounded 4 MiB streaming vector scans).
pub fn local_store_options_from_config(
    config: &ConfigStore,
) -> Result<LocalStoreOptions, StoreError> {
    let mut opts = LocalStoreOptions::default();
    let key = "storage.memory_budget_mb";
    if let Some(raw) = setting(config, key)? {
        let megabytes = raw.trim().parse().map_err(|_| {
            StoreError::Validation(format!(
                "the setting {key} must be a whole number; run 'potpie config unset {key}'"
            ))
        })?;
        opts.memory_budget_mb = Some(megabytes);
    }
    Ok(opts)
}
