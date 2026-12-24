//! The stores of a Potpie home.

use std::path::Path;
use std::sync::Arc;

use potpie_embed_onnx::{ConfigurableEmbedder, EmbedderMode};
use potpie_engine::Stores;
use potpie_store_api::{Embedder, LocalStoreOptions, StoreError};
use potpie_store_lmdb::{LmdbStore, Sq8VectorIndex, SqliteResourceStore};

use crate::config::ConfigStore;

/// Opens the stores under `home`, and makes them if they are not there.
pub fn open_stores(
    home: &Path,
    options: LocalStoreOptions,
    embedder: Option<ConfigurableEmbedder>,
) -> Result<Stores, StoreError> {
    std::fs::create_dir_all(home).map_err(|error| {
        let home = home.display();
        StoreError::Internal(format!("cannot create the Potpie home {home}: {error}"))
    })?;
    let store = Arc::new(LmdbStore::open(home.join("graphs"), options)?);
    Ok(Stores {
        graph: store.clone(),
        plans: store.clone(),
        inbox: Some(store),
        vectors: Arc::new(Sq8VectorIndex::open(home.join("vectors"), options)?),
        resources: Some(Arc::new(SqliteResourceStore::open(
            home.join("resources"),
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
    let mode_raw = config
        .resolve("embedder", None, None)
        .ok()
        .and_then(|r| r.value)
        .unwrap_or_else(|| "auto".to_string());
    let mode = EmbedderMode::parse(&mode_raw).ok_or_else(|| {
        StoreError::Validation(format!(
            "invalid embedder setting '{mode_raw}'; expected auto, onnx, local, or none"
        ))
    })?;
    let model = config
        .resolve("embedding_model", None, None)
        .ok()
        .and_then(|r| r.value);
    let cache = config
        .resolve("embedding_cache", None, None)
        .ok()
        .and_then(|r| r.value)
        .map(std::path::PathBuf::from);
    ConfigurableEmbedder::resolve(mode, model.as_deref(), cache.as_deref())
}

/// Resolve `LocalStoreOptions` from `ConfigStore` (including optional
/// `storage.memory_budget_mb` for bounded 4 MiB streaming vector scans).
pub fn local_store_options_from_config(config: &ConfigStore) -> LocalStoreOptions {
    let mut opts = LocalStoreOptions::default();
    if let Some(raw) = config
        .resolve("storage.memory_budget_mb", None, None)
        .ok()
        .and_then(|r| r.value)
    {
        if let Ok(mb) = raw.trim().parse::<usize>() {
            opts.memory_budget_mb = Some(mb);
        }
    }
    opts
}
