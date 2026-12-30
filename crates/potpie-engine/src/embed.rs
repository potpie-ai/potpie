//! The native ONNX embedder, and the choice of embedder from configuration.
//!
//! Runs `sentence-transformers/all-MiniLM-L6-v2` (384-D) on CPU using
//! attention-masked mean pooling + unit L2 normalization, reading local model
//! files (`model.onnx` + `tokenizer.json`) and the ONNX Runtime library from a
//! folder that the caller names. It never downloads anything (EMB-1 in
//! `spec/rust-port/core-invariants.md`).
//!
//! Pure-Rust model discovery, pooling/normalization, and `embedder` mode
//! resolution (`auto | onnx | local | none`) are always compiled with zero C++
//! dependencies. Enabling the `onnx-runtime` feature activates live `ort` +
//! `tokenizers` inference.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "onnx-runtime")]
use std::sync::Mutex;

use potpie_store::HashEmbedder;
use potpie_store::{Embedder, StoreError};

/// Canonical model identifier used for local semantic search.
pub const DEFAULT_ONNX_MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";
/// Number of components produced by the default model.
pub const DEFAULT_ONNX_DIMS: usize = 384;
/// Default token limit per inference input.
pub const DEFAULT_MAX_SEQ_LEN: usize = 256;

/// Configured embedding mode (`embedder` setting in `~/.potpie/config.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbedderMode {
    /// Prefer local ONNX model if compiled & cached; otherwise fall back to
    /// built-in 384-D `HashEmbedder`.
    #[default]
    Auto,
    /// Require native ONNX embedder; fail with an actionable error if unavailable.
    Onnx,
    /// Always use built-in deterministic 384-D `HashEmbedder`.
    Local,
    /// Disable embeddings entirely (FTS5 lexical + graph-only).
    None,
}

impl EmbedderMode {
    /// Parses a configured embedding mode, returning `None` for unknown input.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "onnx" => Some(Self::Onnx),
            "local" | "hash" => Some(Self::Local),
            "none" | "off" | "disabled" => Some(Self::None),
            _ => None,
        }
    }

    /// Returns the configuration spelling of this mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Onnx => "onnx",
            Self::Local => "local",
            Self::None => "none",
        }
    }
}

/// Normalize short aliases (such as `all-MiniLM-L6-v2`) to canonical HuggingFace IDs.
pub fn canonical_model_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("all-minilm-l6-v2")
        || trimmed.eq_ignore_ascii_case(DEFAULT_ONNX_MODEL_ID)
    {
        DEFAULT_ONNX_MODEL_ID.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Only `sentence-transformers/all-MiniLM-L6-v2` carries calibrated thresholds.
pub fn is_calibrated_model(model_id: &str) -> bool {
    canonical_model_id(model_id) == DEFAULT_ONNX_MODEL_ID
}

/// The release of ONNX Runtime that `potpie setup` installs.
pub const ORT_VERSION: &str = "1.23.2";

/// Where `potpie setup` puts the library of ONNX Runtime (EMB-3).
pub fn runtime_library(cache_dir: &Path) -> PathBuf {
    use env::consts::{DLL_PREFIX, DLL_SUFFIX};
    cache_dir
        .join(format!("onnxruntime-{ORT_VERSION}"))
        .join(format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}"))
}

/// Discovered local ONNX model artifacts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxModelFiles {
    /// Model identity used to bind an index.
    pub model_id: String,
    /// Path to the ONNX weights.
    pub model_path: PathBuf,
    /// Path to the matching tokenizer definition.
    pub tokenizer_path: PathBuf,
}

fn check_dir_for_pair(dir: &Path, model_id: &str) -> Option<OnnxModelFiles> {
    let tokenizer = dir.join("tokenizer.json");
    if !tokenizer.is_file() {
        return None;
    }
    let candidates = [
        dir.join("model.onnx"),
        dir.join("model_quantized.onnx"),
        dir.join("onnx").join("model.onnx"),
        dir.join("onnx").join("model_quantized.onnx"),
    ];
    for model_path in candidates {
        if model_path.is_file() {
            return Some(OnnxModelFiles {
                model_id: model_id.to_string(),
                model_path,
                tokenizer_path: tokenizer,
            });
        }
    }
    None
}

/// Discover `model.onnx` + `tokenizer.json` inside `cache_dir` for `model_id`.
///
/// Supports:
/// - `<cache>/<short_name>/` (e.g. `all-MiniLM-L6-v2/`)
/// - `<cache>/<org>__<name>/` and `<cache>/<org>/<name>/`
/// - HuggingFace/fastembed cache layout `<cache>/models--<org>--<name>/snapshots/<rev>/`
/// - Flat `<cache>/model.onnx` + `<cache>/tokenizer.json`
pub fn discover_model_files(cache_dir: &Path, model_id: &str) -> Option<OnnxModelFiles> {
    let canonical = canonical_model_id(model_id);
    let short_name = canonical.rsplit('/').next().unwrap_or(&canonical);
    let double_underscore = canonical.replace('/', "__");
    let hf_slug = format!("models--{}", canonical.replace('/', "--"));

    let mut direct_dirs = vec![
        cache_dir.join(short_name),
        cache_dir.join(&double_underscore),
        cache_dir.join(&canonical),
        cache_dir.to_path_buf(),
    ];

    // Check HuggingFace / fastembed snapshots directories deterministically.
    let snapshots_dir = cache_dir.join(&hf_slug).join("snapshots");
    if let Ok(rd) = fs::read_dir(&snapshots_dir) {
        let mut revs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| p.is_dir())
            .collect();
        revs.sort();
        revs.reverse();
        direct_dirs.extend(revs);
    }

    for dir in direct_dirs {
        if let Some(found) = check_dir_for_pair(&dir, &canonical) {
            return Some(found);
        }
    }
    None
}

/// Attention-masked mean pooling followed by unit L2 normalization.
///
/// `token_embeddings` has flattened shape `[seq_len, hidden_size]` and
/// `attention_mask` has length `seq_len` (0 = padding, >0 = active token).
pub fn mean_pool_and_l2_normalize(
    token_embeddings: &[f32],
    attention_mask: &[i64],
    seq_len: usize,
    hidden_size: usize,
) -> Result<Vec<f32>, StoreError> {
    if hidden_size == 0 {
        return Err(StoreError::Validation(
            "hidden_size must be greater than zero".into(),
        ));
    }
    if attention_mask.len() != seq_len {
        return Err(StoreError::Validation(format!(
            "attention_mask length {} != seq_len {}",
            attention_mask.len(),
            seq_len
        )));
    }
    let expected = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| StoreError::Validation("token_embeddings dimensions overflow".into()))?;
    if token_embeddings.len() != expected {
        return Err(StoreError::Validation(format!(
            "token_embeddings length {} != seq_len * hidden_size ({})",
            token_embeddings.len(),
            expected
        )));
    }

    let mut sum = vec![0.0_f64; hidden_size];
    let mut active_tokens = 0.0_f64;
    for (t, &mask) in attention_mask.iter().enumerate() {
        if mask <= 0 {
            continue;
        }
        active_tokens += 1.0;
        let row = &token_embeddings[t * hidden_size..(t + 1) * hidden_size];
        for (acc, &val) in sum.iter_mut().zip(row.iter()) {
            *acc += val as f64;
        }
    }

    if active_tokens == 0.0 {
        return Ok(vec![0.0_f32; hidden_size]);
    }

    let inv_count = 1.0 / active_tokens;
    let mut norm_sq = 0.0_f64;
    for val in &mut sum {
        *val *= inv_count;
        norm_sq += *val * *val;
    }

    let norm = norm_sq.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Ok(vec![0.0_f32; hidden_size]);
    }
    let inv_norm = 1.0 / norm;
    Ok(sum.into_iter().map(|v| (v * inv_norm) as f32).collect())
}

/// Local model files and CPU inference limits.
#[derive(Debug, Clone)]
pub struct OnnxEmbedderConfig {
    /// Model to resolve under the cache.
    pub model_id: String,
    /// Root directory to search for model files.
    pub cache_dir: PathBuf,
    /// Maximum tokens retained per input.
    pub max_seq_len: usize,
    /// CPU threads available within each inference operation.
    pub intra_threads: usize,
}

impl OnnxEmbedderConfig {
    /// Selects a model and cache with the default inference limits.
    pub fn new(model_id: &str, cache_dir: &Path) -> Self {
        Self {
            model_id: canonical_model_id(model_id),
            cache_dir: cache_dir.to_owned(),
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            intra_threads: 4,
        }
    }
}

/// Native Rust ONNX Runtime embedder (`all-MiniLM-L6-v2` by default).
pub struct OnnxEmbedder {
    embedder_id: String,
    dims: usize,
    #[cfg(feature = "onnx-runtime")]
    max_seq_len: usize,
    #[cfg(feature = "onnx-runtime")]
    tokenizer: tokenizers::Tokenizer,
    #[cfg(feature = "onnx-runtime")]
    session: Mutex<ort::session::Session>,
    #[cfg(feature = "onnx-runtime")]
    expects_token_type_ids: bool,
}

impl std::fmt::Debug for OnnxEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxEmbedder")
            .field("embedder_id", &self.embedder_id)
            .field("dims", &self.dims)
            .finish()
    }
}

impl OnnxEmbedder {
    /// Whether this binary was compiled with the `onnx-runtime` feature.
    pub const fn is_runtime_compiled() -> bool {
        cfg!(feature = "onnx-runtime")
    }

    /// Loads a local model and tokenizer or reports a configuration or runtime error.
    #[cfg(feature = "onnx-runtime")]
    pub fn load(config: OnnxEmbedderConfig) -> Result<Self, StoreError> {
        let cache_dir = config.cache_dir;
        let canonical = canonical_model_id(&config.model_id);
        let files = discover_model_files(&cache_dir, &canonical).ok_or_else(|| {
            StoreError::Validation(format!(
                "ONNX model {canonical:?} not found in {} (expected model.onnx + tokenizer.json)",
                cache_dir.display()
            ))
        })?;

        let tokenizer = load_tokenizer(&files.tokenizer_path).map_err(|e| {
            StoreError::Internal(format!(
                "load tokenizer {}: {e}",
                files.tokenizer_path.display()
            ))
        })?;

        // `ort` panics if it has to look for a library and finds none, and the
        // search path of Windows has an old one.
        let library = match env::var_os("ORT_DYLIB_PATH") {
            Some(path) if !path.is_empty() => PathBuf::from(path),
            _ => runtime_library(&cache_dir),
        };
        let env = ort::init_from(&library)
            .map_err(|e| {
                StoreError::Validation(format!("ONNX Runtime {}: {e}", library.display()))
            })?
            .build()
            .map_err(|e| StoreError::Internal(format!("ort init environment: {e}")))?;

        let session = ort::session::Session::builder(&env)
            .map_err(|e| StoreError::Internal(format!("ort session builder: {e}")))?
            .with_intra_threads(config.intra_threads.max(1))
            .map_err(|e| StoreError::Internal(format!("ort intra threads: {e}")))?
            .commit_from_file(&files.model_path)
            .map_err(|e| {
                StoreError::Internal(format!(
                    "load ONNX model {}: {e}",
                    files.model_path.display()
                ))
            })?;

        let expects_token_type_ids = session
            .inputs()
            .iter()
            .any(|inp| inp.name() == "token_type_ids");

        let dims = DEFAULT_ONNX_DIMS;
        let embedder_id = format!("onnx:{canonical}:{dims}");
        Ok(Self {
            embedder_id,
            dims,
            max_seq_len: config.max_seq_len.max(8),
            tokenizer,
            session: Mutex::new(session),
            expects_token_type_ids,
        })
    }

    /// Returns a validation error because this build lacks `onnx-runtime`.
    #[cfg(not(feature = "onnx-runtime"))]
    pub fn load(config: OnnxEmbedderConfig) -> Result<Self, StoreError> {
        let canonical = canonical_model_id(&config.model_id);
        Err(StoreError::Validation(format!(
            "ONNX embedder {canonical:?} requires the `onnx-runtime` Cargo feature \
             (or set embedder=local / embedder=auto to use built-in 384-D HashEmbedder)"
        )))
    }
}

/// The file asks for 128 tokens, cut or filled up. That loses half of a long
/// passage and makes a short claim cost four times as much.
#[cfg(feature = "onnx-runtime")]
fn load_tokenizer(path: &Path) -> tokenizers::Result<tokenizers::Tokenizer> {
    let mut settings: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
    settings["truncation"] = serde_json::Value::Null;
    settings["padding"] = serde_json::Value::Null;
    tokenizers::from_bytes(serde_json::to_vec(&settings)?)
}

#[cfg(feature = "onnx-runtime")]
impl Embedder for OnnxEmbedder {
    fn embedder_id(&self) -> &str {
        &self.embedder_id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        let mut batch = self.embed_batch(&[text])?;
        batch
            .pop()
            .ok_or_else(|| StoreError::Internal("ONNX embed_batch returned empty result".into()))
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, StoreError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = texts.len();
        let mut encodings = Vec::with_capacity(batch_size);
        let mut max_len = 1usize;
        let enc_opts = tokenizers::EncodeOptions::default();
        for &t in texts {
            let mut batch_enc = self
                .tokenizer
                .encode(t, &enc_opts)
                .wait()
                .map_err(|e| StoreError::Internal(format!("tokenize input: {e}")))?;
            let enc = batch_enc
                .pop()
                .ok_or_else(|| StoreError::Internal("tokenizer returned empty encoding".into()))?;
            let capped = enc.ids().len().min(self.max_seq_len);
            max_len = max_len.max(capped);
            encodings.push(enc);
        }

        let mut input_ids = vec![0_i64; batch_size * max_len];
        let mut attention_mask = vec![0_i64; batch_size * max_len];
        let mut token_type_ids = vec![0_i64; batch_size * max_len];

        for (b, enc) in encodings.iter().enumerate() {
            let ids = enc.ids();
            let mask = enc.attention_mask();
            let types = enc.type_ids();
            let len = ids.len().min(max_len);
            let base = b * max_len;
            for i in 0..len {
                input_ids[base + i] = ids[i] as i64;
                attention_mask[base + i] = mask.map_or(1_i64, |m| m[i] as i64);
                token_type_ids[base + i] = types.map_or(0_i64, |ty| ty[i] as i64);
            }
            // The model expects its end mark on a text that was cut, too.
            if let (true, Some(end)) = (ids.len() > len, ids.last()) {
                input_ids[base + len - 1] = *end as i64;
            }
        }

        let shape = [batch_size, max_len];
        let ids_val = ort::value::Tensor::from_array((shape, input_ids))
            .map_err(|e| StoreError::Internal(format!("ort input_ids tensor: {e}")))?;
        let mask_val = ort::value::Tensor::from_array((shape, attention_mask.clone()))
            .map_err(|e| StoreError::Internal(format!("ort attention_mask tensor: {e}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| StoreError::Internal("poisoned ONNX session lock".into()))?;

        let outputs = if self.expects_token_type_ids {
            let type_val = ort::value::Tensor::from_array((shape, token_type_ids))
                .map_err(|e| StoreError::Internal(format!("ort token_type_ids tensor: {e}")))?;
            session
                .run(ort::inputs![
                    "input_ids" => ids_val,
                    "attention_mask" => mask_val,
                    "token_type_ids" => type_val,
                ])
                .map_err(|e| StoreError::Internal(format!("ort run: {e}")))?
        } else {
            session
                .run(ort::inputs![
                    "input_ids" => ids_val,
                    "attention_mask" => mask_val,
                ])
                .map_err(|e| StoreError::Internal(format!("ort run: {e}")))?
        };

        let (out_shape, out_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| StoreError::Internal(format!("extract ONNX output tensor: {e}")))?;

        let dims_slice: &[i64] = out_shape;
        let mut results = Vec::with_capacity(batch_size);
        match dims_slice {
            [b, seq, hidden] if *b as usize == batch_size && *seq as usize == max_len => {
                let hidden = *hidden as usize;
                let stride = max_len * hidden;
                for row in 0..batch_size {
                    let tokens = &out_data[row * stride..(row + 1) * stride];
                    let mask = &attention_mask[row * max_len..(row + 1) * max_len];
                    results.push(mean_pool_and_l2_normalize(tokens, mask, max_len, hidden)?);
                }
            }
            [b, hidden] if *b as usize == batch_size => {
                // Already pooled output tensor `[batch, hidden]`.
                let hidden = *hidden as usize;
                let ones = [1_i64];
                for row in 0..batch_size {
                    let vec_slice = &out_data[row * hidden..(row + 1) * hidden];
                    results.push(mean_pool_and_l2_normalize(vec_slice, &ones, 1, hidden)?);
                }
            }
            other => {
                return Err(StoreError::Internal(format!(
                    "unexpected ONNX output tensor shape: {other:?}"
                )));
            }
        }
        Ok(results)
    }
}

#[cfg(not(feature = "onnx-runtime"))]
impl Embedder for OnnxEmbedder {
    fn embedder_id(&self) -> &str {
        &self.embedder_id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed(&self, _text: &str) -> Result<Vec<f32>, StoreError> {
        Err(StoreError::Validation(
            "ONNX runtime feature not compiled".into(),
        ))
    }
}

/// Runtime-selectable embedder backed by either [`OnnxEmbedder`] or [`HashEmbedder`].
#[derive(Debug)]
pub enum ConfigurableEmbedder {
    /// Deterministic features without model files.
    Hash(HashEmbedder),
    /// Local inference with a loaded model.
    Onnx(OnnxEmbedder),
}

impl ConfigurableEmbedder {
    /// Creates a hashing embedder without loading ONNX Runtime.
    pub fn local_hash() -> Self {
        Self::Hash(HashEmbedder::new(DEFAULT_ONNX_DIMS))
    }

    /// Resolve an embedder according to `EmbedderMode` (`auto|onnx|local|none`).
    pub fn resolve(
        mode: EmbedderMode,
        model_id: Option<&str>,
        cache_dir: &Path,
    ) -> Result<Option<Self>, StoreError> {
        let model_id = model_id.unwrap_or(DEFAULT_ONNX_MODEL_ID);
        let cfg = OnnxEmbedderConfig::new(model_id, cache_dir);
        match mode {
            EmbedderMode::None => Ok(None),
            EmbedderMode::Local => Ok(Some(Self::local_hash())),
            EmbedderMode::Onnx => Ok(Some(Self::Onnx(OnnxEmbedder::load(cfg)?))),
            EmbedderMode::Auto => {
                if OnnxEmbedder::is_runtime_compiled() {
                    if let Ok(onnx) = OnnxEmbedder::load(cfg) {
                        return Ok(Some(Self::Onnx(onnx)));
                    }
                }
                Ok(Some(Self::local_hash()))
            }
        }
    }
}

impl Embedder for ConfigurableEmbedder {
    fn embedder_id(&self) -> &str {
        match self {
            Self::Hash(h) => h.embedder_id(),
            Self::Onnx(o) => o.embedder_id(),
        }
    }

    fn dimensions(&self) -> usize {
        match self {
            Self::Hash(h) => h.dimensions(),
            Self::Onnx(o) => o.dimensions(),
        }
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        match self {
            Self::Hash(h) => h.embed(text),
            Self::Onnx(o) => o.embed(text),
        }
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, StoreError> {
        match self {
            Self::Hash(h) => h.embed_batch(texts),
            Self::Onnx(o) => o.embed_batch(texts),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn canonical_model_id_normalizes_minilm_alias() {
        assert_eq!(
            canonical_model_id("all-MiniLM-L6-v2"),
            "sentence-transformers/all-MiniLM-L6-v2"
        );
        assert!(is_calibrated_model("all-MiniLM-L6-v2"));
        assert!(is_calibrated_model(
            "sentence-transformers/all-MiniLM-L6-v2"
        ));
        assert!(!is_calibrated_model("all-mpnet-base-v2"));
    }

    #[test]
    fn mean_pooling_ignores_padding_and_unit_normalizes() {
        // Two active tokens [3, 0] and [1, 4], one padded token [100, 100].
        // Mean over active tokens = [2, 2] -> unit normalized = [1/sqrt(2), 1/sqrt(2)].
        let tokens = [3.0_f32, 0.0, 1.0, 4.0, 100.0, 100.0];
        let mask = [1_i64, 1, 0];
        let out = mean_pool_and_l2_normalize(&tokens, &mask, 3, 2).unwrap();
        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert!((out[0] - expected).abs() < 1e-6);
        assert!((out[1] - expected).abs() < 1e-6);

        // All-zero mask produces a zero vector cleanly without NaN.
        let zero = mean_pool_and_l2_normalize(&tokens, &[0, 0, 0], 3, 2).unwrap();
        assert_eq!(zero, vec![0.0, 0.0]);
    }

    #[test]
    fn discovers_direct_and_huggingface_snapshot_layouts() {
        let dir = TempDir::new().unwrap();
        let snap = dir
            .path()
            .join("models--sentence-transformers--all-MiniLM-L6-v2")
            .join("snapshots")
            .join("rev-abc");
        fs::create_dir_all(snap.join("onnx")).unwrap();
        fs::write(snap.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap.join("onnx").join("model.onnx"), b"fake").unwrap();

        let found = discover_model_files(dir.path(), "all-MiniLM-L6-v2").unwrap();
        assert_eq!(found.model_id, DEFAULT_ONNX_MODEL_ID);
        assert!(found.model_path.ends_with("onnx/model.onnx"));
        assert!(found.tokenizer_path.ends_with("tokenizer.json"));
    }

    #[test]
    fn embedder_mode_resolution_honors_auto_local_none_and_onnx() {
        let dir = TempDir::new().unwrap();
        let none = ConfigurableEmbedder::resolve(EmbedderMode::None, None, dir.path()).unwrap();
        assert!(none.is_none());

        let local = ConfigurableEmbedder::resolve(EmbedderMode::Local, None, dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(local.embedder_id(), "hash:v1:384");
        assert_eq!(local.dimensions(), 384);

        let auto = ConfigurableEmbedder::resolve(EmbedderMode::Auto, None, dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(auto.embedder_id(), "hash:v1:384");

        // Explicit `onnx` fails clearly when model/runtime is absent.
        let err = ConfigurableEmbedder::resolve(EmbedderMode::Onnx, None, dir.path()).unwrap_err();
        assert!(matches!(err, StoreError::Validation(_)));
    }
}
