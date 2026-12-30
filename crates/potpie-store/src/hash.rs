//! The built-in embedder: deterministic, with no model and no dependency.

use sha2::{Digest, Sha256};

use crate::{Embedder, StoreError};

/// Deterministic token vectors for local use without model files.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dims: usize,
    id: String,
}

impl HashEmbedder {
    /// Chooses the vector width, with a minimum of eight dimensions.
    pub fn new(dims: usize) -> Self {
        let d = dims.max(8);
        Self {
            dims: d,
            id: format!("hash:v1:{d}"),
        }
    }
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self::new(384)
    }
}

impl Embedder for HashEmbedder {
    fn embedder_id(&self) -> &str {
        &self.id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        let mut vec = vec![0.0_f32; self.dims];
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
        {
            let lower = token.to_ascii_lowercase();
            let digest = Sha256::digest(lower.as_bytes());
            let bucket = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) as usize
                % self.dims;
            let sign = if (digest[4] & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            vec[bucket] += sign;
        }
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        Ok(vec)
    }
}
