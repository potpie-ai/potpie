//! The files of the embedding model, which only `potpie setup` downloads
//! (EMB-1 and EMB-2 in `spec/rust-port/core-invariants.md`).

use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use potpie_engine::embed::{is_calibrated_model, runtime_library, ORT_VERSION};
use sha2::{Digest, Sha256};

use crate::client::ClientError;

/// A file as it has to be on the disk.
struct Pinned {
    url: String,
    /// The name inside of the archive at `url`, if it is one.
    entry: Option<&'static str>,
    size: u64,
    sha256: &'static str,
}

const MODEL: &str = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/\
                     1110a243fdf4706b3f48f1d95db1a4f5529b4d41";

/// The library of ONNX Runtime for this machine, if there is one.
fn library() -> Option<Pinned> {
    let (archive, entry, size, sha256) = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => (
            "linux-x64-1.23.2.tgz",
            "lib/libonnxruntime.so.1.23.2",
            22_326_072,
            "13ab8084954fa4a47c777880180b90810d6020f021441395712b48a75b74c68b",
        ),
        ("linux", "aarch64") => (
            "linux-aarch64-1.23.2.tgz",
            "lib/libonnxruntime.so.1.23.2",
            18_693_384,
            "648ffa64fbe027ae27139109410900cf776a030dec2dbbac51053318cc44c286",
        ),
        ("macos", "aarch64") => (
            "osx-arm64-1.23.2.tgz",
            "lib/libonnxruntime.1.23.2.dylib",
            35_138_784,
            "d306d2bc768540766c7ed8a1e0ff05d2870c77a934ebeee4a7bafa1b732ef299",
        ),
        ("macos", "x86_64") => (
            "osx-x86_64-1.23.2.tgz",
            "lib/libonnxruntime.1.23.2.dylib",
            39_742_608,
            "8c9c78de65ea3786f987c0d980e9c1b13a3a5fbc6b3e2965ba05b450e6e4c054",
        ),
        ("windows", "x86_64") => (
            "win-x64-1.23.2.zip",
            "lib/onnxruntime.dll",
            14_186_016,
            "dec964ab1ee36cc9b0ae247d13b376627992fc57dec0454354017ab8fd84f1ea",
        ),
        ("windows", "aarch64") => (
            "win-arm64-1.23.2.zip",
            "lib/onnxruntime.dll",
            14_868_512,
            "99a11bb077f723a81d100fd98099f332e4178bbb7025ac10fd40699a0b82c2f0",
        ),
        _ => return None,
    };
    let releases = "https://github.com/microsoft/onnxruntime/releases/download";
    Some(Pinned {
        url: format!("{releases}/v{ORT_VERSION}/onnxruntime-{archive}"),
        entry: Some(entry),
        size,
        sha256,
    })
}

/// The files that the model needs under `cache`. None if this release has no
/// pinned files for that model or that machine.
fn files(cache: &Path, model: &str) -> Option<Vec<(PathBuf, Pinned)>> {
    if !is_calibrated_model(model) {
        return None;
    }
    let folder = cache.join("all-MiniLM-L6-v2");
    Some(vec![
        (runtime_library(cache), library()?),
        (
            folder.join("model.onnx"),
            Pinned {
                url: format!("{MODEL}/onnx/model.onnx"),
                entry: None,
                size: 90_405_214,
                sha256: "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
            },
        ),
        (
            folder.join("tokenizer.json"),
            Pinned {
                url: format!("{MODEL}/tokenizer.json"),
                entry: None,
                size: 466_247,
                sha256: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
            },
        ),
    ])
}

/// Downloads what is missing or wrong, and says whether it wrote anything.
pub async fn fetch(cache: &Path, model: &str) -> Result<bool, ClientError> {
    let Some(files) = files(cache, model) else {
        return Ok(false);
    };
    let mut missing = Vec::new();
    for (path, pinned) in files {
        if !pinned.is_at(&path) {
            missing.push((path, pinned));
        }
    }
    if missing.is_empty() {
        return Ok(false);
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(30))
        .build()
        .map_err(|error| failed("the model", error))?;
    for (path, pinned) in &missing {
        pinned.fetch(&client, path).await?;
    }
    Ok(true)
}

fn failed(what: &str, error: impl std::fmt::Display) -> ClientError {
    let message = format!("could not fetch {what}: {error}");
    let next = "run 'potpie setup' again, or 'potpie setup --embeddings local' for none";
    ClientError::unavailable("embedding_model_unavailable", message, Some(next.into()))
}

impl Pinned {
    fn is_at(&self, path: &Path) -> bool {
        let is_size = fs::metadata(path).is_ok_and(|found| found.len() == self.size);
        is_size
            && File::open(path)
                .and_then(|file| copy(file, std::io::sink(), self.size))
                .is_ok_and(|sum| sum == self.sha256)
    }

    async fn fetch(&self, client: &reqwest::Client, path: &Path) -> Result<(), ClientError> {
        let failed = |error: &dyn std::fmt::Display| failed(&self.url, error);
        let folder = path.parent().unwrap_or(path);
        fs::create_dir_all(folder).map_err(|error| failed(&error))?;
        // Neither file has a name that anybody looks for until it is right.
        let mut body = tempfile::tempfile_in(folder).map_err(|error| failed(&error))?;
        let answer = client.get(&self.url).send().await;
        let answer = answer.and_then(reqwest::Response::error_for_status);
        let mut answer = answer.map_err(|error| failed(&error))?;
        while let Some(part) = answer.chunk().await.map_err(|error| failed(&error))? {
            body.write_all(&part).map_err(|error| failed(&error))?;
        }
        self.place(body, folder, path)
            .map_err(|error| failed(&error))
    }

    fn place(&self, mut body: File, folder: &Path, path: &Path) -> std::io::Result<()> {
        use std::io::{Error, Seek};

        body.rewind()?;
        let mut whole = tempfile::NamedTempFile::new_in(folder)?;
        let sum = match self.entry {
            None => copy(body, &mut whole, self.size)?,
            Some(entry) if self.url.ends_with(".zip") => {
                let mut archive = zip::ZipArchive::new(BufReader::new(body))?;
                let is_it = |at: &usize| {
                    let name = archive.name_for_index(*at);
                    name.is_some_and(|name| name.is_ok_and(|name| name.ends_with(entry)))
                };
                let at = (0..archive.len()).find(is_it);
                let at = at.ok_or_else(|| Error::other(format!("it has no {entry}")))?;
                let file = archive.by_index(at)?;
                copy(file, &mut whole, self.size)?
            }
            Some(entry) => {
                let archive = flate2::read::GzDecoder::new(BufReader::new(body));
                let mut archive = tar::Archive::new(archive);
                let mut sum = None;
                for file in archive.entries()? {
                    let file = file?;
                    if file.path()?.ends_with(entry) {
                        sum = Some(copy(file, &mut whole, self.size)?);
                        break;
                    }
                }
                sum.ok_or_else(|| Error::other(format!("it has no {entry}")))?
            }
        };
        if sum != self.sha256 {
            let message = format!("its SHA-256 is {sum} and not {}", self.sha256);
            return Err(Error::other(message));
        }
        whole.as_file().sync_all()?;
        whole.persist(path)?;
        Ok(())
    }
}

/// Copies at most one byte more than `size`, and returns the SHA-256.
fn copy(from: impl Read, mut to: impl Write, size: u64) -> std::io::Result<String> {
    let mut from = from.take(size + 1);
    let mut sum = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    loop {
        let read = from.read(&mut buffer)?;
        if read == 0 {
            return Ok(format!("{:x}", sum.finalize()));
        }
        sum.update(&buffer[..read]);
        to.write_all(&buffer[..read])?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &[u8] = b"the library";
    const SUM: &str = "0ea2bff2393cf54f7adcc77a67a67a94d878e90b24b550f0f2fad783ecc78c4e";
    const OTHER: &str = "0000000000000000000000000000000000000000000000000000000000000000";

    fn archives() -> [(&'static str, Vec<u8>); 2] {
        let mut zipped = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        zipped.start_file("runtime/lib/one.so", options).unwrap();
        zipped.write_all(TEXT).unwrap();
        let zipped = zipped.finish().unwrap().into_inner();

        let packed = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut packed = tar::Builder::new(packed);
        let mut header = tar::Header::new_gnu();
        header.set_size(TEXT.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        packed
            .append_data(&mut header, "./runtime/lib/one.so", TEXT)
            .unwrap();
        let packed = packed.into_inner().unwrap().finish().unwrap();
        [("runtime.zip", zipped), ("runtime.tgz", packed)]
    }

    /// EMB-2.
    #[test]
    fn a_file_gets_its_name_only_with_the_right_content() {
        let folder = tempfile::tempdir().unwrap();
        for (name, bytes) in archives() {
            let pinned = |size, sha256| Pinned {
                url: format!("https://example.com/{name}"),
                entry: Some("lib/one.so"),
                size,
                sha256,
            };
            let place = |pinned: &Pinned, path: &Path| {
                let mut body = tempfile::tempfile().unwrap();
                body.write_all(&bytes).unwrap();
                pinned.place(body, folder.path(), path)
            };
            let path = folder.path().join(name);
            let size = TEXT.len() as u64;
            assert!(place(&pinned(size, OTHER), &path).is_err());
            assert!(place(&pinned(size - 2, SUM), &path).is_err());
            assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 0, "{name}");

            let right = pinned(size, SUM);
            place(&right, &path).unwrap();
            assert!(right.is_at(&path));
            fs::write(&path, b"the librarx").unwrap();
            assert!(!right.is_at(&path));
            fs::remove_file(&path).unwrap();
        }
    }
}
