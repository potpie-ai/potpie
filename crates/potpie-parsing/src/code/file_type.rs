const KNOWN_BINARY_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "bmp", "tiff", "tif", "webp", "ico", "svg", "eps", "mp4", "avi",
    "mov", "wmv", "flv", "mkv", "webm", "mpeg", "mpg", "m4v", "mp3", "wav", "ogg", "flac", "aac",
    "wma", "m4a", "zip", "tar", "gz", "bz2", "xz", "rar", "7z", "deb", "rpm", "dmg", "pdf", "doc",
    "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "odp", "exe", "dll", "so", "dylib", "a",
    "o", "obj", "bin", "ttf", "otf", "woff", "woff2", "eot", "db", "sqlite", "sqlite3", "mdb",
    "class", "pyc", "pyo", "pyd", "swp", "swo", "lock", "psd", "ai",
];

const NON_TEXT_THRESHOLD: f64 = 0.30;

pub(crate) fn is_known_binary_extension(ext: &str) -> bool {
    KNOWN_BINARY_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

pub(crate) fn sample_is_binary(sample: &[u8]) -> bool {
    if sample.is_empty() {
        return false;
    }

    if sample.contains(&0) {
        return true;
    }
    // A sample may stop in the middle of a UTF-8 code point.
    match std::str::from_utf8(sample) {
        Ok(_) => return false,
        Err(error) if error.error_len().is_none() => return false,
        Err(_) => {}
    }

    let non_newline = sample.iter().filter(|&&b| b != b'\n' && b != b'\r').count();
    if non_newline == 0 {
        return false;
    }

    let non_printable = sample
        .iter()
        .filter(|&&b| {
            !b.is_ascii_graphic()
                && !b.is_ascii_whitespace()
                && b != 0x1B
                && b != 0x09
                && b != 0x0A
                && b != 0x0D
        })
        .count();

    non_printable as f64 / non_newline as f64 > NON_TEXT_THRESHOLD
}
