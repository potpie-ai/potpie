//! Hides credentials from what a reader sees.
//!
//! Enforces `RED-1` to `RED-3` from `spec/rust-port/core-invariants.md`.

use serde_json::{Map, Value};

const HIDDEN: &str = "[redacted]";
const MAX_NAME_CHARS: usize = 120;

/// Hides the credentials in every field of `fields` (RED-1).
pub fn redact(fields: &mut Map<String, Value>) {
    for (name, value) in fields {
        if is_credential(name) {
            *value = HIDDEN.into();
        } else {
            redact_value(value);
        }
    }
}

fn redact_value(value: &mut Value) {
    match value {
        Value::String(text) => {
            if let Some(safe) = redact_text(text) {
                *text = safe;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(redact_value),
        Value::Object(fields) => redact(fields),
        _ => {}
    }
}

/// `text` without the credentials in its JSON, or nothing if it has none
/// (RED-2).
pub fn redact_text(text: &str) -> Option<String> {
    if !text.contains('"') || !text.contains(':') {
        return None;
    }
    if let Ok(mut parsed @ (Value::Object(_) | Value::Array(_))) = serde_json::from_str(text) {
        let before = parsed.clone();
        redact_value(&mut parsed);
        if parsed != before {
            return Some(parsed.to_string());
        }
    }
    let mut safe = String::new();
    let mut kept = 0;
    let mut at = 0;
    while let Some(quote) = text[at..].find('"').map(|found| at + found) {
        let Some(field) = Field::at(text, quote) else {
            at = quote + 1;
            continue;
        };
        if is_credential(field.name) {
            safe.push_str(&text[kept..field.value]);
            safe.push_str("\"[redacted]\"");
            kept = field.end;
        }
        at = field.end;
    }
    (kept > 0).then(|| safe + &text[kept..])
}

/// One `"name": value` in a text.
struct Field<'a> {
    name: &'a str,
    /// Where the value starts and ends.
    value: usize,
    end: usize,
}

impl<'a> Field<'a> {
    /// The field whose name starts at `quote`. It must be the first thing on
    /// its line, or follow `{` or `,`.
    fn at(text: &'a str, quote: usize) -> Option<Self> {
        let before = text[..quote].trim_end_matches(char::is_whitespace);
        let starts_line = text[before.len()..quote].contains('\n');
        if !(before.is_empty() || starts_line || before.ends_with(['{', ','])) {
            return None;
        }
        let rest = &text[quote + 1..];
        let name = &rest[..rest.find('"')?];
        let plain = !name.is_empty() && !name.contains(['\\', '\r', '\n']);
        if !plain || name.chars().count() > MAX_NAME_CHARS {
            return None;
        }
        let rest = rest[name.len() + 1..].trim_start().strip_prefix(':')?;
        let mut value = text.len() - rest.trim_start().len();
        let mut end = match quoted_end(&text[value..]) {
            Some(length) => value + length,
            None => text[value..]
                .find([',', '\r', '\n', '}'])
                .map_or(text.len(), |length| value + length),
        };
        if end == value {
            // Nothing follows the colon but space, whose last character on a
            // line then counts as the value.
            let start = text.len() - rest.len();
            let space = &text[start..value];
            let (at, last) = space
                .char_indices()
                .rfind(|(_, c)| !matches!(c, '\r' | '\n'))?;
            value = start + at;
            end = value + last.len_utf8();
        }
        Some(Self { name, value, end })
    }
}

/// The length of the JSON string that `text` starts with.
fn quoted_end(text: &str) -> Option<usize> {
    let mut escaped = false;
    let inside = text.strip_prefix('"')?;
    for (at, c) in inside.char_indices() {
        match c {
            // The reference's pattern does not let an escape span a line.
            '\n' if escaped => return None,
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return Some(at + 2),
            _ => {}
        }
    }
    None
}

/// Whether the name of a field says that it holds a credential.
fn is_credential(name: &str) -> bool {
    let mut words = String::with_capacity(name.len() + 4);
    let mut previous = '_';
    for c in name.chars() {
        if c.is_ascii_uppercase() && (previous.is_ascii_lowercase() || previous.is_ascii_digit()) {
            words.push('_');
        }
        words.push(if c == '-' {
            '_'
        } else {
            c.to_ascii_lowercase()
        });
        previous = c;
    }
    let words: Vec<&str> = words.split('_').collect();
    let secret = |word: &&str| {
        let known = ["token", "password", "passwd", "secret", "cookie"];
        known.contains(word) || matches!(*word, "apikey" | "privatekey")
    };
    words.iter().any(secret)
        || words
            .windows(2)
            .any(|pair| matches!(pair, ["api" | "private", "key"]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// RED-1 to RED-3.
    #[test]
    fn only_the_values_of_credentials_are_hidden() {
        let mut claim = json!({
            "fact": "the token rotates daily: see \"auth\"",
            "tokens": 3,
            "properties": {
                "dbPassword": "p",
                "API-KEY": ["a"],
                "config": "{\"user\": \"u\", \"private_key\": \"k\"}",
                "fragment": "user: 1\n  \"secret\": \"a\\\"b\", \"n\": 1",
            },
        });
        redact(claim.as_object_mut().unwrap());
        let expected = json!({
            "fact": "the token rotates daily: see \"auth\"",
            "tokens": 3,
            "properties": {
                "dbPassword": "[redacted]",
                "API-KEY": "[redacted]",
                "config": "{\"private_key\":\"[redacted]\",\"user\":\"u\"}",
                "fragment": "user: 1\n  \"secret\": \"[redacted]\", \"n\": 1",
            },
        });
        assert_eq!(claim, expected);
    }
}
