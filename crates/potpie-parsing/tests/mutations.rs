//! Damaged documents are refused. They never stop the process or run forever.
//!
//! `POTPIE_FUZZ_ROUNDS` sets how many damaged copies of each fixture to try,
//! and `POTPIE_FUZZ_SEED` where to start.

#![cfg(feature = "documents")]

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parsing_rs::documents::{parse_bytes, ParseOptions};
use parsing_rs::outline;
use rayon::prelude::*;

const LONGEST: Duration = Duration::from_secs(20);

/// xorshift64*, so that a seed names one damaged document.
struct Random(u64);

impl Random {
    fn next(&mut self, below: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let value = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (value >> 32) as usize % below.max(1)
    }
}

fn damage(bytes: &mut Vec<u8>, random: &mut Random) {
    for _ in 0..=random.next(8) {
        if bytes.is_empty() {
            return;
        }
        let at = random.next(bytes.len());
        let length = random.next(64).min(bytes.len() - at);
        match random.next(7) {
            0 => bytes[at] ^= 1 << random.next(8),
            1 => bytes[at] = [0, 0x7f, 0x80, 0xff, b'<', b'(', b'9'][random.next(7)],
            2 => bytes.truncate(at),
            3 => drop(bytes.drain(at..at + length)),
            4 => {
                let copy = bytes[at..at + length].to_vec();
                let to = random.next(bytes.len());
                bytes.splice(to..to, copy);
            }
            5 => {
                // Sizes and offsets are little-endian in most containers.
                let value = [0, 1, 0x7fff_ffff, 0xffff_ffff_u32][random.next(4)];
                for (byte, new) in bytes[at..].iter_mut().zip(value.to_le_bytes()) {
                    *byte = new;
                }
            }
            _ => {
                let digits = bytes.iter().enumerate();
                let digits = digits.filter(|(_, byte)| byte.is_ascii_digit());
                let digits: Vec<_> = digits.map(|(at, _)| at).collect();
                if !digits.is_empty() {
                    let at = digits[random.next(digits.len())];
                    bytes[at] = b'0' + random.next(10) as u8;
                    bytes.insert(at, b'0' + random.next(10) as u8);
                }
            }
        }
    }
}

/// Damages the parts of a zipped document, and zips them again. A damaged zip
/// file would seldom pass its checksums.
fn damage_part(bytes: &[u8], random: &mut Random) -> Option<Vec<u8>> {
    use std::io::{Cursor, Read, Write};
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).ok()?;
    let chosen = random.next(archive.len());
    let mut out = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for index in 0..archive.len() {
        let mut part = archive.by_index(index).ok()?;
        let mut content = Vec::new();
        part.read_to_end(&mut content).ok()?;
        if index == chosen {
            damage(&mut content, random);
        }
        let options = zip::write::SimpleFileOptions::default();
        out.start_file(part.name().ok()?, options).ok()?;
        out.write_all(&content).ok()?;
    }
    Some(out.finish().ok()?.into_inner())
}

fn setting(name: &str, default: u64) -> u64 {
    let value = std::env::var(name).ok();
    value
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[test]
fn a_damaged_document_is_refused_and_not_a_crash() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut documents: Vec<(String, Vec<u8>)> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap())
        .map(|entry| {
            let name = entry.file_name().into_string().unwrap();
            (name, std::fs::read(entry.path()).unwrap())
        })
        .collect();
    documents.sort();
    for (name, text) in [
        (
            "page.html",
            "<h1>A</h1><p>b <b>c</b></p><table><tr><td>1<td>2</table><ul><li>x</ul>",
        ),
        ("rows.csv", "name,\"a \"\"b\"\"\"\n1,2\n\"x\ny\",3\n"),
        (
            "rows.jsonl",
            "{\"a\": 1, \"b\": [1, {\"c\": null}]}\n{\"a\": \"\\u00e9\"}\n",
        ),
        (
            "page.md",
            "# A\n\n```x\n# no\n```\n\n## B\n\n| a | b |\n|---|---|\n| 1 | 2 |\n",
        ),
    ] {
        documents.push((name.to_owned(), text.as_bytes().to_vec()));
    }

    let (rounds, seed) = (
        setting("POTPIE_FUZZ_ROUNDS", 60),
        setting("POTPIE_FUZZ_SEED", 1),
    );
    let parsed = AtomicUsize::new(0);
    let cases: Vec<_> = (0..documents.len() as u64)
        .flat_map(|document| (seed..seed + rounds).map(move |seed| (document, seed)))
        .collect();
    let failures: Vec<String> = cases
        .into_par_iter()
        .filter_map(|(document, seed)| {
            let (name, original) = &documents[document as usize];
            let mut random = Random((seed << 8 | document).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let part = match random.next(4) {
                0 => None,
                _ => damage_part(original, &mut random),
            };
            let bytes = part.unwrap_or_else(|| {
                let mut bytes = original.clone();
                damage(&mut bytes, &mut random);
                bytes
            });
            let start = Instant::now();
            let options = ParseOptions {
                allow_degraded: seed % 2 == 0,
            };
            let outcome =
                std::panic::catch_unwind(|| parse_bytes(Path::new(name), &bytes, options));
            let took = start.elapsed();
            let failure = match outcome {
                Err(_) => "panicked".to_owned(),
                Ok(_) if took > LONGEST => format!("took {took:?}"),
                Ok(result) => {
                    parsed.fetch_add(usize::from(result.is_ok()), Ordering::Relaxed);
                    return None;
                }
            };
            Some(format!("{name} with seed {seed} {failure}"))
        })
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
    // Otherwise the damage only tests how documents are refused.
    assert!(parsed.into_inner() > 0);
}

#[test]
fn damaged_source_code_still_has_an_outline() {
    let samples = [
        ("a.py", "class A(B):\n    @x\n    def f(self, *a) -> int:\n        return f'{a!r}'\n"),
        ("a.js", "class A { f(x) { return `a${x}`; } }\nconst g = async (y) => /x[/]/.test(y);\n"),
        ("a.ts", "interface A<T> { f(x: T): void }\nexport type B = keyof A<string>;\n"),
        ("a.tsx", "export class C extends D<P> { render() { return <D b={this.a}>{a ? <E/> : null}</D>; } }\n"),
        ("a.c", "#define X(a) a##1\nstruct s { int a[3]; };\nstatic int f(struct s *p) { return p->a[0]; }\n"),
        ("a.cpp", "template <class T> struct A { T f() const { return T{}; } };\nint A<int>::g() { return 1; }\n"),
        ("a.cs", "namespace N { class A : B { public int F(int x) => x; } }\n"),
        ("a.go", "package a\n\ntype S struct{ x int }\n\nfunc (s *S) F() int { return s.x }\n"),
        ("A.java", "class A<T> extends B { @X int f(int x) { return x > 0 ? 1 : 2; } }\n"),
        ("a.rb", "module M\n  class A < B\n    def f(x) = \"a#{x}\"\n  end\nend\n"),
        ("a.php", "<?php class A { function f($x) { return <<<X\na $x\nX; } }\n"),
        ("a.rs", "impl<'a> A<'a> { fn f(&self) -> r#u8 { macro_rules! m { ($x:expr) => {} } 1 } }\n"),
        ("a.ex", "defmodule A do\n  def f(x), do: \"a#{x}\"\nend\n"),
        ("a.ml", "module A = struct let rec f x = match x with [] -> 0 | _ :: t -> 1 + f t end\n"),
        ("a.el", "(defun f (x) \"doc\" (let ((y `(,x))) y))\n"),
        ("A.elm", "module A exposing (..)\n\nf : Int -> Int\nf x =\n    x + 1\n"),
        ("a.ql", "import a\n\nclass A extends B { predicate f(int x) { x = 1 } }\n"),
    ];
    let folder = tempfile::tempdir().unwrap();
    for (name, text) in samples {
        let path = folder.path().join(name);
        std::fs::write(&path, text).unwrap();
        assert!(!outline(&path).unwrap().is_empty(), "{name}");
    }
    let (rounds, seed) = (
        setting("POTPIE_FUZZ_ROUNDS", 60),
        setting("POTPIE_FUZZ_SEED", 1),
    );
    samples.par_iter().for_each(|(name, text)| {
        let mut random = Random(seed | 1);
        for round in 0..rounds {
            let mut bytes = text.repeat(1 + random.next(3)).into_bytes();
            damage(&mut bytes, &mut random);
            let path = folder.path().join(format!("{round}-{name}"));
            std::fs::write(&path, String::from_utf8_lossy(&bytes).as_bytes()).unwrap();
            let start = Instant::now();
            outline(&path).unwrap();
            let took = start.elapsed();
            assert!(took < LONGEST, "{name} with seed {seed}, round {round}");
            std::fs::remove_file(&path).unwrap();
        }
    });
}
