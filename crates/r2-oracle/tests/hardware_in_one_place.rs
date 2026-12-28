//! `r2_oracle::hardware` alone asks what the machine has. A private check
//! ignores `R2_SIMD`, so the older path could no longer be tested here.

use std::path::{Path, PathBuf};

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() { sources(&path, out) } else if path.extension().is_some_and(|e| e == "rs") { out.push(path) }
    }
}

#[test]
fn no_function_asks_the_hardware_itself() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(crates).unwrap().flatten() {
        let src = entry.path().join("src");
        if src.is_dir() { sources(&src, &mut files); }
    }
    assert!(files.len() > 100, "found only {} source files", files.len());
    let own = crates.join("r2-oracle").join("src").join("hardware.rs");
    let mut found = Vec::new();
    for f in files.iter().filter(|f| **f != own) {
        for (n, line) in std::fs::read_to_string(f).unwrap().lines().enumerate() {
            if ["is_x86_feature_detected!(", "available_parallelism()"].iter().any(|t| line.contains(t)) { found.push(format!("{}:{}", f.display(), n + 1)); }
        }
    }
    assert!(found.is_empty(), "use r2_oracle::hardware in:\n{}", found.join("\n"));
}
