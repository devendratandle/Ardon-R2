//! The missing-value rules live in `r2_types::na`. A function that reads
//! `na.rm` itself, or decides itself how a matrix cell turns into NA, starts
//! a second copy of a rule: this fails and names the line.

use std::path::{Path, PathBuf};

/// What only `na.rs` and `na/` may contain, and what to call instead.
const PRIVATE: [(&str, &str); 4] = [
    ("\"na.rm\"", "na::na_rm, na::na_rm_value or na::NA_RM"),
    ("is_nan() { None } else { Some(", "na::from_cell or na::from_cells"),
    ("const ABSENT", "na::ABSENT"),
    ("unwrap_or(f64::NAN)", "na::to_cell or na::NA_CELL (a plain NaN is not NA)"),
];

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() { sources(&path, out) } else if path.extension().is_some_and(|e| e == "rs") { out.push(path) }
    }
}

#[test]
fn no_function_has_its_own_missing_value_rule() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(crates).unwrap().flatten() {
        let src = entry.path().join("src");
        // the kernels sit below r2-types and hold loops, not rules
        if src.is_dir() && !entry.path().ends_with("r2-kernel") { sources(&src, &mut files); }
    }
    assert!(files.len() > 100, "found only {} source files", files.len());
    let own = crates.join("r2-types").join("src").join("na");
    let mut found = Vec::new();
    for f in files.iter().filter(|f| !f.starts_with(&own) && **f != own.with_extension("rs")) {
        for (n, line) in std::fs::read_to_string(f).unwrap().lines().enumerate() {
            for (text, instead) in PRIVATE {
                if line.contains(text) { found.push(format!("{}:{}: use {instead}", f.display(), n + 1)); }
            }
        }
    }
    assert!(found.is_empty(), "missing-value rules outside r2_types::na:\n{}", found.join("\n"));
}
