//! Package machinery: `library()` / `require()` / `detach()`,
//! `installed.packages()`, `.libPaths()`, and the disk-loading helpers.
//!
//! Split out of `lib.rs` so the evaluator (the hot path) and the package
//! loader evolve independently — editing one no longer forces the other
//! to re-parse. None of this is on the per-expression hot path; it runs
//! only when a user (re)loads or detaches a package.
//!
//! `use super::*` pulls in the crate-root names (`Engine`, `gv`, `mkpkg`,
//! `rbool`, `registry_tables`, the `r2_types`/`std` imports, etc.) — a
//! child module can name its parent's private items. The `soutln!` macro
//! is in textual scope because this module is declared after it in `lib.rs`.

use super::*;

pub(crate) fn bi_library(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let name = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA package name".into(), kind: ErrKind::Runtime })?,
        // library(stats) without quotes — symbol
        _ => return err!(Runtime, "library() needs a package name (character string)"),
    };

    // 1. Check if already loaded and attached
    let already = e.registry.layers.iter().any(|l| l.name == name);
    if already {
        soutln!("package '{}' is already loaded", name);
        return Ok(RVal::Null);
    }

    // 2. Try to re-attach a known base package (compiled into binary)
    let base_result = try_reload_base(e, &name);
    if base_result {
        soutln!("Loading package: '{}'", name);
        // Print masking warnings
        for w in e.drain_warnings() { soutln!("{}", w); }
        return Ok(RVal::Null);
    }

    // 3. Try to load from disk (addon package)
    let loaded = e.attach_package(&name)?;
    if loaded {
        soutln!("Loading package: '{}'", name);
        for w in e.drain_warnings() { soutln!("{}", w); }
        return Ok(RVal::Null);
    }

    err!(Runtime, "there is no package called '{}'", name)
}

pub(crate) fn bi_require(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    match bi_library(e, a, env) {
        Ok(_) => Ok(rbool(true)),
        Err(e) => {
            soutln!("Warning: {}", e.msg);
            Ok(rbool(false))
        }
    }
}

pub(crate) fn bi_detach(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let name = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA package name".into(), kind: ErrKind::Runtime })?,
        _ => return err!(Runtime, "detach() needs a package name"),
    };

    // Strip "package:" prefix if present (R compatibility)
    let name = name.strip_prefix("package:").unwrap_or(&name).to_string();

    match e.detach_package(&name) {
        Ok(restored) => {
            soutln!("Detached package: '{}'", name);
            if !restored.is_empty() {
                soutln!("Restored functions: {}", restored.join(", "));
            }
            Ok(RVal::Null)
        }
        Err(msg) => err!(Runtime, "{}", msg),
    }
}

pub(crate) fn bi_installed_packages(e: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // Show base packages (always available)
    soutln!("{:<20} {:<10} {}", "Package", "Version", "Tier");


    // Built-in base packages
    let base_pkgs = vec![
        ("base", "0.1.0", "base"),
        ("stats", "0.1.0", "base"),
        ("graphics", "0.1.0", "base"),
        ("utils", "0.1.0", "base"),
        ("datasets", "0.1.0", "base"),
    ];
    for (name, ver, tier) in &base_pkgs {
        let status = if e.registry.layers.iter().any(|l| l.name == *name) { "loaded" } else { "available" };
        soutln!("{:<20} {:<10} {} [{}]", name, ver, tier, status);
    }

    // Installed addons from disk
    for (name, info) in &e.installed {
        let status = if e.registry.layers.iter().any(|l| l.name == *name) { "loaded" } else { "installed" };
        soutln!("{:<20} {:<10} addon [{}]", name, info.version, status);
    }

    // Scan disk for packages not yet discovered
    for lib_path in &e.lib_paths.clone() {
        let path = std::path::Path::new(lib_path);
        if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let pkg_name = entry.file_name().to_string_lossy().to_string();
                    if !e.installed.contains_key(&pkg_name)
                        && entry.path().join("MANIFEST.toml").exists()
                    {
                        soutln!("{:<20} {:<10} addon [installed]", pkg_name, "?");
                    }
                }
            }
        }
    }

    Ok(RVal::Null)
}

pub(crate) fn bi_lib_paths(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if a.is_empty() {
        // Get: show current paths
        let paths: Vec<Character> = e.lib_paths.iter().map(|p| Some(Arc::from(p.as_str()))).collect();
        Ok(RVal::Character(paths.into(), Attrs::default()))
    } else {
        // Set: update paths
        match &gv(a, 0) {
            RVal::Character(v, _) => {
                e.lib_paths = v.iter().filter_map(|x| x.as_ref().map(|s| s.to_string())).collect();
                soutln!("Library paths updated");
                Ok(RVal::Null)
            }
            _ => err!(Runtime, ".libPaths() needs character vector"),
        }
    }
}

// ── Helper: re-attach a base package that was detached ───────────────

fn try_reload_base(e: &mut Engine, name: &str) -> bool {
    // Tables come from `registry_tables` — the same source `Engine::new()`
    // uses — so a detach+reload can never diverge from startup.
    match name {
        "base" => {
            e.registry.add_layer(mkpkg("base", PackageTier::Base, registry_tables::base_table()));
            true
        }
        "stats" => {
            e.registry.add_layer(mkpkg("stats", PackageTier::Base, registry_tables::stats_table()));
            true
        }
        "graphics" => {
            e.registry.add_layer(mkpkg("graphics", PackageTier::Base, registry_tables::graphics_table()));
            true
        }
        "utils" => {
            e.registry.add_layer(mkpkg("utils", PackageTier::Base, registry_tables::utils_table()));
            true
        }
        _ => false,
    }
}

