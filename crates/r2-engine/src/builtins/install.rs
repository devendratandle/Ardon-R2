//! `install.packages()` and what it uses: packages from a folder, a zip
//! file or GitHub, and `uninstall()`.

use r2_types::*;

use crate::{err, gv, Engine};


// ═══════════════════════════════════════════════════════════════════════
// Phase R.S.4 — Addon installers (r2-pkg backed)
//
// install.from.dir("path/to/pkg")
//   Validates package.r2 manifest and copies into ~/.r2/packages/<name>/
//
// install.from.zip("path/to/pkg.zip")
//   Extracts into a tmp dir then delegates to install_from_dir. Uses the
//   system `unzip` (or `tar -xf` on Windows 10+) — no Rust zip dep.
//
// install.from.github("user/repo" [, ref="main"])
//   Shells out to `git clone --depth 1` into a tmp dir, then installs.
//
// uninstall("name")
//   Removes the package directory; library() of it afterwards will fail.
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_install_from_dir(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let path = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA path".into(), kind: ErrKind::Runtime })?,
        _ => return err!(Runtime, "install.from.dir() needs a path (character string)"),
    };
    let m = r2_pkg::install_from_dir(std::path::Path::new(&path))
        .map_err(|e| R2Err { msg: format!("{}", e), kind: ErrKind::Runtime })?;
    soutln!("* installing package '{}' (version {}) from {}", m.name, m.version, path);
    soutln!("* DONE — load with library(\"{}\")", m.name);
    Ok(RVal::Null)
}

pub(crate) fn bi_install_from_zip(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let zip_path = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA path".into(), kind: ErrKind::Runtime })?,
        _ => return err!(Runtime, "install.from.zip() needs a zip path"),
    };
    let zip = std::path::Path::new(&zip_path);
    if !zip.exists() {
        return err!(Runtime, "zip file not found: {}", zip_path);
    }
    // Extract to a tmp directory using the platform's unzip/tar tool.
    let tmp = std::env::temp_dir().join(format!("r2-install-{}", std::process::id()));
    std::fs::create_dir_all(&tmp)
        .map_err(|e| R2Err { msg: format!("cannot create tmp dir: {}", e), kind: ErrKind::Runtime })?;

    // Try `tar -xf` first (available on Windows 10+, macOS, Linux).
    let status = std::process::Command::new("tar")
        .arg("-xf").arg(zip)
        .arg("-C").arg(&tmp)
        .status();
    if !matches!(&status, Ok(s) if s.success()) {
        // Fall back to `unzip`.
        let status2 = std::process::Command::new("unzip")
            .arg("-q").arg(zip).arg("-d").arg(&tmp)
            .status();
        if !matches!(status2, Ok(s) if s.success()) {
            let _ = std::fs::remove_dir_all(&tmp);
            return err!(Runtime, "could not extract '{}' — neither `tar` nor `unzip` succeeded. Install one or extract manually then use install.from.dir().", zip_path);
        }
    }

    // Find the package root inside tmp (top-level dir containing package.r2,
    // OR tmp itself if the zip was extracted flat).
    let src_dir = find_pkg_root(&tmp)
        .ok_or_else(|| R2Err { msg: format!("no package.r2 found inside '{}'", zip_path), kind: ErrKind::Runtime })?;

    let m = r2_pkg::install_from_dir(&src_dir)
        .map_err(|e| R2Err { msg: format!("{}", e), kind: ErrKind::Runtime })?;
    let _ = std::fs::remove_dir_all(&tmp);
    soutln!("* installing package '{}' (version {}) from {}", m.name, m.version, zip_path);
    soutln!("* DONE — load with library(\"{}\")", m.name);
    Ok(RVal::Null)
}

pub(crate) fn bi_install_from_github(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let spec = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA repo".into(), kind: ErrKind::Runtime })?,
        _ => return err!(Runtime, "install.from.github() needs a repo spec like \"user/repo\""),
    };
    // Optional ref="branch_or_tag" arg.
    let git_ref: Option<String> = a.iter()
        .find(|x| x.name.as_deref() == Some("ref"))
        .and_then(|x| match &x.value {
            RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string()),
            _ => None,
        });

    let url = if spec.starts_with("http://") || spec.starts_with("https://") || spec.starts_with("git@") {
        spec.clone()
    } else if spec.contains('/') {
        format!("https://github.com/{}.git", spec)
    } else {
        return err!(Runtime, "github spec must be \"user/repo\" or a full git URL; got '{}'", spec);
    };

    let tmp = std::env::temp_dir().join(format!("r2-gh-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    let mut cmd = std::process::Command::new("git");
    cmd.arg("clone").arg("--depth").arg("1");
    if let Some(r) = &git_ref {
        cmd.arg("--branch").arg(r);
    }
    cmd.arg(&url).arg(&tmp);
    let status = cmd.status()
        .map_err(|e| R2Err { msg: format!("cannot run `git`: {}. Install git and put it on PATH.", e), kind: ErrKind::Runtime })?;
    if !status.success() {
        return err!(Runtime, "git clone failed for '{}'", url);
    }

    // Optional subdir = "r2pkg-foo" arg — for monorepos where many
    // packages live under one repo (e.g. Ardon-R2-libraries).
    let subdir: Option<String> = a.iter()
        .find(|x| x.name.as_deref() == Some("subdir"))
        .and_then(|x| match &x.value {
            RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string()),
            _ => None,
        });

    let search_root = match &subdir {
        Some(s) => tmp.join(s),
        None    => tmp.clone(),
    };
    if !search_root.exists() {
        let _ = std::fs::remove_dir_all(&tmp);
        return err!(Runtime, "subdir '{}' not found in cloned repo '{}'", subdir.unwrap_or_default(), spec);
    }

    let src_dir = find_pkg_root(&search_root)
        .ok_or_else(|| R2Err { msg: format!("no package.r2 found in cloned repo '{}'{}", spec, subdir.as_ref().map(|s| format!(" subdir '{}'", s)).unwrap_or_default()), kind: ErrKind::Runtime })?;

    let m = r2_pkg::install_from_dir(&src_dir)
        .map_err(|e| R2Err { msg: format!("{}", e), kind: ErrKind::Runtime })?;
    let _ = std::fs::remove_dir_all(&tmp);
    let from_str = match subdir { Some(s) => format!("github:{}/{}", spec, s), None => format!("github:{}", spec) };
    soutln!("* installing package '{}' (version {}) from {}", m.name, m.version, from_str);
    soutln!("* DONE — load with library(\"{}\")", m.name);
    Ok(RVal::Null)
}

pub(crate) fn bi_uninstall(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let name = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA package name".into(), kind: ErrKind::Runtime })?,
        _ => return err!(Runtime, "uninstall() needs a package name"),
    };
    r2_pkg::uninstall(&name)
        .map_err(|e| R2Err { msg: format!("{}", e), kind: ErrKind::Runtime })?;
    soutln!("* removed package '{}'", name);
    Ok(RVal::Null)
}

// ═══════════════════════════════════════════════════════════════════════
// Unified `install.packages()` dispatcher
//
// One entry point that auto-detects the install source from the `path`
// argument. Mirrors R's `install.packages()` for muscle memory, and
// future-compatible with a website-based registry.
//
// Signature:
//   install.packages(name, path = NULL, subdir = NULL, ref = NULL)
//
// `path` dispatch rules (checked in order):
//
//   1. NULL / omitted        → registry lookup (not yet implemented;
//                              returns an informative error pointing
//                              at the future r2-packages.dev endpoint)
//   2. ends with ".zip"      → local zip extract → install
//                              (or download-then-extract if it's a URL)
//   3. "user/repo[/subdir]"  → github shorthand: clone, then install
//                              (a single `/`, no path separator, no
//                              backslash, no dot before the slash)
//   4. starts with "http://" or "https://" or "git@" or ends ".git"
//                            → git clone or URL download
//   5. an existing directory → install.from.dir
//
// `name` is the expected package name; after extracting/cloning we
// verify it matches the manifest's `package_name` and warn on mismatch.
// `subdir` (optional) — for monorepos like Ardon-R2-libraries.
// `ref`    (optional) — branch/tag for GitHub installs.
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_install_packages(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let name = match &gv(a, 0) {
        RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string())
            .ok_or(R2Err { msg: "NA package name".into(), kind: ErrKind::Runtime })?,
        _ => return err!(Runtime, "install.packages() needs a package name (character string)"),
    };
    let path: Option<String> = a.iter()
        .find(|x| x.name.as_deref() == Some("path"))
        .and_then(|x| match &x.value {
            RVal::Character(v, _) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string()),
            _ => None,
        });

    let path = match path {
        Some(p) => p,
        None => {
            return err!(Runtime,
                "install.packages('{}') without 'path' would consult the R2 registry, \
                 which is not yet online. Until then, supply path = ... pointing to: \
                 \n  - a local directory:        path = 'path/to/pkg-dir'\
                 \n  - a local zip file:         path = 'path/to/pkg.zip'\
                 \n  - a GitHub repo:            path = 'user/repo'\
                 \n  - a monorepo subdir:        path = 'user/repo', subdir = 'r2pkg-foo'\
                 \n  - a specific branch/tag:    path = 'user/repo', ref = 'v0.1.0'", name);
        }
    };

    // Classify the path. Order matters: zip before github-shorthand
    // (since "foo/bar.zip" contains a slash too).
    let is_url   = path.starts_with("http://") || path.starts_with("https://");
    let is_zip   = path.to_lowercase().ends_with(".zip");
    let is_git   = path.starts_with("git@") || path.ends_with(".git");
    let is_dir   = std::path::Path::new(&path).is_dir();
    // GitHub shorthand: one slash, no backslash, no path-separator
    // characters past the slash, and the part before the slash has no
    // dots (would otherwise look like a domain).
    let is_github_shorthand = {
        let p = path.trim_end_matches('/');
        let slashes: Vec<usize> = p.match_indices('/').map(|(i, _)| i).collect();
        !is_url && !is_git && !is_zip && !is_dir &&
            slashes.len() >= 1 && !p.contains('\\') &&
            !p[..slashes[0]].contains('.')
    };

    // Build a faux EvalArg list to call our existing helpers.
    let make_arg = |val: RVal| EvalArg { name: None, value: val };

    if is_dir {
        let m = r2_pkg::install_from_dir(std::path::Path::new(&path))
            .map_err(|e| R2Err { msg: format!("{}", e), kind: ErrKind::Runtime })?;
        verify_name(&m.name, &name);
        soutln!("* installed '{}' (version {}) from local dir {}", m.name, m.version, path);
        return Ok(RVal::Null);
    }

    if is_zip {
        // Existing handler accepts a local path. URL-zip support would
        // need a download step; for now we error if the user passed a URL.
        if is_url {
            return err!(Runtime, "install.packages(): downloading remote .zip is not yet supported. \
                Download manually then pass the local path.");
        }
        let zip_args = vec![make_arg(RVal::Character(vec![Some(std::sync::Arc::from(path.as_str()))].into(), Attrs::default()))];
        return bi_install_from_zip(e, &zip_args, env);
    }

    if is_github_shorthand || is_git || is_url {
        // Reuse install.from.github for the heavy lifting. Pass through
        // subdir and ref if present.
        let mut gh_args = vec![make_arg(RVal::Character(vec![Some(std::sync::Arc::from(path.as_str()))].into(), Attrs::default()))];
        for arg_name in &["ref", "subdir"] {
            if let Some(x) = a.iter().find(|x| x.name.as_deref() == Some(*arg_name)) {
                gh_args.push(EvalArg { name: Some(std::sync::Arc::from(*arg_name)), value: x.value.clone() });
            }
        }
        return bi_install_from_github(e, &gh_args, env);
    }

    err!(Runtime,
        "install.packages(): could not classify path '{}'. Expected one of:\
         \n  - existing local directory\
         \n  - .zip file\
         \n  - GitHub shorthand 'user/repo'\
         \n  - full URL (https://... or git@...)", path)
}

fn verify_name(manifest_name: &str, requested_name: &str) {
    if manifest_name != requested_name {
        eprintln!(
            "Warning: package name mismatch — you asked for '{}' but the manifest \
             says '{}'. Installed under '{}'.",
            requested_name, manifest_name, manifest_name);
    }
}

// Search up to 2 levels deep for a directory containing package.r2.
fn find_pkg_root(start: &std::path::Path) -> Option<std::path::PathBuf> {
    if start.join("package.r2").exists() { return Some(start.to_path_buf()); }
    if let Ok(entries) = std::fs::read_dir(start) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("package.r2").exists() {
                return Some(p);
            }
        }
    }
    None
}
