//! Add-on packages: each one runs in a namespace of its own, as in R.
//!
//!   workspace → attached → base     what the user's code sees
//!   namespace → base                what a package's code sees first
//!
//! A package is evaluated in its namespace, so it neither overwrites nor
//! reads the user's variables. `library()` puts its exports in the one
//! `attached` environment between the workspace and `base`; `pkg::name`
//! reads a namespace without attaching it. `detach()` drops the namespace
//! with the types and methods it defined.

use super::*;
use std::path::{Path, PathBuf};

const PREFIX: &str = "namespace:";

/// A loaded add-on package.
#[derive(Clone)]
pub(crate) struct Namespace {
    pub(crate) name: String,
    env: EnvRef,
    exports: Vec<Arc<str>>,
    attached: bool,
}

/// What a package directory holds.
struct Source { root: PathBuf, version: String, exports: Vec<String>, code: String }

/// The packages that come with R: here their functions are builtins and
/// their objects live in the base environment.
pub(crate) fn is_r_package(name: &str) -> bool {
    matches!(name, "base" | "stats" | "graphics" | "grDevices" | "utils" | "datasets" | "methods" | "tools" | "parallel" | "core")
}

pub(crate) fn is_namespace(env: &Env) -> bool { env.name.as_ref().is_some_and(|n| n.starts_with(PREFIX)) }

/// The package namespace that `env` belongs to, if any.
pub(crate) fn namespace_of(env: &EnvRef) -> Option<EnvRef> {
    let mut cur = Some(env.clone());
    while let Some(e) = cur {
        if is_namespace(&e) { return Some(e); }
        cur = e.parent.clone();
    }
    None
}

fn rt(msg: String) -> R2Err { R2Err { msg, kind: ErrKind::Runtime } }

/// The files of `dir` with extension `ext`, in name order, as one text.
fn read_sources(files: &[PathBuf]) -> Result<String, R2Err> {
    let mut code = String::new();
    for f in files {
        code.push_str(&std::fs::read_to_string(f).map_err(|err| rt(format!("cannot read {}: {}", f.display(), err)))?);
        code.push('\n');
    }
    Ok(code)
}

fn files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == ext)).collect();
    files.sort();
    files
}

impl Engine {
    /// Where a type or method defined in `env` belongs: the package it is in, or the workspace.
    pub(crate) fn home_env(&self, env: &EnvRef) -> EnvRef { namespace_of(env).unwrap_or_else(|| self.global_env.clone()) }

    /// Find a package on disk: `~/.r2/packages/<name>/` with `package.r2`
    /// and `R/*.r2`, or the older `<library>/<name>/R2/*.r`.
    fn package_source(&self, name: &str) -> Result<Option<Source>, R2Err> {
        if let Ok(root) = r2_pkg::pkg_dir(name) {
            if root.join("package.r2").exists() {
                let m = r2_pkg::read_manifest(&root).map_err(|e| rt(e.to_string()))?;
                let code = read_sources(&r2_pkg::package_source_files(name).map_err(|e| rt(e.to_string()))?)?;
                return Ok(Some(Source { root, version: m.version, exports: m.exports, code }));
            }
        }
        for lib in &self.lib_paths {
            let root = Path::new(lib).join(name);
            if root.join("R2").is_dir() {
                let code = read_sources(&files_with_ext(&root.join("R2"), "r"))?;
                return Ok(Some(Source { root, version: "0.1.0".into(), exports: Vec::new(), code }));
            }
        }
        Ok(None)
    }

    /// Is there a package of this name: one of R's, a loaded one, or one on disk?
    pub(crate) fn package_exists(&self, name: &str) -> bool {
        is_r_package(name) || self.packages.iter().any(|p| p.name == name)
            || r2_pkg::pkg_dir(name).is_ok_and(|d| d.join("package.r2").exists())
            || self.lib_paths.iter().any(|l| Path::new(l).join(name).join("R2").is_dir())
    }

    /// Load a package's namespace, unless it is loaded. False: no such package.
    pub(crate) fn load_namespace(&mut self, name: &str) -> Result<bool, R2Err> {
        if self.packages.iter().any(|p| p.name == name) { return Ok(true); }
        let Some(src) = self.package_source(name)? else { return Ok(false) };
        if src.code.trim().is_empty() { return err!(Runtime, "package '{}' has no source files", name); }
        let stmts = r2_parser::Parser::parse(&src.code).map_err(|pe| rt(format!("error parsing package '{}': {}", name, pe)))?;
        let env = Arc::new(Env {
            name: Some(Arc::from(format!("{PREFIX}{name}").as_str())),
            bindings: Default::default(), parent: self.attached.parent.clone(), locked: false,
        });
        // Listed before its code runs, so that code may name its own package.
        self.packages.push(Namespace { name: name.to_string(), env: env.clone(), exports: Vec::new(), attached: false });
        let defined = self.define_package(name, &stmts, &env).and_then(|()| self.package_exports(name, &env, &src.exports));
        match defined {
            Ok(exports) => {
                self.installed.insert(name.to_string(), InstalledPkgInfo {
                    name: name.to_string(), version: src.version, path: src.root.to_string_lossy().to_string(),
                    exports: exports.iter().map(|x| x.to_string()).collect(), depends: Vec::new(),
                });
                if let Some(p) = self.packages.iter_mut().find(|p| p.name == name) { p.exports = exports; }
                Ok(true)
            }
            Err(e) => { self.unload_namespace(name); Err(e) }
        }
    }

    /// Run the package's code with its namespace as the writing scope.
    fn define_package(&mut self, name: &str, stmts: &[Expr], env: &EnvRef) -> Result<(), R2Err> {
        let shown = self.visible;
        for stmt in stmts {
            self.frames.push(env.clone());
            let done = self.eval_in(stmt, env);
            self.frames.pop();
            match done {
                Err(e) if e.kind == ErrKind::Interrupt => return Err(e),
                Err(e) => self.warnings.push(format!("Warning in package '{}': {}", name, e.msg)),
                Ok(_) => {}
            }
        }
        self.visible = shown;
        Ok(())
    }

    /// The names a package offers: those its manifest lists, or else every
    /// name it defines that has no leading dot.
    fn package_exports(&mut self, name: &str, env: &EnvRef, listed: &[String]) -> Result<Vec<Arc<str>>, R2Err> {
        let methods: Vec<Arc<str>> = self.methods.iter().filter(|(_, (_, home))| Arc::ptr_eq(home, env)).map(|((m, _), _)| m.clone()).collect();
        let mut exports: Vec<Arc<str>> = Vec::new();
        if listed.is_empty() {
            exports.extend(env.own_names().into_iter().chain(methods).filter(|n| !n.starts_with('.')));
        } else {
            for x in listed {
                if env.contains(x) || methods.iter().any(|m| m.as_ref() == x) { exports.push(Arc::from(x.as_str())); }
                else { self.warnings.push(format!("Warning: package '{}' exports '{}' but does not define it", name, x)); }
            }
        }
        exports.sort();
        exports.dedup();
        if exports.is_empty() { return err!(Runtime, "package '{}' defines nothing to export", name); }
        if let Some(core) = exports.iter().find(|x| self.registry.is_core(x)) {
            return err!(Runtime, "package '{}' cannot mask core function '{}'", name, core);
        }
        Ok(exports)
    }

    /// `library(name)`: load the namespace and put its exports in reach.
    pub(crate) fn attach_package(&mut self, name: &str) -> Result<bool, R2Err> {
        if !self.load_namespace(name)? { return Ok(false); }
        let Some(at) = self.packages.iter().position(|p| p.name == name) else { return Ok(false) };
        let mut pkg = self.packages.remove(at);
        pkg.attached = true;
        for x in &pkg.exports {
            let from = self.packages.iter().rev().find(|p| p.attached && p.exports.contains(x)).map(|p| p.name.clone())
                .or_else(|| self.registry.resolve(x).map(|(_, l)| l.to_string()));
            if let Some(from) = from { self.warnings.push(format!("Warning: package '{}' masks '{}' from '{}'", name, x, from)); }
            if self.global_env.contains(x) {
                self.warnings.push(format!("Warning: your own '{}' hides the one in package '{}'; write {}::{} for that one", x, name, name, x));
            }
        }
        let exports = pkg.exports.iter().map(|x| x.to_string()).collect();
        self.registry.add_layer(PackageLayer { name: name.to_string(), tier: PackageTier::Addon, functions: HashMap::new(), exports });
        self.packages.push(pkg);
        self.fill_attached();
        Ok(true)
    }

    /// The attached exports, the package attached last winning a shared name.
    fn fill_attached(&self) {
        let mut all = self.attached.bindings.write().unwrap();
        all.clear();
        for p in self.packages.iter().filter(|p| p.attached) {
            let own = p.env.bindings.read().unwrap();
            all.extend(p.exports.iter().filter_map(|x| own.get(x).map(|v| (x.clone(), v.clone()))));
        }
    }

    /// Drop a namespace with the types and methods it defined. Nothing of
    /// the user's is touched.
    pub(crate) fn unload_namespace(&mut self, name: &str) {
        let Some(at) = self.packages.iter().position(|p| p.name == name) else { return };
        let pkg = self.packages.remove(at);
        self.fill_attached();
        self.methods.retain(|_, (_, home)| !Arc::ptr_eq(home, &pkg.env));
        let types: Vec<Arc<str>> = pkg.env.bindings.read().unwrap().iter()
            .filter(|(_, v)| matches!(v, RVal::TypeDef(_))).map(|(k, _)| k.clone()).collect();
        for t in types {
            // a type of that name elsewhere is in force again
            match self.global_env.lookup(&t) {
                Some(RVal::TypeDef(td)) => { self.types.insert(t, td); }
                _ => { self.types.remove(&t); }
            }
        }
    }

    /// `pkg::name`, or with `internal` `pkg:::name`, which also reaches what
    /// the package does not export.
    pub(crate) fn namespace_value(&mut self, pkg: &str, name: &str, internal: bool) -> Result<RVal, R2Err> {
        if is_r_package(pkg) {
            // R2 may keep a builtin in another of its tables than R does.
            if self.registry.resolve(name).is_some() { return Ok(RVal::BuiltinFn(Arc::from(name))); }
            // After detach(stats), `stats::sd` still works.
            if registry_tables::builtin(name).is_some() { return Ok(RVal::BuiltinFn(Arc::from(format!("{pkg}::{name}").as_str()))); }
            if let Some(v) = self.attached.parent.as_ref().and_then(|b| b.lookup(name)) { return Ok(v); }
            return err!(Runtime, "'{}' is not an exported object from 'namespace:{}'", name, pkg);
        }
        if !self.load_namespace(pkg)? { return err!(Runtime, "there is no package called '{}'", pkg); }
        let found = self.packages.iter().find(|p| p.name == pkg)
            .filter(|p| internal || p.exports.iter().any(|x| x.as_ref() == name))
            .and_then(|p| p.env.bindings.read().unwrap().get(name).cloned());
        match found {
            Some(v) => Ok(v),
            None if internal => err!(Runtime, "object '{}' not found in package '{}'", name, pkg),
            None => err!(Runtime, "'{}' is not an exported object from 'namespace:{}'", name, pkg),
        }
    }

    /// A function `name` in any loaded package: an S3 method such as
    /// `print.money` works although the package does not export it.
    pub(crate) fn package_function(&self, name: &str) -> Option<RVal> {
        self.packages.iter().rev().find_map(|p| p.env.bindings.read().unwrap().get(name).cloned())
    }
}
