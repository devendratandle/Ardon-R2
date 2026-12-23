//! NA-aware element type aliases + the columnar storage wrappers
//! (`Reals`/`Singles`/`Ints`/`Logicals`) backing R2 numeric vectors.

use std::sync::Arc;

// ── NA-aware element types ───────────────────────────────────────────

pub type Logical = Option<bool>;
pub type Integer = Option<i32>;
pub type Real = Option<f64>;
pub type Character = Option<Arc<str>>;

/// A character vector's elements, shared copy-on-write as R shares them: a
/// variable read or function argument clones the handle, not a million
/// string refcounts; the first write while another holder exists copies
/// (`Arc::make_mut`). Reads deref to the `Vec`, so `v[i]`, `v.iter()`,
/// `v.len()`, `&v[a..b]` work as on a `Vec<Character>`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Strs(Arc<Vec<Character>>);

impl Strs {
    /// The elements as an owned Vec (no copy when this is the only holder).
    pub fn into_vec(self) -> Vec<Character> { Arc::try_unwrap(self.0).unwrap_or_else(|a| (*a).clone()) }
}

impl std::ops::Deref for Strs {
    type Target = Vec<Character>;
    fn deref(&self) -> &Vec<Character> { &self.0 }
}

impl std::ops::DerefMut for Strs {
    fn deref_mut(&mut self) -> &mut Vec<Character> { Arc::make_mut(&mut self.0) }
}

impl From<Vec<Character>> for Strs {
    fn from(v: Vec<Character>) -> Strs { Strs(Arc::new(v)) }
}

impl FromIterator<Character> for Strs {
    fn from_iter<I: IntoIterator<Item = Character>>(it: I) -> Strs { Strs(Arc::new(it.into_iter().collect())) }
}

impl<'a> IntoIterator for &'a Strs {
    type Item = &'a Character;
    type IntoIter = std::slice::Iter<'a, Character>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}

impl IntoIterator for Strs {
    type Item = Character;
    type IntoIter = std::vec::IntoIter<Character>;
    fn into_iter(self) -> Self::IntoIter { self.into_vec().into_iter() }
}

impl PartialEq<Vec<Character>> for Strs {
    fn eq(&self, other: &Vec<Character>) -> bool { *self.0 == *other }
}

// ── Reals — Phase F.3 storage wrapper ────────────────────────────────
//
// Transparent wrapper over `Vec<Real>` that ALSO caches a
// `Arc<ColumnarF64>` for fast repeated `to_columnar()` access. Existing
// pattern-match code that expects `&[Real]` semantics continues to work
// via `Deref` — `v.iter()`, `v.len()`, `v[i]`, `&v[..]` all unchanged.
// Construction sites use `Reals::from(vec)` or `vec.into()`.
//
// Caching: the columnar form is computed lazily on first request and
// shared across clones via `Arc`.
/// `Reals` — dual-storage container for nullable `f64` data.
///
/// **F.3 native-columnar storage (v0.1.0):** `Reals` now holds **either**
/// a `Vec<Option<f64>>` (the legacy "boxed" form, source of truth for the
/// `Deref<Target=[Real]>` API surface), **or** an `Arc<ColumnarF64>` (the
/// native columnar form used by the binary/reduction kernels and the
/// JIT zero-copy bridge), **or both**. Whichever was set at construction
/// time is the canonical one; the other materialises lazily on demand.
///
/// Why this matters: before F.3, every numeric vector built by `rnorm`,
/// `seq`, comparison ops, etc. produced a `Vec<Option<f64>>` first, then
/// paid an O(n) re-pack to `ColumnarF64` on the first `.columnar()` call.
/// Binary fast-path results paid a third O(n) `to_options()` to rebuild
/// the boxed view. That cost dominated `a + b` and `sum(a)` on 1e7
/// vectors. F.3 lets producers that natively yield dense f64 (rnorm,
/// runif, binary kernel outputs) build via `from_columnar(...)` so the
/// boxed `Vec<Option<f64>>` is **never materialised** if no caller asks
/// for `&[Real]`.
///
/// API: `Deref<Target=[Real]>` continues to work — first slice access
/// materialises the `Vec<Option<f64>>` if it wasn't built yet. So legacy
/// callers see no behavior change, only better performance on the paths
/// that stay columnar end-to-end.
/// The two cached forms, shared by every clone of a `Reals`.
#[derive(Debug, Default)]
struct RealsCache {
    data: std::sync::OnceLock<Vec<Real>>,
    columnar: std::sync::OnceLock<std::sync::Arc<r2_arrow::ColumnarF64>>,
}

impl Clone for RealsCache {
    fn clone(&self) -> Self {
        let c = RealsCache::default();
        if let Some(v) = self.data.get() { let _ = c.data.set(v.clone()); }
        if let Some(a) = self.columnar.get() { let _ = c.columnar.set(a.clone()); }
        c
    }
}

/// A double vector. Clones share one cache behind an `Arc` (R's
/// copy-on-write): a variable read or an argument costs a pointer copy,
/// and a columnar view built by one holder serves all of them. Mutation
/// (`DerefMut`) copies first when the cache is shared.
#[derive(Debug, Default, Clone)]
pub struct Reals {
    c: Arc<RealsCache>,
}

impl Reals {
    /// Build from a `Vec<Real>` (legacy boxed form). The columnar view
    /// materialises on first `.columnar()` call.
    pub fn new(data: Vec<Real>) -> Self {
        let c = RealsCache::default();
        let _ = c.data.set(data);
        Reals { c: Arc::new(c) }
    }

    /// Build from a pre-computed `ColumnarF64` without materialising the
    /// boxed `Vec<Real>` form. The latter only gets built if a caller
    /// later accesses `&[Real]` via `Deref` / `iter()` / `as_vec()`.
    pub fn from_columnar(col: r2_arrow::ColumnarF64) -> Self {
        let c = RealsCache::default();
        let _ = c.columnar.set(std::sync::Arc::new(col));
        Reals { c: Arc::new(c) }
    }

    /// Build from a dense `Vec<f64>` with no nulls (no `Option` boxing).
    pub fn from_dense_f64(data: Vec<f64>) -> Self {
        Self::from_columnar(r2_arrow::ColumnarF64::from_vec(data))
    }

    /// Consume into a `Vec<Real>`, materialising from columnar if needed.
    pub fn into_inner(self) -> Vec<Real> {
        match Arc::try_unwrap(self.c) {
            Ok(mut c) => match c.data.take() {
                Some(v) => v,
                None => c.columnar.get().map(|a| a.to_options()).unwrap_or_default(),
            },
            Err(a) => match a.data.get() {
                Some(v) => v.clone(),
                None => a.columnar.get().map(|c| c.to_options()).unwrap_or_default(),
            },
        }
    }

    /// The boxed-form `Vec<Real>`, materialised (once, for all clones) if
    /// only the columnar form is set.
    pub fn as_vec(&self) -> &Vec<Real> {
        self.c.data.get_or_init(|| match self.c.columnar.get() {
            Some(c) => c.to_options(),
            None => Vec::new(),
        })
    }

    /// The cached `Arc<ColumnarF64>`, materialised (once, for all clones)
    /// from the boxed form if only that is set.
    pub fn columnar(&self) -> std::sync::Arc<r2_arrow::ColumnarF64> {
        self.c.columnar.get_or_init(|| match self.c.data.get() {
            Some(v) => std::sync::Arc::new(r2_arrow::ColumnarF64::from_option_slice(v)),
            None => std::sync::Arc::new(r2_arrow::ColumnarF64::from_vec(Vec::new())),
        }).clone()
    }

    /// Length without forcing materialisation of either form.
    pub fn len_fast(&self) -> usize {
        if let Some(v) = self.c.data.get() { v.len() }
        else if let Some(c) = self.c.columnar.get() { c.len() }
        else { 0 }
    }

    /// Empty check that doesn't materialise.
    pub fn is_empty_fast(&self) -> bool { self.len_fast() == 0 }
    /// Length without materialising the boxed form (shadows the slice `len`
    /// that `Deref` would reach, which builds a `Vec<Option<_>>` to count).
    pub fn len(&self) -> usize { self.len_fast() }
    pub fn is_empty(&self) -> bool { self.len_fast() == 0 }

    /// True when the Arrow form is already cached — `.columnar()` is then
    /// O(1), so columnar kernels are profitable at ANY length (no repack).
    pub fn has_columnar(&self) -> bool { self.c.columnar.get().is_some() }

    /// The columnar form if it is there already; never builds one.
    pub fn dense_form(&self) -> Option<&r2_arrow::ColumnarF64> { self.c.columnar.get().map(|a| a.as_ref()) }
}

impl PartialEq for Reals {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.c, &other.c) || self.as_vec() == other.as_vec()
    }
}

impl std::ops::Deref for Reals {
    type Target = [Real];
    fn deref(&self) -> &[Real] { self.as_vec().as_slice() }
}

impl std::ops::DerefMut for Reals {
    fn deref_mut(&mut self) -> &mut [Real] {
        // Copy-on-write: a shared cache is cloned before it changes.
        let c = Arc::make_mut(&mut self.c);
        if c.data.get().is_none() {
            let v = match c.columnar.get() { Some(a) => a.to_options(), None => Vec::new() };
            let _ = c.data.set(v);
        }
        // Mutating invalidates the columnar cache.
        c.columnar = std::sync::OnceLock::new();
        c.data.get_mut().unwrap().as_mut_slice()
    }
}
impl From<Vec<Real>> for Reals {
    fn from(v: Vec<Real>) -> Self { Reals::new(v) }
}

impl FromIterator<Real> for Reals {
    fn from_iter<I: IntoIterator<Item = Real>>(iter: I) -> Self {
        Reals::new(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a Reals {
    type Item = &'a Real;
    type IntoIter = std::slice::Iter<'a, Real>;
    fn into_iter(self) -> Self::IntoIter { self.as_vec().iter() }
}

// Indexing pass-through.
impl<I: std::slice::SliceIndex<[Real]>> std::ops::Index<I> for Reals {
    type Output = I::Output;
    fn index(&self, idx: I) -> &Self::Output { &self.as_vec()[idx] }
}

// ── Singles — Phase F.7 single-precision storage wrapper ────────────
//
// Mirrors `Reals` but for `f32` payload. Two-storage layout: a boxed
// `Vec<Option<f32>>` and/or an `Arc<ColumnarF32>`. Either can be the
// canonical form; the other materialises lazily.
//
// Promotion semantics: `Singles + Singles → Singles`. Any mixing with
// `Reals` promotes to `Reals` (f64) — see engine `binary_op`. This is
// the same pattern as NumPy's dtype promotion and R's `as.single()`.

/// Single-precision float, possibly null. Equivalent to `Option<f32>`.
pub type Single = Option<f32>;

#[derive(Debug, Default)]
pub struct Singles {
    data: std::sync::OnceLock<Vec<Single>>,
    columnar: std::sync::OnceLock<std::sync::Arc<r2_arrow::ColumnarF32>>,
}

impl Singles {
    pub fn new(data: Vec<Single>) -> Self {
        let r = Singles { data: std::sync::OnceLock::new(), columnar: std::sync::OnceLock::new() };
        let _ = r.data.set(data);
        r
    }

    /// Build from a pre-computed ColumnarF32 without materialising the
    /// boxed form.
    pub fn from_columnar(col: r2_arrow::ColumnarF32) -> Self {
        let r = Singles { data: std::sync::OnceLock::new(), columnar: std::sync::OnceLock::new() };
        let _ = r.columnar.set(std::sync::Arc::new(col));
        r
    }

    /// Build from a dense `Vec<f32>` with no nulls.
    pub fn from_dense_f32(data: Vec<f32>) -> Self {
        Self::from_columnar(r2_arrow::ColumnarF32::from_vec(data))
    }

    /// Convert from a `Reals` (f64) — lossy narrowing. Use for `as.single()`.
    pub fn from_reals(r: &Reals) -> Self {
        let col_f64 = r.columnar();
        Self::from_columnar(r2_arrow::ColumnarF32::from_f64(&col_f64))
    }

    /// Materialize as `Reals` (f64) — lossless widening. Used for
    /// promotion when mixing Single with Numeric.
    pub fn to_reals(&self) -> Reals {
        let col_f32 = self.columnar();
        Reals::from_columnar(col_f32.to_f64())
    }

    pub fn into_inner(mut self) -> Vec<Single> {
        if self.data.get().is_some() {
            self.data.take().unwrap()
        } else if let Some(c) = self.columnar.get() {
            c.to_options()
        } else {
            Vec::new()
        }
    }

    pub fn as_vec(&self) -> &Vec<Single> {
        self.data.get_or_init(|| {
            match self.columnar.get() {
                Some(c) => c.to_options(),
                None => Vec::new(),
            }
        })
    }

    pub fn columnar(&self) -> std::sync::Arc<r2_arrow::ColumnarF32> {
        self.columnar.get_or_init(|| {
            match self.data.get() {
                Some(v) => std::sync::Arc::new(r2_arrow::ColumnarF32::from_option_slice(v)),
                None => std::sync::Arc::new(r2_arrow::ColumnarF32::from_vec(Vec::new())),
            }
        }).clone()
    }

    pub fn len_fast(&self) -> usize {
        if let Some(v) = self.data.get() { v.len() }
        else if let Some(c) = self.columnar.get() { c.len() }
        else { 0 }
    }

    pub fn is_empty_fast(&self) -> bool { self.len_fast() == 0 }
    /// Length without materialising the boxed form (shadows the slice `len`
    /// that `Deref` would reach, which builds a `Vec<Option<_>>` to count).
    pub fn len(&self) -> usize { self.len_fast() }
    pub fn is_empty(&self) -> bool { self.len_fast() == 0 }
}

impl Clone for Singles {
    fn clone(&self) -> Self {
        let r = Singles { data: std::sync::OnceLock::new(), columnar: std::sync::OnceLock::new() };
        if let Some(v) = self.data.get()     { let _ = r.data.set(v.clone()); }
        if let Some(c) = self.columnar.get() { let _ = r.columnar.set(c.clone()); }
        r
    }
}

impl PartialEq for Singles {
    fn eq(&self, other: &Self) -> bool { self.as_vec() == other.as_vec() }
}

impl std::ops::Deref for Singles {
    type Target = [Single];
    fn deref(&self) -> &[Single] { self.as_vec().as_slice() }
}

impl From<Vec<Single>> for Singles {
    fn from(v: Vec<Single>) -> Self { Singles::new(v) }
}

impl FromIterator<Single> for Singles {
    fn from_iter<I: IntoIterator<Item = Single>>(iter: I) -> Self {
        Singles::new(iter.into_iter().collect())
    }
}

// ── Ints — Phase F.6 storage wrapper ─────────────────────────────────
// Mirrors `Reals`: `Vec<Integer>` + cached `Arc<ColumnarI32>`, both in one
// cache shared by every clone (copy-on-write, as R).
#[derive(Debug, Default)]
struct IntsCache {
    data: std::sync::OnceLock<Vec<Integer>>,
    columnar: std::sync::OnceLock<std::sync::Arc<r2_arrow::ColumnarI32>>,
}
impl Clone for IntsCache {
    fn clone(&self) -> Self {
        let c = IntsCache::default();
        if let Some(v) = self.data.get() { let _ = c.data.set(v.clone()); }
        if let Some(a) = self.columnar.get() { let _ = c.columnar.set(a.clone()); }
        c
    }
}
#[derive(Debug, Default, Clone)]
pub struct Ints { c: Arc<IntsCache> }
impl Ints {
    pub fn new(data: Vec<Integer>) -> Self {
        let c = IntsCache::default();
        let _ = c.data.set(data);
        Ints { c: Arc::new(c) }
    }
    /// Dense, no-NA constructor (ranges, indices): columnar only.
    pub fn from_dense_i32(v: Vec<i32>) -> Self {
        let c = IntsCache::default();
        let _ = c.columnar.set(std::sync::Arc::new(r2_arrow::ColumnarI32::from_vec(v)));
        Ints { c: Arc::new(c) }
    }
    pub fn into_inner(self) -> Vec<Integer> {
        match Arc::try_unwrap(self.c) {
            Ok(mut c) => match c.data.take() { Some(v) => v, None => c.columnar.get().map(|a| a.to_options()).unwrap_or_default() },
            Err(a) => match a.data.get() { Some(v) => v.clone(), None => a.columnar.get().map(|c| c.to_options()).unwrap_or_default() },
        }
    }
    pub fn as_vec(&self) -> &Vec<Integer> {
        self.c.data.get_or_init(|| match self.c.columnar.get() { Some(c) => c.to_options(), None => Vec::new() })
    }
    pub fn columnar(&self) -> std::sync::Arc<r2_arrow::ColumnarI32> {
        self.c.columnar.get_or_init(|| {
            let boxed = self.c.data.get().map(|v| v.as_slice()).unwrap_or(&[]);
            std::sync::Arc::new(r2_arrow::ColumnarI32::from_option_slice(boxed))
        }).clone()
    }
    /// Length from whichever form is populated — no materialisation.
    pub fn len_fast(&self) -> usize {
        if let Some(v) = self.c.data.get() { v.len() }
        else if let Some(c) = self.c.columnar.get() { c.len() }
        else { 0 }
    }
    /// The columnar form if it is there already; never builds one.
    pub fn dense_form(&self) -> Option<&r2_arrow::ColumnarI32> { self.c.columnar.get().map(|a| a.as_ref()) }
    /// Length without materialising the boxed form (shadows the slice `len`
    /// that `Deref` would reach, which builds a `Vec<Option<i32>>` to count).
    pub fn len(&self) -> usize { self.len_fast() }
    pub fn is_empty(&self) -> bool { self.len_fast() == 0 }
}
impl PartialEq for Ints {
    fn eq(&self, other: &Self) -> bool { Arc::ptr_eq(&self.c, &other.c) || self.as_vec() == other.as_vec() }
}
impl std::ops::Deref for Ints {
    type Target = [Integer];
    fn deref(&self) -> &[Integer] { self.as_vec() }
}
impl std::ops::DerefMut for Ints {
    fn deref_mut(&mut self) -> &mut [Integer] {
        let c = Arc::make_mut(&mut self.c);
        if c.data.get().is_none() {
            let v = match c.columnar.get() { Some(a) => a.to_options(), None => Vec::new() };
            let _ = c.data.set(v);
        }
        c.columnar = std::sync::OnceLock::new();
        c.data.get_mut().unwrap()
    }
}
impl From<Vec<Integer>> for Ints { fn from(v: Vec<Integer>) -> Self { Ints::new(v) } }
impl FromIterator<Integer> for Ints {
    fn from_iter<I: IntoIterator<Item = Integer>>(iter: I) -> Self { Ints::new(iter.into_iter().collect()) }
}
impl<'a> IntoIterator for &'a Ints {
    type Item = &'a Integer;
    type IntoIter = std::slice::Iter<'a, Integer>;
    fn into_iter(self) -> Self::IntoIter { self.as_vec().iter() }
}
impl<I: std::slice::SliceIndex<[Integer]>> std::ops::Index<I> for Ints {
    type Output = I::Output;
    fn index(&self, idx: I) -> &Self::Output { &self.as_vec()[idx] }
}

// ── Logicals — Phase F.6 storage wrapper ─────────────────────────────
// Mirrors `Reals`: `Vec<Logical>` + cached `Arc<ColumnarBool>`, shared by
// every clone (copy-on-write).
#[derive(Debug, Default)]
struct LogicalsCache {
    data: Vec<Logical>,
    columnar: std::sync::OnceLock<std::sync::Arc<r2_arrow::ColumnarBool>>,
}
impl Clone for LogicalsCache {
    fn clone(&self) -> Self {
        let c = LogicalsCache { data: self.data.clone(), columnar: std::sync::OnceLock::new() };
        if let Some(a) = self.columnar.get() { let _ = c.columnar.set(a.clone()); }
        c
    }
}
#[derive(Debug, Default, Clone)]
pub struct Logicals { c: Arc<LogicalsCache> }
impl Logicals {
    pub fn new(data: Vec<Logical>) -> Self { Logicals { c: Arc::new(LogicalsCache { data, columnar: std::sync::OnceLock::new() }) } }
    pub fn into_inner(self) -> Vec<Logical> {
        match Arc::try_unwrap(self.c) { Ok(c) => c.data, Err(a) => a.data.clone() }
    }
    pub fn as_vec(&self) -> &Vec<Logical> { &self.c.data }
    pub fn columnar(&self) -> std::sync::Arc<r2_arrow::ColumnarBool> {
        self.c.columnar.get_or_init(|| std::sync::Arc::new(r2_arrow::ColumnarBool::from_option_slice(&self.c.data))).clone()
    }
}
impl PartialEq for Logicals {
    fn eq(&self, other: &Self) -> bool { Arc::ptr_eq(&self.c, &other.c) || self.c.data == other.c.data }
}
impl std::ops::Deref for Logicals {
    type Target = [Logical];
    fn deref(&self) -> &[Logical] { &self.c.data }
}
impl std::ops::DerefMut for Logicals {
    fn deref_mut(&mut self) -> &mut [Logical] {
        let c = Arc::make_mut(&mut self.c);
        c.columnar = std::sync::OnceLock::new();
        &mut c.data
    }
}
impl From<Vec<Logical>> for Logicals { fn from(v: Vec<Logical>) -> Self { Logicals::new(v) } }
impl FromIterator<Logical> for Logicals {
    fn from_iter<I: IntoIterator<Item = Logical>>(iter: I) -> Self { Logicals::new(iter.into_iter().collect()) }
}
impl<'a> IntoIterator for &'a Logicals {
    type Item = &'a Logical;
    type IntoIter = std::slice::Iter<'a, Logical>;
    fn into_iter(self) -> Self::IntoIter { self.as_vec().iter() }
}
impl<I: std::slice::SliceIndex<[Logical]>> std::ops::Index<I> for Logicals {
    type Output = I::Output;
    fn index(&self, idx: I) -> &Self::Output { &self.as_vec()[idx] }
}

// ── Attributes ───────────────────────────────────────────────────────

