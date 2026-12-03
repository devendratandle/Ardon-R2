//! Strings as R keeps them: one shared copy per distinct string, so equal
//! strings are usually the same pointer (R's global CHARSXP cache), plus the
//! fast key map every string consumer uses on top of that.
//!
//! * [`intern`] returns the pooled `Arc<str>` for a string. The producers of
//!   most strings (`paste`, `sprintf`, `as.character`, `read.csv`,
//!   `readLines`) call it, so a million `paste0("g", k)` values share 1000
//!   allocations. The pool holds strong references and sweeps out the
//!   strings nothing else uses when a shard has doubled since its last sweep
//!   (R's cache is garbage-collected the same way). Strings longer than
//!   `MAX_LEN` are not pooled: long text is rarely repeated.
//! * [`StrIds`] gives each distinct string a small id, looking a string up
//!   by its POINTER first (8 bytes hashed, the characters never read) and by
//!   its content only for a pointer it has not seen. Pooled strings make the
//!   content lookups rare; strings that never went through the pool are
//!   still correct, only slower. `factor`, `tapply`, `match`, `%in%`,
//!   `unique`, `duplicated` and `merge` key their strings with it.

use crate::Character;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// A small fast hasher (multiply-rotate, as rustc's FxHash): no DoS concern
/// here, and SipHash per element was most of the cost of grouping a million
/// keys.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut c = bytes.chunks_exact(8);
        for w in &mut c { self.write_u64(u64::from_le_bytes(w.try_into().unwrap())); }
        let mut t = [0u8; 8];
        let r = c.remainder();
        t[..r.len()].copy_from_slice(r);
        self.write_u64(u64::from_le_bytes(t) ^ ((r.len() as u64) << 56));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) { self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95); }
    #[inline]
    fn write_u32(&mut self, i: u32) { self.write_u64(i as u64) }
    #[inline]
    fn write_i32(&mut self, i: i32) { self.write_u64(i as u32 as u64) }
    #[inline]
    fn write_u8(&mut self, i: u8) { self.write_u64(i as u64) }
    #[inline]
    fn write_usize(&mut self, i: usize) { self.write_u64(i as u64) }
    fn finish(&self) -> u64 { self.0 }
}

pub type FxBuild = BuildHasherDefault<Fx>;
pub type FxMap<K, V> = HashMap<K, V, FxBuild>;
pub type FxSet<K> = HashSet<K, FxBuild>;

/// Longer strings are not pooled.
const MAX_LEN: usize = 64;
const SHARDS: usize = 16;

struct Shard { set: FxSet<Arc<str>>, live: usize }

fn pool() -> &'static [Mutex<Shard>] {
    static POOL: OnceLock<Vec<Mutex<Shard>>> = OnceLock::new();
    POOL.get_or_init(|| (0..SHARDS).map(|_| Mutex::new(Shard { set: FxSet::default(), live: 0 })).collect())
}

/// The pooled copy of `s` (a new one the first time it is seen).
pub fn intern(s: &str) -> Arc<str> {
    if s.len() > MAX_LEN { return Arc::from(s); }
    let mut h = Fx::default();
    h.write(s.as_bytes());
    let shard = &pool()[(h.finish() >> 59) as usize % SHARDS];
    let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = g.set.get(s) { return a.clone(); }
    let a: Arc<str> = Arc::from(s);
    g.set.insert(a.clone());
    if g.set.len() > (2 * g.live).max(4096) {
        // sweep: drop what only the pool still holds
        g.set.retain(|a| Arc::strong_count(a) > 1);
        g.live = g.set.len();
    }
    a
}

/// `intern` for an owned `String` result.
pub fn intern_string(s: String) -> Arc<str> { intern(&s) }

/// Small ids for distinct strings, by pointer first, then by content.
#[derive(Default)]
pub struct StrIds<'a> {
    by_ptr: FxMap<usize, u32>,
    by_str: FxMap<&'a str, u32>,
    /// The distinct strings, in first-seen order (index = id).
    pub uniq: Vec<&'a Arc<str>>,
}

impl<'a> StrIds<'a> {
    #[inline]
    fn ptr(s: &Arc<str>) -> usize { Arc::as_ptr(s) as *const u8 as usize }

    /// The id of `s`, giving it a new one if it is new.
    #[inline]
    pub fn id(&mut self, s: &'a Arc<str>) -> u32 {
        let p = Self::ptr(s);
        if let Some(&i) = self.by_ptr.get(&p) { return i; }
        let i = match self.by_str.get(s.as_ref()) {
            Some(&i) => i,
            None => {
                let i = self.uniq.len() as u32;
                self.uniq.push(s);
                self.by_str.insert(s.as_ref(), i);
                i
            }
        };
        self.by_ptr.insert(p, i);
        i
    }

    /// The id of `s` if it has one (a lookup that adds no new string; the
    /// pointer is remembered either way).
    #[inline]
    pub fn find(&mut self, s: &Arc<str>) -> Option<u32> {
        const MISS: u32 = u32::MAX;
        let p = Self::ptr(s);
        if let Some(&i) = self.by_ptr.get(&p) { return (i != MISS).then_some(i); }
        let i = self.by_str.get(s.as_ref()).copied().unwrap_or(MISS);
        self.by_ptr.insert(p, i);
        (i != MISS).then_some(i)
    }

    /// Ids of a character vector (None for NA).
    pub fn ids(&mut self, v: &'a [Character]) -> Vec<Option<u32>> {
        v.iter().map(|x| x.as_ref().map(|s| self.id(s))).collect()
    }

    pub fn len(&self) -> usize { self.uniq.len() }
    pub fn is_empty(&self) -> bool { self.uniq.is_empty() }
}

/// String equality the cheap way first: the same pointer is equal.
#[inline]
pub fn str_eq(a: &Arc<str>, b: &Arc<str>) -> bool { Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref() }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_strings_share_one_allocation() {
        let a = intern("intern-test-g7");
        let b = intern(&format!("intern-test-g{}", 7));
        assert!(Arc::ptr_eq(&a, &b));
        let long = "x".repeat(MAX_LEN + 1);
        assert!(!Arc::ptr_eq(&intern(&long), &intern(&long)));
    }

    #[test]
    fn ids_by_pointer_and_by_content() {
        // two different allocations of the same text get one id
        let v: Vec<Character> = vec![Some(Arc::from("a")), Some(Arc::from("b")), Some(Arc::from("a")), None];
        let mut ids = StrIds::default();
        assert_eq!(ids.ids(&v), vec![Some(0), Some(1), Some(0), None]);
        assert_eq!(ids.len(), 2);
        let probe: Arc<str> = Arc::from("b");
        let missing: Arc<str> = Arc::from("zz");
        assert_eq!(ids.find(&probe), Some(1));
        assert_eq!(ids.find(&missing), None);
        assert_eq!(ids.find(&missing), None);
    }
}
