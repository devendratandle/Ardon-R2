//! R's accumulations, written once (layer 1 of the block architecture):
//! `sum`, `mean`, `prod`, `cumsum`, `cumprod`, and the sums inside `var`,
//! `sd`, `cov` and `cor`, as R's C computes them.
//!
//! R accumulates these in `long double` (64-bit mantissa on x86) and rounds
//! once (summary.c `rsum`/`rprod`, cum.c, cov.c). A plain double running
//! sum differs from R in the last bit often enough to change an optimiser's
//! path. Here the accumulator is double-double (Sum2 / Prod2 of Ogita, Rump
//! and Oishi: the plain running result plus its exact rounding errors),
//! which holds more bits than R's 80-bit format, so the rounded result is
//! R's whenever R's own accumulation was exact enough: nearly always.
//!
//! Speed: R's 80-bit arithmetic runs on the x87 unit, one element at a
//! time. Sum2 vectorises: [`simd`] runs eight lanes on AVX, with a scalar
//! fallback that uses the same lane layout, so every machine gives the same
//! bits. Non-finite values keep R's IEEE answers (Inf, -Inf, NaN propagate).

mod simd;

#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Dekker's exact product (no FMA needed, so every machine agrees).
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let (ah, al) = { let t = SPLIT * a; let h = t - (t - a); (h, a - h) };
    let (bh, bl) = { let t = SPLIT * b; let h = t - (t - b); (h, b - h) };
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// A double-double running sum with a plain sum beside it for Inf/NaN.
#[derive(Clone, Copy, Debug, Default)]
pub struct Acc {
    hi: f64,
    lo: f64,
    plain: f64,
}

impl Acc {
    /// Two parts of a sum (hi the plain running sum, lo its errors).
    pub(crate) fn part(hi: f64, lo: f64) -> Acc {
        let (h, l) = two_sum(hi, lo);
        Acc { hi: h, lo: l, plain: hi }
    }

    /// Add one value.
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        self.plain += x;
        let (s, e) = two_sum(self.hi, x);
        let (h, l) = two_sum(s, e + self.lo);
        self.hi = h;
        self.lo = l;
    }

    /// Fold another accumulator in (for chunks and threads).
    pub fn merge(&mut self, o: Acc) {
        self.plain += o.plain;
        let (s, e) = two_sum(self.hi, o.hi);
        let (h, l) = two_sum(s, e + self.lo + o.lo);
        self.hi = h;
        self.lo = l;
    }

    /// The rounded sum; R's IEEE result when anything was non-finite.
    pub fn value(&self) -> f64 {
        if !self.plain.is_finite() || !self.hi.is_finite() { return self.plain; }
        self.hi + self.lo
    }

    /// The sum divided by d as R does it in long double, then rounded:
    /// (hi + lo) / d with the quotient's remainder taken exactly.
    pub fn div(&self, d: f64) -> f64 {
        if !self.plain.is_finite() || !self.hi.is_finite() { return self.plain / d; }
        let q = self.hi / d;
        if !q.is_finite() || q == 0.0 { return (self.hi + self.lo) / d; }
        let (p, pe) = two_prod(q, d);
        let r = ((self.hi - p) - pe) + self.lo;
        q + r / d
    }
}

/// Accumulate a slice (eight lanes, AVX when available).
pub fn acc_slice(xs: &[f64]) -> Acc { simd::sum2(xs) }

/// R's `sum(x)` for doubles.
pub fn sum(xs: &[f64]) -> f64 { acc_slice(xs).value() }

/// R's `sum(x, na.rm = TRUE)` over Arrow storage: the values present per
/// the validity bits, summed in place (no copy).
pub fn sum_valid(xs: &[f64], bits: &[u8]) -> f64 { simd::sum2_masked(xs, bits).value() }

/// R's `mean(x)`: s = sum/n, then s + sum(x - s)/n, both sums accurate
/// (each x - s is taken exactly). NaN for n = 0.
pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() { return f64::NAN; }
    let n = xs.len() as f64;
    let s = acc_slice(xs).div(n);
    if !s.is_finite() { return s; }
    s + correction(xs, s).value() / n
}

/// R's `mean(x, na.rm = TRUE)` over Arrow storage, in place. One pass: the
/// sum keeps its rounding errors, so its quotient is already the rounded
/// mean that R's second pass is there to reach.
pub fn mean_valid(xs: &[f64], bits: &[u8]) -> f64 {
    let whole = xs.len() / 8;
    let mut n: usize = bits[..whole].iter().map(|b| b.count_ones() as usize).sum();
    n += (whole * 8..xs.len()).filter(|i| (bits[i / 8] >> (i % 8)) & 1 == 1).count();
    if n == 0 { return f64::NAN; }
    simd::sum2_masked(xs, bits).div(n as f64)
}

/// R's correction pass, sum(x - s), for one slice: each x - s is split
/// exactly into its rounded difference and that rounding's error, and both
/// are accumulated. Merge several slices' results with [`Acc::merge`].
pub fn correction(xs: &[f64], s: f64) -> Acc { simd::correction(xs, s) }

/// R's `cov.c` cross-product sum: Σ fl((x - mx)(y - my)), each product
/// rounded to double as R's C computes it, the sum held in long double.
pub fn cross(x: &[f64], y: &[f64], mx: f64, my: f64) -> Acc { simd::cross(x, y, mx, my) }

/// R's `cov(x, y)` of two complete vectors (`var(x)` is `cov(x, x)`):
/// means as R's MEAN macro, then the cross-product sum over n - 1.
/// NaN for fewer than two values (the caller reports NA).
pub fn cov(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 { return f64::NAN; }
    let (mx, my) = (mean(&x[..n]), mean(&y[..n]));
    cross(&x[..n], &y[..n], mx, my).div((n - 1) as f64)
}

/// R's `var(x)`.
pub fn var(x: &[f64]) -> f64 { cov(x, x) }

/// R's `cor(x, y)` for two vectors: cov / (sd(x) sd(y)), clamped to
/// [-1, 1]; NaN when a standard deviation is zero (R: NA with a warning).
pub fn cor(x: &[f64], y: &[f64]) -> f64 {
    let (sx, sy) = (var(x).sqrt(), var(y).sqrt());
    if sx == 0.0 || sy == 0.0 { return f64::NAN; }
    (cov(x, y) / (sx * sy)).clamp(-1.0, 1.0)
}

/// 2^e for e in the normal range, built from its bits.
#[inline(always)]
fn pow2(e: i64) -> f64 { f64::from_bits(((e + 1023) as u64) << 52) }

/// A finite nonzero x as m 2^e with |m| in [1, 2) (frexp, exact).
fn split_exp(x: f64) -> (f64, i64) {
    let (x, bias) = if x.abs() < f64::MIN_POSITIVE { (x * 2f64.powi(54), -54) } else { (x, 0) };
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i64 - 1023;
    (f64::from_bits((b & !(0x7ff << 52)) | (1023 << 52)), e + bias)
}

/// A product held as (hi + lo) 2^k: a double-double mantissa (Prod2) kept
/// in [1, 2) and a separate exponent, standing in for long double's wider
/// range. Every factor enters as its mantissa, so nothing overflows.
#[derive(Clone, Copy, Debug)]
struct ProdAcc { hi: f64, lo: f64, k: i64, special: bool }

impl ProdAcc {
    const ONE: ProdAcc = ProdAcc { hi: 1.0, lo: 0.0, k: 0, special: false };

    /// Multiply by a finite nonzero x. Factors and the running mantissa
    /// are rescaled only outside [2^-500, 2^500], so Dekker's split and
    /// product never overflow and the common case is one exact product.
    #[inline(always)]
    fn mul<const FMA: bool>(&mut self, x: f64) {
        const HI: f64 = 3.273390607896142e150;  // 2^500
        const LO: f64 = 3.054936363499605e-151; // 2^-500
        // Common case, one range test: the product stays in range (and, for
        // Dekker's split, x is far from overflow).
        let p = self.hi * x;
        let ap = p.abs();
        if ap <= HI && ap >= LO && (FMA || x.abs() < 1e290) {
            let pe = if FMA { self.hi.mul_add(x, -p) } else { two_prod(self.hi, x).1 };
            self.lo = self.lo * x + pe;
            self.hi = p;
            return;
        }
        self.mul_slow::<FMA>(x);
    }

    /// The rare step: split the factor and rescale the mantissa.
    #[inline(never)]
    fn mul_slow<const FMA: bool>(&mut self, x: f64) {
        // zero, Inf, NaN: flagged; prod() then gives the IEEE answer
        if x == 0.0 || !x.is_finite() { self.special = true; return; }
        const HI: f64 = 3.273390607896142e150;  // 2^500
        const LO: f64 = 3.054936363499605e-151; // 2^-500
        let ax = x.abs();
        let (m, e) = if ax > HI || ax < LO { split_exp(x) } else { (x, 0) };
        // the exact product error: one FMA, or Dekker's split (same bits)
        let (p, pe) = if FMA { let p = self.hi * m; (p, self.hi.mul_add(m, -p)) } else { two_prod(self.hi, m) };
        self.lo = self.lo * m + pe;
        self.hi = p;
        self.k += e;
        let ap = p.abs();
        if ap > HI || ap < LO {
            let (hm, he) = split_exp(p);
            self.hi = hm;
            self.lo *= pow2(-he);
            self.k += he;
        }
    }

    /// Fold another lane's product in: a double-double product of the
    /// mantissas (error ~2^-104), exponents added.
    fn mul_acc(&mut self, o: ProdAcc) {
        let (p, pe) = two_prod(self.hi, o.hi);
        let lo = self.hi * o.lo + self.lo * o.hi + pe;
        let (hm, he) = split_exp(p);
        self.hi = hm;
        self.lo = lo * pow2(-he);
        self.k += o.k + he;
        self.special |= o.special;
    }

    /// (hi + lo) 2^k rounded to a double (Inf past DBL_MAX, as R).
    fn value(&self) -> f64 {
        let mut v = self.hi + self.lo;
        let mut k = self.k;
        while k > 0 { let s = k.min(1000); v *= f64::from_bits(((s + 1023) as u64) << 52); k -= s; if !v.is_finite() { break; } }
        while k < 0 { let s = (-k).min(1000); v *= f64::from_bits(((1023 - s) as u64) << 52); k += s; if v == 0.0 { break; } }
        v
    }
}

/// Eight independent lanes (element i to lane i mod 8) so the chain of
/// error terms is an eighth as long; the lanes are folded in at the end.
#[inline(always)]
fn lanes<const FMA: bool>(p: &mut ProdAcc, xs: &[f64]) {
    let mut q = [ProdAcc::ONE; 8];
    let n8 = xs.len() / 8 * 8;
    let mut start = 0;
    if FMA {
        // AVX until a block leaves the range, that one block in scalar (it
        // rescales), then back to AVX: a long product rescales every few
        // thousand elements.
        loop {
            start += prod_avx(&mut q, &xs[start..n8]);
            if start >= n8 { break; }
            for k in 0..8 { q[k].mul::<FMA>(xs[start + k]); }
            start += 8;
        }
    }
    let mut c = xs[start..].chunks_exact(8);
    for b in &mut c { for k in 0..8 { q[k].mul::<FMA>(b[k]); } }
    for (k, &x) in c.remainder().iter().enumerate() { q[k].mul::<FMA>(x); }
    for l in q { p.mul_acc(l); }
}

/// The common case of [`lanes`] eight at a time in two AVX registers: the
/// same operations per lane (product, FMA error, lo * x + error), so the
/// same bits. Stops at the first block that leaves [2^-500, 2^500] and
/// returns how many elements it took (a multiple of eight).
#[inline(always)]
fn prod_avx(q: &mut [ProdAcc; 8], xs: &[f64]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("avx") { return 0; }
        #[target_feature(enable = "avx,fma")]
        unsafe fn run(q: &mut [ProdAcc; 8], xs: &[f64]) -> usize {
            use std::arch::x86_64::*;
            let hs: [f64; 8] = std::array::from_fn(|k| q[k].hi);
            let ls: [f64; 8] = std::array::from_fn(|k| q[k].lo);
            let (mut h0, mut h1) = (_mm256_loadu_pd(hs.as_ptr()), _mm256_loadu_pd(hs.as_ptr().add(4)));
            let (mut l0, mut l1) = (_mm256_loadu_pd(ls.as_ptr()), _mm256_loadu_pd(ls.as_ptr().add(4)));
            let (vhi, vlo) = (_mm256_set1_pd(3.273390607896142e150), _mm256_set1_pd(3.054936363499605e-151));
            let sign = _mm256_set1_pd(-0.0);
            let in_range = |p: __m256d| _mm256_and_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign, p), vhi, _CMP_LE_OQ),
                                                      _mm256_cmp_pd(_mm256_andnot_pd(sign, p), vlo, _CMP_GE_OQ));
            let n8 = xs.len() / 8 * 8;
            let mut i = 0;
            while i < n8 {
                let x0 = _mm256_loadu_pd(xs.as_ptr().add(i));
                let x1 = _mm256_loadu_pd(xs.as_ptr().add(i + 4));
                let (p0, p1) = (_mm256_mul_pd(h0, x0), _mm256_mul_pd(h1, x1));
                if _mm256_movemask_pd(_mm256_and_pd(in_range(p0), in_range(p1))) != 0xF { break; }
                l0 = _mm256_add_pd(_mm256_mul_pd(l0, x0), _mm256_fmsub_pd(h0, x0, p0));
                l1 = _mm256_add_pd(_mm256_mul_pd(l1, x1), _mm256_fmsub_pd(h1, x1, p1));
                h0 = p0;
                h1 = p1;
                i += 8;
            }
            let (mut hs, mut ls) = ([0.0; 8], [0.0; 8]);
            _mm256_storeu_pd(hs.as_mut_ptr(), h0);
            _mm256_storeu_pd(hs.as_mut_ptr().add(4), h1);
            _mm256_storeu_pd(ls.as_mut_ptr(), l0);
            _mm256_storeu_pd(ls.as_mut_ptr().add(4), l1);
            for k in 0..8 { q[k].hi = hs[k]; q[k].lo = ls[k]; }
            i
        }
        // SAFETY: AVX checked here; FMA checked by the caller (prod_run).
        unsafe { run(q, xs) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let _ = (q, xs); 0 }
}

/// The product loop: with FMA when the CPU has it (the same exact error
/// term as Dekker's split, so the same bits, three times faster).
fn prod_run(p: &mut ProdAcc, xs: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        unsafe fn run(p: &mut ProdAcc, xs: &[f64]) { lanes::<true>(p, xs) }
        // SAFETY: FMA is present (checked above).
        unsafe { run(p, xs) };
        return;
    }
    lanes::<false>(p, xs);
}

/// R's `prod(x)` for doubles: the product in extended range, rounded once.
/// Zeros, Inf and NaN give R's IEEE answers.
pub fn prod(xs: &[f64]) -> f64 {
    // One pass; a zero, Inf or NaN leaves the product's range, reaches the
    // slow step and is flagged; then the IEEE answer is worked out here.
    let mut p = ProdAcc::ONE;
    prod_run(&mut p, xs);
    if p.special {
        let (mut nan, mut inf, mut zero, mut neg) = (false, false, false, false);
        for &x in xs {
            if x.is_nan() { nan = true; } else if x.is_infinite() { inf = true; } else if x == 0.0 { zero = true; }
            if x.is_sign_negative() { neg = !neg; }
        }
        if nan || (inf && zero) { return f64::NAN; }
        let sign = if neg { -1.0 } else { 1.0 };
        return if inf { sign * f64::INFINITY } else { sign * 0.0 };
    }
    p.value()
}

/// R's `cumsum(x)` for doubles into `out`: the running sum held in double-
/// double, each prefix rounded once. NaN stays NaN onward (NA is the
/// caller's: it ends the run).
pub fn cumsum(xs: &[f64], out: &mut [f64]) {
    let (mut h, mut l) = (0.0_f64, 0.0_f64);
    for (o, &x) in out.iter_mut().zip(xs) {
        let (s, e) = two_sum(h, x);
        h = s;
        l += e;
        *o = if h.is_finite() { h + l } else { h };
    }
}

/// R's `cumprod(x)` for doubles into `out`, each prefix rounded once; after
/// a zero, Inf or NaN the run continues in plain IEEE arithmetic.
pub fn cumprod(xs: &[f64], out: &mut [f64]) {
    let mut p = ProdAcc::ONE;
    let mut plain: Option<f64> = None;
    for (o, &x) in out.iter_mut().zip(xs) {
        match plain {
            Some(v) => { let w = v * x; plain = Some(w); *o = w; }
            None if x == 0.0 || !x.is_finite() => { let w = p.value() * x; plain = Some(w); *o = w; }
            None => { p.mul::<false>(x); *o = p.value(); }
        }
    }
}

/// R's `colSums` / `colMeans` (mean = true) of an n x p column-major
/// matrix whose NA are NaN: each column's sum in extended precision, the
/// mean divided before rounding; a column with an NA is NA (None) unless
/// `na_rm`, which drops NA and NaN.
pub fn col_sums(data: &[f64], n: usize, p: usize, na_rm: bool, mean: bool) -> Vec<Option<f64>> {
    (0..p).map(|j| {
        let c = &data[j * n..(j + 1) * n];
        if !c.iter().any(|v| v.is_nan()) {
            let a = acc_slice(c);
            return Some(if mean { a.div(n as f64) } else { a.value() });
        }
        if !na_rm { return None; }
        let kept: Vec<f64> = c.iter().copied().filter(|v| !v.is_nan()).collect();
        let a = acc_slice(&kept);
        Some(if mean { a.div(kept.len() as f64) } else { a.value() })
    }).collect()
}

/// R's `rowSums` / `rowMeans` of the same matrix: one extended-precision
/// accumulator per row, fed column by column as R does (each step is
/// independent across rows, so the loop vectorises).
pub fn row_sums(data: &[f64], n: usize, p: usize, na_rm: bool, mean: bool) -> Vec<Option<f64>> {
    let (mut h, mut l) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    let mut cnt = vec![0usize; n];
    let mut na = vec![false; n];
    for j in 0..p {
        let c = &data[j * n..(j + 1) * n];
        // branch-free so it vectorises: an NA adds an exact 0 and is counted
        // out (na.rm) or marks the row
        for i in 0..n {
            let x = c[i];
            let miss = x.is_nan();
            let v = if miss { 0.0 } else { x };
            let (s, e) = two_sum(h[i], v);
            h[i] = s;
            l[i] += e;
            cnt[i] += (!miss) as usize;
            na[i] |= miss & !na_rm;
        }
    }
    (0..n).map(|i| {
        if na[i] { return None; }
        let a = Acc::part(h[i], l[i]);
        Some(if mean { a.div(cnt[i] as f64) } else { a.value() })
    }).collect()
}

#[cfg(test)]
mod tests;
