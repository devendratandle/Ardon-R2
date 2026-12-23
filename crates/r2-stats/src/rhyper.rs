//! Hypergeometric variates by R's algorithm, so `rhyper` gives R's numbers
//! after `set.seed`. Follows R's src/nmath/rhyper.c (GPL-2 or later):
//! Kachitvichyanukul and Schmeiser (1985), "Computer generation of
//! hypergeometric random variates", J. Statist. Comput. Simul. 22, 127-145.

use r2_kernel::smath;

use crate::rng::Stream;

/// ln(i!): exact values to 7, then Stirling's formula with two terms.
fn afc(i: i32) -> f64 {
    const AL: [f64; 8] = [0.0, 0.0, std::f64::consts::LN_2, 1.791759469228055, 3.178053830347946,
        4.787491742782046, 6.579251212010101, 8.525161361065415];
    const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_74;
    if i < 0 { return -1.0; }
    if i <= 7 { return AL[i as usize]; }
    let di = i as f64;
    (di + 0.5) * smath::ln(di) - di + LN_SQRT_2PI + (0.0833333333333333 - 0.00277777777777778 / (di * di)) / di
}

/// `k` balls from an urn, `n1` the rarer colour and `k` at most half of all;
/// `finish` turns the count back into the one asked for.
pub(crate) struct Hyper {
    n1: i32, n2: i32, k: i32, m: i32, min: i32, max: i32,
    /// White, black, drawn, as asked.
    asked: (i32, i32, i32),
    method: Method,
}

enum Method { Constant, Inversion { w: f64 }, H2pe(H2pe) }

struct H2pe { xl: f64, xr: f64, a: f64, lamdl: f64, lamdr: f64, p1: f64, p2: f64, p3: f64 }

/// ln(1e25), the factor inversion scales by to keep the first term normal.
const SCALE: f64 = 1e25;
const LN_SCALE: f64 = 57.564_627_324_851_142_1;

impl Hyper {
    /// Whole numbers from 0 to below 2^31, `kk <= nr1 + nr2`.
    pub(crate) fn new(nr1: i32, nr2: i32, kk: i32) -> Hyper {
        let (n1, n2) = (nr1.min(nr2), nr1.max(nr2));
        let n = n1 as f64 + n2 as f64;
        let k = if kk as f64 + kk as f64 >= n { (n - kk as f64) as i32 } else { kk };
        let m = ((k as f64 + 1.0) * (n1 as f64 + 1.0) / (n + 2.0)) as i32;
        let (min, max) = ((k - n2).max(0), n1.min(k));
        let method = if min == max { Method::Constant }
            else if m - min < 10 {
                // the hypergeometric probability of `min`; n1 + n2 may pass
                // the integer range, so its factorial goes by afc_big
                let lw = if k < n2 { afc(n2) + afc_big(n - k as f64) - afc(n2 - k) - afc_big(n) }
                    else { afc(n1) + afc(k) - afc(k - n2) - afc_big(n) };
                Method::Inversion { w: smath::exp(lw + LN_SCALE) }
            }
            else { Method::H2pe(H2pe::new(n1, n2, k, m, n)) };
        Hyper { n1, n2, k, m, min, max, asked: (nr1, nr2, kk), method }
    }

    pub(crate) fn draw(&self, r: &mut Stream) -> f64 {
        let ix = match &self.method {
            Method::Constant => self.max,
            Method::Inversion { w } => self.invert(*w, r),
            Method::H2pe(h) => self.h2pe(h, r),
        };
        self.finish(ix) as f64
    }

    fn finish(&self, ix: i32) -> i32 {
        let (nr1, nr2, kk) = self.asked;
        if kk as f64 + kk as f64 >= nr1 as f64 + nr2 as f64 {
            // `ix` balls of the rarer colour stayed in the urn
            if nr1 <= nr2 { nr1 - ix } else { kk - nr2 + ix }
        } else if nr1 > nr2 { kk - ix } else { ix }
    }

    fn invert(&self, w: f64, r: &mut Stream) -> i32 {
        let (n1, n2, k) = (self.n1 as f64, self.n2 as f64, self.k as f64);
        loop {
            let mut ix = self.min;
            let mut u = r.unif() * SCALE;
            let mut p = w;
            loop {
                if u <= p { return ix; }
                u -= p;
                p *= (n1 - ix as f64) * (k - ix as f64);
                ix += 1;
                p = p / ix as f64 / (n2 - k + ix as f64);
                if ix > self.max { break; }
            }
        }
    }

    fn h2pe(&self, h: &H2pe, r: &mut Stream) -> i32 {
        loop {
            let u = r.unif() * h.p3;
            let mut v = r.unif();
            let ix;
            if u < h.p1 { // rectangle
                ix = (h.xl + u) as i32;
            } else if u <= h.p2 { // left tail
                ix = (h.xl + smath::ln(v) / h.lamdl) as i32;
                if ix < self.min { continue; }
                v = v * (u - h.p1) * h.lamdl;
            } else { // right tail
                ix = (h.xr - smath::ln(v) / h.lamdr) as i32;
                if ix > self.max { continue; }
                v = v * (u - h.p2) * h.lamdr;
            }
            if self.accept(h, ix, v) { return ix; }
        }
    }

    /// Whether `v` is under the scaled probability of `ix`.
    fn accept(&self, h: &H2pe, ix: i32, v: f64) -> bool {
        let (n1, n2, k, m) = (self.n1 as f64, self.n2 as f64, self.k as f64, self.m as f64);
        if self.m < 100 || ix <= 50 {
            let mut f = 1.0;
            for i in self.m + 1..=ix {
                let i = i as f64;
                f = f * (n1 - i + 1.0) * (k - i + 1.0) / (n2 - k + i) / i;
            }
            for i in ix + 1..=self.m {
                let i = i as f64;
                f = f * i * (n2 - k + i) / (n1 - i + 1.0) / (k - i + 1.0);
            }
            return v <= f;
        }
        // Squeeze with bounds on ln f, then Stirling's formula.
        let y = ix as f64;
        let y1 = y + 1.0;
        let ym = y - m;
        let (yn, yk, nk) = (n1 - y + 1.0, k - y + 1.0, n2 - k + y1);
        let (r, s, t, e) = (-ym / y1, ym / yn, ym / yk, -ym / nk);
        let g = yn * yk / (y1 * nk) - 1.0;
        let dg = if g < 0.0 { 1.0 + g } else { 1.0 };
        let gu = g * (1.0 + g * (-0.5 + g / 3.0));
        let gl = gu - 0.25 * (g * g * g * g) / dg;
        let (xm, xn, xk) = (m + 0.5, n1 - m + 0.5, k - m + 0.5);
        let nm = n2 - k + xm;
        let term = |x: f64, r: f64| x * r * (1.0 + r * (-0.5 + r / 3.0));
        let ub = term(xm, r) + term(xn, s) + term(xk, t) + term(nm, e) + y * gu - m * gl + 0.0034;
        let alv = smath::ln(v);
        if alv > ub { return false; }
        let rest = |x: f64, r: f64| { let d = x * (r * r * r * r); if r < 0.0 { d / (1.0 + r) } else { d } };
        let d = rest(xm, r) + rest(xn, s) + rest(xk, t) + rest(nm, e);
        if alv < ub - 0.25 * d + (y + m) * (gl - gu) - 0.0078 { return true; }
        alv <= h.a - afc(ix) - afc(self.n1 - ix) - afc(self.k - ix) - afc(self.n2 - self.k + ix)
    }
}

/// [`afc`] for a count that may pass the integer range.
fn afc_big(x: f64) -> f64 {
    if x <= i32::MAX as f64 { return afc(x as i32); }
    (x + 0.5) * smath::ln(x) - x + 0.918_938_533_204_672_74 + 0.0833333333333333 / x
}

impl H2pe {
    fn new(n1: i32, n2: i32, k: i32, m: i32, n: f64) -> H2pe {
        let (n1f, n2f, kf) = (n1 as f64, n2 as f64, k as f64);
        let s = ((n - kf) * kf * n1f * n2f / (n - 1.0) / n / n).sqrt();
        let d = (1.5 * s).trunc() + 0.5;
        let (xl, xr) = (m as f64 - d + 0.5, m as f64 + d + 0.5);
        let a = afc(m) + afc(n1 - m) + afc(k - m) + afc(n2 - k + m);
        let at = |x: f64| smath::exp(a - afc(x as i32) - afc((n1f - x) as i32) - afc((kf - x) as i32)
            - afc((n2f - kf + x) as i32));
        let (kl, kr) = (at(xl), at(xr - 1.0));
        let lamdl = -smath::ln(xl * (n2f - kf + xl) / (n1f - xl + 1.0) / (kf - xl + 1.0));
        let lamdr = -smath::ln((n1f - xr + 1.0) * (kf - xr + 1.0) / xr / (n2f - kf + xr));
        let p1 = d + d;
        let p2 = p1 + kl / lamdl;
        H2pe { xl, xr, a, lamdl, lamdr, p1, p2, p3: p2 + kr / lamdr }
    }
}
