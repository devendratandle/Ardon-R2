//! Poisson and binomial variates by R's algorithms, so `rpois` and `rbinom`
//! give R's numbers after `set.seed`. Follows R's src/nmath/{rpois,rbinom}.c
//! (GPL-2 or later). Each struct holds what depends only on the parameters,
//! which R keeps in static variables between calls.

use r2_kernel::smath;

use crate::rng::Stream;

const M_1_SQRT_2PI: f64 = 0.398_942_280_401_432_677_94;

/// Poisson(mu): Ahrens and Dieter (1982), "Computer generation of Poisson
/// deviates from modified normal distributions", ACM TOMS 8, 163-179. Case A
/// (mu >= 10) corrects a rounded normal; case B looks up a table of
/// cumulative probabilities that grows as it is needed.
pub(crate) enum Poisson {
    Zero,
    Table { p0: f64, p: f64, q: f64, mu: f64, m: usize, len: usize, pp: [f64; 36] },
    Normal(PoissonNormal),
}

/// The constants of case A.
pub(crate) struct PoissonNormal {
    mu: f64, s: f64, d: f64, big_l: f64,
    omega: f64, c0: f64, c1: f64, c2: f64, c3: f64, c: f64,
}

impl Poisson {
    /// `mu` finite and not negative.
    pub(crate) fn new(mu: f64) -> Poisson {
        if mu <= 0.0 { return Poisson::Zero; }
        if mu < 10.0 {
            let p0 = smath::exp(-mu);
            return Poisson::Table { p0, p: p0, q: p0, mu, m: (mu as usize).max(1), len: 0, pp: [0.0; 36] };
        }
        let s = mu.sqrt();
        let b1 = 1.0 / (24.0 * mu);
        let b2 = 0.3 * b1 * b1;
        let c3 = 0.142_857_142_857_142_857_1 * b1 * b2;
        let c2 = b2 - 15.0 * c3;
        Poisson::Normal(PoissonNormal {
            mu, s, d: 6.0 * mu * mu, big_l: (mu - 1.1484).floor(),
            omega: M_1_SQRT_2PI / s,
            c0: 1.0 - b1 + 3.0 * b2 - 15.0 * c3, c1: b1 - 6.0 * b2 + 45.0 * c3, c2, c3,
            c: 0.1069 / mu,
        })
    }

    pub(crate) fn draw(&mut self, r: &mut Stream) -> f64 {
        match self {
            Poisson::Zero => 0.0,
            Poisson::Normal(g) => g.draw(r),
            Poisson::Table { p0, p, q, mu, m, len, pp } => loop {
                let u = r.unif();
                if u <= *p0 { return 0.0; }
                if *len > 0 {
                    let from = if u > 0.458 { (*len).min(*m) } else { 1 };
                    if let Some(k) = (from..=*len).find(|&k| u <= pp[k]) { return k as f64; }
                    if *len == 35 { continue; }
                }
                // Extend the table until it covers u.
                for k in *len + 1..=35 {
                    *p *= *mu / k as f64;
                    *q += *p;
                    pp[k] = *q;
                    *len = k;
                    if u <= *q { return k as f64; }
                }
            },
        }
    }
}

impl PoissonNormal {
    fn draw(&self, r: &mut Stream) -> f64 {
        let g = self.mu + self.s * r.norm();
        if g >= 0.0 {
            let pois = g.floor();
            if pois >= self.big_l { return pois; }
            let short = self.mu - pois;
            let u = r.unif();
            if self.d * u >= short * short * short { return pois; }
            let (px, py, fx, fy) = self.densities(pois);
            if fy - u * fy <= py * smath::exp(px - fx) { return pois; }
        }
        // Double-exponential (Laplace) rejection.
        loop {
            let e = r.exp();
            let u = 2.0 * r.unif() - 1.0;
            let t = 1.8 + e.copysign(u);
            if t <= -0.6744 { continue; }
            let pois = (self.mu + self.s * t).floor();
            let (px, py, fx, fy) = self.densities(pois);
            if self.c * u.abs() <= py * smath::exp(px + e) - fy * smath::exp(fx + e) { return pois; }
        }
    }

    /// The Poisson density py e^px and the discrete normal's fy e^fx at `k`.
    fn densities(&self, k: f64) -> (f64, f64, f64, f64) {
        const FACT: [f64; 10] = [1., 1., 2., 6., 24., 120., 720., 5040., 40320., 362880.];
        let short = self.mu - k;
        let (px, py) = if k < 10.0 {
            (-self.mu, smath::pow(self.mu, k) / FACT[k as usize])
        } else {
            let del = 0.083_333_333_333_333_333_333 / k;
            let del = del - 4.8 * del * del * del;
            let v = short / k;
            let px = if v.abs() <= 0.25 {
                k * v * v * (((((((0.1250060 * v - 0.1384794) * v + 0.1421878) * v - 0.1661269) * v
                    + 0.2000118) * v - 0.2500068) * v + 0.3333333) * v - 0.5) - del
            } else {
                k * smath::ln(1.0 + v) - short - del
            };
            (px, M_1_SQRT_2PI / k.sqrt())
        };
        let x = (0.5 - short) / self.s;
        let x = x * x;
        (px, py, -0.5 * x, self.omega * (((self.c3 * x + self.c2) * x + self.c1) * x + self.c0))
    }
}

/// Binomial(n, pp): Kachitvichyanukul and Schmeiser (1988), "Binomial random
/// variate generation", CACM 31, 216-222. BTPE when n min(pp, 1 - pp) >= 30,
/// inversion of the cdf below.
pub(crate) struct Binomial {
    n: i32, flip: bool, p: f64, q: f64, g: f64, r: f64,
    method: BinomialMethod,
}

enum BinomialMethod {
    Constant(f64),
    Inversion { qn: f64 },
    Btpe(Btpe),
}

struct Btpe {
    fm: f64, m: i32, npq: f64, p1: f64, p2: f64, p3: f64, p4: f64,
    c: f64, xm: f64, xl: f64, xr: f64, xll: f64, xlr: f64,
}

impl Binomial {
    /// `size` a whole number from 0 to below 2^31, `pp` in [0, 1].
    pub(crate) fn new(size: f64, pp: f64) -> Binomial {
        let n = size as i32;
        let p = pp.min(1.0 - pp);
        let q = 1.0 - p;
        let np = size * p;
        let r = p / q;
        let method = if n == 0 || pp == 0.0 { BinomialMethod::Constant(0.0) }
            else if pp == 1.0 { BinomialMethod::Constant(size) }
            else if np < 30.0 { BinomialMethod::Inversion { qn: smath::powi(q, n) } }
            else { BinomialMethod::Btpe(Btpe::new(np, p, q)) };
        Binomial { n, flip: pp > 0.5, p, q, g: r * (size + 1.0), r, method }
    }

    pub(crate) fn draw(&self, r: &mut Stream) -> f64 {
        let ix = match &self.method {
            BinomialMethod::Constant(v) => return *v,
            BinomialMethod::Inversion { qn } => self.invert(*qn, r),
            BinomialMethod::Btpe(b) => self.btpe(b, r),
        };
        (if self.flip { self.n - ix } else { ix }) as f64
    }

    fn invert(&self, qn: f64, r: &mut Stream) -> i32 {
        loop {
            let (mut ix, mut f, mut u) = (0, qn, r.unif());
            loop {
                if u < f { return ix; }
                if ix > 110 { break; }
                u -= f;
                ix += 1;
                f *= self.g / ix as f64 - self.r;
            }
        }
    }

    fn btpe(&self, b: &Btpe, r: &mut Stream) -> i32 {
        loop {
            let u = r.unif() * b.p4;
            let mut v = r.unif();
            if u <= b.p1 { return (b.xm - b.p1 * v + u) as i32; } // triangle
            let ix;
            if u <= b.p2 { // parallelogram
                let x = b.xl + (u - b.p1) / b.c;
                v = v * b.c + 1.0 - (b.xm - x).abs() / b.p1;
                if v > 1.0 || v <= 0.0 { continue; }
                ix = x as i32;
            } else if u > b.p3 { // right tail
                ix = (b.xr - smath::ln(v) / b.xlr) as i32;
                if ix > self.n { continue; }
                v = v * (u - b.p3) * b.xlr;
            } else { // left tail
                ix = (b.xl + smath::ln(v) / b.xll) as i32;
                if ix < 0 { continue; }
                v = v * (u - b.p2) * b.xll;
            }
            if self.accept(b, ix, v) { return ix; }
        }
    }

    /// Whether `v` is under the scaled probability of `ix`.
    fn accept(&self, b: &Btpe, ix: i32, v: f64) -> bool {
        let k = (ix - b.m).abs();
        if k <= 20 || k as f64 >= b.npq / 2.0 - 1.0 {
            // The ratio f(ix) / f(m), term by term.
            let mut f = 1.0;
            for i in b.m + 1..=ix { f *= self.g / i as f64 - self.r; }
            for i in ix + 1..=b.m { f /= self.g / i as f64 - self.r; }
            return v <= f;
        }
        // Squeeze with bounds on ln f(x), then Stirling's formula.
        let k = k as f64;
        let amaxp = (k / b.npq) * ((k * (k / 3.0 + 0.625) + 0.166_666_666_666_6) / b.npq + 0.5);
        let ynorm = -(k * k) / (2.0 * b.npq);
        let alv = smath::ln(v);
        if alv < ynorm - amaxp { return true; }
        if alv > ynorm + amaxp { return false; }
        let (n, x) = (self.n as f64, ix as f64);
        let (x1, f1, z, w) = (x + 1.0, b.fm + 1.0, n + 1.0 - b.fm, n - x + 1.0);
        let tail = |t: f64| {
            let t2 = t * t;
            (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / t2) / t2) / t2) / t2) / t / 166_320.0
        };
        alv <= b.xm * smath::ln(f1 / x1) + (n - b.m as f64 + 0.5) * smath::ln(z / w)
            + (ix - b.m) as f64 * smath::ln(w * self.p / (x1 * self.q))
            + tail(f1) + tail(z) + tail(x1) + tail(w)
    }
}

impl Btpe {
    fn new(np: f64, p: f64, q: f64) -> Btpe {
        let fm = np + p;
        let m = fm as i32;
        let npq = np * q;
        let p1 = (2.195 * npq.sqrt() - 4.6 * q).trunc() + 0.5;
        let xm = m as f64 + 0.5;
        let (xl, xr) = (xm - p1, xm + p1);
        let c = 0.134 + 20.5 / (15.3 + m as f64);
        let al = (fm - xl) / (fm - xl * p);
        let xll = al * (1.0 + 0.5 * al);
        let al = (xr - fm) / (xr * q);
        let xlr = al * (1.0 + 0.5 * al);
        let p2 = p1 * (1.0 + c + c);
        let p3 = p2 + c / xll;
        Btpe { fm, m, npq, p1, p2, p3, p4: p3 + c / xlr, c, xm, xl, xr, xll, xlr }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Past 46340 from the mode, R 4.6.2 squares the distance in 32 bits,
    /// overflows, and accepts every candidate: three times too many values.
    #[test]
    fn a_huge_binomial_has_the_right_tail() {
        let _s = crate::rng::SeededStream::new(1);
        let b = Binomial::new(1e9, 0.4);
        let n = 200_000;
        let far = crate::rng::with_stream(|r| (0..n).filter(|_| (b.draw(r) - 4e8).abs() > 46_341.0).count());
        let share = far as f64 / n as f64;
        assert!((share - 0.002_777_6).abs() < 6e-4, "{share}"); // exact value from pbinom
    }
}
