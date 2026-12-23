//! Gamma and beta variates by R's algorithms, so `rgamma`, `rbeta` and the
//! generators built on them give R's numbers after `set.seed`. Follows R's
//! src/nmath/{rgamma,rbeta}.c (GPL-2 or later). Each struct holds what
//! depends only on the parameters.

use r2_kernel::smath;

use crate::rng::Stream;

/// Gamma(shape a, scale): Ahrens and Dieter (1982), "Generating gamma
/// variates by a modified rejection technique", CACM 25, 47-54 (GD) for
/// a >= 1, and their 1974 GS, Computing 12, 223-246, below 1.
pub(crate) struct Gamma { scale: f64, method: GammaMethod }

enum GammaMethod {
    /// Parameters for which nothing is drawn.
    Fixed(f64),
    Small { a: f64, e: f64 },
    Large(GammaLarge),
}

/// The constants of GD.
struct GammaLarge { s: f64, s2: f64, d: f64, q0: f64, b: f64, si: f64, c: f64 }

impl Gamma {
    pub(crate) fn new(a: f64, scale: f64) -> Gamma {
        let method = if a.is_nan() || scale.is_nan() { GammaMethod::Fixed(f64::NAN) }
            else if a <= 0.0 || scale <= 0.0 {
                GammaMethod::Fixed(if scale == 0.0 || a == 0.0 { 0.0 } else { f64::NAN })
            }
            else if !a.is_finite() || !scale.is_finite() { GammaMethod::Fixed(f64::INFINITY) }
            else if a < 1.0 { GammaMethod::Small { a, e: 1.0 + 0.367_879_441_171_442_33 * a } }
            else { GammaMethod::Large(GammaLarge::new(a)) };
        Gamma { scale, method }
    }

    pub(crate) fn draw(&self, r: &mut Stream) -> f64 {
        match &self.method {
            GammaMethod::Fixed(v) => *v,
            GammaMethod::Large(g) => self.scale * g.draw(r),
            GammaMethod::Small { a, e } => loop {
                let p = e * r.unif();
                if p >= 1.0 {
                    let x = -smath::ln((e - p) / a);
                    if r.exp() >= (1.0 - a) * smath::ln(x) { return self.scale * x; }
                } else {
                    let x = smath::exp(smath::ln(p) / a);
                    if r.exp() >= x { return self.scale * x; }
                }
            },
        }
    }
}

impl GammaLarge {
    fn new(a: f64) -> GammaLarge {
        let s2 = a - 0.5;
        let s = s2.sqrt();
        let r = 1.0 / a;
        let q0 = ((((((2.424e-4 * r + 2.4511e-4) * r - 7.388e-5) * r + 0.001_441_21) * r
            + 0.008_011_91) * r + 0.020_831_48) * r + 0.041_666_69) * r;
        let (b, si, c) = if a <= 3.686 {
            (0.463 + s + 0.178 * s2, 1.235, 0.195 / s - 0.079 + 0.16 * s)
        } else if a <= 13.022 {
            (1.654 + 0.0076 * s2, 1.68 / s + 0.275, 0.062 / s + 0.024)
        } else {
            (1.77, 0.75, 0.1515 / s)
        };
        GammaLarge { s, s2, d: 5.656_854 - s * 12.0, q0, b, si, c }
    }

    fn draw(&self, r: &mut Stream) -> f64 {
        let t = r.norm();
        let x = self.s + 0.5 * t;
        if t >= 0.0 { return x * x; }
        let u = r.unif();
        if self.d * u <= t * t * t { return x * x; }
        if x > 0.0 && smath::ln(1.0 - u) <= self.quotient(t) { return x * x; }
        // Double-exponential (Laplace) rejection.
        loop {
            let e = r.exp();
            let u = r.unif();
            let u = u + u - 1.0;
            let t = if u < 0.0 { self.b - self.si * e } else { self.b + self.si * e };
            if t < -0.718_744_837_717_19 { continue; }
            let q = self.quotient(t);
            if q > 0.0 && self.c * u.abs() <= smath::expm1(q) * smath::exp(e - 0.5 * t * t) {
                let x = self.s + 0.5 * t;
                return x * x;
            }
        }
    }

    /// The log of the ratio of the gamma density to the normal's at `t`.
    fn quotient(&self, t: f64) -> f64 {
        let v = t / (self.s + self.s);
        if v.abs() <= 0.25 {
            self.q0 + 0.5 * t * t * ((((((0.1233795 * v - 0.1367177) * v + 0.1423657) * v - 0.1662921) * v
                + 0.2000062) * v - 0.250003) * v + 0.3333333) * v
        } else {
            self.q0 - self.s * t + 0.25 * t * t + (self.s2 + self.s2) * smath::ln(1.0 + v)
        }
    }
}

/// Beta(aa, bb): Cheng (1978), "Generating beta variates with nonintegral
/// shape parameters", CACM 21, 317-322. BB when both shapes are above 1, BC
/// otherwise.
pub(crate) struct Beta {
    /// The smaller and the larger shape, and whether the first is the smaller.
    a: f64, b: f64, first: bool,
    method: BetaMethod,
}

enum BetaMethod {
    /// Parameters for which nothing is drawn.
    Fixed(f64),
    /// Both shapes 0: half the mass at 0, half at 1.
    Ends,
    Bb { beta: f64, gamma: f64 },
    Bc { beta: f64, k1: f64, k2: f64 },
}

impl Beta {
    pub(crate) fn new(aa: f64, bb: f64) -> Beta {
        let (a, b) = (aa.min(bb), aa.max(bb));
        let method = if aa.is_nan() || bb.is_nan() || aa < 0.0 || bb < 0.0 { BetaMethod::Fixed(f64::NAN) }
            else if a.is_infinite() { BetaMethod::Fixed(0.5) }
            else if b == 0.0 { BetaMethod::Ends }
            else if aa.is_infinite() || bb == 0.0 { BetaMethod::Fixed(1.0) }
            else if bb.is_infinite() || aa == 0.0 { BetaMethod::Fixed(0.0) }
            else if a <= 1.0 {
                let beta = 1.0 / a;
                let delta = 1.0 + b - a;
                BetaMethod::Bc {
                    beta,
                    k1: delta * (0.0138889 + 0.0416667 * a) / (b * beta - 0.777778),
                    k2: 0.25 + (0.5 + 0.25 / delta) * a,
                }
            } else {
                let alpha = a + b;
                let beta = ((alpha - 2.0) / (2.0 * a * b - alpha)).sqrt();
                BetaMethod::Bb { beta, gamma: a + 1.0 / beta }
            };
        Beta { a, b, first: aa == a, method }
    }

    pub(crate) fn draw(&self, r: &mut Stream) -> f64 {
        match self.method {
            BetaMethod::Fixed(v) => v,
            BetaMethod::Ends => if r.unif() < 0.5 { 0.0 } else { 1.0 },
            BetaMethod::Bb { beta, gamma } => self.bb(beta, gamma, r),
            BetaMethod::Bc { beta, k1, k2 } => self.bc(beta, k1, k2, r),
        }
    }

    fn bb(&self, beta: f64, gamma: f64, r: &mut Stream) -> f64 {
        let (a, b, alpha) = (self.a, self.b, self.a + self.b);
        let w = loop {
            let (u1, u2) = (r.unif(), r.unif());
            let (v, w) = v_w(u1, beta, a);
            let z = u1 * u1 * u2;
            let g = gamma * v - 1.386_294_4;
            let s = a + g - w;
            if s + 2.609438 >= 5.0 * z { break w; }
            let t = smath::ln(z);
            if s > t || g + alpha * smath::ln(alpha / (b + w)) >= t { break w; }
        };
        if self.first { w / (b + w) } else { b / (b + w) }
    }

    fn bc(&self, beta: f64, k1: f64, k2: f64, r: &mut Stream) -> f64 {
        let (a, b, alpha) = (self.a, self.b, self.a + self.b);
        let w = loop {
            let (u1, u2) = (r.unif(), r.unif());
            let z;
            if u1 < 0.5 {
                let y = u1 * u2;
                z = u1 * y;
                if 0.25 * u2 + z - y >= k1 { continue; }
            } else {
                z = u1 * u1 * u2;
                if z <= 0.25 { break v_w(u1, beta, b).1; }
                if z >= k2 { continue; }
            }
            let (v, w) = v_w(u1, beta, b);
            if alpha * (smath::ln(alpha / (a + w)) + v) - 1.386_294_4 >= smath::ln(z) { break w; }
        };
        if self.first { a / (a + w) } else { w / (a + w) }
    }
}

/// Cheng's V and W, W kept finite.
fn v_w(u1: f64, beta: f64, shape: f64) -> (f64, f64) {
    let v = beta * smath::ln(u1 / (1.0 - u1));
    // Past ln(f64::MAX) the exponential is infinite, which `min` caps too.
    (v, (shape * smath::exp(v)).min(f64::MAX))
}
