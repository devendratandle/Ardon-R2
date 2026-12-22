//! x mod pi/2 for any finite double (Payne-Hanek), for sin, cos and tan
//! past the fast range.
//!
//! The bits of 2/pi are computed here once, on first use, in exact
//! integer arithmetic: pi by Machin's formula (16 atan 1/5 - 4 atan 1/239)
//! in fixed point, then 2/pi by long division. No table is typed in by
//! hand; a test checks the first words against the published value.

use crate::dd::{self, Dd};
use std::sync::OnceLock;

/// Fraction words (64 bits each) of the fixed-point arithmetic: 1,536 bits,
/// past the 971 + 256 a double's largest exponent needs.
const K: usize = 24;
/// Bits of 2/pi kept.
const BITS: usize = 1344;

/// Fixed-point number: word 0 is the integer part, words 1..=K the fraction.
type Fixed = Vec<u64>;

fn div_small(a: &Fixed, d: u64) -> Fixed {
    let mut r: u128 = 0;
    a.iter().map(|&w| {
        let cur = (r << 64) | w as u128;
        r = cur % d as u128;
        (cur / d as u128) as u64
    }).collect()
}

fn add_sub(a: &mut Fixed, b: &Fixed, add: bool) {
    let mut carry = 0i128;
    for i in (0..a.len()).rev() {
        let v = a[i] as i128 + if add { b[i] as i128 } else { -(b[i] as i128) } + carry;
        a[i] = v.rem_euclid(1 << 64) as u64;
        carry = v.div_euclid(1 << 64);
    }
}

fn mul_small(a: &Fixed, m: u64) -> Fixed {
    let mut carry: u128 = 0;
    let mut out = vec![0; a.len()];
    for i in (0..a.len()).rev() {
        let v = a[i] as u128 * m as u128 + carry;
        out[i] = v as u64;
        carry = v >> 64;
    }
    out
}

/// atan(1/k) = sum (-1)^n / ((2n + 1) k^(2n+1)).
fn atan_inv(k: u64) -> Fixed {
    let mut one = vec![0; K + 1];
    one[0] = 1;
    let mut power = div_small(&one, k); // k^-(2n+1)
    let mut sum = power.clone();
    let mut n = 1u64;
    loop {
        power = div_small(&power, k * k);
        if power.iter().all(|&w| w == 0) { return sum; }
        add_sub(&mut sum, &div_small(&power, 2 * n + 1), n % 2 == 0);
        n += 1;
    }
}

/// Bits of 2/pi after the binary point, most significant first, packed
/// into words (bit 1 is the top bit of word 0).
fn two_over_pi() -> &'static [u64] {
    static BITS_OF: OnceLock<Vec<u64>> = OnceLock::new();
    BITS_OF.get_or_init(|| {
        let mut pi = mul_small(&atan_inv(5), 16);
        add_sub(&mut pi, &mul_small(&atan_inv(239), 4), false);
        // Long division of 2 by pi, bit by bit: r < pi throughout.
        let mut r = vec![0u64; K + 1];
        r[0] = 2;
        let mut out = vec![0u64; BITS.div_ceil(64)];
        for i in 0..BITS {
            r = mul_small(&r, 2);
            let ge = r.iter().zip(&pi).find(|(a, b)| a != b).is_none_or(|(a, b)| a > b);
            if ge {
                add_sub(&mut r, &pi, false);
                out[i / 64] |= 1 << (63 - i % 64);
            }
        }
        out
    })
}

/// 64 bits of 2/pi starting at bit `start` (1-based); zeros past the end.
fn word_at(start: usize) -> u64 {
    let b = two_over_pi();
    let get = |i: usize| b.get(i).copied().unwrap_or(0);
    let (w, s) = ((start - 1) / 64, (start - 1) % 64);
    if s == 0 { get(w) } else { (get(w) << s) | (get(w + 1) >> (64 - s)) }
}

/// For finite |x| >= 2^19: (n mod 4, y, yt) with x - n pi/2 = y + yt,
/// |y| <= pi/4.
pub(crate) fn reduce_huge(x: f64) -> (u32, f64, f64) {
    let bits = x.abs().to_bits();
    let m = (bits & ((1 << 52) - 1)) | (1 << 52); // x = m 2^e, m < 2^53
    let e = ((bits >> 52) as i64) - 1075;
    // Terms b_i m 2^(e - i) with i <= e - 2 are multiples of 4: start at
    // i = e - 1. A 192-bit window W of 2/pi from there; P = m W.
    let s = (e - 1).max(1) as usize;
    let w = [word_at(s), word_at(s + 64), word_at(s + 128)];
    let mut p = [0u64; 4]; // P, most significant first (245 bits)
    let mut carry: u128 = 0;
    for i in (0..3).rev() {
        let v = m as u128 * w[i] as u128 + carry;
        p[i + 1] = v as u64;
        carry = v >> 64;
    }
    p[0] = carry as u64;
    // x 2/pi = P 2^(e - s - 191): F fraction bits.
    let f = (191 + s as i64 - e) as u32;
    let (hi, lo) = ((p[0] as u128) << 64 | p[1] as u128, (p[2] as u128) << 64 | p[3] as u128);
    let int = if f >= 128 { hi >> (f - 128) } else { (hi << (128 - f)) | (lo >> f) };
    let mut n = (int & 3) as u32;
    // The fraction alone, at the top of 256 bits.
    let sh = 256 - f;
    let (mut fh, mut fl) = if sh >= 128 { (lo << (sh - 128), 0) } else { ((hi << sh) | (lo >> (128 - sh)), lo << sh) };
    // Past one half: count one more quarter turn, keep frac - 1 (negative).
    let neg = fh >> 127 == 1;
    if neg {
        n = (n + 1) & 3;
        // two's complement of the 256-bit fraction
        fl = (!fl).wrapping_add(1);
        fh = (!fh).wrapping_add((fl == 0) as u128);
    }
    if fh == 0 && fl == 0 { return (n, 0.0, 0.0); } // not reached: no double is a multiple of pi/2
    // Normalise, then the top 53 + 64 bits as a double-double.
    let lz = if fh != 0 { fh.leading_zeros() } else { 128 + fl.leading_zeros() };
    let top = if lz == 0 { fh } else if lz < 128 { (fh << lz) | (fl >> (128 - lz)) } else { fl << (lz - 128) };
    let scale = dd::pow2(-(lz as i32));
    let frac = Dd {
        hi: (top >> 75) as f64 * dd::pow2(-53) * scale,
        lo: ((top >> 11) as u64) as f64 * dd::pow2(-117) * scale,
    };
    let frac = dd::add(Dd { hi: frac.hi, lo: 0.0 }, Dd { hi: frac.lo, lo: 0.0 });
    let r = dd::mul(frac, PIO2);
    let (y, yt) = if neg { (-r.hi, -r.lo) } else { (r.hi, r.lo) };
    if x < 0.0 { ((4 - n) & 3, -y, -yt) } else { (n, y, yt) }
}

const PIO2: Dd = Dd { hi: 1.570_796_326_794_896_558e+00, lo: 6.123_233_995_736_766_036e-17 };

#[cfg(test)]
mod tests {
    #[test]
    fn two_over_pi_matches_the_published_digits() {
        // 2/pi = 0.A2F9836E 4E441529 FC2757D1 F534DDC0 DB629599 3C439041 FE5163AB ...
        let b = super::two_over_pi();
        assert_eq!(b[0], 0xA2F9_836E_4E44_1529);
        assert_eq!(b[1], 0xFC27_57D1_F534_DDC0);
        assert_eq!(b[2], 0xDB62_9599_3C43_9041);
        assert_eq!(b[3] >> 32, 0xFE51_63AB);
    }
}
