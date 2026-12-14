//! Fixed-size exact dot product for shoelace determinants and weighted sums.
//! A single floating-point scale can lose the entire answer when large products
//! cancel and the surviving products are much smaller.

use crate::coverage::ldexp_f64;

// Every finite binary64 product is an integer multiple of 2^-2148, below 2^2048
// in magnitude. Allow another 64 bits for summing a slice's worth of products.
const BASE: i32 = -2148;
const WORDS: usize = ((2048 - BASE + 64) as usize).div_ceil(64);

pub(crate) struct ProductSum {
    // Signed base-2^64 digits. Defer carries until the end: even two products
    // per [f64; 2] in a maximum-length slice add fewer than 2^61 u64s per bin.
    bins: [i128; WORDS],
    first: usize,
    last: usize,
}

impl ProductSum {
    pub(crate) fn new() -> Self {
        Self {
            bins: [0; WORDS],
            first: WORDS,
            last: 0,
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, a: f64, b: f64) {
        // |x| = significand * 2^(shift - 1074), including subnormals.
        fn parts(x: f64) -> (u128, usize) {
            debug_assert!(x.is_finite());
            let bits = x.abs().to_bits();
            let exp = (bits >> 52) as usize;
            let fraction = bits & ((1 << 52) - 1);
            let significand = fraction | (u64::from(exp != 0) << 52);
            (significand.into(), exp.saturating_sub(1))
        }

        let (x, ex) = parts(a);
        let (y, ey) = parts(b);
        let product = x * y;
        let sign = if a.is_sign_negative() == b.is_sign_negative() {
            1
        } else {
            -1
        };
        let i = (ex + ey) / 64;
        let shift = (ex + ey) % 64;
        // The 106-bit product straddles at most three bins.
        let upper = product >> (64 - shift);
        self.bins[i] += sign * i128::from((product << shift) as u64);
        self.bins[i + 1] += sign * i128::from(upper as u64);
        self.bins[i + 2] += sign * (upper >> 64) as i128;
        self.first = self.first.min(i);
        self.last = self.last.max(i + 3);
    }

    /// Return the leading bits separately from their exponent so division by
    /// total weight and halving a shoelace sum can precede rounding to binary64.
    pub(crate) fn finish(mut self) -> ScaledSum {
        if self.first > self.last {
            return ScaledSum::default();
        }
        let digits = &mut self.bins[self.first..=self.last];
        fn carry(digits: &mut [i128]) {
            for i in 0..digits.len() - 1 {
                digits[i + 1] += digits[i] >> 64;
                digits[i] &= u64::MAX as i128;
            }
        }
        carry(digits);
        let negative = digits[digits.len() - 1] < 0;
        if negative {
            for d in digits.iter_mut() {
                *d = -*d;
            }
            carry(digits);
        }
        let Some(i) = digits.iter().rposition(|&d| d != 0) else {
            return ScaledSum::default();
        };
        let hi = digits[i] as u64;
        let lo = if i == 0 { 0 } else { digits[i - 1] as u64 };
        let shift = hi.leading_zeros();
        let pair = ((hi as u128) << 64) | lo as u128;
        let mut head = (pair >> (64 - shift)) as u64;
        // Keep a sticky bit to distinguish a midpoint from just above it.
        if (lo << shift) != 0 || digits[..i.saturating_sub(1)].iter().any(|&d| d != 0) {
            head |= 1;
        }
        ScaledSum {
            head,
            exponent: BASE + 64 * (self.first + i) as i32 - shift as i32,
            negative,
        }
    }
}

/// Magnitude is `head * 2^exponent`. For nonzero sums bit 63 is set and
/// bit 0 includes all discarded low bits.
#[derive(Default)]
pub(crate) struct ScaledSum {
    head: u64,
    exponent: i32,
    negative: bool,
}

impl ScaledSum {
    /// Round once, including when the requested result is subnormal.
    pub(crate) fn value(&self, shift: i32) -> f64 {
        let exp = self.exponent + shift;
        let leading_exp = exp + 63;
        let magnitude = if leading_exp < -1075 {
            0.0
        } else if leading_exp < -1022 {
            // Fewer than 53 significant bits remain. Round in units of 2^-1074.
            let lost = (-1074 - exp) as u32;
            let bits = self.head as u128;
            let units = bits >> lost;
            let half = 1_u128 << (lost - 1);
            let round = (bits & (2 * half - 1)) + (units & 1) > half;
            f64::from_bits(units as u64 + u64::from(round))
        } else {
            ldexp_f64(self.head as f64, exp)
        };
        if self.negative { -magnitude } else { magnitude }
    }

    pub(crate) fn divided_by(&self, weight: f64) -> f64 {
        let signed = if self.negative {
            -(self.head as f64)
        } else {
            self.head as f64
        };
        ldexp_f64(signed / weight, self.exponent)
    }
}
