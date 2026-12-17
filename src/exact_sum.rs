//! Fixed-point sums of finite binary64 inputs. A value is an integer times
//! 2^-1074 with at most 2098 bits. Products need twice that range, plus
//! 64 carry bits for summing up to usize::MAX terms. No per-sample allocation.

use crate::coverage::ldexp_f64;
use std::cmp::Ordering;

// Return the significand and its bit offset in units of the smallest subnormal.
fn parts(x: f64) -> (u64, usize) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 2047) as usize;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        (fraction, 0)
    } else {
        (fraction | (1 << 52), exponent - 1)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Unsigned<const N: usize> {
    words: [u64; N],
    /// Every word at or above `len` is zero. `Mass` keeps it exact (one past the top non-zero
    /// word); `Products` only keeps it an upper bound, which `ProductSum::difference` trims.
    len: usize,
}

impl<const N: usize> Default for Unsigned<N> {
    fn default() -> Self {
        Self {
            words: [0; N],
            len: 0,
        }
    }
}

impl<const N: usize> Unsigned<N> {
    fn add_word(&mut self, word: u64, offset: usize) {
        let mut i = offset / 64;
        let mut carry = (word as u128) << (offset % 64);
        while carry != 0 {
            carry += self.words[i] as u128;
            self.words[i] = carry as u64;
            carry >>= 64;
            i += 1;
        }
        if word != 0 {
            self.len = self.len.max(i);
        }
    }

    // Add another fixed-point value of the same width, propagating carries.
    fn add_assign(&mut self, other: &Self) {
        let mut carry = 0u128;
        let mut i = 0;
        while i < other.len || (carry != 0 && i < N) {
            carry += self.words[i] as u128 + other.words[i] as u128;
            self.words[i] = carry as u64;
            carry >>= 64;
            i += 1;
        }
        debug_assert_eq!(carry, 0, "fixed-point width covers usize::MAX terms");
        self.len = self.len.max(i);
    }

    // Add `product << offset` as one three-word add with carry; a carry out of the
    // third word (rare) ripples upward. `len` stays an upper bound on the top
    // non-zero word, which is all `ProductSum` and `scaled` need.
    #[inline]
    fn add_product(&mut self, product: u128, offset: usize) {
        let i = offset / 64;
        let sh = (offset % 64) as u32;
        let lo = product as u64;
        let hi = (product >> 64) as u64;
        let w0 = lo << sh;
        let w1 = (hi << sh) | ((lo >> 1) >> (63 - sh));
        let w2 = (hi >> 1) >> (63 - sh);
        let a = &mut self.words[i..i + 3];
        let (s0, c0) = a[0].overflowing_add(w0);
        let (t1, c1a) = a[1].overflowing_add(w1);
        let (s1, c1b) = t1.overflowing_add(c0 as u64);
        let (t2, c2a) = a[2].overflowing_add(w2);
        let (s2, c2b) = t2.overflowing_add((c1a | c1b) as u64);
        a[0] = s0;
        a[1] = s1;
        a[2] = s2;
        if c2a | c2b {
            let mut j = i + 3;
            loop {
                let (s, c) = self.words[j].overflowing_add(1);
                self.words[j] = s;
                j += 1;
                if !c {
                    break;
                }
            }
            self.len = self.len.max(j);
        }
        self.len = self.len.max(i + 3);
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.words.iter().rev().cmp(other.words.iter().rev())
    }

    // Keep the top 64 bits and a sticky bit for round-to-nearest on conversion.
    fn leading_bits(&self, base: i32) -> (u64, i32) {
        if self.len == 0 {
            return (0, 0);
        }
        let i = self.len - 1;
        let shift = self.words[i].leading_zeros();
        let mut top = self.words[i] << shift;
        if i > 0 {
            let next = self.words[i - 1];
            top |= ((next as u128) << shift >> 64) as u64;
            if next << shift != 0 || self.words[..i - 1].iter().any(|&w| w != 0) {
                top |= 1;
            }
        }
        (top, base + i as i32 * 64 + 63 - shift as i32)
    }
}

pub(crate) type Mass = Unsigned<34>;
type Products = Unsigned<67>;

impl Mass {
    pub(crate) fn add(&mut self, x: f64) {
        let (word, offset) = parts(x);
        self.add_word(word, offset);
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.len == 0
    }

    fn scaled(&self, factor: f64) -> Products {
        let (m, offset) = parts(factor);
        let mut out = Products::default();
        for (i, &word) in self.words[..self.len].iter().enumerate() {
            if word != 0 {
                out.add_product(word as u128 * m as u128, offset + i * 64);
            }
        }
        out
    }

    pub(crate) fn total(&self) -> (f64, i32) {
        let (top, e) = self.leading_bits(-1074);
        (top as f64 * 2f64.powi(-63), e)
    }

    // Compare the two leading words in common units. Resolve close calls
    // and very small percentiles with exact integer cross products.
    pub(crate) fn cmp_percentile(&self, p: f64, cum: &Self) -> Ordering {
        // The discarded tail is < 2^-64 in these units. For p >= 0.001
        // that is well inside the relative tolerance below, even after *100.
        if p >= 0.001 {
            let i = self.len - 1;
            let approx = |mass: &Self| {
                let mut hi = mass.words[i] as f64;
                if i > 0 {
                    hi += mass.words[i - 1] as f64 * 2f64.powi(-64);
                }
                hi
            };
            let target = approx(self) * p;
            let boundary = approx(cum) * 100.;
            if target < boundary * (1. - 1e-12) {
                return Ordering::Less;
            }
            if target > boundary * (1. + 1e-12) {
                return Ordering::Greater;
            }
        }
        self.scaled(p).cmp(&cum.scaled(100.))
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ProductSum {
    positive: Products,
    negative: Products,
}

impl ProductSum {
    pub(crate) fn add(&mut self, a: f64, b: f64) {
        let side = if a.is_sign_negative() == b.is_sign_negative() {
            &mut self.positive
        } else {
            &mut self.negative
        };
        let (x, i) = parts(a);
        let (y, j) = parts(b);
        side.add_product(x as u128 * y as u128, i + j);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.positive.len == 0 && self.negative.len == 0
    }

    /// Add another exact sum. Exact, so merging partial sums in any grouping or order gives
    /// the same total as adding every product to one accumulator.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.positive.add_assign(&other.positive);
        self.negative.add_assign(&other.negative);
    }

    fn difference(self) -> (f64, u64, i32) {
        // Words at or above both `len`s are zero, so only the low `n` take part.
        let n = self.positive.len.max(self.negative.len);
        let less = self.positive.words[..n]
            .iter()
            .rev()
            .cmp(self.negative.words[..n].iter().rev())
            == Ordering::Less;
        let (mut big, small, sign) = if less {
            (self.negative, self.positive, -1.)
        } else {
            (self.positive, self.negative, 1.)
        };
        big.len = n;
        let mut borrow = false;
        for (a, &b) in big.words[..n].iter_mut().zip(&small.words[..n]) {
            let (diff, underflow) = a.overflowing_sub(b);
            let (result, carried) = diff.overflowing_sub(u64::from(borrow));
            *a = result;
            borrow = underflow || carried;
        }
        while big.len > 0 && big.words[big.len - 1] == 0 {
            big.len -= 1;
        }
        let (top, e) = big.leading_bits(-2148);
        (sign, top, e)
    }

    pub(crate) fn normalized(self) -> (f64, i32) {
        let (sign, top, e) = self.difference();
        (sign * top as f64 * 2f64.powi(-63), e)
    }

    pub(crate) fn value(self) -> f64 {
        let (sign, top, e) = self.difference();
        if e >= -1022 {
            return sign * ldexp_f64(top as f64, e - 63);
        }
        // Round directly in units of 2^-1074 to avoid rounding twice when
        // a product sum lies just to one side of a subnormal midpoint.
        if e < -1075 {
            return sign * 0.;
        }
        let drop = 63 - (e + 1074);
        let units = ((top as u128) >> drop) as u64;
        let half = 1u64 << (drop - 1);
        let round_up = top & half != 0 && (top & (half - 1) != 0 || units & 1 != 0);
        sign * f64::from_bits(units + u64::from(round_up))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_sum_rounds_once_at_subnormal_midpoints() {
        let tiny = f64::from_bits(1);
        for (offset, expected) in [(-2f64.powi(-55), 0.), (0., 0.), (2f64.powi(-55), tiny)] {
            let mut sum = ProductSum::default();
            sum.add(tiny, 0.5);
            sum.add(tiny, offset);
            assert_eq!(sum.value(), expected);
        }
    }
}
