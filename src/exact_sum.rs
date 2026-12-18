//! Fixed-point sums of finite binary64 inputs. A value is an integer times
//! 2^-1074 with at most 2098 bits. Products need twice that range, plus
//! 64 carry bits for summing up to usize::MAX terms. No per-sample allocation.
//!
//! [`ProductSum`] keeps an ordinary sum of products in registers (a 192-bit fixed-point
//! number) and touches the full width, allocated once per accumulator, only for terms outside
//! that.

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

// `product << shift` (`shift < 64`) as three words, least significant first.
#[inline(always)]
fn shifted_words(product: u128, shift: u32) -> [u64; 3] {
    let lo = product as u64;
    let hi = (product >> 64) as u64;
    [
        lo << shift,
        (hi << shift) | ((lo >> 1) >> (63 - shift)),
        (hi >> 1) >> (63 - shift),
    ]
}

// Add `product << shift` (`shift < 64`) to `words[0..3]`, rippling a carry out of the third
// word upward. Returns one past the highest word changed and whether a carry left `words`.
#[inline(always)]
fn add_shifted(words: &mut [u64], product: u128, shift: u32) -> (usize, bool) {
    let [w0, w1, w2] = shifted_words(product, shift);
    let (s0, c0) = words[0].overflowing_add(w0);
    let (t1, c1a) = words[1].overflowing_add(w1);
    let (s1, c1b) = t1.overflowing_add(c0 as u64);
    let (t2, c2a) = words[2].overflowing_add(w2);
    let (s2, c2b) = t2.overflowing_add((c1a | c1b) as u64);
    words[0] = s0;
    words[1] = s1;
    words[2] = s2;
    if c2a | c2b {
        ripple(words, 3)
    } else {
        (3, false)
    }
}

// Add one at `words[from]` and propagate the carry, with the same return as `add_shifted`.
fn ripple(words: &mut [u64], from: usize) -> (usize, bool) {
    for (j, word) in words.iter_mut().enumerate().skip(from) {
        let (sum, carry) = word.overflowing_add(1);
        *word = sum;
        if !carry {
            return (j + 1, false);
        }
    }
    (words.len(), true)
}

// Keep the top 64 bits and a sticky bit for round-to-nearest on conversion. `words` is least
// significant first and `words[0]` has weight 2^base; returns the leading bit's exponent.
fn leading_bits(words: &[u64], base: i32) -> (u64, i32) {
    let Some(i) = words.iter().rposition(|&w| w != 0) else {
        return (0, 0);
    };
    let shift = words[i].leading_zeros();
    let mut top = words[i] << shift;
    if i > 0 {
        let next = words[i - 1];
        top |= ((next as u128) << shift >> 64) as u64;
        if next << shift != 0 || words[..i - 1].iter().any(|&w| w != 0) {
            top |= 1;
        }
    }
    (top, base + i as i32 * 64 + 63 - shift as i32)
}

// `a + b + carry` and the carry out.
#[inline(always)]
fn add_carry(a: u64, b: u64, carry: bool) -> (u64, bool) {
    let (sum, c1) = a.overflowing_add(b);
    let (sum, c2) = sum.overflowing_add(u64::from(carry));
    (sum, c1 || c2)
}

// The side a product `a·b` is summed on (0 when the operand signs agree, 1 when they differ;
// no branch on the sign), its integer significand, and its offset in units of 2^-2148.
#[inline(always)]
fn product_parts(a: f64, b: f64) -> (usize, u128, usize) {
    let (x, i) = parts(a);
    let (y, j) = parts(b);
    let side = ((a.to_bits() ^ b.to_bits()) >> 63) as usize;
    (side, x as u128 * y as u128, i + j)
}

#[derive(Clone, Debug)]
pub(crate) struct Unsigned<const N: usize> {
    words: [u64; N],
    /// Every word at or above `len` is zero. `Mass` keeps it exact (one past the top non-zero
    /// word); `Products` (from `Mass::scaled`) only keeps it an upper bound.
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

    // Add `product << offset` as one three-word add with carry; a carry out of the
    // third word (rare) ripples upward. `len` stays an upper bound on the top
    // non-zero word, which is all `scaled` needs.
    #[inline]
    fn add_product(&mut self, product: u128, offset: usize) {
        let i = offset / 64;
        let (end, overflow) = add_shifted(&mut self.words[i..], product, (offset % 64) as u32);
        debug_assert!(!overflow, "fixed-point width covers usize::MAX terms");
        self.len = self.len.max(i + end);
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.words.iter().rev().cmp(other.words.iter().rev())
    }

    fn leading_bits(&self, base: i32) -> (u64, i32) {
        leading_bits(&self.words[..self.len], base)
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

/// `a + b` if it is exact in `f64`; `None` if it rounds or overflows. When `|a| >= |b|`,
/// `(a + b) - a` is computed exactly (Fast2Sum), so it equals `b` only for an exact sum;
/// checking both orders covers `|b| > |a|`. An overflowed sum fails both.
#[inline]
fn exact_f64_add(a: f64, b: f64) -> Option<f64> {
    let s = a + b;
    ((s - a == b) & (s - b == a)).then_some(s)
}

/// The low 29 fraction bits, zero in every `f32` and every integer below 2^24: sums of such
/// values are usually exact in `f64`.
const SHORT_ZERO_BITS: u64 = (1 << 29) - 1;

/// `hi + lo + x` as two `f64`s again, if that is exact. Knuth's TwoSum gives the rounding
/// error of `hi + x` exactly; an overflow anywhere makes it infinite or NaN, which
/// `exact_f64_add` rejects. A sum is `-0.0` only if both operands are, so from `+0.0` neither
/// `hi`, the error nor `lo` ever is, and `hi + lo` rounds a zero total to `+0.0`.
#[inline(always)]
fn lane_sum(hi: f64, lo: f64, x: f64) -> Option<(f64, f64)> {
    let sum = hi + x;
    let x_part = sum - hi;
    let err = (hi - (sum - x_part)) + (x - x_part);
    exact_f64_add(lo, err).map(|lo| (sum, lo))
}

/// Words in [`Wide`]: every exact sum fits (see the module docs).
const FULL: usize = 67;

/// The full-width spill: a two's complement integer in units of 2^-2148, stored as its low
/// `top` words; every word above is `fill` (0, or all ones for a negative value) and is not
/// stored. Every word below `bottom` is zero, so scans start there. Products of finite `f64`s
/// are below 2^4196, so `usize::MAX` of them stay below 2^4260 and the value always fits in
/// `FULL` words (2^4287 signed): `top` never passes `FULL`.
#[derive(Clone, Debug)]
struct Wide {
    words: [u64; FULL],
    bottom: usize,
    top: usize,
    fill: u64,
}

impl Default for Wide {
    fn default() -> Self {
        Self {
            words: [0; FULL],
            bottom: FULL,
            top: 0,
            fill: 0,
        }
    }
}

impl Wide {
    #[inline(always)]
    fn add_term(&mut self, a: f64, b: f64) {
        let (side, product, offset) = product_parts(a, b);
        let [w0, w1, w2] = shifted_words(product, (offset % 64) as u32);
        // `-x` is `!x + 1` over the infinite sign extension.
        let ext = 0u64.wrapping_sub(side as u64);
        self.add_words(offset / 64, &[w0 ^ ext, w1 ^ ext, w2 ^ ext], ext, side == 1);
    }

    fn merge(&mut self, other: &Self) {
        let bottom = other.bottom.min(other.top);
        let words = &other.words[bottom..other.top];
        self.add_words(bottom, words, other.fill, false);
    }

    // Add the infinite two's complement integer that is zero below word `at`, `src` from there
    // and `ext` (0 or all ones) above, plus `carry` at word `at`.
    #[inline(always)]
    fn add_words(&mut self, at: usize, src: &[u64], ext: u64, carry: bool) {
        let end = at + src.len();
        if self.top < end {
            if self.fill != 0 {
                self.bottom = self.bottom.min(self.top);
            }
            self.words[self.top..end].fill(self.fill);
            self.top = end;
        }
        self.bottom = self.bottom.min(at);
        let mut carry = carry;
        for (word, &s) in self.words[at..end].iter_mut().zip(src) {
            (*word, carry) = add_carry(*word, s, carry);
        }
        // Adding `ext + carry` changes a word unless it is 0 + 0 or !0 + 1 (which leaves the
        // word and the carry as they are), so the ripple stops there.
        let mut j = end;
        while (ext == 0) == carry {
            if j == self.top {
                // Every word from `top` up is `fill`, so they all become the same word, except
                // that the first one may carry differently from the rest: then store it.
                let (word, next) = add_carry(self.fill, ext, carry);
                if next == carry {
                    self.fill = word;
                } else {
                    self.words[j] = word;
                    self.top += 1;
                }
                return;
            }
            (self.words[j], carry) = add_carry(self.words[j], ext, carry);
            j += 1;
        }
    }

    // The sign and leading bits (see `leading_bits`).
    fn signed_leading_bits(&self) -> (f64, u64, i32) {
        let bottom = self.bottom.min(self.top);
        let words = &self.words[bottom..self.top];
        let base = 64 * bottom as i32 - 2148;
        if self.fill == 0 {
            let (top, e) = leading_bits(words, base);
            return (1., top, e);
        }
        // Negative: the magnitude's words are `!w` above the lowest non-zero word `low`, `-w`
        // at it and zero below, as negating carries through zero words only.
        let Some(low) = words.iter().position(|&w| w != 0) else {
            // Every stored word is zero: the value is `-2^(64 · top)`.
            return (-1., 1 << 63, 64 * self.top as i32 - 2148);
        };
        let magnitude = |j: usize| {
            if j > low {
                !words[j]
            } else {
                words[j].wrapping_neg()
            }
        };
        let high = (low..words.len())
            .rev()
            .find(|&j| magnitude(j) != 0)
            .unwrap_or(low);
        let below = if high > low { magnitude(high - 1) } else { 0 };
        let (top, e) = leading_bits(&[below, magnitude(high)], base + 64 * high as i32 - 64);
        // Any non-zero word under those two is `low`'s.
        (-1., top | u64::from(high > low + 1), e)
    }
}

/// [`Fixed::anchor`] until a term misses: `lo` counts 2^-144 and `hi` 2^-80. A term `a · b`
/// fits when the binary exponents of `a` and `b` sum to `-40..24`: values in `[2^-40, 2^24)`
/// at full coverage, and coverage down to `2^-40` (`COV_EPS`) for values near 1.
const DEFAULT_ANCHOR: usize = 2148 - 144;

/// The smallest anchor [`Fixed::value`] rounds at: from there on the power of two that scales
/// its 64-bit significand is a normal `f64`, so the result is normal and rounded only once.
const ROUND_ANCHOR: usize = 2148 - 959;

/// A 192-bit fixed-point number, exactly `(hi · 2^64 + lo) · 2^(anchor - 2148)` with `lo`
/// unsigned and `hi` signed: [`ProductSum`]'s register part.
#[derive(Clone, Copy, Debug)]
struct Fixed {
    hi: i128,
    lo: u64,
    anchor: usize,
}

impl Default for Fixed {
    fn default() -> Self {
        Self {
            hi: 0,
            lo: 0,
            anchor: DEFAULT_ANCHOR,
        }
    }
}

impl Fixed {
    fn is_zero(&self) -> bool {
        self.hi == 0 && self.lo == 0
    }

    // Add `a · b` (`a` positive and normal) if it fits exactly: its lowest bit at or above
    // `lo`'s unit and less than 2^64 units above it (`shift < 64`), and `hi` not overflowing.
    // A zero term always fits; a subnormal `b` never does (it is rare enough to spill).
    #[inline(always)]
    fn add(&mut self, a: f64, b: f64) -> bool {
        debug_assert!(a.is_normal() && a > 0.0);
        let (ab, bb) = (a.to_bits(), b.to_bits());
        let eb = (bb >> 52) & 2047;
        if eb == 0 {
            return bb << 1 == 0;
        }
        // `a`'s significand with its implicit bit and the product's sign, which is `b`'s.
        let c = ((ab & ((1 << 52) - 1)) | (1 << 52)) as i64;
        let negative = (bb as i64) >> 63;
        let c = (c ^ negative) - negative;
        // `a · b = (c · m) · 2^(i + j - 2148)` with the offsets `i`, `j` of `parts`, the biased
        // exponents less one; in `lo`'s units it is `product << shift`.
        let shift = ((ab >> 52) + eb).wrapping_sub(self.anchor as u64 + 2);
        // A short `b` (see `SHORT_ZERO_BITS`) has a 24-bit significand `m >> 29`, which can
        // carry the shift itself: for `shift` in `35..75` the term is
        // `((m >> 29) << (shift - 35)) · c` units of `hi`, one multiply of two `i64`s (below
        // 2^63 and 2^53) with no wide shift, added straight to `hi`.
        let short_shift = shift.wrapping_sub(35);
        if bb & SHORT_ZERO_BITS == 0 && short_shift < 40 {
            let m = (((bb >> 29) & ((1 << 23) - 1)) | (1 << 23)) as i64;
            let term = i128::from(m << short_shift) * i128::from(c);
            return match self.hi.checked_add(term) {
                Some(hi) => {
                    self.hi = hi;
                    true
                }
                None => false,
            };
        }
        if shift < 64 {
            // `b`'s significand; both factors are below 2^53 in magnitude, so this is one
            // signed 64-bit multiply.
            let m = ((bb & ((1 << 52) - 1)) | (1 << 52)) as i64;
            let product = i128::from(m) * i128::from(c);
            let (low, high) = (product as u64, (product >> 64) as i64);
            // `product · 2^shift` as three words: the low one, and the 128 bits above it. The
            // arithmetic shifts make that the floor for either sign, matching the unsigned low
            // word; at most 106 + 63 bits, so it cannot overflow. Shifting by one and then by
            // `63 - shift` (both below 64) is a shift by `64 - shift` that is zero for `shift ==
            // 0`, in single-word shifts only (a double-word shift is slow).
            let middle = ((high as u64) << shift) | ((low >> 1) >> (63 - shift));
            let top = (high >> 1) >> (63 - shift);
            let upper = (i128::from(top) << 64) | i128::from(middle);
            let (lo, carry) = self.lo.overflowing_add(low << shift);
            if let Some(hi) = self.hi.checked_add(upper + i128::from(carry)) {
                self.hi = hi;
                self.lo = lo;
                return true;
            }
        }
        false
    }

    // A zero anchored so that `b` lands where 1.0 does by default: values from 2^-40 to 2^24
    // times `b` then fit at full coverage, and coverage down to 2^-40 at `b`.
    #[inline(always)]
    fn anchored_at(b: f64) -> Self {
        Self {
            anchor: parts(b).1 + DEFAULT_ANCHOR - 1022,
            ..Self::default()
        }
    }

    // Add `x` if it fits exactly: unlike `add(1.0, x)`, below the window too while only zero
    // bits drop.
    #[inline(always)]
    fn add_f64(&mut self, x: f64) -> bool {
        let (m, j) = parts(x);
        let m = if x.is_sign_negative() {
            -i128::from(m)
        } else {
            i128::from(m)
        };
        self.add_int(m, j + 1074)
    }

    // Add `v · 2^(offset - 2148)` if it fits exactly, dropping only zero bits below `lo`.
    #[inline]
    fn add_int(&mut self, v: i128, offset: usize) -> bool {
        if v == 0 {
            return true;
        }
        let (v, shift) = if offset >= self.anchor {
            (v, offset - self.anchor)
        } else {
            let drop = self.anchor - offset;
            if drop >= 128 || v.trailing_zeros() < drop as u32 {
                return false;
            }
            (v >> drop, 0)
        };
        let (lo, upper) = if shift < 64 {
            // As in `add`: `v · 2^shift` split at 2^64, the upper part at most 127 + 63 - 64
            // bits.
            ((v as u64) << shift, (v >> 1) >> (63 - shift))
        } else if shift < 192
            && v.checked_shl((shift - 64) as u32)
                .map(|x| x >> (shift - 64))
                == Some(v)
        {
            (0, v << (shift - 64))
        } else {
            return false;
        };
        let (lo, carry) = self.lo.overflowing_add(lo);
        // A carry comes only with `shift < 64`, whose `upper` is below 2^126 in magnitude, so
        // adding it cannot overflow; adding the result to `hi` is checked.
        let Some(hi) = self.hi.checked_add(upper + i128::from(carry)) else {
            return false;
        };
        (self.hi, self.lo) = (hi, lo);
        true
    }

    // Add another fixed-point number if their sum fits exactly at one of the two anchors.
    fn merge(&mut self, other: &Self) -> bool {
        if other.is_zero() {
            return true;
        }
        if self.is_zero() {
            *self = *other;
            return true;
        }
        let at = |mut base: Self, part: &Self| {
            (base.add_int(i128::from(part.lo), part.anchor)
                && base.add_int(part.hi, part.anchor + 64))
            .then_some(base)
        };
        match at(*self, other).or_else(|| at(*other, self)) {
            Some(sum) => {
                *self = sum;
                true
            }
            None => false,
        }
    }

    // Add to `wide`, exactly. `anchor` is at most `2045 + 982` (`anchored_at`), so the top of
    // `hi` (191 bits up, word 50) stays inside `FULL`.
    fn add_to(&self, wide: &mut Wide) {
        let ext = (self.hi >> 127) as u64;
        let words = [self.lo, self.hi as u64, (self.hi >> 64) as u64, ext];
        let s = (self.anchor % 64) as u32;
        let up = |k: usize| (words[k] << s) | ((words[k - 1] >> 1) >> (63 - s));
        let shifted = [words[0] << s, up(1), up(2), up(3)];
        wide.add_words(self.anchor / 64, &shifted, ext, false);
    }

    // Rounded once, for `anchor >= ROUND_ANCHOR`, without converting `i128` to `f64` (a
    // library call) and without negating. The 192-bit two's complement value is shifted left
    // past its redundant sign bits and cut to its top 64 bits `t`, the floor of the value over
    // a power of two whatever its sign. Or-ing in a sticky bit for anything cut off makes that
    // round to odd, and an `i64` with at least 63 significant bits that has been rounded to odd
    // converts to `f64` (rounding to nearest even once) exactly as the whole value would.
    // Scaling by a normal power of two is then exact, or overflows to infinity as the exact
    // value would round.
    #[inline(always)]
    fn value(&self) -> f64 {
        debug_assert!(self.anchor >= ROUND_ANCHOR);
        let (h1, h0, l) = ((self.hi >> 64) as i64, self.hi as u64, self.lo);
        // The word holding the leading bit (the first that is not a copy of the sign bit of
        // the words below), the word below it, whether any word below that is non-zero, and
        // the top word's offset in words from `lo`.
        let (top, next, rest, words) = if h1 != (h0 as i64) >> 63 {
            (h1, h0, l != 0, 2)
        } else if h0 as i64 != (l as i64) >> 63 {
            (h0 as i64, l, false, 1)
        } else {
            (l as i64, 0, false, 0)
        };
        // Redundant sign bits in `top`: at most 63, as `top ^ sign` has at most 64 leading zeros.
        let n = (top ^ (top >> 63)).leading_zeros() - 1;
        let t = (top << n) | ((next >> 1) >> (63 - n)) as i64;
        let t = t | i64::from((next << n != 0) | rest);
        // The value is `t · 2^(64 · words - n)` units of 2^(anchor - 2148), at least 2^-1022
        // when `anchor >= ROUND_ANCHOR`. A zero value has `t == 0` and converts to `+0.0`.
        let e = self.anchor + 64 * words + 1023 - 2148 - n as usize;
        t as f64 * f64::from_bits((e as u64) << 52)
    }

    // The sign and leading bits (see `leading_bits`), at any anchor.
    fn leading(&self) -> (f64, u64, i32) {
        // The magnitude as three words: for negative `hi` and non-zero `lo` it is
        // `!hi · 2^64 + (2^64 - lo)`.
        let (low, high) = match (self.hi < 0, self.lo) {
            (false, lo) => (lo, self.hi as u128),
            (true, 0) => (0, self.hi.unsigned_abs()),
            (true, lo) => (lo.wrapping_neg(), !self.hi as u128),
        };
        let words = [low, high as u64, (high >> 64) as u64];
        let (top, e) = leading_bits(&words, self.anchor as i32 - 2148);
        (if self.hi < 0 { -1. } else { 1. }, top, e)
    }
}

/// Exact `Σ a·b` over finite `f64` pairs with `a > 0` (coverage or weight), rounded once by
/// [`Self::value`]. Small, and held in registers across a per-cell loop: no call on the hot
/// path or in `value` is handed a pointer into it.
///
/// The sum is always exactly `hi + lo + fixed + spill`, so where a term lands changes only the
/// cost, never the result:
///
/// - `hi + lo`, the lane: terms `1 · b` (full-coverage cells), each added to `hi` with its
///   rounding error added to `lo` (`lane_sum`). With only these, the sum rounds with one `f64`
///   addition. The first error that does not add to `lo` exactly closes the lane: `lo` moves to
///   `fixed` and becomes NaN, which fails every later exactness test, so data with too wide a
///   range for two `f64`s stops paying a mispredicted branch per cell, and no separate flag
///   takes a register. Short values keep adding to `hi` while that is exact. These tests are
///   plain binary64 arithmetic rounded to nearest, which x86-64, aarch64 and wasm32 all do the
///   same way, and NaN is only ever compared, never read bitwise, so every target takes the
///   same path.
/// - `fixed`: other terms that fit it exactly (see [`Fixed::add`]).
/// - `spill`: every other term, and fixed-point parts that cannot be merged. Allocated on the
///   first such term, so data in range never allocates.
///
/// While `fixed` is zero its anchor may move to the term at hand (`Fixed::anchored_at`), so
/// data far from the default range stays in registers too. A zero total is `+0.0`.
#[derive(Clone, Debug)]
pub(crate) struct ProductSum {
    hi: f64,
    /// NaN once the lane is closed (see `lane_lo`).
    lo: f64,
    fixed: Fixed,
    spill: Option<Box<Wide>>,
}

impl Default for ProductSum {
    fn default() -> Self {
        Self {
            hi: 0.0,
            lo: 0.0,
            fixed: Fixed::default(),
            spill: None,
        }
    }
}

impl ProductSum {
    /// Add `a · b` for finite `a > 0` and finite `b`.
    #[inline(always)]
    pub(crate) fn add(&mut self, a: f64, b: f64) {
        if !a.is_normal() {
            // Never a coverage above `COV_EPS`: the registers take normal factors only.
            self.spill_mut().add_term(a, b);
        } else if !self.add_inline(a, b) {
            self.add_outside(a, b);
        }
    }

    /// Add `a · b` (normal `a > 0`, finite `b`) with no call: `false`, adding nothing, only
    /// when the lane closes or the term needs a spill and there is none yet. Per-cell loops use
    /// this and hand those cases to a cold function: x86-64 keeps no `f64` register across a
    /// call, so a call anywhere in the loop body, even one never taken, pushes the caller's
    /// other per-cell state out of registers.
    #[inline(always)]
    pub(crate) fn add_inline(&mut self, a: f64, b: f64) -> bool {
        debug_assert!(a > 0.0 && a.is_normal() && b.is_finite());
        if a == 1.0 {
            // Short values first try a plain addition, as their sums are usually exact; while
            // they are, `lo` stays zero. Once one is not, `lo` holds its error (or NaN) and every
            // later term takes the error-tracking path, so the branch stays predictable.
            if b.to_bits() & SHORT_ZERO_BITS == 0
                && self.lo == 0.0
                && let Some(hi) = exact_f64_add(self.hi, b)
            {
                self.hi = hi;
                return true;
            }
            // A closed lane's NaN `lo` fails here too, so the term goes on to `fixed`; an open
            // lane that fails closes.
            if self.add_lane(b) {
                return true;
            }
            if !self.lo.is_nan() {
                return false;
            }
        }
        self.add_unlaned(a, b)
    }

    // `add_inline`'s `false` cases: close the lane if it just failed, then add the term to
    // `fixed` or the spill.
    #[cold]
    #[inline(never)]
    fn add_outside(&mut self, a: f64, b: f64) {
        if a == 1.0 && !self.lo.is_nan() {
            let lo = std::mem::replace(&mut self.lo, f64::NAN);
            self.add_fixed_or_spill(1.0, lo);
        }
        self.add_fixed_or_spill(a, b);
    }

    fn add_fixed_or_spill(&mut self, a: f64, b: f64) {
        if !self.add_unlaned(a, b) {
            self.spill_mut().add_term(a, b);
        }
    }

    // `lo` while the lane is open, else zero: a closed lane's `lo` has moved to `fixed` or the
    // spill.
    #[inline(always)]
    fn lane_lo(&self) -> f64 {
        if self.lo.is_nan() { 0.0 } else { self.lo }
    }

    // Add `x` to the lane if it stays exact.
    #[inline(always)]
    fn add_lane(&mut self, x: f64) -> bool {
        match lane_sum(self.hi, self.lo, x) {
            Some((hi, lo)) => {
                (self.hi, self.lo) = (hi, lo);
                true
            }
            None => false,
        }
    }

    // `add_inline` without the lane.
    #[inline(always)]
    fn add_unlaned(&mut self, a: f64, b: f64) -> bool {
        if self.fixed.add(a, b) {
            return true;
        }
        if self.fixed.is_zero() {
            let mut fixed = Fixed::anchored_at(b);
            if fixed.add(a, b) {
                self.fixed = fixed;
                return true;
            }
        }
        match &mut self.spill {
            Some(wide) => {
                wide.add_term(a, b);
                true
            }
            None => false,
        }
    }

    // Boxed: the spill is rare, and the accumulator that refers to it stays small enough to live
    // in registers.
    fn spill_mut(&mut self) -> &mut Wide {
        self.spill.get_or_insert_with(Box::default)
    }

    /// Add another exact sum. Exact, so merging partial sums in any grouping or order gives
    /// the same total as adding every product to one accumulator.
    pub(crate) fn merge(&mut self, other: &Self) {
        for x in [other.hi, other.lane_lo()] {
            if !(self.add_lane(x) || self.fixed.add_f64(x)) {
                self.add_fixed_or_spill(1.0, x);
            }
        }
        if let Some(theirs) = &other.spill {
            self.spill_mut().merge(theirs);
        }
        if !self.fixed.merge(&other.fixed) {
            other.fixed.add_to(self.spill_mut());
        }
    }

    // The parts by value, so that no call is handed a pointer into the accumulator.
    fn parts(&self) -> Parts<'_> {
        (self.hi, self.lane_lo(), self.fixed, self.spill.as_deref())
    }

    pub(crate) fn normalized(&self) -> (f64, i32) {
        let (sign, top, e) = leading(self.parts());
        (sign * top as f64 * 2f64.powi(-63), e)
    }

    /// The exact sum rounded once to nearest even.
    #[inline(always)]
    pub(crate) fn value(&self) -> f64 {
        if self.spill.is_none() {
            if self.fixed.is_zero() {
                // Only the lane holds terms, and `hi + lo` is exact, so the addition rounds
                // it once (`+0.0` when empty).
                return self.hi + self.lane_lo();
            }
            let mut fixed = self.fixed;
            // The lane's parts usually fit `fixed` as unit terms; `add_f64` takes the rest.
            if fixed.anchor >= ROUND_ANCHOR
                && (fixed.add(1.0, self.hi) || fixed.add_f64(self.hi))
                && (fixed.add(1.0, self.lane_lo()) || fixed.add_f64(self.lane_lo()))
            {
                return fixed.value();
            }
        }
        rounded(self.parts())
    }
}

/// [`ProductSum`]'s parts: `hi`, `lo`, `fixed` and `spill`.
type Parts<'a> = (f64, f64, Fixed, Option<&'a Wide>);

// The sign and leading bits (see `leading_bits`) of the sum of `parts`.
fn leading((hi, lo, fixed, spill): Parts<'_>) -> (f64, u64, i32) {
    if spill.is_none() {
        let mut fixed = fixed;
        if fixed.add_f64(hi) && fixed.add_f64(lo) {
            return fixed.leading();
        }
    }
    let mut total = spill.cloned().unwrap_or_default();
    fixed.add_to(&mut total);
    total.add_term(1.0, hi);
    total.add_term(1.0, lo);
    total.signed_leading_bits()
}

#[cold]
#[inline(never)]
fn rounded(parts: Parts<'_>) -> f64 {
    let (sign, top, e) = leading(parts);
    round(sign, top, e)
}

// The nearest `f64` to `sign · top · 2^(e - 63)`, where `top` carries a sticky bit (see
// `leading_bits`).
fn round(sign: f64, top: u64, e: i32) -> f64 {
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

#[cfg(test)]
mod tests {
    use super::*;

    // `a - b - borrow` and the borrow out.
    #[inline(always)]
    fn sub_borrow(a: u64, b: u64, borrow: bool) -> (u64, bool) {
        let (diff, b1) = a.overflowing_sub(b);
        let (diff, b2) = diff.overflowing_sub(u64::from(borrow));
        (diff, b1 || b2)
    }

    /// The 0.3.1 accumulator, kept as an independent reference: positive and negative products
    /// summed apart in two full-width magnitudes, subtracted once at the end.
    #[derive(Default)]
    struct Reference {
        positive: Products,
        negative: Products,
    }

    impl Reference {
        fn add(&mut self, a: f64, b: f64) {
            let (side, product, offset) = product_parts(a, b);
            let sum = if side == 0 {
                &mut self.positive
            } else {
                &mut self.negative
            };
            sum.add_product(product, offset);
        }

        fn leading(&self) -> (f64, u64, i32) {
            let (mut big, small, sign) = if self.positive.cmp(&self.negative) == Ordering::Less {
                (self.negative.clone(), &self.positive, -1.)
            } else {
                (self.positive.clone(), &self.negative, 1.)
            };
            let mut borrow = false;
            for (a, &b) in big.words.iter_mut().zip(&small.words) {
                (*a, borrow) = sub_borrow(*a, b, borrow);
            }
            let (top, e) = leading_bits(&big.words, -2148);
            (sign, top, e)
        }
    }

    fn check(sum: &ProductSum, reference: &Reference, what: &str) {
        let (sign, top, e) = reference.leading();
        assert_eq!(
            sum.value().to_bits(),
            round(sign, top, e).to_bits(),
            "{what}"
        );
        let normalized = (sign * top as f64 * 2f64.powi(-63), e);
        assert_eq!(sum.normalized(), normalized, "{what}");
    }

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

    #[test]
    fn product_sum_matches_the_reference_in_any_order_and_grouping() {
        // Terms from every regime: the `f64` lane and its short-value path, full and partial
        // coverage at the default anchor, values that re-anchor, spill (up to 2^±1000 apart,
        // subnormal), cancel or close the lane, pushed in random order into random parts and
        // merged in random order. Every part is checked before each merge and after it.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut unit = move || (next() >> 11) as f64 / (1u64 << 53) as f64;
        let scales = [
            1.0,
            2f64.powi(-30),
            2f64.powi(40),
            1e5,
            1e300,
            1e-300,
            5e-324,
        ];
        let reference = |terms: &[(f64, f64)]| {
            let mut reference = Reference::default();
            terms.iter().for_each(|&(a, b)| reference.add(a, b));
            reference
        };
        for case in 0..2000 {
            let n = (unit() * [4.0, 24.0, 64.0][case % 3]) as usize;
            let terms: Vec<(f64, f64)> = (0..n)
                .map(|_| {
                    let a = match (unit() * 7.0) as usize {
                        0 | 1 => 1.0,
                        2 => 0.5,
                        3 => 1.0 / 3.0,
                        4 => 1e-12,
                        5 => 3.0,
                        _ => 1.0 - unit(),
                    };
                    let b = match (unit() * 5.0) as usize {
                        0 => 0.0,
                        1 => (unit() * 1000.0).floor() - 500.0,
                        2 => (270.0 + 40.0 * unit()) as f32 as f64,
                        _ => (unit() - 0.5) * scales[(unit() * 7.0) as usize],
                    };
                    (a, b)
                })
                .collect();
            let mut parts: Vec<(ProductSum, Vec<(f64, f64)>)> =
                vec![Default::default(); 1 + (unit() * 4.0) as usize];
            for &(a, b) in &terms {
                let k = (unit() * parts.len() as f64) as usize;
                parts[k].0.add(a, b);
                parts[k].1.push((a, b));
            }
            for (sum, terms) in &parts {
                check(
                    sum,
                    &reference(terms),
                    &format!("case {case} part: {terms:?}"),
                );
            }
            while parts.len() > 1 {
                let other = parts.swap_remove((unit() * parts.len() as f64) as usize);
                let k = (unit() * parts.len() as f64) as usize;
                parts[k].0.merge(&other.0);
                parts[k].1.extend(other.1);
                let (sum, terms) = &parts[k];
                check(
                    sum,
                    &reference(terms),
                    &format!("case {case} merge: {terms:?}"),
                );
            }
        }
    }

    #[test]
    fn product_sum_edge_cases_round_once() {
        // Zero products and exact cancellation give `+0.0`, as an exact sum does.
        let mut sum = ProductSum::default();
        for (a, b) in [(1.0, -0.0), (0.5, -0.0), (0.75, -3.0), (0.25, 9.0)] {
            sum.add(a, b);
        }
        assert_eq!(sum.value().to_bits(), 0f64.to_bits());

        // A subnormal value goes to the spill, never as a zero: `0.75 · 2^-1074` rounds up.
        let mut sum = ProductSum::default();
        sum.add(0.75, f64::from_bits(1));
        assert_eq!(sum.value(), f64::from_bits(1));

        // A lane that closes hands `lo` on: `1 + 2^-53` is a tie, which `2^-200` breaks upward
        // only if `lo` outlives the closing. `lo` also anchors the zero `fixed` at `2^-53`, so a
        // later `300` would spill. Only a lane closed by a term far below the data does that
        // (values over 1e-6..1e5 at full coverage never spill); trying `lo` at the current anchor
        // first avoids it, but its failures mispredict on full-range data, so it is not done.
        let mut sum = ProductSum::default();
        for b in [1.0, 2f64.powi(-53), 2f64.powi(-200)] {
            sum.add(1.0, b);
        }
        assert!(sum.lo.is_nan());
        assert_eq!(sum.value(), 1.0 + f64::EPSILON);

        // An overflowing `f64` lane hands the term on: `MAX + MAX - MAX` is `MAX`.
        let mut sum = ProductSum::default();
        for b in [f64::MAX, f64::MAX, -f64::MAX] {
            sum.add(1.0, b);
        }
        assert_eq!(sum.value(), f64::MAX);

        // A residue below `hi`'s unit, `(1 + 2^-52)^2 - (1 + 2^-51) = 2^-104`, sits in `lo`.
        let d = 1.0 + f64::EPSILON;
        let mut sum = ProductSum::default();
        sum.add(d, d);
        sum.add(0.5, -2.0 * (1.0 + 2.0 * f64::EPSILON));
        assert!(sum.fixed.hi == 0 && sum.fixed.lo != 0);
        assert_eq!(sum.value(), 2f64.powi(-104));

        // Full 106-bit products near the bottom of the default range, so the low word carries
        // on repeated adds and merges and a lost carry (2^-80) would show; then doubling by
        // self-merges overflows `hi` and spills.
        let (a, b) = (1.0 / 3.0, 2f64.powi(-36) / 3.0);
        let (mut sum, mut reference) = (ProductSum::default(), Reference::default());
        for _ in 0..8 {
            sum.add(a, b);
            reference.add(a, b);
        }
        check(&sum, &reference, "eight adds");
        for _ in 0..90 {
            let copy = sum.clone();
            sum.merge(&copy);
        }
        assert!(sum.spill.is_some());
        let (sign, top, e) = reference.leading();
        assert_eq!(sum.value(), round(sign, top, e + 90));

        // Rounding midpoints whose tie only a bit below the kept 64 breaks (or that are exact
        // ties), with the leading bit in each of the three words and either sign: a bit in the
        // word below the leading one, one in a lower word, or one in `lo` where `lo` leads.
        let tie = (1i128 << 64) | (1 << 11);
        for (hi, lo) in [
            ((1 << 63) + (1 << 10), 1),
            (-(1 << 63) - (3 << 10), 1),
            (tie | 1, 0),
            (-(tie | 1), 0),
            (tie, 0),
            (0, (1 << 63) | (1 << 10) | 1),
            (0, (1 << 63) | (1 << 10)),
            (-1, (1 << 63) - (1 << 10) - 1),
            (-1, 1),
        ] {
            let sum = ProductSum {
                fixed: Fixed {
                    hi,
                    lo,
                    anchor: DEFAULT_ANCHOR,
                },
                ..ProductSum::default()
            };
            let mut wide = Wide::default();
            sum.fixed.add_to(&mut wide);
            let (sign, top, e) = wide.signed_leading_bits();
            assert_eq!(sum.value(), round(sign, top, e), "{hi} {lo}");
        }
    }

    #[test]
    fn fixed_point_merges_carry_and_align_exactly() {
        // A carry out of `lo` into `hi = i128::MAX` (or past `i128::MIN`) overflows, so the
        // parts spill instead of wrapping: `±(2^127 + 1) · 2^-80` rounds to `±2^47`.
        let part = |hi, lo| ProductSum {
            fixed: Fixed {
                hi,
                lo,
                anchor: DEFAULT_ANCHOR,
            },
            ..ProductSum::default()
        };
        for (a, b, expected) in [
            (1, i128::MAX, 2f64.powi(47)),
            (-2, i128::MIN, -2f64.powi(47)),
        ] {
            let mut sum = part(a, 1 << 63);
            sum.merge(&part(b, 1 << 63));
            assert_eq!(sum.value(), expected);
        }

        // Parts at different anchors merge in registers whenever one anchor holds both, in
        // either order: `1e12 + 0.5` re-anchors, and `1/9` has bits below its unit.
        let (mut big, mut small) = (ProductSum::default(), ProductSum::default());
        big.add(0.5, 2e12 + 1.0);
        small.add(1.0 / 3.0, 1.0 / 3.0);
        assert_ne!(big.fixed.anchor, small.fixed.anchor);
        let mut reference = Reference::default();
        reference.add(0.5, 2e12 + 1.0);
        reference.add(1.0 / 3.0, 1.0 / 3.0);
        for (mut sum, other) in [(big.clone(), &small), (small.clone(), &big)] {
            sum.merge(other);
            assert!(sum.spill.is_none());
            check(&sum, &reference, "aligned merge");
        }
    }
}
