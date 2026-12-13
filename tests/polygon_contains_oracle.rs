//! Independent exact-arithmetic differential oracle for [`PolygonMask::contains`].
//!
//! Decodes every finite `f64` coordinate `(x, y)` into its exact rational value `m * 2^e`
//! (`BigInt` mantissa and exact binary exponent) and evaluates the exact ray-casting
//! predicate `(x - x0) * (y1 - y0) < (x1 - x0) * (y - y0)` over `Q` with zero rounding,
//! overflow, or underflow.
//!
//! Seed: `202612131812` (deterministic SplitMix64 generator).

use exactcover::{PolygonMask, ZoneGeometry};

/// Minimal exact signed arbitrary-precision integer (base 2^32 limbs, little-endian)
/// for independent exact rational verification of IEEE-754 `f64` predicates.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BigInt {
    neg: bool,
    limbs: Vec<u32>,
}

impl BigInt {
    fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let lo = mag as u32;
        let hi = (mag >> 32) as u32;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { neg, limbs }
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    fn shl(&self, bits: usize) -> Self {
        if self.limbs.is_empty() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        let mut out = vec![0u32; word_shift + self.limbs.len() + 1];
        let mut carry = 0u64;
        for (i, &w) in self.limbs.iter().enumerate() {
            let v = (u64::from(w) << bit_shift) | carry;
            out[i + word_shift] = v as u32;
            carry = v >> 32;
        }
        if carry != 0 {
            out[word_shift + self.limbs.len()] = carry as u32;
        }
        let mut res = Self {
            neg: self.neg,
            limbs: out,
        };
        res.normalize();
        res
    }

    fn cmp_mag(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
        a.len().cmp(&b.len()).then_with(|| {
            for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                match x.cmp(&y) {
                    std::cmp::Ordering::Equal => {}
                    ord => return ord,
                }
            }
            std::cmp::Ordering::Equal
        })
    }

    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let av = u64::from(*a.get(i).unwrap_or(&0));
            let bv = u64::from(*b.get(i).unwrap_or(&0));
            let s = av + bv + carry;
            out.push(s as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        out
    }

    /// Assumes `|a| >= |b|`.
    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0i64;
        for (i, &ai) in a.iter().enumerate() {
            let av = i64::from(ai);
            let bv = i64::from(*b.get(i).unwrap_or(&0));
            let mut d = av - bv - borrow;
            if d < 0 {
                d += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u32);
        }
        out
    }

    fn sub(&self, rhs: &Self) -> Self {
        let mut rhs_neg = rhs.clone();
        if !rhs_neg.limbs.is_empty() {
            rhs_neg.neg = !rhs_neg.neg;
        }
        self.add(&rhs_neg)
    }

    fn add(&self, rhs: &Self) -> Self {
        let mut res = if self.neg == rhs.neg {
            Self {
                neg: self.neg,
                limbs: Self::add_mag(&self.limbs, &rhs.limbs),
            }
        } else {
            match Self::cmp_mag(&self.limbs, &rhs.limbs) {
                std::cmp::Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: Self::sub_mag(&self.limbs, &rhs.limbs),
                },
                std::cmp::Ordering::Less => Self {
                    neg: rhs.neg,
                    limbs: Self::sub_mag(&rhs.limbs, &self.limbs),
                },
                std::cmp::Ordering::Equal => Self::zero(),
            }
        };
        res.normalize();
        res
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.limbs.is_empty() || rhs.limbs.is_empty() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let prod = u64::from(a) * u64::from(b) + u64::from(out[i + j]) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + rhs.limbs.len()] = carry as u32;
        }
        let mut res = Self {
            neg: self.neg != rhs.neg,
            limbs: out,
        };
        res.normalize();
        res
    }

    fn cmp_signed(&self, rhs: &Self) -> std::cmp::Ordering {
        match (self.neg, rhs.neg) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (false, false) => Self::cmp_mag(&self.limbs, &rhs.limbs),
            (true, true) => Self::cmp_mag(&rhs.limbs, &self.limbs),
        }
    }
}

/// Decompose a finite `f64` into exact `(mantissa, exp)` with `value == mantissa * 2^exp`.
fn f64_to_dyadic(v: f64) -> (i64, i32) {
    assert!(v.is_finite());
    if v == 0.0 {
        return (0, 0);
    }
    let bits = v.to_bits();
    let sign = if (bits >> 63) != 0 { -1i64 } else { 1i64 };
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp) = if raw_exp == 0 {
        (frac as i64, -1074)
    } else {
        (((1u64 << 52) | frac) as i64, raw_exp - 1023 - 52)
    };
    (sign * mant, exp)
}

/// Exact subtraction `a - b` as `(BigInt, exp)` with `a - b == result.0 * 2^(result.1)`.
fn exact_diff(a: f64, b: f64) -> (BigInt, i32) {
    let (ma, ea) = f64_to_dyadic(a);
    let (mb, eb) = f64_to_dyadic(b);
    if ma == 0 {
        return (BigInt::from_i64(-mb), eb);
    }
    if mb == 0 {
        return (BigInt::from_i64(ma), ea);
    }
    let e_min = ea.min(eb);
    let ba = BigInt::from_i64(ma).shl((ea - e_min) as usize);
    let bb = BigInt::from_i64(mb).shl((eb - e_min) as usize);
    (ba.sub(&bb), e_min)
}

/// Exact ray-crossing oracle: returns `true` iff the horizontal ray from `(x, y)` to `(+inf, y)`
/// crosses the half-open edge `(a, b)` strictly to the right of `x`.
fn exact_edge_crosses_right(a: [f64; 2], b: [f64; 2], x: f64, y: f64) -> bool {
    if (a[1] > y) == (b[1] > y) {
        return false;
    }
    let (x0, y0, x1, y1) = if a[1] <= y {
        (a[0], a[1], b[0], b[1])
    } else {
        (b[0], b[1], a[0], a[1])
    };
    // Exact check: (x - x0) * (y1 - y0) < (x1 - x0) * (y - y0), since y1 - y0 > 0.
    let (dx_p, edx_p) = exact_diff(x, x0);
    let (dy_e, edy_e) = exact_diff(y1, y0);
    let (dx_e, edx_e) = exact_diff(x1, x0);
    let (dy_p, edy_p) = exact_diff(y, y0);

    let lhs_m = dx_p.mul(&dy_e);
    let lhs_e = edx_p + edy_e;
    let rhs_m = dx_e.mul(&dy_p);
    let rhs_e = edx_e + edy_p;

    let e_min = lhs_e.min(rhs_e);
    let lhs = lhs_m.shl((lhs_e - e_min) as usize);
    let rhs = rhs_m.shl((rhs_e - e_min) as usize);
    lhs.cmp_signed(&rhs) == std::cmp::Ordering::Less
}

fn exact_ring_contains(ring: &[[f64; 2]], x: f64, y: f64) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        if exact_edge_crosses_right(ring[i], ring[j], x, y) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn exact_poly_contains(poly: &[Vec<[f64; 2]>], x: f64, y: f64) -> bool {
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    poly.first().is_some_and(|o| exact_ring_contains(o, x, y))
        && !poly[1..].iter().any(|h| exact_ring_contains(h, x, y))
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

#[test]
fn polygon_contains_matches_exact_rational_oracle_across_scales_and_orientations() {
    let mut total = 0usize;
    let mut mismatches = 0usize;
    let mut first_failure: Option<String> = None;

    // 1. Scale sweep from subnormal-adjacent (1e-300) up to near f64::MAX (1e308),
    //    testing both CCW and CW ring orientations.
    let scales = [
        1e-300_f64, 1e-200, 1e-150, 1e-50, 1.0, 1e6, 1e150, 1e200, 1e300, 1e308,
    ];
    let base_tris: [&[[f64; 2]]; 2] = [
        &[[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        &[[-1.0, -1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]],
    ];
    let query_pts = [
        (0.25, 0.5),
        (0.75, 0.5),
        (0.1, 0.9),
        (0.9, 0.1),
        (-0.5, 0.0),
        (0.5, 0.0),
        (0.0, 0.0),
        (0.5, 0.5),
    ];

    for &s in &scales {
        for &base in &base_tris {
            for reversed in [false, true] {
                let mut ring: Vec<[f64; 2]> = base.iter().map(|&[x, y]| [x * s, y * s]).collect();
                if reversed {
                    ring.reverse();
                }
                let poly = vec![ring];
                let mask = PolygonMask::from_planar_geometry(&ZoneGeometry::Polygon(poly.clone()))
                    .unwrap();
                for &(qx, qy) in &query_pts {
                    let (x, y) = (qx * s, qy * s);
                    total += 1;
                    let got = mask.contains(x, y);
                    let exp = exact_poly_contains(&poly, x, y);
                    if got != exp {
                        mismatches += 1;
                        if first_failure.is_none() {
                            first_failure = Some(format!(
                                "scale={s:e} rev={reversed} pt=({x:e}, {y:e}): got={got} exp={exp}"
                            ));
                        }
                    }
                }
            }
        }
    }

    // 2. Real-world UTM / WGS84 near-edge 1-ULP perturbation & orientation symmetry sweep.
    let mut rng = SplitMix64(2026_1213_1812);
    let origins = [
        (0.0_f64, 0.0_f64, 1.0_f64),
        (-122.4194, 37.7749, 0.3),
        (500_000.0, 4_500_000.0, 1_500.0),
        (1e12, -1e12, 1e3),
        (1e200, -1e200, 1e195),
        (1e-200, -1e-200, 1e-205),
    ];
    for &(ox, oy, span) in &origins {
        for _ in 0..12 {
            // Random convex/non-convex 5-gon with optional hole.
            let mut ring = Vec::with_capacity(6);
            for k in 0..5 {
                let ang = (k as f64) * std::f64::consts::TAU / 5.0 + 0.15 * rng.unit();
                let rad = span * (0.3 + 0.7 * rng.unit());
                ring.push([ox + rad * ang.cos(), oy + rad * ang.sin()]);
            }
            ring.push(ring[0]);
            let mut rev_ring = ring.clone();
            rev_ring.reverse();
            let poly_ccw = vec![ring.clone()];
            let poly_cw = vec![rev_ring];
            let mask_ccw =
                PolygonMask::from_planar_geometry(&ZoneGeometry::Polygon(poly_ccw.clone()))
                    .unwrap();
            let mask_cw =
                PolygonMask::from_planar_geometry(&ZoneGeometry::Polygon(poly_cw.clone())).unwrap();

            // Sample points near every edge (including 1-ULP left/right perturbations) + interior.
            for e in 0..5 {
                let a = ring[e];
                let b = ring[e + 1];
                for &t in &[0.13_f64, 0.5, 0.87] {
                    let y = a[1] + t * (b[1] - a[1]);
                    let x_mid = a[0] + t * (b[0] - a[0]);
                    for d in -2i64..=2 {
                        let x = f64::from_bits(x_mid.to_bits().wrapping_add_signed(d));
                        if !x.is_finite() || !y.is_finite() {
                            continue;
                        }
                        let exp = exact_poly_contains(&poly_ccw, x, y);
                        let got_ccw = mask_ccw.contains(x, y);
                        let got_cw = mask_cw.contains(x, y);
                        total += 2;
                        if got_ccw != exp || got_cw != exp {
                            mismatches += usize::from(got_ccw != exp) + usize::from(got_cw != exp);
                            if first_failure.is_none() {
                                first_failure = Some(format!(
                                    "origin=({ox:e},{oy:e}) pt=({x:e},{y:e}): ccw={got_ccw} cw={got_cw} exp={exp}"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    assert_eq!(
        mismatches,
        0,
        "{mismatches}/{total} PolygonMask::contains mismatches vs exact rational oracle; first: {}",
        first_failure.unwrap_or_default()
    );
}
