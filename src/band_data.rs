//! Typed tile sample storage and sample-type descriptors consumed by [`crate::band_stats`] and
//! [`crate::reducers`].

use std::borrow::Cow;

use crate::error::{Error, Result};

/// Pixel sample type of a raster band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleType {
    /// Boolean (1 byte per sample).
    Bool,
    /// Unsigned 1-bit integer (unpacked to `u8`).
    Uint1,
    /// Unsigned 4-bit integer (unpacked to `u8`).
    Uint4,
    /// Unsigned 8-bit integer.
    Uint8,
    /// Signed 8-bit integer.
    Int8,
    /// Unsigned 12-bit integer (unpacked to `u16`).
    Uint12,
    /// Unsigned 16-bit integer.
    Uint16,
    /// Signed 16-bit integer.
    Int16,
    /// Unsigned 32-bit integer.
    Uint32,
    /// Signed 32-bit integer.
    Int32,
    /// Unsigned 64-bit integer.
    Uint64,
    /// Signed 64-bit integer.
    Int64,
    /// IEEE-754 half precision float.
    Float16,
    /// IEEE-754 single precision float.
    Float32,
    /// IEEE-754 double precision float.
    Float64,
    /// IEEE-754 single-precision complex `(re, im)`, reduced as `f32` magnitude.
    ComplexFloat32,
    /// IEEE-754 double-precision complex `(re, im)`, reduced as `f64` magnitude.
    ComplexFloat64,
}

impl SampleType {
    /// `true` when values cannot be represented exactly in `f32` (`Uint32`, `Int32`, `Uint64`,
    /// `Int64`, `Float64`, `ComplexFloat64`), so statistics must accumulate in `f64`.
    #[inline]
    pub const fn needs_f64(self) -> bool {
        matches!(
            self,
            Self::Uint32
                | Self::Int32
                | Self::Uint64
                | Self::Int64
                | Self::Float64
                | Self::ComplexFloat64
        )
    }
}

/// Complex magnitude `hypot(re, im)` of `f32` components computed directly in `f64`
/// without narrowing through `f32`, yielding `NaN` if either component is non-finite.
///
/// Intermediate `re^2 + im^2` can never overflow or underflow for any finite `f32` inputs
/// (even `f32::MAX` or smallest subnormals) while compiling to hardware `sqrt` without a
/// `libm` call.
#[inline(always)]
pub(crate) fn complex_mag_f32_as_f64(re: f32, im: f32) -> f64 {
    if !(re.is_finite() && im.is_finite()) {
        return f64::NAN;
    }
    let r = f64::from(re);
    let i = f64::from(im);
    (r * r + i * i).sqrt()
}

/// Complex magnitude `hypot(re, im)` in `f32`, yielding `NaN` if either component is non-finite.
#[inline(always)]
pub(crate) fn complex_mag_f32(re: f32, im: f32) -> f32 {
    complex_mag_f32_as_f64(re, im) as f32
}

/// Complex magnitude `hypot(re, im)` in `f64`, yielding `NaN` if either component is non-finite.
///
/// Never overflows or underflows prematurely on large or tiny finite components. Uses a branch-free
/// hardware `mul_add` + `sqrt` fast path inside the safe normal range `[2^-500, 2^500]` and falls
/// back to [`f64::hypot`] near the exponent extremes.
#[inline(always)]
pub(crate) fn complex_mag_f64(re: f64, im: f64) -> f64 {
    if !(re.is_finite() && im.is_finite()) {
        return f64::NAN;
    }
    let a = re.abs();
    let b = im.abs();
    let hi = a.max(b);
    let lo = a.min(b);
    if lo == 0.0 {
        return hi;
    }
    // Inside [2^-500, 2^500], `hi * hi + lo * lo` cannot overflow or underflow to subnormals.
    // Error-free TwoProd + TwoSum correction keeps accuracy within <= 0.5 ULP without calling libm.
    const LO_SAFE: f64 = 3.054_936_363_499_605e-151; // ~2^-500
    const HI_SAFE: f64 = 3.273_390_607_896_142e150; // ~2^500
    if (LO_SAFE..=HI_SAFE).contains(&hi) {
        let p1 = hi * hi;
        let e1 = hi.mul_add(hi, -p1);
        let p2 = lo * lo;
        let e2 = lo.mul_add(lo, -p2);
        let sum = p1 + p2;
        let corr = (p1 - sum) + p2 + (e1 + e2);
        return (sum + corr).sqrt();
    }
    re.hypot(im)
}

/// Borrowed-or-owned typed tile samples.
///
/// `nodata` samples, bytes cleared in `valid` (for 64-bit integers), and complex samples where
/// either `re` or `im` is non-finite read back as `NaN`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BandData<'a> {
    /// Single precision samples (`NaN` = nodata).
    F32(Cow<'a, [f32]>),
    /// Double precision samples (`NaN` = nodata).
    F64(Cow<'a, [f64]>),
    /// Unsigned 16-bit samples.
    U16 {
        /// Samples.
        data: Cow<'a, [u16]>,
        /// Optional nodata value.
        nodata: Option<u16>,
    },
    /// Unsigned 8-bit samples.
    U8 {
        /// Samples.
        data: Cow<'a, [u8]>,
        /// Optional nodata value.
        nodata: Option<u8>,
    },
    /// Signed 64-bit samples.
    I64 {
        /// Samples.
        data: Cow<'a, [i64]>,
        /// Optional nodata value.
        nodata: Option<i64>,
        /// Optional validity mask (`0` = masked).
        valid: Option<Cow<'a, [u8]>>,
    },
    /// Unsigned 64-bit samples.
    U64 {
        /// Samples.
        data: Cow<'a, [u64]>,
        /// Optional nodata value.
        nodata: Option<u64>,
        /// Optional validity mask (`0` = masked).
        valid: Option<Cow<'a, [u8]>>,
    },
    /// One channel of an interleaved 8-bit RGB buffer.
    RgbU8Channel {
        /// Interleaved `[R, G, B, ...]` samples.
        rgb: Cow<'a, [u8]>,
        /// Channel index (`0..3`).
        channel: u8,
        /// Optional nodata value.
        nodata: Option<u8>,
    },
    /// Planar single-precision complex samples `(re, im)`; reads back as magnitude `hypot(re, im)`
    /// (or `NaN` if either component is non-finite).
    ComplexF32Planar {
        /// Real components.
        re: Cow<'a, [f32]>,
        /// Imaginary components.
        im: Cow<'a, [f32]>,
    },
    /// Interleaved single-precision complex samples `[re0, im0, re1, im1, ...]`; reads back as
    /// magnitude `hypot(re, im)` (or `NaN` if either component is non-finite).
    ComplexF32Interleaved(Cow<'a, [f32]>),
    /// Planar double-precision complex samples `(re, im)`; reads back as magnitude `hypot(re, im)`
    /// (or `NaN` if either component is non-finite).
    ComplexF64Planar {
        /// Real components.
        re: Cow<'a, [f64]>,
        /// Imaginary components.
        im: Cow<'a, [f64]>,
    },
    /// Interleaved double-precision complex samples `[re0, im0, re1, im1, ...]`; reads back as
    /// magnitude `hypot(re, im)` (or `NaN` if either component is non-finite).
    ComplexF64Interleaved(Cow<'a, [f64]>),
}

impl<'a> BandData<'a> {
    /// Construct a planar single-precision complex band view.
    #[inline]
    pub fn complex_f32_planar(
        re: impl Into<Cow<'a, [f32]>>,
        im: impl Into<Cow<'a, [f32]>>,
    ) -> Self {
        Self::ComplexF32Planar {
            re: re.into(),
            im: im.into(),
        }
    }

    /// Construct an interleaved single-precision complex band view (`[re0, im0, ...]`).
    #[inline]
    pub fn complex_f32_interleaved(data: impl Into<Cow<'a, [f32]>>) -> Self {
        Self::ComplexF32Interleaved(data.into())
    }

    /// Construct a planar double-precision complex band view.
    #[inline]
    pub fn complex_f64_planar(
        re: impl Into<Cow<'a, [f64]>>,
        im: impl Into<Cow<'a, [f64]>>,
    ) -> Self {
        Self::ComplexF64Planar {
            re: re.into(),
            im: im.into(),
        }
    }

    /// Construct an interleaved double-precision complex band view (`[re0, im0, ...]`).
    #[inline]
    pub fn complex_f64_interleaved(data: impl Into<Cow<'a, [f64]>>) -> Self {
        Self::ComplexF64Interleaved(data.into())
    }
}

impl BandData<'_> {
    /// Number of pixels in the band.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
            Self::I64 { data, .. } => data.len(),
            Self::U64 { data, .. } => data.len(),
            Self::U16 { data, .. } => data.len(),
            Self::U8 { data, .. } => data.len(),
            Self::RgbU8Channel { rgb, .. } => rgb.len() / 3,
            Self::ComplexF32Planar { re, im } => re.len().min(im.len()),
            Self::ComplexF32Interleaved(s) => s.len() / 2,
            Self::ComplexF64Planar { re, im } => re.len().min(im.len()),
            Self::ComplexF64Interleaved(s) => s.len() / 2,
        }
    }

    /// `true` when the band holds no pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Validate that the band's internal layout is well-formed (matching planar lengths, exact
    /// interleaved stride, valid RGB channel) and matches `expected` pixels.
    pub(crate) fn validate_exact_len(&self, what: &'static str, expected: usize) -> Result<()> {
        match self {
            Self::F32(s) => check_len(what, expected, s.len()),
            Self::F64(s) => check_len(what, expected, s.len()),
            Self::U16 { data, .. } => check_len(what, expected, data.len()),
            Self::U8 { data, .. } => check_len(what, expected, data.len()),
            Self::I64 { data, valid, .. } => {
                check_len(what, expected, data.len())?;
                if let Some(v) = valid {
                    check_len("validity mask", expected, v.len())?;
                }
                Ok(())
            }
            Self::U64 { data, valid, .. } => {
                check_len(what, expected, data.len())?;
                if let Some(v) = valid {
                    check_len("validity mask", expected, v.len())?;
                }
                Ok(())
            }
            Self::RgbU8Channel { rgb, channel, .. } => {
                if usize::from(*channel) >= 3 {
                    return Err(Error::invalid(format!(
                        "RGB channel index {} out of range 0..3",
                        *channel
                    )));
                }
                let expected_bytes = expected
                    .checked_mul(3)
                    .ok_or_else(|| Error::invalid("RGB buffer length overflow"))?;
                check_len(what, expected_bytes, rgb.len())
            }
            Self::ComplexF32Planar { re, im } => {
                check_len("complex real plane", expected, re.len())?;
                check_len("complex imaginary plane", expected, im.len())
            }
            Self::ComplexF32Interleaved(s) => {
                let expected_elems = expected
                    .checked_mul(2)
                    .ok_or_else(|| Error::invalid("complex interleaved buffer length overflow"))?;
                check_len(what, expected_elems, s.len())
            }
            Self::ComplexF64Planar { re, im } => {
                check_len("complex real plane", expected, re.len())?;
                check_len("complex imaginary plane", expected, im.len())
            }
            Self::ComplexF64Interleaved(s) => {
                let expected_elems = expected
                    .checked_mul(2)
                    .ok_or_else(|| Error::invalid("complex interleaved buffer length overflow"))?;
                check_len(what, expected_elems, s.len())
            }
        }
    }

    /// Read pixel `idx` as `f32` (`nodata` normalised to `NaN`). Panics if out of bounds.
    #[inline(always)]
    pub fn get_f32(&self, idx: usize) -> f32 {
        match self {
            Self::F32(s) => s[idx],
            Self::F64(s) => s[idx] as f32,
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f32::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f32::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::U16 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    f32::from(v)
                }
            }
            Self::U8 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    f32::from(v)
                }
            }
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                let pos = idx.saturating_mul(3).saturating_add(usize::from(*channel));
                let v = rgb[pos];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    f32::from(v)
                }
            }
            Self::ComplexF32Planar { re, im } => complex_mag_f32(re[idx], im[idx]),
            Self::ComplexF32Interleaved(s) => {
                let base = idx.saturating_mul(2);
                complex_mag_f32(s[base], s[base + 1])
            }
            Self::ComplexF64Planar { re, im } => complex_mag_f64(re[idx], im[idx]) as f32,
            Self::ComplexF64Interleaved(s) => {
                let base = idx.saturating_mul(2);
                complex_mag_f64(s[base], s[base + 1]) as f32
            }
        }
    }

    /// Read pixel `idx` as exact `f64` (`nodata` normalised to `NaN`). Panics if out of bounds.
    #[inline(always)]
    pub fn get_f64(&self, idx: usize) -> f64 {
        match self {
            Self::F64(s) => s[idx],
            Self::F32(s) => f64::from(s[idx]),
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f64::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f64::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::U16 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    f64::from(v)
                }
            }
            Self::U8 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    f64::from(v)
                }
            }
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                let pos = idx.saturating_mul(3).saturating_add(usize::from(*channel));
                let v = rgb[pos];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    f64::from(v)
                }
            }
            Self::ComplexF32Planar { re, im } => complex_mag_f32_as_f64(re[idx], im[idx]),
            Self::ComplexF32Interleaved(s) => {
                let base = idx.saturating_mul(2);
                complex_mag_f32_as_f64(s[base], s[base + 1])
            }
            Self::ComplexF64Planar { re, im } => complex_mag_f64(re[idx], im[idx]),
            Self::ComplexF64Interleaved(s) => {
                let base = idx.saturating_mul(2);
                complex_mag_f64(s[base], s[base + 1])
            }
        }
    }
}

#[inline]
fn check_len(what: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::LengthMismatch {
            what,
            expected,
            actual,
        });
    }
    Ok(())
}

impl<'a> From<&'a [f32]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [f32]) -> Self {
        Self::F32(Cow::Borrowed(data))
    }
}

impl From<Vec<f32>> for BandData<'static> {
    #[inline]
    fn from(data: Vec<f32>) -> Self {
        Self::F32(Cow::Owned(data))
    }
}

impl<'a> From<&'a [f64]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [f64]) -> Self {
        Self::F64(Cow::Borrowed(data))
    }
}

impl From<Vec<f64>> for BandData<'static> {
    #[inline]
    fn from(data: Vec<f64>) -> Self {
        Self::F64(Cow::Owned(data))
    }
}

impl<'a> From<&'a [u8]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [u8]) -> Self {
        Self::U8 {
            data: Cow::Borrowed(data),
            nodata: None,
        }
    }
}

impl From<Vec<u8>> for BandData<'static> {
    #[inline]
    fn from(data: Vec<u8>) -> Self {
        Self::U8 {
            data: Cow::Owned(data),
            nodata: None,
        }
    }
}

impl<'a> From<&'a [u16]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [u16]) -> Self {
        Self::U16 {
            data: Cow::Borrowed(data),
            nodata: None,
        }
    }
}

impl From<Vec<u16>> for BandData<'static> {
    #[inline]
    fn from(data: Vec<u16>) -> Self {
        Self::U16 {
            data: Cow::Owned(data),
            nodata: None,
        }
    }
}

impl<'a> From<&'a Vec<f32>> for BandData<'a> {
    #[inline]
    fn from(data: &'a Vec<f32>) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [f32; N]) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a> From<&'a Vec<f64>> for BandData<'a> {
    #[inline]
    fn from(data: &'a Vec<f64>) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [f64; N]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [f64; N]) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a> From<&'a Vec<u8>> for BandData<'a> {
    #[inline]
    fn from(data: &'a Vec<u8>) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [u8; N]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [u8; N]) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a> From<&'a Vec<u16>> for BandData<'a> {
    #[inline]
    fn from(data: &'a Vec<u16>) -> Self {
        Self::from(data.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [u16; N]> for BandData<'a> {
    #[inline]
    fn from(data: &'a [u16; N]) -> Self {
        Self::from(data.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodata_reads_back_as_nan() {
        let b = BandData::U8 {
            data: vec![1, 255, 3].into(),
            nodata: Some(255),
        };
        assert_eq!(b.len(), 3);
        assert_eq!(b.get_f32(0), 1.0);
        assert!(b.get_f32(1).is_nan());
        assert!(b.get_f64(1).is_nan());
        let i = BandData::I64 {
            data: vec![5, 6].into(),
            nodata: None,
            valid: Some(vec![1, 0].into()),
        };
        assert_eq!(i.get_f64(0), 5.0);
        assert!(i.get_f64(1).is_nan());
    }

    #[test]
    fn needs_f64_matches_wide_types() {
        assert!(SampleType::Int64.needs_f64());
        assert!(SampleType::ComplexFloat64.needs_f64());
        assert!(!SampleType::Float32.needs_f64());
        assert!(!SampleType::ComplexFloat32.needs_f64());
    }

    #[test]
    fn complex_mag_non_finite_yields_nan() {
        let bad_f32 = [
            (f32::NAN, 0.0),
            (0.0, f32::NAN),
            (f32::NAN, f32::NAN),
            (f32::INFINITY, 0.0),
            (0.0, f32::INFINITY),
            (f32::NEG_INFINITY, 1.0),
            (1.0, f32::NEG_INFINITY),
            (f32::INFINITY, f32::NAN),
            (f32::NAN, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NAN),
            (f32::NAN, f32::NEG_INFINITY),
        ];
        for (re, im) in bad_f32 {
            assert!(
                complex_mag_f32(re, im).is_nan(),
                "expected NaN for f32 ({re}, {im})"
            );
        }

        let bad_f64 = [
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
            (f64::NAN, f64::NAN),
            (f64::INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (1.0, f64::NEG_INFINITY),
            (f64::INFINITY, f64::NAN),
            (f64::NAN, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NAN),
            (f64::NAN, f64::NEG_INFINITY),
        ];
        for (re, im) in bad_f64 {
            assert!(
                complex_mag_f64(re, im).is_nan(),
                "expected NaN for f64 ({re}, {im})"
            );
        }
    }

    #[test]
    fn complex_mag_no_premature_overflow_or_underflow() {
        // f32 extreme values that would overflow/underflow naive re*re + im*im in f32
        assert_eq!(complex_mag_f32(3.0, 4.0), 5.0);
        assert_eq!(complex_mag_f32(-0.0, -0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(complex_mag_f32(f32::MAX, 0.0), f32::MAX);
        assert_eq!(complex_mag_f32(0.0, -f32::MAX), f32::MAX);
        assert_eq!(
            complex_mag_f32(1e30_f32, 1e30_f32),
            1e30_f32.hypot(1e30_f32)
        );
        assert_eq!(
            complex_mag_f32(1e-30_f32, 1e-30_f32),
            1e-30_f32.hypot(1e-30_f32)
        );
        let tiny32 = f32::from_bits(1);
        assert_eq!(complex_mag_f32(tiny32, tiny32), tiny32.hypot(tiny32));
        assert!(complex_mag_f32(f32::MAX, f32::MAX).is_infinite());

        // f64 extreme values that would overflow/underflow naive re*re + im*im in f64
        assert_eq!(complex_mag_f64(3.0, 4.0), 5.0);
        assert_eq!(complex_mag_f64(-0.0, -0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(complex_mag_f64(f64::MAX, 0.0), f64::MAX);
        assert_eq!(complex_mag_f64(0.0, -f64::MAX), f64::MAX);
        assert_eq!(
            complex_mag_f64(1e200_f64, 1e200_f64),
            1e200_f64.hypot(1e200_f64)
        );
        assert_eq!(
            complex_mag_f64(1e-200_f64, 1e-200_f64),
            1e-200_f64.hypot(1e-200_f64)
        );
        let tiny64 = f64::from_bits(1);
        assert_eq!(complex_mag_f64(tiny64, tiny64), tiny64.hypot(tiny64));
        assert!(complex_mag_f64(f64::MAX, f64::MAX).is_infinite());
    }

    #[test]
    fn complex_mag_matches_std_hypot_across_dynamic_range() {
        // Deterministic LCG over diverse exponents
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };
        for _ in 0..10_000 {
            let exp32 = ((next() % 200) as i32) - 100;
            let scale32 = 2.0_f32.powi(exp32);
            let r32 = ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale32;
            let i32_v = ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale32;
            let got32 = complex_mag_f32(r32, i32_v);
            let ref32 = r32.hypot(i32_v);
            assert_eq!(
                got32.to_bits(),
                ref32.to_bits(),
                "f32 mismatch on ({r32}, {i32_v}): got={got32}, ref={ref32}"
            );

            let exp64 = ((next() % 1400) as i32) - 700;
            let scale64 = 2.0_f64.powi(exp64);
            let r64 = ((next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * scale64;
            let i64_v = ((next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * scale64;
            let got64 = complex_mag_f64(r64, i64_v);
            let ref64 = r64.hypot(i64_v);
            let ulp_diff = got64.to_bits().abs_diff(ref64.to_bits());
            assert!(
                ulp_diff <= 1,
                "f64 >1 ULP diff ({ulp_diff}) on ({r64}, {i64_v}): got={got64}, ref={ref64}"
            );
        }
    }

    #[test]
    fn complex_band_data_views_and_validation() {
        let re32 = [3.0_f32, f32::INFINITY, -5.0];
        let im32 = [4.0_f32, 0.0, 12.0];
        let inter32 = [3.0_f32, 4.0, f32::INFINITY, 0.0, -5.0, 12.0];
        let p32 = BandData::complex_f32_planar(&re32[..], &im32[..]);
        let i32_b = BandData::complex_f32_interleaved(&inter32[..]);
        assert_eq!(p32.len(), 3);
        assert_eq!(i32_b.len(), 3);
        assert_eq!(p32.get_f32(0), 5.0);
        assert_eq!(i32_b.get_f32(0), 5.0);
        assert!(p32.get_f32(1).is_nan());
        assert!(i32_b.get_f32(1).is_nan());
        assert_eq!(p32.get_f64(2), 13.0);
        assert_eq!(i32_b.get_f64(2), 13.0);

        // Odd interleaved length and mismatched planar lengths fail exact validation
        let odd = BandData::complex_f32_interleaved(&[1.0_f32, 2.0, 3.0][..]);
        assert!(odd.validate_exact_len("band", 1).is_err());
        let mismatched = BandData::complex_f64_planar(&[1.0_f64, 2.0][..], &[3.0_f64][..]);
        assert!(mismatched.validate_exact_len("band", 1).is_err());
    }

    #[test]
    fn from_slice_and_vec_conversions() {
        let f32s = [1.5_f32, 2.5];
        assert_eq!(BandData::from(f32s.as_slice()).get_f32(1), 2.5);
        assert_eq!(BandData::from(vec![3.5_f32]).get_f32(0), 3.5);
        let f64s = [4.25_f64];
        assert_eq!(BandData::from(f64s.as_slice()).get_f64(0), 4.25);
        assert_eq!(BandData::from(vec![5.25_f64]).get_f64(0), 5.25);
        let u8s = [7_u8, 8];
        assert_eq!(BandData::from(u8s.as_slice()).get_f32(1), 8.0);
        assert_eq!(BandData::from(vec![9_u8]).get_f32(0), 9.0);
        let u16s = [1000_u16];
        assert_eq!(BandData::from(u16s.as_slice()).get_f64(0), 1000.0);
        assert_eq!(BandData::from(vec![2000_u16]).get_f64(0), 2000.0);
    }

    #[test]
    fn get_f64_complex_f32_preserves_f64_range_and_precision() {
        let inter = BandData::complex_f32_interleaved(&[f32::MAX, f32::MAX, 1.0, 1.0][..]);
        let planar = BandData::complex_f32_planar(&[f32::MAX, 1.0][..], &[f32::MAX, 1.0][..]);
        let expected_max = f64::from(f32::MAX).hypot(f64::from(f32::MAX));
        for band in [&inter, &planar] {
            let max_mag = band.get_f64(0);
            assert!(
                max_mag.is_finite(),
                "expected finite f64 magnitude, got {max_mag}"
            );
            assert!(
                (max_mag - expected_max).abs() <= expected_max * 1e-15,
                "got {max_mag}, expected {expected_max}"
            );
            let unit_mag = band.get_f64(1);
            assert!(
                (unit_mag - std::f64::consts::SQRT_2).abs() <= 1e-15,
                "expected full f64 SQRT_2 precision, got {unit_mag}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_f64_complex_interleaved_panics_on_wrapping_index() {
        let band = BandData::complex_f32_interleaved(&[3.0_f32, 4.0][..]);
        let _ = band.get_f64(usize::MAX / 2 + 1);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_f32_complex_f64_interleaved_panics_on_wrapping_index() {
        let band = BandData::complex_f64_interleaved(&[3.0_f64, 4.0][..]);
        let _ = band.get_f32(usize::MAX / 2 + 1);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_f64_rgb_interleaved_panics_on_wrapping_index() {
        let band = BandData::RgbU8Channel {
            rgb: Cow::Borrowed(&[10u8, 20, 30]),
            channel: 1,
            nodata: None,
        };
        let _ = band.get_f64(usize::MAX / 3 + 1);
    }
}
