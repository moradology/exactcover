//! Typed tile sample storage and sample-type descriptors consumed by [`crate::band_stats`].

use std::borrow::Cow;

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
}

impl SampleType {
    /// `true` when values cannot be represented exactly in `f32` (`Uint32`, `Int32`, `Uint64`,
    /// `Int64`, `Float64`), so statistics must accumulate in `f64`.
    #[inline]
    pub const fn needs_f64(self) -> bool {
        matches!(
            self,
            Self::Uint32 | Self::Int32 | Self::Uint64 | Self::Int64 | Self::Float64
        )
    }
}

/// Borrowed-or-owned typed tile samples.
///
/// `nodata` samples and (for 64-bit integers) bytes cleared in `valid` read back as `NaN`.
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
        }
    }

    /// `true` when the band holds no pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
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
                let v = rgb[idx * 3 + usize::from(*channel)];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    f32::from(v)
                }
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
                let v = rgb[idx * 3 + usize::from(*channel)];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    f64::from(v)
                }
            }
        }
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
        assert!(!SampleType::Float32.needs_f64());
    }
}
