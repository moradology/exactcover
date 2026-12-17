//! Minimal 2-D affine transform used to relate pixel and coordinate space.

/// 2-D affine transform mapping `(col, row)` to `(x, y)`:
///
/// ```text
/// x = a * col + b * row + c
/// y = d * col + e * row + f
/// ```
///
/// Pixel coordinates follow the GDAL corner convention: `(0.0, 0.0)` is the upper-left corner of
/// pixel `(0, 0)` and `(col + 0.5, row + 0.5)` is its centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2D {
    /// x scale (pixel width for north-up rasters).
    pub a: f64,
    /// x shear / row rotation.
    pub b: f64,
    /// x origin.
    pub c: f64,
    /// y shear / column rotation.
    pub d: f64,
    /// y scale (negative pixel height for north-up rasters).
    pub e: f64,
    /// y origin.
    pub f: f64,
}

impl From<pure_proj_core::Affine2D> for Affine2D {
    fn from(transform: pure_proj_core::Affine2D) -> Self {
        Self::from_gdal(transform.to_gdal())
    }
}

impl From<Affine2D> for pure_proj_core::Affine2D {
    fn from(transform: Affine2D) -> Self {
        Self::from_gdal(transform.to_gdal())
    }
}

impl Affine2D {
    /// Identity transform (`x = col`, `y = row`).
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    };

    /// Build from row-major matrix coefficients `[a, b, c, d, e, f]` where
    /// `x = a * col + b * row + c` and `y = d * col + e * row + f`.
    ///
    /// For GDAL's `[origin_x, pixel_w, row_rot, origin_y, col_rot, pixel_h]` order, use
    /// [`Self::from_gdal`] instead.
    #[inline]
    pub const fn from_matrix(m: [f64; 6]) -> Self {
        Self {
            a: m[0],
            b: m[1],
            c: m[2],
            d: m[3],
            e: m[4],
            f: m[5],
        }
    }

    /// Convert to row-major matrix coefficients `[a, b, c, d, e, f]`.
    #[inline]
    pub const fn to_matrix(&self) -> [f64; 6] {
        [self.a, self.b, self.c, self.d, self.e, self.f]
    }

    /// Build from a GDAL geotransform `[origin_x, pixel_w, row_rot, origin_y, col_rot, pixel_h]`.
    #[inline]
    pub const fn from_gdal(gt: [f64; 6]) -> Self {
        Self {
            a: gt[1],
            b: gt[2],
            c: gt[0],
            d: gt[4],
            e: gt[5],
            f: gt[3],
        }
    }

    /// Convert back to a GDAL geotransform `[origin_x, pixel_w, row_rot, origin_y, col_rot, pixel_h]`.
    #[inline]
    pub const fn to_gdal(&self) -> [f64; 6] {
        [self.c, self.a, self.b, self.f, self.d, self.e]
    }

    /// Build a north-up transform mapping `width × height` pixels onto `[min_x, min_y, max_x,
    /// max_y]`: pixel `(0, 0)`'s upper-left corner sits at `(min_x, max_y)`.
    ///
    /// Validated like [`Grid::from_bbox`](crate::Grid::from_bbox): fails with
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) when either dimension is zero, any
    /// bbox value or the resulting pixel size is non-finite, or the bbox does not have
    /// `min < max` on both axes.
    ///
    /// ```
    /// use exactcover::Affine2D;
    /// let t = Affine2D::from_bbox([0.0, 0.0, 10.0, 20.0], 5, 10).unwrap();
    /// assert_eq!(t.to_gdal(), [0.0, 2.0, 0.0, 20.0, 0.0, -2.0]);
    /// assert!(Affine2D::from_bbox([0.0, 0.0, 10.0, 20.0], 0, 10).is_err());
    /// ```
    pub fn from_bbox(bbox: [f64; 4], width: usize, height: usize) -> crate::Result<Self> {
        use crate::Error;
        if width == 0 || height == 0 {
            return Err(Error::invalid(format!(
                "grid dimensions must be non-zero (got {width}x{height})"
            )));
        }
        let dx = (bbox[2] - bbox[0]) / width as f64;
        let dy = (bbox[3] - bbox[1]) / height as f64;
        if !(bbox.iter().all(|v| v.is_finite()) && dx.is_finite() && dy.is_finite()) {
            return Err(Error::invalid(format!("grid bbox {bbox:?} is not finite")));
        }
        if dx <= 0.0 || dy <= 0.0 {
            return Err(Error::invalid(format!(
                "grid bbox {bbox:?} must have min < max on both axes"
            )));
        }
        Ok(Self {
            a: dx,
            b: 0.0,
            c: bbox[0],
            d: 0.0,
            e: -dy,
            f: bbox[3],
        })
    }

    /// Map pixel `(col, row)` to coordinate `(x, y)`.
    #[inline]
    pub fn forward(&self, col: f64, row: f64) -> (f64, f64) {
        (
            self.a * col + self.b * row + self.c,
            self.d * col + self.e * row + self.f,
        )
    }

    /// Invert the transform; `None` if it is singular or non-finite.
    pub fn invert(&self) -> Option<Self> {
        let all = [self.a, self.b, self.c, self.d, self.e, self.f];
        if !all.iter().all(|v| v.is_finite()) {
            return None;
        }
        if self.is_axis_aligned() {
            // Invert each axis directly: the determinant of a tiny but well-conditioned
            // diagonal transform underflows the absolute cutoff below.
            let (a, e) = (1.0 / self.a, 1.0 / self.e);
            let (c, f) = (-self.c * a, -self.f * e);
            return [a, c, e, f].iter().all(|v| v.is_finite()).then_some(Self {
                a,
                b: 0.0,
                c,
                d: 0.0,
                e,
                f,
            });
        }
        let r0_max = self.a.abs().max(self.b.abs());
        let r1_max = self.d.abs().max(self.e.abs());
        if r0_max == 0.0 || r1_max == 0.0 {
            return None;
        }
        // Normalize each row by an exact power of two so binary ratios are preserved without
        // rounding error, then evaluate the 2×2 determinant with Kahan's FMA formula so exact
        // singular matrices yield det == 0.0.
        let e0 = crate::coverage::f64_ilogb_pos(r0_max);
        let e1 = crate::coverage::f64_ilogb_pos(r1_max);
        let na = crate::coverage::ldexp_f64(self.a, -e0);
        let nb = crate::coverage::ldexp_f64(self.b, -e0);
        let nd = crate::coverage::ldexp_f64(self.d, -e1);
        let ne = crate::coverage::ldexp_f64(self.e, -e1);
        let w = nb * nd;
        let err = (-nb).mul_add(nd, w);
        let det = na.mul_add(ne, -w) + err;
        if !det.is_finite() || det == 0.0 {
            return None;
        }
        let inv = 1.0 / det;
        let a = crate::coverage::ldexp_f64(ne * inv, -e0);
        let b = crate::coverage::ldexp_f64(-nb * inv, -e1);
        let d = crate::coverage::ldexp_f64(-nd * inv, -e0);
        let e = crate::coverage::ldexp_f64(na * inv, -e1);
        let c = -(a * self.c + b * self.f);
        let f = -(d * self.c + e * self.f);
        [a, b, c, d, e, f]
            .iter()
            .all(|v| v.is_finite())
            .then_some(Self { a, b, c, d, e, f })
    }

    /// `true` when the transform has no rotation/shear (`b == 0 && d == 0`).
    #[inline]
    pub fn is_axis_aligned(&self) -> bool {
        self.b == 0.0 && self.d == 0.0
    }
}

impl Default for Affine2D {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_proj_core_round_trip_preserves_gdal_order() {
        let transform = Affine2D::from_matrix([2.0, 0.25, 100.0, -0.5, -3.0, 200.0]);
        let projected = pure_proj_core::Affine2D::from(transform);
        assert_eq!(projected.to_gdal(), [100.0, 2.0, 0.25, 200.0, -0.5, -3.0]);
        assert_eq!(Affine2D::from(projected), transform);
    }

    #[test]
    fn invert_round_trips() {
        let t = Affine2D::from_gdal([10.0, 0.5, 0.1, 20.0, 0.05, -0.5]);
        let inv = t.invert().unwrap();
        let (x, y) = t.forward(3.25, 7.5);
        let (c, r) = inv.forward(x, y);
        assert!((c - 3.25).abs() < 1e-9 && (r - 7.5).abs() < 1e-9);
    }

    #[test]
    fn singular_and_non_finite_do_not_invert() {
        assert!(
            Affine2D::from_matrix([1.0, 2.0, 0.0, 2.0, 4.0, 0.0])
                .invert()
                .is_none()
        );
        assert!(
            Affine2D::from_matrix([1e-16, 2e-16, 0.0, 2e-16, 4e-16, 0.0])
                .invert()
                .is_none()
        );
        assert!(
            Affine2D::from_matrix([f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0])
                .invert()
                .is_none()
        );
        let subnormal = f64::MIN_POSITIVE * 0.25;
        assert!(
            Affine2D::from_matrix([0.0, -subnormal, 0.0, subnormal, 0.0, 0.0])
                .invert()
                .is_none()
        );
    }

    #[test]
    fn invert_handles_small_and_large_scale_rotations() {
        for scale in [1e-16, 1e-200, 1e200] {
            let t = Affine2D::from_matrix([0.0, -scale, 0.0, scale, 0.0, 0.0]);
            let inv = t.invert().expect("well-conditioned rotation must invert");
            let (x, y) = t.forward(3.25, 7.5);
            let (c, r) = inv.forward(x, y);
            assert!(
                (c - 3.25).abs() < 1e-12 && (r - 7.5).abs() < 1e-12,
                "scale={scale}: got ({c}, {r})"
            );
        }
    }

    #[test]
    fn gdal_matrix_and_identity_conversions() {
        assert_eq!(Affine2D::default(), Affine2D::IDENTITY);
        assert_eq!(Affine2D::IDENTITY.forward(3.0, 4.0), (3.0, 4.0));
        let gt = [100.0, 2.0, 0.0, 50.0, 0.0, -2.0];
        let t = Affine2D::from_gdal(gt);
        assert_eq!(t.to_gdal(), gt);
        assert!(t.is_axis_aligned());
        assert_eq!(Affine2D::from_matrix(t.to_matrix()), t);
        let b = Affine2D::from_bbox([0.0, 0.0, 10.0, 20.0], 5, 10).unwrap();
        assert_eq!(b.forward(0.0, 0.0), (0.0, 20.0));
        assert_eq!(b.forward(5.0, 10.0), (10.0, 0.0));
    }
}
