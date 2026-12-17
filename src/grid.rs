//! Validated raster grid ([`Grid`]) and pixel windows ([`Window`]).

use crate::affine::Affine2D;
use crate::error::{Error, Result};

/// How a [`Grid`]'s `x` axis relates to longitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GridKind {
    /// Any projected or local coordinate system. No longitude wrapping.
    Planar,
    /// Grid `x` is longitude and `y` latitude, in degrees. Geometry crossing the antimeridian is
    /// replicated at `±360°` so it lands on the grid's own longitude range.
    Geographic,
}

/// A raster grid: `width × height` pixels and the affine transform from pixel `(col, row)` to grid
/// coordinates `(x, y)`.
///
/// Construction checks that both dimensions are non-zero and that the transform is invertible,
/// so every projection onto the grid can rely on the inverse.
///
/// # Antimeridian rule
///
/// On a [`GridKind::Geographic`] grid, a ring or line is copied at `+360°` and `-360°` when the
/// shifted copy reaches the grid's longitude range widened by half a pixel on each side. The
/// half-pixel tolerance keeps pixel-centred global grids such as `[-180.125, 179.875]` from
/// dropping geometry that touches the seam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    affine: Affine2D,
    inverse: Affine2D,
    width: u32,
    height: u32,
    kind: GridKind,
}

impl Grid {
    /// Grid from a pixel-to-coordinate transform. Fails with [`Error::InvalidInput`] when a
    /// dimension is zero and [`Error::SingularTransform`] when `affine` has no finite inverse.
    pub fn new(affine: Affine2D, width: u32, height: u32, kind: GridKind) -> Result<Self> {
        check_dims(width, height)?;
        let inverse = affine.invert().ok_or(Error::SingularTransform)?;
        Ok(Self {
            affine,
            inverse,
            width,
            height,
            kind,
        })
    }

    /// North-up grid covering `bbox = [min_x, min_y, max_x, max_y]` with `width × height` pixels.
    /// Fails when a dimension is zero or the box is non-finite or empty.
    pub fn from_bbox(bbox: [f64; 4], width: u32, height: u32, kind: GridKind) -> Result<Self> {
        let affine = Affine2D::from_bbox(bbox, width as usize, height as usize)?;
        Self::new(affine, width, height, kind)
    }

    /// Pixel `(col, row)` to grid coordinate transform.
    #[inline]
    pub fn affine(&self) -> Affine2D {
        self.affine
    }

    /// Grid coordinate to pixel `(col, row)` transform.
    /// For individual points, prefer [`Self::world_to_pixel`] to avoid cancellation
    /// when the origin is large relative to a pixel.
    #[inline]
    pub fn inverse(&self) -> Affine2D {
        self.inverse
    }

    /// Map grid coordinates to fractional pixel coordinates, subtracting the
    /// origin before scaling so that small offsets retain their precision.
    #[inline]
    pub fn world_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        let t = self.affine;
        let (dx, dy) = (x - t.c, y - t.f);
        if t.is_axis_aligned() {
            return (dx / t.a, dy / t.e);
        }
        // Use only the linear part of the cached inverse. Affine2D::invert
        // already scales the rows to avoid determinant overflow and underflow.
        let m = self.inverse;
        (m.a * dx + m.b * dy, m.d * dx + m.e * dy)
    }

    /// Bounding box `[min_x, min_y, max_x, max_y]` of the grid in its coordinates: the exact
    /// min/max over the four transformed corners, so rotated or sheared affines are handled.
    ///
    /// ```
    /// use exactcover::{Grid, GridKind};
    /// let grid = Grid::from_bbox([0.0, 10.0, 4.0, 14.0], 8, 8, GridKind::Planar).unwrap();
    /// assert_eq!(grid.bbox(), [0.0, 10.0, 4.0, 14.0]);
    /// ```
    pub fn bbox(&self) -> [f64; 4] {
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for (c, r) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
            let (x, y) = self.affine.forward(c, r);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        b
    }

    /// Width in pixels (at least 1).
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels (at least 1).
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether `x` is longitude in degrees.
    #[inline]
    pub fn kind(&self) -> GridKind {
        self.kind
    }

    /// `true` for a [`GridKind::Geographic`] grid.
    #[inline]
    pub fn is_geographic(&self) -> bool {
        self.kind == GridKind::Geographic
    }

    /// The window covering the whole grid.
    #[inline]
    pub fn window(&self) -> Window {
        Window::new(0, 0, self.width as usize, self.height as usize)
    }

    /// Width and height as `usize`.
    #[inline]
    pub(crate) fn dims(&self) -> (usize, usize) {
        (self.width as usize, self.height as usize)
    }

    /// The grid's longitude range `(min, max)` over its four corners (geographic grids only).
    pub(crate) fn lon_span(&self) -> Option<(f64, f64)> {
        self.is_geographic().then(|| {
            let (w, h) = (f64::from(self.width), f64::from(self.height));
            [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
                .into_iter()
                .map(|(c, r)| self.affine.forward(c, r).0)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                    (lo.min(x), hi.max(x))
                })
        })
    }

    /// Half a pixel's longitude extent: the tolerance of the antimeridian rule.
    pub(crate) fn lon_span_eps(&self) -> f64 {
        0.5 * (self.affine.a.abs() + self.affine.b.abs())
    }

    /// Width of one 360° longitude turn in pixel columns, for a geographic grid whose columns map
    /// linearly to longitude (no rotation).
    pub(crate) fn lon_period_px(&self) -> Option<f64> {
        let t = &self.affine;
        (self.is_geographic() && t.b == 0.0 && t.d == 0.0 && t.a != 0.0).then(|| 360.0 / t.a.abs())
    }
}

fn check_dims(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::invalid(format!(
            "grid dimensions must be non-zero (got {width}x{height})"
        )));
    }
    Ok(())
}

/// A rectangular block of pixels `[col0, col0 + width) × [row0, row0 + height)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Window {
    /// First column.
    pub col0: usize,
    /// First row.
    pub row0: usize,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

impl Window {
    /// Window with the given origin and size.
    #[inline]
    pub const fn new(col0: usize, row0: usize, width: usize, height: usize) -> Self {
        Self {
            col0,
            row0,
            width,
            height,
        }
    }

    /// Whether the window holds no pixels.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Number of pixels, or `None` when `width * height` overflows `usize`.
    #[inline]
    pub const fn cells(&self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }

    /// One past the last column (saturating).
    #[inline]
    pub const fn col_end(&self) -> usize {
        self.col0.saturating_add(self.width)
    }

    /// One past the last row (saturating).
    #[inline]
    pub const fn row_end(&self) -> usize {
        self.row0.saturating_add(self.height)
    }
}

impl std::fmt::Display for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}..{}, {}..{}] ({}x{})",
            self.col0,
            self.col_end(),
            self.row0,
            self.row_end(),
            self.width,
            self.height
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_validates_dims_and_transform() {
        let t = Affine2D::from_gdal([0.0, 1.0, 0.0, 4.0, 0.0, -1.0]);
        assert!(Grid::new(t, 0, 4, GridKind::Planar).is_err());
        assert!(matches!(
            Grid::new(Affine2D::from_matrix([0.0; 6]), 4, 4, GridKind::Planar),
            Err(Error::SingularTransform)
        ));
        let g = Grid::new(t, 4, 4, GridKind::Planar).unwrap();
        assert_eq!(g.window(), Window::new(0, 0, 4, 4));
        assert_eq!(g.inverse().forward(2.0, 2.0), (2.0, 2.0));
        assert!(g.lon_span().is_none());
    }

    #[test]
    fn from_bbox_rejects_empty_and_non_finite_boxes() {
        assert!(Grid::from_bbox([0.0, 0.0, 0.0, 1.0], 2, 2, GridKind::Planar).is_err());
        assert!(Grid::from_bbox([0.0, 0.0, f64::NAN, 1.0], 2, 2, GridKind::Planar).is_err());
        let g =
            Grid::from_bbox([-180.0, -90.0, 180.0, 90.0], 360, 180, GridKind::Geographic).unwrap();
        assert_eq!(g.lon_span(), Some((-180.0, 180.0)));
        assert_eq!(g.lon_period_px(), Some(360.0));
        assert_eq!(g.lon_span_eps(), 0.5);
    }

    #[test]
    fn window_helpers() {
        let w = Window::new(2, 3, 4, 0);
        assert!(w.is_empty());
        assert_eq!(w.cells(), Some(0));
        assert_eq!(w.col_end(), 6);
        assert_eq!(w.to_string(), "[2..6, 3..3] (4x0)");
        assert_eq!(Window::new(0, 0, usize::MAX, 2).cells(), None);
    }
}

#[cfg(test)]
mod grid_constructor_consistency_tests {
    use super::*;

    #[test]
    fn new_accepts_the_affine_of_a_tiny_bbox_grid() {
        let g = Grid::from_bbox([0.0, 0.0, 1e-16, 1e-16], 1, 1, GridKind::Planar).unwrap();
        let again = Grid::new(g.affine(), 1, 1, GridKind::Planar).unwrap();
        assert_eq!(again.affine(), g.affine());
    }

    #[test]
    fn new_accepts_well_conditioned_small_scale_rotated_grid() {
        let rotated = Affine2D::from_matrix([0.0, -1e-16, 0.0, 1e-16, 0.0, 0.0]);
        let g = Grid::new(rotated, 4, 4, GridKind::Planar).unwrap();
        assert_eq!(g.affine(), rotated);
        let (x, y) = g.affine().forward(1.5, 2.5);
        let (c, r) = g.inverse().forward(x, y);
        assert!((c - 1.5).abs() < 1e-12 && (r - 2.5).abs() < 1e-12);
    }

    #[test]
    fn new_still_rejects_zero_scale() {
        let zero = Affine2D {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 0.0,
        };
        assert!(matches!(
            Grid::new(zero, 1, 1, GridKind::Planar),
            Err(Error::SingularTransform)
        ));
    }
}
