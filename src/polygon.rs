//! Zone masks ([`PolygonMask`]): validated, flattened polygons, lines and points in either
//! planar grid coordinates or WGS84 `(lon, lat)` degrees, parsed from [`ZoneGeometry`] or GeoJSON.

use crate::error::{Error, Result};
#[cfg(feature = "geojson")]
use crate::geojson::{GeoJsonError, GeoJsonKind, GeoJsonLimits, GeoJsonVisitor, walk_geojson};
use crate::zone::ZoneGeometry;

#[cfg(feature = "geojson")]
impl From<GeoJsonError> for Error {
    fn from(e: GeoJsonError) -> Self {
        match e {
            GeoJsonError::Invalid(msg) => Self::InvalidInput(msg),
            GeoJsonError::LimitExceeded { what, limit } => Self::GeometryTooComplex { what, limit },
        }
    }
}

/// A source-to-WGS84 coordinate mapping: `(x, y) -> Some((lon, lat))`, `None` if unmappable.
type ToLonLat<'a> = Option<&'a dyn Fn(f64, f64) -> Option<(f64, f64)>>;

/// A linear ring or polyline: a sequence of `[x, y]` vertices (rings are implicitly closed).
pub type Ring = Vec<[f64; 2]>;

/// A polygon: `[outer_ring, hole1, hole2, ...]`.
pub type Polygon = Vec<Ring>;

/// Maximum total vertices permitted across a single parsed geometry.
pub(crate) const MAX_POLYGON_VERTICES: usize = 65_536;
/// Maximum total rings or polylines permitted across a single parsed geometry.
pub(crate) const MAX_POLYGON_RINGS: usize = 4_096;
/// Maximum nesting depth permitted for `GeometryCollection` containers.
pub(crate) const MAX_GEOM_COLLECTION_DEPTH: usize = 8;
/// Maximum flattened leaf geometries permitted in a single parsed geometry.
pub(crate) const MAX_LEAF_GEOMETRIES: usize = 64;

/// Dominant geometry dimension of a zone, which selects its zonal weighting scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeomKind {
    /// Areal zone: pixels weighted by fractional coverage and ground area.
    Polygon,
    /// Linear zone: pixels weighted by clipped line length.
    Line,
    /// Point zone: each containing pixel weighted by point count.
    Point,
}

/// A zone geometry flattened into polygons, polylines and points, with WGS84 `(lon, lat)` degree
/// coordinates (or coordinates already in a target grid's system when used that way).
///
/// Every constructor validates finiteness, ring/line minimum lengths and the complexity caps
/// ([`Self::MAX_VERTICES`], [`Self::MAX_RINGS`], [`Self::MAX_COMPONENTS`],
/// [`Self::MAX_COLLECTION_DEPTH`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PolygonMask {
    polygons: Vec<Polygon>,
    lines: Vec<Ring>,
    points: Vec<[f64; 2]>,
    bbox: Option<[f64; 4]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoordBounds {
    /// Any finite `(x, y)` coordinates (planar / projected / local grid).
    Planar,
    /// WGS84 `(lon, lat)` degrees (`|lon| <= 360`, `|lat| <= 90`).
    LonLat,
}

struct MaskBuilder<'a> {
    transform: ToLonLat<'a>,
    bounds: CoordBounds,
    label: &'static str,
    crs_hint: &'static str,
    total_vertices: usize,
    total_rings: usize,
    polygons: Vec<Polygon>,
    lines: Vec<Ring>,
    points: Vec<[f64; 2]>,
}

impl<'a> MaskBuilder<'a> {
    fn new(
        transform: ToLonLat<'a>,
        bounds: CoordBounds,
        label: &'static str,
        crs_hint: &'static str,
    ) -> Self {
        Self {
            transform,
            bounds,
            label,
            crs_hint,
            total_vertices: 0,
            total_rings: 0,
            polygons: Vec::new(),
            lines: Vec::new(),
            points: Vec::new(),
        }
    }

    fn charge_vertices(&mut self, n: usize) -> Result<()> {
        self.total_vertices = self.total_vertices.saturating_add(n);
        if self.total_vertices > MAX_POLYGON_VERTICES {
            return Err(Error::GeometryTooComplex {
                what: "geometry vertex count",
                limit: MAX_POLYGON_VERTICES,
            });
        }
        Ok(())
    }

    fn map_xy(&mut self, x: f64, y: f64) -> Result<[f64; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::invalid(format!(
                "{} coordinates must be finite",
                self.label
            )));
        }
        if let Some(f) = self.transform {
            let (lo, la) = f(x, y).unwrap_or((f64::NAN, f64::NAN));
            if !lo.is_finite() || !la.is_finite() {
                return Err(Error::invalid(format!(
                    "reprojected {} coordinates are non-finite",
                    self.label
                )));
            }
            Ok([lo, la])
        } else {
            if self.bounds == CoordBounds::LonLat && (x.abs() > 360.0 || y.abs() > 90.0) {
                return Err(Error::invalid(format!(
                    "{} coordinate [{x}, {y}] is outside WGS84 lon/lat bounds ([-360, 360] x [-90, 90]); {}",
                    self.label, self.crs_hint
                )));
            }
            Ok([x, y])
        }
    }

    fn begin_seq(&mut self, len: usize, min_len: usize) -> Result<Ring> {
        if len < min_len {
            return Err(Error::invalid(format!(
                "{} geometry ring/line must have at least {min_len} vertices",
                self.label
            )));
        }
        self.total_rings += 1;
        if self.total_rings > MAX_POLYGON_RINGS {
            return Err(Error::GeometryTooComplex {
                what: "geometry ring/line count",
                limit: MAX_POLYGON_RINGS,
            });
        }
        self.charge_vertices(len)?;
        Ok(Vec::with_capacity(len))
    }

    fn begin_polygon(&mut self, num_rings: usize) {
        // A polygon without rings carries no geometry: keep it out of the mask so it cannot
        // change `kind()` or accumulate unaccounted entries.
        if num_rings == 0 {
            return;
        }
        let cap = num_rings.min(MAX_POLYGON_RINGS.saturating_sub(self.total_rings));
        self.polygons.push(Vec::with_capacity(cap));
    }

    fn begin_ring(&mut self, len: usize) -> Result<()> {
        let ring = self.begin_seq(len, 3)?;
        if let Some(poly) = self.polygons.last_mut() {
            poly.push(ring);
        }
        Ok(())
    }

    fn begin_line(&mut self, len: usize) -> Result<()> {
        let line = self.begin_seq(len, 2)?;
        self.lines.push(line);
        Ok(())
    }

    fn push_point(&mut self, x: f64, y: f64) -> Result<()> {
        let pt = self.map_xy(x, y)?;
        self.points.push(pt);
        Ok(())
    }

    fn push_line_xy(&mut self, x: f64, y: f64) -> Result<()> {
        let pt = self.map_xy(x, y)?;
        if let Some(line) = self.lines.last_mut() {
            line.push(pt);
        }
        Ok(())
    }

    fn push_ring_xy(&mut self, x: f64, y: f64) -> Result<()> {
        let pt = self.map_xy(x, y)?;
        if let Some(ring) = self.polygons.last_mut().and_then(|p| p.last_mut()) {
            ring.push(pt);
        }
        Ok(())
    }

    fn push_line_slice(&mut self, pts: &[[f64; 2]]) -> Result<()> {
        self.begin_line(pts.len())?;
        for &[x, y] in pts {
            self.push_line_xy(x, y)?;
        }
        Ok(())
    }

    fn push_polygon_slices(&mut self, rings: &[Vec<[f64; 2]>]) -> Result<()> {
        self.begin_polygon(rings.len());
        for r in rings {
            self.begin_ring(r.len())?;
            for &[x, y] in r {
                self.push_ring_xy(x, y)?;
            }
        }
        Ok(())
    }

    fn push_points_slice(&mut self, pts: &[[f64; 2]]) -> Result<()> {
        self.charge_vertices(pts.len())?;
        for &[x, y] in pts {
            self.push_point(x, y)?;
        }
        Ok(())
    }

    fn finish(self) -> Result<PolygonMask> {
        PolygonMask::finalize_parts(self.polygons, self.lines, self.points)
    }
}

#[cfg(feature = "geojson")]
enum MaskTarget {
    Point,
    Line,
    Ring,
}

#[cfg(feature = "geojson")]
struct MaskGeoJsonVisitor<'a> {
    builder: MaskBuilder<'a>,
    target: MaskTarget,
}

#[cfg(feature = "geojson")]
impl GeoJsonVisitor for MaskGeoJsonVisitor<'_> {
    type Error = Error;

    fn begin_geometry(&mut self, kind: GeoJsonKind, count: usize) -> Result<()> {
        match kind {
            GeoJsonKind::Point => {
                self.builder.charge_vertices(1)?;
                self.target = MaskTarget::Point;
            }
            GeoJsonKind::MultiPoint => {
                self.builder.charge_vertices(count)?;
                self.target = MaskTarget::Point;
            }
            GeoJsonKind::LineString => {
                self.builder.begin_line(count)?;
                self.target = MaskTarget::Line;
            }
            GeoJsonKind::Polygon => {
                self.builder.begin_polygon(count);
                self.target = MaskTarget::Ring;
            }
            GeoJsonKind::MultiLineString
            | GeoJsonKind::MultiPolygon
            | GeoJsonKind::GeometryCollection => {}
        }
        Ok(())
    }

    fn begin_ring(&mut self, len: usize) -> Result<()> {
        self.builder.begin_ring(len)?;
        self.target = MaskTarget::Ring;
        Ok(())
    }

    fn on_xy(&mut self, [x, y]: [f64; 2]) -> Result<()> {
        match self.target {
            MaskTarget::Point => self.builder.push_point(x, y),
            MaskTarget::Line => self.builder.push_line_xy(x, y),
            MaskTarget::Ring => self.builder.push_ring_xy(x, y),
        }
    }
}

impl PolygonMask {
    /// Cap on total vertices across one geometry.
    pub const MAX_VERTICES: usize = MAX_POLYGON_VERTICES;
    /// Cap on total rings and polylines across one geometry.
    pub const MAX_RINGS: usize = MAX_POLYGON_RINGS;
    /// Cap on flattened leaf geometries (and GeoJSON `FeatureCollection` features).
    pub const MAX_COMPONENTS: usize = MAX_LEAF_GEOMETRIES;
    /// Cap on `GeometryCollection` nesting depth.
    pub const MAX_COLLECTION_DEPTH: usize = MAX_GEOM_COLLECTION_DEPTH;

    /// Exact zonal statistics of one `band` (row-major, covering all of `grid`) inside this mask
    /// with default [`StatsOptions`](crate::StatsOptions) and no CRS mapping. Shorthand for
    /// [`zonal_band_stats`](crate::zonal_band_stats).
    ///
    /// ```
    /// use exactcover::{Grid, GridKind, PolygonMask, ZoneGeometry};
    /// let grid = Grid::from_bbox([0.0, 0.0, 4.0, 4.0], 4, 4, GridKind::Planar).unwrap();
    /// let sq = ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]]);
    /// let mask = PolygonMask::from_geometry(&sq).unwrap();
    /// let band: Vec<f32> = (0..16).map(|i| i as f32).collect();
    /// let stats = mask.zonal_stats(&grid, &band).unwrap();
    /// assert_eq!(stats.count, 4.0);
    /// ```
    pub fn zonal_stats<'a>(
        &self,
        grid: &crate::Grid,
        band: impl Into<crate::BandData<'a>>,
    ) -> Result<crate::BandStats> {
        let mut r = crate::zonal_band_stats(
            grid,
            self,
            &[band.into()],
            &crate::StatsOptions::default(),
            None,
        )?;
        Ok(r.remove(0))
    }

    /// Empty mask (e.g. RFC 7946 §3.2 Feature with `"geometry": null`). Statistics over it are
    /// the zero-count statistics of a zone outside the raster.
    #[inline]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Whether the mask holds no polygons, lines or points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty() && self.lines.is_empty() && self.points.is_empty()
    }

    /// `[min_x, min_y, max_x, max_y]` over polygon exteriors, lines and points; `None` for an
    /// empty mask.
    #[inline]
    pub fn bbox(&self) -> Option<[f64; 4]> {
        self.bbox
    }

    /// Highest-dimension geometry kind present: polygons, else lines, else points; `None` for an
    /// empty mask.
    #[inline]
    pub fn kind(&self) -> Option<GeomKind> {
        if !self.polygons.is_empty() {
            Some(GeomKind::Polygon)
        } else if !self.lines.is_empty() {
            Some(GeomKind::Line)
        } else if !self.points.is_empty() {
            Some(GeomKind::Point)
        } else {
            None
        }
    }

    /// Polygons, each `[outer_ring, hole1, ...]`.
    #[inline]
    pub fn polygons(&self) -> &[Polygon] {
        &self.polygons
    }

    /// Polylines.
    #[inline]
    pub fn lines(&self) -> &[Ring] {
        &self.lines
    }

    /// Points.
    #[inline]
    pub fn points(&self) -> &[[f64; 2]] {
        &self.points
    }

    #[cfg(feature = "geojson")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geojson")))]
    /// Parse a GeoJSON `Geometry`, `Feature`, or `FeatureCollection` with finite coordinates in
    /// any coordinate system (planar, projected, or geographic).
    ///
    /// To enforce RFC 7946 WGS84 `(lon, lat)` degree bounds (`|lon| <= 360`, `|lat| <= 90`), use
    /// [`Self::from_lonlat_geojson`].
    pub fn from_geojson(val: &serde_json::Value) -> Result<Self> {
        Self::from_geojson_impl(val, None, CoordBounds::Planar)
    }

    #[cfg(feature = "geojson")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geojson")))]
    /// Parse a GeoJSON `Geometry`, `Feature`, or `FeatureCollection` whose coordinates are WGS84
    /// `(lon, lat)` degrees (`|lon| <= 360`, `|lat| <= 90`).
    pub fn from_lonlat_geojson(val: &serde_json::Value) -> Result<Self> {
        Self::from_geojson_impl(val, None, CoordBounds::LonLat)
    }

    #[cfg(feature = "geojson")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geojson")))]
    /// Like [`Self::from_geojson`], transforming each `(x, y)` through `to_target`. Returning
    /// `None` (or non-finite coordinates) fails ingestion with [`Error::InvalidInput`].
    pub fn from_geojson_with(
        val: &serde_json::Value,
        to_target: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Result<Self> {
        Self::from_geojson_impl(val, Some(&to_target), CoordBounds::Planar)
    }

    #[cfg(feature = "geojson")]
    fn from_geojson_impl(
        val: &serde_json::Value,
        transform: ToLonLat<'_>,
        bounds: CoordBounds,
    ) -> Result<Self> {
        let mut geometries: Vec<&serde_json::Value> = Vec::new();
        match val.get("type").and_then(|v| v.as_str()) {
            Some("FeatureCollection") => {
                let feats = val
                    .get("features")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| Error::invalid("GeoJSON FeatureCollection missing features"))?;
                if feats.is_empty() {
                    return Err(Error::invalid("GeoJSON FeatureCollection has no features"));
                }
                if feats.len() > MAX_LEAF_GEOMETRIES {
                    return Err(Error::GeometryTooComplex {
                        what: "GeoJSON FeatureCollection feature count",
                        limit: MAX_LEAF_GEOMETRIES,
                    });
                }
                for f in feats {
                    let g = f
                        .get("geometry")
                        .ok_or_else(|| Error::invalid("GeoJSON Feature missing geometry"))?;
                    geometries.push(g);
                }
            }
            Some("Feature") => {
                let g = val
                    .get("geometry")
                    .ok_or_else(|| Error::invalid("GeoJSON Feature missing geometry"))?;
                geometries.push(g);
            }
            _ => {
                geometries.push(val);
            }
        }

        let mut visitor = MaskGeoJsonVisitor {
            builder: MaskBuilder::new(
                transform,
                bounds,
                "GeoJSON",
                "for planar coordinates use `from_geojson`, or use `from_geojson_with` to reproject",
            ),
            target: MaskTarget::Point,
        };
        let limits = GeoJsonLimits {
            max_node_depth: MAX_GEOM_COLLECTION_DEPTH,
            max_collection_levels: Some(MAX_GEOM_COLLECTION_DEPTH),
            max_leaves: Some(MAX_LEAF_GEOMETRIES),
        };
        walk_geojson(geometries.into_iter(), limits, &mut visitor)?;
        visitor.builder.finish()
    }

    fn finalize_parts(
        polygons: Vec<Polygon>,
        lines: Vec<Ring>,
        points: Vec<[f64; 2]>,
    ) -> Result<Self> {
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let exteriors = polygons.iter().filter_map(|p| p.first()).flatten();
        for &[x, y] in exteriors.chain(lines.iter().flatten()).chain(&points) {
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        let has_only_polygons = lines.is_empty() && points.is_empty();
        if !b.iter().all(|v| v.is_finite()) || (has_only_polygons && (b[0] >= b[2] || b[1] >= b[3]))
        {
            return Err(Error::invalid("empty or degenerate geometry"));
        }
        Ok(Self {
            polygons,
            lines,
            points,
            bbox: Some(b),
        })
    }

    /// Build a mask directly from owned `polygons`, `lines`, and `points` without cloning.
    ///
    /// Validates finiteness, ring/line minimum lengths, complexity caps ([`Self::MAX_VERTICES`],
    /// [`Self::MAX_RINGS`]), and non-degeneracy. Empty polygons (zero rings) are dropped; if all
    /// collections are empty, returns [`Self::empty`].
    pub fn from_parts(
        mut polygons: Vec<Polygon>,
        lines: Vec<Ring>,
        points: Vec<[f64; 2]>,
    ) -> Result<Self> {
        polygons.retain(|p| !p.is_empty());
        if polygons.is_empty() && lines.is_empty() && points.is_empty() {
            return Ok(Self::empty());
        }
        let mut total_rings = 0usize;
        let mut total_vertices = 0usize;
        let mut check_seq = |pts: &[[f64; 2]], min_len: usize| -> Result<()> {
            if pts.len() < min_len {
                return Err(Error::invalid(format!(
                    "zone geometry ring/line must have at least {min_len} vertices"
                )));
            }
            total_rings += 1;
            if total_rings > MAX_POLYGON_RINGS {
                return Err(Error::GeometryTooComplex {
                    what: "geometry ring/line count",
                    limit: MAX_POLYGON_RINGS,
                });
            }
            total_vertices = total_vertices.saturating_add(pts.len());
            if total_vertices > MAX_POLYGON_VERTICES {
                return Err(Error::GeometryTooComplex {
                    what: "geometry vertex count",
                    limit: MAX_POLYGON_VERTICES,
                });
            }
            for &[x, y] in pts {
                if !x.is_finite() || !y.is_finite() {
                    return Err(Error::invalid("zone coordinates must be finite"));
                }
            }
            Ok(())
        };
        for poly in &polygons {
            for ring in poly {
                check_seq(ring, 3)?;
            }
        }
        for line in &lines {
            check_seq(line, 2)?;
        }
        total_vertices = total_vertices.saturating_add(points.len());
        if total_vertices > MAX_POLYGON_VERTICES {
            return Err(Error::GeometryTooComplex {
                what: "geometry vertex count",
                limit: MAX_POLYGON_VERTICES,
            });
        }
        for &[x, y] in &points {
            if !x.is_finite() || !y.is_finite() {
                return Err(Error::invalid("zone coordinates must be finite"));
            }
        }
        Self::finalize_parts(polygons, lines, points)
    }

    /// Build a mask directly from owned `polygons` without cloning (shorthand for
    /// [`Self::from_parts`]`(polygons, Vec::new(), Vec::new())`).
    pub fn from_polygons(polygons: Vec<Polygon>) -> Result<Self> {
        Self::from_parts(polygons, Vec::new(), Vec::new())
    }

    /// Build a mask from a [`ZoneGeometry`] with finite coordinates in any coordinate system
    /// (planar, projected, or geographic). [`ZoneGeometry::Null`] (or an empty collection) gives
    /// [`Self::empty`].
    ///
    /// To enforce WGS84 `(lon, lat)` degree bounds (`|lon| <= 360`, `|lat| <= 90`), use
    /// [`Self::from_lonlat_geometry`].
    pub fn from_geometry(geom: &ZoneGeometry) -> Result<Self> {
        Self::from_geometry_impl(geom, None, CoordBounds::Planar)
    }

    /// Build a mask from a [`ZoneGeometry`] in WGS84 `(lon, lat)` degrees (`|lon| <= 360`,
    /// `|lat| <= 90`). [`ZoneGeometry::Null`] (or an empty collection) gives [`Self::empty`].
    pub fn from_lonlat_geometry(geom: &ZoneGeometry) -> Result<Self> {
        Self::from_geometry_impl(geom, None, CoordBounds::LonLat)
    }

    /// Like [`Self::from_geometry`] with a coordinate transform applied to every vertex. Returning
    /// `None` (or non-finite coordinates) fails ingestion with [`Error::InvalidInput`].
    pub fn from_geometry_with(
        geom: &ZoneGeometry,
        to_target: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Result<Self> {
        Self::from_geometry_impl(geom, Some(&to_target), CoordBounds::Planar)
    }

    fn from_geometry_impl(
        geom: &ZoneGeometry,
        transform: ToLonLat<'_>,
        bounds: CoordBounds,
    ) -> Result<Self> {
        let flat = flatten_geometry(geom)?;
        if flat.is_empty() {
            return Ok(Self::empty());
        }
        let mut builder = MaskBuilder::new(
            transform,
            bounds,
            "zone",
            "for planar coordinates use `from_geometry`, or use `from_geometry_with` to reproject",
        );
        for g in flat {
            match g {
                ZoneGeometry::Polygon(rings) => builder.push_polygon_slices(rings)?,
                ZoneGeometry::MultiPolygon(polys) => {
                    for p in polys {
                        builder.push_polygon_slices(p)?;
                    }
                }
                ZoneGeometry::LineString(pts) => builder.push_line_slice(pts)?,
                ZoneGeometry::MultiLineString(ls) => {
                    for l in ls {
                        builder.push_line_slice(l)?;
                    }
                }
                ZoneGeometry::Point([x, y]) => {
                    builder.charge_vertices(1)?;
                    builder.push_point(*x, *y)?;
                }
                ZoneGeometry::MultiPoint(pts) => builder.push_points_slice(pts)?,
                ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
            }
        }
        builder.finish()
    }

    /// Tight bounding box of this mask's vertices after mapping each `(lon, lat)` through
    /// `to_grid` (avoids the area expansion of transforming an axis-aligned WGS84 envelope).
    /// Returns `None` when no vertices map to finite coordinates (or when a polygon-only mask
    /// collapses to zero area).
    pub fn bbox_in_grid(
        &self,
        to_grid: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Option<[f64; 4]> {
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let exteriors = self.polygons.iter().filter_map(|p| p.first()).flatten();
        for &[lo, la] in exteriors
            .chain(self.lines.iter().flatten())
            .chain(&self.points)
        {
            if let Some((x, y)) = to_grid(lo, la)
                && x.is_finite()
                && y.is_finite()
            {
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
        let has_only_polygons = self.lines.is_empty() && self.points.is_empty();
        (b.iter().all(|v| v.is_finite()) && (!has_only_polygons || (b[0] < b[2] && b[1] < b[3])))
            .then_some(b)
    }

    fn ring_contains(ring: &[[f64; 2]], x: f64, y: f64) -> bool {
        let mut inside = false;
        let n = ring.len();
        if n < 3 {
            return false;
        }
        let mut j = n - 1;
        for i in 0..n {
            if edge_crosses_right(ring[i], ring[j], x, y) {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    /// Total number of vertices across all rings, lines, and points.
    pub fn vertex_count(&self) -> usize {
        let poly_v: usize = self.polygons.iter().flatten().map(Vec::len).sum();
        let line_v: usize = self.lines.iter().map(Vec::len).sum();
        poly_v + line_v + self.points.len()
    }

    /// Guard against `O(pixels * vertices)` point-in-polygon work: fails with
    /// [`Error::GeometryTooComplex`] when `pixels * vertex_count()` exceeds 256 million.
    pub fn check_work_budget(&self, pixels: usize) -> Result<()> {
        const MAX_POLYGON_WORK: usize = 256_000_000;
        if pixels.saturating_mul(self.vertex_count()) > MAX_POLYGON_WORK {
            return Err(Error::GeometryTooComplex {
                what: "point-in-polygon work (vertices x pixels)",
                limit: MAX_POLYGON_WORK,
            });
        }
        Ok(())
    }

    /// Whether `(lon, lat)` lies inside any polygon (inside its outer ring and outside its holes).
    #[inline]
    pub fn contains(&self, lon: f64, lat: f64) -> bool {
        if !lon.is_finite() || !lat.is_finite() {
            return false;
        }
        let Some(b) = self.bbox else {
            return false;
        };
        if lon < b[0] || lon > b[2] || lat < b[1] || lat > b[3] {
            return false;
        }
        self.polygons.iter().any(|poly| {
            poly.first()
                .is_some_and(|outer| Self::ring_contains(outer, lon, lat))
                && !poly[1..].iter().any(|h| Self::ring_contains(h, lon, lat))
        })
    }
}

/// Knuth's error-free `TwoSum` for `a - b`: returns `(s, e)` with `s + e == a - b` exactly.
#[inline(always)]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let bb = s - a;
    let e = (a - (s - bb)) - (b + bb);
    (s, e)
}

/// Error-free `TwoProd`: returns `(p, e)` with `p + e == a * b` exactly.
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Exact power-of-two scaling pair `(s1, s2)` such that `|v * s1 * s2| ∈ [0.5, 4.0)` for any
/// finite non-zero `v`, lifting subnormals before exponent extraction without rounding.
#[inline(always)]
fn pow2_scale(v: f64) -> (f64, f64) {
    const SUBNORMAL_LIFT: f64 = 18_014_398_509_481_984.0; // 2^54
    let (s1, norm) = if v.abs() < f64::MIN_POSITIVE {
        (SUBNORMAL_LIFT, v * SUBNORMAL_LIFT)
    } else {
        (1.0, v)
    };
    let exp = ((norm.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let shift = (-exp).clamp(-1022, 1022);
    let s2 = f64::from_bits(((shift + 1023) as u64) << 52);
    (s1, s2)
}

/// Exact sign (`< 0.0`) of `(a.0 + a.1) * (b.0 + b.1) - (c.0 + c.1) * (d.0 + d.1)` via a Shewchuk
/// non-overlapping expansion (at most 16 terms, stack-only, zero heap allocation).
#[cold]
fn exact_cross_lt_zero(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let mut exp = [0.0_f64; 16];
    let mut len = 0usize;
    let mut grow = |mut q: f64| {
        if q == 0.0 {
            return;
        }
        let mut out = 0usize;
        for i in 0..len {
            let e = exp[i];
            let s = q + e;
            let bv = s - q;
            let err = (q - (s - bv)) + (e - bv);
            if err != 0.0 {
                exp[out] = err;
                out += 1;
            }
            q = s;
        }
        if q != 0.0 {
            exp[out] = q;
            out += 1;
        }
        len = out;
    };
    for (u, v) in [
        (a.0, b.0),
        (a.0, b.1),
        (a.1, b.0),
        (a.1, b.1),
        (-c.0, d.0),
        (-c.0, d.1),
        (-c.1, d.0),
        (-c.1, d.1),
    ] {
        if u != 0.0 && v != 0.0 {
            let (p, e) = two_prod(u, v);
            grow(e);
            grow(p);
        }
    }
    len > 0 && exp[len - 1] < 0.0
}

/// Exact, orientation-invariant, overflow- and underflow-free ray-crossing predicate: returns
/// `true` iff the horizontal ray from `(x, y)` to `(+inf, y)` crosses the half-open edge `(a, b)`
/// strictly to the right of `x`.
#[inline]
fn edge_crosses_right(a: [f64; 2], b: [f64; 2], mut x: f64, mut y: f64) -> bool {
    if (a[1] > y) == (b[1] > y) {
        return false;
    }
    // Canonicalize endpoints so `y0 <= y < y1`, guaranteeing exact CCW/CW symmetry.
    let (mut x0, mut y0, mut x1, mut y1) = if a[1] <= y {
        (a[0], a[1], b[0], b[1])
    } else {
        (b[0], b[1], a[0], a[1])
    };
    let x_lo = x0.min(x1);
    let x_hi = x0.max(x1);
    if x < x_lo {
        return true;
    }
    if x >= x_hi {
        return false;
    }
    // Now `x_lo <= x < x_hi` and `y0 <= y < y1` with `x0 != x1`.
    // Halve an axis by an exact power of two if its span overflows `f64::MAX`.
    if !(x_hi - x_lo).is_finite() {
        x *= 0.5;
        x0 *= 0.5;
        x1 *= 0.5;
    }
    if !(y1 - y0).is_finite() {
        y *= 0.5;
        y0 *= 0.5;
        y1 *= 0.5;
    }
    let (ax, ax_e) = two_diff(x, x0);
    let (cx, cx_e) = two_diff(x1, x0);
    let (dy, dy_e) = two_diff(y, y0);
    let (by, by_e) = two_diff(y1, y0);

    let (sx1, sx2) = pow2_scale(cx);
    let (sy1, sy2) = pow2_scale(by);
    let mut a0 = ax * sx1 * sx2;
    let mut a1 = ax_e * sx1 * sx2;
    let c0 = cx * sx1 * sx2;
    let c1 = cx_e * sx1 * sx2;
    let mut d0 = dy * sy1 * sy2;
    let mut d1 = dy_e * sy1 * sy2;
    let b0 = by * sy1 * sy2;
    let b1 = by_e * sy1 * sy2;

    // Lift `(a, d)` together if both are tiny so neither product underflows to subnormals.
    const LIFT_THRESH: f64 = 3.872_591_914_849_318e-121; // 2^-400
    const LIFT_SCALE: f64 = 1.340_780_792_994_259_7e154; // 2^512
    if a0.abs().max(d0.abs()) < LIFT_THRESH && (a0 != 0.0 || d0 != 0.0) {
        a0 *= LIFT_SCALE;
        a1 *= LIFT_SCALE;
        d0 *= LIFT_SCALE;
        d1 *= LIFT_SCALE;
    }

    let lhs = a0 * b0;
    let rhs = c0 * d0;
    let diff = lhs - rhs;
    if diff.abs() > 16.0 * f64::EPSILON * (lhs.abs() + rhs.abs() + 1.0) {
        return diff < 0.0;
    }
    exact_cross_lt_zero((a0, a1), (b0, b1), (c0, c1), (d0, d1))
}

impl TryFrom<&ZoneGeometry> for PolygonMask {
    type Error = Error;

    fn try_from(geom: &ZoneGeometry) -> Result<Self> {
        Self::from_geometry(geom)
    }
}

impl TryFrom<ZoneGeometry> for PolygonMask {
    type Error = Error;

    fn try_from(geom: ZoneGeometry) -> Result<Self> {
        Self::from_geometry(&geom)
    }
}

#[cfg(feature = "geojson")]
#[cfg_attr(docsrs, doc(cfg(feature = "geojson")))]
impl TryFrom<&serde_json::Value> for PolygonMask {
    type Error = Error;

    fn try_from(val: &serde_json::Value) -> Result<Self> {
        Self::from_geojson(val)
    }
}

/// Flatten `GeometryCollection`s iteratively, bounding nesting depth and leaf count. `Null`
/// members are dropped.
pub(crate) fn flatten_geometry(geom: &ZoneGeometry) -> Result<Vec<&ZoneGeometry>> {
    let mut flat = Vec::new();
    let mut stack = vec![(geom, 0usize)];
    let too_many = || Error::GeometryTooComplex {
        what: "geometry component count",
        limit: MAX_LEAF_GEOMETRIES,
    };
    while let Some((g, depth)) = stack.pop() {
        match g {
            ZoneGeometry::Null => {}
            ZoneGeometry::GeometryCollection(children) => {
                if depth >= MAX_GEOM_COLLECTION_DEPTH {
                    return Err(Error::GeometryTooComplex {
                        what: "GeometryCollection nesting depth",
                        limit: MAX_GEOM_COLLECTION_DEPTH,
                    });
                }
                if children
                    .len()
                    .saturating_add(stack.len())
                    .saturating_add(flat.len())
                    > MAX_LEAF_GEOMETRIES
                {
                    return Err(too_many());
                }
                for c in children.iter().rev() {
                    stack.push((c, depth + 1));
                }
            }
            other => {
                flat.push(other);
                if flat.len() > MAX_LEAF_GEOMETRIES {
                    return Err(too_many());
                }
            }
        }
    }
    Ok(flat)
}

#[cfg(test)]
mod tests;
