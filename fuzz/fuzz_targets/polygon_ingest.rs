//! Fuzz polygon / mask ingestion with hostile coordinates and window sizes.
//!
//! Inputs: arbitrary GeoJSON text, arbitrary `ZoneGeometry` trees, and raw pixel-space rings with
//! NaN / ±Inf / huge / degenerate / self-intersecting coordinates.
//!
//! Invariants:
//! * no panic;
//! * bounded allocation: every grid and window handed to the crate is small, and hostile window
//!   dimensions must be rejected by the allocation guard before allocating;
//! * errors are typed: every `Err` is an `exactcover::Error` with a known `ErrorKind` and a
//!   non-empty message;
//! * successful polygon-only coverage planes have the window's length and values in `[0, 1]`.

#![no_main]

use arbitrary::Arbitrary;
use exactcover::{
    Affine2D, BurnGrid, BurnMode, BurnedLabels, Error, ErrorKind, GridDesc,
    MAX_COVERAGE_WINDOW_CELLS, PolygonMask, ZoneFeature, ZoneGeometry, project_mask_to_grid,
    rasterize_exact_coverage, try_rasterize_exact_coverage,
    try_rasterize_exact_coverage_with_limit,
};
use libfuzzer_sys::fuzz_target;

/// Largest grid side used for rasterizing successfully parsed masks.
const MAX_GRID: u32 = 48;
/// Cell cap for windows with fuzzer-chosen dimensions (keeps RSS bounded).
const FUZZ_MAX_CELLS: usize = 1 << 14;
/// Bound on GeoJSON text length.
const MAX_JSON_BYTES: usize = 1 << 16;

/// A coordinate biased toward edge cases.
#[derive(Debug, Clone, Copy, Arbitrary)]
enum Coord {
    /// Small values on a 1/16 grid (exercise degenerate / collinear / duplicate vertices).
    Grid(i8),
    /// Any `f64`, including NaN, ±Inf, subnormals and huge magnitudes.
    Raw(f64),
    /// Hand-picked hostile values.
    Special(u8),
}

impl Coord {
    fn get(self) -> f64 {
        match self {
            Self::Grid(v) => f64::from(v) / 16.0,
            Self::Raw(v) => v,
            Self::Special(k) => match k % 10 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => f64::MAX,
                4 => f64::MIN,
                5 => 1e300,
                6 => -1e-300,
                7 => 180.0,
                8 => -90.0,
                _ => 2f64.powi(53),
            },
        }
    }
}

type Pt = (Coord, Coord);

fn pt(p: &Pt) -> [f64; 2] {
    [p.0.get(), p.1.get()]
}

fn ring(r: &[Pt]) -> Vec<[f64; 2]> {
    r.iter().map(pt).collect()
}

#[derive(Debug, Arbitrary)]
enum FuzzGeom {
    Null,
    Point(Pt),
    MultiPoint(Vec<Pt>),
    LineString(Vec<Pt>),
    MultiLineString(Vec<Vec<Pt>>),
    Polygon(Vec<Vec<Pt>>),
    MultiPolygon(Vec<Vec<Vec<Pt>>>),
    GeometryCollection(Vec<FuzzGeom>),
}

impl FuzzGeom {
    fn to_zone(&self) -> ZoneGeometry {
        match self {
            Self::Null => ZoneGeometry::Null,
            Self::Point(p) => ZoneGeometry::Point(pt(p)),
            Self::MultiPoint(ps) => ZoneGeometry::MultiPoint(ring(ps)),
            Self::LineString(ps) => ZoneGeometry::LineString(ring(ps)),
            Self::MultiLineString(ls) => {
                ZoneGeometry::MultiLineString(ls.iter().map(|l| ring(l)).collect())
            }
            Self::Polygon(rs) => ZoneGeometry::Polygon(rs.iter().map(|r| ring(r)).collect()),
            Self::MultiPolygon(ps) => ZoneGeometry::MultiPolygon(
                ps.iter()
                    .map(|p| p.iter().map(|r| ring(r)).collect())
                    .collect(),
            ),
            Self::GeometryCollection(gs) => {
                ZoneGeometry::GeometryCollection(gs.iter().map(Self::to_zone).collect())
            }
        }
    }
}

#[derive(Debug, Arbitrary)]
struct Grid {
    width: u8,
    height: u8,
    /// GDAL geotransform terms, biased toward hostile values.
    gt: [Coord; 6],
    geographic: bool,
}

impl Grid {
    fn dims(&self) -> (u32, u32) {
        (
            u32::from(self.width) % (MAX_GRID + 1),
            u32::from(self.height) % (MAX_GRID + 1),
        )
    }

    fn affine(&self) -> Affine2D {
        Affine2D::from_gdal(self.gt.map(Coord::get))
    }
}

#[derive(Debug, Arbitrary)]
enum Input {
    GeoJson {
        text: String,
        grid: Grid,
    },
    Geometry {
        geom: FuzzGeom,
        grid: Grid,
    },
    RawRings {
        polygons: Vec<Vec<Vec<Pt>>>,
        lines: Vec<Vec<Pt>>,
        points: Vec<Pt>,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
    },
}

fn check_error(e: &Error) {
    match e.kind() {
        ErrorKind::InvalidInput | ErrorKind::LimitExceeded => {}
        other => panic!("unexpected error kind {other:?} for {e:?}"),
    }
    assert!(!e.to_string().is_empty());
}

fn check_polygon_plane(cov: &[f64], n: usize) {
    assert_eq!(cov.len(), n);
    for &v in cov {
        assert!((0.0..=1.0).contains(&v), "coverage {v} outside [0, 1]");
    }
}

fn exercise_mask(pm: &PolygonMask, grid: &Grid) {
    let (w, h) = grid.dims();
    let affine = grid.affine();
    let bbox = pm.bbox;

    let mask = pm.rasterize_all_touched(w as usize, h as usize, bbox, grid.geographic);
    assert_eq!(mask.len(), (w * h) as usize);

    let desc = GridDesc {
        width: w,
        height: h,
        pixel_to_crs: affine,
    };
    match project_mask_to_grid(pm, &desc, grid.geographic) {
        Ok(win) => {
            assert!(
                win.c1 <= w as usize && win.r1 <= h as usize,
                "window escapes grid"
            );
            if !win.is_empty() {
                let (ww, wh) = (win.c1 - win.c0, win.r1 - win.r0);
                match try_rasterize_exact_coverage(&win.polys_px, &[], &[], win.c0, win.r0, ww, wh)
                {
                    Ok(cov) => check_polygon_plane(&cov, ww * wh),
                    Err(e) => check_error(&e),
                }
            }
        }
        Err(e) => check_error(&e),
    }
}

fn exercise_burn(geom: ZoneGeometry, grid: &Grid) {
    let (w, h) = grid.dims();
    let burn_grid = BurnGrid {
        affine: grid.affine(),
        width: w,
        height: h,
        geographic: grid.geographic,
    };
    let mode = BurnMode::Constant {
        fill_value: 1,
        background: 0,
        all_touched: w % 2 == 0,
    };
    match exactcover::burn_zones_to_grid(&burn_grid, &[ZoneFeature::new(geom)], mode) {
        Ok(BurnedLabels::I32 { data, .. }) => assert_eq!(data.len(), (w * h) as usize),
        Ok(other) => panic!("constant burn returned {other:?}"),
        Err(e) => check_error(&e),
    }
}

fn to_px(r: &[Pt]) -> Vec<(f64, f64)> {
    r.iter().map(|p| (p.0.get(), p.1.get())).collect()
}

fn exercise_raw(
    polygons: &[Vec<Vec<Pt>>],
    lines: &[Vec<Pt>],
    points: &[Pt],
    (c0, r0, win_w, win_h): (usize, usize, usize, usize),
) {
    let polys: Vec<Vec<Vec<(f64, f64)>>> = polygons
        .iter()
        .map(|p| p.iter().map(|r| to_px(r)).collect())
        .collect();
    let lines: Vec<Vec<(f64, f64)>> = lines.iter().map(|l| to_px(l)).collect();
    let points = to_px(points);

    // Hostile, fuzzer-chosen dimensions under a small cap.
    match try_rasterize_exact_coverage_with_limit(
        &polys,
        &lines,
        &points,
        c0,
        r0,
        win_w,
        win_h,
        FUZZ_MAX_CELLS,
    ) {
        Ok(cov) => {
            assert!(win_w * win_h <= FUZZ_MAX_CELLS);
            assert_eq!(cov.len(), win_w * win_h);
            assert!(cov.iter().all(|v| !v.is_nan() && *v >= 0.0));
        }
        Err(e) => check_error(&e),
    }
    // Polygon-only plane must lie in [0, 1].
    if let Ok(cov) = try_rasterize_exact_coverage_with_limit(
        &polys,
        &[],
        &[],
        c0,
        r0,
        win_w,
        win_h,
        FUZZ_MAX_CELLS,
    ) {
        check_polygon_plane(&cov, win_w * win_h);
    }
    // The default guard must reject windows above the default cap without allocating.
    let oversized = win_w
        .checked_mul(win_h)
        .is_none_or(|n| n > MAX_COVERAGE_WINDOW_CELLS);
    if oversized {
        let err = try_rasterize_exact_coverage(&polys, &lines, &points, c0, r0, win_w, win_h)
            .expect_err("oversized window must be rejected");
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        assert!(rasterize_exact_coverage(&polys, &lines, &points, c0, r0, win_w, win_h).is_empty());
    }
}

fuzz_target!(|input: Input| {
    match input {
        Input::GeoJson { text, grid } => {
            if text.len() > MAX_JSON_BYTES {
                return;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
                return;
            };
            match PolygonMask::from_geojson(&val) {
                Ok((pm, _)) => exercise_mask(&pm, &grid),
                Err(e) => check_error(&e),
            }
        }
        Input::Geometry { geom, grid } => {
            let zone = geom.to_zone();
            match PolygonMask::from_zone_geometry(&zone) {
                Ok((pm, _)) => exercise_mask(&pm, &grid),
                Err(e) => check_error(&e),
            }
            exercise_burn(zone, &grid);
        }
        Input::RawRings {
            polygons,
            lines,
            points,
            c0,
            r0,
            win_w,
            win_h,
        } => exercise_raw(&polygons, &lines, &points, (c0, r0, win_w, win_h)),
    }
});
