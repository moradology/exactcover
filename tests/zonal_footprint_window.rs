//! Regression tests for #104: zonal reducers rasterize only the mask's clamped footprint window,
//! never the whole grid.

use exactcover::{
    BandData, Coverage, Grid, GridKind, PolygonMask, StatsOptions, Weighting, ZoneGeometry,
    zonal_band_stats, zonal_stats, zonal_stats_band,
};

/// Axis-aligned rectangle in pixel coordinates (row 0 at the top), as a planar zone for a grid of
/// height `h` whose bbox is `[0, 0, w, h]`.
fn rect(c0: f64, r0: f64, c1: f64, r1: f64, h: usize) -> Vec<Vec<[f64; 2]>> {
    let (y0, y1) = (h as f64 - r1, h as f64 - r0);
    vec![vec![[c0, y0], [c1, y0], [c1, y1], [c0, y1]]]
}

fn value(c: usize, r: usize) -> f32 {
    (c * 7 + r * 131 % 97) as f32 + 1.0
}

/// Brute-force full-grid reference: `(sum of w*v, sum of w)` over every cell of the grid.
fn reference(w: usize, h: usize, rects: &[[f64; 4]]) -> (f64, f64) {
    let (mut s, mut a) = (0.0, 0.0);
    for r in 0..h {
        for c in 0..w {
            let mut cov = 0.0;
            for &[c0, r0, c1, r1] in rects {
                let dx = (c1.min(c as f64 + 1.0) - c0.max(c as f64)).max(0.0);
                let dy = (r1.min(r as f64 + 1.0) - r0.max(r as f64)).max(0.0);
                cov += dx * dy;
            }
            s += cov * f64::from(value(c, r));
            a += cov;
        }
    }
    (s, a)
}

fn mask(rects: &[[f64; 4]], h: usize) -> PolygonMask {
    let polys = rects
        .iter()
        .map(|&[c0, r0, c1, r1]| rect(c0, r0, c1, r1, h))
        .collect::<Vec<_>>();
    let geom = if polys.len() == 1 {
        ZoneGeometry::Polygon(polys[0].clone())
    } else {
        ZoneGeometry::MultiPolygon(polys)
    };
    PolygonMask::from_geometry(&geom).unwrap()
}

#[test]
fn footprint_window_matches_full_grid_reference() {
    let (w, h) = (48, 40);
    let grid = Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap();
    let band: Vec<f32> = (0..h)
        .flat_map(|r| (0..w).map(move |c| value(c, r)))
        .collect();
    let opts = StatsOptions::default().with_weighting(Weighting::Coverage);
    let cases: Vec<(&str, Vec<[f64; 4]>)> = vec![
        ("interior", vec![[10.25, 12.5, 20.75, 25.0]]),
        ("edge-clip", vec![[40.5, 30.25, 60.0, 55.0]]),
        ("corner-clip", vec![[-5.0, -5.0, 3.5, 2.5]]),
        (
            "multi-polygon",
            vec![[2.0, 3.0, 6.5, 9.5], [30.0, 20.5, 41.0, 33.75]],
        ),
        (
            "multi-polygon-with-outside",
            vec![[2.0, 3.0, 6.5, 9.5], [100.0, 100.0, 110.0, 110.0]],
        ),
    ];
    for (name, rects) in cases {
        let stats = zonal_stats_band(&grid, &mask(&rects, h), &band, &opts, None).unwrap();
        let (s, a) = reference(w, h, &rects);
        assert!(
            (stats.sum - s).abs() <= 1e-9 * s.abs().max(1.0),
            "{name}: sum {} vs {s}",
            stats.sum
        );
        let mean = stats.mean.unwrap();
        assert!(
            (mean - s / a).abs() <= 1e-9 * (s / a).abs(),
            "{name}: mean {mean} vs {}",
            s / a
        );
        // The typed-band entry point agrees exactly with the generic one.
        let typed = zonal_band_stats(
            &grid,
            &mask(&rects, h),
            &[BandData::from(&band[..])],
            &opts,
            None,
        );
        assert_eq!(typed.unwrap()[0].sum, stats.sum, "{name}: typed sum");
        let multi = zonal_stats(&grid, &mask(&rects, h), &[&band, &band], &opts, None).unwrap();
        assert_eq!(multi[0].sum, stats.sum, "{name}: multi-band sum");
    }
}

#[test]
fn mask_outside_grid_yields_empty_stats() {
    let grid = Grid::from_bbox([0.0, 0.0, 8.0, 8.0], 8, 8, GridKind::Planar).unwrap();
    let band = vec![1.0_f32; 64];
    let m = mask(&[[20.0, 20.0, 30.0, 30.0]], 8);
    let stats = zonal_stats_band(&grid, &m, &band, &StatsOptions::default(), None).unwrap();
    assert_eq!(stats.count.as_f64(), 0.0);
    assert_eq!(stats.mean, None);
}

#[test]
fn small_polygon_on_huge_grid_succeeds() {
    let n = 10_000;
    assert!(n * n > Coverage::DEFAULT_MAX_CELLS);
    let grid = Grid::from_bbox(
        [0.0, 0.0, n as f64, n as f64],
        n as u32,
        n as u32,
        GridKind::Planar,
    )
    .unwrap();
    // Zero pages are lazily mapped, so the caller's band costs nothing until touched.
    let mut band = vec![0.0_f32; n * n];
    for r in 4000..4004 {
        for c in 6000..6004 {
            band[r * n + c] = 2.0;
        }
    }
    let m = mask(&[[6000.0, 4000.0, 6004.0, 4004.0]], n);
    let start = std::time::Instant::now();
    let stats = zonal_stats_band(&grid, &m, &band, &StatsOptions::default(), None).unwrap();
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
    assert_eq!(stats.count.as_f64(), 16.0);
    assert_eq!(stats.mean, Some(2.0));
}
