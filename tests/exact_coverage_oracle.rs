//! Empirical Oracle #6: Zonal exact-coverage cell-level weight-plane & weighted reducer oracle.
//!
//! Uses an independent 32x32 quarter-cell occupancy bitmap over an 8x8 raster to compute exact
//! coverage fractions in sixteenths (`k / 16.0`) for every cell, catching weight leakage between
//! adjacent cells that total-area checks miss.

use exactcover::{
    Affine2D, AreaWeights, CellAreas, Coverage, Grid, GridKind, Polygon, Ring, StatsOptions,
    Weighting, Window, ZonalWeights, weighted_stats,
};

fn rect_ring(x0: f64, y0: f64, x1: f64, y1: f64) -> Ring {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

fn point_in_ring(px: f64, py: f64, ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = ring[i];
        let [xj, yj] = ring[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_in_polygon(px: f64, py: f64, poly: &[Ring]) -> bool {
    let Some(ext) = poly.first() else {
        return false;
    };
    if !point_in_ring(px, py, ext) {
        return false;
    }
    for hole in &poly[1..] {
        if point_in_ring(px, py, hole) {
            return false;
        }
    }
    true
}

/// Independent 32x32 quarter-cell occupancy oracle: evaluates every sub-cell center
/// `(c + (sx + 0.5)/4, r + (sy + 0.5)/4)` to produce exact `k / 16.0` cell weights.
fn bitmap_coverage_16ths(
    polygons: &[Polygon],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; win_w * win_h];
    for dr in 0..win_h {
        let r = (r0 + dr) as f64;
        for dc in 0..win_w {
            let c = (c0 + dc) as f64;
            let mut hits = 0u32;
            for sy in 0..4u32 {
                let py = r + (f64::from(sy) + 0.5) * 0.25;
                for sx in 0..4u32 {
                    let px = c + (f64::from(sx) + 0.5) * 0.25;
                    if polygons.iter().any(|p| point_in_polygon(px, py, p)) {
                        hits += 1;
                    }
                }
            }
            out[dr * win_w + dc] = f64::from(hits) / 16.0;
        }
    }
    out
}

fn rasterize(polygons: &[Polygon], c0: usize, r0: usize, win_w: usize, win_h: usize) -> Coverage {
    Coverage::rasterize(polygons, &[], &[], Window::new(c0, r0, win_w, win_h)).unwrap()
}

fn assert_weight_plane_exact(
    label: &str,
    polygons: &[Polygon],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Vec<f64> {
    let got = rasterize(polygons, c0, r0, win_w, win_h).into_vec();
    let exp = bitmap_coverage_16ths(polygons, c0, r0, win_w, win_h);
    assert_eq!(got.len(), exp.len());
    for dr in 0..win_h {
        for dc in 0..win_w {
            let idx = dr * win_w + dc;
            let err = (got[idx] - exp[idx]).abs();
            assert!(
                err <= 1e-12,
                "{label}: cell ({},{}) weight mismatch: got={} expected={} (diff={err:e})",
                r0 + dr,
                c0 + dc,
                got[idx],
                exp[idx]
            );
        }
    }
    got
}

#[test]
fn zonal_exact_coverage_matches_32x32_bitmap_cell_by_cell() {
    // 1. Off-grid quarter-cell rectangle (both CW and CCW winding -> identical).
    let r_cw = vec![vec![rect_ring(1.25, 0.75, 5.75, 6.25)]];
    let mut r_ccw_ring = rect_ring(1.25, 0.75, 5.75, 6.25);
    r_ccw_ring.reverse();
    let r_ccw = vec![vec![r_ccw_ring]];
    let w_cw = assert_weight_plane_exact("rect_cw", &r_cw, 0, 0, 8, 8);
    let w_ccw = assert_weight_plane_exact("rect_ccw", &r_ccw, 0, 0, 8, 8);
    assert_eq!(w_cw, w_ccw, "winding order must not alter any cell weight");

    // 2. Concave L-shape with an off-grid interior hole.
    let l_outer = vec![
        [0.5, 0.5],
        [6.75, 0.5],
        [6.75, 3.25],
        [3.5, 3.25],
        [3.5, 7.25],
        [0.5, 7.25],
        [0.5, 0.5],
    ];
    let l_hole = rect_ring(1.25, 1.25, 2.75, 2.5);
    let l_with_hole = vec![vec![l_outer, l_hole]];
    assert_weight_plane_exact("concave_l_with_hole", &l_with_hole, 0, 0, 8, 8);

    // 3. Donut with a nested island inside the hole (2 polygons, disjoint).
    let donut = vec![
        rect_ring(0.75, 0.75, 7.25, 7.25),
        rect_ring(2.25, 2.25, 5.75, 5.75),
    ];
    let island = vec![rect_ring(3.25, 3.25, 4.75, 4.75)];
    let donut_island = vec![donut, island];
    assert_weight_plane_exact("donut_plus_island", &donut_island, 0, 0, 8, 8);

    // 4. Off-raster geometry clipped on all 4 sides + off-origin window (c0=2, r0=1, 5x6).
    let off_raster = vec![vec![rect_ring(-1.5, -0.75, 4.25, 9.25)]];
    assert_weight_plane_exact("off_raster_full", &off_raster, 0, 0, 8, 8);
    assert_weight_plane_exact("off_raster_subwindow", &off_raster, 2, 1, 5, 6);
}

#[test]
fn zonal_weighted_reducers_match_exact_bitmap_with_nodata_stripe_and_off_raster() {
    // 8x8 coordinate-coded raster: val(r, c) = 100*r + 10*c + 1, except row 3 is NaN (nodata).
    let mut pixels = vec![0.0_f64; 64];
    for r in 0..8usize {
        for c in 0..8usize {
            pixels[r * 8 + c] = if r == 3 {
                f64::NAN
            } else {
                (r * 100 + c * 10 + 1) as f64
            };
        }
    }

    // Polygon extending off-raster on the left (x in [-1.25..6.5]) and crossing the row-3 nodata stripe,
    // with a quarter-cell hole at [2.25..4.75] x [1.25..2.75].
    let polys = vec![vec![
        rect_ring(-1.25, 0.5, 6.5, 6.75),
        rect_ring(2.25, 1.25, 4.75, 2.75),
    ]];
    let cov = assert_weight_plane_exact("reducer_poly", &polys, 0, 0, 8, 8);

    let mut exp_count = 0.0_f64;
    let mut exp_sum = 0.0_f64;
    let mut exp_valid_px = 0u64;
    let mut exp_masked_px = 0u64;
    for i in 0..64usize {
        if cov[i] > 0.0 {
            if pixels[i].is_finite() {
                exp_count += cov[i];
                exp_sum += cov[i] * pixels[i];
                exp_valid_px += 1;
            } else {
                exp_masked_px += 1;
            }
        }
    }
    let exp_mean = exp_sum / exp_count;
    let exp_valid_pct = (exp_valid_px as f64 / (exp_valid_px + exp_masked_px) as f64) * 100.0;

    let opts = StatsOptions::default().with_weighting(Weighting::Coverage);
    // Unit (1 m²) cells on an 8x8 equal-area grid.
    let grid = Grid::new(
        Affine2D::from_gdal([0.0, 1.0, 0.0, 8.0, 0.0, -1.0]),
        8,
        8,
        GridKind::Planar,
    )
    .unwrap();
    let cells = CellAreas::equal_area(&grid, 1.0).unwrap();
    let stats = weighted_stats(
        &pixels,
        &Coverage::new(Window::new(0, 0, 8, 8), cov.clone()).unwrap(),
        ZonalWeights::Polygon {
            areas: AreaWeights::Cells(&cells),
            total_area_px: None,
        },
        &opts,
    )
    .unwrap();

    let got_count = stats.count.as_f64();
    let got_sum = stats.sum;
    let got_mean = stats.mean.unwrap();
    let got_valid_px = stats.valid_pixels.as_f64();
    let got_masked_px = stats.masked_pixels.as_f64();
    let got_valid_pct = stats.valid_percent;

    assert!(
        (got_count - exp_count).abs() < 1e-10,
        "count: got={got_count} exp={exp_count}"
    );
    assert!(
        (got_sum - exp_sum).abs() < 1e-9,
        "sum: got={got_sum} exp={exp_sum}"
    );
    assert!(
        (got_mean - exp_mean).abs() < 1e-10,
        "mean: got={got_mean} exp={exp_mean}"
    );
    assert_eq!(
        got_valid_px, exp_valid_px as f64,
        "valid_pixels must be exact without rounding"
    );
    assert_eq!(
        got_masked_px, exp_masked_px as f64,
        "masked_pixels must be exact without rounding"
    );
    assert!(
        (got_valid_pct - exp_valid_pct).abs() < 1e-6,
        "valid_percent: got={got_valid_pct} exp={exp_valid_pct}"
    );
    assert!(exp_valid_px > 20 && exp_masked_px >= 6);
}

#[test]
fn zonal_disjoint_vs_duplicate_quarter_cell_strips_contract() {
    // Disjoint quarter-cell strips inside cell (2,2): exact union is 0.25 + 0.25 = 0.5.
    let disjoint = vec![
        vec![rect_ring(2.0, 2.0, 2.25, 3.0)],
        vec![rect_ring(2.5, 2.0, 2.75, 3.0)],
    ];
    let w_disjoint = assert_weight_plane_exact("disjoint_strips", &disjoint, 0, 0, 8, 8);
    assert!((w_disjoint[2 * 8 + 2] - 0.5).abs() < 1e-12);

    // Duplicate overlapping 0.75-width strips inside cell (2,2):
    // True geometric union is 0.75; `Coverage::rasterize` documents capped per-part addition
    // so duplicate partial parts saturate at min(1.0, 0.75 + 0.75) = 1.0!
    let duplicate_sat = vec![
        vec![rect_ring(2.0, 2.0, 2.75, 3.0)],
        vec![rect_ring(2.0, 2.0, 2.75, 3.0)],
    ];
    let w_dup = rasterize(&duplicate_sat, 0, 0, 8, 8).into_vec();
    assert!(
        (w_dup[2 * 8 + 2] - 1.0).abs() < 1e-12,
        "clamped-addition multipart saturation pin: expected 1.0, got {}",
        w_dup[2 * 8 + 2]
    );

    // Non-quarter-grid analytic triangle [(0,0), (1,0), (0,0.2)] inside cell (0,0):
    // exact area = 0.5 * 1.0 * 0.2 = 0.1 (catches any 4x4 center-sampling approximation!).
    let tri = vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 0.2], [0.0, 0.0]]];
    let w_tri = rasterize(&[tri], 0, 0, 2, 2).into_vec();
    assert!(
        (w_tri[0] - 0.1).abs() < 1e-12,
        "analytic triangle area in cell (0,0) must be exact 0.1, got {}",
        w_tri[0]
    );
    assert_eq!(w_tri[1], 0.0);
    assert_eq!(w_tri[2], 0.0);
    assert_eq!(w_tri[3], 0.0);
}

#[test]
fn sample_coverage_matches_point_in_polygon_oracle_and_rejects_non_finite() {
    use sample_grid::{SampleCoverage, SampleGrid};

    // Compare `SampleCoverage` incremental counts against the independent `point_in_polygon`
    // reference at every sample center `(west + (c + 0.5) * dx, north - (r + 0.5) * dy)`.
    let (west, south, east, north) = (0.0_f64, 0.0_f64, 10.0_f64, 10.0_f64);
    let cols = 20usize;
    let rows = 20usize;
    let dx = (east - west) / cols as f64;
    let dy = (north - south) / rows as f64;
    let area = [vec![rect_ring(west, south, east, north)]];
    let grid = SampleGrid {
        cols: cols as u32,
        rows: rows as u32,
        mercator_rows: false,
    };

    // Footprints: (1) triangle, (2) box with hole, (3) NaN-tainted polygon (must gain 0),
    // (4) full cover.
    let tri: Polygon = vec![vec![[0.2, 0.3], [9.4, 1.1], [4.7, 8.9], [0.2, 0.3]]];
    let box_with_hole: Polygon = vec![rect_ring(1.0, 1.0, 9.0, 9.0), rect_ring(3.0, 3.0, 7.0, 7.0)];
    let nan_poly: Polygon = vec![vec![
        [0.0, 0.0],
        [10.0, f64::NAN],
        [10.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ]];
    let full: Polygon = vec![rect_ring(west, south, east, north)];

    let mut cov = SampleCoverage::new(&area, grid).unwrap();
    let mut ref_covered = vec![false; cols * rows];

    let steps: &[(&str, Vec<Polygon>, bool)] = &[
        ("triangle", vec![tri], true),
        ("box_with_hole", vec![box_with_hole], true),
        ("nan_poly", vec![nan_poly], false),
        ("full", vec![full], true),
    ];

    for (label, polys, is_valid) in steps {
        let mut expected_gain = 0usize;
        if *is_valid {
            for r in 0..rows {
                let py = north - (r as f64 + 0.5) * dy;
                for c in 0..cols {
                    let px = west + (c as f64 + 0.5) * dx;
                    let idx = r * cols + c;
                    if !ref_covered[idx] && polys.iter().any(|p| point_in_polygon(px, py, p)) {
                        ref_covered[idx] = true;
                        expected_gain += 1;
                    }
                }
            }
        }
        let got_gain = cov.add(polys);
        let expected_rem = ref_covered.iter().filter(|&&b| !b).count();
        assert_eq!(got_gain, expected_gain, "gain mismatch on {label}");
        assert_eq!(
            cov.remaining(),
            expected_rem,
            "remaining mismatch on {label}"
        );
    }
    assert!(cov.is_full());
}

#[path = "support/sample_grid.rs"]
mod sample_grid;
