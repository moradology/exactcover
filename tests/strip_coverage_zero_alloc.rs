//! Automated allocation-count proofs for zero-allocation strip coverage via
//! `ProjectedMask::coverage_into`.
//!
//! Kept in a single-test binary so `StatsAlloc`'s process-wide counters are never perturbed by
//! concurrent test-harness threads.

use std::alloc::System;
use std::f64::consts::TAU;

use exactcover::{CoverageScratch, Grid, GridKind, PolygonMask, Window, ZoneGeometry};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Build a concave star-like polygon with `n_verts` vertices centered at `(cx, cy)`.
fn star_ring(cx: f64, cy: f64, r_outer: f64, r_inner: f64, n_verts: usize) -> Vec<[f64; 2]> {
    (0..n_verts)
        .map(|i| {
            let theta = TAU * (i as f64) / (n_verts as f64);
            let r = if i % 2 == 0 {
                r_outer
            } else {
                r_inner + 0.15 * (r_outer - r_inner) * (5.0 * theta).sin()
            };
            [cx + r * theta.cos(), cy + r * theta.sin()]
        })
        .collect()
}

fn assert_strips_bit_identical_and_zero_alloc(
    label: &str,
    geom: &ZoneGeometry,
    grid: &Grid,
    scratch: &mut CoverageScratch,
    strips: &[Window],
    has_lines: bool,
) {
    let mask = PolygonMask::from_geometry(geom).unwrap();
    let projected = mask.project(grid);
    let full = projected.coverage().unwrap();
    let fw = full.window();

    // Warmup pass: initializes `ProjectedMask`'s lazy spatial edge index and ensures `scratch`
    // has sufficient capacity for every strip's working buffers.
    for &w in strips {
        let view = projected.coverage_into(w, scratch).unwrap();
        assert_eq!(view.window(), w);
    }

    // Measured pass: must perform ZERO heap allocations and match `full`!
    let reg = Region::new(GLOBAL);
    for &w in strips {
        let view = projected.coverage_into(w, scratch).unwrap();
        for dy in 0..w.height {
            let gy = w.row0 + dy;
            for dx in 0..w.width {
                let gx = w.col0 + dx;
                let got = view.get(dx, dy).unwrap();
                if gx >= fw.col0
                    && gx < fw.col0 + fw.width
                    && gy >= fw.row0
                    && gy < fw.row0 + fw.height
                {
                    let expected = full.at(gx - fw.col0, gy - fw.row0);
                    if w.col0 <= fw.col0 && !has_lines {
                        assert_eq!(
                            got.to_bits(),
                            expected.to_bits(),
                            "{label}: bit mismatch at ({gx}, {gy}) in window {w:?}: got {got}, expected {expected}",
                        );
                    } else {
                        // When `w.col0 > fw.col0` (left-of-window edges folded into `run_delta[0]`)
                        // or when lines are clipped to a narrower row range in `traverse_segment`,
                        // floating-point rounding can differ by a few ULPs (~1e-14).
                        assert!(
                            (got - expected).abs() <= 1e-12,
                            "{label}: mismatch at ({gx}, {gy}) in window {w:?}: got {got}, expected {expected}",
                        );
                    }
                } else {
                    // Outside the geometry's bounding window, coverage is 0 (up to floating-point
                    // scanline cancellation residue on rows to the right of a closed ring).
                    assert!(
                        got <= 1e-12,
                        "{label}: unexpected coverage outside fw at ({gx}, {gy}) in {w:?}: {got}",
                    );
                }
            }
        }
    }
    let change = reg.change();
    assert_eq!(
        change.allocations + change.reallocations,
        0,
        "{label}: expected 0 heap allocations during warm coverage_into strips, got {change:?}"
    );
    assert_eq!(
        change.bytes_allocated, 0,
        "{label}: expected 0 bytes allocated during warm coverage_into strips, got {change:?}"
    );
}

#[test]
fn strip_coverage_into_zero_alloc_proof() {
    let w = 256usize;
    let h = 256usize;
    let grid = Grid::from_bbox(
        [0.0, 0.0, w as f64, h as f64],
        w as u32,
        h as u32,
        GridKind::Planar,
    )
    .unwrap();

    // Aligned 16-row strips in out-of-order sequence + unaligned strips + right-shifted sub-strips
    // (where `c0` is to the right of polygon edges, testing `run_delta` at column 0).
    let mut strips: Vec<Window> = (0..h)
        .step_by(16)
        .map(|r| Window::new(0, r, w, 16))
        .collect();
    // Reverse order to prove random-access strip order works with 0 allocations.
    strips.reverse();
    // Add unaligned strips straddling 16-row bucket boundaries (exercises multi-bucket merge).
    strips.push(Window::new(0, 7, w, 16));
    strips.push(Window::new(0, 119, w, 16));
    // Add right-shifted tiles whose left column c0 is inside the polygon interior.
    strips.push(Window::new(128, 96, 128, 16));
    strips.push(Window::new(160, 120, 96, 16));

    let mut scratch = CoverageScratch::for_window(w, 16);

    // 1. Large concave high-vertex polygon (2,400 vertices -> exercises CSR y-buckets)
    let concave_big = ZoneGeometry::Polygon(vec![star_ring(128.3, 128.7, 110.5, 45.2, 2400)]);
    assert_strips_bit_identical_and_zero_alloc(
        "concave_2400v",
        &concave_big,
        &grid,
        &mut scratch,
        &strips,
        false,
    );

    // 2. Polygon with holes (outer + 2 holes)
    let with_holes = ZoneGeometry::Polygon(vec![
        star_ring(128.0, 128.0, 105.0, 80.0, 600),
        star_ring(100.0, 115.0, 28.0, 14.0, 200),
        star_ring(156.0, 142.0, 25.0, 12.0, 200),
    ]);
    assert_strips_bit_identical_and_zero_alloc(
        "polygon_with_holes",
        &with_holes,
        &grid,
        &mut scratch,
        &strips,
        false,
    );

    // 3. MultiPolygon (overlapping + disjoint parts, including small < 64v part)
    let multipoly = ZoneGeometry::MultiPolygon(vec![
        vec![star_ring(90.5, 90.5, 70.0, 35.0, 500)],
        vec![star_ring(165.2, 165.8, 70.0, 35.0, 500)],
        vec![vec![
            [10.25, 190.25],
            [45.75, 190.25],
            [45.75, 230.75],
            [10.25, 230.75],
        ]],
    ]);
    assert_strips_bit_identical_and_zero_alloc(
        "multipolygon",
        &multipoly,
        &grid,
        &mut scratch,
        &strips,
        false,
    );

    // 4. LineString / MultiLineString
    let lines = ZoneGeometry::MultiLineString(vec![
        (0..200)
            .map(|i| {
                [
                    10.0 + i as f64 * 1.1,
                    20.0 + (i as f64 * 0.15).sin() * 90.0 + 90.0,
                ]
            })
            .collect(),
        vec![[5.5, 5.5], [250.5, 250.5]],
    ]);
    assert_strips_bit_identical_and_zero_alloc("lines", &lines, &grid, &mut scratch, &strips, true);

    // 5. MultiPoint
    let points = ZoneGeometry::MultiPoint(
        (0..100)
            .map(|i| [5.25 + (i * 17 % 245) as f64, 3.75 + (i * 31 % 245) as f64])
            .collect(),
    );
    assert_strips_bit_identical_and_zero_alloc(
        "points",
        &points,
        &grid,
        &mut scratch,
        &strips,
        false,
    );

    // 6. Mixed GeometryCollection (polygon + line + point)
    let mixed = ZoneGeometry::GeometryCollection(vec![with_holes, lines, points]);
    assert_strips_bit_identical_and_zero_alloc("mixed", &mixed, &grid, &mut scratch, &strips, true);

    // 7. Polygon with non-finite projected vertices (via `project_with` dropping vertices)
    let poly_drop = ZoneGeometry::Polygon(vec![star_ring(128.0, 128.0, 100.0, 60.0, 400)]);
    let mask_drop = PolygonMask::from_geometry(&poly_drop).unwrap();
    let proj_drop =
        mask_drop.project_with(&grid, |x, y| if x > 220.0 { None } else { Some((x, y)) });
    let full_drop = proj_drop.coverage().unwrap();
    let fdw = full_drop.window();
    for &sw in &strips {
        let _ = proj_drop.coverage_into(sw, &mut scratch).unwrap();
    }
    let reg = Region::new(GLOBAL);
    for &sw in &strips {
        let view = proj_drop.coverage_into(sw, &mut scratch).unwrap();
        for dy in 0..sw.height {
            let gy = sw.row0 + dy;
            for dx in 0..sw.width {
                let gx = sw.col0 + dx;
                let got = view.at(dx, dy);
                if gx >= fdw.col0
                    && gx < fdw.col0 + fdw.width
                    && gy >= fdw.row0
                    && gy < fdw.row0 + fdw.height
                {
                    let expected = full_drop.at(gx - fdw.col0, gy - fdw.row0);
                    if sw.col0 <= fdw.col0 {
                        assert_eq!(got.to_bits(), expected.to_bits());
                    } else {
                        assert!((got - expected).abs() <= 1e-12);
                    }
                } else {
                    assert!(got <= 1e-12);
                }
            }
        }
    }
    let ch = reg.change();
    assert_eq!(ch.allocations + ch.reallocations, 0);
    assert_eq!(ch.bytes_allocated, 0);

    // 8. Planar `coverage_and_area_into`: zero allocations and zero extra clipping overhead.
    {
        let mask = PolygonMask::from_geometry(&concave_big).unwrap();
        let proj = mask.project(&grid);
        for &sw in &strips {
            let view = proj.coverage_and_area_into(sw, &mut scratch).unwrap();
            assert!(view.has_areas());
        }
        let reg = Region::new(GLOBAL);
        let mut area_sum = 0.0;
        for &sw in &strips {
            let view = proj.coverage_and_area_into(sw, &mut scratch).unwrap();
            area_sum += view.area_sum().unwrap();
        }
        let ch = reg.change();
        assert!(area_sum > 0.0);
        assert_eq!(
            ch.allocations + ch.reallocations,
            0,
            "planar coverage_and_area_into allocated: {ch:?}"
        );
        assert_eq!(ch.bytes_allocated, 0);
    }

    // 9. High-latitude WGS84 geographic `coverage_and_area_into` with concave polygon + holes +
    //    fractional boundary cells across out-of-order 16-row & unaligned strips: ZERO allocations!
    {
        let geo_grid = Grid::from_bbox(
            [0.0, 60.0, 32.0, 86.0],
            w as u32,
            h as u32,
            GridKind::Geographic,
        )
        .unwrap();
        let geo_poly = ZoneGeometry::Polygon(vec![
            star_ring(16.0, 73.0, 11.5, 7.2, 600),
            star_ring(13.2, 71.8, 3.1, 1.6, 180),
            star_ring(19.0, 74.5, 2.8, 1.4, 180),
        ]);
        let geo_mask = PolygonMask::from_geometry(&geo_poly).unwrap();
        let geo_proj = geo_mask.project(&geo_grid);

        // Warmup pass over all strips so `covered_areas`, `row_areas`, and `clip_scratch`
        // reach steady-state capacity.
        for &sw in &strips {
            let view = geo_proj.coverage_and_area_into(sw, &mut scratch).unwrap();
            assert!(view.has_areas());
        }

        let reg = Region::new(GLOBAL);
        let mut area_sum = 0.0;
        for &sw in &strips {
            let view = geo_proj.coverage_and_area_into(sw, &mut scratch).unwrap();
            for dy in 0..sw.height {
                for dx in 0..sw.width {
                    area_sum += view.area_at(dx, dy).unwrap();
                }
            }
        }
        let ch = reg.change();
        assert!(area_sum > 0.0);
        assert_eq!(
            ch.allocations + ch.reallocations,
            0,
            "geographic coverage_and_area_into allocated: {ch:?}"
        );
        assert_eq!(ch.bytes_allocated, 0);
    }
}
