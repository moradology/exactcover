//! Fuzz metamorphic invariants of the exact coverage plane.
//!
//! Each input builds a simple (star-shaped) polygon, optionally with a hole, on a 1/1024 pixel
//! lattice and checks:
//! * all values are finite and in `[0, 1]`;
//! * ring-reversal invariance;
//! * integer-cell translation invariance (geometry and window shifted together);
//! * whole-window result == stitched subwindow results;
//! * sum of coverage == polygon area (the window contains the polygon);
//! * serial == threaded scanline results;
//! * hostile window dimensions are rejected by the allocation guard.

#![no_main]

use arbitrary::Arbitrary;
use exactcover::{
    ErrorKind, MAX_COVERAGE_WINDOW_CELLS, try_rasterize_exact_coverage,
    try_rasterize_exact_coverage_with_limit,
};
use libfuzzer_sys::fuzz_target;

type Ring = Vec<(f64, f64)>;
type Polys = Vec<Vec<Ring>>;

/// Absolute per-cell tolerance for metamorphic comparisons.
const TOL: f64 = 1e-9;
/// Side of the window that takes the multi-threaded scanline path.
const THREADED_SIDE: usize = 256;

#[derive(Debug, Arbitrary)]
struct Case {
    /// Extra vertex angles (in 1/256 turns) on top of the four axis angles.
    angles: Vec<u8>,
    /// Per-vertex radius selectors.
    radii: Vec<u16>,
    /// Centre offset inside its cell, in 1/1024 px.
    centre_frac: (u16, u16),
    /// Integer centre position.
    centre_cell: (u8, u8),
    with_hole: bool,
    /// Integer translation in cells.
    shift: (i8, i8),
    /// Subwindow split point (fraction of the window, 0..=255).
    split: (u8, u8),
    /// Scale the polygon to fill a window large enough for the threaded path.
    threaded: bool,
    /// Rows compared between threaded and serial rasterization.
    rows: [u8; 3],
    /// Hostile window dimensions.
    hostile: (u64, u64),
}

/// Snap onto the 1/1024 lattice so translation by whole cells is exact.
fn snap(v: f64) -> f64 {
    (v * 1024.0).round() / 1024.0
}

fn star(centre: (f64, f64), angles: &[u8], radii: &[f64]) -> Ring {
    angles
        .iter()
        .zip(radii)
        .map(|(&a, &r)| {
            let t = f64::from(a) * std::f64::consts::TAU / 256.0;
            (snap(centre.0 + r * t.cos()), snap(centre.1 + r * t.sin()))
        })
        .collect()
}

fn shoelace(ring: &Ring) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum::<f64>()
        * 0.5
}

fn plane(polys: &Polys, c0: usize, r0: usize, w: usize, h: usize) -> Vec<f64> {
    try_rasterize_exact_coverage(polys, &[], &[], c0, r0, w, h).expect("bounded window")
}

fn assert_close(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= TOL, "{what}: cell {i}: {x} vs {y}");
    }
}

fn translate(polys: &Polys, dx: f64, dy: f64) -> Polys {
    polys
        .iter()
        .map(|p| {
            p.iter()
                .map(|r| r.iter().map(|&(x, y)| (x + dx, y + dy)).collect())
                .collect()
        })
        .collect()
}

fn reverse(polys: &Polys) -> Polys {
    polys
        .iter()
        .map(|p| {
            p.iter()
                .map(|r| r.iter().rev().copied().collect())
                .collect()
        })
        .collect()
}

fuzz_target!(|case: Case| {
    // Vertex angles: always include the four axes so every angular gap is <= 90 degrees, making
    // the polygon star-shaped about its centre (hence simple), then dedupe.
    let mut angles: Vec<u8> = vec![0, 64, 128, 192];
    angles.extend(case.angles.iter().take(60));
    angles.sort_unstable();
    angles.dedup();

    let max_r = if case.threaded { 110.0 } else { 40.0 };
    let radii: Vec<f64> = (0..angles.len())
        .map(|i| {
            let sel = case.radii.get(i).copied().unwrap_or(0);
            1.0 + f64::from(sel) / f64::from(u16::MAX) * (max_r - 1.0)
        })
        .collect();
    let min_r = radii.iter().copied().fold(f64::INFINITY, f64::min);

    let margin = max_r + 2.0;
    let base = if case.threaded {
        (THREADED_SIDE / 2) as f64
    } else {
        margin + 64.0
    };
    let centre = (
        base + f64::from(case.centre_cell.0 % 8) + f64::from(case.centre_frac.0 % 1024) / 1024.0,
        base + f64::from(case.centre_cell.1 % 8) + f64::from(case.centre_frac.1 % 1024) / 1024.0,
    );

    let outer = star(centre, &angles, &radii);
    let mut poly = vec![outer.clone()];
    let mut area = shoelace(&outer).abs();
    if case.with_hole && min_r >= 2.0 {
        // Inside the outer ring: the outer boundary is at least min_r * cos(45°) from the centre.
        let hole_r = vec![0.5 * min_r; angles.len()];
        let hole = star(centre, &angles, &hole_r);
        area -= shoelace(&hole).abs();
        poly.push(hole);
    }
    let polys: Polys = vec![poly];

    // Window that strictly contains the polygon.
    let (c0, r0, w, h) = if case.threaded {
        (0, 0, THREADED_SIDE, THREADED_SIDE)
    } else {
        let c0 = (centre.0 - margin).floor() as usize;
        let r0 = (centre.1 - margin).floor() as usize;
        let side = (2.0 * margin).ceil() as usize + 10;
        (c0, r0, side, side)
    };
    let whole = plane(&polys, c0, r0, w, h);

    // Range and finiteness.
    for &v in &whole {
        assert!(v.is_finite() && (0.0..=1.0).contains(&v), "coverage {v}");
    }

    // Sum of coverage equals polygon area.
    let sum: f64 = whole.iter().sum();
    assert!(
        (sum - area).abs() <= 1e-9 * area.max(1.0),
        "coverage sum {sum} != area {area}"
    );

    // Ring-reversal invariance.
    assert_close(&whole, &plane(&reverse(&polys), c0, r0, w, h), "reversal");

    // Integer-cell translation invariance.
    let (dx, dy) = (i64::from(case.shift.0 % 64), i64::from(case.shift.1 % 64));
    let (tc0, tr0) = (c0 as i64 + dx, r0 as i64 + dy);
    if tc0 >= 0 && tr0 >= 0 {
        let moved = translate(&polys, dx as f64, dy as f64);
        assert_close(
            &whole,
            &plane(&moved, tc0 as usize, tr0 as usize, w, h),
            "translation",
        );
    }

    // Whole window == stitched subwindows.
    let sx = (usize::from(case.split.0) * w / 256).clamp(1, w - 1);
    let sy = (usize::from(case.split.1) * h / 256).clamp(1, h - 1);
    let mut stitched = vec![f64::NAN; w * h];
    for (x0, x1) in [(0, sx), (sx, w)] {
        for (y0, y1) in [(0, sy), (sy, h)] {
            let sub = plane(&polys, c0 + x0, r0 + y0, x1 - x0, y1 - y0);
            for (ly, row) in sub.chunks_exact(x1 - x0).enumerate() {
                let dst = (y0 + ly) * w + x0;
                stitched[dst..dst + row.len()].copy_from_slice(row);
            }
        }
    }
    assert_close(&whole, &stitched, "stitched");

    // Serial == threaded: single-row windows never take the threaded path.
    if case.threaded {
        for &r in &case.rows {
            let row = usize::from(r) % h;
            let serial = plane(&polys, c0, r0 + row, w, 1);
            assert_close(
                &whole[row * w..(row + 1) * w],
                &serial,
                "serial vs threaded",
            );
        }
    }

    // Hostile window dimensions hit the allocation guard.
    let (hw, hh) = (case.hostile.0 as usize, case.hostile.1 as usize);
    match hw.checked_mul(hh) {
        Some(n) if n <= MAX_COVERAGE_WINDOW_CELLS => {
            // Small enough to be legal; check under a tight cap instead of allocating it all.
            if let Ok(cov) =
                try_rasterize_exact_coverage_with_limit(&polys, &[], &[], 0, 0, hw, hh, 1 << 12)
            {
                assert_eq!(cov.len(), n);
            }
        }
        _ => {
            let err = try_rasterize_exact_coverage(&polys, &[], &[], 0, 0, hw, hh)
                .expect_err("hostile window must be rejected");
            assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        }
    }
});
