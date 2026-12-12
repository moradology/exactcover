//! Differential oracle against pinned C++ `exactextract` (Python binding, see
//! `oracle/gen_exactextract.py`): per-cell `(cell_id, coverage)` compared before any weighted
//! reduction.
//!
//! The reference output is checked in as `tests/fixtures/exactextract_coverage.json`, so this
//! test is deterministic and needs neither Python nor network. The `oracle` CI workflow
//! regenerates the fixture with the pinned version and fails on any diff.
//!
//! exactextract stores coverage fractions as `f32`, so non-dyadic references only agree to
//! ~6e-8 relative; dyadic values (including slivers far below 1e-12) agree exactly.

use exactcover::{Coverage, Polygon, Window};
use serde_json::Value;

fn polygons(v: &Value) -> Vec<Polygon> {
    let pt = |p: &Value| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()];
    v.as_array()
        .unwrap()
        .iter()
        .map(|poly| {
            poly.as_array()
                .unwrap()
                .iter()
                .map(|ring| ring.as_array().unwrap().iter().map(pt).collect())
                .collect()
        })
        .collect()
}

#[test]
fn per_cell_coverage_matches_pinned_exactextract() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/exactextract_coverage.json")).unwrap();
    assert_eq!(fixture["exactextract_version"], "0.3.0");
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 30, "fixture unexpectedly small");

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let w = case["width"].as_u64().unwrap() as usize;
        let h = case["height"].as_u64().unwrap() as usize;
        let overlap = case["mode"] == "overlap";
        let polys = polygons(&case["polygons"]);
        let got = Coverage::rasterize(&polys, &[], &[], Window::new(0, 0, w, h))
            .unwrap()
            .into_vec();

        let mut expected = vec![0.0_f64; w * h];
        for e in case["expected"].as_array().unwrap() {
            expected[e[0].as_u64().unwrap() as usize] = e[1].as_f64().unwrap();
        }
        for (id, (&g, &x)) in got.iter().zip(&expected).enumerate() {
            let x = if overlap { x.min(1.0) } else { x };
            // Relative tolerance covers exactextract's f32 storage; the per-case absolute floor
            // is 0 for dyadic sliver cases so a dropped or leaked sliver is still caught.
            let tol = 1e-6 * x.abs() + case["abs_floor"].as_f64().unwrap();
            assert!(
                (g - x).abs() <= tol,
                "{name}: cell_id {id} got {g:e} expected {x:e} (diff {:e})",
                (g - x).abs()
            );
        }
    }
}

#[test]
fn reductions_match_exactextract() {
    use exactcover::{
        AreaWeights, CellAreas, Grid, GridKind, StatsOptions, Weighting, ZonalWeights,
        weighted_stats,
    };
    let reference = std::env::var_os("WEIGHTED_REFERENCE")
        .map(|path| std::fs::read_to_string(path).unwrap())
        .unwrap_or_else(|| include_str!("fixtures/weighted.json").to_owned());
    let rows: Vec<Value> = serde_json::from_str(&reference).unwrap();
    assert_eq!(rows.len(), 28);
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/exactextract_coverage.json")).unwrap();
    for row in rows {
        let name = row["name"].as_str().unwrap();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap();
        let w = case["width"].as_u64().unwrap() as usize;
        let h = case["height"].as_u64().unwrap() as usize;
        let window = Window::new(0, 0, w, h);
        let cov = Coverage::rasterize(&polygons(&case["polygons"]), &[], &[], window).unwrap();
        let grid = Grid::from_bbox(
            [0., 10., w as f64, 80.],
            w as u32,
            h as u32,
            GridKind::Geographic,
        )
        .unwrap();
        let cells = CellAreas::geographic(&grid, window);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                if i % 7 == 0 {
                    f64::NAN
                } else {
                    (i * 13 % 37) as f64 - 10.
                }
            })
            .collect();
        for (weighting, prefix) in [(Weighting::Coverage, ""), (Weighting::Area, "weighted_")] {
            let opts = StatsOptions::default().with_weighting(weighting);
            let weights = ZonalWeights::Polygon {
                areas: AreaWeights::Cells(&cells),
                total_area_px: None,
            };
            let stats = weighted_stats(&pixels, &cov, weights, &opts).unwrap();
            // Single-cell slivers below the documented COV_EPS are retained
            // by exactextract but intentionally excluded from these reducers.
            if row["count"].as_f64().unwrap() <= 1e-12 {
                assert!(name.starts_with("sliver_"));
                assert_eq!(stats.count.as_f64(), 0.);
                assert_eq!(stats.sum, 0.);
                assert!(stats.mean.is_none() && stats.std.is_none());
                continue;
            }
            let check = |key: &str, got: f64| {
                let expected = row[key].as_f64().unwrap();
                // exactextract stores fractional coverage in f32.
                assert!(
                    (got - expected).abs()
                        <= 1e-6 * expected.abs()
                            + if name.starts_with("sliver_") {
                                0.
                            } else {
                                1e-6
                            },
                    "{name} {key}: {got} vs {expected}"
                );
            };
            check("count", stats.count.as_f64());
            check("sum", stats.sum);
            check(&format!("{prefix}mean"), stats.mean.expect(name));
            check(&format!("{prefix}stdev"), stats.std.expect(name));
        }
    }
}
