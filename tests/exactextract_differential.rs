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
