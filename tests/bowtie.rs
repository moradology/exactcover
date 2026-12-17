//! Even-odd coverage and Rasterio burn regressions for issue #142.
use exactcover::{
    BurnMode, Coverage, CoverageScratch, Grid, GridKind, PolygonMask, Ring, Window, ZoneFeature,
    ZoneGeometry, burn_features,
};

fn bow(s: f64) -> Ring {
    vec![[0., 0.], [s, s], [s, 0.], [0., s], [0., 0.]]
}
fn grid(n: u32) -> Grid {
    Grid::from_bbox([0., 0., n as f64, n as f64], n, n, GridKind::Planar).unwrap()
}
#[test]
fn symmetric() {
    let ring = bow(2.);
    let w = Window::new(0, 0, 2, 2);
    let mask = PolygonMask::from_geometry(&ZoneGeometry::Polygon(vec![ring.clone()])).unwrap();
    let g = grid(2);
    let p = mask.project(&g);
    assert_eq!(p.area_px(), 2.);
    assert_eq!(mask.rasterize_all_touched(&g).unwrap(), [true; 4]);
    assert_eq!(p.coverage().unwrap().as_slice(), &[0.5; 4]);
    assert_eq!(
        p.coverage_into(w, &mut CoverageScratch::for_window(2, 2))
            .unwrap()
            .as_slice(),
        &[0.5; 4]
    );
    assert_eq!(
        mask.zonal_stats(&g, &[1., 2., 3., 4.]).unwrap().mean,
        Some(2.5)
    );
    assert_eq!(
        Coverage::rasterize(&[vec![ring]], &[], &[], w)
            .unwrap()
            .as_slice(),
        &[0.5; 4]
    );
}

#[test]
fn lobes() {
    let w = Window::new(0, 0, 6, 6);
    let sum = |rings: &[Ring]| Coverage::rasterize_polygon(rings, w).unwrap().sum();
    let mut asym = vec![[0., 0.], [3., 3.], [3., 0.], [0., 1.5]];
    // Crossing at (1,1), triangle areas 0.75 and 3.
    for _ in 0..2 {
        assert_eq!(sum(&[asym.clone()]), 3.75);
        asym.reverse();
    }
    let touching = vec![[0., 0.], [1., 1.], [2., 2.], [2., 0.], [1., 1.], [0., 2.]];
    assert_eq!(sum(&[touching]), 2.);
    let hole = vec![[1., 2.], [1.5, 2.], [1.5, 4.], [1., 4.]];
    assert_eq!(sum(&[bow(6.), hole.clone()]), 17.);
    assert_eq!(
        sum(&[vec![[0., 0.], [6., 0.], [6., 6.], [0., 6.]], hole]),
        35.
    );
    assert_eq!(sum(&[vec![[0., 0.], [2., 0.], [1., 0.], [0., 0.]]]), 0.);
}

#[test]
fn rasterio_masks() {
    // Rasterio 1.5.2 / GDAL 3.12.2, from_origin(0,6,1,1).
    for (ring, center, touched) in [
        (
            bow(6.),
            ["100000", "110001", "111011", "111011", "110001", "100000"],
            ["100001", "110011", "111111", "111111", "111011", "110001"],
        ),
        (
            vec![[0.5, 0.], [5., 4.5], [5., 0.], [0.5, 4.5], [0.5, 0.]],
            ["000000", "000000", "010010", "011110", "010010", "000000"],
            ["000000", "100010", "110110", "111110", "111110", "110010"],
        ),
        (
            vec![[0., 0.], [2., 0.], [1., 0.], [0., 0.]],
            ["000000"; 6],
            ["000000"; 6],
        ),
    ] {
        let f = ZoneFeature::new(ZoneGeometry::Polygon(vec![ring]));
        for (all_touched, expected) in [(false, center), (true, touched)] {
            let data = burn_features(
                &grid(6),
                [&f],
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched,
                },
            )
            .unwrap()
            .data
            .into_i32()
            .unwrap();
            assert_eq!(
                data,
                expected
                    .concat()
                    .bytes()
                    .map(|b| i32::from(b - b'0'))
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn densified_crossing_uses_spatial_index() {
    let mut ring = Ring::new();
    for edge in bow(2.).windows(2) {
        for i in 0..17 {
            ring.push([0, 1].map(|k| edge[0][k] + (edge[1][k] - edge[0][k]) * (i as f64 / 17.)));
        }
    }
    let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 0, 2, 2)).unwrap();
    for &c in cov.as_slice() {
        assert!((c - 0.5).abs() < 1e-12);
    }
}

#[test]
fn fractional_burn_preserves_both_lobes() {
    for (ring, n, expected) in [
        (bow(2.), 2, vec![0.5; 4]),
        (
            vec![[0., 0.], [3., 3.], [3., 0.], [0., 1.5], [0., 0.]],
            3,
            vec![0., 0., 0.5, 0.25, 0.5, 1., 0.5, 0.25, 0.75],
        ),
    ] {
        let f = ZoneFeature::new(ZoneGeometry::Polygon(vec![ring]));
        let (data, _) = burn_features(&grid(n), [&f], BurnMode::FractionalForeground)
            .unwrap()
            .data
            .into_fractions()
            .unwrap();
        assert_eq!(data, expected);
    }
}

#[test]
fn crossed_hole_and_collinear_exterior() {
    let outer = vec![[0., 0.], [2., 0.], [2., 2.], [0., 2.]];
    let w = Window::new(0, 0, 2, 2);
    assert_eq!(
        Coverage::rasterize_polygon(&[outer, bow(2.)], w)
            .unwrap()
            .as_slice(),
        &[0.5; 4]
    );
    let line = vec![[0., 0.], [0.5, 0.5], [1., 1.], [2., 2.], [0., 0.]];
    assert_eq!(
        Coverage::rasterize_polygon(&[line], w).unwrap().as_slice(),
        &[0.; 4]
    );
}

#[test]
fn concave_crossing_has_exactly_empty_gap() {
    let ring = vec![[0.83, 0.3], [9.7, 9.3], [9.7, 0.3], [0.1, 9.3], [0.8, 5.1]];
    let cov = Coverage::rasterize_polygon(&[ring], Window::new(0, 0, 10, 10)).unwrap();
    for x in 3..7 {
        for y in [0, 1, 8, 9] {
            assert_eq!(cov.at(x, y), 0., "({x},{y})");
        }
    }
}

#[test]
fn crossed_exterior_filters_nonfinite_hole_vertices() {
    let hole = vec![
        [1., 2.],
        [1.5, 2.],
        [f64::NAN, f64::NAN],
        [1.5, 4.],
        [1., 4.],
    ];
    let cov = Coverage::rasterize_polygon(&[bow(6.), hole], Window::new(0, 0, 6, 6)).unwrap();
    assert_eq!(cov.sum(), 17.);
    assert_eq!(cov.at(1, 2), 0.5);
    assert_eq!(cov.at(5, 2), 1.);
}

#[test]
fn hole_crossing_lobe_is_invariant_to_edge_splits() {
    let coverage =
        |hole| Coverage::rasterize_polygon(&[bow(6.), hole], Window::new(0, 0, 6, 6)).unwrap();
    let original = coverage(vec![[-1., 2.], [1., 3.], [-1., 5.]]);
    let split = coverage(vec![[-1., 2.], [0., 2.5], [1., 3.], [0., 4.], [-1., 5.]]);
    assert_eq!(original.sum(), 17.25);
    assert_eq!(original.at(0, 3), 0.5);
    assert_eq!(original.as_slice(), split.as_slice());
}

#[test]
fn outside_hole_cannot_fill_gap_between_lobes() {
    let w = Window::new(0, 0, 6, 6);
    let hole = vec![[2., 0.], [3., 0.], [2., 1.]];
    let rings = vec![bow(6.), hole];
    let cov = Coverage::rasterize_polygon(&rings, w).unwrap();
    let geometry = ZoneGeometry::Polygon(rings);
    let mask = PolygonMask::from_geometry(&geometry).unwrap();
    let g = grid(6);
    // Total area subtracts the full hole, while coverage clamps per cell.
    assert_eq!(mask.project(&g).area_px(), 17.5);
    let feature = ZoneFeature::new(geometry);
    let (data, _) = burn_features(&g, [&feature], BurnMode::FractionalForeground)
        .unwrap()
        .data
        .into_fractions()
        .unwrap();
    assert_eq!(data.iter().sum::<f32>(), 18.);
    assert_eq!(cov.at(2, 0), 0.);
    assert_eq!(
        cov.as_slice(),
        Coverage::rasterize_polygon(&[bow(6.)], w)
            .unwrap()
            .as_slice()
    );
}

#[test]
fn bowtie_hole_subtracts_both_lobes() {
    let square = vec![[0., 0.], [6., 0.], [6., 6.], [0., 6.]];
    for (outer, area) in [(square, 36.), (bow(6.), 18.)] {
        let hole = bow(1.)
            .into_iter()
            .map(|[x, y]| [x + 0.5, y + 2.])
            .collect();
        let cov = Coverage::rasterize_polygon(&[outer, hole], Window::new(0, 0, 6, 6)).unwrap();
        assert_eq!(cov.sum(), area - 0.5);
        assert_eq!(cov.at(0, 2), 0.75);
        assert_eq!(cov.at(1, 2), 0.75);
    }
}
