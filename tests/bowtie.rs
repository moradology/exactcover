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
fn densified_crossing_uses_chain_sweep() {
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
