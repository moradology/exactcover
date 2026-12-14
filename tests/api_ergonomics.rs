//! Additive API ergonomics: cells, bbox, percentile, PartialEq<f64>, From refs, into_*.

use exactcover::{
    Affine2D, BandData, Coverage, Grid, GridKind, LabelData, PolygonMask, StatCount, StatScalar,
    StatsOptions, Window, ZoneGeometry, zonal_stats_band,
};

fn setup() -> (Grid, PolygonMask, Vec<f64>) {
    let grid = Grid::from_bbox([0.0, 0.0, 6.0, 6.0], 6, 6, GridKind::Planar).unwrap();
    let sq = ZoneGeometry::Polygon(vec![vec![[1.5, 1.5], [4.25, 1.5], [4.25, 4.0], [1.5, 4.0]]]);
    let mask = PolygonMask::from_geometry(&sq).unwrap();
    let band: Vec<f64> = (0..36).map(|i| f64::from(i) * 0.7 + 1.0).collect();
    (grid, mask, band)
}

#[test]
fn cells_fold_matches_zonal_stats() {
    let (grid, mask, band) = setup();
    let stats = mask.zonal_stats(&grid, &band).unwrap();
    // Pixel-space ring: grid y is flipped (north-up), so mirror y.
    let ring = vec![[1.5, 2.0], [4.25, 2.0], [4.25, 4.5], [1.5, 4.5]];
    let cov = Coverage::rasterize_polygon(&[ring], Window::new(1, 1, 5, 5)).unwrap();
    let (mut sw, mut swv) = (0.0, 0.0);
    for c in cov.cells() {
        assert!(c.col >= 1 && c.row >= 1, "grid coords, not window-local");
        sw += c.weight;
        swv += c.weight * band[c.row * 6 + c.col];
    }
    assert!((sw - stats.count.as_f64()).abs() < 1e-12);
    assert!((swv / sw - stats.mean.unwrap()).abs() < 1e-12);
    let v: Vec<_> = cov.view().cells().collect();
    assert_eq!(v, cov.cells().collect::<Vec<_>>());
    assert!(v.iter().all(|c| c.weight > 0.0));
}

#[test]
fn bbox_axis_aligned_and_rotated() {
    let g = Grid::from_bbox([-5.0, 2.0, 7.0, 9.0], 12, 7, GridKind::Planar).unwrap();
    assert_eq!(g.bbox(), [-5.0, 2.0, 7.0, 9.0]);
    // Rotated 90°: x = -row, y = col.
    let a = Affine2D::from_gdal([0.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    let g = Grid::new(a, 4, 2, GridKind::Planar).unwrap();
    let [x0, y0, x1, y1] = g.bbox();
    assert_eq!([x0, y0, x1, y1], [0.0, 0.0, 2.0, 4.0]);
}

#[test]
fn percentile_lookup() {
    let (grid, mask, band) = setup();
    let opts = StatsOptions::default().with_percentiles(vec![25.0, 50.0]);
    let st = zonal_stats_band(&grid, &mask, &band, &opts, None).unwrap();
    assert!(st.percentile(25.0).is_some());
    assert_eq!(st.percentile(50.0), st.percentiles[1].1.map(|v| v.as_f64()));
    assert_eq!(st.percentile(99.0), None);
}

#[test]
fn partial_eq_f64() {
    assert_eq!(StatCount::Int(4), 4.0);
    assert_eq!(StatCount::Float(2.5), 2.5);
    assert_ne!(StatCount::Float(2.5), 3.0);
    assert_eq!(StatScalar::F32(1.5), 1.5);
    assert_eq!(StatScalar::F64(0.1), 0.1);
}

#[test]
fn band_data_from_vec_ref_and_array_ref() {
    let v = vec![1.0_f32, 2.0];
    assert!(matches!(BandData::from(&v), BandData::F32(_)));
    assert!(matches!(BandData::from(&[1.0_f64; 3]), BandData::F64(_)));
    assert!(matches!(BandData::from(&[1_u8; 3]), BandData::U8 { .. }));
    assert!(matches!(BandData::from(&vec![1_u16]), BandData::U16 { .. }));
}

#[test]
fn mask_zonal_stats_accepts_ref_forms() {
    let (grid, mask, band) = setup();
    let a = mask.zonal_stats(&grid, &band).unwrap();
    let b = mask.zonal_stats(&grid, band.as_slice()).unwrap();
    let c = zonal_stats_band(&grid, &mask, &band, &StatsOptions::default(), None).unwrap();
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert!(mask.zonal_stats(&grid, &[1.0_f64; 3]).is_err());
}

#[test]
fn label_data_into() {
    assert_eq!(LabelData::I32(vec![1, 2]).into_i32(), Ok(vec![1, 2]));
    assert_eq!(LabelData::U32(vec![3]).into_u32(), Ok(vec![3]));
    let f = LabelData::Fractions {
        data: vec![0.5],
        classes: 1,
    };
    assert_eq!(f.clone().into_fractions(), Ok((vec![0.5], 1)));
    assert_eq!(f.clone().into_i32(), Err(f));
    assert_eq!(
        LabelData::I32(vec![]).into_u32(),
        Err(LabelData::I32(vec![]))
    );
}
