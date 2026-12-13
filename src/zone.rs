//! Pure zone data types ([`ZoneValue`], [`ZoneGeometry`], [`ZoneFeature`]) consumed by
//! [`crate::burn`] and [`crate::polygon`]. They are format-agnostic: fill them from GeoJSON,
//! FlatGeobuf, GeoParquet, or any other source.

use std::collections::BTreeMap;

/// Typed scalar feature property value.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum ZoneValue {
    /// Missing value.
    #[default]
    Null,
    /// Boolean.
    Bool(bool),
    /// Signed integer.
    Int(i64),
    /// Unsigned integer.
    UInt(u64),
    /// Floating point.
    Float(f64),
    /// String.
    String(String),
    /// Raw JSON text.
    Json(String),
}

impl From<bool> for ZoneValue {
    #[inline]
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i32> for ZoneValue {
    #[inline]
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<i64> for ZoneValue {
    #[inline]
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<u32> for ZoneValue {
    #[inline]
    fn from(v: u32) -> Self {
        Self::UInt(u64::from(v))
    }
}

impl From<u64> for ZoneValue {
    #[inline]
    fn from(v: u64) -> Self {
        Self::UInt(v)
    }
}

impl From<f32> for ZoneValue {
    #[inline]
    fn from(v: f32) -> Self {
        Self::Float(f64::from(v))
    }
}

impl From<f64> for ZoneValue {
    #[inline]
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<String> for ZoneValue {
    #[inline]
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&str> for ZoneValue {
    #[inline]
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

/// Typed 2-D geometry (XY coordinates), mirroring the GeoJSON geometry types.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ZoneGeometry {
    /// Missing geometry.
    Null,
    /// Single point.
    Point([f64; 2]),
    /// Multiple points.
    MultiPoint(Vec<[f64; 2]>),
    /// Polyline.
    LineString(Vec<[f64; 2]>),
    /// Multiple polylines.
    MultiLineString(Vec<Vec<[f64; 2]>>),
    /// Polygon: `[outer_ring, hole1, ...]`.
    Polygon(Vec<Vec<[f64; 2]>>),
    /// Multiple polygons.
    MultiPolygon(Vec<Vec<Vec<[f64; 2]>>>),
    /// Heterogeneous collection.
    GeometryCollection(Vec<ZoneGeometry>),
}

impl ZoneGeometry {
    /// Compute `[min_x, min_y, max_x, max_y]` bounding box of finite XY coordinates, if non-empty.
    pub fn bbox(&self) -> Option<[f64; 4]> {
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut any = false;
        self.visit_coords(&mut |x: f64, y: f64| {
            if x.is_finite() && y.is_finite() {
                any = true;
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x);
                b[3] = b[3].max(y);
            }
        });
        any.then_some(b)
    }

    fn visit_coords(&self, f: &mut impl FnMut(f64, f64)) {
        match self {
            Self::Null => {}
            Self::Point([x, y]) => f(*x, *y),
            Self::MultiPoint(pts) | Self::LineString(pts) => {
                for &[x, y] in pts {
                    f(x, y);
                }
            }
            Self::MultiLineString(lines) | Self::Polygon(lines) => {
                for ring in lines {
                    for &[x, y] in ring {
                        f(x, y);
                    }
                }
            }
            Self::MultiPolygon(polys) => {
                for poly in polys {
                    for ring in poly {
                        for &[x, y] in ring {
                            f(x, y);
                        }
                    }
                }
            }
            Self::GeometryCollection(parts) => {
                for p in parts {
                    p.visit_coords(f);
                }
            }
        }
    }
}

/// A geometry with its id and properties.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ZoneFeature {
    /// Optional feature id.
    pub id: Option<ZoneValue>,
    /// Feature properties.
    pub properties: BTreeMap<String, ZoneValue>,
    /// Feature geometry.
    pub geometry: ZoneGeometry,
}

impl ZoneFeature {
    /// Feature with the given geometry and no id or properties.
    pub fn new(geometry: ZoneGeometry) -> Self {
        Self {
            id: None,
            properties: BTreeMap::new(),
            geometry,
        }
    }

    /// Builder: attach an id.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<ZoneValue>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Builder: attach a property.
    #[must_use]
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<ZoneValue>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }
}

#[cfg(test)]
mod zone_value_tests {
    use super::*;

    #[test]
    fn zone_value_default_and_from_conversions() {
        assert_eq!(ZoneValue::default(), ZoneValue::Null);
        assert_eq!(ZoneValue::from(true), ZoneValue::Bool(true));
        assert_eq!(ZoneValue::from(-5_i32), ZoneValue::Int(-5));
        assert_eq!(ZoneValue::from(99_i64), ZoneValue::Int(99));
        assert_eq!(ZoneValue::from(7_u32), ZoneValue::UInt(7));
        assert_eq!(ZoneValue::from(42_u64), ZoneValue::UInt(42));
        assert_eq!(ZoneValue::from(1.5_f32), ZoneValue::Float(1.5));
        assert_eq!(ZoneValue::from(2.25_f64), ZoneValue::Float(2.25));
        assert_eq!(
            ZoneValue::from("forest"),
            ZoneValue::String("forest".into())
        );
        assert_eq!(
            ZoneValue::from(String::from("water")),
            ZoneValue::String("water".into())
        );

        let f = ZoneFeature::new(ZoneGeometry::Null)
            .with_id(1)
            .with_property("class", 3)
            .with_property("label", "oak");
        assert_eq!(f.id, Some(ZoneValue::Int(1)));
        assert_eq!(f.properties.get("class"), Some(&ZoneValue::Int(3)));
        assert_eq!(
            f.properties.get("label"),
            Some(&ZoneValue::String("oak".into()))
        );
    }
}

#[cfg(feature = "geojson")]
#[cfg_attr(docsrs, doc(cfg(feature = "geojson")))]
impl ZoneValue {
    /// Convert into a `serde_json::Value` (GeoJSON property encoding). Non-finite floats become
    /// `null`; [`ZoneValue::Json`] text is parsed, falling back to a JSON string when malformed.
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(b) => serde_json::Value::Bool(*b),
            Self::Int(i) => serde_json::json!(i),
            Self::UInt(u) => serde_json::json!(u),
            Self::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            Self::String(s) => serde_json::Value::String(s.clone()),
            Self::Json(raw) => {
                serde_json::from_str(raw).unwrap_or_else(|_| serde_json::Value::String(raw.clone()))
            }
        }
    }
}

#[cfg(feature = "geojson")]
#[cfg_attr(docsrs, doc(cfg(feature = "geojson")))]
impl ZoneGeometry {
    /// Serialize to RFC 7946 GeoJSON, leaving coordinates unchanged. [`ZoneGeometry::Null`]
    /// becomes `null`.
    pub fn to_geojson(&self) -> serde_json::Value {
        geojson_impl(self, &|x, y| (x, y))
    }

    /// Serialize to GeoJSON, mapping every `(x, y)` through `to_lonlat` (e.g. to reproject to
    /// WGS84).
    pub fn to_geojson_with(&self, to_lonlat: impl Fn(f64, f64) -> (f64, f64)) -> serde_json::Value {
        geojson_impl(self, &to_lonlat)
    }
}

#[cfg(feature = "geojson")]
fn geojson_impl(
    geom: &ZoneGeometry,
    to_lonlat: &dyn Fn(f64, f64) -> (f64, f64),
) -> serde_json::Value {
    use serde_json::{Value, json};
    let map_xy = |[x, y]: &[f64; 2]| -> Value {
        let (lon, lat) = to_lonlat(*x, *y);
        json!([lon, lat])
    };
    let map_seq = |pts: &[[f64; 2]]| -> Value { Value::Array(pts.iter().map(map_xy).collect()) };
    let map_lines = |lines: &[Vec<[f64; 2]>]| -> Value {
        Value::Array(lines.iter().map(|l| map_seq(l)).collect())
    };
    let map_ring = |pts: &[[f64; 2]]| -> Value {
        let mut coords: Vec<Value> = pts.iter().map(map_xy).collect();
        if let (Some(first), Some(last)) = (coords.first(), coords.last())
            && first != last
        {
            coords.push(first.clone());
        }
        Value::Array(coords)
    };
    let map_rings = |rings: &[Vec<[f64; 2]>]| -> Value {
        Value::Array(rings.iter().map(|r| map_ring(r)).collect())
    };
    match geom {
        ZoneGeometry::Null => Value::Null,
        ZoneGeometry::Point(pt) => json!({"type": "Point", "coordinates": map_xy(pt)}),
        ZoneGeometry::MultiPoint(pts) => json!({"type": "MultiPoint", "coordinates": map_seq(pts)}),
        ZoneGeometry::LineString(pts) => json!({"type": "LineString", "coordinates": map_seq(pts)}),
        ZoneGeometry::MultiLineString(ls) => {
            json!({"type": "MultiLineString", "coordinates": map_lines(ls)})
        }
        ZoneGeometry::Polygon(rings) => json!({"type": "Polygon", "coordinates": map_rings(rings)}),
        ZoneGeometry::MultiPolygon(polys) => json!({
            "type": "MultiPolygon",
            "coordinates": polys.iter().map(|p| map_rings(p)).collect::<Vec<_>>(),
        }),
        ZoneGeometry::GeometryCollection(geoms) => json!({
            "type": "GeometryCollection",
            "geometries": geoms
                .iter()
                .filter(|g| !matches!(g, ZoneGeometry::Null))
                .map(|g| geojson_impl(g, to_lonlat))
                .collect::<Vec<_>>(),
        }),
    }
}

#[cfg(feature = "geo-types")]
mod geo_types_impls {
    use super::ZoneGeometry;
    use crate::error::Error;
    use crate::polygon::PolygonMask;
    use geo_types::{
        Coord, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon,
        Rect,
    };

    fn xy(c: &Coord<f64>) -> [f64; 2] {
        [c.x, c.y]
    }

    fn line(l: &LineString<f64>) -> Vec<[f64; 2]> {
        l.0.iter().map(xy).collect()
    }

    fn rings(p: &Polygon<f64>) -> Vec<Vec<[f64; 2]>> {
        std::iter::once(p.exterior())
            .chain(p.interiors())
            .map(line)
            .collect()
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&Point<f64>> for ZoneGeometry {
        fn from(p: &Point<f64>) -> Self {
            Self::Point(xy(&p.0))
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<Point<f64>> for ZoneGeometry {
        fn from(p: Point<f64>) -> Self {
            Self::from(&p)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&MultiPoint<f64>> for ZoneGeometry {
        fn from(mp: &MultiPoint<f64>) -> Self {
            Self::MultiPoint(mp.0.iter().map(|p| xy(&p.0)).collect())
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<MultiPoint<f64>> for ZoneGeometry {
        fn from(mp: MultiPoint<f64>) -> Self {
            Self::from(&mp)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&LineString<f64>> for ZoneGeometry {
        fn from(l: &LineString<f64>) -> Self {
            Self::LineString(line(l))
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<LineString<f64>> for ZoneGeometry {
        fn from(l: LineString<f64>) -> Self {
            Self::from(&l)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&MultiLineString<f64>> for ZoneGeometry {
        fn from(ml: &MultiLineString<f64>) -> Self {
            Self::MultiLineString(ml.0.iter().map(line).collect())
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<MultiLineString<f64>> for ZoneGeometry {
        fn from(ml: MultiLineString<f64>) -> Self {
            Self::from(&ml)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&Polygon<f64>> for ZoneGeometry {
        fn from(p: &Polygon<f64>) -> Self {
            Self::Polygon(rings(p))
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<Polygon<f64>> for ZoneGeometry {
        fn from(p: Polygon<f64>) -> Self {
            Self::from(&p)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&MultiPolygon<f64>> for ZoneGeometry {
        fn from(mp: &MultiPolygon<f64>) -> Self {
            Self::MultiPolygon(mp.0.iter().map(rings).collect())
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<MultiPolygon<f64>> for ZoneGeometry {
        fn from(mp: MultiPolygon<f64>) -> Self {
            Self::from(&mp)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&Rect<f64>> for ZoneGeometry {
        fn from(r: &Rect<f64>) -> Self {
            Self::Polygon(rings(&r.to_polygon()))
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<Rect<f64>> for ZoneGeometry {
        fn from(r: Rect<f64>) -> Self {
            Self::from(&r)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<&Geometry<f64>> for ZoneGeometry {
        fn from(g: &Geometry<f64>) -> Self {
            match g {
                Geometry::Point(p) => Self::from(p),
                Geometry::Line(l) => Self::LineString(vec![xy(&l.start), xy(&l.end)]),
                Geometry::LineString(l) => Self::from(l),
                Geometry::Polygon(p) => Self::from(p),
                Geometry::MultiPoint(mp) => Self::from(mp),
                Geometry::MultiLineString(ml) => Self::from(ml),
                Geometry::MultiPolygon(mp) => Self::from(mp),
                Geometry::GeometryCollection(gc) => {
                    Self::GeometryCollection(gc.0.iter().map(Self::from).collect())
                }
                Geometry::Rect(r) => Self::from(r),
                Geometry::Triangle(t) => Self::Polygon(rings(&t.to_polygon())),
            }
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl From<Geometry<f64>> for ZoneGeometry {
        fn from(g: Geometry<f64>) -> Self {
            Self::from(&g)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<&Polygon<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(p: &Polygon<f64>) -> Result<Self, Error> {
            Self::from_polygons(vec![rings(p)])
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<Polygon<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(p: Polygon<f64>) -> Result<Self, Error> {
            Self::try_from(&p)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<&MultiPolygon<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(mp: &MultiPolygon<f64>) -> Result<Self, Error> {
            Self::from_polygons(mp.0.iter().map(rings).collect())
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<MultiPolygon<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(mp: MultiPolygon<f64>) -> Result<Self, Error> {
            Self::try_from(&mp)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<&Rect<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(r: &Rect<f64>) -> Result<Self, Error> {
            Self::from_polygons(vec![rings(&r.to_polygon())])
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<Rect<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(r: Rect<f64>) -> Result<Self, Error> {
            Self::try_from(&r)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<&Geometry<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(g: &Geometry<f64>) -> Result<Self, Error> {
            let zg = ZoneGeometry::from(g);
            Self::from_planar_geometry(&zg)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    impl TryFrom<Geometry<f64>> for PolygonMask {
        type Error = Error;

        fn try_from(g: Geometry<f64>) -> Result<Self, Error> {
            Self::try_from(&g)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn converts_polygon_with_hole_and_collection() {
            let poly = geo_types::Polygon::new(
                geo_types::LineString::from(vec![(0.0, 0.0), (4.0, 0.0), (4.0, 4.0)]),
                vec![geo_types::LineString::from(vec![
                    (1.0, 1.0),
                    (2.0, 1.0),
                    (1.0, 2.0),
                ])],
            );
            let z_direct = ZoneGeometry::from(&poly);
            let z = ZoneGeometry::from(Geometry::Polygon(poly.clone()));
            assert_eq!(z, z_direct);
            let ZoneGeometry::Polygon(r) = &z else {
                panic!("{z:?}")
            };
            assert_eq!(r.len(), 2);
            assert_eq!(r[0].first(), r[0].last());

            let mask = PolygonMask::try_from(&poly).unwrap();
            assert_eq!(mask.polygons().len(), 1);
            assert_eq!(mask, PolygonMask::try_from(poly).unwrap());

            let mp = MultiPolygon::new(vec![
                geo_types::Rect::new(
                    Coord {
                        x: 500_000.0,
                        y: 4_200_000.0,
                    },
                    Coord {
                        x: 500_100.0,
                        y: 4_200_100.0,
                    },
                )
                .to_polygon(),
            ]);
            let mp_mask = PolygonMask::try_from(mp).unwrap();
            assert_eq!(mp_mask.polygons().len(), 1);

            let rect = Rect::new(Coord { x: 1.0, y: 2.0 }, Coord { x: 5.0, y: 6.0 });
            let rect_mask = PolygonMask::try_from(rect).unwrap();
            assert_eq!(rect_mask.bbox(), Some([1.0, 2.0, 5.0, 6.0]));

            let ls = LineString::from(vec![(0.0, 0.0), (2.0, 2.0)]);
            assert_eq!(
                ZoneGeometry::from(ls),
                ZoneGeometry::LineString(vec![[0.0, 0.0], [2.0, 2.0]])
            );
            assert_eq!(
                ZoneGeometry::from(Point::new(3.0, 4.0)),
                ZoneGeometry::Point([3.0, 4.0])
            );

            let gc =
                Geometry::GeometryCollection(geo_types::GeometryCollection(vec![Geometry::Point(
                    geo_types::Point::new(1.0, 2.0),
                )]));
            assert_eq!(
                ZoneGeometry::from(&gc),
                ZoneGeometry::GeometryCollection(vec![ZoneGeometry::Point([1.0, 2.0])])
            );
            let gc_mask = PolygonMask::try_from(&gc).unwrap();
            assert_eq!(gc_mask.points(), [[1.0, 2.0]]);
        }
    }
}
