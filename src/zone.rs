//! Pure zone data types ([`ZoneValue`], [`ZoneGeometry`], [`ZoneFeature`]) consumed by
//! [`crate::burn`] and [`crate::polygon`]. They are format-agnostic: fill them from GeoJSON,
//! FlatGeobuf, GeoParquet, or any other source.

use std::collections::BTreeMap;

/// Typed scalar feature property value.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ZoneValue {
    /// Missing value.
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
    pub fn with_id(mut self, id: ZoneValue) -> Self {
        self.id = Some(id);
        self
    }

    /// Builder: attach a property.
    #[must_use]
    pub fn with_property(mut self, key: impl Into<String>, value: ZoneValue) -> Self {
        self.properties.insert(key.into(), value);
        self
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
    let map_rings = |rings: &[Vec<[f64; 2]>]| -> Value {
        Value::Array(rings.iter().map(|r| map_seq(r)).collect())
    };
    match geom {
        ZoneGeometry::Null => Value::Null,
        ZoneGeometry::Point(pt) => json!({"type": "Point", "coordinates": map_xy(pt)}),
        ZoneGeometry::MultiPoint(pts) => json!({"type": "MultiPoint", "coordinates": map_seq(pts)}),
        ZoneGeometry::LineString(pts) => json!({"type": "LineString", "coordinates": map_seq(pts)}),
        ZoneGeometry::MultiLineString(ls) => {
            json!({"type": "MultiLineString", "coordinates": map_rings(ls)})
        }
        ZoneGeometry::Polygon(rings) => json!({"type": "Polygon", "coordinates": map_rings(rings)}),
        ZoneGeometry::MultiPolygon(polys) => json!({
            "type": "MultiPolygon",
            "coordinates": polys.iter().map(|p| map_rings(p)).collect::<Vec<_>>(),
        }),
        ZoneGeometry::GeometryCollection(geoms) => json!({
            "type": "GeometryCollection",
            "geometries": geoms.iter().map(|g| geojson_impl(g, to_lonlat)).collect::<Vec<_>>(),
        }),
    }
}

#[cfg(feature = "geo-types")]
mod geo_types_impls {
    use super::ZoneGeometry;
    use geo_types::{Coord, Geometry, LineString, Polygon};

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
    impl From<&Geometry<f64>> for ZoneGeometry {
        fn from(g: &Geometry<f64>) -> Self {
            match g {
                Geometry::Point(p) => Self::Point(xy(&p.0)),
                Geometry::Line(l) => Self::LineString(vec![xy(&l.start), xy(&l.end)]),
                Geometry::LineString(l) => Self::LineString(line(l)),
                Geometry::Polygon(p) => Self::Polygon(rings(p)),
                Geometry::MultiPoint(mp) => {
                    Self::MultiPoint(mp.0.iter().map(|p| xy(&p.0)).collect())
                }
                Geometry::MultiLineString(ml) => {
                    Self::MultiLineString(ml.0.iter().map(line).collect())
                }
                Geometry::MultiPolygon(mp) => Self::MultiPolygon(mp.0.iter().map(rings).collect()),
                Geometry::GeometryCollection(gc) => {
                    Self::GeometryCollection(gc.0.iter().map(Self::from).collect())
                }
                Geometry::Rect(r) => Self::Polygon(rings(&r.to_polygon())),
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
            let z = ZoneGeometry::from(Geometry::Polygon(poly));
            let ZoneGeometry::Polygon(r) = &z else {
                panic!("{z:?}")
            };
            assert_eq!(r.len(), 2);
            assert_eq!(r[0].first(), r[0].last());
            let gc =
                Geometry::GeometryCollection(geo_types::GeometryCollection(vec![Geometry::Point(
                    geo_types::Point::new(1.0, 2.0),
                )]));
            assert_eq!(
                ZoneGeometry::from(&gc),
                ZoneGeometry::GeometryCollection(vec![ZoneGeometry::Point([1.0, 2.0])])
            );
        }
    }
}
