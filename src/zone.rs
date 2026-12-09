//! Pure zone data types ([`ZoneValue`], [`ZoneGeometry`], [`ZoneFeature`]) consumed by
//! [`crate::burn`] and [`crate::polygon`]. They are format-agnostic: fill them from GeoJSON,
//! FlatGeobuf, GeoParquet, or any other source.

use std::collections::BTreeMap;

/// Typed scalar feature property value.
#[derive(Debug, Clone, PartialEq)]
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

/// Typed 2-D geometry (XY coordinates).
#[derive(Debug, Clone, PartialEq)]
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

/// A geometry with its properties.
#[derive(Debug, Clone)]
pub struct ZoneFeature {
    /// Optional feature id.
    pub id: Option<ZoneValue>,
    /// Feature properties.
    pub properties: BTreeMap<String, ZoneValue>,
    /// Feature geometry.
    pub geometry: ZoneGeometry,
    /// Optional source spatial reference id (e.g. from a GeoParquet / FlatGeobuf header) of
    /// `geometry`'s coordinates. Informational; burning/stat routines take explicit CRS mappings.
    pub srid: Option<u32>,
}

impl ZoneFeature {
    /// Feature with the given geometry and no id or properties.
    pub fn new(geometry: ZoneGeometry) -> Self {
        Self {
            id: None,
            properties: BTreeMap::new(),
            geometry,
            srid: None,
        }
    }

    /// Builder: attach a source spatial reference id.
    #[must_use]
    pub fn with_srid(mut self, srid: u32) -> Self {
        self.srid = Some(srid);
        self
    }

    /// Builder: attach a property.
    #[must_use]
    pub fn with_property(mut self, key: impl Into<String>, value: ZoneValue) -> Self {
        self.properties.insert(key.into(), value);
        self
    }
}
