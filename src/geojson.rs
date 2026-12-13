//! Strict streaming GeoJSON (RFC 7946) geometry walker with bounded recursion.

use std::fmt;

use serde_json::Value;

/// RFC 7946 GeoJSON geometry kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeoJsonKind {
    Point,
    MultiPoint,
    LineString,
    MultiLineString,
    Polygon,
    MultiPolygon,
    GeometryCollection,
}

/// Depth and leaf-count limits for GeoJSON `GeometryCollection` traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GeoJsonLimits {
    /// Maximum node depth (root geometry is depth `0`).
    pub(crate) max_node_depth: usize,
    /// Optional maximum `GeometryCollection` nesting level (`depth >= limit` rejects even empty
    /// collections).
    pub(crate) max_collection_levels: Option<usize>,
    /// Optional maximum flattened leaf count across all roots and pending `GeometryCollection`
    /// children.
    pub(crate) max_leaves: Option<usize>,
}

/// Structured error returned by [`walk_geojson`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GeoJsonError {
    /// Malformed or unsupported GeoJSON input.
    Invalid(String),
    /// A nesting-depth or geometry-count complexity cap was exceeded.
    LimitExceeded { what: &'static str, limit: usize },
}

impl fmt::Display for GeoJsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => f.write_str(msg),
            Self::LimitExceeded { what, limit } => {
                write!(f, "{what} exceeds the limit of {limit}")
            }
        }
    }
}

impl std::error::Error for GeoJsonError {}

/// Streaming callback interface for [`walk_geojson`].
pub(crate) trait GeoJsonVisitor {
    /// Error type returned by visitor callbacks; must accept walker [`GeoJsonError`]s.
    type Error: From<GeoJsonError>;

    /// Invoked when entering a geometry.
    ///
    /// `count` is the immediate child count (`1` for `Point`, raw coordinate count for
    /// `MultiPoint`/`LineString`, ring count for `Polygon`, child geometry count for
    /// `MultiLineString`/`MultiPolygon`/`GeometryCollection`).
    fn begin_geometry(&mut self, _kind: GeoJsonKind, _count: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked before each ring of a `Polygon`, with the raw coordinate array length `len`.
    fn begin_ring(&mut self, _len: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked for each validated 2D `[x, y]` coordinate.
    fn on_xy(&mut self, _xy: [f64; 2]) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked when leaving a geometry started with [`Self::begin_geometry`].
    fn end_geometry(&mut self, _kind: GeoJsonKind) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Walk one or more root GeoJSON geometries under a shared depth and leaf budget.
pub(crate) fn walk_geojson<'a, V: GeoJsonVisitor>(
    mut roots: impl ExactSizeIterator<Item = &'a Value>,
    limits: GeoJsonLimits,
    visitor: &mut V,
) -> Result<(), V::Error> {
    if let Some(max_leaves) = limits.max_leaves
        && roots.len() > max_leaves
    {
        return Err(GeoJsonError::LimitExceeded {
            what: "GeoJSON geometry count",
            limit: max_leaves,
        }
        .into());
    }

    let mut stack: Vec<(std::slice::Iter<'a, Value>, usize)> = Vec::new();
    let mut pending_nodes = roots.len();
    let mut seen_leaves = 0usize;
    let charge_leaf = |seen: &mut usize| -> Result<(), V::Error> {
        *seen = seen.saturating_add(1);
        if let Some(max_leaves) = limits.max_leaves
            && *seen > max_leaves
        {
            return Err(GeoJsonError::LimitExceeded {
                what: "GeoJSON geometry count",
                limit: max_leaves,
            }
            .into());
        }
        Ok(())
    };

    loop {
        let (val, depth) = if let Some((iter, depth)) = stack.last_mut() {
            if let Some(child) = iter.next() {
                pending_nodes = pending_nodes.saturating_sub(1);
                (child, *depth)
            } else {
                stack.pop();
                visitor.end_geometry(GeoJsonKind::GeometryCollection)?;
                continue;
            }
        } else if let Some(root) = roots.next() {
            pending_nodes = pending_nodes.saturating_sub(1);
            (root, 0)
        } else {
            break;
        };

        if depth > limits.max_node_depth {
            return Err(GeoJsonError::LimitExceeded {
                what: "GeoJSON GeometryCollection nesting depth",
                limit: limits.max_node_depth,
            }
            .into());
        }

        let Some(gtype) = val
            .as_object()
            .and_then(|obj| obj.get("type"))
            .and_then(Value::as_str)
        else {
            return Err(GeoJsonError::Invalid("GeoJSON missing geometry.type".into()).into());
        };

        if gtype == "GeometryCollection" {
            if let Some(max_levels) = limits.max_collection_levels
                && depth >= max_levels
            {
                return Err(GeoJsonError::LimitExceeded {
                    what: "GeoJSON GeometryCollection nesting depth",
                    limit: max_levels,
                }
                .into());
            }
            let Some(children) = val.get("geometries").and_then(Value::as_array) else {
                return Err(GeoJsonError::Invalid(
                    "GeoJSON GeometryCollection missing geometries array".into(),
                )
                .into());
            };
            if let Some(max_leaves) = limits.max_leaves
                && seen_leaves
                    .saturating_add(pending_nodes)
                    .saturating_add(children.len())
                    > max_leaves
            {
                return Err(GeoJsonError::LimitExceeded {
                    what: "GeoJSON geometry count",
                    limit: max_leaves,
                }
                .into());
            }
            visitor.begin_geometry(GeoJsonKind::GeometryCollection, children.len())?;
            stack.push((children.iter(), depth + 1));
            pending_nodes = pending_nodes.saturating_add(children.len());
            continue;
        }

        charge_leaf(&mut seen_leaves)?;

        let Some(coords) = val.get("coordinates") else {
            return Err(GeoJsonError::Invalid("GeoJSON missing coordinates".into()).into());
        };

        walk_leaf(gtype, coords, visitor)?;
    }

    Ok(())
}

fn parse_xy(pt: &Value) -> Result<[f64; 2], GeoJsonError> {
    let p = pt
        .as_array()
        .ok_or_else(|| GeoJsonError::Invalid("invalid GeoJSON coord".into()))?;
    if p.len() < 2 {
        return Err(GeoJsonError::Invalid("coord needs [lon, lat]".into()));
    }
    let (Some(x), Some(y)) = (p[0].as_f64(), p[1].as_f64()) else {
        return Err(GeoJsonError::Invalid(
            "GeoJSON coordinates must be numeric".into(),
        ));
    };
    if !x.is_finite() || !y.is_finite() {
        return Err(GeoJsonError::Invalid(
            "GeoJSON coordinates must be finite".into(),
        ));
    }
    Ok([x, y])
}

fn emit_xy_slice<V: GeoJsonVisitor>(pts: &[Value], visitor: &mut V) -> Result<(), V::Error> {
    for pt in pts {
        visitor.on_xy(parse_xy(pt)?)?;
    }
    Ok(())
}

fn require_array<'a>(value: &'a Value, msg: &'static str) -> Result<&'a [Value], GeoJsonError> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| GeoJsonError::Invalid(msg.into()))
}

fn walk_rings<V: GeoJsonVisitor>(rings: &[Value], visitor: &mut V) -> Result<(), V::Error> {
    visitor.begin_geometry(GeoJsonKind::Polygon, rings.len())?;
    for ring in rings {
        let pts = require_array(ring, "invalid GeoJSON coordinate array")?;
        visitor.begin_ring(pts.len())?;
        emit_xy_slice(pts, visitor)?;
    }
    visitor.end_geometry(GeoJsonKind::Polygon)
}

fn walk_leaf<V: GeoJsonVisitor>(
    gtype: &str,
    coords: &Value,
    visitor: &mut V,
) -> Result<(), V::Error> {
    match gtype {
        "Point" => {
            let xy = parse_xy(coords)?;
            visitor.begin_geometry(GeoJsonKind::Point, 1)?;
            visitor.on_xy(xy)?;
            visitor.end_geometry(GeoJsonKind::Point)
        }
        "MultiPoint" => {
            let pts = require_array(coords, "invalid MultiPoint coords")?;
            visitor.begin_geometry(GeoJsonKind::MultiPoint, pts.len())?;
            emit_xy_slice(pts, visitor)?;
            visitor.end_geometry(GeoJsonKind::MultiPoint)
        }
        "LineString" => {
            let pts = require_array(coords, "invalid GeoJSON coordinate array")?;
            visitor.begin_geometry(GeoJsonKind::LineString, pts.len())?;
            emit_xy_slice(pts, visitor)?;
            visitor.end_geometry(GeoJsonKind::LineString)
        }
        "MultiLineString" => {
            let lines = require_array(coords, "invalid MultiLineString coords")?;
            visitor.begin_geometry(GeoJsonKind::MultiLineString, lines.len())?;
            for line in lines {
                let pts = require_array(line, "invalid GeoJSON coordinate array")?;
                visitor.begin_geometry(GeoJsonKind::LineString, pts.len())?;
                emit_xy_slice(pts, visitor)?;
                visitor.end_geometry(GeoJsonKind::LineString)?;
            }
            visitor.end_geometry(GeoJsonKind::MultiLineString)
        }
        "Polygon" => {
            let rings = require_array(coords, "invalid Polygon coords")?;
            walk_rings(rings, visitor)
        }
        "MultiPolygon" => {
            let polys = require_array(coords, "invalid MultiPolygon coords")?;
            visitor.begin_geometry(GeoJsonKind::MultiPolygon, polys.len())?;
            for poly in polys {
                let rings = require_array(poly, "invalid polygon")?;
                walk_rings(rings, visitor)?;
            }
            visitor.end_geometry(GeoJsonKind::MultiPolygon)
        }
        other => Err(
            GeoJsonError::Invalid(format!("unsupported GeoJSON geometry type '{other}'")).into(),
        ),
    }
}
