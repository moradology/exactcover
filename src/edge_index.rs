//! Y-bucketed spatial edge index for fast, random-access, zero-allocation strip and tile coverage.

use crate::coverage::ring_signed_area;
use crate::polygon::Polygon;

/// Minimum number of oriented edges in a polygon before building a CSR y-bucket index.
/// Smaller polygons scan their flat pre-oriented edge slice directly.
const BUCKET_THRESHOLD: usize = 64;

/// Maximum bucket span (`b_end - b_start`) for an edge to be stored in per-bucket CSR lists.
/// Edges spanning more than `MAX_BUCKET_SPAN + 1` buckets go into the separate `tall` list so
/// long vertical/diagonal edges are never replicated across many buckets.
const MAX_BUCKET_SPAN: usize = 2;

/// Maximum number of y-buckets per polygon, capping metadata size on very tall grids.
const MAX_BUCKETS: usize = 4096;

/// A single pre-oriented, finite, non-horizontal polygon edge `[x0, y0] -> [x1, y1]` in pixel space.
#[derive(Debug, Clone, Copy)]
struct IndexedEdge {
    p0: [f64; 2],
    p1: [f64; 2],
}

/// Spatial y-bucket acceleration structure for one polygon's edges.
#[derive(Debug, Clone)]
enum EdgeBuckets {
    /// Small polygon: scan `edges` linearly (no bucket metadata overhead).
    Flat,
    /// Compressed sparse row (CSR) y-buckets of height `1 << band_shift` rows starting at
    /// `y_origin`. Every bucket slice and `tall` are stored in strictly ascending canonical
    /// edge-index order.
    Bucketed {
        y_origin: i64,
        y_end: i64,
        band_shift: u32,
        num_buckets: usize,
        offsets: Vec<u32>,
        bucket_edges: Vec<u32>,
        tall: Vec<u32>,
    },
}

/// Pre-oriented, finite-filtered edges and optional y-bucket index for a single polygon.
#[derive(Debug, Clone)]
pub(crate) struct IndexedPolygon {
    edges: Vec<IndexedEdge>,
    y_min: f64,
    y_max: f64,
    x_min: f64,
    buckets: EdgeBuckets,
}

impl IndexedPolygon {
    fn build(poly: &Polygon, grid_height: usize) -> Option<Self> {
        if !poly.iter().any(|ring| ring.len() >= 3) {
            return None;
        }
        let est_edges: usize = poly.iter().map(Vec::len).sum();
        let mut edges = Vec::with_capacity(est_edges);
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut x_min = f64::INFINITY;

        for (ring_idx, ring) in poly.iter().enumerate() {
            if ring.len() < 3 {
                continue;
            }
            // Mirror `rasterize_polygons_into` exactly: filter non-finite vertices so the ring
            // remains closed, then orient exterior rings CCW (sa > 0) and holes CW (sa < 0).
            let finite_ring: Vec<[f64; 2]>;
            let eff_ring: &[[f64; 2]] = if ring.iter().all(|&[x, y]| x.is_finite() && y.is_finite())
            {
                ring
            } else {
                finite_ring = ring
                    .iter()
                    .copied()
                    .filter(|&[x, y]| x.is_finite() && y.is_finite())
                    .collect();
                if finite_ring.len() < 3 {
                    continue;
                }
                &finite_ring
            };
            let sa = ring_signed_area(eff_ring);
            // An overflowing exact sum still has the correct orientation.
            if sa.is_nan() || sa == 0.0 {
                continue;
            }
            let need_reverse = if ring_idx == 0 { sa < 0.0 } else { sa > 0.0 };
            let n = eff_ring.len();
            for i in 0..n {
                let (p0, p1) = if need_reverse {
                    (eff_ring[(i + 1) % n], eff_ring[i])
                } else {
                    (eff_ring[i], eff_ring[(i + 1) % n])
                };
                // Horizontal edges produce `dy_total == 0.0` and return immediately in
                // `accumulate_edge_exact`.
                if p1[1] - p0[1] == 0.0 {
                    continue;
                }
                let ey_min = p0[1].min(p1[1]);
                let ey_max = p0[1].max(p1[1]);
                // Windows have `row0: usize >= 0`, so edges entirely at or above `y = 0` can
                // never overlap any valid `Window`.
                if ey_max <= 0.0 {
                    continue;
                }
                y_min = y_min.min(ey_min);
                y_max = y_max.max(ey_max);
                x_min = x_min.min(p0[0].min(p1[0]));
                edges.push(IndexedEdge { p0, p1 });
            }
        }

        if edges.is_empty() {
            return None;
        }

        let buckets = build_buckets(&edges, y_min, y_max, grid_height);
        Some(Self {
            edges,
            y_min,
            y_max,
            x_min,
            buckets,
        })
    }

    /// Quick bounding-box check: returns `false` only when no edge in this polygon can contribute
    /// to `[c0..c1) × [r0..r1)`.
    ///
    /// Edges to the left of `c0` still contribute to `run_delta` at column 0 of the window, so
    /// this intentionally does not reject on `x_max <= c0`.
    #[inline]
    pub(crate) fn may_overlap(&self, c1: i64, r0: i64, r1: i64) -> bool {
        if self.y_max <= r0 as f64 || self.y_min >= r1 as f64 {
            return false;
        }
        if self.x_min >= (c1 as f64) + 1.0 {
            return false;
        }
        true
    }

    /// Window-relative row span `[lo, hi)` (clamped to `[0, r1 - r0)`) that edges of this polygon
    /// can touch. Rows outside it receive no `area` / `run_delta` writes and need no scan.
    #[inline]
    pub(crate) fn row_span(&self, r0: i64, r1: i64) -> (usize, usize) {
        let h = (r1 - r0).max(0);
        let lo = ((self.y_min.floor() - r0 as f64).max(0.0) as i64).min(h);
        // One spare row guards against float rounding at the bottom edge.
        let hi = ((self.y_max.ceil() - r0 as f64 + 1.0).max(0.0) as i64).min(h);
        (lo as usize, hi.max(lo) as usize)
    }

    /// Visit every edge overlapping rows `[r0, r1)` in **exact canonical order** (identical to
    /// `rasterize_polygons_into`), preserving bit-identical floating-point accumulation.
    #[inline]
    pub(crate) fn visit_edges_in_rows(
        &self,
        r0: i64,
        r1: i64,
        active_edges: &mut Vec<u32>,
        mut visit: impl FnMut([f64; 2], [f64; 2]),
    ) {
        let r0_f = r0 as f64;
        let r1_f = r1 as f64;
        match &self.buckets {
            EdgeBuckets::Flat => {
                for e in &self.edges {
                    let ey_min = e.p0[1].min(e.p1[1]);
                    let ey_max = e.p0[1].max(e.p1[1]);
                    if ey_max > r0_f && ey_min < r1_f {
                        visit(e.p0, e.p1);
                    }
                }
            }
            EdgeBuckets::Bucketed {
                y_origin,
                y_end,
                band_shift,
                num_buckets,
                offsets,
                bucket_edges,
                tall,
            } => {
                let qr0 = r0.max(*y_origin);
                let qr1_inc = (r1 - 1).min(*y_end - 1);
                if qr0 > qr1_inc {
                    for &eid in tall {
                        let e = self.edges[eid as usize];
                        let ey_min = e.p0[1].min(e.p1[1]);
                        let ey_max = e.p0[1].max(e.p1[1]);
                        if ey_max > r0_f && ey_min < r1_f {
                            visit(e.p0, e.p1);
                        }
                    }
                    return;
                }

                let qb0 = (((qr0 - *y_origin) as usize) >> *band_shift).min(*num_buckets - 1);
                let qb1 = (((qr1_inc - *y_origin) as usize) >> *band_shift).min(*num_buckets - 1);

                if qb0 == qb1 {
                    // Single-bucket fast path: `b_slice` and `tall` are strictly sorted and
                    // disjoint, so a two-pointer merge visits every overlapping edge in exact
                    // canonical order with zero sorting and zero writes to `active_edges`.
                    let b_slice = &bucket_edges[offsets[qb0] as usize..offsets[qb0 + 1] as usize];
                    if tall.is_empty() {
                        for &eid in b_slice {
                            let e = self.edges[eid as usize];
                            let ey_min = e.p0[1].min(e.p1[1]);
                            let ey_max = e.p0[1].max(e.p1[1]);
                            if ey_max > r0_f && ey_min < r1_f {
                                visit(e.p0, e.p1);
                            }
                        }
                    } else {
                        let mut bi = 0usize;
                        let mut ti = 0usize;
                        while bi < b_slice.len() && ti < tall.len() {
                            let b_eid = b_slice[bi];
                            let t_eid = tall[ti];
                            let eid = if b_eid < t_eid {
                                bi += 1;
                                b_eid
                            } else {
                                ti += 1;
                                t_eid
                            };
                            let e = self.edges[eid as usize];
                            let ey_min = e.p0[1].min(e.p1[1]);
                            let ey_max = e.p0[1].max(e.p1[1]);
                            if ey_max > r0_f && ey_min < r1_f {
                                visit(e.p0, e.p1);
                            }
                        }
                        for &eid in &b_slice[bi..] {
                            let e = self.edges[eid as usize];
                            let ey_min = e.p0[1].min(e.p1[1]);
                            let ey_max = e.p0[1].max(e.p1[1]);
                            if ey_max > r0_f && ey_min < r1_f {
                                visit(e.p0, e.p1);
                            }
                        }
                        for &eid in &tall[ti..] {
                            let e = self.edges[eid as usize];
                            let ey_min = e.p0[1].min(e.p1[1]);
                            let ey_max = e.p0[1].max(e.p1[1]);
                            if ey_max > r0_f && ey_min < r1_f {
                                visit(e.p0, e.p1);
                            }
                        }
                    }
                    return;
                }

                // Wide query covering at least half of the polygon's buckets: linear scan avoids
                // collecting/sorting/deduplicating edge IDs altogether.
                if (qb1 - qb0 + 1) * 2 >= *num_buckets {
                    for e in &self.edges {
                        let ey_min = e.p0[1].min(e.p1[1]);
                        let ey_max = e.p0[1].max(e.p1[1]);
                        if ey_max > r0_f && ey_min < r1_f {
                            visit(e.p0, e.p1);
                        }
                    }
                    return;
                }

                // Multi-bucket query (e.g. unaligned strip or tile): collect overlapping edge IDs
                // into the reusable `active_edges` buffer, sort and dedup to preserve exact
                // canonical order without double-counting edges that straddle bucket boundaries.
                active_edges.clear();
                for b in qb0..=qb1 {
                    let b_slice = &bucket_edges[offsets[b] as usize..offsets[b + 1] as usize];
                    for &eid in b_slice {
                        let e = self.edges[eid as usize];
                        let ey_min = e.p0[1].min(e.p1[1]);
                        let ey_max = e.p0[1].max(e.p1[1]);
                        if ey_max > r0_f && ey_min < r1_f {
                            active_edges.push(eid);
                        }
                    }
                }
                for &eid in tall {
                    let e = self.edges[eid as usize];
                    let ey_min = e.p0[1].min(e.p1[1]);
                    let ey_max = e.p0[1].max(e.p1[1]);
                    if ey_max > r0_f && ey_min < r1_f {
                        active_edges.push(eid);
                    }
                }
                active_edges.sort_unstable();
                active_edges.dedup();
                for &eid in active_edges.iter() {
                    let e = self.edges[eid as usize];
                    visit(e.p0, e.p1);
                }
            }
        }
    }
}

fn build_buckets(edges: &[IndexedEdge], y_min: f64, y_max: f64, grid_height: usize) -> EdgeBuckets {
    if edges.len() < BUCKET_THRESHOLD || edges.len() > u32::MAX as usize || grid_height == 0 {
        return EdgeBuckets::Flat;
    }
    let y_lo_f = y_min.floor().max(0.0);
    let y_hi_f = y_max.ceil().min(grid_height as f64);
    if !(y_lo_f.is_finite() && y_hi_f.is_finite() && y_hi_f > y_lo_f) {
        return EdgeBuckets::Flat;
    }
    let y_lo_raw = y_lo_f as i64;
    let y_hi_raw = y_hi_f as i64;
    let raw_span = (y_hi_raw - y_lo_raw) as usize;
    let mut band_shift = 4u32; // 16 rows per bucket
    while (raw_span >> band_shift) >= MAX_BUCKETS && band_shift < 30 {
        band_shift += 1;
    }
    let band_h = 1i64 << band_shift;
    // Align `y_origin` down to a multiple of `band_h` so standard aligned strips
    // (`[0, 16)`, `[16, 32)`, ...) map to a single bucket.
    let y_origin = y_lo_raw & !(band_h - 1);
    let num_buckets = ((y_hi_raw - y_origin) as usize)
        .div_ceil(band_h as usize)
        .max(1);
    if num_buckets <= 1 {
        return EdgeBuckets::Flat;
    }
    let y_end = y_origin + (num_buckets as i64) * band_h;
    let y_origin_f = y_origin as f64;
    let y_end_f = y_end as f64;

    let classify = |e: &IndexedEdge| -> Option<(usize, usize)> {
        let ey_min = e.p0[1].min(e.p1[1]);
        let ey_max = e.p0[1].max(e.p1[1]);
        if ey_min >= y_origin_f && ey_max <= y_end_f {
            let lo_row = ey_min.floor() as i64;
            let hi_row = ((ey_max.ceil() as i64) - 1).max(lo_row);
            let b_start = ((lo_row - y_origin) as usize) >> band_shift;
            let b_end = (((hi_row - y_origin) as usize) >> band_shift).min(num_buckets - 1);
            if b_end - b_start <= MAX_BUCKET_SPAN {
                return Some((b_start, b_end));
            }
        }
        None
    };

    // Pass 1: count entries per bucket and tall edges.
    let mut counts = vec![0u32; num_buckets];
    let mut tall_count = 0usize;
    let mut total_entries = 0usize;
    for e in edges {
        if let Some((b_start, b_end)) = classify(e) {
            for c in &mut counts[b_start..=b_end] {
                *c += 1;
            }
            total_entries += b_end - b_start + 1;
        } else {
            tall_count += 1;
        }
    }
    if total_entries > u32::MAX as usize {
        return EdgeBuckets::Flat;
    }

    let mut offsets = Vec::with_capacity(num_buckets + 1);
    let mut acc = 0u32;
    offsets.push(0);
    for c in counts {
        acc += c;
        offsets.push(acc);
    }

    // Pass 2: scatter canonical edge IDs into CSR buckets and `tall`.
    let mut bucket_edges = vec![0u32; total_entries];
    let mut cursor = offsets[..num_buckets].to_vec();
    let mut tall = Vec::with_capacity(tall_count);
    for (idx, e) in edges.iter().enumerate() {
        let eid = idx as u32;
        if let Some((b_start, b_end)) = classify(e) {
            for cur in &mut cursor[b_start..=b_end] {
                bucket_edges[*cur as usize] = eid;
                *cur += 1;
            }
        } else {
            tall.push(eid);
        }
    }

    EdgeBuckets::Bucketed {
        y_origin,
        y_end,
        band_shift,
        num_buckets,
        offsets,
        bucket_edges,
        tall,
    }
}

/// Pre-oriented spatial edge index across all polygons of a [`crate::ProjectedMask`].
#[derive(Debug, Clone)]
pub(crate) struct EdgeIndex {
    polygons: Vec<IndexedPolygon>,
}

impl EdgeIndex {
    pub(crate) fn build(polys_px: &[Polygon], grid_height: usize) -> Self {
        let polygons = polys_px
            .iter()
            .filter_map(|poly| IndexedPolygon::build(poly, grid_height))
            .collect();
        Self { polygons }
    }

    #[inline]
    pub(crate) fn polygons(&self) -> &[IndexedPolygon] {
        &self.polygons
    }
}
