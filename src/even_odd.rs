//! Split crossed rings into independent simple boundaries before rasterization.
use crate::polygon::{Polygon, Ring};
use std::borrow::Cow;
type Pt = [f64; 2];

pub(crate) trait RasterPolygon: AsRef<[Ring]> {
    fn is_hole(&self, index: usize) -> bool {
        index != 0
    }
}

impl RasterPolygon for Polygon {}

/// Slabs already exclude holes. Keep their rings together for one scan and clamp.
#[derive(Clone, Debug)]
pub(crate) struct Normalized<'a> {
    rings: Cow<'a, [Ring]>,
    additive: bool,
}

impl AsRef<[Ring]> for Normalized<'_> {
    fn as_ref(&self) -> &[Ring] {
        &self.rings
    }
}

impl RasterPolygon for Normalized<'_> {
    fn is_hole(&self, index: usize) -> bool {
        !self.additive && index != 0
    }
}

impl Normalized<'_> {
    pub(crate) fn repaired(&self) -> bool {
        matches!(self.rings, Cow::Owned(_))
    }
}

pub(crate) fn polygons(input: &[Polygon]) -> Vec<Normalized<'_>> {
    input.iter().map(|p| polygon(p)).collect()
}

pub(crate) fn owned(input: Polygon) -> Normalized<'static> {
    let (rings, additive) = fix(&input).unwrap_or((input, false));
    Normalized {
        rings: Cow::Owned(rings),
        additive,
    }
}

pub(crate) fn polygon(input: &[Ring]) -> Normalized<'_> {
    match fix(input) {
        Some((rings, additive)) => Normalized {
            rings: Cow::Owned(rings),
            additive,
        },
        None => Normalized {
            rings: Cow::Borrowed(input),
            additive: false,
        },
    }
}

// Borrow entirely simple inputs. Once a repair is needed, append each
// replacement in order without repeatedly shifting the remaining polygons.
fn expand<T: Clone>(input: &[T], fix: impl Fn(&T) -> Option<Vec<T>>) -> Cow<'_, [T]> {
    let mut out = None;
    for (i, item) in input.iter().enumerate() {
        if let Some(parts) = fix(item) {
            out.get_or_insert_with(|| input[..i].to_vec()).extend(parts);
        } else if let Some(items) = &mut out {
            items.push(item.clone());
        }
    }
    out.map_or(Cow::Borrowed(input), Cow::Owned)
}

// A simple exterior can keep all hole pieces in the usual subtractive slots.
// For a split exterior, pair its edges together with the holes before emitting
// additive rings: a hole may span several slabs.
fn fix(input: &[Ring]) -> Option<(Polygon, bool)> {
    let (outer, holes) = input.split_first()?;
    let exterior = repair(outer);
    let inner = expand(holes, |hole| repair(hole));
    if let Some(mut parts) = exterior {
        if !parts.is_empty() && !inner.is_empty() {
            parts.extend(inner.into_owned().into_iter().filter_map(|mut hole| {
                hole.retain(|p| p.iter().all(|v| v.is_finite()));
                (hole.len() >= 3).then_some(hole)
            }));
            parts = slabs(&parts, Vec::new());
        }
        Some((parts, true))
    } else if let Cow::Owned(mut fixed) = inner {
        fixed.insert(0, outer.clone());
        Some((fixed, false))
    } else {
        None
    }
}

fn cross([x, y]: Pt, [u, v]: Pt) -> f64 {
    x * v - y * u
}
fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

fn intersection(a: Pt, b: Pt, c: Pt, d: Pt) -> Option<f64> {
    for k in 0..2 {
        if a[k].max(b[k]) < c[k].min(d[k]) || c[k].max(d[k]) < a[k].min(b[k]) {
            return None;
        }
    }
    let r = sub(b, a);
    let s = sub(d, c);
    for (p, q, u, v) in [(a, b, c, d), (c, d, a, b)] {
        for t in [u, v] {
            if cross(sub(q, p), sub(t, p)) == 0.
                && (0..2).all(|k| t[k] >= p[k].min(q[k]) && t[k] <= p[k].max(q[k]))
            {
                return Some(t[1]);
            }
        }
    }
    let den = cross(r, s);
    let t = cross(sub(c, a), s) / den;
    let u = cross(sub(c, a), r) / den;
    (t > 0. && t < 1. && u > 0. && u < 1.).then(|| a[1] + t * r[1])
}

// Balanced interval tree over consecutive edge ranges. Bounding both axes
// prunes long north-south zigzags just as well as east-west ones.
struct Node {
    lo: Pt,
    hi: Pt,
}

fn sweep(ring: &[Pt], mut check: impl FnMut(usize, usize)) {
    let n = ring.len();
    let mut tree = Vec::with_capacity(2 * n);
    tree.resize_with(n, || Node {
        lo: [0.; 2],
        hi: [0.; 2],
    });
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        tree.push(Node {
            lo: [0, 1].map(|k| a[k].min(b[k])),
            hi: [0, 1].map(|k| a[k].max(b[k])),
        });
    }
    for i in (1..n).rev() {
        let (a, b) = (&tree[2 * i], &tree[2 * i + 1]);
        tree[i] = Node {
            lo: [0, 1].map(|k| a.lo[k].min(b.lo[k])),
            hi: [0, 1].map(|k| a.hi[k].max(b.hi[k])),
        };
    }
    compare(&tree, 1, 1, &mut check);
}

fn compare(tree: &[Node], i: usize, j: usize, check: &mut impl FnMut(usize, usize)) {
    let n = tree.len() / 2;
    if i == j {
        if i < n {
            compare(tree, 2 * i, 2 * i, check);
            compare(tree, 2 * i + 1, 2 * i + 1, check);
            compare(tree, 2 * i, 2 * i + 1, check);
        }
        return;
    }
    let (a, b) = (&tree[i], &tree[j]);
    if (0..2).any(|k| a.hi[k] < b.lo[k] || b.hi[k] < a.lo[k]) {
        return;
    }
    let (i, j) = (i.min(j), i.max(j));
    if i >= n {
        check(i - n, j - n);
    } else {
        compare(tree, 2 * i, j, check);
        compare(tree, 2 * i + 1, j, check);
    }
}

pub(crate) fn repair(input: &[Pt]) -> Option<Vec<Ring>> {
    let mut ring = input;
    while ring.len() > 1 && ring.first() == ring.last() {
        ring = &ring[..ring.len() - 1]
    }
    let n = ring.len();
    if n < 4 {
        return None;
    }
    if !ring.iter().flatten().all(|v| v.is_finite()) || ring.windows(2).any(|w| w[0] == w[1]) {
        let mut clean: Ring = ring
            .iter()
            .copied()
            .filter(|p| p.iter().all(|v| v.is_finite()))
            .collect();
        clean.dedup();
        return repair(&clean);
    }
    let edge = |i: usize| (ring[i], ring[(i + 1) % n]);
    let mut levels = Vec::new();
    let mut pinch = None;
    let mut check = |i: usize, j: usize| {
        let diff = i.abs_diff(j);
        if diff == 1 || diff == n - 1 {
            return;
        }
        let (a, b) = edge(i);
        let (c, d) = edge(j);
        if let Some(y) = intersection(a, b, c, d) {
            if levels.is_empty() {
                pinch = [a, b].into_iter().find(|&p| p == c || p == d);
            } else {
                pinch = pinch.filter(|&p| (p == a || p == b) && (p == c || p == d));
            }
            levels.push(y);
        }
    };
    if n <= 12 {
        for i in 0..n {
            for j in i + 2..n {
                check(i, j)
            }
        }
    } else {
        sweep(ring, check);
    }
    if levels.is_empty() {
        return None;
    }
    // A single repeated vertex gives four non-adjacent edge contacts.
    // Spatially separated lobes can be oriented independently, even when
    // wound oppositely. Nested lobes still need the parity sweep.
    if let Some(p) = pinch
        && levels.len() == 4
    {
        let mut visits = ring
            .iter()
            .enumerate()
            .filter_map(|(i, &q)| (p == q).then_some(i));
        if let (Some(i), Some(j), None) = (visits.next(), visits.next(), visits.next()) {
            let a = &ring[i..j];
            let b = ring[j..].iter().chain(&ring[..i]);
            let [ax0, ay0, ax1, ay1] = crate::coverage::finite_points_bounds(a)?;
            let [bx0, by0, bx1, by1] = crate::coverage::finite_points_bounds(b.clone())?;
            if ax1 <= bx0 || bx1 <= ax0 || ay1 <= by0 || by1 <= ay0 {
                return Some(vec![a.to_vec(), b.copied().collect()]);
            }
        }
    }
    // Between consecutive vertex/crossing heights, the left-to-right edge
    // order is fixed. Pair by parity and integrate each trapezoid positively.
    Some(slabs(&[ring], levels))
}

fn slabs(rings: &[impl AsRef<[Pt]>], mut levels: Vec<f64>) -> Vec<Ring> {
    levels.extend(rings.iter().flat_map(|r| r.as_ref()).map(|p| p[1]));
    levels.sort_unstable_by(f64::total_cmp);
    levels.dedup();
    let mut edges: Vec<_> = rings
        .iter()
        .flat_map(|r| {
            let r = r.as_ref();
            r.iter().copied().zip(r.iter().copied().cycle().skip(1))
        })
        .filter(|(a, b)| a[1] != b[1])
        .map(|(a, b)| if a[1] < b[1] { (a, b) } else { (b, a) })
        .collect();
    edges.sort_unstable_by(|a, b| b.0[1].total_cmp(&a.0[1]));
    let mut active: Vec<(Pt, Pt)> = vec![];
    let mut spans = vec![];
    let mut out = vec![];
    for pair in levels.windows(2) {
        let (bottom, top) = (pair[0], pair[1]);
        active.retain(|(_, b)| b[1] > bottom);
        while let Some(edge) = edges.pop_if(|(a, _)| a[1] <= bottom) {
            active.push(edge);
        }
        spans.clear();
        for &(a, b) in &active {
            let x = |y| {
                if y == b[1] {
                    b[0]
                } else {
                    a[0] + (b[0] - a[0]) * ((y - a[1]) / (b[1] - a[1]))
                }
            };
            spans.push((x(bottom), x(top)));
        }
        spans.sort_unstable_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
        for &[(l, u), (r, v)] in spans.as_chunks::<2>().0 {
            // At a crossing the two interpolations can round past each
            // other. Collapse inverted endpoints to keep each slab simple.
            let r = r.max(l);
            let v = v.max(u);
            if l == r && u == v {
                continue;
            }
            let mut piece = vec![[l, bottom], [r, bottom], [v, top], [u, top]];
            piece.dedup();
            out.push(piece);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_simple_rings() {
        for staircase in [false, true] {
            let mut ring: Ring = (0..9998)
                .map(|i| {
                    if staircase {
                        [(i / 2) as f64, ((i + 1) / 2) as f64]
                    } else {
                        [(i % 2) as f64, i as f64]
                    }
                })
                .collect();
            ring.extend([[-1., ring.last().unwrap()[1]], [-1., 0.]]);
            let start = std::time::Instant::now();
            assert!(repair(&ring).is_none());
            eprintln!("staircase={staircase} 10000 edges {:?}", start.elapsed());
            let mut pairs = 0;
            sweep(&ring, |_, _| pairs += 1);
            assert_eq!(pairs, ring.len());
        }
    }
}
