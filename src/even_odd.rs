//! Convert a crossed ring to an equivalent signed boundary once, before indexing.
//! Keeping one boundary per input ring preserves the exterior/hole convention.
use crate::polygon::{Polygon, Ring};
use std::borrow::Cow;
type Pt = [f64; 2];

pub(crate) fn polygons(input: &[Polygon]) -> Cow<'_, [Polygon]> {
    let mut out = Cow::Borrowed(input);
    for (i, poly) in input.iter().enumerate() {
        for (j, ring) in poly.iter().enumerate() {
            if let Some(fixed) = repair(ring) {
                out.to_mut()[i][j] = fixed;
            }
        }
    }
    out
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

// Each chain is monotone on both axes, so its endpoints bound every
// subchain. Sweep chains by x, descending only into overlapping boxes.
#[derive(Clone, Copy)]
struct Chain(usize, usize);

fn sweep(ring: &[Pt], mut check: impl FnMut(usize, usize)) {
    let point = |i: usize| ring[if i == ring.len() { 0 } else { i }];
    let direction = |i: usize| {
        let (a, b) = (point(i), point(i + 1));
        (a[0] < b[0], a[1] < b[1])
    };
    let mut chains = Vec::new();
    let mut start = 0;
    for end in 1..=ring.len() {
        if end == ring.len() || direction(end) != direction(start) {
            let (x, u) = (point(start)[0], point(end)[0]);
            chains.push((x.min(u), x.max(u), Chain(start, end)));
            start = end;
        }
    }
    chains.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut active = Vec::new();
    for (left, right, chain) in chains {
        active.retain(|&(end, other)| {
            if end < left {
                return false;
            }
            compare(chain, other, &point, &mut check);
            true
        });
        active.push((right, chain));
    }
}

fn compare(a: Chain, b: Chain, point: &impl Fn(usize) -> Pt, check: &mut impl FnMut(usize, usize)) {
    let (p, q, r, s) = (point(a.0), point(a.1), point(b.0), point(b.1));
    for k in 0..2 {
        if p[k].max(q[k]) < r[k].min(s[k]) || r[k].max(s[k]) < p[k].min(q[k]) {
            return;
        }
    }
    let (long, short) = if a.1 - a.0 > b.1 - b.0 {
        (a, b)
    } else {
        (b, a)
    };
    if long.1 - long.0 == 1 {
        check(a.0, b.0);
    } else {
        let mid = long.0 + (long.1 - long.0) / 2;
        compare(Chain(long.0, mid), short, point, check);
        compare(Chain(mid, long.1), short, point, check);
    }
}

pub(crate) fn repair(input: &[Pt]) -> Option<Ring> {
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
    let mut check = |i: usize, j: usize| {
        let diff = i.abs_diff(j);
        if diff == 1 || diff == n - 1 {
            return;
        }
        let (a, b) = edge(i);
        let (c, d) = edge(j);
        if let Some(y) = intersection(a, b, c, d) {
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
    // Between consecutive vertex/crossing heights, the left-to-right edge
    // order is fixed. Pair by parity and integrate each trapezoid positively.
    levels.extend(ring.iter().map(|p| p[1]));
    levels.sort_unstable_by(f64::total_cmp);
    levels.dedup();
    let mut edges: Vec<_> = (0..n)
        .map(edge)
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
        for span in spans.chunks_exact(2) {
            let [(l, u), (r, v)] = [span[0], span[1]];
            if l == r && u == v {
                continue;
            }
            // Retrace the connector so it contributes zero to Green's integral.
            let start = [l, bottom];
            let anchor = out.first().copied().unwrap_or(start);
            out.extend([start, [r, bottom], [v, top], [u, top], start, anchor]);
        }
    }
    Some(out)
}

pub(crate) fn polygon(input: &[Ring]) -> Cow<'_, [Ring]> {
    let mut out = Cow::Borrowed(input);
    for (j, ring) in input.iter().enumerate() {
        if let Some(fixed) = repair(ring) {
            out.to_mut()[j] = fixed;
        }
    }
    out
}
