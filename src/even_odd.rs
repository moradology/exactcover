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

/// Leading exterior pieces add coverage. All remaining pieces subtract before clamping.
#[derive(Clone, Debug)]
pub(crate) struct Normalized<'a> {
    rings: Cow<'a, [Ring]>,
    additive: usize,
}

impl AsRef<[Ring]> for Normalized<'_> {
    fn as_ref(&self) -> &[Ring] {
        &self.rings
    }
}

impl RasterPolygon for Normalized<'_> {
    fn is_hole(&self, index: usize) -> bool {
        index >= self.additive
    }
}

impl Normalized<'_> {
    pub(crate) fn repaired(&self) -> bool {
        matches!(self.rings, Cow::Owned(_))
    }
}

pub(crate) fn polygons(input: &[Polygon]) -> Vec<Normalized<'_>> {
    polygons_known(input, &[])
}

/// [`polygons`], where those that `known_simple` holds for, if it reaches that far, are known to
/// need no splitting.
pub(crate) fn polygons_known<'a>(
    input: &'a [Polygon],
    known_simple: &[bool],
) -> Vec<Normalized<'a>> {
    let known = known_simple.iter().copied().chain(std::iter::repeat(false));
    input
        .iter()
        .zip(known)
        .map(|(rings, simple)| {
            if simple {
                Normalized {
                    rings: Cow::Borrowed(rings),
                    additive: 1,
                }
            } else {
                polygon(rings)
            }
        })
        .collect()
}

pub(crate) fn owned(input: Polygon) -> Normalized<'static> {
    let (rings, additive) = fix(&input).unwrap_or((input, 1));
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
            additive: 1,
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

// Repair each ring independently so a hole stays subtractive across slab boundaries.
fn fix(input: &[Ring]) -> Option<(Polygon, usize)> {
    let (outer, holes) = input.split_first()?;
    let exterior = repair(outer);
    let inner = expand(holes, |hole| repair(hole));
    if let Some(mut parts) = exterior {
        let additive = parts.len();
        if additive > 0 {
            parts.extend(inner.into_owned().into_iter().filter_map(|mut hole| {
                hole.retain(|p| p.iter().all(|v| v.is_finite()));
                (hole.len() >= 3).then_some(hole)
            }));
        }
        Some((parts, additive))
    } else if let Cow::Owned(mut fixed) = inner {
        fixed.insert(0, outer.clone());
        Some((fixed, 1))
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
    // Where each endpoint lies against the other segment's line. An endpoint exactly on the
    // other segment is a contact.
    let sides = [
        (cross(r, sub(c, a)), c, (a, b)),
        (cross(r, sub(d, a)), d, (a, b)),
        (cross(s, sub(a, c)), a, (c, d)),
        (cross(s, sub(b, c)), b, (c, d)),
    ];
    if sides.iter().any(|side| side.0 == 0.) {
        for (side, t, (p, q)) in sides {
            if side == 0. && (0..2).all(|k| t[k] >= p[k].min(q[k]) && t[k] <= p[k].max(q[k])) {
                return Some(t[1]);
            }
        }
    }
    // Otherwise the segments cross where both parameters lie strictly inside. Their numerators
    // `(c - a) x s` and `(c - a) x r` equal, bit for bit, the side of `a` and the negated side
    // of `c` above (rounding is symmetric under negation). A rounded quotient lies in (0, 1)
    // only if the exact one does: a nonzero numerator sharing the sign of `den` and smaller in
    // magnitude, checked without dividing.
    let den = cross(r, s);
    let (t, u) = (sides[2].0, -sides[0].0);
    let inside = |q: f64| (q > 0. && q < den) || (q < 0. && q > den);
    if !(inside(t) && inside(u)) {
        return None;
    }
    let (t, u) = (t / den, u / den);
    (t > 0. && t < 1. && u > 0. && u < 1.).then(|| a[1] + t * r[1])
}

// Balanced interval tree over consecutive edge ranges. Bounding both axes
// prunes long north-south zigzags just as well as east-west ones.
#[derive(Clone, Copy)]
struct Node {
    lo: Pt,
    hi: Pt,
}

/// Calls `check(i, j)` with `i < j` for every pair of overlapping (closed) boxes, building the
/// tree in `tree`.
fn sweep_boxes(
    tree: &mut Vec<Node>,
    boxes: impl ExactSizeIterator<Item = Node>,
    mut check: impl FnMut(usize, usize),
) {
    let n = boxes.len();
    tree.clear();
    tree.reserve(2 * n);
    tree.resize_with(n, || Node {
        lo: [0.; 2],
        hi: [0.; 2],
    });
    tree.extend(boxes);
    for i in (1..n).rev() {
        let (a, b) = (&tree[2 * i], &tree[2 * i + 1]);
        tree[i] = Node {
            lo: [0, 1].map(|k| a.lo[k].min(b.lo[k])),
            hi: [0, 1].map(|k| a.hi[k].max(b.hi[k])),
        };
    }
    compare(tree, 1, 1, &mut check);
}

fn compare(tree: &[Node], i: usize, j: usize, check: &mut impl FnMut(usize, usize)) {
    let n = tree.len() / 2;
    if i == j {
        if i < n {
            compare(tree, 2 * i, 2 * i, check);
            compare(tree, 2 * i + 1, 2 * i + 1, check);
            overlapping(tree, 2 * i, 2 * i + 1, check);
        }
        return;
    }
    let (i, j) = (i.min(j), i.max(j));
    if i >= n {
        check(i - n, j - n);
    } else {
        overlapping(tree, 2 * i, j, check);
        overlapping(tree, 2 * i + 1, j, check);
    }
}

/// [`compare`] two distinct nodes whose boxes overlap.
#[inline(always)]
fn overlapping(tree: &[Node], i: usize, j: usize, check: &mut impl FnMut(usize, usize)) {
    let (a, b) = (&tree[i], &tree[j]);
    if !(a.hi[0] < b.lo[0] || b.hi[0] < a.lo[0] || a.hi[1] < b.lo[1] || b.hi[1] < a.lo[1]) {
        compare(tree, i, j, check);
    }
}

/// Proves in linear time that `intersection` reports no pair of non-adjacent edges of a ring
/// that winds once around the centre `z` of its bounding box while turning the same way at
/// every edge.
/// Each edge then sweeps its own wedge of directions from `z`, and both arcs between the wedges
/// of non-adjacent edges hold a whole wedge of a neighbour. A point at distance `r` from `z`
/// is at least `r·sin φ` (`φ ≤ π/2`) from any point `φ` away in direction, so an edge at least
/// `d` from `z` is at least `d · sin α` from every edge not adjacent to it, `α` the smaller of
/// its neighbours' wedges. `intersection` can report a crossing or a touch only for edges
/// within `18·γ4·L` of each other (`γ4 = 4u/(1 - 4u)`, `L` the sum of the sides of the ring's
/// bounding box, which bounds every coordinate difference), as long as no difference or
/// product it forms overflows or underflows: its collinear test needs the endpoint within
/// `γ3·L` of the other edge; computed crossing parameters in `(0, 1)` put a point of each edge
/// within `3·γ4·L` of the other's line, which is within `6·γ4·L` of the other edge when the
/// lines meet at 30° or more, and otherwise, because the bounding boxes overlap, so does an
/// endpoint (`5·γ4·L`, or `14·γ4·L` for lines parallel to rounding). Requiring `2^-30·L`, about
/// `10^5` times more, keeps the bound clear of the rounding in its own evaluation. Rings that
/// fail go on to [`candidate_pairs`].
fn star_shaped(ring: &[Pt]) -> bool {
    // Finite, with nonzero coordinate differences at or above 2^-202 and below 2^151: the
    // magnitude bits of every coordinate are zero or within those of 2^-150 and 2^150.
    let (tiny, huge) = (f64::powi(2., -150).to_bits(), f64::powi(2., 150).to_bits());
    let mut out_of_range = [0u64; 2];
    let (mut lo, mut hi) = (ring[0], ring[0]);
    for p in ring {
        for k in 0..2 {
            let bits = p[k].abs().to_bits();
            // Plain comparisons (`f64::min` and `max` cost more on wasm32); a NaN is out of
            // range anyway.
            (lo[k], hi[k]) = (
                if p[k] < lo[k] { p[k] } else { lo[k] },
                if p[k] > hi[k] { p[k] } else { hi[k] },
            );
            out_of_range[k] |= u64::from((bits > huge) | ((bits != 0) & (bits < tiny)));
        }
    }
    if out_of_range != [0; 2] {
        return false;
    }
    // `2^-30·L`, doubled to cover the rounding of the products that compare against it.
    let t = ((hi[0] - lo[0]) + (hi[1] - lo[1])) * f64::powi(2., -29);
    let z = [0, 1].map(|k| lo[k].midpoint(hi[k]));
    // Most rings clear the bound taking each edge's line as near to `z` as the edge; edges that
    // point at `z` (long spokes) also need the nearer end.
    match wedges::<false>(ring, z, t) {
        Some(true) => true,
        Some(false) => wedges::<true>(ring, z, t) == Some(true),
        None => false,
    }
}

/// For [`star_shaped`]: `None` unless `ring` winds once around `z` turning the same way at every
/// edge (with margins for rounding); otherwise whether every edge's distance from `z` times the
/// sine of each neighbour's wedge is at least `t`. The distance is that of the edge's line, or
/// with `ENDS` of the nearer end where the foot from `z` falls beyond it.
fn wedges<const ENDS: bool>(ring: &[Pt], z: Pt, t: f64) -> Option<bool> {
    let norm = |p: Pt| p[0].abs() + p[1].abs();
    let dot = |p: Pt, q: Pt| p[0] * q[0] + p[1] * q[1];
    // Directions in [π, 2π) form the lower half. Turning the same way by less than π per edge,
    // a ring changes half exactly twice per turn around `z`.
    let lower = |p: Pt| (p[1] < 0.) | ((p[1] == 0.) & (p[0] < 0.));
    let margin = f64::powi(2., -46);
    let last = ring[ring.len() - 1];
    let mut prev = (last, sub(last, z));
    let (mut prev_norm, mut prev_lower) = (norm(prev.1), lower(prev.1));
    let turn = cross(prev.1, sub(ring[0], z)).signum();
    // Per edge, lower bounds on its distance `d = d_num / d_den` from `z` and on the sine
    // `c / spread` of its wedge, as `[d_num, d_den, c, spread]`. Neighbouring edges `a` and
    // `b` must have `d·sin α` at least `t` both ways; comparing products needs no division.
    let apart = |a: [f64; 4], b: [f64; 4]| {
        (a[0] * b[2] >= t * a[1] * b[3]) & (b[0] * a[2] >= t * b[1] * a[3])
    };
    let (mut before, mut first) = ([0.; 4], [0.; 4]);
    let (mut changes, mut separated) = (0, true);
    for (k, &v) in ring.iter().enumerate() {
        let p = sub(v, z);
        let (p_norm, p_lower) = (norm(p), lower(p));
        let spread = prev_norm * p_norm;
        // At least the exact cross product: rounding moves it by under γ4·|p|·|q|.
        let c = turn * cross(prev.1, p) - spread * margin;
        // A vertex within `t` of `z` brings both its edges as near, which fails the test
        // anyway; failing early keeps every product below clear of underflow.
        if c <= 0. || p_norm < t {
            return None;
        }
        changes += usize::from(p_lower != prev_lower);
        let line = (c, norm(sub(v, prev.0)));
        let (d_num, d_den) = if ENDS {
            // The nearer end is the nearest point when the foot from `z` falls beyond it (the
            // dot product clears its rounding).
            let ends = margin * (prev_norm + p_norm);
            let at = |p: Pt| (p[0].abs().max(p[1].abs()), 1.);
            if dot(prev.1, sub(p, prev.1)) > ends * prev_norm {
                at(prev.1)
            } else if dot(p, sub(prev.1, p)) > ends * p_norm {
                at(p)
            } else {
                line
            }
        } else {
            line
        };
        let edge = [d_num, d_den, c, spread];
        if k == 0 {
            first = edge;
        } else {
            separated &= apart(before, edge);
        }
        before = edge;
        (prev, prev_norm, prev_lower) = ((v, p), p_norm, p_lower);
    }
    (changes == 2).then(|| separated && apart(before, first))
}

/// The contacts [`repair`] finds between non-adjacent edges: the height of each, and the vertex
/// shared by every contact so far (from the first one found).
#[derive(Default)]
struct Contacts {
    levels: Vec<f64>,
    pinch: Option<Pt>,
}

impl Contacts {
    /// Test edges `i < j` of `ring`.
    fn check(&mut self, ring: &[Pt], i: usize, j: usize) {
        let n = ring.len();
        let diff = i.abs_diff(j);
        if diff == 1 || diff == n - 1 {
            return;
        }
        let edge = |i: usize| (ring[i], ring[(i + 1) % n]);
        let (a, b) = edge(i);
        let (c, d) = edge(j);
        if let Some(y) = intersection(a, b, c, d) {
            let shared = |p: Pt| p == c || p == d;
            if self.levels.is_empty() {
                self.pinch = [a, b].into_iter().find(|&p| shared(p));
            } else {
                self.pinch = self.pinch.filter(|&p| (p == a || p == b) && shared(p));
            }
            self.levels.push(y);
        }
    }
}

/// Calls `visit` with every two edges (by their first vertices) of the closed, finite `ring` that
/// meet without adjoining, where [`repair`] would split it.
pub(crate) fn for_each_contact(ring: &[Pt], mut visit: impl FnMut(usize, usize)) {
    let ring = match ring {
        [rest @ .., last] if rest.first() == Some(last) => rest,
        _ => ring,
    };
    if ring.len() < 4 || star_shaped(ring) {
        return;
    }
    let mut found = Contacts::default();
    candidate_pairs(ring, |i, j| {
        found.check(ring, i, j);
        if found.levels.pop().is_some() {
            visit(i, j);
        }
    });
}

pub(crate) fn repair(input: &[Pt]) -> Option<Vec<Ring>> {
    let mut ring = input;
    while ring.len() > 1 && ring.first() == ring.last() {
        ring = &ring[..ring.len() - 1]
    }
    let n = ring.len();
    // Only finite rings without repeated vertices pass the star test.
    if n < 4 || star_shaped(ring) {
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
    let mut found = Contacts::default();
    if n <= 12 {
        for i in 0..n {
            for j in i + 2..n {
                found.check(ring, i, j)
            }
        }
    } else {
        // `pinch` depends on which contact comes first only through a contact joining two edges
        // with the same ends. That takes two repeated vertices, whose edges touch in at least
        // five non-adjacent pairs once the ring has seven edges, so a pinch (four contacts) is
        // the same in any order of the pairs.
        candidate_pairs(ring, |i, j| found.check(ring, i, j));
    }
    let Contacts { levels, pinch, .. } = found;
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
    Some(slabs(ring, levels))
}

/// Edges per chunk in [`candidate_pairs`].
const CHUNK: usize = 8;

/// Per chunk: its edge boxes axis by axis (low x, low y, high x, high y; empty past the last
/// edge), the directions its edges move in (bits: +x, -x, +y, -y), and the chunk tree.
#[derive(Default)]
struct ProofScratch {
    boxes: Vec<[[f64; CHUNK]; 4]>,
    moves: Vec<u8>,
    tree: Vec<Node>,
}

thread_local! {
    static PROOF_SCRATCH: std::cell::RefCell<ProofScratch> = Default::default();
}

/// Calls `visit(i, j)` (`i < j`) for every pair of edges of `ring` (closed, finite, without
/// repeated consecutive vertices) for which [`intersection`] may find a contact.
///
/// These are the pairs whose boxes overlap. The tree pairs up chunks of consecutive edges, which
/// takes less bookkeeping than pairing single edges, and two chunks with overlapping boxes
/// compare all their edge boxes at once. Along a run of edges that never reverses direction in x
/// or y, the boxes of non-adjacent edges could only meet at a repeated vertex, so such runs
/// within a chunk or across two consecutive chunks are skipped.
fn candidate_pairs(ring: &[Pt], visit: impl FnMut(usize, usize)) {
    PROOF_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        pairs_with(ring, &mut scratch, visit);
        // Keep the scratch of rings up to 2^12 edges (about 160 KB) between calls, so that of
        // larger ones never adds to the coverage planes that follow.
        if scratch.boxes.capacity() > (1 << 12) / CHUNK {
            *scratch = ProofScratch::default();
        }
    })
}

fn pairs_with(
    ring: &[Pt],
    ProofScratch { boxes, moves, tree }: &mut ProofScratch,
    mut visit: impl FnMut(usize, usize),
) {
    let n = ring.len();
    let chunks = n.div_ceil(CHUNK);
    let point = |i: usize| ring[if i >= n { i - n } else { i }];
    let empty = [
        [f64::INFINITY; CHUNK],
        [f64::INFINITY; CHUNK],
        [f64::NEG_INFINITY; CHUNK],
        [f64::NEG_INFINITY; CHUNK],
    ];
    boxes.clear();
    boxes.resize(chunks, empty);
    moves.clear();
    moves.resize(chunks, 0);
    for (e, &p) in ring.iter().enumerate() {
        let q = point(e + 1);
        let (c, t) = (e / CHUNK, e % CHUNK);
        for k in 0..2 {
            boxes[c][k][t] = p[k].min(q[k]);
            boxes[c][2 + k][t] = p[k].max(q[k]);
            moves[c] |= (u8::from(q[k] > p[k]) | u8::from(q[k] < p[k]) << 1) << (2 * k);
        }
    }
    let (boxes, moves) = (&*boxes, &*moves);
    let monotone = |m: u8| m & 0b11 != 0b11 && m & 0b1100 != 0b1100;
    let mut overlaps = |c: usize, d: usize| {
        let ([ax0, ay0, ax1, ay1], [bx0, by0, bx1, by1]) = (&boxes[c], &boxes[d]);
        for s in 0..CHUNK {
            let mut hits = 0u32;
            for t in 0..CHUNK {
                let overlap = (bx0[t] <= ax1[s])
                    & (ax0[s] <= bx1[t])
                    & (by0[t] <= ay1[s])
                    & (ay0[s] <= by1[t]);
                hits |= u32::from(overlap) << t;
            }
            if c == d {
                hits &= !0 << (s + 2);
            }
            while hits != 0 {
                visit(c * CHUNK + s, d * CHUNK + hits.trailing_zeros() as usize);
                hits &= hits - 1;
            }
        }
    };
    for (c, &m) in moves.iter().enumerate() {
        if !monotone(m) {
            overlaps(c, c);
        }
    }
    let bounds = boxes.iter().map(|b| Node {
        lo: [0, 1].map(|k| b[k].iter().fold(f64::INFINITY, |a, &v| a.min(v))),
        hi: [2, 3].map(|k| b[k].iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v))),
    });
    sweep_boxes(tree, bounds, |c, d| {
        if !(d == c + 1 && monotone(moves[c] | moves[d])) {
            overlaps(c, d);
        }
    });
}

fn slabs(ring: &[Pt], mut levels: Vec<f64>) -> Vec<Ring> {
    levels.extend(ring.iter().map(|p| p[1]));
    levels.sort_unstable_by(f64::total_cmp);
    levels.dedup();
    let mut edges: Vec<_> = ring
        .iter()
        .copied()
        .zip(ring.iter().copied().cycle().skip(1))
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
            candidate_pairs(&ring, |_, _| pairs += 1);
            assert!(pairs <= ring.len());
        }
    }

    // Thin wedges, vertices next to the centre, far offsets and copies of a vertex moved by a
    // few ulps (which `intersection` reports as touching non-adjacent edges) probe the
    // separation bound; every accepted ring must have no reported pair.
    #[test]
    fn star_shaped_rings_report_no_crossings() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut f = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut accepted = 0;
        for _ in 0..20_000 {
            let n = 4 + (f() * f() * 40.) as usize;
            let gaps: Vec<f64> = (0..n)
                .map(|_| {
                    if f() < 0.1 {
                        10f64.powf(-3. - 13. * f())
                    } else {
                        f()
                    }
                })
                .collect();
            let total: f64 = gaps.iter().sum();
            let scale = 10f64.powf(6. * f() - 3.);
            let [ox, oy] = [(); 2].map(|_| if f() < 0.5 { 0. } else { 1e6 * (f() - 0.5) });
            // Rings that wind twice must cross themselves.
            let turns = if f() < 0.1 { 2. } else { 1. };
            let mut t = f();
            let mut ring: Ring = gaps
                .iter()
                .map(|g| {
                    t += g * turns * std::f64::consts::TAU / total;
                    let r = if f() < 0.05 {
                        10f64.powf(-12. * f())
                    } else {
                        0.2 + f()
                    };
                    [ox + scale * r * t.cos(), oy + scale * r * t.sin()]
                })
                .collect();
            if f() < 0.5 {
                let i = (f() * n as f64) as usize;
                let mut p = ring[i];
                for v in &mut p {
                    for _ in 0..(f() * 7.) as usize {
                        *v = f64::from_bits(v.to_bits().wrapping_add_signed(if f() < 0.5 {
                            1
                        } else {
                            -1
                        }));
                    }
                }
                ring.insert(i + 1, p);
            }
            if f() < 0.5 {
                ring.reverse();
            }
            ring.dedup();
            if ring.len() < 4 || ring.first() == ring.last() || !star_shaped(&ring) {
                continue;
            }
            accepted += 1;
            let n = ring.len();
            for i in 0..n {
                for j in i + 2..n - usize::from(i == 0) {
                    let (a, b, c, d) = (ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n]);
                    assert_eq!(intersection(a, b, c, d), None, "{ring:?} edges {i} {j}");
                }
            }
        }
        assert!(accepted > 2_500, "{accepted}");
    }

    /// `intersection` must return what the direct formulation returns: the first endpoint lying
    /// on the other segment, else the interior crossing, else nothing.
    #[test]
    fn intersection_matches_direct_form() {
        let direct = |a: Pt, b: Pt, c: Pt, d: Pt| {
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
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for i in 0..20_000 {
            let mut point = || match i % 4 {
                0 => [(random() * 4.0).floor(), (random() * 4.0).floor()],
                1 => [random() * 1e-3, random() * 1e-3],
                2 => [1e9 + random(), -1e9 + random()],
                _ => [random() * 8.0 - 4.0, random() * 8.0 - 4.0],
            };
            let (a, b, c) = (point(), point(), point());
            // Also near-parallel and collinear second segments.
            let d = match i % 3 {
                0 => point(),
                1 => [c[0] + (b[0] - a[0]) * 0.75, c[1] + (b[1] - a[1]) * 0.75],
                _ => [c[0] + (b[0] - a[0]) * (1.0 + 1e-12), c[1] + (b[1] - a[1])],
            };
            let (x, y) = (intersection(a, b, c, d), direct(a, b, c, d));
            assert_eq!(
                x.map(f64::to_bits),
                y.map(f64::to_bits),
                "{a:?} {b:?} {c:?} {d:?}"
            );
        }
    }

    /// `candidate_pairs` must offer every non-adjacent pair `intersection` finds a contact for,
    /// on rings that zigzag, run straight, touch at vertices and cross.
    #[test]
    fn candidate_pairs_cover_every_contact() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut outcomes = [0; 3];
        for case in 0..4_000 {
            let n = 13 + (random() * 40.0) as usize;
            let grid = [1.0, 4.0, 16.0, 1e9][case % 4];
            let mut ring: Ring = Vec::with_capacity(n);
            for i in 0..n {
                let t = i as f64 / n as f64 * std::f64::consts::TAU;
                ring.push(match case % 4 {
                    0 => [(random() * grid).floor(), (random() * grid).floor()],
                    1 => {
                        let r = 10.0 + random() * grid.min(8.0);
                        [
                            (r * t.cos() * 4.0).round() / 4.0,
                            (r * t.sin() * 4.0).round() / 4.0,
                        ]
                    }
                    2 => {
                        let r = if i % 2 == 0 { 10.0 } else { 6.0 + random() };
                        [r * t.cos(), r * t.sin()]
                    }
                    _ => {
                        let [x, y] = ring.last().copied().unwrap_or_default();
                        let step = (random() * 5.0) as usize;
                        [
                            x + [1., 0., -1., 0., 1.][step],
                            y + [0., 1., 0., -1., 1.][step],
                        ]
                    }
                });
            }
            ring.dedup();
            while ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            let n = ring.len();
            if n < 13 {
                continue;
            }
            let edge = |i: usize| (ring[i], ring[(i + 1) % n]);
            let contact = |i: usize, j: usize| {
                let ((a, b), (c, d)) = (edge(i), edge(j));
                j - i != n - 1 && intersection(a, b, c, d).is_some()
            };
            let every: Vec<_> = (0..n)
                .flat_map(|i| (i + 2..n).map(move |j| (i, j)))
                .filter(|&(i, j)| contact(i, j))
                .collect();
            let mut offered = vec![];
            candidate_pairs(&ring, |i, j| {
                assert!(i < j, "{i} {j}");
                if j > i + 1 && contact(i, j) {
                    offered.push((i, j));
                }
            });
            offered.sort_unstable();
            assert_eq!(offered, every, "{ring:?}");
            outcomes[usize::from(!every.is_empty())] += 1;
            // Which contact comes first matters to `repair` only through one joining two edges
            // with the same ends, and that never comes with just the four a pinch needs.
            let same_ends = every.iter().any(|&(i, j)| {
                let ((a, b), (c, d)) = (edge(i), edge(j));
                (a, b) == (c, d) || (a, b) == (d, c)
            });
            assert!(!same_ends || every.len() >= 5, "{ring:?}");
            outcomes[2] += usize::from(same_ends);
        }
        assert!(outcomes.iter().all(|&count| count > 500), "{outcomes:?}");
    }
}
