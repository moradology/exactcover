//! Sutherland–Hodgman ring clipping against an axis-aligned rectangle.

#[derive(Clone, Copy)]
enum ClipEdge {
    Left(f64),
    Right(f64),
    Top(f64),
    Bottom(f64),
}

impl ClipEdge {
    #[inline]
    fn inside(self, p: [f64; 2]) -> bool {
        match self {
            Self::Left(x) => p[0] >= x,
            Self::Right(x) => p[0] <= x,
            Self::Top(y) => p[1] >= y,
            Self::Bottom(y) => p[1] <= y,
        }
    }

    #[inline]
    fn intersect(self, a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Left(x) | Self::Right(x) => {
                let dx = b[0] - a[0];
                let t = if dx.abs() <= 1e-30 {
                    0.5
                } else {
                    ((x - a[0]) / dx).clamp(0.0, 1.0)
                };
                [x, a[1] + t * (b[1] - a[1])]
            }
            Self::Top(y) | Self::Bottom(y) => {
                let dy = b[1] - a[1];
                let t = if dy.abs() <= 1e-30 {
                    0.5
                } else {
                    ((y - a[1]) / dy).clamp(0.0, 1.0)
                };
                [a[0] + t * (b[0] - a[0]), y]
            }
        }
    }
}

/// Sutherland-Hodgman polygon ring clipper against `[min_x, min_y, max_x, max_y]`.
/// Returns an open ring (without duplicate closing vertex), or empty if clipped away.
pub(crate) fn sutherland_hodgman_clip_ring(
    ring: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<[f64; 2]> {
    let open_len = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if open_len < 3 {
        return Vec::new();
    }
    let mut output: Vec<[f64; 2]> = ring[..open_len].to_vec();
    for edge in [
        ClipEdge::Left(min_x),
        ClipEdge::Right(max_x),
        ClipEdge::Top(min_y),
        ClipEdge::Bottom(max_y),
    ] {
        if output.len() < 3 {
            return Vec::new();
        }
        let input = std::mem::take(&mut output);
        let Some(&last) = input.last() else {
            return Vec::new();
        };
        let mut prev = last;
        let mut prev_in = edge.inside(prev);
        for &curr in &input {
            let curr_in = edge.inside(curr);
            if curr_in {
                if !prev_in {
                    output.push(edge.intersect(prev, curr));
                }
                output.push(curr);
            } else if prev_in {
                output.push(edge.intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_square_to_window() {
        let ring = [
            [-1.0, -1.0],
            [3.0, -1.0],
            [3.0, 3.0],
            [-1.0, 3.0],
            [-1.0, -1.0],
        ];
        let out = sutherland_hodgman_clip_ring(&ring, 0.0, 0.0, 2.0, 2.0);
        let area: f64 = (0..out.len())
            .map(|i| {
                let (a, b) = (out[i], out[(i + 1) % out.len()]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum::<f64>()
            / 2.0;
        assert!((area.abs() - 4.0).abs() < 1e-12);
    }

    #[test]
    fn fully_outside_ring_is_empty() {
        let ring = [[5.0, 5.0], [6.0, 5.0], [6.0, 6.0]];
        assert!(sutherland_hodgman_clip_ring(&ring, 0.0, 0.0, 1.0, 1.0).is_empty());
    }
}
