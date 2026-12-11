//! Bitset sample-grid coverage tracking for incremental footprint scanning.
//!
//! Tracks which sample points of a target area (`cols × rows`, optionally spaced evenly in
//! Web Mercator `y` rather than latitude) have been covered by successive polygonal footprints,
//! allowing callers to stop scanning once every sample is covered.

use crate::polygon::Polygon;

/// The sample points of a request: `cols` by `rows` over the bounding box of its geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleGrid {
    /// Number of sample columns.
    pub cols: u32,
    /// Number of sample rows.
    pub rows: u32,
    /// Rows are evenly spaced in Web Mercator `y`, as a map tile's are, not in latitude.
    pub mercator_rows: bool,
}

impl SampleGrid {
    /// The largest side a grid may have.
    pub const MAX_SIDE: u32 = 4096;

    /// The grid for a picture of `width` by `height` pixels: five samples a side per pixel
    /// where that fits, else three, else one. An odd count puts a sample on each pixel
    /// centre. `None` for a picture too large to sample once per pixel.
    pub fn for_image(width: u32, height: u32, mercator_rows: bool) -> Option<Self> {
        let side = width.max(height);
        if width == 0 || height == 0 {
            return None;
        }
        let factor = [5u32, 3, 1]
            .into_iter()
            .find(|f| side.saturating_mul(*f) <= Self::MAX_SIDE)?;
        Some(Self {
            cols: width * factor,
            rows: height * factor,
            mercator_rows,
        })
    }
}

/// The samples of a request and which of them a footprint has covered so far.
#[derive(Debug)]
pub struct SampleCoverage {
    cols: usize,
    words_per_row: usize,
    west: f64,
    /// Width of a column in degrees.
    dx: f64,
    /// Latitude of each row's samples, north to south.
    row_lat: Vec<f64>,
    /// Samples of the request no footprint holds yet.
    open: Vec<u64>,
    scratch: Vec<u64>,
    crossings: Vec<f64>,
    remaining: usize,
}

impl SampleCoverage {
    /// `None` when the area holds no sample: it is empty, or thinner than the grid.
    pub fn new(area: &[Polygon], grid: SampleGrid) -> Option<Self> {
        let points = || area.iter().flatten().flatten();
        let fold = |f: fn(f64, f64) -> f64, pick: fn(&[f64; 2]) -> f64, start: f64| {
            points().map(pick).fold(start, f)
        };
        let west = fold(f64::min, |p| p[0], f64::INFINITY);
        let east = fold(f64::max, |p| p[0], f64::NEG_INFINITY);
        let south = fold(f64::min, |p| p[1], f64::INFINITY);
        let north = fold(f64::max, |p| p[1], f64::NEG_INFINITY);
        let (cols, rows) = (grid.cols as usize, grid.rows as usize);
        let sized = cols > 0
            && rows > 0
            && grid.cols <= SampleGrid::MAX_SIDE
            && grid.rows <= SampleGrid::MAX_SIDE;
        // An empty area leaves the bounds infinite, and the comparisons false.
        let bounded = east > west
            && north > south
            && [west, east, south, north].iter().all(|v| v.is_finite());
        if !(sized && bounded) {
            return None;
        }
        let mercator_y = |lat: f64| {
            (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0)
                .tan()
                .ln()
        };
        let (top, bottom) = (mercator_y(north), mercator_y(south));
        let row_lat: Vec<f64> = if grid.mercator_rows && top.is_finite() && bottom.is_finite() {
            (0..rows)
                .map(|r| {
                    let y = top - (r as f64 + 0.5) * (top - bottom) / rows as f64;
                    (2.0 * y.exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees()
                })
                .collect()
        } else {
            (0..rows)
                .map(|r| north - (r as f64 + 0.5) * (north - south) / rows as f64)
                .collect()
        };
        let words_per_row = cols.div_ceil(64);
        let mut this = Self {
            cols,
            words_per_row,
            west,
            dx: (east - west) / cols as f64,
            row_lat,
            open: vec![0; words_per_row * rows],
            scratch: vec![0; words_per_row * rows],
            crossings: Vec::new(),
            remaining: 0,
        };
        // The request's own samples: all of them for a box, else those inside its outline.
        if is_box(area, [west, south, east, north]) {
            for row in this.scratch.chunks_exact_mut(words_per_row) {
                set_bits(row, 0, cols);
            }
        } else {
            this.rasterize(area, false);
        }
        std::mem::swap(&mut this.open, &mut this.scratch);
        this.remaining = this.open.iter().map(|w| w.count_ones() as usize).sum();
        (this.remaining > 0).then_some(this)
    }

    /// Take a footprint. Returns how many samples it is the first to hold.
    pub fn add(&mut self, footprint: &[Polygon]) -> usize {
        let Some((first, last)) = self.rasterize(footprint, true) else {
            return 0;
        };
        let mut gained = 0;
        for i in first * self.words_per_row..(last + 1) * self.words_per_row {
            let fresh = self.scratch[i] & self.open[i];
            gained += fresh.count_ones() as usize;
            self.open[i] &= !fresh;
            self.scratch[i] = 0;
        }
        self.remaining -= gained;
        gained
    }

    /// Remaining uncovered samples in the grid.
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Every sample of the request is held by some footprint.
    pub fn is_full(&self) -> bool {
        self.remaining == 0
    }

    fn rasterize(&mut self, polygons: &[Polygon], only_open: bool) -> Option<(usize, usize)> {
        let rows = self.row_lat.len();
        let mut touched: Option<(usize, usize)> = None;
        for polygon in polygons {
            let lats = || polygon.iter().flatten().map(|p| p[1]);
            let lons = || polygon.iter().flatten().map(|p| p[0]);
            let top = lats().fold(f64::NEG_INFINITY, f64::max);
            let bottom = lats().fold(f64::INFINITY, f64::min);
            let left = lons().fold(f64::INFINITY, f64::min);
            let right = lons().fold(f64::NEG_INFINITY, f64::max);
            if top.is_nan() || bottom.is_nan() || top < bottom || left.is_nan() || right.is_nan() {
                continue;
            }
            let first = self.row_lat.partition_point(|lat| *lat >= top);
            let end = self.row_lat.partition_point(|lat| *lat >= bottom);
            let column = |x: f64| {
                ((x - self.west) / self.dx - 0.5)
                    .ceil()
                    .clamp(0.0, self.cols as f64) as usize
            };
            let (from, to) = (column(left), column(right));
            if from >= to {
                continue;
            }
            let words = from / 64..(to - 1) / 64 + 1;
            for row in first..end.min(rows) {
                let base = row * self.words_per_row;
                if only_open
                    && self.open[base + words.start..base + words.end]
                        .iter()
                        .all(|w| *w == 0)
                {
                    continue;
                }
                let lat = self.row_lat[row];
                self.crossings.clear();
                for ring in polygon {
                    for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                        if (a[1] <= lat) != (b[1] <= lat) {
                            self.crossings
                                .push(a[0] + (lat - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
                        }
                    }
                }
                if self.crossings.len() < 2 {
                    continue;
                }
                self.crossings.sort_unstable_by(f64::total_cmp);
                let mut wrote = false;
                #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
                for pair in self.crossings.chunks_exact(2) {
                    let (from, to) = (column(pair[0]), column(pair[1]));
                    if from < to {
                        set_bits(&mut self.scratch[base..base + self.words_per_row], from, to);
                        wrote = true;
                    }
                }
                if wrote {
                    touched = Some(match touched {
                        Some((lo, hi)) => (lo.min(row), hi.max(row)),
                        None => (row, row),
                    });
                }
            }
        }
        touched
    }
}

/// Set bits `from..to` of a row.
fn set_bits(row: &mut [u64], from: usize, to: usize) {
    let (first, last) = (from / 64, (to - 1) / 64);
    let head = !0u64 << (from % 64);
    let tail = !0u64 >> (63 - (to - 1) % 64);
    if first == last {
        row[first] |= head & tail;
    } else {
        row[first] |= head;
        row[first + 1..last].fill(!0);
        row[last] |= tail;
    }
}

/// One ring that is the box itself: four corners, sides along the axes.
fn is_box(area: &[Polygon], [west, south, east, north]: [f64; 4]) -> bool {
    let [polygon] = area else { return false };
    let [ring] = polygon.as_slice() else {
        return false;
    };
    let closed = ring.len() == 5 && ring.first() == ring.last();
    let corners = if closed { &ring[..4] } else { ring.as_slice() };
    corners.len() == 4
        && corners
            .iter()
            .all(|p| (p[0] == west || p[0] == east) && (p[1] == south || p[1] == north))
        && (0..4).all(|i| (0..i).all(|j| corners[i] != corners[j]))
        && (0..4).all(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            (a[0] == b[0]) != (a[1] == b[1])
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f64, s: f64, e: f64, n: f64) -> Polygon {
        vec![vec![[w, s], [e, s], [e, n], [w, n], [w, s]]]
    }

    #[test]
    fn sample_grid_for_image_picks_largest_odd_factor() {
        let g = SampleGrid::for_image(256, 256, true).unwrap();
        assert_eq!((g.cols, g.rows, g.mercator_rows), (1280, 1280, true));
        let g2 = SampleGrid::for_image(1024, 1024, false).unwrap();
        assert_eq!((g2.cols, g2.rows), (3072, 3072));
        assert!(SampleGrid::for_image(0, 10, false).is_none());
        assert!(SampleGrid::for_image(5000, 10, false).is_none());
    }

    #[test]
    fn sample_coverage_tracks_incremental_box_and_hole_footprints() {
        let area = [rect(0.0, 0.0, 10.0, 10.0)];
        let grid = SampleGrid {
            cols: 10,
            rows: 10,
            mercator_rows: false,
        };
        let mut cov = SampleCoverage::new(&area, grid).unwrap();
        assert_eq!(cov.remaining(), 100);
        assert!(!cov.is_full());

        let g1 = cov.add(&[rect(0.0, 0.0, 5.0, 10.0)]);
        assert_eq!(g1, 50);
        assert_eq!(cov.remaining(), 50);

        // Re-adding the same footprint gains nothing.
        assert_eq!(cov.add(&[rect(0.0, 0.0, 5.0, 10.0)]), 0);

        // Covering the remaining half completes coverage.
        let g2 = cov.add(&[rect(5.0, 0.0, 10.0, 10.0)]);
        assert_eq!(g2, 50);
        assert!(cov.is_full());
    }
}
