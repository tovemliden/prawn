//! Polygon filling: sparse scanline with exact area coverage, also where edges cross.
//!
//! A line-by-line port of `prawn.backends.reference.scanline` (read its
//! docstring for the algorithm): edges are clipped to the band's rows and
//! to the canvas columns (off-canvas parts become vertical edges on the
//! border), every pixel row is split into clusters (if it has enough
//! work: `cluster_row`) and each cluster cut at its own edge endpoints
//! into sub-bands, the pieces of a sub-band are sorted and walked, and
//! crossings inside a sub-band are found by an insertion sort and cut
//! exactly. Every float operation is the reference's, in the reference's
//! order, so the coverage is bit-for-bit the reference's and so are the
//! pixels.
//!
//! The only structural difference: the reference accumulates a row in two
//! dicts (`cells`, `deltas`) and walks their sorted keys; here they are
//! dense arrays over the touched column range. Adding 0.0 for an untouched
//! column changes no sum, so the coverage is the same.

use crate::kernels::Kernels;
use crate::kernels::scalar::COVERAGE_EPS;
use crate::surface::SpanSink;
use std::cmp::Ordering;

/// A piece `y0 <= y <= y1` of the segment from `(xa, ya)` down to
/// `(xa + dx, ya + dy)`, `dy > 0`, with direction +1 (downward) or -1.
#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub y0: f64,
    pub y1: f64,
    xa: f64,
    ya: f64,
    dx: f64,
    dy: f64,
    x_max: f64,
    dir: i64,
}

impl Edge {
    #[inline]
    fn x_at(&self, y: f64) -> f64 {
        let x = self.xa + self.dx * ((y - self.ya) / self.dy);
        clamp(x, self.x_max)
    }
}

#[inline]
fn clamp(x: f64, x_max: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else if x > x_max {
        x_max
    } else {
        x
    }
}

#[inline]
fn cmp(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// Python's `math.floor` / `math.ceil` to an int, saturating (callers clamp
/// the result to the canvas, where saturation changes nothing).
///
/// Equal to `x.floor() as i64` (and `x.ceil() as i64`) for every `x`, NaN
/// (0) and infinities included, but without the libm call that `floor` is
/// on baseline x86_64 (no SSE4.1 `roundsd`): truncate, then step once if
/// the truncation went the wrong way. A float that `as` saturates already
/// has no fraction, so the step never applies to a saturated value except
/// at the ends, where `saturating_*` keeps it.
#[inline]
pub fn floor_i(x: f64) -> i64 {
    let t = x as i64;
    if (t as f64) > x {
        t.saturating_sub(1)
    } else {
        t
    }
}

#[inline]
pub fn ceil_i(x: f64) -> i64 {
    let t = x as i64;
    if (t as f64) < x {
        t.saturating_add(1)
    } else {
        t
    }
}

/// A row is split into clusters only if (edge ends inside it) x (active
/// edges) exceeds this: the reference's `CLUSTER_WORK`.
const CLUSTER_WORK: usize = 1024;

/// (x at the top, x at the bottom, index in the active list, direction).
type Piece = (f64, f64, usize, i64);

/// Reusable buffers for polygon filling (one per band of a render).
#[derive(Default)]
pub struct PolyScratch {
    edges: Vec<Edge>,
    active: Vec<Edge>,
    members: Vec<usize>,
    by_start: Vec<usize>,
    by_end: Vec<usize>,
    cuts: Vec<f64>,
    pieces: Vec<Piece>,
    events: Vec<(usize, f64, i64)>,
    order: Vec<usize>,
    // row clusters (see `cluster_row`)
    ext: Vec<(f64, f64, usize)>,
    changes: Vec<(f64, usize, i64)>,
    unbalanced: Vec<i64>,
    groups: Vec<(usize, usize, i64)>,
    grouped: Vec<usize>,
    xcache: Vec<f64>,
    cells: Vec<f64>,
    deltas: Vec<f64>,
    cov: Vec<f64>,
    kmin: usize,
    kmax: usize,
    touched: bool,
    sampled: Vec<(f64, i64)>,
}

impl PolyScratch {
    pub fn new() -> PolyScratch {
        PolyScratch::default()
    }

    /// Start a new shape (forget the edges of the last one).
    pub fn begin(&mut self) {
        self.edges.clear();
    }

    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    /// Add one closed contour of float32 vertices (fewer than 3 have no area).
    pub fn add_contour_f32(&mut self, xy: &[f32], width: f64, y_lo: f64, y_hi: f64) {
        let n = xy.len() / 2;
        if n < 3 {
            return;
        }
        let (mut px, mut py) = (xy[2 * n - 2] as f64, xy[2 * n - 1] as f64);
        for k in 0..n {
            let (x, y) = (xy[2 * k] as f64, xy[2 * k + 1] as f64);
            if py != y {
                add_edge(&mut self.edges, px, py, x, y, width, y_lo, y_hi);
            }
            (px, py) = (x, y);
        }
    }

    /// Add one closed contour of float64 vertices.
    pub fn add_contour_f64(&mut self, xy: &[f64], width: f64, y_lo: f64, y_hi: f64) {
        let n = xy.len() / 2;
        if n < 3 {
            return;
        }
        let (mut px, mut py) = (xy[2 * n - 2], xy[2 * n - 1]);
        for k in 0..n {
            let (x, y) = (xy[2 * k], xy[2 * k + 1]);
            if py != y {
                add_edge(&mut self.edges, px, py, x, y, width, y_lo, y_hi);
            }
            (px, py) = (x, y);
        }
    }

    /// Fill the region of the edges added since `begin` into `sink`.
    pub fn fill<S: SpanSink, K: Kernels + ?Sized>(
        &mut self,
        sink: &mut S,
        k: &K,
        evenodd: bool,
        antialias: bool,
    ) {
        if self.edges.is_empty() {
            return;
        }
        // Stable, like Python's list.sort: equal y0 keep contour order.
        self.edges.sort_by(|a, b| cmp(a.y0, b.y0));
        if antialias {
            self.fill_coverage(sink, k, evenodd);
        } else {
            self.fill_sampled(sink, evenodd);
        }
    }

    fn fill_coverage<S: SpanSink, K: Kernels + ?Sized>(
        &mut self,
        sink: &mut S,
        k: &K,
        evenodd: bool,
    ) {
        let width = sink.width();
        if width <= 0 {
            return;
        }
        let w = width as usize;
        if self.cells.len() < w {
            self.cells.resize(w, 0.0);
            self.deltas.resize(w, 0.0);
            self.cov.resize(w, 0.0);
        }
        self.touched = false;
        let n = self.edges.len();
        let y_max = self
            .edges
            .iter()
            .map(|e| e.y1)
            .fold(f64::NEG_INFINITY, f64::max);
        let y_end = sink.y_hi().min(ceil_i(y_max));
        let mut j = sink.y_lo().max(floor_i(self.edges[0].y0));
        let mut i = 0;
        self.active.clear();
        // Whether `xcache[m]` holds active edge m's x at this row's top
        // (its x at the last row's bottom: the same float operations on the
        // same y, since `(j + 1) as f64 == j as f64 + 1.0`).
        let mut cached = false;
        while j < y_end {
            let top = j as f64;
            let bottom = top + 1.0;
            let before = self.active.len();
            while i < n && self.edges[i].y0 < bottom {
                self.active.push(self.edges[i]);
                i += 1;
            }
            let pushed = self.active.len() != before;
            let before = self.active.len();
            self.active.retain(|e| e.y1 > top);
            if pushed || self.active.len() != before {
                cached = false;
            }
            if self.active.is_empty() {
                if i >= n {
                    break;
                }
                j = (j + 1).max(floor_i(self.edges[i].y0));
                continue;
            }
            // Fast path: every active edge spans the whole row. Then the
            // only cuts are top and bottom, and the one sub-band holds every
            // active edge in active order: exactly what the general sweep
            // below computes, without its sorting and membership bookkeeping
            // (most rows of lines, strokes and glyphs).
            let ends: usize = self
                .active
                .iter()
                .map(|e| (e.y0 > top) as usize + (e.y1 < bottom) as usize)
                .sum();
            if ends == 0 {
                self.spanning_band(k, top, bottom, evenodd, w, cached);
                cached = true;
                self.emit_row(sink, k, j, w);
                j += 1;
                continue;
            }
            cached = false;
            // Fill the row cluster by cluster, left to right, each entered
            // with the summed direction of the clusters to its left (one
            // cluster if the row is small: the reference's CLUSTER_WORK).
            self.cluster_row(top, bottom, ends);
            let mut winding = 0i64;
            for g in 0..self.groups.len() {
                let (g0, g1, net) = self.groups[g];
                self.row_part(k, top, bottom, g0, g1, winding, evenodd, w);
                winding += net;
            }
            self.emit_row(sink, k, j, w);
            j += 1;
        }
    }

    /// Split the active edges of the row [top, bottom] into clusters, as
    /// the reference's `_clusters`: `groups` gets (start, end, net
    /// direction) per cluster, left to right, `grouped[start..end]` its
    /// edges' active indices in active order.
    ///
    /// The connected components of the edges' column extents in the row
    /// (touching extents connect) are joined into one cluster until the
    /// summed direction of the edges up to it changes at no height inside
    /// the row. Here that is a sort, not a map: a change event (height,
    /// position in x order, +-direction) per edge end inside the row,
    /// sorted by height and position; within one height, the positions
    /// between two events where the running sum is not zero are marked
    /// (a difference array), and a component boundary is a cluster
    /// boundary where nothing is marked.
    fn cluster_row(&mut self, top: f64, bottom: f64, ends: usize) {
        let n = self.active.len();
        self.groups.clear();
        self.grouped.clear();
        self.ext.clear();
        if ends.saturating_mul(n) <= CLUSTER_WORK {
            // one cluster (its net direction is never used)
            self.grouped.extend(0..n);
            self.groups.push((0, n, 0));
            return;
        }
        for (r, e) in self.active.iter().enumerate() {
            let x0 = e.x_at(if e.y0 > top { e.y0 } else { top });
            let x1 = e.x_at(if e.y1 < bottom { e.y1 } else { bottom });
            if x0.is_nan() || x1.is_nan() {
                // no order: one cluster
                self.ext.clear();
                break;
            }
            self.ext
                .push(if x0 <= x1 { (x0, x1, r) } else { (x1, x0, r) });
        }
        if self.ext.len() != n {
            self.grouped.extend(0..n);
            let net = self
                .active
                .iter()
                .filter(|e| e.y0 <= top)
                .map(|e| e.dir)
                .sum();
            self.groups.push((0, n, net));
            return;
        }
        self.ext.sort_unstable_by(|p, q| {
            cmp(p.0, q.0)
                .then_with(|| cmp(p.1, q.1))
                .then_with(|| p.2.cmp(&q.2))
        });
        self.changes.clear();
        for (pos, &(_, _, r)) in self.ext.iter().enumerate() {
            let e = &self.active[r];
            if e.y0 > top {
                self.changes.push((e.y0, pos, e.dir));
            }
            if e.y1 < bottom {
                self.changes.push((e.y1, pos, -e.dir));
            }
        }
        self.changes
            .sort_unstable_by(|p, q| cmp(p.0, q.0).then_with(|| p.1.cmp(&q.1)));
        self.unbalanced.clear();
        self.unbalanced.resize(n + 1, 0);
        let mut q = 0;
        while q < self.changes.len() {
            let y = self.changes[q].0;
            let mut sum = 0i64;
            while q < self.changes.len() && self.changes[q].0 == y {
                let pos = self.changes[q].1;
                while q < self.changes.len() && self.changes[q].0 == y && self.changes[q].1 == pos {
                    sum += self.changes[q].2;
                    q += 1;
                }
                if sum != 0 {
                    let next = if q < self.changes.len() && self.changes[q].0 == y {
                        self.changes[q].1
                    } else {
                        n
                    };
                    self.unbalanced[pos] += 1;
                    self.unbalanced[next] -= 1;
                }
            }
        }
        let mut start = 0;
        let mut reach = self.ext[0].1;
        let mut marked = 0i64;
        for pos in 0..n {
            let (x0, x1, _) = self.ext[pos];
            if pos > 0 && x0 > reach && marked == 0 {
                self.close_group(start, pos, top);
                start = pos;
            }
            if x1 > reach {
                reach = x1;
            }
            marked += self.unbalanced[pos];
        }
        self.close_group(start, n, top);
    }

    /// The cluster of the edges at x-order positions [p0, p1).
    fn close_group(&mut self, p0: usize, p1: usize, top: f64) {
        let g0 = self.grouped.len();
        self.grouped
            .extend(self.ext[p0..p1].iter().map(|&(_, _, r)| r));
        self.grouped[g0..].sort_unstable();
        let net = self.grouped[g0..]
            .iter()
            .map(|&r| &self.active[r])
            .filter(|e| e.y0 <= top)
            .map(|e| e.dir)
            .sum();
        self.groups.push((g0, self.grouped.len(), net));
    }

    /// Fill one cluster of a row (`grouped[g0..g1]`), entered with `winding`.
    #[allow(clippy::too_many_arguments)]
    fn row_part<K: Kernels + ?Sized>(
        &mut self,
        k: &K,
        top: f64,
        bottom: f64,
        g0: usize,
        g1: usize,
        winding: i64,
        evenodd: bool,
        w: usize,
    ) {
        self.cuts.clear();
        self.cuts.push(top);
        self.cuts.push(bottom);
        for &r in &self.grouped[g0..g1] {
            let e = &self.active[r];
            if e.y0 > top {
                self.cuts.push(e.y0);
            }
            if e.y1 < bottom {
                self.cuts.push(e.y1);
            }
        }
        self.cuts.sort_by(|a, b| cmp(*a, *b));
        self.cuts.dedup_by(|a, b| a == b);
        // The sub-band (a, b) holds the cluster's edges with y0 <= a and
        // y1 >= b (the reference filters the cluster per sub-band).
        // Sweeping the cuts upward, an edge joins at its y0 and leaves
        // once b passes its y1, so membership is kept incrementally:
        // O(n log n) per cluster instead of O(cuts * edges). Members stay
        // sorted by active index, the order the reference's filter keeps.
        let n_grp = g1 - g0;
        self.by_start.clear();
        self.by_start.extend_from_slice(&self.grouped[g0..g1]);
        self.by_end.clear();
        self.by_end.extend_from_slice(&self.grouped[g0..g1]);
        let act = &self.active;
        self.by_start.sort_by(|&p, &q| cmp(act[p].y0, act[q].y0));
        self.by_end.sort_by(|&p, &q| cmp(act[p].y1, act[q].y1));
        self.members.clear();
        let (mut si, mut ei) = (0, 0);
        for c in 0..self.cuts.len() - 1 {
            let (a, b) = (self.cuts[c], self.cuts[c + 1]);
            while si < n_grp && self.active[self.by_start[si]].y0 <= a {
                let idx = self.by_start[si];
                if let Err(pos) = self.members.binary_search(&idx) {
                    self.members.insert(pos, idx);
                }
                si += 1;
            }
            while ei < n_grp && self.active[self.by_end[ei]].y1 < b {
                if let Ok(pos) = self.members.binary_search(&self.by_end[ei]) {
                    self.members.remove(pos);
                }
                ei += 1;
            }
            if !self.members.is_empty() {
                self.sub_band(k, a, b, winding, evenodd, w);
            }
        }
    }

    /// `sub_band` for a row that every active edge spans (members: all of
    /// them, in active order), taking each edge's x at the top from
    /// `xcache` when `cached`, and leaving its x at the bottom there.
    fn spanning_band<K: Kernels + ?Sized>(
        &mut self,
        kern: &K,
        a: f64,
        b: f64,
        evenodd: bool,
        width: usize,
        cached: bool,
    ) {
        self.pieces.clear();
        if self.xcache.len() < self.active.len() {
            self.xcache.resize(self.active.len(), 0.0);
        }
        for (k, e) in self.active.iter().enumerate() {
            let xa = if cached {
                self.xcache[k]
            } else {
                clamp(e.xa + e.dx * ((a - e.ya) / e.dy), e.x_max)
            };
            let xb = clamp(e.xa + e.dx * ((b - e.ya) / e.dy), e.x_max);
            self.xcache[k] = xb;
            self.pieces.push((xa, xb, k, e.dir));
        }
        self.walk_pieces(kern, a, b, 0, evenodd, width);
    }

    fn sub_band<K: Kernels + ?Sized>(
        &mut self,
        kern: &K,
        a: f64,
        b: f64,
        winding: i64,
        evenodd: bool,
        width: usize,
    ) {
        self.pieces.clear();
        for &k in &self.members {
            let e = &self.active[k];
            let xa = clamp(e.xa + e.dx * ((a - e.ya) / e.dy), e.x_max);
            let xb = clamp(e.xa + e.dx * ((b - e.ya) / e.dy), e.x_max);
            self.pieces.push((xa, xb, k, e.dir));
        }
        self.walk_pieces(kern, a, b, winding, evenodd, width);
    }

    /// Sort the sub-band's pieces and add their areas (`winding` enters from the left).
    fn walk_pieces<K: Kernels + ?Sized>(
        &mut self,
        kern: &K,
        a: f64,
        b: f64,
        winding: i64,
        evenodd: bool,
        width: usize,
    ) {
        self.pieces.sort_by(|p, q| {
            cmp(p.0, q.0)
                .then_with(|| cmp(p.1, q.1))
                .then_with(|| p.2.cmp(&q.2))
        });
        // The bottom order is by (x at the bottom, x at the top, index); since
        // cur.0 >= prev.0, the two orders differ exactly when cur.1 < prev.1.
        let crossing = self.pieces.windows(2).any(|w| w[1].1 < w[0].1);
        if crossing {
            self.crossing_band(kern, a, b, winding, evenodd, width);
        } else {
            let h = b - a;
            let mut winding = winding;
            let mut inside = if evenodd {
                winding & 1 == 1
            } else {
                winding != 0
            };
            for idx in 0..self.pieces.len() {
                let (xa, xb, _, d) = self.pieces[idx];
                winding += d;
                let now = if evenodd {
                    winding & 1 == 1
                } else {
                    winding != 0
                };
                if now != inside {
                    self.edge_area(kern, xa, xb, if now { h } else { -h }, width);
                    inside = now;
                }
            }
        }
    }

    fn crossing_band<K: Kernels + ?Sized>(
        &mut self,
        kern: &K,
        a: f64,
        b: f64,
        winding: i64,
        evenodd: bool,
        width: usize,
    ) {
        let n = self.pieces.len();
        let h = b - a;
        self.events.clear();
        self.order.clear();
        self.order.extend(0..n);
        // Insertion sort of the top order into the bottom order: every pair it
        // swaps is a pair of pieces that cross inside (a, b), visited once.
        for i in 1..n {
            let (xa_e, xb_e, _, d_e) = self.pieces[i];
            let mut j = i;
            while j > 0 {
                let f = self.order[j - 1];
                let (xa_f, xb_f, _, d_f) = self.pieces[f];
                if xb_f <= xb_e {
                    break;
                }
                let gap = xa_e - xa_f;
                let y = a + h * (gap / (gap + (xb_f - xb_e)));
                self.events.push((i, y, -d_f));
                self.events.push((f, y, d_e));
                self.order[j] = f;
                j -= 1;
            }
            self.order[j] = i;
        }
        // Per piece, its events sorted by (y, change), as the reference sorts tuples.
        self.events.sort_by(|p, q| {
            p.0.cmp(&q.0)
                .then_with(|| cmp(p.1, q.1))
                .then_with(|| p.2.cmp(&q.2))
        });
        let mut winding = winding;
        let mut ev = 0usize;
        for i in 0..n {
            let (xa, xb, k, d) = self.pieces[i];
            let mut role = role_of(winding, d, evenodd);
            let ev_start = ev;
            while ev < self.events.len() && self.events[ev].0 == i {
                ev += 1;
            }
            if ev == ev_start {
                if role != 0 {
                    self.edge_area(kern, xa, xb, role as f64 * h, width);
                }
                winding += d;
                continue;
            }
            let e = self.active[k];
            let mut w = winding;
            let (mut top, mut x_top) = (a, xa);
            for q in ev_start..ev {
                let (_, y, change) = self.events[q];
                w += change;
                let new_role = role_of(w, d, evenodd);
                if new_role == role {
                    continue;
                }
                if y > top {
                    let x = clamp(e.xa + e.dx * ((y - e.ya) / e.dy), e.x_max);
                    if role != 0 {
                        self.edge_area(kern, x_top, x, role as f64 * (y - top), width);
                    }
                    (top, x_top) = (y, x);
                }
                role = new_role;
            }
            if role != 0 && b > top {
                self.edge_area(kern, x_top, xb, role as f64 * (b - top), width);
            }
            winding += d;
        }
    }

    /// Add, per column, the `h`-signed area of the sub-band right of the edge.
    #[inline]
    fn edge_area<K: Kernels + ?Sized>(&mut self, kern: &K, xa: f64, xb: f64, h: f64, width: usize) {
        let (xa, xb) = if xa > xb { (xb, xa) } else { (xa, xb) };
        let c0 = xa as i64; // xa >= 0: int() is floor
        let wi = width as i64;
        if c0 >= wi {
            return; // on the right canvas border: nothing inside is to its right
        }
        let c1 = c0.max(ceil_i(xb) - 1);
        let c0u = c0 as usize;
        if c0 == c1 {
            self.cells[c0u] += h * ((c0 + 1) as f64 - (xa + xb) * 0.5);
            self.touch(c0u, c0u);
        } else {
            let dydx = h / (xb - xa);
            let last = c1.min(wi - 1);
            kern.edge_cells(&mut self.cells[c0u..=last as usize], c0, xa, xb, dydx);
            self.touch(c0u, last as usize);
        }
        if c1 + 1 < wi {
            let d = (c1 + 1) as usize;
            self.deltas[d] += h;
            self.touch(d, d);
        }
    }

    #[inline]
    fn touch(&mut self, lo: usize, hi: usize) {
        if self.touched {
            self.kmin = self.kmin.min(lo);
            self.kmax = self.kmax.max(hi);
        } else {
            self.kmin = lo;
            self.kmax = hi;
            self.touched = true;
        }
    }

    fn emit_row<S: SpanSink, K: Kernels + ?Sized>(
        &mut self,
        sink: &mut S,
        k: &K,
        y: i64,
        width: usize,
    ) {
        if !self.touched {
            return;
        }
        let (lo, hi) = (self.kmin, self.kmax + 1);
        let run = k.prefix_row_take(
            &mut self.cells[lo..hi],
            &mut self.deltas[lo..hi],
            &mut self.cov[lo..hi],
        );
        sink.row(y, lo as i64, &self.cov[lo..hi]);
        if run > COVERAGE_EPS && hi < width {
            // up to a leaving edge on the right border
            sink.span(y, hi as i64, width as i64, run);
        }
        self.touched = false;
    }

    // --- aliased: winding at pixel centers ---

    fn fill_sampled<S: SpanSink>(&mut self, sink: &mut S, evenodd: bool) {
        let width = sink.width();
        let n = self.edges.len();
        let y_max = self
            .edges
            .iter()
            .map(|e| e.y1)
            .fold(f64::NEG_INFINITY, f64::max);
        let y_end = sink.y_hi().min(ceil_i(y_max));
        let mut j = sink.y_lo().max(floor_i(self.edges[0].y0));
        let mut i = 0;
        self.active.clear();
        while j < y_end {
            let yc = j as f64 + 0.5;
            while i < n && self.edges[i].y0 <= yc {
                self.active.push(self.edges[i]);
                i += 1;
            }
            self.active.retain(|e| e.y1 > yc);
            if self.active.is_empty() {
                if i >= n {
                    break;
                }
                j = (j + 1).max(floor_i(self.edges[i].y0));
                continue;
            }
            self.sampled.clear();
            self.sampled
                .extend(self.active.iter().map(|e| (e.x_at(yc), e.dir)));
            self.sampled
                .sort_by(|p, q| cmp(p.0, q.0).then_with(|| p.1.cmp(&q.1)));
            let mut winding = 0i64;
            let mut start = 0.0f64;
            for &(x, d) in &self.sampled {
                let was = if evenodd {
                    winding & 1 == 1
                } else {
                    winding != 0
                };
                winding += d;
                let now = if evenodd {
                    winding & 1 == 1
                } else {
                    winding != 0
                };
                if now && !was {
                    start = x;
                } else if was && !now {
                    let p0 = 0i64.max(ceil_i(start - 0.5));
                    let p1 = width.min(ceil_i(x - 0.5));
                    if p1 > p0 {
                        sink.span(j, p0, p1, 1.0);
                    }
                }
            }
            j += 1;
        }
    }
}

/// +1 if the region starts at an edge, -1 if it ends there, 0 if neither.
#[inline]
fn role_of(winding_left: i64, d: i64, evenodd: bool) -> i64 {
    if evenodd {
        return if winding_left & 1 == 1 { -1 } else { 1 };
    }
    if winding_left == 0 {
        return 1;
    }
    if winding_left + d == 0 { -1 } else { 0 }
}

#[allow(clippy::too_many_arguments)]
fn add_edge(
    out: &mut Vec<Edge>,
    xa: f64,
    ya: f64,
    xb: f64,
    yb: f64,
    width: f64,
    y_lo: f64,
    y_hi: f64,
) {
    let (xa, ya, xb, yb, dir) = if ya > yb {
        (xb, yb, xa, ya, -1)
    } else {
        (xa, ya, xb, yb, 1)
    };
    if yb <= y_lo || ya >= y_hi {
        return;
    }
    let dx = xb - xa;
    let dy = yb - ya;
    // Pieces are cut and classified on the whole segment before clipping
    // to the rows, so a band of rows computes the floats of a full render.
    let mut cuts = [ya, yb, 0.0, 0.0];
    let mut nc = 2;
    for bound in [0.0, width] {
        if (xa - bound) * (xb - bound) < 0.0 {
            let y = ya + dy * ((bound - xa) / dx);
            if ya < y && y < yb {
                cuts[nc] = y;
                nc += 1;
            }
        }
    }
    let cuts = &mut cuts[..nc];
    cuts.sort_by(|a, b| cmp(*a, *b));
    for w in cuts.windows(2) {
        let (p, q) = (w[0], w[1]);
        let lo = if p >= y_lo { p } else { y_lo };
        let hi = if q <= y_hi { q } else { y_hi };
        if hi <= lo {
            continue;
        }
        let xm = xa + dx * (((p + q) * 0.5 - ya) / dy);
        let (exa, edx) = if xm <= 0.0 {
            (0.0, 0.0)
        } else if xm >= width {
            (width, 0.0)
        } else {
            (xa, dx)
        };
        out.push(Edge {
            y0: lo,
            y1: hi,
            xa: exa,
            ya,
            dx: edx,
            dy,
            x_max: width,
            dir,
        });
    }
}

#[cfg(test)]
mod round_tests {
    use super::{ceil_i, floor_i};

    #[test]
    fn floor_and_ceil_match_std_casts() {
        let mut xs = vec![
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1.5,
            -1.5,
            2.0f64.powi(52) + 0.5,
            2.0f64.powi(53),
            -(2.0f64.powi(53)),
            9.2e18,
            -9.2e18,
            9.223372036854775e18,
            -9.223372036854775e18,
            9.223372036854776e18,
            -9.223372036854776e18,
            1e300,
            -1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::EPSILON,
            1.0 - f64::EPSILON,
            -1.0 + f64::EPSILON,
            1023.9999999,
        ];
        // a deterministic spread of magnitudes and fractions
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = state;
            let x = f64::from_bits(bits);
            if x.is_finite() && x.abs() < 1e25 {
                xs.push(x);
            }
            xs.push((bits % 4_000_000) as f64 / 1024.0 - 2000.0);
        }
        for x in xs {
            assert_eq!(floor_i(x), x.floor() as i64, "floor {x:e}");
            assert_eq!(ceil_i(x), x.ceil() as i64, "ceil {x:e}");
        }
    }
}
