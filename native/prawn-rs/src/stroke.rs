//! Native `Lines` and `Polylines`: stroke outlines as positively oriented pieces.
//!
//! A port of the open-subpath case of `prawn.lower.stroke` (segment quads,
//! then joins, then caps; a zero-length path is a dot), run in device
//! space. Lowering only emits these ops under a similarity transform, and
//! a similarity maps the user-space outline onto the device-space one, so
//! the pieces are the fallback's up to float rounding. Round joins and caps
//! are flattened at [`ROUND_TOLERANCE`], which is what the fallback uses
//! at the default lowering tolerance (half of 0.1 px for the round pieces).
//! The pieces are filled together with nonzero, which gives their union.

use crate::dl::{Cap, Join};
use std::f64::consts::{PI, TAU};

/// Device-space flattening tolerance of round caps and joins, in pixels.
pub const ROUND_TOLERANCE: f64 = 0.05;

const MAX_CURVE_SEGMENTS: f64 = 65536.0;
const MIN_STEP: f64 = TAU / MAX_CURVE_SEGMENTS;

/// Segments so an arc of this radius and sweep deviates at most `tol`
/// (`prawn.lower.flatten.arc_segments`, without the lowering budget).
pub fn arc_segments(radius: f64, sweep: f64, tol: f64) -> usize {
    let mut step = if radius <= tol / 2.0 {
        PI / 2.0
    } else {
        let v = 4.0 * (tol / (2.0 * radius)).sqrt().asin();
        if v < PI / 2.0 { v } else { PI / 2.0 }
    };
    if !(step >= MIN_STEP) {
        step = MIN_STEP;
    }
    let n = sweep.abs() / step;
    if !(n < MAX_CURVE_SEGMENTS) {
        MAX_CURVE_SEGMENTS as usize
    } else {
        (n.ceil() as usize).max(1)
    }
}

/// The stroke style shared by the items of one op.
#[derive(Debug, Clone, Copy)]
pub struct StrokeStyle {
    pub half_width: f64,
    pub cap: Cap,
    pub join: Join,
    pub miter_limit: f64,
    /// Direction of a zero-length path's square cap (the device image of
    /// the user-space x axis).
    pub ux: f64,
    pub uy: f64,
    pub tol: f64,
}

/// Stroke pieces of one path: flat xy, with the vertex count of each piece.
#[derive(Default)]
pub struct Pieces {
    pub xy: Vec<f64>,
    pub counts: Vec<usize>,
    piece: Vec<f64>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    dx: Vec<f64>,
    dy: Vec<f64>,
}

impl Pieces {
    pub fn clear(&mut self) {
        self.xy.clear();
        self.counts.clear();
    }

    /// Each piece as a flat xy slice.
    pub fn iter(&self) -> impl Iterator<Item = &[f64]> {
        let mut off = 0;
        self.counts.iter().map(move |&n| {
            let s = &self.xy[off..off + 2 * n];
            off += 2 * n;
            s
        })
    }

    /// Add the scratch piece with positive orientation; drop zero area.
    fn emit(&mut self) {
        let p = &self.piece;
        let n = p.len() / 2;
        let mut s = 0.0f64;
        for i in 0..n {
            let j = (i + 1) % n;
            s += p[2 * i] * p[2 * j + 1] - p[2 * j] * p[2 * i + 1];
        }
        if s > 0.0 || s.is_nan() {
            self.xy.extend_from_slice(p);
        } else if s < 0.0 {
            for i in (0..n).rev() {
                self.xy.push(p[2 * i]);
                self.xy.push(p[2 * i + 1]);
            }
        } else {
            return;
        }
        self.counts.push(n);
    }

    fn set(&mut self, pts: &[f64]) {
        self.piece.clear();
        self.piece.extend_from_slice(pts);
        self.emit();
    }

    #[allow(clippy::too_many_arguments)]
    fn arc(&mut self, cx: f64, cy: f64, r: f64, a0: f64, sweep: f64, tol: f64) {
        let n = arc_segments(r, sweep, tol);
        for k in 0..=n {
            let a = a0 + sweep * k as f64 / n as f64;
            self.piece.push(cx + r * a.cos());
            self.piece.push(cy + r * a.sin());
        }
    }

    fn dot(&mut self, x: f64, y: f64, dx: f64, dy: f64, st: &StrokeStyle) {
        let hw = st.half_width;
        match st.cap {
            Cap::Round => {
                self.piece.clear();
                self.arc(x, y, hw, 0.0, 2.0 * PI, st.tol);
                self.piece.truncate(self.piece.len() - 2);
                self.emit();
            }
            Cap::Square => {
                let (ux, uy) = (dx * hw, dy * hw);
                let (nx, ny) = (-uy, ux);
                self.set(&[
                    x - ux - nx,
                    y - uy - ny,
                    x + ux - nx,
                    y + uy - ny,
                    x + ux + nx,
                    y + uy + ny,
                    x - ux + nx,
                    y - uy + ny,
                ]);
            }
            Cap::Butt => {}
        }
    }

    fn cap(&mut self, x: f64, y: f64, dx: f64, dy: f64, st: &StrokeStyle) {
        let hw = st.half_width;
        let (nx, ny) = (-dy * hw, dx * hw);
        match st.cap {
            Cap::Square => {
                let (ex, ey) = (dx * hw, dy * hw);
                self.set(&[
                    x + nx,
                    y + ny,
                    x + nx + ex,
                    y + ny + ey,
                    x - nx + ex,
                    y - ny + ey,
                    x - nx,
                    y - ny,
                ]);
            }
            Cap::Round => {
                self.piece.clear();
                self.arc(x, y, hw, ny.atan2(nx), -PI, st.tol);
                self.emit();
            }
            Cap::Butt => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn join(&mut self, x: f64, y: f64, d0x: f64, d0y: f64, d1x: f64, d1y: f64, st: &StrokeStyle) {
        let hw = st.half_width;
        let cross = d0x * d1y - d0y * d1x;
        let dot = d0x * d1x + d0y * d1y;
        if cross == 0.0 && dot > 0.0 {
            return; // straight on
        }
        let s = if cross > 0.0 { -hw } else { hw };
        let (n0x, n0y) = (-d0y * s, d0x * s);
        let (n1x, n1y) = (-d1y * s, d1x * s);
        if st.join == Join::Round {
            let phi = cross.abs().atan2(dot);
            let sweep = if cross > 0.0 { phi } else { -phi };
            self.piece.clear();
            self.piece.push(x);
            self.piece.push(y);
            self.arc(x, y, hw, n0y.atan2(n0x), sweep, st.tol);
            self.emit();
            return;
        }
        if st.join == Join::Miter && 1.0 + dot > 0.0 {
            let ratio = (2.0 / (1.0 + dot)).sqrt();
            if ratio <= st.miter_limit {
                let k = 1.0 / (1.0 + dot);
                let (tx, ty) = (x + (n0x + n1x) * k, y + (n0y + n1y) * k);
                self.set(&[x, y, x + n0x, y + n0y, tx, ty, x + n1x, y + n1y]);
                return;
            }
        }
        self.set(&[x, y, x + n0x, y + n0y, x + n1x, y + n1y]);
    }

    /// Stroke the open path through `pts` (flat xy; repeated vertices are ignored).
    pub fn stroke_open(&mut self, pts: impl Iterator<Item = (f64, f64)>, st: &StrokeStyle) {
        if !(st.half_width > 0.0) {
            return;
        }
        let mut xs = std::mem::take(&mut self.xs);
        let mut ys = std::mem::take(&mut self.ys);
        let mut ux = std::mem::take(&mut self.dx);
        let mut uy = std::mem::take(&mut self.dy);
        xs.clear();
        ys.clear();
        ux.clear();
        uy.clear();
        for (x, y) in pts {
            if xs.is_empty() || x != xs[xs.len() - 1] || y != ys[ys.len() - 1] {
                xs.push(x);
                ys.push(y);
            }
        }
        let n = xs.len();
        let hw = st.half_width;
        if n == 1 {
            self.dot(xs[0], ys[0], st.ux, st.uy, st);
        } else if n > 1 {
            for i in 0..n - 1 {
                let (x0, y0, x1, y1) = (xs[i], ys[i], xs[i + 1], ys[i + 1]);
                let length = (x1 - x0).hypot(y1 - y0);
                let (dx, dy) = ((x1 - x0) / length, (y1 - y0) / length);
                ux.push(dx);
                uy.push(dy);
                let (nx, ny) = (-dy * hw, dx * hw);
                self.set(&[
                    x0 + nx,
                    y0 + ny,
                    x1 + nx,
                    y1 + ny,
                    x1 - nx,
                    y1 - ny,
                    x0 - nx,
                    y0 - ny,
                ]);
            }
            for i in 1..n - 1 {
                self.join(xs[i], ys[i], ux[i - 1], uy[i - 1], ux[i], uy[i], st);
            }
            self.cap(xs[0], ys[0], -ux[0], -uy[0], st);
            self.cap(xs[n - 1], ys[n - 1], ux[n - 2], uy[n - 2], st);
        }
        self.xs = xs;
        self.ys = ys;
        self.dx = ux;
        self.dy = uy;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn style(cap: Cap, join: Join) -> StrokeStyle {
        StrokeStyle {
            half_width: 1.0,
            cap,
            join,
            miter_limit: 4.0,
            ux: 1.0,
            uy: 0.0,
            tol: ROUND_TOLERANCE,
        }
    }

    fn area(xy: &[f64]) -> f64 {
        let n = xy.len() / 2;
        (0..n)
            .map(|i| {
                let j = (i + 1) % n;
                xy[2 * i] * xy[2 * j + 1] - xy[2 * j] * xy[2 * i + 1]
            })
            .sum::<f64>()
            / 2.0
    }

    #[test]
    fn arc_segments_matches_the_lowering() {
        // r = 10, tol = 0.05: step = 4 asin(sqrt(0.0025)) = 0.2000333..., pi / step = 15.7...
        assert_eq!(arc_segments(10.0, PI, 0.05), 16);
        assert_eq!(arc_segments(0.01, PI, 0.05), 2);
        assert_eq!(arc_segments(1e30, TAU, 0.05), 65536);
    }

    #[test]
    fn butt_segment_is_one_positive_quad() {
        let mut p = Pieces::default();
        p.stroke_open(
            [(0.0, 0.0), (10.0, 0.0)].into_iter(),
            &style(Cap::Butt, Join::Miter),
        );
        assert_eq!(p.counts, vec![4]);
        assert!((area(&p.xy) - 20.0).abs() < 1e-12);
    }

    #[test]
    fn zero_length_paths_are_dots() {
        let mut p = Pieces::default();
        p.stroke_open(
            [(5.0, 5.0), (5.0, 5.0)].into_iter(),
            &style(Cap::Butt, Join::Miter),
        );
        assert!(p.counts.is_empty());
        p.stroke_open([(5.0, 5.0)].into_iter(), &style(Cap::Square, Join::Miter));
        assert_eq!(p.counts, vec![4]);
        assert!((area(&p.xy) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn every_piece_is_positive() {
        let mut p = Pieces::default();
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 3.0)];
        for join in [Join::Miter, Join::Round, Join::Bevel] {
            p.clear();
            p.stroke_open(pts.into_iter(), &style(Cap::Round, join));
            for piece in p.iter() {
                assert!(area(piece) > 0.0);
            }
        }
    }
}
