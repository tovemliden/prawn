//! Axis-aligned rectangles and frames with exact coverage: a port of
//! `prawn.backends.reference.rect` (products of axis overlaps; a frame is
//! the outer rectangle minus the inner one).

use crate::kernels::scalar::COVERAGE_EPS;
use crate::scanline::{ceil_i, floor_i};
use crate::surface::SpanSink;

/// `(x0, y0, x1, y1)`.
pub type Box4 = (f64, f64, f64, f64);

#[inline]
fn overlap(i: i64, lo: f64, hi: f64) -> f64 {
    let fi = i as f64;
    let a = if hi < fi + 1.0 { hi } else { fi + 1.0 }; // min(i + 1.0, hi)
    let b = if lo > fi { lo } else { fi }; // max(float(i), lo)
    let d = a - b;
    if d > 0.0 { d } else { 0.0 }
}

/// Fill `[x0, x1] x [y0, y1]`.
pub fn fill_rect<S: SpanSink>(sink: &mut S, x0: f64, y0: f64, x1: f64, y1: f64, antialias: bool) {
    fill_frame(sink, (x0, y0, x1, y1), None, antialias);
}

/// Fill `outer` minus `inner` (no hole if `inner` is None or empty).
pub fn fill_frame<S: SpanSink>(sink: &mut S, outer: Box4, inner: Option<Box4>, antialias: bool) {
    let (ox0, oy0, ox1, oy1) = outer;
    if ox1 <= ox0 || oy1 <= oy0 {
        return;
    }
    let inner = inner.filter(|b| !(b.2 <= b.0 || b.3 <= b.1));
    if !antialias {
        frame_sampled(sink, outer, inner);
        return;
    }
    let width = sink.width();
    let clip = |v: i64| v.clamp(0, width);
    let mut cuts = [0i64; 8];
    let mut n = 0;
    for v in [floor_i(ox0), ceil_i(ox0), floor_i(ox1), ceil_i(ox1)] {
        cuts[n] = clip(v);
        n += 1;
    }
    let (ix0, iy0, ix1, iy1) = inner.unwrap_or((0.0, 0.0, 0.0, 0.0));
    if inner.is_some() {
        for v in [floor_i(ix0), ceil_i(ix0), floor_i(ix1), ceil_i(ix1)] {
            cuts[n] = clip(v);
            n += 1;
        }
    }
    let cuts = &mut cuts[..n];
    cuts.sort_unstable();
    let mut runs = [(0i64, 0i64); 7];
    let mut nr = 0;
    let mut prev = cuts[0];
    for &q in cuts[1..].iter() {
        if q != prev {
            runs[nr] = (prev, q);
            nr += 1;
            prev = q;
        }
    }
    let runs = &runs[..nr];
    let j0 = sink.y_lo().max(floor_i(oy0));
    let j1 = sink.y_hi().min(ceil_i(oy1));
    for j in j0..j1.max(j0) {
        let cy_out = overlap(j, oy0, oy1);
        let cy_in = if inner.is_some() {
            overlap(j, iy0, iy1)
        } else {
            0.0
        };
        for &(p, q) in runs {
            // Coverage is constant on each run: every partial column is a run of its own.
            let mut cov = overlap(p, ox0, ox1) * cy_out;
            if cy_in != 0.0 {
                cov -= overlap(p, ix0, ix1) * cy_in;
            }
            if cov > COVERAGE_EPS {
                sink.span(j, p, q, cov);
            }
        }
    }
}

fn frame_sampled<S: SpanSink>(sink: &mut S, outer: Box4, inner: Option<Box4>) {
    let width = sink.width();
    let clip = |v: i64| v.clamp(0, width);
    let (ox0, oy0, ox1, oy1) = outer;
    let a = clip(ceil_i(ox0 - 0.5));
    let b = clip(ceil_i(ox1 - 0.5));
    if b <= a {
        return;
    }
    let j0 = sink.y_lo().max(ceil_i(oy0 - 0.5));
    let j1 = sink.y_hi().min(ceil_i(oy1 - 0.5));
    let mut hole = None;
    if let Some((ix0, iy0, ix1, iy1)) = inner {
        let h0 = clip(ceil_i(ix0 - 0.5));
        let h1 = clip(ceil_i(ix1 - 0.5));
        let r0 = ceil_i(iy0 - 0.5);
        let r1 = ceil_i(iy1 - 0.5);
        if h1 > h0 && r1 > r0 {
            hole = Some((h0, h1, r0, r1));
        }
    }
    for j in j0..j1.max(j0) {
        match hole {
            Some((h0, h1, r0, r1)) if r0 <= j && j < r1 => {
                if b.min(h0) > a {
                    sink.span(j, a, b.min(h0), 1.0);
                }
                if b > a.max(h1) {
                    sink.span(j, a.max(h1), b, 1.0);
                }
            }
            _ => sink.span(j, a, b, 1.0),
        }
    }
}
