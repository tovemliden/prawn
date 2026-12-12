//! Discs and rings with analytic coverage: a port of `prawn.backends.reference.circle`.
//!
//! Pixel coverage is the exact area of the disc inside the pixel, in closed
//! form with a cancellation-free integral of `sqrt(r^2 - u^2)`; a ring is
//! the outer disc minus the inner one. Same float operations in the same
//! order as the reference (`f64::sqrt` is correctly rounded, and the
//! arctangent is prawn's own [`crate::atan2::atan2`], not the C library's),
//! so the coverage, and the pixels, are the reference's on every platform.

use crate::atan2::atan2;
use crate::kernels::Kernels;
use crate::kernels::scalar::COVERAGE_EPS;
use crate::scanline::{ceil_i, floor_i};
use crate::surface::SpanSink;

#[inline]
fn s(u: f64, r: f64) -> f64 {
    let v = (r - u) * (r + u);
    if v > 0.0 { v.sqrt() } else { 0.0 }
}

/// Integral of `sqrt(r^2 - u^2)` over `[a, b]` (a, b of one sign).
fn integral_s(a: f64, b: f64, r: f64) -> f64 {
    if b <= a {
        return 0.0;
    }
    let sa = s(a, r);
    let sb = s(b, r);
    let den = sa + sb;
    if den == 0.0 {
        return 0.0;
    }
    let t1 = (b - a) * (sb - a * (a + b) / den);
    let d = b * sa + a * sb;
    let theta = if d != 0.0 {
        atan2(r * r * (b - a) * (b + a) / d, sa * sb + a * b)
    } else {
        0.0
    };
    0.5 * (t1 + r * r * theta)
}

/// Area of the disc of radius `r` at the origin inside `[x0, x1] x [y0, y1]`.
pub fn cell_area(x0: f64, x1: f64, y0: f64, y1: f64, r: f64) -> f64 {
    // Python's max/min return the first argument on ties.
    let lo = if -r > x0 { -r } else { x0 };
    let hi = if r < x1 { r } else { x1 };
    if lo >= hi || y0 >= r || y1 <= -r {
        return 0.0;
    }
    let mut cuts = [0.0f64; 7];
    let mut n = 0;
    let add = |v: f64, cuts: &mut [f64; 7], n: &mut usize| {
        if !cuts[..*n].contains(&v) {
            cuts[*n] = v;
            *n += 1;
        }
    };
    add(lo, &mut cuts, &mut n);
    add(hi, &mut cuts, &mut n);
    if lo < 0.0 && 0.0 < hi {
        add(0.0, &mut cuts, &mut n);
    }
    for y in [y0, y1] {
        if y.abs() < r {
            let c = s(y, r);
            if lo < c && c < hi {
                add(c, &mut cuts, &mut n);
            }
            if lo < -c && -c < hi {
                add(-c, &mut cuts, &mut n);
            }
        }
    }
    let cuts = &mut cuts[..n];
    cuts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut total = 0.0f64;
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let sm = s((a + b) * 0.5, r);
        let top_lim = if sm < y1 { sm } else { y1 }; // min(y1, sm)
        let bot_lim = if -sm > y0 { -sm } else { y0 }; // max(y0, -sm)
        if top_lim <= bot_lim {
            continue;
        }
        let wd = b - a;
        let integral = if y1 >= sm || y0 <= -sm {
            integral_s(a, b, r)
        } else {
            0.0
        };
        let top = if y1 < sm { y1 * wd } else { integral };
        let bottom = if y0 > -sm { y0 * wd } else { -integral };
        total += top - bottom;
    }
    total.clamp(0.0, 1.0)
}

/// `(t0, f0, f1, t1)`: the disc touches columns `[t0, t1)` of the row and
/// fully covers `[f0, f1)`, clipped to `[0, width]`.
type Profile = (i64, i64, i64, i64);

fn profile(cx: f64, y0: f64, y1: f64, r: f64, width: i64) -> Option<Profile> {
    if r <= 0.0 || y0 >= r || y1 <= -r {
        return None;
    }
    let near = if y0 <= 0.0 && 0.0 <= y1 {
        0.0
    } else {
        let (a, b) = (y0.abs(), y1.abs());
        if b < a { b } else { a }
    };
    let far = {
        let (a, b) = (y0.abs(), y1.abs());
        if b > a { b } else { a }
    };
    let wo = s(near, r);
    let t0 = floor_i(cx - wo);
    let t1 = ceil_i(cx + wo);
    let (f0, f1) = if far < r {
        let wi = s(far, r);
        let f0 = ceil_i(cx - wi);
        let f1 = floor_i(cx + wi);
        if f1 <= f0 { (t1, t1) } else { (f0, f1) }
    } else {
        (t1, t1)
    };
    let clip = |v: i64| v.clamp(0, width);
    let (t0, f0, f1, t1) = (clip(t0), clip(f0), clip(f1), clip(t1));
    if t1 <= t0 {
        return None;
    }
    Some((t0, f0, f1, t1))
}

/// 0: outside, 1: partly covered, 2: fully covered.
#[inline]
fn state(p: Option<Profile>, i: i64) -> u8 {
    match p {
        None => 0,
        Some((t0, f0, f1, t1)) => {
            if i < t0 || i >= t1 {
                0
            } else if f0 <= i && i < f1 {
                2
            } else {
                1
            }
        }
    }
}

/// `RingBatch::flags`: the pixel is fully inside the outer disc.
pub const OUTER_FULL: u8 = 1;
/// `RingBatch::flags`: the inner disc covers part of the pixel.
pub const INNER_PARTIAL: u8 = 2;

/// Pixels of one ring waiting to be painted: partly covered ones, as
/// columns (struct of arrays) for `Kernels::ring_cells`, and fully covered
/// ones from short runs. Batching the pixels of many rows fills vector
/// lanes even for small circles, whose runs are a few pixels long. The
/// pixels are distinct, so the order they are painted in does not change
/// the result.
struct RingBatch {
    xs: [i64; RingBatch::CAP],
    ys: [i64; RingBatch::CAP],
    flags: [u8; RingBatch::CAP],
    cov: [f64; RingBatch::CAP],
    n: usize,
    full_xs: [i64; RingBatch::CAP],
    full_ys: [i64; RingBatch::CAP],
    n_full: usize,
}

impl RingBatch {
    const CAP: usize = 64;
    const ONES: [f64; RingBatch::CAP] = [1.0; RingBatch::CAP];

    fn new() -> RingBatch {
        RingBatch {
            xs: [0; RingBatch::CAP],
            ys: [0; RingBatch::CAP],
            flags: [0; RingBatch::CAP],
            cov: [0.0; RingBatch::CAP],
            n: 0,
            full_xs: [0; RingBatch::CAP],
            full_ys: [0; RingBatch::CAP],
            n_full: 0,
        }
    }

    /// Compute the coverage of the batched pixels and paint them.
    #[allow(clippy::too_many_arguments)]
    fn flush<S: SpanSink, K: Kernels + ?Sized>(
        &mut self,
        sink: &mut S,
        k: &K,
        cx: f64,
        cy: f64,
        r_out: f64,
        r_in: f64,
    ) {
        let n = std::mem::take(&mut self.n);
        if n > 0 {
            let (xs, ys) = (&self.xs[..n], &self.ys[..n]);
            k.ring_cells(
                &mut self.cov[..n],
                xs,
                ys,
                &self.flags[..n],
                cx,
                cy,
                r_out,
                r_in,
            );
            sink.cells(xs, ys, &self.cov[..n]);
        }
        let n = std::mem::take(&mut self.n_full);
        if n > 0 {
            sink.cells(
                &self.full_xs[..n],
                &self.full_ys[..n],
                &RingBatch::ONES[..n],
            );
        }
    }
}

/// Fully covered runs at most this long join the batch (one scattered
/// blend instead of a span each: the runs of small circles are short).
const SHORT_RUN: i64 = 8;

/// Fill the disc of radius `r` around `(cx, cy)`.
pub fn fill_disc<S: SpanSink, K: Kernels + ?Sized>(
    sink: &mut S,
    k: &K,
    cx: f64,
    cy: f64,
    r: f64,
    antialias: bool,
) {
    fill_ring(sink, k, cx, cy, -1.0, r, antialias);
}

/// Fill the points at distance d from `(cx, cy)` with `r_in <= d <= r_out`.
pub fn fill_ring<S: SpanSink, K: Kernels + ?Sized>(
    sink: &mut S,
    k: &K,
    cx: f64,
    cy: f64,
    r_in: f64,
    r_out: f64,
    antialias: bool,
) {
    if r_out <= 0.0 || r_in >= r_out {
        return;
    }
    if !antialias {
        ring_sampled(sink, cx, cy, r_in, r_out);
        return;
    }
    let width = sink.width();
    let j0 = sink.y_lo().max(floor_i(cy - r_out));
    let j1 = sink.y_hi().min(ceil_i(cy + r_out));
    let mut batch = RingBatch::new();
    let mut j = j0;
    while j < j1 {
        let y0 = j as f64 - cy;
        let y1 = y0 + 1.0;
        let Some(outer) = profile(cx, y0, y1, r_out, width) else {
            j += 1;
            continue;
        };
        let inner = profile(cx, y0, y1, r_in, width);
        let mut cuts = [0i64; 8];
        let mut n = 0;
        for v in [outer.0, outer.1, outer.2, outer.3] {
            cuts[n] = v;
            n += 1;
        }
        if let Some(p) = inner {
            for v in [p.0, p.1, p.2, p.3] {
                cuts[n] = v;
                n += 1;
            }
        }
        let cuts = &mut cuts[..n];
        cuts.sort_unstable();
        let mut prev = cuts[0];
        for &q in cuts[1..].iter() {
            if q == prev {
                continue;
            }
            let p = prev;
            prev = q;
            let so = state(Some(outer), p);
            let si = state(inner, p);
            if so == 0 || si == 2 {
                continue;
            }
            if !K::BATCH {
                // Pixel by pixel (the scalar kernels).
                if so == 2 && si == 0 {
                    sink.span(j, p, q, 1.0);
                    continue;
                }
                for i in p..q {
                    let u0 = i as f64 - cx;
                    let mut cov = if so == 2 {
                        1.0
                    } else {
                        cell_area(u0, u0 + 1.0, y0, y1, r_out)
                    };
                    if si == 1 {
                        cov -= cell_area(u0, u0 + 1.0, y0, y1, r_in);
                    }
                    if cov > COVERAGE_EPS {
                        sink.span(j, i, i + 1, cov);
                    }
                }
                continue;
            }
            if so == 2 && si == 0 && q - p > SHORT_RUN {
                sink.span(j, p, q, 1.0);
                continue;
            }
            if so == 2 && si == 0 {
                for i in p..q {
                    if batch.n_full == RingBatch::CAP {
                        batch.flush(sink, k, cx, cy, r_out, r_in);
                    }
                    let b = batch.n_full;
                    (batch.full_xs[b], batch.full_ys[b]) = (i, j);
                    batch.n_full += 1;
                }
                continue;
            }
            let flags =
                if so == 2 { OUTER_FULL } else { 0 } | if si == 1 { INNER_PARTIAL } else { 0 };
            for i in p..q {
                if batch.n == RingBatch::CAP {
                    batch.flush(sink, k, cx, cy, r_out, r_in);
                }
                let b = batch.n;
                (batch.xs[b], batch.ys[b], batch.flags[b]) = (i, j, flags);
                batch.n += 1;
            }
        }
        j += 1;
    }
    batch.flush(sink, k, cx, cy, r_out, r_in);
}

fn ring_sampled<S: SpanSink>(sink: &mut S, cx: f64, cy: f64, r_in: f64, r_out: f64) {
    let width = sink.width();
    let j0 = sink.y_lo().max(floor_i(cy - r_out));
    let j1 = sink.y_hi().min(ceil_i(cy + r_out).saturating_add(1));
    let mut j = j0;
    while j < j1 {
        let dy = j as f64 + 0.5 - cy;
        j += 1;
        let row = j - 1;
        if dy.abs() > r_out {
            continue;
        }
        let half = s(dy, r_out);
        let a = 0i64.max(ceil_i(cx - half - 0.5));
        let b = width.min(floor_i(cx + half - 0.5).saturating_add(1));
        if b <= a {
            continue;
        }
        if r_in > 0.0 && dy.abs() < r_in {
            let hole = s(dy, r_in);
            let h0 = floor_i(cx - hole - 0.5).saturating_add(1);
            let h1 = ceil_i(cx + hole - 0.5);
            if h1 > h0 {
                if b.min(h0) > a {
                    sink.span(row, a, b.min(h0), 1.0);
                }
                if b > a.max(h1) {
                    sink.span(row, a.max(h1), b, 1.0);
                }
                continue;
            }
        }
        sink.span(row, a, b, 1.0);
    }
}
