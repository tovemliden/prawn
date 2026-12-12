//! Scalar pixel kernels: the reference backend's rounding rule, operation for operation.
//!
//! The reference (`prawn.backends.reference.composite`) evaluates, in
//! float64 and in exactly this order, `int(S * alpha + D * (1 - alpha) +
//! 0.5)`; Rust does not contract `a * b + c` into a fused multiply-add, so
//! the same expression gives the same bits, and the bytes match.

use super::{Kernels, Paint};
use crate::circle::{INNER_PARTIAL, OUTER_FULL, cell_area};

/// Coverage at or below this paints nothing; within this of 1 it counts as 1.
pub const COVERAGE_EPS: f64 = 1e-9;

#[inline]
pub fn snap(coverage: f64) -> f64 {
    if coverage >= 1.0 - COVERAGE_EPS {
        1.0
    } else {
        coverage
    }
}

#[inline]
pub fn blend_span(px: &mut [u8], paint: &Paint, alpha: f64) {
    let k = 1.0 - alpha;
    let [r, g, b, _] = paint.rgba;
    let cr = r as f64 * alpha;
    let cg = g as f64 * alpha;
    let cb = b as f64 * alpha;
    let ca = 255.0 * alpha;
    for p in px.as_chunks_mut::<4>().0 {
        p[0] = (cr + p[0] as f64 * k + 0.5) as u8;
        p[1] = (cg + p[1] as f64 * k + 0.5) as u8;
        p[2] = (cb + p[2] as f64 * k + 0.5) as u8;
        p[3] = (ca + p[3] as f64 * k + 0.5) as u8;
    }
}

#[inline]
pub fn blend_coverage<K: Kernels + ?Sized>(k: &K, px: &mut [u8], cov: &[f64], paint: &Paint) {
    // Runs of equal coverage blend as one span (the result is per pixel, so
    // grouping does not change it).
    let n = cov.len();
    let mut i = 0;
    while i < n {
        let c = cov[i];
        let mut j = i + 1;
        while j < n && cov[j] == c {
            j += 1;
        }
        if c > COVERAGE_EPS {
            let c = snap(c);
            let span = &mut px[4 * i..4 * j];
            if c == 1.0 && paint.solid {
                fill_solid(span, paint.rgba);
            } else {
                k.blend_span(span, paint, paint.unit_alpha * c);
            }
        }
        i = j;
    }
}

#[inline]
pub fn blend_cells<K: Kernels + ?Sized>(
    k: &K,
    px: &mut [u8],
    offsets: &[usize],
    cov: &[f64],
    paint: &Paint,
) {
    for (&o, &c) in offsets.iter().zip(cov) {
        if c > COVERAGE_EPS {
            let c = snap(c);
            let p = &mut px[o..o + 4];
            if c == 1.0 && paint.solid {
                fill_solid(p, paint.rgba);
            } else {
                k.blend_span(p, paint, paint.unit_alpha * c);
            }
        }
    }
}

#[inline]
pub fn fill_solid(px: &mut [u8], rgba: [u8; 4]) {
    for p in px.as_chunks_mut::<4>().0 {
        *p = rgba;
    }
}

#[inline]
pub fn composite_span(dst: &mut [u8], src: &[u8], opacity: f64) {
    for (d, s) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<4>().0)
    {
        let sa = s[3];
        if sa == 0 {
            continue;
        }
        let k = 1.0 - sa as f64 / 255.0 * opacity;
        d[0] = (s[0] as f64 * opacity + d[0] as f64 * k + 0.5) as u8;
        d[1] = (s[1] as f64 * opacity + d[1] as f64 * k + 0.5) as u8;
        d[2] = (s[2] as f64 * opacity + d[2] as f64 * k + 0.5) as u8;
        d[3] = (sa as f64 * opacity + d[3] as f64 * k + 0.5) as u8;
    }
}

#[inline]
pub fn prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
    let mut run = 0.0f64;
    for ((c, d), out) in cells.iter().zip(deltas).zip(cov.iter_mut()) {
        run += d;
        *out = run + c;
    }
    run
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ring_cells(
    out: &mut [f64],
    xs: &[i64],
    ys: &[i64],
    flags: &[u8],
    cx: f64,
    cy: f64,
    r_out: f64,
    r_in: f64,
) {
    for (((cov, &i), &j), &f) in out.iter_mut().zip(xs).zip(ys).zip(flags) {
        let u0 = i as f64 - cx;
        let y0 = j as f64 - cy;
        let y1 = y0 + 1.0;
        let mut c = if f & OUTER_FULL != 0 {
            1.0
        } else {
            cell_area(u0, u0 + 1.0, y0, y1, r_out)
        };
        if f & INNER_PARTIAL != 0 {
            c -= cell_area(u0, u0 + 1.0, y0, y1, r_in);
        }
        *cov = c;
    }
}

#[inline]
pub fn edge_cells(cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
    for (c, cell) in (c0..).zip(cells.iter_mut()) {
        let cf = c as f64;
        let c1f = (c + 1) as f64;
        let p = if xa > cf { xa } else { cf };
        let q = if xb < c1f { xb } else { c1f };
        let left = if cf > xa { cf - xa } else { 0.0 };
        *cell += dydx * ((q - p) * (c1f - (p + q) * 0.5) + left);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Scalar;

    #[test]
    fn opaque_full_coverage_stores_the_color() {
        let mut px = [10u8, 20, 30, 40, 0, 0, 0, 0];
        let p = Paint::new([200, 100, 50, 255]);
        blend_coverage(&Scalar, &mut px, &[1.0 - 1e-10, 1.0], &p);
        assert_eq!(px, [200, 100, 50, 255, 200, 100, 50, 255]);
    }

    #[test]
    fn tiny_coverage_paints_nothing() {
        let mut px = [10u8, 20, 30, 40];
        blend_coverage(&Scalar, &mut px, &[1e-9], &Paint::new([255, 255, 255, 255]));
        assert_eq!(px, [10, 20, 30, 40]);
    }

    #[test]
    fn half_coverage_rounds_half_up() {
        // 255 * 0.5 + 0 + 0.5 = 128.0 -> 128
        let mut px = [0u8; 4];
        blend_span(&mut px, &Paint::new([255, 255, 255, 255]), 0.5);
        assert_eq!(px, [128, 128, 128, 128]);
    }

    #[test]
    fn layer_composite_skips_transparent_pixels() {
        let mut dst = [9u8, 9, 9, 9, 100, 0, 0, 255];
        composite_span(&mut dst, &[0, 0, 0, 0, 255, 255, 255, 255], 0.5);
        assert_eq!(dst[..4], [9, 9, 9, 9]);
        // 255 * 0.5 + 100 * 0.5 + 0.5 = 178 ; alpha 127.5 + 127.5 + 0.5 = 255
        assert_eq!(dst[4..], [178, 128, 128, 255]);
    }
}
