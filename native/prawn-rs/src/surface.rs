//! Span sinks: where rasterizers send coverage (the reference's `Painter`).
//!
//! Rasterizers clip to `[0, width) x [y_lo, y_hi)` themselves and call
//! [`SpanSink::span`] (one coverage for a run of pixels) or
//! [`SpanSink::row`] (one coverage per pixel). [`PaintSink`] blends a paint
//! into a band of rows through the kernels and records the bounding box of
//! what it touched, so a layer composites only that.

use crate::kernels::scalar::{COVERAGE_EPS, fill_solid, snap};
use crate::kernels::{Kernels, Paint};

pub trait SpanSink {
    fn width(&self) -> i64;
    fn y_lo(&self) -> i64;
    fn y_hi(&self) -> i64;
    /// Pixels `[x0, x1)` of row `y` get `coverage` (raw: not yet snapped).
    fn span(&mut self, y: i64, x0: i64, x1: i64, coverage: f64);
    /// Pixels `x0 .. x0 + cov.len()` of row `y` get one raw coverage each.
    fn row(&mut self, y: i64, x0: i64, cov: &[f64]) {
        let n = cov.len();
        let mut i = 0;
        while i < n {
            let c = cov[i];
            let mut j = i + 1;
            while j < n && cov[j] == c {
                j += 1;
            }
            if c > COVERAGE_EPS {
                self.span(y, x0 + i as i64, x0 + j as i64, c);
            }
            i = j;
        }
    }
    /// Pixel `(xs[k], ys[k])` gets raw coverage `cov[k]`; the pixels are
    /// distinct and inside the sink's rows and columns.
    fn cells(&mut self, xs: &[i64], ys: &[i64], cov: &[f64]) {
        cells_as_rows(self, xs, ys, cov)
    }
}

/// Group scattered pixels into runs of adjacent pixels of one row, for
/// `SpanSink::row`: the default of `SpanSink::cells`.
pub fn cells_as_rows<S: SpanSink + ?Sized>(sink: &mut S, xs: &[i64], ys: &[i64], cov: &[f64]) {
    let n = xs.len().min(ys.len()).min(cov.len());
    let mut s = 0;
    while s < n {
        let mut e = s + 1;
        while e < n && ys[e] == ys[s] && xs[e] == xs[e - 1] + 1 {
            e += 1;
        }
        sink.row(ys[s], xs[s], &cov[s..e]);
        s = e;
    }
}

/// The region painted on a surface: `[x_min, x_max) x [y_min, y_max)`.
#[derive(Debug, Clone, Copy)]
pub struct BBox {
    pub x_min: i64,
    pub x_max: i64,
    pub y_min: i64,
    pub y_max: i64,
}

impl BBox {
    pub fn empty() -> BBox {
        BBox {
            x_min: i64::MAX,
            x_max: i64::MIN,
            y_min: i64::MAX,
            y_max: i64::MIN,
        }
    }

    #[inline]
    pub fn mark(&mut self, y: i64, x0: i64, x1: i64) {
        self.x_min = self.x_min.min(x0);
        self.x_max = self.x_max.max(x1);
        self.y_min = self.y_min.min(y);
        self.y_max = self.y_max.max(y + 1);
    }

    pub fn is_empty(&self) -> bool {
        self.x_min >= self.x_max || self.y_min >= self.y_max
    }
}

/// Rows `[y_lo, y_hi)` of a premultiplied RGBA8 buffer `width` pixels wide;
/// `buf` holds exactly those rows.
pub struct PaintSink<'a, K: Kernels + ?Sized> {
    pub kernels: &'a K,
    pub buf: &'a mut [u8],
    pub width: i64,
    pub y_lo: i64,
    pub y_hi: i64,
    pub bbox: &'a mut BBox,
    pub paint: Paint,
}

impl<K: Kernels + ?Sized> PaintSink<'_, K> {
    #[inline]
    fn pixels(&mut self, y: i64, x0: i64, x1: i64) -> &mut [u8] {
        let o = 4 * ((y - self.y_lo) * self.width + x0) as usize;
        let e = o + 4 * (x1 - x0) as usize;
        &mut self.buf[o..e]
    }
}

impl<K: Kernels + ?Sized> SpanSink for PaintSink<'_, K> {
    fn width(&self) -> i64 {
        self.width
    }
    fn y_lo(&self) -> i64 {
        self.y_lo
    }
    fn y_hi(&self) -> i64 {
        self.y_hi
    }

    #[inline]
    fn span(&mut self, y: i64, x0: i64, x1: i64, coverage: f64) {
        if coverage <= COVERAGE_EPS || self.paint.rgba[3] == 0 || x1 <= x0 {
            return;
        }
        let c = snap(coverage);
        self.bbox.mark(y, x0, x1);
        let paint = self.paint;
        let k = self.kernels;
        let px = self.pixels(y, x0, x1);
        if c == 1.0 && paint.solid {
            fill_solid(px, paint.rgba);
        } else {
            k.blend_span(px, &paint, paint.unit_alpha * c);
        }
    }

    #[inline]
    fn row(&mut self, y: i64, x0: i64, cov: &[f64]) {
        if cov.is_empty() || self.paint.rgba[3] == 0 {
            return;
        }
        // Mark only the painted extent (a layer's bounding box is an
        // optimization; marking a few unpainted columns would be harmless).
        let first = cov.iter().position(|&c| c > COVERAGE_EPS);
        let Some(first) = first else { return };
        let last = cov.iter().rposition(|&c| c > COVERAGE_EPS).unwrap_or(first);
        self.bbox.mark(y, x0 + first as i64, x0 + last as i64 + 1);
        let paint = self.paint;
        let k = self.kernels;
        let px = self.pixels(y, x0 + first as i64, x0 + last as i64 + 1);
        k.blend_coverage(px, &cov[first..=last], &paint);
    }

    #[inline]
    fn cells(&mut self, xs: &[i64], ys: &[i64], cov: &[f64]) {
        if self.paint.rgba[3] == 0 {
            return;
        }
        let mut offsets = [0usize; CELLS];
        let mut i = 0;
        let n = xs.len().min(ys.len()).min(cov.len());
        while i < n {
            let m = (n - i).min(CELLS);
            for k in i..i + m {
                let (x, y) = (xs[k], ys[k]);
                assert!(0 <= x && x < self.width && self.y_lo <= y && y < self.y_hi);
                offsets[k - i] = 4 * ((y - self.y_lo) * self.width + x) as usize;
                if cov[k] > COVERAGE_EPS {
                    self.bbox.mark(y, x, x + 1);
                }
            }
            let paint = self.paint;
            let cv = &cov[i..i + m];
            self.kernels
                .blend_cells(self.buf, &offsets[..m], cv, &paint);
            i += m;
        }
    }
}

/// Pixels per `Kernels::blend_cells` call from `PaintSink::cells`.
const CELLS: usize = 64;
