//! Kernel dispatch: the per-pixel inner loops, behind one trait.
//!
//! The renderer (`crate::render`) is generic over [`Kernels`]; every
//! rasterizer and the compositor reach pixels only through it. The default
//! methods are the scalar kernels (`scalar`), the exact port of the
//! reference backend's rounding rule (DESIGN.md 6). A SIMD variant
//! (`avx512` for `rust-avx512`, `avx2` for `rust-avx2`, `neon` for
//! `rust-neon`, `amx` for the experimental `rust-amx`) is a
//! type that overrides the methods it accelerates, plus a line in
//! [`Variant`]; the
//! scalar code stays untouched, and the rasterizers reach the per-pixel
//! loops only through this trait (with `BATCH` choosing, for circles,
//! between painting pixel by pixel and in batches). Every override must
//! give the same bytes as the default (`tests/simd.rs` and
//! `tests/simd_neon.rs` compare the variants bit for bit and byte for
//! byte). The one exception is `amx`, whose row prefix sum is exact fixed
//! point instead of sequential float64 (see `amx`; `tests/amx.rs` compares
//! it with the scalar fixed-point sum).

pub mod amx;
pub mod avx2;
pub mod avx512;
pub mod neon;
pub mod scalar;

use crate::dl::{DisplayList, DlError};
use crate::render::{Options, render, render_fresh};

/// A straight-alpha RGBA8 paint, with the values the rounding rule needs.
#[derive(Debug, Clone, Copy)]
pub struct Paint {
    pub rgba: [u8; 4],
    /// `a / 255` (float64, as the reference computes it).
    pub unit_alpha: f64,
    /// Opaque: full coverage stores `rgba` exactly.
    pub solid: bool,
}

impl Paint {
    pub fn new(rgba: [u8; 4]) -> Paint {
        Paint {
            rgba,
            unit_alpha: rgba[3] as f64 / 255.0,
            solid: rgba[3] == 255,
        }
    }
}

/// The pixel kernels. All slices hold whole RGBA8 pixels (length a multiple of 4).
pub trait Kernels: Sync + Send {
    /// Whether rasterizers batch scattered pixels (`ring_cells`, then
    /// `SpanSink::cells` and `blend_cells`) instead of painting pixel by
    /// pixel. Both give the same bytes; batching pays off only for vector
    /// kernels (for the scalar ones it costs a few percent).
    const BATCH: bool = false;

    /// Source-over of `paint` at `alpha = unit_alpha * coverage` onto `px`:
    /// each channel becomes `floor(S * alpha + D * (1 - alpha) + 0.5)`.
    #[inline]
    fn blend_span(&self, px: &mut [u8], paint: &Paint, alpha: f64) {
        scalar::blend_span(px, paint, alpha)
    }

    /// Source-over of per-pixel coverages `cov` (one per pixel of `px`,
    /// raw: not yet snapped) of `paint` onto `px`. Coverage at or below
    /// 1e-9 paints nothing; within 1e-9 of 1 counts as 1.
    #[inline]
    fn blend_coverage(&self, px: &mut [u8], cov: &[f64], paint: &Paint) {
        scalar::blend_coverage(self, px, cov, paint)
    }

    /// Source-over of `paint` onto scattered pixels: the pixel at byte
    /// offset `offsets[k]` of `px` gets raw coverage `cov[k]`, as
    /// `blend_coverage` would give it. Offsets must be distinct (a pixel
    /// listed twice may be blended once) and `offsets[k] + 4 <= px.len()`
    /// (else this panics, as slice indexing does).
    #[inline]
    fn blend_cells(&self, px: &mut [u8], offsets: &[usize], cov: &[f64], paint: &Paint) {
        scalar::blend_cells(self, px, offsets, cov, paint)
    }

    /// Composite premultiplied layer pixels `src` onto `dst` at `opacity`:
    /// `floor(L * opacity + D * (1 - (L_a / 255) * opacity) + 0.5)`, pixels
    /// with `L_a = 0` untouched.
    #[inline]
    fn composite_span(&self, dst: &mut [u8], src: &[u8], opacity: f64) {
        scalar::composite_span(dst, src, opacity)
    }

    /// Prefix-sum one polygon row: `cov[k] = run_k + cells[k]` for `k` in
    /// `0..cells.len()`, where `run_k` is the running sum of `deltas[..=k]`
    /// starting from 0, summed in column order. Returns the final running
    /// sum. (Sequential float order matters: this must match the reference.)
    #[inline]
    fn prefix_row(&self, cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        scalar::prefix_row(cells, deltas, cov)
    }

    /// `prefix_row`, then set `cells[k]` and `deltas[k]` to 0 for the same
    /// `k` (the shortest of the three slices; the polygon filler's per-row
    /// reset), in one pass where a kernel can.
    #[inline]
    fn prefix_row_take(&self, cells: &mut [f64], deltas: &mut [f64], cov: &mut [f64]) -> f64 {
        let run = self.prefix_row(cells, deltas, cov);
        let n = cells.len().min(deltas.len()).min(cov.len());
        cells[..n].fill(0.0);
        deltas[..n].fill(0.0);
        run
    }

    /// Ring coverage of pixels `(xs[k], ys[k])`, around `(cx, cy)`:
    /// `out[k]` becomes 1 if `flags[k]` has `circle::OUTER_FULL`, else the
    /// outer disc's area in the pixel (`circle::cell_area` with `r_out`,
    /// on `[x - cx, x - cx + 1] x [y - cy, y - cy + 1]`), minus the inner
    /// disc's area if `flags[k]` has `circle::INNER_PARTIAL`. (`out`,
    /// `xs`, `ys` and `flags` have the same length.)
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn ring_cells(
        &self,
        out: &mut [f64],
        xs: &[i64],
        ys: &[i64],
        flags: &[u8],
        cx: f64,
        cy: f64,
        r_out: f64,
        r_in: f64,
    ) {
        scalar::ring_cells(out, xs, ys, flags, cx, cy, r_out, r_in)
    }

    /// The per-column areas of one polygon edge piece spanning columns
    /// `c0 .. c0 + cells.len()` (`xa <= xb`, `dydx` its signed height per
    /// unit of x): `cells[k] += dydx * ((q - p) * (c + 1 - (p + q) / 2) +
    /// left)` with `c = c0 + k`, `p = max(xa, c)`, `q = min(xb, c + 1)` and
    /// `left = max(c - xa, 0)`, in the reference's float order.
    #[inline]
    fn edge_cells(&self, cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
        scalar::edge_cells(cells, c0, xa, xb, dydx)
    }
}

/// The portable scalar kernels: the trait's default methods.
#[derive(Debug, Clone, Copy, Default)]
pub struct Scalar;

impl Kernels for Scalar {}

/// The kernel variants this build knows. A variant is selected by name
/// from Python (`prawn_rs._native.render(kernel=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Scalar,
    /// AVX2 kernels (no FMA), `avx2::Avx2`; x86-64 only.
    Avx2,
    /// NEON kernels, `neon::Neon`; aarch64 only.
    Neon,
    /// AVX-512 (F, BW, VL, DQ) kernels, `avx512::Avx512`; x86-64 only.
    Avx512,
    /// Experimental: AVX-512 plus an AMX row prefix sum, `amx::Amx`;
    /// x86-64 Linux with AMX-TILE/INT8 and the OS permission.
    Amx,
}

/// Environment variable naming kernel variants to treat as unsupported
/// (comma-separated names, e.g. `avx512,avx2`): forces the fallback paths on a
/// CPU that has the features, for testing.
pub const DISABLE_ENV: &str = "PRAWN_RS_DISABLE";

/// Whether `name` is listed in `PRAWN_RS_DISABLE` (read now: variants
/// read it once, see `avx512::Avx512::new`).
pub fn disabled_by_env(name: &str) -> bool {
    std::env::var(DISABLE_ENV).is_ok_and(|v| disabled_in(&v, name))
}

/// Whether `name` is listed in `list`, a `PRAWN_RS_DISABLE` value.
pub fn disabled_in(list: &str, name: &str) -> bool {
    list.split(',').any(|n| n.trim() == name)
}

impl Variant {
    /// Worst to best (then the experimental ones): `kernels()` in Python
    /// lists the supported ones in reverse. (`neon` and the x86 variants
    /// are never supported on the same CPU.)
    pub const ALL: &'static [Variant] = &[
        Variant::Scalar,
        Variant::Neon,
        Variant::Avx2,
        Variant::Avx512,
        Variant::Amx,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Variant::Scalar => "scalar",
            Variant::Avx2 => "avx2",
            Variant::Neon => "neon",
            Variant::Avx512 => "avx512",
            Variant::Amx => "amx",
        }
    }

    pub fn from_name(name: &str) -> Option<Variant> {
        Variant::ALL.iter().copied().find(|v| v.name() == name)
    }

    /// Experimental variants (`amx`) are never chosen automatically.
    pub fn experimental(self) -> bool {
        self == Variant::Amx
    }

    /// Whether this CPU can run the variant (runtime feature detection),
    /// and it is not disabled by `PRAWN_RS_DISABLE` (as of the first call:
    /// the answer never changes within a process).
    pub fn supported(self) -> bool {
        match self {
            Variant::Scalar => true,
            Variant::Avx2 => avx2::Avx2::new().is_some(),
            Variant::Neon => neon::Neon::new().is_some(),
            Variant::Avx512 => avx512::Avx512::new().is_some(),
            Variant::Amx => amx::Amx::new().is_some(),
        }
    }

    /// Why the variant is unsupported here (None if it is supported).
    pub fn unavailable_reason(self) -> Option<String> {
        match self {
            Variant::Scalar => None,
            Variant::Avx2 => avx2::Avx2::new()
                .is_none()
                .then(|| "the CPU lacks AVX2, or PRAWN_RS_DISABLE lists avx2".into()),
            Variant::Neon => neon::Neon::new()
                .is_none()
                .then(|| "not an aarch64 CPU (NEON), or PRAWN_RS_DISABLE lists neon".into()),
            Variant::Avx512 => avx512::Avx512::new().is_none().then(|| {
                "the CPU lacks AVX-512 F/BW/VL/DQ, or PRAWN_RS_DISABLE lists avx512".into()
            }),
            Variant::Amx => amx::Amx::status().err().map(|e| e.reason()),
        }
    }

    /// `render` into a new image's uninitialized memory (`render::render_fresh`).
    pub fn render_fresh(
        self,
        dl: &DisplayList,
        target: &mut [std::mem::MaybeUninit<u8>],
        width: usize,
        height: usize,
        opts: Options,
    ) -> Result<(), DlError> {
        match self {
            Variant::Scalar => render_fresh(&Scalar, dl, target, width, height, opts),
            Variant::Avx2 => match avx2::Avx2::new() {
                Some(k) => render_fresh(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"avx2\" is not supported on this CPU".into(),
                )),
            },
            Variant::Neon => match neon::Neon::new() {
                Some(k) => render_fresh(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"neon\" is not supported on this CPU".into(),
                )),
            },
            Variant::Avx512 => match avx512::Avx512::new() {
                Some(k) => render_fresh(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"avx512\" is not supported on this CPU".into(),
                )),
            },
            Variant::Amx => match amx::Amx::new() {
                Some(k) => render_fresh(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"amx\" is not supported on this CPU".into(),
                )),
            },
        }
    }

    /// Render with this variant's kernels (an error if the CPU lacks them).
    pub fn render(
        self,
        dl: &DisplayList,
        target: &mut [u8],
        width: usize,
        height: usize,
        opts: Options,
    ) -> Result<(), DlError> {
        match self {
            Variant::Scalar => render(&Scalar, dl, target, width, height, opts),
            Variant::Avx2 => match avx2::Avx2::new() {
                Some(k) => render(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"avx2\" is not supported on this CPU".into(),
                )),
            },
            Variant::Neon => match neon::Neon::new() {
                Some(k) => render(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"neon\" is not supported on this CPU".into(),
                )),
            },
            Variant::Avx512 => match avx512::Avx512::new() {
                Some(k) => render(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"avx512\" is not supported on this CPU".into(),
                )),
            },
            Variant::Amx => match amx::Amx::new() {
                Some(k) => render(&k, dl, target, width, height, opts),
                None => Err(DlError(
                    "kernel \"amx\" is not supported on this CPU".into(),
                )),
            },
        }
    }
}
