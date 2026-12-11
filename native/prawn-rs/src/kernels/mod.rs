//! Kernel dispatch: the per-pixel inner loops, behind one trait.
//!
//! The renderer (`crate::render`) is generic over [`Kernels`]; every
//! rasterizer and the compositor reach pixels only through it. The default
//! methods are the scalar kernels (`scalar`), the exact port of the
//! reference backend's rounding rule (DESIGN.md 6). A SIMD variant
//! (`rust-avx512`, `rust-amx`) is a new zero-sized type that overrides the
//! methods it accelerates, plus one line in [`Variant`]; the scalar code and
//! the rasterizers stay untouched. Every override must give the same bytes
//! as the default (the tests compare variants byte for byte).

pub mod scalar;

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
}

impl Variant {
    pub const ALL: &'static [Variant] = &[Variant::Scalar];

    pub fn name(self) -> &'static str {
        match self {
            Variant::Scalar => "scalar",
        }
    }

    pub fn from_name(name: &str) -> Option<Variant> {
        Variant::ALL.iter().copied().find(|v| v.name() == name)
    }

    /// Whether this CPU can run the variant (runtime feature detection).
    pub fn supported(self) -> bool {
        match self {
            Variant::Scalar => true,
        }
    }
}
