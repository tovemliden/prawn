//! prawn-rs: Rust rasterizer backends for prawn (DESIGN.md 7.2).
//!
//! * [`dl`]: the display list, parsed and fully validated (DISPLAYLIST.md 5);
//! * [`render`]: the band-parallel renderer, generic over [`kernels::Kernels`];
//! * [`kernels`]: the per-pixel kernels and their variants (`scalar`;
//!   `avx512` for the `rust-avx512` backend, `avx2` for `rust-avx2` and
//!   `neon` for `rust-neon`, same bytes; the experimental `amx`);
//! * [`glyphs`]: the `Glyphs` op (glyph masks), with [`maskcache`] keeping
//!   masks across renders;
//! * [`scanline`], [`circle`], [`rect`], [`stroke`]: the rasterizers, ports
//!   of the reference backend's (exact coverage, same float operations);
//! * [`atan2`]: prawn's own arctangent (circle coverage), the reference's
//!   definition, so circles are identical on every platform;
//! * `python` (feature `python`): the PyO3 module `prawn_rs._native`.

// `!(x > 0.0)` is deliberate throughout: it is also true for NaN, as in the
// reference's Python (`not x > 0.0`).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod atan2;
pub mod circle;
pub mod dl;
pub mod glyphs;
pub mod kernels;
pub mod maskcache;
pub mod rect;
pub mod render;
pub mod scanline;
pub mod stroke;
pub mod surface;

#[cfg(feature = "python")]
mod python;
