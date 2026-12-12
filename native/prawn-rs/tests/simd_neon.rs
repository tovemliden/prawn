//! The NEON kernels against the scalar kernels: every kernel on randomized
//! and adversarial inputs (`simd_cases`), and whole renders, must give the
//! same bits (coverage) and the same bytes (pixels). Off aarch64 (or with
//! `PRAWN_RS_DISABLE=neon`) the tests have nothing to compare and pass
//! vacuously (they say so). To run them on an x86-64 host, see "Testing
//! on aarch64" in the README (qemu user-mode emulation).

mod common;
#[macro_use]
mod simd_cases;

use prawn_rs::kernels::Variant;
use prawn_rs::kernels::neon::Neon;

fn simd() -> Option<Neon> {
    let k = Neon::new();
    if k.is_none() {
        eprintln!("NEON not available (not aarch64, or disabled): nothing to compare");
    }
    k
}

kernel_tests!(simd);

#[test]
fn the_variant_is_listed_and_renders() {
    simd_cases::the_variant_is_listed_and_renders(Variant::Neon, "neon");
}

/// On aarch64 the variant is always there (NEON is mandatory), unless
/// disabled; elsewhere never.
#[test]
fn neon_is_available_exactly_on_aarch64() {
    let disabled = prawn_rs::kernels::disabled_by_env("neon");
    let expected = cfg!(target_arch = "aarch64") && !disabled;
    assert_eq!(Neon::new().is_some(), expected);
    assert_eq!(Variant::Neon.supported(), expected);
    assert_eq!(Variant::Neon.unavailable_reason().is_none(), expected);
    assert_eq!(Neon::detect().is_some(), cfg!(target_arch = "aarch64"));
}

#[test]
fn atan2_matches_scalar_bit_for_bit() {
    let Some(k) = simd() else { return };
    simd_cases::atan2_matches_scalar_bit_for_bit(2, |y, x| {
        let (y, x) = (y.try_into().unwrap(), x.try_into().unwrap());
        k.atan2_2(y, x).to_vec()
    });
}

/// Pixel rows of every length around the 4-pixel step and the 16-pixel
/// skip block, with spans that start and end mid-block (the tails go
/// through a padded copy).
#[test]
fn span_kernels_handle_every_tail() {
    use prawn_rs::kernels::{Kernels, Paint, Scalar};
    let Some(k) = simd() else { return };
    let paint = Paint::new([200, 100, 50, 180]);
    for n in 0..70usize {
        for extra in 0..4 {
            let len = 4 * n + extra;
            let px: Vec<u8> = (0..len).map(|i| (i * 37 % 251) as u8).collect();
            let src: Vec<u8> = (0..len)
                .map(|i| {
                    if i % 4 == 3 {
                        (i * 11 % 256) as u8
                    } else {
                        (i % 7) as u8
                    }
                })
                .collect();
            let cov: Vec<f64> = (0..n).map(|i| (i % 5) as f64 / 4.0).collect();
            let (mut a, mut b) = (px.clone(), px.clone());
            Scalar.blend_span(&mut a, &paint, 0.3);
            k.blend_span(&mut b, &paint, 0.3);
            assert_eq!(a, b, "blend_span {len}");
            let (mut a, mut b) = (px.clone(), px.clone());
            Scalar.blend_coverage(&mut a, &cov, &paint);
            k.blend_coverage(&mut b, &cov, &paint);
            assert_eq!(a, b, "blend_coverage {len}");
            let (mut a, mut b) = (px.clone(), px.clone());
            Scalar.composite_span(&mut a, &src, 0.7);
            k.composite_span(&mut b, &src, 0.7);
            assert_eq!(a, b, "composite_span {len}");
        }
    }
}
