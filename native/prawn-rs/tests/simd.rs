//! The AVX-512 kernels against the scalar kernels: every kernel on
//! randomized and adversarial inputs (`simd_cases`), and whole renders,
//! must give the same bits (coverage) and the same bytes (pixels). On a CPU
//! without AVX-512 the tests have nothing to compare and pass vacuously
//! (they say so).

mod common;
#[macro_use]
mod simd_cases;

use prawn_rs::kernels::Variant;
use prawn_rs::kernels::avx512::Avx512;

fn simd() -> Option<Avx512> {
    let k = Avx512::new();
    if k.is_none() {
        eprintln!("AVX-512 (F, BW, VL, DQ) not available: nothing to compare");
    }
    k
}

kernel_tests!(simd);

#[test]
fn the_variant_is_listed_and_renders() {
    simd_cases::the_variant_is_listed_and_renders(Variant::Avx512, "avx512");
}

#[test]
fn atan2_matches_scalar_bit_for_bit() {
    let Some(k) = simd() else { return };
    simd_cases::atan2_matches_scalar_bit_for_bit(8, |y, x| {
        let (y, x) = (y.try_into().unwrap(), x.try_into().unwrap());
        k.atan2_8(y, x).to_vec()
    });
}
