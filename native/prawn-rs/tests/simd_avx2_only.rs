//! `PRAWN_RS_DISABLE=avx512` alone leaves the AVX2 variant available (on a
//! CPU with AVX2): it is what `auto` falls back to on CPUs without AVX-512,
//! and the byte-for-byte checks of `tests/simd.rs` then still exercise it.
//! A test binary of its own, with one test, so setting the variable races
//! nothing.

use prawn_rs::kernels::avx2::Avx2;
use prawn_rs::kernels::avx512::Avx512;
use prawn_rs::kernels::{DISABLE_ENV, Variant};

#[test]
fn disabling_avx512_keeps_avx2() {
    // SAFETY: the only test in this binary; no other thread reads the environment.
    unsafe { std::env::set_var(DISABLE_ENV, "avx512") };
    assert!(Avx512::new().is_none());
    assert!(!Variant::Avx512.supported());
    assert_eq!(Avx2::new().is_some(), Avx2::detect().is_some());
    assert_eq!(Variant::Avx2.supported(), Avx2::detect().is_some());
    assert_eq!(
        Variant::Avx2.unavailable_reason().is_none(),
        Avx2::detect().is_some()
    );
    if Avx2::detect().is_none() {
        eprintln!("AVX2 not available: nothing more to check");
    }
}
