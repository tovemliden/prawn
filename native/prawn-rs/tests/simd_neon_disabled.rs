//! The forced-disabled path: with `PRAWN_RS_DISABLE=neon` the NEON variant
//! reports itself unsupported (as off aarch64) and refuses to render, while
//! the scalar variant is unaffected. A test binary of its own, with one
//! test, so setting the variable races nothing. (Off aarch64 the variant is
//! unsupported anyway, and the test checks only that.)

mod common;

use common::Dl;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::neon::Neon;
use prawn_rs::kernels::{DISABLE_ENV, Variant, disabled_in};
use prawn_rs::render::Options;

#[test]
fn disabling_neon_falls_back_to_unsupported() {
    // SAFETY: the only test in this binary; no other thread reads the environment.
    unsafe { std::env::set_var(DISABLE_ENV, "avx512, neon") };
    assert!(Neon::new().is_none());
    assert_eq!(Neon::detect().is_some(), cfg!(target_arch = "aarch64"));
    assert!(!Variant::Neon.supported());
    let reason = Variant::Neon.unavailable_reason().expect("a reason");
    assert!(reason.contains("PRAWN_RS_DISABLE"), "{reason}");
    assert!(Variant::Scalar.supported());
    let mut d = Dl::new(8.0, 8.0);
    d.triangle();
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * 64];
    let err = Variant::Neon
        .render(&dl, &mut px, 8, 8, Options::default())
        .unwrap_err();
    assert!(err.0.contains("not supported"), "{}", err.0);
    assert!(px.iter().all(|&b| b == 0), "nothing rendered");
    Variant::Scalar
        .render(&dl, &mut px, 8, 8, Options::default())
        .unwrap();
    assert!(px.iter().any(|&b| b != 0));
    // Read once: clearing the variable later changes nothing.
    // SAFETY: as above.
    unsafe { std::env::remove_var(DISABLE_ENV) };
    assert!(Neon::new().is_none());
    assert!(!Variant::Neon.supported());
    assert!(!disabled_in("neon2,scalar", "neon"));
    assert!(disabled_in(" amx , neon ", "neon"));
}
