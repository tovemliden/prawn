//! The forced-disabled path: with `PRAWN_RS_DISABLE=avx512` the AVX-512
//! variant reports itself unsupported (as on a CPU without the features)
//! and refuses to render, while the scalar variant is unaffected. A test
//! binary of its own, with one test, so setting the variable races nothing.

mod common;

use common::Dl;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::avx512::Avx512;
use prawn_rs::kernels::{DISABLE_ENV, Variant, disabled_in};
use prawn_rs::render::Options;

#[test]
fn disabling_avx512_falls_back_to_unsupported() {
    // SAFETY: the only test in this binary; no other thread reads the environment.
    unsafe { std::env::set_var(DISABLE_ENV, "amx, avx512") };
    assert!(Avx512::new().is_none());
    assert!(!Variant::Avx512.supported());
    assert!(Variant::Scalar.supported());
    let mut d = Dl::new(8.0, 8.0);
    d.triangle();
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * 64];
    let err = Variant::Avx512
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
    assert!(Avx512::new().is_none());
    assert!(!Variant::Avx512.supported());
    // Other names in the list do not disable it.
    assert!(!disabled_in("avx5120,scalar", "avx512"));
    assert!(!disabled_in("", "avx512"));
    assert!(disabled_in(" amx , avx512 ", "avx512"));
}
