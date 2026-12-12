//! The forced-disabled path: with `PRAWN_RS_DISABLE=amx` the AMX variant
//! reports itself unsupported (without asking the kernel for tile data)
//! and refuses to render, while the AVX-512 variant is unaffected. A test
//! binary of its own, with one test, so setting the variable races nothing.

mod common;

use common::Dl;
use prawn_rs::dl::DisplayList;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use prawn_rs::kernels::amx::ARCH_GET_XCOMP_PERM;
use prawn_rs::kernels::amx::{Amx, Unavailable};
use prawn_rs::kernels::{DISABLE_ENV, Variant};
use prawn_rs::render::Options;

#[test]
fn disabling_amx_falls_back_to_unsupported() {
    // SAFETY: the only test in this binary; no other thread reads the environment.
    unsafe { std::env::set_var(DISABLE_ENV, "amx") };
    assert_eq!(Amx::status().err(), Some(Unavailable::Disabled));
    assert!(!Variant::Amx.supported());
    assert_eq!(
        Variant::Amx.unavailable_reason().as_deref(),
        Some("disabled by PRAWN_RS_DISABLE")
    );
    // The kernel was not asked: the process has no tile-data permission.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let mut perm = 0u64;
        let r =
            prawn_rs::kernels::amx::arch_prctl(ARCH_GET_XCOMP_PERM, &mut perm as *mut u64 as u64);
        assert_eq!(r, 0);
        assert_eq!(perm & (1 << 18), 0, "XTILEDATA not requested: {perm:#x}");
    }
    let mut d = Dl::new(8.0, 8.0);
    d.triangle();
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * 64];
    let err = Variant::Amx
        .render(&dl, &mut px, 8, 8, Options::default())
        .unwrap_err();
    assert!(err.0.contains("not supported"), "{}", err.0);
    assert_eq!(
        Variant::Avx512.supported(),
        prawn_rs::kernels::avx512::Avx512::detect().is_some()
    );
    // Read once: clearing the variable later changes nothing.
    // SAFETY: as above.
    unsafe { std::env::remove_var(DISABLE_ENV) };
    assert!(Amx::new().is_none());
}
