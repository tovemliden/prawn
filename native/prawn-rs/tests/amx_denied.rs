//! The permission-denied path, for real: Linux refuses AMX tile data
//! (`ARCH_REQ_XCOMP_PERM` fails with ENOSPC) while a thread of the process
//! has a signal stack too small for the AMX state. Then the `amx` variant
//! is unsupported, says why, and refuses to render, and the others are
//! unaffected. A test binary of its own, with one test: the decision is
//! made once per process.
// AMX exists only on x86-64, and the permission only on Linux.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

mod common;

use common::Dl;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Variant;
use prawn_rs::kernels::amx::{Amx, CpuAmx, Unavailable};
use prawn_rs::render::Options;

/// `sigaltstack(2)` through the raw system call (no libc dependency).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn set_signal_stack(stack: &mut [u8]) -> i64 {
    #[repr(C)]
    struct StackT {
        sp: *mut u8,
        flags: i32,
        size: usize,
    }
    let ss = StackT {
        sp: stack.as_mut_ptr(),
        flags: 0,
        size: stack.len(),
    };
    let ret: i64;
    // SAFETY: sigaltstack (131) reads one stack_t and writes none (old =
    // NULL); the stack stays alive (leaked by the caller) for the process.
    unsafe {
        std::arch::asm!("syscall", inlateout("rax") 131i64 => ret,
            in("rdi") &ss as *const StackT, in("rsi") 0usize,
            lateout("rcx") _, lateout("r11") _, options(nostack));
    }
    ret
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn a_refused_permission_makes_amx_unavailable() {
    // 8 KiB: enough without AMX (the kernel's minimum is ~3.5 KiB with
    // AVX-512), too small for a signal frame with 8 KiB of tile data.
    let stack: &'static mut [u8] = Box::leak(vec![0u8; 8192].into_boxed_slice());
    assert_eq!(set_signal_stack(stack), 0, "sigaltstack");
    let status = Amx::status();
    let has_everything = CpuAmx::detect()
        == CpuAmx {
            amx_tile: true,
            amx_int8: true,
            palette_ok: true,
            os_tile_state: true,
        }
        && prawn_rs::kernels::avx512::Avx512::new().is_some();
    if has_everything {
        assert_eq!(
            status.err(),
            Some(Unavailable::PermissionDenied(-28)),
            "ENOSPC"
        );
    } else {
        eprintln!("no AMX here: the refusal cannot happen, checking the fallback only");
        assert!(status.is_err());
    }
    assert!(!Variant::Amx.supported());
    let reason = Variant::Amx.unavailable_reason().unwrap();
    eprintln!("amx unavailable: {reason}");
    let mut d = Dl::new(8.0, 8.0);
    d.triangle();
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * 64];
    let err = Variant::Amx
        .render(&dl, &mut px, 8, 8, Options::default())
        .unwrap_err();
    assert!(err.0.contains("not supported"), "{}", err.0);
    assert!(px.iter().all(|&b| b == 0), "nothing rendered");
    for v in [Variant::Scalar, Variant::Avx512] {
        if v.supported() {
            v.render(&dl, &mut px, 8, 8, Options::default()).unwrap();
            assert!(px.iter().any(|&b| b != 0));
        }
    }
    // Decided once: still unavailable.
    assert!(Amx::new().is_none());
}
