//! Serialized display lists (DISPLAYLIST.md): parse and validate arbitrary
//! bytes, and render whatever validates, with and without antialiasing, on
//! one thread and on several (the bands must agree), and with the AVX-512
//! and AVX2 kernels where the CPU has them and the NEON kernels on aarch64 (the
//! bytes must agree); with the experimental AMX kernels too, which must
//! give the same bytes whether every polygon row or none goes through the
//! tiles. Never a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::kernels::amx::{Amx, set_min_cols};
use prawn_rs::kernels::avx2::Avx2;
use prawn_rs::kernels::avx512::Avx512;
use prawn_rs::kernels::neon::Neon;
use prawn_rs::render::{Options, render};

fn draw(dl: &DisplayList, px: &mut [u8], w: usize, h: usize, antialias: bool, threads: usize) {
    render(&Scalar, dl, px, w, h, Options { antialias, threads }).unwrap();
}

fuzz_target!(|data: &[u8]| {
    let Ok(dl) = DisplayList::from_bytes(data) else {
        return;
    };
    // A canvas that is not the list's size: geometry off it must be clipped.
    let (w, h) = (19, 13);
    for antialias in [true, false] {
        let mut one = vec![7u8; w * h * 4];
        let mut many = one.clone();
        draw(&dl, &mut one, w, h, antialias, 1);
        draw(&dl, &mut many, w, h, antialias, 3);
        assert_eq!(one, many, "band invariance");
        if let Some(k) = Avx512::new() {
            // The AVX-512 kernels give the scalar kernels' bytes.
            let mut simd = vec![7u8; w * h * 4];
            render(
                &k,
                &dl,
                &mut simd,
                w,
                h,
                Options {
                    antialias,
                    threads: 1,
                },
            )
            .unwrap();
            assert_eq!(one, simd, "avx512 == scalar");
        }
        if let Some(k) = Avx2::new() {
            // The AVX2 kernels give the scalar kernels' bytes.
            let mut simd = vec![7u8; w * h * 4];
            render(
                &k,
                &dl,
                &mut simd,
                w,
                h,
                Options {
                    antialias,
                    threads: 1,
                },
            )
            .unwrap();
            assert_eq!(one, simd, "avx2 == scalar");
        }
        if let Some(k) = Neon::new() {
            // The NEON kernels give the scalar kernels' bytes.
            let mut simd = vec![7u8; w * h * 4];
            render(
                &k,
                &dl,
                &mut simd,
                w,
                h,
                Options {
                    antialias,
                    threads: 1,
                },
            )
            .unwrap();
            assert_eq!(one, simd, "neon == scalar");
        }
        if let Some(k) = Amx::new() {
            // Fixed-point sums: tiles and the vector scan give the same
            // bits (not necessarily scalar's bytes: rounding ties).
            let opts = Options {
                antialias,
                threads: 1,
            };
            let mut tiles = vec![7u8; w * h * 4];
            let mut scan = vec![7u8; w * h * 4];
            let old = set_min_cols(0);
            render(&k, &dl, &mut tiles, w, h, opts).unwrap();
            set_min_cols(usize::MAX);
            render(&k, &dl, &mut scan, w, h, opts).unwrap();
            set_min_cols(old);
            assert_eq!(tiles, scan, "amx tiles == amx scan");
        }
    }
});
