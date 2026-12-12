//! Serialized display lists (DISPLAYLIST.md): parse and validate arbitrary
//! bytes, and render whatever validates, with and without antialiasing, on
//! one thread and on several (the bands must agree), and with the AVX-512
//! kernels where the CPU has them (the bytes must agree). Never a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::kernels::avx512::Avx512;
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
    }
});
