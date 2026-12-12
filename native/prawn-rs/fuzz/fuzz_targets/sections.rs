//! The in-memory form: four sections and a header given separately (what
//! the Python binding passes), built from structured fuzz input so the op
//! stream is usually well formed and the fuzzer explores the ranges,
//! counts, enumerations and floats inside it. Never a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prawn_rs::dl::{DisplayList, Header};
use prawn_rs::kernels::Scalar;
use prawn_rs::kernels::avx2::Avx2;
use prawn_rs::kernels::avx512::Avx512;
use prawn_rs::kernels::neon::Neon;
use prawn_rs::render::{Options, render};

const NWORDS: [u32; 8] = [0, 3, 2, 10, 11, 13, 13, 14];

fn word(data: &[u8], i: &mut usize) -> u32 {
    let mut b = [0u8; 4];
    for x in &mut b {
        *x = data.get(*i).copied().unwrap_or(0);
        *i += 1;
    }
    u32::from_le_bytes(b)
}

fn draw(dl: &DisplayList, px: &mut [u8], w: usize, h: usize, antialias: bool, threads: usize) {
    render(&Scalar, dl, px, w, h, Options { antialias, threads }).unwrap();
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let mut i = 0;
    let (nf, nu, nb) = (
        (data[0] % 64) as usize,
        (data[1] % 32) as usize,
        (data[2] % 64) as usize,
    );
    let n_ops_raw = data[3] % 8;
    let flags = data[4];
    i += 5;
    let mut ops = Vec::new();
    for _ in 0..n_ops_raw {
        let code = 1 + word(data, &mut i) % 7;
        ops.push(code);
        ops.push(NWORDS[code as usize]);
        for _ in 2..NWORDS[code as usize] {
            // Small values mostly, so ranges often fit; raw words sometimes.
            let w = word(data, &mut i);
            ops.push(if w & 0x8000_0000 != 0 {
                w & 0x7fff_ffff
            } else {
                w % 24
            });
        }
    }
    let f32s: Vec<f32> = (0..nf)
        .map(|_| {
            let w = word(data, &mut i);
            match w % 5 {
                0 => f32::from_bits(w).clamp(-f32::MAX, f32::MAX),
                _ => (w >> 8) as f32 / 4096.0 - 8.0,
            }
        })
        .map(|v| if v.is_nan() { 0.0 } else { v })
        .collect();
    let u32s: Vec<u32> = (0..nu).map(|_| word(data, &mut i) % 12).collect();
    let u8s: Vec<u8> = (0..nb)
        .map(|k| data.get(i + k).copied().unwrap_or(255))
        .collect();
    let header = Header {
        width: 1.0 + (flags % 32) as f64,
        height: 1.0 + (flags / 8) as f64,
        background: (flags & 1 == 1).then_some([1, 2, 3, 200]),
        n_ops: n_ops_raw as u64,
    };
    let Ok(dl) = DisplayList::new(header, &ops, f32s, u32s, u8s) else {
        return;
    };
    let (w, h) = (17, 11);
    for antialias in [true, false] {
        let mut one = vec![0u8; w * h * 4];
        let mut many = one.clone();
        draw(&dl, &mut one, w, h, antialias, 1);
        draw(&dl, &mut many, w, h, antialias, 4);
        assert_eq!(one, many, "band invariance");
        if let Some(k) = Avx512::new() {
            // The AVX-512 kernels give the scalar kernels' bytes.
            let mut simd = vec![0u8; w * h * 4];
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
            let mut simd = vec![0u8; w * h * 4];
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
            let mut simd = vec![0u8; w * h * 4];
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
        let premultiplied = |p: &[u8]| p[0].max(p[1]).max(p[2]) <= p[3];
        assert!(one.chunks_exact(4).all(premultiplied));
    }
});
