//! Micro-benchmark of the polygon row prefix sum (`Kernels::prefix_row`):
//! the scalar and AVX-512 float sums against the scalar fixed-point sum and
//! the AMX tile version (`rust-amx`), per row length, with sparse deltas
//! (a few edges per row, as the rasterizer produces) and dense ones.
//!
//! ```sh
//! cargo run --release --example amx_prefix
//! ```

use prawn_rs::kernels::Kernels;
use prawn_rs::kernels::amx::{Amx, fixed_prefix_row};
use prawn_rs::kernels::avx512::Avx512;
use std::hint::black_box;
use std::time::Instant;

type PrefixRow<'a> = &'a dyn Fn(&[f64], &[f64], &mut [f64]) -> f64;

fn rows(n: usize, dense: bool, count: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..count)
        .map(|_| {
            let cells: Vec<f64> = (0..n).map(|_| next() * 0.5).collect();
            let mut deltas = vec![0.0; n];
            if dense {
                deltas.iter_mut().for_each(|d| *d = next() - 0.5);
            } else {
                for _ in 0..4 {
                    let i = (next() * n as f64) as usize;
                    deltas[i.min(n - 1)] += next() - 0.5;
                }
            }
            (cells, deltas)
        })
        .collect()
}

fn time(data: &[(Vec<f64>, Vec<f64>)], f: PrefixRow) -> f64 {
    let n = data[0].0.len();
    let mut cov = vec![0.0; n];
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t = Instant::now();
        let mut acc = 0.0;
        for (c, d) in data {
            acc += f(c, d, &mut cov);
        }
        black_box(acc);
        best = best.min(t.elapsed().as_secs_f64());
    }
    best * 1e9 / data.len() as f64
}

fn main() {
    let (Some(avx), Some(amx)) = (Avx512::new(), Amx::new()) else {
        eprintln!(
            "needs AVX-512 and AMX: {:?}",
            Amx::status().err().map(|e| e.reason())
        );
        return;
    };
    println!(
        "ns per row; columns: avx512 float (rust-avx512) | scalar fixed | avx512 fixed | AMX tiles | AMX / avx512 float"
    );
    for dense in [false, true] {
        println!(
            "{} deltas",
            if dense { "dense" } else { "sparse (4 per row)" }
        );
        for n in [16, 32, 64, 128, 256, 512, 1024, 2048] {
            let data = rows(n, dense, 20_000 * 64 / n.max(64));
            let a = time(&data, &|c, d, o| avx.prefix_row(c, d, o));
            let s = time(&data, &|c, d, o| fixed_prefix_row(c, d, o).unwrap());
            let v = time(&data, &|c, d, o| amx.vector_prefix_row(c, d, o).unwrap());
            let t = time(&data, &|c, d, o| amx.tile_prefix_row(c, d, o).unwrap());
            println!(
                "  n {n:5}: {a:9.1} | {s:9.1} | {v:9.1} | {t:9.1} | {:5.2}x",
                t / a
            );
        }
    }
}
