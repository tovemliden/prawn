//! Memory a hostile but valid list can make a render touch (its own test
//! binary, so the process's peak RSS is this test's alone).
//!
//! 1024 nested layers that each paint one pixel are valid (DISPLAYLIST.md
//! 5.9). Every layer is the size of its band, but only the rows painted on
//! it may be touched: layers are zero-filled lazily (calloc), and composited
//! over their painted bounding box only. Without that, this list asks for
//! 512 x 4 MB = 2 GB of written memory.
// Peak RSS is read from /proc: Linux only.
#![cfg(target_os = "linux")]

mod common;
use common::Dl;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::render::{Options, render};

#[cfg(target_os = "linux")]
fn peak_rss_mb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = s.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        / 1024
}

#[cfg(target_os = "linux")]
#[test]
fn deeply_nested_layers_touch_only_what_they_paint() {
    let size = 1024usize;
    let mut d = Dl::new(size as f64, size as f64);
    let depth = 512;
    for i in 0..depth {
        d.op(&[1, 3, 0.9f32.to_bits()]);
        // a one-pixel rect at a different place on each layer
        let p = d.f(&[(i % size) as f32, (i * 7 % size) as f32, 1.0, 1.0]);
        let c = d.b(&[200, 10, 10, 255]);
        d.op(&[6, 13, 1, p, p + 1, p + 2, p + 3, 1, c, 0, 0, 0, 0]);
    }
    for _ in 0..depth {
        d.op(&[2, 2]);
    }
    let dl = DisplayList::from_bytes(&d.bytes()).unwrap();
    let before = peak_rss_mb();
    let mut px = vec![0u8; size * size * 4];
    let opts = Options {
        antialias: true,
        threads: 1,
    };
    render(&Scalar, &dl, &mut px, size, size, opts).unwrap();
    let grown = peak_rss_mb().saturating_sub(before);
    assert!(grown < 256, "peak RSS grew by {grown} MB");
    // the innermost pixel went through every layer's opacity
    assert!(px.iter().any(|&b| b != 0));
}
