//! Memory a hostile but valid Glyphs op can make a render use (its own test
//! binary, so the process's peak RSS is this test's alone).
//!
//! Every glyph may use its own 256 x 256 mask (half a megabyte of float64
//! coverage), and a label may spread its glyphs over the whole canvas. The
//! renderer caches at most `MASK_BUDGET` bytes of masks per render and
//! accumulates a label in strips of `STRIP_VALUES` pixels, so this list,
//! which would need 600 cached masks (300 MB) and a canvas-sized
//! accumulation buffer per label, stays far below that.
#![cfg(target_os = "linux")]

mod common;
use common::Dl;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::render::{Options, render};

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

#[test]
fn glyph_masks_and_labels_use_bounded_memory() {
    let size = 1024usize;
    let mut d = Dl::new(size as f64, size as f64);
    // three 255 x 255 square outlines
    let c = d.b(&[10, 20, 30, 40]);
    let n_glyphs = 600u32;
    // two labels: 300 glyphs each, spread over the canvas, every glyph at
    // its own (outline, subpixel offset)
    let lg = d.u(&[300, 300]);
    let mut outline = Vec::new();
    let mut x16 = Vec::new();
    let mut y16 = Vec::new();
    for i in 0..n_glyphs {
        outline.push(i % 3);
        let sub = (i / 3) as i32;
        x16.push(16 * ((i as i32 * 97) % 768) + (sub & 15));
        y16.push(16 * ((i as i32 * 61) % 768) + (sub >> 4));
    }
    let mut words = outline;
    words.extend(x16.iter().map(|&v| v as u32));
    words.extend(y16.iter().map(|&v| v as u32));
    let g = d.u(&words);
    let o = d.u(&[255, 255, 255, 255, 255, 255, 1, 1, 1]);
    let cc = d.u(&[4, 4, 4]);
    let mut xy = Vec::new();
    for s in [254.0f32, 200.0, 100.5] {
        xy.extend([0.0, 0.0, s, 0.0, s, s, 0.0, s]);
    }
    let xy = d.f(&xy);
    d.op(&[8, 15, 2, 1, c, 0, lg, n_glyphs, g, 3, o, 3, cc, 12, xy]);
    let dl = DisplayList::from_bytes(&d.bytes()).unwrap();
    let before = peak_rss_mb();
    let mut px = vec![0u8; size * size * 4];
    for threads in [1, 4] {
        let opts = Options {
            antialias: true,
            threads,
        };
        render(&Scalar, &dl, &mut px, size, size, opts).unwrap();
    }
    let grown = peak_rss_mb().saturating_sub(before);
    // the image (4 MB), at most 64 MiB of masks, strips and a mask per band
    assert!(grown < 128, "peak RSS grew by {grown} MB");
    assert!(px.iter().any(|&b| b != 0));
}
