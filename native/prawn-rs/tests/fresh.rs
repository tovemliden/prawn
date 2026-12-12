//! `render_fresh` renders into uninitialized memory (a new image) and must
//! give exactly the bytes `render` gives on a zeroed buffer, for every
//! kernel variant, thread count, background kind and antialias setting.
mod common;

use std::mem::MaybeUninit;

use common::{Dl, Rng};
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Variant;
use prawn_rs::render::Options;

fn polygon(d: &mut Dl, rgba: [u8; 4], rule: u8, xy: &[f32]) {
    let c = d.b(&rgba);
    let r = d.b(&[rule]);
    let ic = d.u(&[1]);
    let cc = d.u(&[(xy.len() / 2) as u32]);
    let o = d.f(xy);
    d.op(&[3, 10, 1, c, r, ic, 1, cc, (xy.len() / 2) as u32, o]);
}

/// A scene with polygons, rects, a translucent layer and shapes that
/// cross the image edges, on the given background.
fn scene(w: f64, h: f64, bg: Option<[u8; 4]>, seed: u64) -> Dl {
    let mut d = Dl::new(w, h);
    if let Some(bg) = bg {
        d.flags = 1;
        d.bg = bg;
    }
    let mut rng = Rng(seed);
    let mut coord =
        |lim: f64| ((rng.next() % 10_000) as f64 / 10_000.0 * (lim + 20.0) - 10.0) as f32;
    for i in 0..12u8 {
        let xy: Vec<f32> = (0..5).flat_map(|_| [coord(w), coord(h)]).collect();
        polygon(&mut d, [i * 20, 255 - i * 20, 90, 200 + i], i % 2, &xy);
    }
    d.op(&[1, 3, 0.6f32.to_bits()]);
    let p = d.f(&[1.5, 2.25, 30.0, 0.5, 20.0, 40.0, 9.75, 7.5]);
    let fill = d.b(&[10, 20, 200, 255]);
    d.op(&[6, 13, 2, p, p + 2, p + 4, p + 6, 1, fill, 0, 0, 0, 0]);
    polygon(
        &mut d,
        [255, 0, 0, 128],
        0,
        &[0.0, 0.0, 50.0, 5.0, 3.0, 60.0],
    );
    d.op(&[2, 2]);
    d
}

fn old_path(v: Variant, dl: &DisplayList, w: usize, h: usize, opts: Options) -> Vec<u8> {
    let mut px = vec![0u8; 4 * w * h];
    v.render(dl, &mut px, w, h, opts).expect("renders");
    px
}

fn fresh_path(
    v: Variant,
    dl: &DisplayList,
    w: usize,
    h: usize,
    opts: Options,
    junk: u8,
) -> Vec<u8> {
    // Initialized junk stands in for uninitialized memory: render_fresh
    // must overwrite every byte without reading it.
    let mut px = vec![MaybeUninit::new(junk); 4 * w * h];
    v.render_fresh(dl, &mut px, w, h, opts).expect("renders");
    px.into_iter().map(|b| unsafe { b.assume_init() }).collect()
}

#[test]
fn render_fresh_matches_render_on_zeroed_memory() {
    let backgrounds = [
        None,
        Some([255, 255, 255, 255]), // opaque, covers everything: solid fill
        Some([0, 0, 0, 255]),
        Some([12, 34, 56, 255]),
        Some([100, 50, 25, 128]), // translucent: blended over transparent
    ];
    // (document size, image size): integer sizes, and fractional ones where
    // the background only partly covers the last column and row.
    let sizes = [
        (64.0, 48.0, 64, 48),
        (63.5, 47.25, 64, 48),
        (7.0, 300.0, 7, 300),
    ];
    let mut checked = 0;
    for v in Variant::ALL.iter().copied().filter(|v| v.supported()) {
        for (i, bg) in backgrounds.iter().enumerate() {
            for &(dw, dh, w, h) in &sizes {
                let d = scene(dw, dh, *bg, 7 + i as u64);
                let dl = DisplayList::from_bytes(&d.bytes()).expect("valid list");
                for threads in [1, 0, 3] {
                    for antialias in [true, false] {
                        let opts = Options { antialias, threads };
                        let want = old_path(v, &dl, w, h, opts);
                        for junk in [0x00, 0xAB, 0xFF] {
                            let got = fresh_path(v, &dl, w, h, opts, junk);
                            assert!(
                                got == want,
                                "{} bg={bg:?} size={dw}x{dh} threads={threads} aa={antialias} junk={junk:#x}",
                                v.name()
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 0);
}

#[test]
fn render_fresh_rejects_a_wrong_size() {
    let d = scene(8.0, 8.0, None, 1);
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid list");
    let mut px = vec![MaybeUninit::new(0u8); 4 * 8 * 8 - 1];
    assert!(
        Variant::Scalar
            .render_fresh(&dl, &mut px, 8, 8, Options::default())
            .is_err()
    );
}
