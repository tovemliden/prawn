//! Rendering invariants (DESIGN.md 9.1 item 3) checked from Rust: coverage
//! sums to area, fill rules, layers, and output independent of the number
//! of bands and threads. Byte equality with the Python reference is checked
//! by the Python test suites (conformance, native/prawn-rs/tests).

use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::render::{Options, render};

mod common;
use common::{Dl, Rng};

const BLACK: [u8; 4] = [0, 0, 0, 255];

fn draw(d: &Dl, w: usize, h: usize, opts: Options) -> Vec<u8> {
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid list");
    let mut px = vec![0u8; 4 * w * h];
    render(&Scalar, &dl, &mut px, w, h, opts).expect("renders");
    px
}

fn alpha_sum(px: &[u8]) -> f64 {
    px.as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[3] as f64)
        .sum::<f64>()
        / 255.0
}

fn polygon(d: &mut Dl, rgba: [u8; 4], rule: u8, contours: &[&[f32]]) {
    let c = d.b(&rgba);
    let r = d.b(&[rule]);
    let counts: Vec<u32> = contours.iter().map(|c| (c.len() / 2) as u32).collect();
    let ic = d.u(&[contours.len() as u32]);
    let cc = d.u(&counts);
    let xy: Vec<f32> = contours.iter().flat_map(|c| c.iter().copied()).collect();
    let nv = (xy.len() / 2) as u32;
    let o = d.f(&xy);
    d.op(&[3, 10, 1, c, r, ic, contours.len() as u32, cc, nv, o]);
}

fn aa() -> Options {
    Options {
        antialias: true,
        threads: 1,
    }
}

#[test]
fn polygon_coverage_sums_to_its_area() {
    let mut d = Dl::new(16.0, 16.0);
    polygon(
        &mut d,
        BLACK,
        0,
        &[&[2.25, 1.5, 13.75, 3.0, 9.1, 14.2, 1.3, 9.9]],
    );
    let area = {
        let p = [(2.25, 1.5), (13.75, 3.0), (9.1, 14.2), (1.3, 9.9)];
        let s: f64 = (0..4)
            .map(|i| {
                let (a, b) = (p[i], p[(i + 1) % 4]);
                a.0 * b.1 - b.0 * a.1
            })
            .sum();
        s / 2.0
    };
    let px = draw(&d, 16, 16, aa());
    // each boundary pixel rounds by at most 0.5/255
    assert!((alpha_sum(&px) - area).abs() < 60.0 * 0.5 / 255.0);
}

#[test]
fn evenodd_never_covers_more_than_nonzero_at_crossings() {
    // A pentagram with near-horizontal crossing edges.
    let star: Vec<f32> = (0..5)
        .flat_map(|k| {
            let a = std::f32::consts::PI * (0.5 + 0.8 * k as f32);
            [16.0 + 14.0 * a.cos(), 16.0 + 3.0 * a.sin()]
        })
        .collect();
    let mut nz = Dl::new(32.0, 32.0);
    polygon(&mut nz, BLACK, 0, &[&star]);
    let mut eo = Dl::new(32.0, 32.0);
    polygon(&mut eo, BLACK, 1, &[&star]);
    let (a, b) = (draw(&nz, 32, 32, aa()), draw(&eo, 32, 32, aa()));
    for (p, q) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        assert!(
            q[3] as u16 <= p[3] as u16 + 1,
            "evenodd {} > nonzero {}",
            q[3],
            p[3]
        );
    }
    assert!(alpha_sum(&b) < alpha_sum(&a));
}

#[test]
fn a_contour_traced_twice_is_the_same_shape_or_nothing() {
    let sq: &[f32] = &[3.5, 3.5, 12.25, 3.5, 12.25, 11.75, 3.5, 11.75];
    let mut once = Dl::new(16.0, 16.0);
    polygon(&mut once, BLACK, 0, &[sq]);
    let mut twice = Dl::new(16.0, 16.0);
    polygon(&mut twice, BLACK, 0, &[sq, sq]);
    assert_eq!(draw(&once, 16, 16, aa()), draw(&twice, 16, 16, aa()));
    let mut eo = Dl::new(16.0, 16.0);
    polygon(&mut eo, BLACK, 1, &[sq, sq]);
    assert!(draw(&eo, 16, 16, aa()).iter().all(|&b| b == 0));
}

#[test]
fn disc_coverage_sums_to_pi_r_squared() {
    let mut d = Dl::new(32.0, 32.0);
    let p = d.f(&[15.3, 16.7, 9.5]);
    let fill = d.b(&BLACK);
    d.op(&[4, 11, 1, p, p + 1, p + 2, 1, fill, 0, 0, 0]);
    let px = draw(&d, 32, 32, aa());
    let area = std::f64::consts::PI * 9.5 * 9.5;
    assert!((alpha_sum(&px) - area).abs() < 70.0 * 0.5 / 255.0);
}

#[test]
fn rects_are_exact_products_of_overlaps() {
    let mut d = Dl::new(8.0, 8.0);
    let p = d.f(&[1.25, 2.5, 3.0, 2.0]);
    let fill = d.b(&BLACK);
    d.op(&[6, 13, 1, p, p + 1, p + 2, p + 3, 1, fill, 0, 0, 0, 0]);
    let px = draw(&d, 8, 8, aa());
    let a = |x: usize, y: usize| px[4 * (y * 8 + x) + 3];
    assert_eq!(a(1, 2), 96); // 0.75 * 0.5 * 255 = 95.6 -> 96
    assert_eq!(a(2, 3), 255);
    assert_eq!(a(4, 4), 32); // 0.25 * 0.5 * 255 = 31.9 -> 32
    assert_eq!(a(0, 0), 0);
}

#[test]
fn aliased_rendering_samples_pixel_centers() {
    let mut d = Dl::new(8.0, 8.0);
    polygon(
        &mut d,
        BLACK,
        0,
        &[&[1.4, 1.6, 4.6, 1.6, 4.6, 3.4, 1.4, 3.4]],
    );
    let px = draw(
        &d,
        8,
        8,
        Options {
            antialias: false,
            threads: 1,
        },
    );
    let on: Vec<(usize, usize)> = (0..64)
        .filter(|i| px[4 * i + 3] != 0)
        .map(|i| (i % 8, i / 8))
        .collect();
    assert_eq!(on, vec![(1, 2), (2, 2), (3, 2), (4, 2)]);
    assert!(
        px.as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[3] == 0 || *p == BLACK)
    );
}

#[test]
fn group_opacity_composites_a_layer() {
    let mut d = Dl::new(4.0, 4.0);
    d.flags = 1;
    d.bg = [255, 255, 255, 255];
    d.op(&[1, 3, 0.5f32.to_bits()]);
    let p = d.f(&[0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0]);
    let fill = d.b(&BLACK);
    // two overlapping opaque rects in the layer: still 50% black, not 75%
    d.op(&[6, 13, 2, p, p + 2, p + 4, p + 6, 1, fill, 0, 0, 0, 0]);
    d.op(&[2, 2]);
    let px = draw(&d, 4, 4, aa());
    // 0 * 0.5 + 255 * 0.5 + 0.5 = 128
    assert!(
        px.as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [128, 128, 128, 255])
    );
}

fn random_scene(seed: u64, w: f64, h: f64) -> Dl {
    let mut rng = Rng(seed);
    let mut u =
        move |lo: f64, hi: f64| lo + (hi - lo) * ((rng.next() >> 11) as f64 / (1u64 << 53) as f64);
    let mut d = Dl::new(w, h);
    d.flags = 1;
    d.bg = [250, 240, 230, 255];
    for k in 0..12 {
        if k % 4 == 1 {
            d.op(&[1, 3, (u(0.2, 1.0) as f32).to_bits()]);
        }
        let pts: Vec<f32> = (0..2 * (3 + k % 5))
            .map(|i| if i % 2 == 0 { u(-10.0, w + 10.0) } else { u(-10.0, h + 10.0) } as f32)
            .collect();
        polygon(
            &mut d,
            [(k * 20) as u8, 90, 200, 120 + k as u8 * 10],
            (k % 2) as u8,
            &[&pts],
        );
        let n = 30u32;
        let cols: Vec<f32> = (0..4 * n)
            .map(|i| match i / n {
                0 => u(0.0, w),
                1 => u(0.0, h),
                _ => u(0.0, 9.0),
            } as f32)
            .collect();
        let o = d.f(&cols);
        let fill = d.b(&[200, 30, 30, 140]);
        let stroke = d.b(&[0, 0, 0, 200]);
        let one = 1.0f32.to_bits();
        if k % 3 == 0 {
            d.op(&[4, 11, n, o, o + n, o + 2 * n, 1, fill, 1, stroke, one]);
        } else if k % 3 == 1 {
            d.op(&[
                6,
                13,
                n,
                o,
                o + n,
                o + 2 * n,
                o + 3 * n,
                1,
                fill,
                1,
                stroke,
                one,
                one,
            ]);
        } else {
            let cap = (k % 3) as u32;
            d.op(&[
                5,
                13,
                n,
                o,
                o + n,
                o + 2 * n,
                o + 3 * n,
                1,
                stroke,
                3.0f32.to_bits(),
                cap,
                one,
                0,
            ]);
        }
        if k % 4 == 2 {
            d.op(&[2, 2]);
        }
    }
    d
}

#[test]
fn output_does_not_depend_on_bands_or_threads() {
    for seed in 1..6 {
        let (w, h) = (61usize, 203usize);
        let d = random_scene(seed, w as f64, h as f64);
        for antialias in [true, false] {
            let one = draw(
                &d,
                w,
                h,
                Options {
                    antialias,
                    threads: 1,
                },
            );
            for threads in [0, 2, 3, 8] {
                assert_eq!(
                    draw(&d, w, h, Options { antialias, threads }),
                    one,
                    "seed {seed}"
                );
            }
        }
    }
}

#[test]
fn every_pixel_stays_premultiplied() {
    for seed in 10..20 {
        let d = random_scene(seed, 40.0, 30.0);
        let px = draw(&d, 40, 30, Options::default());
        for p in px.as_chunks::<4>().0.iter() {
            assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3], "{p:?}");
        }
    }
}

/// Huge canvases and coordinates at the float32 limit: indices are 64-bit and
/// coverage is clamped to the canvas, so nothing overflows or wraps.
#[test]
fn huge_canvases_and_extreme_coordinates() {
    let f = f32::MAX;
    let (w, h) = (1usize << 21, 3usize);
    let opts = Options {
        antialias: true,
        threads: 4,
    };
    for aa in [true, false] {
        let opts = Options {
            antialias: aa,
            ..opts
        };
        // A square far larger than the canvas covers every pixel exactly.
        let mut d = Dl::new(w as f64, h as f64);
        polygon(&mut d, BLACK, 0, &[&[-f, -f, f, -f, f, f, -f, f]]);
        let px = draw(&d, w, h, opts);
        assert!(px.as_chunks::<4>().0.iter().all(|p| *p == BLACK), "aa={aa}");
        // The same through Rects and Circles at the limit.
        let mut d = Dl::new(w as f64, h as f64);
        let p = d.f(&[-f / 2.0, -f / 2.0, f, f]);
        let c = d.b(&BLACK);
        d.op(&[6, 13, 1, p, p + 1, p + 2, p + 3, 1, c, 0, 0, 0, 0]);
        assert!(
            draw(&d, w, h, opts)
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| *p == BLACK)
        );
    }
    // A band half a pixel high across the whole width: exactly half coverage.
    let mut d = Dl::new(w as f64, h as f64);
    polygon(&mut d, BLACK, 0, &[&[-f, 1.25, f, 1.25, f, 1.75, -f, 1.75]]);
    let px = draw(&d, w, h, opts);
    let row = &px[4 * w..8 * w];
    assert!(row.as_chunks::<4>().0.iter().all(|p| *p == [0, 0, 0, 128]));
    assert!(px[..4 * w].iter().all(|&b| b == 0));
    // A big disc reaching into the canvas paints, one far off it does not,
    // and one at the float32 limit (where float64 cannot resolve the rows:
    // y - cy == -cy) is just a degenerate disc, as in the reference.
    for (cy, r, painted) in [
        (1e7, 1e7 + 100.0, Some(true)),
        (-1e30, 1e29, Some(false)),
        (f / 2.0, f / 2.0, None),
        (0.0, f, None),
    ] {
        let mut d = Dl::new(w as f64, h as f64);
        let p = d.f(&[0.0, cy, r]);
        let c = d.b(&BLACK);
        d.op(&[4, 11, 1, p, p + 1, p + 2, 1, c, 0, 0, 0]);
        let px = draw(&d, w, h, opts);
        if let Some(painted) = painted {
            assert_eq!(px.iter().any(|&b| b != 0), painted, "disc at {cy} r {r}");
        }
    }
    // Lines and polylines whose width is at the limit.
    let mut d = Dl::new(w as f64, h as f64);
    let p = d.f(&[0.0, 1.0, 5.0, 1.0]);
    let c = d.b(&BLACK);
    let big = (f / 4.0).to_bits();
    let one = 1.0f32.to_bits();
    d.op(&[5, 13, 1, p, p + 1, p + 2, p + 3, 1, c, big, 1, one, 0]);
    let cnt = d.u(&[3]);
    let xy = d.f(&[0.0, 0.0, f / 8.0, 1.0, 0.0, 2.0]);
    d.op(&[7, 14, 1, cnt, 3, xy, 1, c, big, 1, 0, f.to_bits(), one, 0]);
    let px = draw(&d, w, h, opts);
    assert!(
        px.as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[3] == 255 && p[..3] == [0, 0, 0])
    );
}
