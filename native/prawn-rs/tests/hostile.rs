//! Validation of hostile display lists (DISPLAYLIST.md 5): every malformed
//! input is an error, never a panic, and a random mutation of a valid list
//! either fails validation or renders without panicking.

use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::render::{Options, render};

mod common;
use common::{Dl, Rng};

fn rejects(data: &[u8], needle: &str) {
    match DisplayList::from_bytes(data) {
        Ok(_) => panic!("accepted a list that should fail with {needle:?}"),
        Err(e) => assert!(
            e.0.contains(needle),
            "{:?} does not contain {needle:?}",
            e.0
        ),
    }
}

fn base() -> Dl {
    let mut d = Dl::new(16.0, 16.0);
    d.triangle();
    d
}

#[test]
fn a_valid_list_is_accepted() {
    let dl = DisplayList::from_bytes(&base().bytes()).unwrap();
    assert_eq!(dl.ops.len(), 1);
}

#[test]
fn header_errors() {
    let good = base().bytes();
    rejects(&good[..63], "truncated");
    let mut b = good.clone();
    b[0] = b'X';
    rejects(&b, "bad magic");
    let mut b = good.clone();
    b[8] = 2;
    rejects(&b, "version");
    let mut b = good.clone();
    b[12] = 65;
    rejects(&b, "header size");
    let mut b = good.clone();
    b[60] = 1;
    rejects(&b, "reserved");
    let mut b = good.clone();
    b[10] = 2;
    rejects(&b, "flags");
    let mut b = good.clone();
    b[33] = 7;
    rejects(&b, "background bytes");
    for (w, h) in [
        (f64::NAN, 1.0),
        (0.0, 1.0),
        (1.0, -1.0),
        (f64::INFINITY, 1.0),
    ] {
        let mut d = base();
        d.width = w;
        d.height = h;
        rejects(&d.bytes(), "bad size");
    }
    let mut b = good.clone();
    b.push(0);
    rejects(&b, "size mismatch");
    // Section lengths whose byte sizes overflow 32 bits.
    let mut b = good.clone();
    b[44..48].copy_from_slice(&u32::MAX.to_le_bytes());
    rejects(&b, "size mismatch");
}

#[test]
fn pool_and_op_errors() {
    let mut d = base();
    d.f32s.push(f32::NAN);
    rejects(&d.bytes(), "non-finite");
    let mut d = base();
    d.f32s.push(f32::INFINITY);
    rejects(&d.bytes(), "non-finite");

    let mut d = base();
    d.ops.push(1);
    rejects(&d.bytes(), "truncated op header");
    let mut d = base();
    d.op(&[99, 2]);
    rejects(&d.bytes(), "unknown opcode");
    let mut d = base();
    d.op(&[2, 3, 0]);
    rejects(&d.bytes(), "needs 2 words");
    let mut d = base();
    d.ops.extend_from_slice(&[1, 3]);
    d.count += 1;
    rejects(&d.bytes(), "truncated op record");
    let mut d = base();
    d.n_ops = Some(2);
    rejects(&d.bytes(), "header says 2 ops");
}

#[test]
fn range_errors_use_64_bit_arithmetic() {
    // offset near 2^32 plus a count: must not wrap.
    let mut d = Dl::new(8.0, 8.0);
    d.op(&[4, 11, 1, u32::MAX, 0, 0, 0, 0, 0, 0, 0]);
    rejects(&d.bytes(), "range");
    // n = 2^32 - 1 items with per-item colors: 4 * n overflows 32 bits.
    let mut d = Dl::new(8.0, 8.0);
    d.f(&[1.0]);
    d.op(&[4, 11, u32::MAX, 0, 0, 0, 2, 0, 0, 0, 0]);
    rejects(&d.bytes(), "range");
    // FillPolygons with 2 * n_vertices overflowing 32 bits.
    let mut d = Dl::new(8.0, 8.0);
    let c = d.b(&[0, 0, 0, 255, 0]);
    let ic = d.u(&[1, 0x8000_0000]);
    d.op(&[3, 10, 1, c, 4, ic, 1, ic + 1, 0x8000_0000, 0]);
    rejects(&d.bytes(), "range");
}

#[test]
fn count_errors() {
    let mut d = Dl::new(8.0, 8.0);
    let c = d.b(&[0, 0, 0, 255, 0]);
    let ic = d.u(&[2]);
    let cc = d.u(&[3]);
    let xy = d.f(&[0.0; 6]);
    d.op(&[3, 10, 1, c, 4, ic, 1, cc, 3, xy]);
    rejects(&d.bytes(), "item contour counts");
    let mut d = Dl::new(8.0, 8.0);
    let c = d.b(&[0, 0, 0, 255, 0]);
    let ic = d.u(&[1]);
    let cc = d.u(&[4]);
    let xy = d.f(&[0.0; 6]);
    d.op(&[3, 10, 1, c, 4, ic, 1, cc, 3, xy]);
    rejects(&d.bytes(), "contour vertex counts");
    let mut d = Dl::new(8.0, 8.0);
    let cnt = d.u(&[2, 2]);
    let xy = d.f(&[0.0; 6]);
    let s = d.b(&[0, 0, 0, 255]);
    d.op(&[7, 14, 2, cnt, 3, xy, 1, s, 0, 0, 0, 0x3f80_0000, 0, 0]);
    rejects(&d.bytes(), "polyline counts");
}

#[test]
fn enum_and_float_field_errors() {
    let one = 1.0f32.to_bits();
    let mut d = Dl::new(8.0, 8.0);
    let c = d.b(&[0, 0, 0, 255, 2]);
    let ic = d.u(&[1]);
    let cc = d.u(&[3]);
    let xy = d.f(&[0.0; 6]);
    d.op(&[3, 10, 1, c, 4, ic, 1, cc, 3, xy]);
    rejects(&d.bytes(), "fill rule");

    let circles = |fm: u32, fo: u32, sw: f32, r: f32| {
        let mut d = Dl::new(8.0, 8.0);
        let p = d.f(&[1.0, 1.0, r]);
        d.b(&[0, 0, 0, 255]);
        d.op(&[4, 11, 1, p, p + 1, p + 2, fm, fo, 0, 0, sw.to_bits()]);
        d.bytes()
    };
    DisplayList::from_bytes(&circles(1, 0, 1.0, 1.0)).unwrap();
    rejects(&circles(3, 0, 1.0, 1.0), "paint mode");
    rejects(&circles(0, 1, 1.0, 1.0), "offset must be 0");
    rejects(&circles(1, 0, -1.0, 1.0), "stroke width");
    rejects(&circles(1, 0, f32::NAN, 1.0), "stroke width");
    rejects(&circles(1, 0, 1.0, -1.0), "negative radius");

    let lines = |cap: u32, ux: f32| {
        let mut d = Dl::new(8.0, 8.0);
        let p = d.f(&[1.0, 1.0, 2.0, 2.0]);
        d.b(&[0, 0, 0, 255]);
        d.op(&[
            5,
            13,
            1,
            p,
            p + 1,
            p + 2,
            p + 3,
            1,
            0,
            one,
            cap,
            ux.to_bits(),
            0,
        ]);
        d.bytes()
    };
    DisplayList::from_bytes(&lines(2, 1.0)).unwrap();
    rejects(&lines(3, 1.0), "bad cap");
    rejects(&lines(0, f32::INFINITY), "ux");

    let polylines = |join: u32, ml: f32| {
        let mut d = Dl::new(8.0, 8.0);
        let cnt = d.u(&[2]);
        let xy = d.f(&[1.0, 1.0, 2.0, 2.0]);
        d.b(&[0, 0, 0, 255]);
        d.op(&[
            7,
            14,
            1,
            cnt,
            2,
            xy,
            1,
            0,
            one,
            0,
            join,
            ml.to_bits(),
            one,
            0,
        ]);
        d.bytes()
    };
    DisplayList::from_bytes(&polylines(2, 1.0)).unwrap();
    rejects(&polylines(3, 4.0), "bad join");
    rejects(&polylines(0, 0.5), "miter limit");

    let rects = |w: f32| {
        let mut d = Dl::new(8.0, 8.0);
        let p = d.f(&[1.0, 1.0, w, 1.0]);
        d.b(&[0, 0, 0, 255]);
        d.op(&[6, 13, 1, p, p + 1, p + 2, p + 3, 1, 0, 0, 0, 0, 0]);
        d.bytes()
    };
    DisplayList::from_bytes(&rects(0.0)).unwrap();
    rejects(&rects(-0.5), "negative rectangle size");

    let layer = |o: f32| {
        let mut d = Dl::new(8.0, 8.0);
        d.op(&[1, 3, o.to_bits()]).op(&[2, 2]);
        d.bytes()
    };
    DisplayList::from_bytes(&layer(0.5)).unwrap();
    rejects(&layer(1.5), "opacity");
    rejects(&layer(f32::NAN), "opacity");
}

#[test]
fn layer_errors() {
    let mut d = Dl::new(8.0, 8.0);
    d.op(&[2, 2]);
    rejects(&d.bytes(), "LayerEnd without LayerBegin");
    let mut d = Dl::new(8.0, 8.0);
    d.op(&[1, 3, 0]);
    rejects(&d.bytes(), "unclosed");
    let mut d = Dl::new(8.0, 8.0);
    for _ in 0..1024 {
        d.op(&[1, 3, 0x3f00_0000]);
    }
    for _ in 0..1024 {
        d.op(&[2, 2]);
    }
    DisplayList::from_bytes(&d.bytes()).unwrap();
    let mut d = Dl::new(8.0, 8.0);
    for _ in 0..1025 {
        d.op(&[1, 3, 0]);
    }
    for _ in 0..1025 {
        d.op(&[2, 2]);
    }
    rejects(&d.bytes(), "deeper than 1024");
}

fn rich() -> Vec<u8> {
    let one = 1.0f32.to_bits();
    let mut d = Dl::new(24.0, 20.0);
    d.flags = 1;
    d.bg = [250, 240, 230, 255];
    d.op(&[1, 3, 0.5f32.to_bits()]);
    d.triangle();
    d.op(&[2, 2]);
    let p = d.f(&[5.0, 6.0, 4.0, 12.0, 9.0, 3.0]);
    let fill = d.b(&[200, 0, 0, 180, 0, 0, 200, 90]);
    let stroke = d.b(&[0, 0, 0, 255]);
    d.op(&[4, 11, 2, p, p + 2, p + 4, 2, fill, 1, stroke, one]);
    let r = d.f(&[1.5, 2.5, 8.0, 3.0, 3.0, 4.0, 6.0, 5.0]);
    d.op(&[
        6,
        13,
        2,
        r,
        r + 2,
        r + 4,
        r + 6,
        2,
        fill,
        1,
        stroke,
        one,
        one,
    ]);
    let l = d.f(&[1.0, 18.0, 20.0, 2.0, 1.0, 2.0, 22.0, 19.0]);
    d.op(&[
        5,
        13,
        2,
        l,
        l + 2,
        l + 4,
        l + 6,
        1,
        stroke,
        2.0f32.to_bits(),
        1,
        one,
        0,
    ]);
    let cnt = d.u(&[3, 1]);
    let xy = d.f(&[2.0, 2.0, 12.0, 18.0, 22.0, 4.0, 5.0, 5.0]);
    d.op(&[
        7,
        14,
        2,
        cnt,
        4,
        xy,
        2,
        fill,
        3.0f32.to_bits(),
        1,
        0,
        4.0f32.to_bits(),
        one,
        0,
    ]);
    d.bytes()
}

#[test]
fn the_rich_list_is_valid_and_renders() {
    let dl = DisplayList::from_bytes(&rich()).unwrap();
    let mut px = vec![0u8; 24 * 20 * 4];
    render(&Scalar, &dl, &mut px, 24, 20, Options::default()).unwrap();
    assert!(px.iter().any(|&b| b != 0));
}

#[test]
fn random_mutations_never_panic() {
    let good = rich();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut accepted = 0;
    for _ in 0..20_000 {
        let mut b = good.clone();
        for _ in 0..1 + rng.next() % 4 {
            let i = (rng.next() as usize) % b.len();
            match rng.next() % 3 {
                0 => b[i] = rng.next() as u8,
                1 => b[i] ^= 1 << (rng.next() % 8),
                _ => {
                    // overwrite a whole aligned word with an extreme value
                    let i = i & !3;
                    let v = [
                        0u32,
                        1,
                        u32::MAX,
                        0x7f80_0000, // inf
                        0x8000_0000, // -0.0
                        0x4f80_0000, // 2^32
                        0x7f7f_ffff, // f32::MAX
                        0xff7f_ffff, // -f32::MAX
                        0x3f00_0000, // 0.5
                    ][(rng.next() % 9) as usize];
                    if i + 4 <= b.len() {
                        b[i..i + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        if let Ok(dl) = DisplayList::from_bytes(&b) {
            accepted += 1;
            for aa in [true, false] {
                let mut px = vec![0u8; 24 * 20 * 4];
                let opts = Options {
                    antialias: aa,
                    threads: 1,
                };
                render(&Scalar, &dl, &mut px, 24, 20, opts).unwrap();
            }
        }
    }
    assert!(accepted > 100, "only {accepted} mutations were valid");
}

#[test]
fn a_wrong_target_size_is_an_error() {
    let dl = DisplayList::from_bytes(&base().bytes()).unwrap();
    let mut px = vec![0u8; 10];
    assert!(render(&Scalar, &dl, &mut px, 16, 16, Options::default()).is_err());
}
