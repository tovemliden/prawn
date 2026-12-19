//! The Glyphs op (DISPLAYLIST.md 4, "Glyphs") from Rust: mask placement,
//! the clamped sum per label, the mask cache's budget, and output
//! independent of bands and threads. Byte equality with the reference is
//! checked by the Python suites (test_rust_backend.py, test_differential.py).

use prawn_rs::dl::DisplayList;
use prawn_rs::glyphs::MASK_BUDGET;
use prawn_rs::kernels::Scalar;
use prawn_rs::render::{Options, render};

mod common;
use common::{Dl, Rng};

fn draw(d: &Dl, w: usize, h: usize, threads: usize, aa: bool) -> Vec<u8> {
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid list");
    let mut px = vec![0u8; 4 * w * h];
    let opts = Options {
        antialias: aa,
        threads,
    };
    render(&Scalar, &dl, &mut px, w, h, opts).expect("renders");
    px
}

fn px(img: &[u8], w: usize, x: usize, y: usize) -> [u8; 4] {
    let o = 4 * (y * w + x);
    [img[o], img[o + 1], img[o + 2], img[o + 3]]
}

/// One Glyphs op over a table of square outlines (`side` x `side` at the
/// mask's origin, in a mask one pixel larger), one label per entry of
/// `labels`: (outline, x16, y16) per glyph.
fn squares(d: &mut Dl, sides: &[u32], labels: &[&[(u32, i32, i32)]], rgba: [u8; 4]) {
    let c = d.b(&rgba);
    let counts: Vec<u32> = labels.iter().map(|l| l.len() as u32).collect();
    let lg = d.u(&counts);
    let flat: Vec<(u32, i32, i32)> = labels.iter().flat_map(|l| l.iter().copied()).collect();
    let mut words: Vec<u32> = flat.iter().map(|g| g.0).collect();
    words.extend(flat.iter().map(|g| g.1 as u32));
    words.extend(flat.iter().map(|g| g.2 as u32));
    let g = d.u(&words);
    let mut table: Vec<u32> = sides.iter().map(|s| s + 1).collect();
    table.extend(sides.iter().map(|s| s + 1));
    table.extend(sides.iter().map(|_| 1));
    let o = d.u(&table);
    let cc = d.u(&vec![4; sides.len()]);
    let xy: Vec<f32> = sides
        .iter()
        .flat_map(|&s| {
            let s = s as f32;
            [0.0, 0.0, s, 0.0, s, s, 0.0, s]
        })
        .collect();
    let xy = d.f(&xy);
    let (n, ng, no) = (labels.len() as u32, flat.len() as u32, sides.len() as u32);
    d.op(&[8, 15, n, 1, c, 0, lg, ng, g, no, o, no, cc, 4 * no, xy]);
}

#[test]
fn a_mask_lands_at_its_pixel_and_subpixel_position() {
    let red = [255, 0, 0, 255];
    let mut d = Dl::new(8.0, 8.0);
    // a 2 x 2 square at (1, 2) and one at (4.5, 2.25)
    squares(&mut d, &[2], &[&[(0, 16, 32)], &[(0, 72, 36)]], red);
    let img = draw(&d, 8, 8, 1, true);
    for (x, y) in [(1, 2), (2, 2), (1, 3), (2, 3)] {
        assert_eq!(px(&img, 8, x, y), red);
    }
    assert_eq!(px(&img, 8, 0, 2), [0; 4]);
    assert_eq!(px(&img, 8, 3, 3), [0; 4]);
    // the shifted square: a half column on each side, quarter rows
    assert_eq!(px(&img, 8, 5, 3)[3], 255);
    assert_eq!(px(&img, 8, 4, 2)[3], 96); // 0.5 * 0.75
    assert_eq!(px(&img, 8, 6, 4)[3], 32); // 0.5 * 0.25
    assert_eq!(px(&img, 8, 5, 2)[3], 191); // 0.75
}

#[test]
fn a_label_is_one_paint_of_its_clamped_mask_sum() {
    let half = [0, 0, 255, 128];
    let mut d = Dl::new(8.0, 4.0);
    // two squares overlapping in one column: coverage 2 there, clamped to 1
    squares(&mut d, &[2], &[&[(0, 0, 0), (0, 16, 0)]], half);
    // two half columns that meet: 0.5 + 0.5 = 1 in the shared pixel
    squares(&mut d, &[1], &[&[(0, 72, 0), (0, 88, 0)]], half);
    let img = draw(&d, 8, 4, 1, true);
    let one = px(&img, 8, 0, 0);
    assert_eq!(px(&img, 8, 1, 0), one); // overlapped: blended once
    assert_eq!(px(&img, 8, 2, 0), one);
    assert_eq!(px(&img, 8, 5, 0), one); // two halves: blended once
    assert_eq!(px(&img, 8, 4, 0)[3], 64);
}

#[test]
fn labels_off_the_canvas_and_transparent_labels_paint_nothing() {
    let mut d = Dl::new(8.0, 8.0);
    squares(
        &mut d,
        &[2],
        &[
            &[(0, -48, 0)],
            &[(0, 128, 16)],
            &[(0, 16, -48)],
            &[(0, 0, 128)],
        ],
        [9, 9, 9, 255],
    );
    squares(&mut d, &[2], &[&[(0, 16, 16)]], [9, 9, 9, 0]);
    assert!(draw(&d, 8, 8, 1, true).iter().all(|&b| b == 0));
    // partly on: clipped
    let mut d = Dl::new(8.0, 8.0);
    squares(
        &mut d,
        &[2],
        &[&[(0, -16, -16)], &[(0, 112, 112)]],
        [9, 9, 9, 255],
    );
    let img = draw(&d, 8, 8, 1, true);
    assert_eq!(px(&img, 8, 0, 0)[3], 255);
    assert_eq!(px(&img, 8, 7, 7)[3], 255);
    assert_eq!(img.iter().filter(|&&b| b != 0).count(), 8);
}

fn scattered(seed: u64, n: usize, size: u32) -> Dl {
    let mut rng = Rng(seed);
    let mut d = Dl::new(size as f64, size as f64);
    d.flags = 1;
    d.bg = [255, 255, 255, 255];
    let mut labels: Vec<Vec<(u32, i32, i32)>> = Vec::new();
    for _ in 0..n {
        let len = 1 + rng.next() % 5;
        let x = (rng.next() % (16 * (size as u64 + 20))) as i32 - 160;
        let y = (rng.next() % (16 * (size as u64 + 20))) as i32 - 160;
        labels.push(
            (0..len)
                .map(|i| {
                    (
                        (rng.next() % 3) as u32,
                        x + 50 * i as i32,
                        y + (i as i32 % 2),
                    )
                })
                .collect(),
        );
    }
    let refs: Vec<&[(u32, i32, i32)]> = labels.iter().map(|l| l.as_slice()).collect();
    squares(&mut d, &[2, 5, 11], &refs, [30, 60, 90, 200]);
    // a second op on the same table
    squares(&mut d, &[2, 5, 11], &refs[..n / 2], [200, 10, 10, 120]);
    d
}

#[test]
fn bands_and_threads_do_not_change_the_bytes() {
    for aa in [true, false] {
        let d = scattered(7, 400, 96);
        let one = draw(&d, 96, 96, 1, aa);
        for threads in [2, 3, 8] {
            assert_eq!(
                draw(&d, 96, 96, threads, aa),
                one,
                "threads={threads} aa={aa}"
            );
        }
        // a target smaller than the list
        let d = scattered(11, 200, 96);
        assert_eq!(draw(&d, 50, 70, 1, aa), draw(&d, 50, 70, 4, aa));
    }
}

#[test]
fn masks_over_the_cache_budget_are_computed_where_used() {
    // 256 x 256 masks: 512 KiB each; more distinct ones than the budget holds
    let side = 254u32;
    let n = MASK_BUDGET / (8 * 256 * 256) + 8;
    let filler: Vec<Vec<(u32, i32, i32)>> = (0..n)
        .map(|i| vec![(0, (i % 16) as i32, (i / 16) as i32)])
        .collect();
    let last = [(0u32, 16 * 300 + 7, 16 * 10 + 9)];
    let mut both = Dl::new(600.0, 300.0);
    let mut refs: Vec<&[(u32, i32, i32)]> = filler.iter().map(|l| l.as_slice()).collect();
    refs.push(&last);
    squares(&mut both, &[side], &refs, [0, 0, 0, 1]);
    let mut alone = Dl::new(600.0, 300.0);
    squares(&mut alone, &[side], &[&[(0, 0, 0)], &last], [0, 0, 0, 1]);
    for threads in [1, 4] {
        let a = draw(&both, 600, 300, threads, true);
        let b = draw(&alone, 600, 300, threads, true);
        for y in 0..300 {
            let o = 4 * (y * 600 + 290);
            assert_eq!(a[o..4 * (y * 600 + 600)], b[o..4 * (y * 600 + 600)]);
        }
    }
}
