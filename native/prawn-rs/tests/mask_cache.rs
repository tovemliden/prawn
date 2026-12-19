//! The cross-render glyph mask cache (`maskcache`): identical bytes cold
//! and warm, hits across display lists with equal outlines (and only
//! equal ones), eviction under the cap, a hostile list bounded by it, and
//! concurrent renders. Its own test binary with one test, because the cache
//! is process-wide and the checks read its counters.

use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::Scalar;
use prawn_rs::maskcache;
use prawn_rs::render::{Options, render};

mod common;
use common::Dl;

/// One Glyphs op: a table of outlines (a triangle of each size in `sides`,
/// shifted by `nudge`), one label per row of `labels`: (outline, x16, y16).
fn list(sides: &[u32], nudge: f32, labels: &[Vec<(u32, i32, i32)>], w: f64, h: f64) -> DisplayList {
    let mut d = Dl::new(w, h);
    let c = d.b(&[20, 40, 200, 230]);
    let counts: Vec<u32> = labels.iter().map(|l| l.len() as u32).collect();
    let lg = d.u(&counts);
    let flat: Vec<(u32, i32, i32)> = labels.iter().flatten().copied().collect();
    let mut words: Vec<u32> = flat.iter().map(|g| g.0).collect();
    words.extend(flat.iter().map(|g| g.1 as u32));
    words.extend(flat.iter().map(|g| g.2 as u32));
    let g = d.u(&words);
    let mut table: Vec<u32> = sides.iter().map(|s| s + 1).collect();
    table.extend(sides.iter().map(|s| s + 1));
    table.extend(sides.iter().map(|_| 1));
    let o = d.u(&table);
    let cc = d.u(&vec![3; sides.len()]);
    let xy: Vec<f32> = sides
        .iter()
        .flat_map(|&s| {
            let s = s as f32;
            [nudge, 0.0, s, s / 3.0 + nudge, s / 2.0, s]
        })
        .collect();
    let xy = d.f(&xy);
    let (n, ng, no) = (labels.len() as u32, flat.len() as u32, sides.len() as u32);
    d.op(&[8, 15, n, 1, c, 0, lg, ng, g, no, o, no, cc, 3 * no, xy]);
    DisplayList::from_bytes(&d.bytes()).expect("valid list")
}

fn draw(dl: &DisplayList, w: usize, h: usize, threads: usize) -> Vec<u8> {
    let mut px = vec![0u8; 4 * w * h];
    let opts = Options {
        antialias: true,
        threads,
    };
    render(&Scalar, dl, &mut px, w, h, opts).expect("renders");
    px
}

/// Labels of `per` glyphs cycling through `n` outlines at varied subpixel offsets.
fn labels(n: u32, count: usize, per: usize, seed: i32) -> Vec<Vec<(u32, i32, i32)>> {
    (0..count)
        .map(|i| {
            (0..per)
                .map(|j| {
                    let k = (i * per + j) as i32;
                    let o = (k as u32 * 7 + seed as u32) % n;
                    (
                        o,
                        16 * ((k * 37) % 180) + (k * 5 + seed) % 16,
                        16 * ((k * 23) % 100) + (k * 3) % 16,
                    )
                })
                .collect()
        })
        .collect()
}

fn uncached(dl: &DisplayList, w: usize, h: usize) -> Vec<u8> {
    let old = maskcache::set_budget(0);
    let px = draw(dl, w, h, 1);
    maskcache::set_budget(old);
    px
}

#[test]
fn the_cache_is_exact_bounded_and_shared() {
    maskcache::clear();
    assert_eq!(maskcache::info().2, maskcache::CACHE_BUDGET);
    let (w, h) = (200usize, 120usize);

    // cold and warm renders agree with an uncached one
    let a = list(
        &[5, 9, 14, 20],
        0.25,
        &labels(4, 30, 5, 0),
        w as f64,
        h as f64,
    );
    // equal outlines in other table slots
    let b_labels: Vec<Vec<(u32, i32, i32)>> = labels(4, 30, 5, 0)
        .into_iter()
        .map(|l| l.into_iter().map(|(o, x, y)| (3 - o, x, y)).collect())
        .collect();
    let b = list(&[20, 14, 9, 5], 0.25, &b_labels, w as f64, h as f64);
    // the same sizes and offsets, vertices one float32 step apart
    let nudged = 0.25 + f32::EPSILON / 4.0;
    let c = list(
        &[5, 9, 14, 20],
        nudged,
        &labels(4, 30, 5, 0),
        w as f64,
        h as f64,
    );
    let (expected, b_expected, c_expected) =
        (uncached(&a, w, h), uncached(&b, w, h), uncached(&c, w, h));
    assert_eq!(maskcache::info().0, 0, "a zero budget caches nothing");
    let cold = draw(&a, w, h, 1);
    let (entries, bytes, _) = maskcache::info();
    assert!(entries > 0 && bytes > 0);
    let warm = draw(&a, w, h, 4);
    assert_eq!(cold, expected);
    assert_eq!(warm, expected);
    assert_eq!(maskcache::info().0, entries, "a warm render adds nothing");

    // another list with equal outlines in other table slots: hits, nothing new
    assert_eq!(draw(&b, w, h, 2), b_expected);
    assert_eq!(
        maskcache::info().0,
        entries,
        "equal outlines from another list hit"
    );
    // vertices one float32 step apart: no false hit
    assert_eq!(draw(&c, w, h, 1), c_expected);
    assert!(
        maskcache::info().0 > entries,
        "different vertices are new entries"
    );

    // eviction: a small cap holds, and output does not change
    maskcache::clear();
    let old = maskcache::set_budget(40_000);
    let d = list(
        &[30, 41, 52, 60, 70],
        0.5,
        &labels(5, 60, 6, 3),
        w as f64,
        h as f64,
    );
    let d_expected = uncached(&d, w, h);
    for threads in [1, 3] {
        assert_eq!(draw(&d, w, h, threads), d_expected);
        let (n, bytes, cap) = maskcache::info();
        assert!(
            n > 0 && bytes <= cap && cap == 40_000,
            "{n} entries, {bytes} bytes"
        );
    }
    assert_eq!(draw(&a, w, h, 2), expected);
    assert!(maskcache::info().1 <= 40_000);
    maskcache::set_budget(old);

    // a hostile list: 600 distinct 256 x 256 masks (300 MB) through the default cap
    let big: Vec<Vec<(u32, i32, i32)>> = (0..2)
        .map(|l| {
            (0..300)
                .map(|i| {
                    let k = l * 300 + i;
                    (
                        k as u32 % 3,
                        16 * ((k * 97) % 700) + k / 3 % 16,
                        16 * ((k * 61) % 700) + k / 48,
                    )
                })
                .collect()
        })
        .collect();
    let hostile = list(&[254, 200, 150], 0.0, &big, 1024.0, 1024.0);
    for threads in [1, 4] {
        draw(&hostile, 1024, 1024, threads);
        let (_, bytes, cap) = maskcache::info();
        assert!(bytes <= cap, "{bytes} > {cap}");
    }

    // concurrent renders of different lists agree with sequential ones
    maskcache::clear();
    let lists: Vec<DisplayList> = (0..6)
        .map(|s| {
            let sides = [4 + s as u32, 9, 13 + s as u32, 17];
            list(
                &sides,
                0.125 * s as f32,
                &labels(4, 25, 4, s),
                w as f64,
                h as f64,
            )
        })
        .collect();
    let seq: Vec<Vec<u8>> = lists.iter().map(|dl| uncached(dl, w, h)).collect();
    std::thread::scope(|scope| {
        for round in 0..3 {
            let handles: Vec<_> = lists
                .iter()
                .enumerate()
                .map(|(i, dl)| scope.spawn(move || (i, draw(dl, w, h, 1 + (i + round) % 3))))
                .collect();
            for hdl in handles {
                let (i, px) = hdl.join().expect("no panic");
                assert_eq!(px, seq[i], "list {i}, round {round}");
            }
        }
    });
}
