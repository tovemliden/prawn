//! The SIMD kernel variants against the scalar kernels: every kernel on
//! randomized and adversarial inputs, and whole renders, must give the same
//! bits (coverage) and the same bytes (pixels). Each test runs once per
//! variant (`avx512::...`, `avx2::...`); on a CPU without a variant's
//! features its tests have nothing to compare and pass vacuously (they say
//! so).

mod common;

use common::{Dl, Rng};
use prawn_rs::circle::INNER_PARTIAL;
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::avx2::Avx2;
use prawn_rs::kernels::avx512::Avx512;
use prawn_rs::kernels::{Kernels, Paint, Scalar, Variant};
use prawn_rs::render::{Options, render};

/// A SIMD kernel variant under test.
trait Simd: Kernels + Sized {
    const VARIANT: Variant;
    const FEATURES: &str;
    fn new() -> Option<Self>;
    /// The variant's vector `atan2` on 8 pairs.
    fn atan2_8(&self, y: [f64; 8], x: [f64; 8]) -> [f64; 8];
}

impl Simd for Avx512 {
    const VARIANT: Variant = Variant::Avx512;
    const FEATURES: &str = "AVX-512 (F, BW, VL, DQ)";
    fn new() -> Option<Self> {
        Avx512::new()
    }
    fn atan2_8(&self, y: [f64; 8], x: [f64; 8]) -> [f64; 8] {
        Avx512::atan2_8(self, y, x)
    }
}

impl Simd for Avx2 {
    const VARIANT: Variant = Variant::Avx2;
    const FEATURES: &str = "AVX2";
    fn new() -> Option<Self> {
        Avx2::new()
    }
    fn atan2_8(&self, y: [f64; 8], x: [f64; 8]) -> [f64; 8] {
        let split = |v: [f64; 8]| -> ([f64; 4], [f64; 4]) {
            let (a, b) = v.split_at(4);
            (a.try_into().unwrap(), b.try_into().unwrap())
        };
        let ((y0, y1), (x0, x1)) = (split(y), split(x));
        let (a, b) = (self.atan2_4(y0, x0), self.atan2_4(y1, x1));
        std::array::from_fn(|l| if l < 4 { a[l] } else { b[l - 4] })
    }
}

fn simd<K: Simd>() -> Option<K> {
    let k = K::new();
    if k.is_none() {
        eprintln!("{} not available: nothing to compare", K::FEATURES);
    }
    k
}

struct Gen(Rng);

impl Gen {
    fn new(seed: u64) -> Gen {
        Gen(Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1))
    }
    fn unit(&mut self) -> f64 {
        (self.0.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn below(&mut self, n: u64) -> u64 {
        self.0.next() % n
    }
    fn byte(&mut self) -> u8 {
        self.0.next() as u8
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    /// A raw coverage, biased towards the values the snapping rule cares about.
    fn coverage(&mut self) -> f64 {
        match self.below(14) {
            0 => 0.0,
            1 => 1.0,
            2 => 1e-9,
            3 => 1e-9 * (1.0 + f64::EPSILON),
            4 => 1.0 - 1e-9,
            5 => 1.0 - 2e-9,
            6 => 1.0 + 1e-12,
            7 => 0.5,
            8 => -self.unit(),
            9 => f64::NAN,
            10 => self.below(256) as f64 / 255.0,
            11 => self.below(512) as f64 / 510.0,
            _ => self.unit(),
        }
    }
    /// A plausible premultiplied pixel, or (sometimes) arbitrary bytes.
    fn pixel(&mut self) -> [u8; 4] {
        let a = match self.below(4) {
            0 => 255,
            1 => 0,
            _ => self.byte(),
        };
        if self.chance(0.1) {
            return [self.byte(), self.byte(), self.byte(), a];
        }
        let c = |g: &mut Gen| (g.below(a as u64 + 1)) as u8;
        [c(self), c(self), c(self), a]
    }
    fn pixels(&mut self, n: usize) -> Vec<u8> {
        (0..n).flat_map(|_| self.pixel()).collect()
    }
    fn paint(&mut self) -> Paint {
        let a = match self.below(4) {
            0 => 255,
            1 => 0,
            _ => self.byte(),
        };
        Paint::new([self.byte(), self.byte(), self.byte(), a])
    }
    fn len(&mut self) -> usize {
        match self.below(4) {
            0 => self.below(5) as usize,
            1 => 1 + self.below(17) as usize,
            _ => self.below(70) as usize,
        }
    }
}

/// Bitwise equality, with every NaN equal to every NaN.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn blend_span_matches_scalar<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(1);
    for case in 0..20_000 {
        let n = g.len();
        let px = g.pixels(n);
        let paint = g.paint();
        let alpha = match g.below(6) {
            0 => paint.unit_alpha,
            1 => 0.5,
            2 => paint.unit_alpha * g.coverage().clamp(0.0, 1.0),
            _ => g.unit(),
        };
        let (mut a, mut b) = (px.clone(), px.clone());
        Scalar.blend_span(&mut a, &paint, alpha);
        k.blend_span(&mut b, &paint, alpha);
        assert_eq!(
            a, b,
            "case {case}: paint {paint:?} alpha {alpha:e} px {px:?}"
        );
    }
}

fn blend_coverage_matches_scalar<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(2);
    for case in 0..20_000 {
        let n = g.len();
        let px = g.pixels(n);
        let paint = g.paint();
        let cov: Vec<f64> = if g.chance(0.2) {
            // runs of equal coverage, as rasterizers produce them
            let c = g.coverage();
            (0..n)
                .map(|i| if i % 5 == 4 { g.coverage() } else { c })
                .collect()
        } else {
            (0..n).map(|_| g.coverage()).collect()
        };
        let (mut a, mut b) = (px.clone(), px.clone());
        Scalar.blend_coverage(&mut a, &cov, &paint);
        k.blend_coverage(&mut b, &cov, &paint);
        assert_eq!(a, b, "case {case}: paint {paint:?} cov {cov:?} px {px:?}");
    }
}

fn composite_span_matches_scalar<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(3);
    for case in 0..20_000 {
        let n = g.len();
        let src = g.pixels(n);
        let dst = g.pixels(n);
        let opacity = match g.below(5) {
            0 => 1.0,
            1 => 0.5,
            2 => g.below(256) as f64 / 255.0,
            _ => g.unit(),
        };
        let (mut a, mut b) = (dst.clone(), dst.clone());
        Scalar.composite_span(&mut a, &src, opacity);
        k.composite_span(&mut b, &src, opacity);
        assert_eq!(
            a, b,
            "case {case}: opacity {opacity:e} src {src:?} dst {dst:?}"
        );
    }
}

/// Mostly transparent layer rows (the vector kernel skips runs of alpha 0
/// a block at a time), with lengths around the block sizes.
fn composite_span_matches_scalar_on_sparse_layers<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(8);
    for case in 0..5_000 {
        let n = match g.below(3) {
            0 => g.below(40) as usize,
            1 => 16 * (1 + g.below(6) as usize) + g.below(3) as usize,
            _ => g.below(300) as usize,
        };
        let density = [0.0, 0.002, 0.02, 0.2][g.below(4) as usize];
        let src: Vec<u8> = (0..n)
            .flat_map(|_| {
                if g.chance(density) {
                    g.pixel()
                } else if g.chance(0.05) {
                    [g.byte(), g.byte(), g.byte(), 0] // alpha 0, color bytes set
                } else {
                    [0; 4]
                }
            })
            .collect();
        let dst = g.pixels(n);
        let opacity = g.unit();
        let (mut a, mut b) = (dst.clone(), dst.clone());
        Scalar.composite_span(&mut a, &src, opacity);
        k.composite_span(&mut b, &src, opacity);
        assert_eq!(a, b, "case {case}: n {n} opacity {opacity:e}");
    }
}

fn prefix_row_matches_scalar_bit_for_bit<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(4);
    for case in 0..20_000 {
        let n = g.len();
        let density = g.unit();
        let cells: Vec<f64> = (0..n)
            .map(|_| match g.below(5) {
                0 => 0.0,
                1 => -0.0,
                _ => g.range(-1.0, 1.0),
            })
            .collect();
        let deltas: Vec<f64> = (0..n)
            .map(|_| {
                if !g.chance(density) {
                    return 0.0;
                }
                match g.below(40) {
                    0 => -0.0,
                    1 => f64::NAN,
                    2 => f64::INFINITY,
                    3 => 1e-300,
                    _ => g.range(-1.0, 1.0) * if g.chance(0.5) { 1.0 } else { 1e-7 },
                }
            })
            .collect();
        let (mut a, mut b) = (vec![7.0; n], vec![7.0; n]);
        let ra = Scalar.prefix_row(&cells, &deltas, &mut a);
        let rb = k.prefix_row(&cells, &deltas, &mut b);
        assert!(
            same_bits(&a, &b) && same_bits(&[ra], &[rb]),
            "case {case}: cells {cells:?} deltas {deltas:?}"
        );
    }
}

fn prefix_row_take_matches_prefix_row_and_clears<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(41);
    for case in 0..20_000 {
        let n = g.len();
        let cells: Vec<f64> = (0..n)
            .map(|_| match g.below(4) {
                0 => 0.0,
                1 => -0.0,
                _ => g.range(-1.0, 1.0),
            })
            .collect();
        let deltas: Vec<f64> = (0..n)
            .map(|_| match g.below(6) {
                0 => g.range(-1.0, 1.0),
                1 => -0.0,
                2 => 1e-300,
                _ => 0.0,
            })
            .collect();
        let mut want = vec![7.0; n];
        let run_want = Scalar.prefix_row(&cells, &deltas, &mut want);
        fn take<K: Kernels>(k: &K, cells: &[f64], deltas: &[f64]) -> [Vec<f64>; 3] {
            let (mut c, mut d, mut got) = (cells.to_vec(), deltas.to_vec(), vec![7.0; cells.len()]);
            let run = k.prefix_row_take(&mut c, &mut d, &mut got);
            [got, vec![run], [c, d].concat()]
        }
        let zeros = vec![0.0; 2 * n];
        for [got, run, cleared] in [take(&Scalar, &cells, &deltas), take(&k, &cells, &deltas)] {
            assert!(
                same_bits(&want, &got) && same_bits(&[run_want], &run),
                "case {case}: cells {cells:?} deltas {deltas:?}"
            );
            assert!(same_bits(&cleared, &zeros), "case {case}: not cleared");
        }
    }
}

/// Mismatched lengths: the shortest slice wins, as with the scalar zip.
fn prefix_row_uses_the_shortest_slice<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let cells = [0.25; 19];
    let deltas = [0.5; 17];
    let (mut a, mut b) = ([9.0; 21], [9.0; 21]);
    let ra = Scalar.prefix_row(&cells, &deltas, &mut a);
    let rb = k.prefix_row(&cells, &deltas, &mut b);
    assert!(same_bits(&a, &b) && ra == rb);
}

fn edge_cells_match_scalar_bit_for_bit<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(5);
    for case in 0..20_000 {
        let width = 1 + g.below(3000) as i64;
        let mut xa = g.range(0.0, width as f64);
        let mut xb = (xa + g.range(0.0, 80.0) * g.unit()).min(width as f64);
        match g.below(6) {
            0 => xa = xa.floor(),
            1 => xb = xb.ceil().min(width as f64),
            2 => {
                xa = xa.floor() + 0.5;
                xb = xb.max(xa);
            }
            _ => {}
        }
        let c0 = xa as i64;
        if c0 >= width {
            continue;
        }
        let c1 = c0.max(xb.ceil() as i64 - 1);
        let last = c1.min(width - 1);
        let n = (last - c0 + 1) as usize;
        let h = g.range(-1.0, 1.0);
        let dydx = if xb > xa { h / (xb - xa) } else { h };
        let init: Vec<f64> = (0..n).map(|_| g.range(-2.0, 2.0)).collect();
        let (mut a, mut b) = (init.clone(), init.clone());
        Scalar.edge_cells(&mut a, c0, xa, xb, dydx);
        k.edge_cells(&mut b, c0, xa, xb, dydx);
        assert!(
            same_bits(&a, &b),
            "case {case}: c0 {c0} xa {xa:e} xb {xb:e} dydx {dydx:e}"
        );
    }
}

/// A batch of pixels of one ring, as `circle::fill_ring` collects them
/// (or arbitrary pixels near it: the kernel is defined for any pixel).
fn ring_batch(g: &mut Gen) -> (Vec<i64>, Vec<i64>, Vec<u8>, f64, f64, f64, f64) {
    let snap = |g: &mut Gen, v: f64| match g.below(4) {
        0 => v.floor(),
        1 => v.floor() + 0.5,
        _ => v,
    };
    let v = g.range(-20.0, 200.0);
    let cx = snap(g, v);
    let v = g.range(-20.0, 200.0);
    let cy = snap(g, v);
    let r_out = match g.below(5) {
        0 => {
            let v = g.range(0.5, 4.0);
            snap(g, v)
        }
        1 => g.range(0.01, 1.0),
        2 => g.range(50.0, 3000.0),
        _ => g.range(0.5, 30.0),
    };
    let r_in = match g.below(4) {
        0 => -1.0,
        1 => 0.0,
        _ => r_out * g.unit(),
    };
    let n = g.below(70) as usize;
    let (mut xs, mut ys, mut flags) = (vec![], vec![], vec![]);
    let span = (2.0 * r_out).ceil() as u64 + 3;
    let (mut x, mut y) = (
        (cx - r_out).floor() as i64 - 1,
        (cy - r_out).floor() as i64 - 1,
    );
    for _ in 0..n {
        if g.chance(0.3) {
            x = (cx - r_out).floor() as i64 - 1 + g.below(span) as i64;
            y = (cy - r_out).floor() as i64 - 1 + g.below(span) as i64;
        } else {
            x += 1;
        }
        xs.push(x);
        ys.push(y);
        let full = if g.chance(0.1) { 1 } else { 0 };
        let inner = if r_in > 0.0 && g.chance(0.6) { 2 } else { 0 };
        flags.push(full | inner);
    }
    (xs, ys, flags, cx, cy, r_out, r_in)
}

fn ring_cells_match_scalar_bit_for_bit<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(6);
    for case in 0..30_000 {
        let (xs, ys, flags, cx, cy, r_out, r_in) = ring_batch(&mut g);
        let n = xs.len();
        let (mut a, mut b) = (vec![5.0; n], vec![5.0; n]);
        Scalar.ring_cells(&mut a, &xs, &ys, &flags, cx, cy, r_out, r_in);
        k.ring_cells(&mut b, &xs, &ys, &flags, cx, cy, r_out, r_in);
        assert!(
            same_bits(&a, &b),
            "case {case}: cx {cx:e} cy {cy:e} r_out {r_out:e} r_in {r_in:e}\n \
             xs {xs:?}\n ys {ys:?}\n flags {flags:?}\n scalar {a:?}\n simd   {b:?}"
        );
    }
}

/// Every pixel around a few hundred whole circles, including radii and
/// centres on the pixel grid (cuts that coincide with pixel edges and with
/// each other) and rows symmetric about the centre (equal candidates).
fn ring_cells_match_scalar_on_whole_circles<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(7);
    let mut cases: Vec<(f64, f64, f64, f64)> = vec![
        (10.0, 10.0, 5.0, -1.0),
        (10.5, 10.5, 5.0, 4.0),
        (10.0, 10.5, 0.5, -1.0),
        (0.0, 0.0, 1.0, 0.5),
        (7.25, 3.75, 2.5, 1.5),
        (100.0, 100.0, 70.0, 69.0),
        (3.0, 3.0, 1e-3, -1.0),
    ];
    for _ in 0..300 {
        let r = g.range(0.05, 40.0);
        cases.push((
            g.range(0.0, 64.0),
            g.range(0.0, 64.0),
            r,
            r * g.range(-0.2, 1.0),
        ));
    }
    for (cx, cy, r_out, r_in) in cases {
        let (mut xs, mut ys) = (vec![], vec![]);
        for j in (cy - r_out).floor() as i64 - 1..(cy + r_out).ceil() as i64 + 1 {
            for i in (cx - r_out).floor() as i64 - 1..(cx + r_out).ceil() as i64 + 1 {
                xs.push(i);
                ys.push(j);
            }
        }
        for f in [0, INNER_PARTIAL] {
            let flags = vec![f; xs.len()];
            let (mut a, mut b) = (vec![0.0; xs.len()], vec![0.0; xs.len()]);
            Scalar.ring_cells(&mut a, &xs, &ys, &flags, cx, cy, r_out, r_in);
            k.ring_cells(&mut b, &xs, &ys, &flags, cx, cy, r_out, r_in);
            assert!(
                same_bits(&a, &b),
                "cx {cx} cy {cy} r {r_out} {r_in} flags {f}"
            );
        }
    }
}

// --- whole renders -----------------------------------------------------------

fn polygon(d: &mut Dl, rgba: [u8; 4], rule: u8, pts: &[f32]) {
    let c = d.b(&rgba);
    let r = d.b(&[rule]);
    let ic = d.u(&[1]);
    let cc = d.u(&[(pts.len() / 2) as u32]);
    let xy = d.f(pts);
    d.op(&[3, 10, 1, c, r, ic, 1, cc, pts.len() as u32 / 2, xy]);
}

/// Larger shapes than the raster tests use, so long spans and rows hit the
/// full-width vector paths: discs and rings, rects and frames, star polygons
/// (self-crossing, both rules), strokes, and nested layers.
fn big_scene(seed: u64, w: f64, h: f64) -> Dl {
    let mut g = Gen::new(seed);
    let mut d = Dl::new(w, h);
    if g.chance(0.5) {
        d.flags = 1;
        d.bg = [250, 240, 230, if g.chance(0.5) { 255 } else { 200 }];
    }
    for k in 0..16 {
        if k % 5 == 1 {
            let o = if g.chance(0.2) {
                1.0
            } else {
                g.range(0.1, 1.0)
            };
            d.op(&[1, 3, (o as f32).to_bits()]);
        }
        let n = 3 + g.below(12) as usize;
        let (cx, cy, rad) = (g.range(0.0, w), g.range(0.0, h), g.range(2.0, w));
        let pts: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = i as f64 * std::f64::consts::TAU * (n / 2 - 1).max(1) as f64 / n as f64;
                let rr = rad * g.range(0.3, 1.0);
                [(cx + rr * t.cos()) as f32, (cy + rr * t.sin()) as f32]
            })
            .collect();
        let rgba = [g.byte(), g.byte(), g.byte(), [255, 0, 128, 77][k % 4]];
        polygon(&mut d, rgba, (k % 2) as u8, &pts);
        let m = 12u32;
        let cols: Vec<f32> = (0..4 * m)
            .map(|i| match i / m {
                0 => g.range(-5.0, w + 5.0),
                1 => g.range(-5.0, h + 5.0),
                2 => g.range(0.0, w / 2.0),
                _ => g.range(0.0, h / 2.0),
            } as f32)
            .collect();
        let o = d.f(&cols);
        let fill = d.b(&[g.byte(), g.byte(), g.byte(), [255, 140, 0, 30][k % 4]]);
        let stroke = d.b(&[g.byte(), g.byte(), g.byte(), [200, 255][k % 2]]);
        let sw = (g.range(0.0, 9.0) as f32).to_bits();
        match k % 3 {
            0 => {
                d.op(&[4, 11, m, o, o + m, o + 2 * m, 1, fill, 1, stroke, sw]);
            }
            1 => {
                d.op(&[
                    6,
                    13,
                    m,
                    o,
                    o + m,
                    o + 2 * m,
                    o + 3 * m,
                    1,
                    fill,
                    1,
                    stroke,
                    sw,
                    (g.range(0.0, 6.0) as f32).to_bits(),
                ]);
            }
            _ => {
                d.op(&[
                    5,
                    13,
                    m,
                    o,
                    o + m,
                    o + 2 * m,
                    o + 3 * m,
                    1,
                    stroke,
                    sw,
                    g.below(3) as u32,
                    1.0f32.to_bits(),
                    0,
                ]);
            }
        }
        if k % 5 == 3 {
            d.op(&[2, 2]);
        }
    }
    d
}

fn draw<K: Kernels>(k: &K, d: &Dl, w: usize, h: usize, opts: Options) -> Vec<u8> {
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * w * h];
    render(k, &dl, &mut px, w, h, opts).expect("renders");
    px
}

fn whole_renders_are_byte_identical<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    for seed in 0..40 {
        let (w, h) = (97 + seed as usize * 7, 83 + seed as usize * 3);
        let d = big_scene(seed, w as f64, h as f64);
        for antialias in [true, false] {
            for threads in [1, 3] {
                let opts = Options { antialias, threads };
                let a = draw(&Scalar, &d, w, h, opts);
                let b = draw(&k, &d, w, h, opts);
                assert!(a == b, "seed {seed} aa {antialias} threads {threads}");
            }
        }
    }
}

fn the_variant_is_listed_and_renders<K: Simd>() {
    let d = big_scene(99, 64.0, 48.0);
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut a = vec![0u8; 4 * 64 * 48];
    let mut b = a.clone();
    let opts = Options::default();
    Variant::Scalar.render(&dl, &mut a, 64, 48, opts).unwrap();
    let r = K::VARIANT.render(&dl, &mut b, 64, 48, opts);
    assert_eq!(Variant::from_name(K::VARIANT.name()), Some(K::VARIANT));
    assert_eq!(K::VARIANT.supported(), K::new().is_some());
    if K::VARIANT.supported() {
        r.unwrap();
        assert_eq!(a, b);
    } else {
        assert!(r.is_err());
    }
}

/// Extreme magnitudes the random batches do not reach: huge radii and
/// centres far from the origin (cuts within an ulp of pixel edges and of
/// each other, `s(y)` underflowing to 0 at the rim), tiny radii (down to
/// subnormal products), rings of zero width, and centres and radii on the
/// pixel grid, so `|y| == r` and `x0 == -r` hold exactly.
fn ring_cells_match_scalar_at_extreme_magnitudes<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(8);
    for case in 0..6_000 {
        let r_out = match g.below(7) {
            0 => 10f64.powf(g.range(3.0, 9.0)),
            1 => 10f64.powf(g.range(-160.0, -3.0)),
            2 => (g.below(40) + 1) as f64,
            3 => (g.below(80) + 1) as f64 * 0.5,
            4 => f64::MIN_POSITIVE * g.range(1.0, 4.0),
            5 => 1.0 + f64::EPSILON * g.below(4) as f64,
            _ => g.range(0.5, 2e4),
        };
        let r_in = match g.below(5) {
            0 => r_out,
            1 => r_out * (1.0 - f64::EPSILON),
            2 => -1.0,
            3 => (r_out - 1.0).max(0.0),
            _ => r_out * g.unit(),
        };
        let far = if g.chance(0.5) { 1e6 } else { 0.0 };
        let cx = match g.below(3) {
            0 => (far + g.below(64) as f64).floor(),
            1 => far + g.below(64) as f64 + 0.5,
            _ => far + g.range(0.0, 64.0),
        };
        let cy = match g.below(3) {
            0 => g.below(64) as f64,
            1 => g.below(64) as f64 + 0.5,
            _ => g.range(0.0, 64.0),
        };
        // Pixels around the rim: at angle t, and their neighbours.
        let (mut xs, mut ys, mut flags) = (vec![], vec![], vec![]);
        let n = 1 + g.below(40) as usize;
        for _ in 0..n {
            let t = g.range(0.0, std::f64::consts::TAU);
            let (px, py) = (cx + r_out * t.cos(), cy + r_out * t.sin());
            let (dx, dy) = (g.below(3) as i64 - 1, g.below(3) as i64 - 1);
            xs.push(px.floor() as i64 + dx);
            ys.push(py.floor() as i64 + dy);
            flags.push(if r_in > 0.0 && g.chance(0.7) {
                INNER_PARTIAL
            } else {
                0
            });
        }
        let (mut a, mut b) = (vec![5.0; n], vec![5.0; n]);
        Scalar.ring_cells(&mut a, &xs, &ys, &flags, cx, cy, r_out, r_in);
        k.ring_cells(&mut b, &xs, &ys, &flags, cx, cy, r_out, r_in);
        assert!(
            same_bits(&a, &b),
            "case {case}: cx {cx:e} cy {cy:e} r_out {r_out:e} r_in {r_in:e}\n \
             xs {xs:?}\n ys {ys:?}\n scalar {a:?}\n simd   {b:?}"
        );
    }
}

/// Edges far right on a wide canvas, nearly vertical and nearly horizontal,
/// with endpoints an ulp apart and on column boundaries.
fn edge_cells_match_scalar_at_extreme_slopes<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(9);
    for case in 0..20_000 {
        let width: i64 = 1 << (1 + g.below(20));
        let mut xa = g.range(0.0, width as f64);
        if g.chance(0.3) {
            xa = xa.floor();
        }
        let xb = match g.below(4) {
            0 => xa + f64::EPSILON * xa.max(1.0),
            1 => xa.ceil() + g.below(30) as f64,
            2 => xa + g.range(0.0, 1e-6),
            _ => xa + g.range(0.0, 200.0),
        }
        .min(width as f64);
        let c0 = xa as i64;
        if c0 >= width || xb <= xa {
            continue;
        }
        let c1 = c0.max(xb.ceil() as i64 - 1);
        let last = c1.min(width - 1);
        let n = (last - c0 + 1) as usize;
        let h = match g.below(3) {
            0 => 1.0,
            1 => -g.unit() * 1e-12,
            _ => g.range(-1.0, 1.0),
        };
        let dydx = h / (xb - xa);
        let init: Vec<f64> = (0..n).map(|_| g.range(-2.0, 2.0)).collect();
        let (mut a, mut b) = (init.clone(), init.clone());
        Scalar.edge_cells(&mut a, c0, xa, xb, dydx);
        k.edge_cells(&mut b, c0, xa, xb, dydx);
        assert!(
            same_bits(&a, &b),
            "case {case}: c0 {c0} xa {xa:e} xb {xb:e} dydx {dydx:e}"
        );
    }
}

/// `blend_cells` (scattered pixels, gather/scatter) against the scalar
/// version: distinct offsets anywhere in the buffer, including its last
/// pixel and unaligned byte offsets, batches of every length.
fn blend_cells_match_scalar<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let mut g = Gen::new(10);
    for case in 0..20_000 {
        let npx = 1 + g.below(90) as usize;
        let len = 4 * npx
            + if g.chance(0.2) {
                g.below(4) as usize
            } else {
                0
            };
        let mut px: Vec<u8> = g.pixels(npx);
        px.resize(len, 0x5a);
        let aligned = g.chance(0.8);
        let mut cand: Vec<usize> = if aligned {
            (0..npx).map(|p| 4 * p).collect()
        } else {
            (0..=len - 4).step_by(4 + g.below(3) as usize).collect()
        };
        // a random distinct subset, in random order, always with the last pixel
        for i in (1..cand.len()).rev() {
            cand.swap(i, g.below(i as u64 + 1) as usize);
        }
        let m = g.below(cand.len() as u64 + 1) as usize;
        let mut offsets = cand[..m].to_vec();
        if aligned && g.chance(0.5) && !offsets.contains(&(4 * (npx - 1))) {
            offsets.push(4 * (npx - 1));
        }
        let cov: Vec<f64> = (0..offsets.len()).map(|_| g.coverage()).collect();
        let paint = g.paint();
        let (mut a, mut b) = (px.clone(), px.clone());
        Scalar.blend_cells(&mut a, &offsets, &cov, &paint);
        k.blend_cells(&mut b, &offsets, &cov, &paint);
        assert_eq!(a, b, "case {case}: offsets {offsets:?} cov {cov:?}");
    }
}

/// An offset whose pixel would end past the buffer panics (as slice
/// indexing does in the scalar version) before anything is read or written.
fn blend_cells_reject_offsets_past_the_end<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let paint = Paint::new([10, 20, 30, 200]);
    for (len, bad) in [
        (16usize, 13usize),
        (16, 16),
        (16, usize::MAX - 2),
        (3, 0),
        (0, 0),
    ] {
        let mut offsets = vec![0usize; 9];
        if len < 4 {
            offsets.truncate(1);
        }
        offsets[0] = bad;
        let cov = vec![0.5; offsets.len()];
        let mut px = vec![7u8; len];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            k.blend_cells(&mut px, &offsets, &cov, &paint)
        }));
        assert!(r.is_err(), "len {len} offset {bad}: no panic");
        assert!(px.iter().all(|&b| b == 7), "len {len} offset {bad}: wrote");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Scalar.blend_cells(&mut px, &offsets, &cov, &paint)
        }));
        assert!(r.is_err(), "scalar: len {len} offset {bad}: no panic");
    }
}

fn atan2_matches_scalar_bit_for_bit<K: Simd>() {
    let Some(k) = simd::<K>() else { return };
    let special = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.4375,
        0.6875,
        1.1875,
        2.4375,
        prawn_rs::atan2::TINY,
        prawn_rs::atan2::HUGE,
        1e-300,
        1e300,
        5e-324,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.43749999999999994,
        0.6874999999999999,
        1.1874999999999998,
        2.4374999999999996,
    ];
    let mut vals: Vec<f64> = special.to_vec();
    let mut s = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..40_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s >> 11) as f64 / (1u64 << 53) as f64;
        // log-uniform magnitudes around the branch points, both signs
        let mag = 10f64.powf(u * 8.0 - 4.0);
        vals.push(if s & 1 == 0 { mag } else { -mag });
    }
    let mut checked = 0;
    for (i, chunk) in vals.chunks(8).enumerate() {
        let mut y = [0.0; 8];
        let mut x = [0.0; 8];
        for (l, &v) in chunk.iter().enumerate() {
            y[l] = v;
            x[l] = vals[(i * 7 + l * 13) % vals.len()];
        }
        for (a, b) in [(y, x), (x, y)] {
            let got = k.atan2_8(a, b);
            for l in 0..8 {
                let want = prawn_rs::atan2::atan2(a[l], b[l]);
                assert!(
                    got[l].to_bits() == want.to_bits() || (got[l].is_nan() && want.is_nan()),
                    "atan2({}, {}): {} vs {}",
                    a[l],
                    b[l],
                    got[l],
                    want
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 80_000);
}

/// One module of `#[test]`s per variant, each calling the generic test.
macro_rules! suite {
    ($($m:ident: $k:ty),*) => {
        $(
            mod $m {
                #[test]
                fn blend_span_matches_scalar() {
                    super::blend_span_matches_scalar::<$k>()
                }
                #[test]
                fn blend_coverage_matches_scalar() {
                    super::blend_coverage_matches_scalar::<$k>()
                }
                #[test]
                fn composite_span_matches_scalar() {
                    super::composite_span_matches_scalar::<$k>()
                }
                #[test]
                fn composite_span_matches_scalar_on_sparse_layers() {
                    super::composite_span_matches_scalar_on_sparse_layers::<$k>()
                }
                #[test]
                fn prefix_row_matches_scalar_bit_for_bit() {
                    super::prefix_row_matches_scalar_bit_for_bit::<$k>()
                }
                #[test]
                fn prefix_row_take_matches_prefix_row_and_clears() {
                    super::prefix_row_take_matches_prefix_row_and_clears::<$k>()
                }
                #[test]
                fn prefix_row_uses_the_shortest_slice() {
                    super::prefix_row_uses_the_shortest_slice::<$k>()
                }
                #[test]
                fn edge_cells_match_scalar_bit_for_bit() {
                    super::edge_cells_match_scalar_bit_for_bit::<$k>()
                }
                #[test]
                fn ring_cells_match_scalar_bit_for_bit() {
                    super::ring_cells_match_scalar_bit_for_bit::<$k>()
                }
                #[test]
                fn ring_cells_match_scalar_on_whole_circles() {
                    super::ring_cells_match_scalar_on_whole_circles::<$k>()
                }
                #[test]
                fn whole_renders_are_byte_identical() {
                    super::whole_renders_are_byte_identical::<$k>()
                }
                #[test]
                fn ring_cells_match_scalar_at_extreme_magnitudes() {
                    super::ring_cells_match_scalar_at_extreme_magnitudes::<$k>()
                }
                #[test]
                fn edge_cells_match_scalar_at_extreme_slopes() {
                    super::edge_cells_match_scalar_at_extreme_slopes::<$k>()
                }
                #[test]
                fn blend_cells_match_scalar() {
                    super::blend_cells_match_scalar::<$k>()
                }
                #[test]
                fn blend_cells_reject_offsets_past_the_end() {
                    super::blend_cells_reject_offsets_past_the_end::<$k>()
                }
                #[test]
                fn atan2_matches_scalar_bit_for_bit() {
                    super::atan2_matches_scalar_bit_for_bit::<$k>()
                }
                #[test]
                fn the_variant_is_listed_and_renders() {
                    super::the_variant_is_listed_and_renders::<$k>()
                }
            }
        )*
    };
}

suite!(avx512: prawn_rs::kernels::avx512::Avx512, avx2: prawn_rs::kernels::avx2::Avx2);
