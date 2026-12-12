//! The AMX kernels (`rust-amx`) against scalar versions: the tile dot
//! products against plain integer loops (exact), the tile row prefix sum
//! against the scalar fixed-point prefix sum (bit for bit), the fixed-point
//! sum against the float one (close), and whole renders against `rust`
//! (within 1/255, and independent of the thread count). On a machine
//! without AMX (or without the permission) the tests have nothing to
//! compare and pass vacuously (they say so); the pure-Rust parts (scalar
//! fixed point, the availability decision) always run.

mod common;

use common::{Dl, Rng};
use prawn_rs::dl::DisplayList;
use prawn_rs::kernels::amx::{
    Amx, CpuAmx, FRAC_BITS, Unavailable, decide, fixed_prefix_row, fixed_range_ok, quantize,
    set_min_cols,
};
use prawn_rs::kernels::{Kernels, Scalar, Variant};
use prawn_rs::render::{Options, render};

fn amx() -> Option<Amx> {
    match Amx::status() {
        Ok(k) => Some(k),
        Err(e) => {
            eprintln!("AMX not available ({}): nothing to compare", e.reason());
            None
        }
    }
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
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    fn byte(&mut self) -> u8 {
        self.0.next() as u8
    }
    /// Row lengths around the tile boundaries (64-column blocks, 128-column
    /// chunks, the AMX threshold) and some long ones.
    fn len(&mut self) -> usize {
        match self.below(6) {
            0 => [1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65][self.below(11) as usize],
            1 => [127, 128, 129, 191, 192, 255, 256, 257][self.below(8) as usize],
            2 => [383, 384, 385, 1023, 1024, 1025, 4097][self.below(7) as usize],
            _ => 1 + self.below(700) as usize,
        }
    }
    /// A per-column delta like the rasterizer's (sums of sub-band heights),
    /// or the values the quantization cares about.
    fn delta(&mut self) -> f64 {
        let tick = 1.0 / (1u64 << FRAC_BITS) as f64;
        match self.below(16) {
            0..=5 => 0.0,
            6 => 1.0,
            7 => -1.0,
            8 => self.range(-1.0, 1.0),
            9 => self.range(0.0, 1.0) - self.range(0.0, 1.0),
            10 => (self.below(9) as f64 - 4.0) * tick * 0.5, // ties at half a tick
            11 => (self.below(9) as f64 - 4.0) * tick * 0.25,
            12 => {
                if self.chance(0.5) {
                    1e-300
                } else {
                    -5e-324
                }
            }
            13 => self.range(-1.0, 1.0) * 1e-12,
            14 => self.range(-3.0, 3.0),
            _ => self.below(1000) as f64 / 999.0 - 0.5,
        }
    }
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// --- the tile primitive --------------------------------------------------------

fn dot_scalar(a: &[i32; 1024], b: &[i8; 1024]) -> [i32; 256] {
    let mut c = [0i32; 256];
    for m in 0..16 {
        for n in 0..16 {
            let mut s = 0i32;
            for k in 0..64 {
                s += a[m * 64 + k] * b[(k / 4) * 64 + 4 * n + k % 4] as i32;
            }
            c[m * 16 + n] = s;
        }
    }
    c
}

#[test]
fn tile_dot_products_are_exact() {
    let Some(k) = amx() else { return };
    let mut g = Gen::new(1);
    for case in 0..200 {
        let extreme = case % 4 == 0;
        let ua: [u8; 1024] = std::array::from_fn(|_| {
            if extreme {
                [0, 255][g.below(2) as usize]
            } else {
                g.byte()
            }
        });
        let sa: [i8; 1024] = std::array::from_fn(|_| {
            if extreme {
                [-128i8, 127][g.below(2) as usize]
            } else {
                g.byte() as i8
            }
        });
        let b: [i8; 1024] = std::array::from_fn(|_| {
            if extreme {
                [-128i8, 127][g.below(2) as usize]
            } else {
                g.byte() as i8
            }
        });
        let ua32 = ua.map(|v| v as i32);
        let sa32 = sa.map(|v| v as i32);
        assert_eq!(
            k.dpbusd(&ua, &b),
            dot_scalar(&ua32, &b),
            "case {case} (u8 x i8)"
        );
        assert_eq!(
            k.dpbssd(&sa, &b),
            dot_scalar(&sa32, &b),
            "case {case} (i8 x i8)"
        );
    }
}

// --- the fixed-point row prefix sum ----------------------------------------------

#[test]
fn fixed_prefix_row_is_the_exact_sum_of_the_quantized_deltas() {
    let mut g = Gen::new(2);
    for _ in 0..2000 {
        let n = g.len();
        let deltas: Vec<f64> = (0..n).map(|_| g.delta().clamp(-1.0, 1.0)).collect();
        let cells: Vec<f64> = (0..n).map(|_| g.range(-1.0, 1.0)).collect();
        let mut cov = vec![9.0; n];
        let run = fixed_prefix_row(&cells, &deltas, &mut cov).expect("in range");
        let mut exact: i128 = 0;
        for k in 0..n {
            exact += quantize(deltas[k]) as i128;
            let want = (exact as i64) as f64 / (1u64 << FRAC_BITS) as f64 + cells[k];
            assert_eq!(cov[k].to_bits(), want.to_bits());
        }
        assert_eq!(run, exact as f64 / (1u64 << FRAC_BITS) as f64);
    }
    // ties round to even, symmetrically: +h and -h cancel exactly
    let tick = 1.0 / (1u64 << FRAC_BITS) as f64;
    assert_eq!(quantize(0.5 * tick), 0);
    assert_eq!(quantize(1.5 * tick), 2);
    assert_eq!(quantize(-1.5 * tick), -2);
    let mut cov = [0.0; 2];
    let h = 0.123456789;
    assert_eq!(fixed_prefix_row(&[0.0; 2], &[h, -h], &mut cov), Some(0.0));
    assert_eq!(cov[1], 0.0);
}

#[test]
fn fixed_prefix_row_is_close_to_the_float_one() {
    let mut g = Gen::new(3);
    for _ in 0..2000 {
        let n = g.len();
        let deltas: Vec<f64> = (0..n).map(|_| g.delta().clamp(-1.0, 1.0)).collect();
        let cells: Vec<f64> = (0..n).map(|_| g.range(-1.0, 1.0)).collect();
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        let ra = Scalar.prefix_row(&cells, &deltas, &mut a);
        let rb = fixed_prefix_row(&cells, &deltas, &mut b).unwrap();
        let tol = 1e-15 * (n as f64 + 1.0) * (1.0 + ra.abs());
        assert!((ra - rb).abs() <= tol, "{ra} vs {rb}");
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= tol, "{x} vs {y}");
        }
    }
}

#[test]
fn out_of_range_deltas_are_refused() {
    let n = 100;
    let limit = 8192.0 / (n as f64 + 1.0);
    let mut d = vec![0.0; n];
    assert!(fixed_range_ok(&d));
    d[50] = limit;
    assert!(fixed_range_ok(&d));
    d[50] = -limit;
    assert!(fixed_range_ok(&d));
    for bad in [
        limit * (1.0 + f64::EPSILON),
        f64::NAN,
        f64::INFINITY,
        -f64::INFINITY,
    ] {
        d[50] = bad;
        assert!(!fixed_range_ok(&d), "{bad}");
        let mut cov = vec![7.0; n];
        assert_eq!(fixed_prefix_row(&vec![0.0; n], &d, &mut cov), None);
        assert!(cov.iter().all(|&c| c == 7.0), "untouched");
    }
}

#[test]
fn tile_prefix_row_matches_scalar_fixed_point_bit_for_bit() {
    let Some(k) = amx() else { return };
    let mut g = Gen::new(4);
    let mut refused = 0;
    for case in 0..5000 {
        let n = g.len();
        let sparse = g.chance(0.5);
        let deltas: Vec<f64> = (0..n)
            .map(|_| {
                if sparse && g.chance(0.9) {
                    0.0
                } else {
                    g.delta()
                }
            })
            .collect();
        let cells: Vec<f64> = (0..n)
            .map(|_| match g.below(4) {
                0 => 0.0,
                1 => -0.0,
                _ => g.range(-1.0, 1.0),
            })
            .collect();
        let (mut a, mut b, mut c) = (vec![5.0; n], vec![5.0; n], vec![5.0; n]);
        let ra = fixed_prefix_row(&cells, &deltas, &mut a);
        let rb = k.tile_prefix_row(&cells, &deltas, &mut b);
        let rc = k.vector_prefix_row(&cells, &deltas, &mut c);
        assert_eq!(
            ra.map(f64::to_bits),
            rb.map(f64::to_bits),
            "case {case} n {n}"
        );
        assert_eq!(
            ra.map(f64::to_bits),
            rc.map(f64::to_bits),
            "case {case} n {n}"
        );
        refused += ra.is_none() as usize;
        assert!(same_bits(&a, &b), "case {case} n {n} (tiles)");
        assert!(same_bits(&a, &c), "case {case} n {n} (vector scan)");
    }
    assert!((1..500).contains(&refused), "{refused} rows out of range");
}

#[test]
fn tile_prefix_row_at_the_range_limit_and_beyond() {
    let Some(k) = amx() else { return };
    let mut g = Gen::new(5);
    for case in 0..500 {
        let n = g.len();
        let limit = 8192.0 / (n as f64 + 1.0);
        // every delta at +-limit: the largest prefixes the range allows
        let mut deltas: Vec<f64> = (0..n)
            .map(|_| if g.chance(0.8) { limit } else { -limit })
            .collect();
        let cells = vec![0.25; n];
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        let mut c = vec![0.0; n];
        let ra = fixed_prefix_row(&cells, &deltas, &mut a).expect("at the limit");
        let rb = k
            .tile_prefix_row(&cells, &deltas, &mut b)
            .expect("at the limit");
        let rc = k
            .vector_prefix_row(&cells, &deltas, &mut c)
            .expect("at the limit");
        assert_eq!(ra.to_bits(), rb.to_bits(), "case {case}");
        assert_eq!(ra.to_bits(), rc.to_bits(), "case {case}");
        assert!(same_bits(&a, &b), "case {case}");
        assert!(same_bits(&a, &c), "case {case}");
        // one delta past it (or NaN): both refuse, cov untouched
        let i = g.below(n as u64) as usize;
        deltas[i] = [limit * 1.0000001, f64::NAN, f64::NEG_INFINITY][case % 3];
        let mut c = vec![3.0; n];
        assert_eq!(k.tile_prefix_row(&cells, &deltas, &mut c), None);
        assert_eq!(k.vector_prefix_row(&cells, &deltas, &mut c), None);
        assert!(c.iter().all(|&v| v == 3.0));
    }
}

/// `quantize` (mode-independent arithmetic) is `round_ties_even` in the
/// default rounding mode, across the whole range and at every kind of tie.
#[test]
fn quantize_is_round_half_even() {
    let mut g = Gen::new(8);
    let tick = 1.0 / (1u64 << FRAC_BITS) as f64;
    for _ in 0..200_000 {
        let d = match g.below(5) {
            0 => g.delta(),
            1 => (g.below(1 << 20) as f64 - (1 << 19) as f64 + 0.5) * tick,
            2 => (g.below(4000) as f64 - 2000.0) * 0.5 * tick + g.range(-1.0, 1.0),
            3 => g.range(-8192.0, 8192.0),
            _ => [8191.5, -8191.5, 4096.0 + 0.5 * tick, -0.0, 0.5 * tick][g.below(5) as usize],
        };
        let want = (d * (1u64 << FRAC_BITS) as f64).round_ties_even() as i64;
        assert_eq!(quantize(d), want, "{d:e}");
    }
}

/// Run `f` with the thread's MXCSR rounding control set to `rc` (0 nearest,
/// 1 down, 2 up, 3 toward zero), restoring the old MXCSR afterwards.
#[cfg(target_arch = "x86_64")]
fn with_rounding<T>(rc: u32, f: impl FnOnce() -> T) -> T {
    let mut old = 0u32;
    // SAFETY: STMXCSR/LDMXCSR on a live u32; only the rounding-control bits
    // change, and the old value is restored before returning.
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut old as *mut u32, options(nostack));
        let new = (old & !(3 << 13)) | (rc << 13);
        std::arch::asm!("ldmxcsr [{}]", in(reg) &new as *const u32, options(nostack));
    }
    let out = std::hint::black_box(f());
    // SAFETY: as above.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &old as *const u32, options(nostack)) };
    out
}

/// The quantization is round-to-nearest-even whatever the calling thread's
/// MXCSR rounding mode (a host application may change it): the tile and
/// vector sums keep matching the scalar fixed-point sum, which uses
/// `round_ties_even` (no MXCSR dependence).
#[cfg(target_arch = "x86_64")]
#[test]
fn quantization_ignores_the_mxcsr_rounding_mode() {
    let Some(k) = amx() else { return };
    let tick = 1.0 / (1u64 << FRAC_BITS) as f64;
    let mut g = Gen::new(7);
    for n in [5, 8, 64, 130, 300] {
        // fractions of a tick (ties and non-ties), on a dyadic base: every
        // step but the quantization is exact, so any mode must agree
        let deltas: Vec<f64> = (0..n)
            .map(|_| {
                let frac = [0.5, 1.5, -0.5, -1.5, 0.25, 0.75, -0.75, 2.5][g.below(8) as usize];
                (g.below(5) as f64 - 2.0) * 0.125 + frac * tick
            })
            .collect();
        let cells = vec![0.0; n];
        let mut want = vec![0.0; n];
        let rw = fixed_prefix_row(&cells, &deltas, &mut want).unwrap();
        for rc in 1..4 {
            let (mut s, mut t, mut v) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let (rs, rt, rv) = with_rounding(rc, || {
                (
                    fixed_prefix_row(&cells, &deltas, &mut s),
                    k.tile_prefix_row(&cells, &deltas, &mut t),
                    k.vector_prefix_row(&cells, &deltas, &mut v),
                )
            });
            assert_eq!(rs, Some(rw), "scalar, n {n} rc {rc}");
            assert_eq!(rt, Some(rw), "tiles, n {n} rc {rc}");
            assert_eq!(rv, Some(rw), "vector scan, n {n} rc {rc}");
            assert!(same_bits(&want, &s), "scalar, n {n} rc {rc}");
            assert!(same_bits(&want, &t), "tiles, n {n} rc {rc}");
            assert!(same_bits(&want, &v), "vector scan, n {n} rc {rc}");
        }
    }
}

/// Through the `Kernels` trait: fixed point (tiles or scalar by length);
/// out of range, the float AVX-512 sum, i.e. the scalar kernel's bits.
#[test]
fn prefix_row_dispatch() {
    let Some(k) = amx() else { return };
    let mut g = Gen::new(6);
    for _ in 0..2000 {
        let n = g.len();
        let mut deltas: Vec<f64> = (0..n).map(|_| g.delta()).collect();
        let cells: Vec<f64> = (0..n).map(|_| g.range(0.0, 1.0)).collect();
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        let ra = match fixed_prefix_row(&cells, &deltas, &mut a) {
            Some(r) => r,
            None => Scalar.prefix_row(&cells, &deltas, &mut a),
        };
        let rb = k.prefix_row(&cells, &deltas, &mut b);
        assert_eq!(ra.to_bits(), rb.to_bits());
        assert!(same_bits(&a, &b));
        deltas[n / 2] = 1e30;
        let ra = Scalar.prefix_row(&cells, &deltas, &mut a);
        let rb = k.prefix_row(&cells, &deltas, &mut b);
        assert_eq!(ra.to_bits(), rb.to_bits());
        assert!(same_bits(&a, &b));
    }
    // uses the shortest slice, like the other kernels
    let mut cov = vec![0.0; 3];
    let r = k.prefix_row(&[0.0; 300], &[0.5; 200], &mut cov);
    assert_eq!(r, 1.5);
    assert_eq!(cov, [0.5, 1.0, 1.5]);
}

// --- availability ---------------------------------------------------------------

#[test]
fn the_availability_decision() {
    let all = CpuAmx {
        amx_tile: true,
        amx_int8: true,
        palette_ok: true,
        os_tile_state: true,
    };
    let linux_x86 = cfg!(all(target_arch = "x86_64", target_os = "linux"));
    let never = || -> Result<(), i64> { panic!("must not ask the kernel") };
    assert_eq!(decide(true, true, all, never), Err(Unavailable::Disabled));
    if !linux_x86 {
        assert_eq!(decide(false, true, all, never), Err(Unavailable::Platform));
        return;
    }
    assert_eq!(decide(false, false, all, never), Err(Unavailable::NoAvx512));
    for cpu in [
        CpuAmx {
            amx_tile: false,
            ..all
        },
        CpuAmx {
            amx_int8: false,
            ..all
        },
        // AMX without palette 1 as 8 tiles of 16 rows x 64 bytes (and a
        // TMUL taking K = 16, N = 64): the fixed configuration would fault
        CpuAmx {
            palette_ok: false,
            ..all
        },
        CpuAmx::default(),
    ] {
        assert_eq!(
            decide(false, true, cpu, never),
            Err(Unavailable::NoCpuSupport)
        );
    }
    let no_os = CpuAmx {
        os_tile_state: false,
        ..all
    };
    assert_eq!(
        decide(false, true, no_os, never),
        Err(Unavailable::NoOsSupport)
    );
    // the kernel refuses: EPERM, ENOSPC (a signal stack too small), EINVAL (old kernel)
    for errno in [1, 28, 22] {
        let got = decide(false, true, all, || Err(-errno));
        assert_eq!(got, Err(Unavailable::PermissionDenied(-errno)));
        assert!(
            got.unwrap_err()
                .reason()
                .contains(&format!("errno {errno}"))
        );
    }
    let mut asked = 0;
    assert_eq!(
        decide(false, true, all, || {
            asked += 1;
            Ok(())
        }),
        Ok(())
    );
    assert_eq!(asked, 1);
    // The real status agrees with the variant's.
    assert_eq!(Amx::status().is_ok(), Variant::Amx.supported());
    assert_eq!(
        Variant::Amx.unavailable_reason(),
        Amx::status().err().map(|e| e.reason())
    );
    if CpuAmx::detect() == all && prawn_rs::kernels::avx512::Avx512::new().is_some() {
        // this machine has everything: the request was granted (and is idempotent)
        assert!(Amx::status().is_ok(), "{:?}", Amx::status().err());
        assert_eq!(prawn_rs::kernels::amx::request_tile_permission(), Ok(()));
    }
}

// --- whole renders -----------------------------------------------------------------

fn polygon(d: &mut Dl, rgba: [u8; 4], rule: u8, pts: &[f32]) {
    let c = d.b(&rgba);
    let r = d.b(&[rule]);
    let ic = d.u(&[1]);
    let cc = d.u(&[(pts.len() / 2) as u32]);
    let xy = d.f(pts);
    d.op(&[3, 10, 1, c, r, ic, 1, cc, pts.len() as u32 / 2, xy]);
}

/// Wide self-crossing stars (both rules, opaque and translucent), circles,
/// and a layer: long polygon rows reach the tile path.
fn scene(seed: u64, w: f64, h: f64) -> Dl {
    let mut g = Gen::new(seed);
    let mut d = Dl::new(w, h);
    if g.chance(0.5) {
        d.flags = 1;
        d.bg = [250, 240, 230, 255];
    }
    for k in 0..12 {
        if k == 6 {
            d.op(&[1, 3, 0.6f32.to_bits()]);
        }
        let n = 5 + g.below(20) as usize;
        let (cx, cy) = (g.range(0.0, w), g.range(0.0, h));
        let rad = g.range(w / 8.0, w);
        let step = (n / 2 - 1).max(1) as f64;
        let pts: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = i as f64 * std::f64::consts::TAU * step / n as f64;
                let rr = rad * g.range(0.3, 1.0);
                [(cx + rr * t.cos()) as f32, (cy + rr * t.sin()) as f32]
            })
            .collect();
        let rgba = [g.byte(), g.byte(), g.byte(), [255, 128, 77][k % 3]];
        polygon(&mut d, rgba, (k % 2) as u8, &pts);
        if k % 4 == 0 {
            // an axis-aligned rect polygon on half-pixel edges (exact ties)
            let (x0, y0) = (
                g.below(w as u64 / 2) as f32 + 0.5,
                g.below(h as u64 / 2) as f32,
            );
            let (x1, y1) = (x0 + w as f32 / 2.0, y0 + 10.25);
            polygon(
                &mut d,
                [255, 255, 255, 255],
                0,
                &[x0, y0, x1, y0, x1, y1, x0, y1],
            );
        }
    }
    d.op(&[2, 2]);
    d
}

fn draw<K: Kernels>(k: &K, d: &Dl, w: usize, h: usize, opts: Options) -> Vec<u8> {
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * w * h];
    render(k, &dl, &mut px, w, h, opts).expect("renders");
    px
}

#[test]
fn whole_renders_match_rust_within_one_level() {
    let Some(k) = amx() else { return };
    let (mut differing, mut total) = (0usize, 0usize);
    for seed in 0..30 {
        let (w, h) = (300 + seed as usize * 37, 90 + seed as usize * 3);
        let d = scene(seed, w as f64, h as f64);
        for antialias in [true, false] {
            let opts1 = Options {
                antialias,
                threads: 1,
            };
            let a = draw(&Scalar, &d, w, h, opts1);
            let b = draw(&k, &d, w, h, opts1);
            let c = draw(
                &k,
                &d,
                w,
                h,
                Options {
                    antialias,
                    threads: 3,
                },
            );
            assert!(b == c, "seed {seed}: depends on the thread count");
            if seed % 5 == 0 {
                // every row through the tiles, and none: the same bytes
                // (other tests running meanwhile are not affected either)
                for min in [0, usize::MAX] {
                    let old = set_min_cols(min);
                    let e = draw(&k, &d, w, h, opts1);
                    set_min_cols(old);
                    assert!(b == e, "seed {seed}: depends on the tile threshold {min}");
                }
            }
            if !antialias {
                assert!(
                    a == b,
                    "seed {seed}: aliased renders do not use the prefix sum"
                );
            }
            let max = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            assert!(max <= 1, "seed {seed} aa {antialias}: off by {max}");
            differing += a.iter().zip(&b).filter(|(x, y)| x != y).count();
            total += a.len();
        }
    }
    eprintln!("rust-amx vs rust: {differing} of {total} bytes differ (by 1)");
    assert!(differing * 10_000 <= total, "{differing} of {total}");
}

/// Rows up to 8191 columns stay in the fixed-point range (a column's delta
/// is at most 1); wider rows fall back to the float sum, so they give
/// `rust`'s bytes exactly.
#[test]
fn very_wide_rows_fall_back_to_the_float_sum() {
    let Some(k) = amx() else { return };
    let one = |n: usize| {
        let mut d = vec![0.0; n];
        d[0] = 1.0;
        d[n - 1] = -1.0;
        d
    };
    assert!(fixed_range_ok(&one(8191)));
    assert!(!fixed_range_ok(&one(8192)));
    for w in [8191usize, 8192, 9000] {
        let h = 3;
        let mut d = Dl::new(w as f64, h as f64);
        // a sliver whose rows span the canvas, with slanted (non-dyadic) sides
        let pts = [
            0.3f32,
            0.1,
            w as f32 - 0.7,
            0.35,
            w as f32 - 0.2,
            2.9,
            0.1,
            2.6,
        ];
        polygon(&mut d, [255, 120, 7, 255], 0, &pts);
        polygon(&mut d, [9, 200, 255, 128], 1, &pts);
        let opts = Options {
            antialias: true,
            threads: 1,
        };
        let a = draw(&Scalar, &d, w, h, opts);
        let b = draw(&k, &d, w, h, opts);
        let max = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(max <= 1, "width {w}: off by {max}");
        if w > 8191 {
            assert!(a == b, "width {w}: the float fallback is rust's sum");
        }
    }
}

#[test]
fn the_variant_is_listed_and_renders() {
    let d = scene(99, 400.0, 48.0);
    let dl = DisplayList::from_bytes(&d.bytes()).expect("valid");
    let mut px = vec![0u8; 4 * 400 * 48];
    assert_eq!(Variant::from_name("amx"), Some(Variant::Amx));
    assert_eq!(Variant::Amx.name(), "amx");
    let r = Variant::Amx.render(&dl, &mut px, 400, 48, Options::default());
    if Variant::Amx.supported() {
        r.unwrap();
        assert!(px.iter().any(|&b| b != 0));
    } else {
        assert!(r.unwrap_err().0.contains("not supported"));
        assert!(px.iter().all(|&b| b == 0));
    }
}
