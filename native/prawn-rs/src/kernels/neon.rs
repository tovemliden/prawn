//! NEON kernels (`rust-neon`): the scalar kernels, two float64 lanes at a
//! time (aarch64: Apple Silicon, ARM servers), giving the same bits and bytes.
//!
//! A port of the AVX-512 kernels (`avx512`, which explains the choices:
//! float64 lanes, not float32; clamped cut candidates for circle coverage;
//! prawn's own `atan2`) to 128-bit vectors. Every kernel performs, per
//! lane, the scalar kernel's float64 operations in the scalar kernel's
//! order: `fadd`, `fsub`, `fmul`, `fdiv` and `fsqrt` on `float64x2_t` are
//! correctly rounded like their scalar forms, no `a * b + c` is fused
//! (separate `vmulq_f64` and `vaddq_f64` stay separate: Rust does not
//! contract them, and no `vfmaq_f64` is used), there are no reciprocal
//! estimates, and every selection (`if a > b { a } else { b }`) is written
//! as that comparison and a bit select (`vbslq_f64`), never as `fmax` /
//! `fmin` (whose NaN and signed-zero rules differ from the scalar `if`).
//! Float to byte conversion is `vminq_f64` with 255 (NaN stays NaN) and
//! `fcvtzu` (truncates; negative and NaN give 0), which is Rust's `v as u8`.
//! `tests/simd_neon.rs` checks every kernel bit for bit on randomized and
//! adversarial inputs, and whole renders byte for byte.
//!
//! Kernels (all of the trait's): `blend_span`, `blend_coverage`,
//! `blend_cells`, `composite_span` work on four RGBA8 pixels per step (16
//! bytes widened to eight vectors, one pixel's `[r, g]` or `[b, a]` each);
//! `prefix_row` stays sequential but skips blocks of 8 zero deltas with
//! one vector add per pair of columns (a zero delta leaves the running sum's
//! bits unchanged); `edge_cells` does two columns per step; `ring_cells`
//! two pixels per step, with `atan2` on both lanes. Two lanes is narrow:
//! the vector `atan2` evaluates its four branches' operands for both lanes
//! but, unlike the AVX-512 form, selects each lane's numerator and
//! denominator first, so it divides only as often as the scalar code.
//!
//! Safety: NEON is part of every aarch64 target Rust supports with a
//! floating-point unit (`target_feature = "neon"` is on by default). The
//! kernels are compiled only where the feature is enabled at compile time,
//! so calling the `#[target_feature(enable = "neon")]` functions in `imp`
//! (the `unsafe` in the `Kernels` methods) needs no runtime detection. The
//! only other `unsafe` is vector loads and stores through pointers to
//! fixed-size arrays (helpers at the top of `imp`), which stay inside them.

use super::Kernels;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::Paint;
use std::sync::OnceLock;

/// The NEON kernels. Construct with [`Neon::new`] (None off aarch64, or if
/// `PRAWN_RS_DISABLE` lists `neon`).
#[derive(Debug, Clone, Copy)]
pub struct Neon {
    _detected: (),
}

impl Neon {
    /// The kernels, on aarch64 unless `PRAWN_RS_DISABLE` lists `neon`.
    /// Decided once per process, on the first call (the Python module makes
    /// it at import), for the reasons given on `avx512::Avx512::new`.
    pub fn new() -> Option<Neon> {
        static KERNELS: OnceLock<Option<Neon>> = OnceLock::new();
        *KERNELS.get_or_init(|| {
            if super::disabled_by_env("neon") {
                None
            } else {
                Neon::detect()
            }
        })
    }

    /// The kernels, if this build targets aarch64 with NEON (ignoring
    /// `PRAWN_RS_DISABLE`). NEON is mandatory there, so this is a
    /// compile-time answer.
    pub fn detect() -> Option<Neon> {
        cfg!(all(target_arch = "aarch64", target_feature = "neon"))
            .then_some(Neon { _detected: () })
    }

    /// `crate::atan2::atan2` on 2 lanes, as the circle kernels evaluate it
    /// (exposed for the bit-for-bit tests in `tests/simd_neon.rs`).
    pub fn atan2_2(&self, y: [f64; 2], x: [f64; 2]) -> [f64; 2] {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: NEON is enabled at compile time (the cfg above).
            unsafe { imp::atan2_lanes(y, x) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let _ = (y, x);
            unreachable!("a Neon value cannot exist off aarch64")
        }
    }
}

// Off aarch64 a `Neon` can never be constructed; the scalar defaults keep
// the crate compiling.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
impl Kernels for Neon {}

// Every method below: SAFETY: this impl is compiled only where NEON is
// enabled at compile time, so the `#[target_feature(enable = "neon")]`
// functions in `imp` can run on every CPU this code runs on.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl Kernels for Neon {
    const BATCH: bool = true;

    #[inline]
    fn blend_span(&self, px: &mut [u8], paint: &Paint, alpha: f64) {
        unsafe { imp::blend_span(px, paint, alpha) }
    }

    #[inline]
    fn blend_coverage(&self, px: &mut [u8], cov: &[f64], paint: &Paint) {
        unsafe { imp::blend_coverage(px, cov, paint) }
    }

    #[inline]
    fn blend_cells(&self, px: &mut [u8], offsets: &[usize], cov: &[f64], paint: &Paint) {
        unsafe { imp::blend_cells(px, offsets, cov, paint) }
    }

    #[inline]
    fn composite_span(&self, dst: &mut [u8], src: &[u8], opacity: f64) {
        unsafe { imp::composite_span(dst, src, opacity) }
    }

    #[inline]
    fn prefix_row(&self, cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        unsafe { imp::prefix_row(cells, deltas, cov) }
    }

    #[inline]
    fn ring_cells(
        &self,
        out: &mut [f64],
        xs: &[i64],
        ys: &[i64],
        flags: &[u8],
        cx: f64,
        cy: f64,
        r_out: f64,
        r_in: f64,
    ) {
        unsafe { imp::ring_cells(out, xs, ys, flags, cx, cy, r_out, r_in) }
    }

    #[inline]
    fn edge_cells(&self, cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
        unsafe { imp::edge_cells(cells, c0, xa, xb, dydx) }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod imp {
    use super::Paint;
    use crate::kernels::scalar::COVERAGE_EPS;
    use std::arch::aarch64::*;

    type F = float64x2_t;
    type M = uint64x2_t;

    // --- memory: the only unsafe ----------------------------------------------

    #[inline]
    #[target_feature(enable = "neon")]
    fn ld(a: &[f64; 2]) -> F {
        // SAFETY: reads the 2 floats of `a`.
        unsafe { vld1q_f64(a.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn st(a: &mut [f64; 2], v: F) {
        // SAFETY: writes the 2 floats of `a`.
        unsafe { vst1q_f64(a.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn ld_i64(a: &[i64; 2]) -> int64x2_t {
        // SAFETY: reads the 2 integers of `a`.
        unsafe { vld1q_s64(a.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn ld_u8(a: &[u8; 16]) -> uint8x16_t {
        // SAFETY: reads the 16 bytes of `a`.
        unsafe { vld1q_u8(a.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn st_u8(a: &mut [u8; 16], v: uint8x16_t) {
        // SAFETY: writes the 16 bytes of `a`.
        unsafe { vst1q_u8(a.as_mut_ptr(), v) }
    }

    /// Up to 2 floats from the front of `s`; lanes past its end are 0.
    #[inline]
    #[target_feature(enable = "neon")]
    fn load_f64(s: &[f64]) -> F {
        match s.first_chunk::<2>() {
            Some(a) => ld(a),
            None => {
                let mut a = [0.0; 2];
                a[..s.len()].copy_from_slice(s);
                ld(&a)
            }
        }
    }

    /// Store lanes `0..min(2, s.len())` of `v` into `s`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn store_f64(s: &mut [f64], v: F) {
        match s.first_chunk_mut::<2>() {
            Some(a) => st(a, v),
            None => {
                let a = to_array(v);
                let n = s.len();
                s.copy_from_slice(&a[..n]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn to_array(v: F) -> [f64; 2] {
        let mut a = [0.0; 2];
        st(&mut a, v);
        a
    }

    // --- lanes and masks -----------------------------------------------------

    #[inline]
    #[target_feature(enable = "neon")]
    fn splat(v: f64) -> F {
        vdupq_n_f64(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pair(a: f64, b: f64) -> F {
        ld(&[a, b])
    }

    /// `if m { a } else { b }` per lane.
    #[inline]
    #[target_feature(enable = "neon")]
    fn sel(m: M, a: F, b: F) -> F {
        vbslq_f64(m, a, b)
    }

    /// `if m { v } else { 0 }` per lane.
    #[inline]
    #[target_feature(enable = "neon")]
    fn maskz(m: M, v: F) -> F {
        vreinterpretq_f64_u64(vandq_u64(m, vreinterpretq_u64_f64(v)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn not(m: M) -> M {
        vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(m)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn and(a: M, b: M) -> M {
        vandq_u64(a, b)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn or(a: M, b: M) -> M {
        vorrq_u64(a, b)
    }

    /// Whether any lane of `m` is set.
    #[inline]
    #[target_feature(enable = "neon")]
    fn any(m: M) -> bool {
        vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0
    }

    /// A mask with lane `l` set where `bits` has bit `l`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn mask(bits: [bool; 2]) -> M {
        let a = bits.map(|b| if b { u64::MAX } else { 0 });
        // SAFETY: reads the 2 integers of `a`.
        unsafe { vld1q_u64(a.as_ptr()) }
    }

    // Comparisons: ordered (false for NaN), as Rust's operators on f64.
    #[inline]
    #[target_feature(enable = "neon")]
    fn gt(a: F, b: F) -> M {
        vcgtq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn lt(a: F, b: F) -> M {
        vcltq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn ge(a: F, b: F) -> M {
        vcgeq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn le(a: F, b: F) -> M {
        vcleq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn eq(a: F, b: F) -> M {
        vceqq_f64(a, b)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn add(a: F, b: F) -> F {
        vaddq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn sub(a: F, b: F) -> F {
        vsubq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn mul(a: F, b: F) -> F {
        vmulq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn div(a: F, b: F) -> F {
        vdivq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn neg(v: F) -> F {
        vnegq_f64(v)
    }

    // --- pixels --------------------------------------------------------------

    /// Byte indices for `widen`: vector `j` takes bytes `2j` and `2j + 1`
    /// into the low byte of its two 64-bit lanes (index 255 reads as 0).
    const WIDEN: [[u8; 16]; 8] = {
        let mut t = [[255u8; 16]; 8];
        let mut j = 0;
        while j < 8 {
            t[j][0] = 2 * j as u8;
            t[j][8] = 2 * j as u8 + 1;
            j += 1;
        }
        t
    };

    /// 16 bytes (4 RGBA pixels) to 8 vectors: `[r, g]`, `[b, a]` of pixel 0,
    /// then of pixels 1, 2, 3 (exact: integers below 256).
    #[inline]
    #[target_feature(enable = "neon")]
    fn widen(b: uint8x16_t) -> [F; 8] {
        WIDEN.map(|idx| vcvtq_f64_u64(vreinterpretq_u64_u8(vqtbl1q_u8(b, ld_u8(&idx)))))
    }

    /// 8 vectors back to 16 bytes, each lane exactly as Rust's `v as u8`
    /// (truncate, saturate to 0..=255, NaN to 0): `fmin` with 255 keeps
    /// NaN, and `fcvtzu` truncates, saturates negatives to 0 and turns NaN
    /// into 0.
    #[inline]
    #[target_feature(enable = "neon")]
    fn narrow(v: [F; 8]) -> uint8x16_t {
        let top = splat(255.0);
        let w = v.map(|x| vreinterpretq_u32_u64(vcvtq_u64_f64(vminq_f64(x, top))));
        let h = [
            vuzp1q_u32(w[0], w[1]),
            vuzp1q_u32(w[2], w[3]),
            vuzp1q_u32(w[4], w[5]),
            vuzp1q_u32(w[6], w[7]),
        ]
        .map(|v| vreinterpretq_u16_u32(v));
        let b0 = vreinterpretq_u8_u16(vuzp1q_u16(h[0], h[1]));
        let b1 = vreinterpretq_u8_u16(vuzp1q_u16(h[2], h[3]));
        vuzp1q_u8(b0, b1)
    }

    /// `(c + d * k) + 0.5`, the rounding rule before truncation.
    #[inline]
    #[target_feature(enable = "neon")]
    fn over(c: F, d: F, k: F) -> F {
        add(add(c, mul(d, k)), splat(0.5))
    }

    /// Straight color as `[r, g]` and `[b, 255]`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn color(rgba: [u8; 4]) -> [F; 2] {
        let [r, g, b, _] = rgba.map(|v| v as f64);
        [pair(r, g), pair(b, 255.0)]
    }

    /// Run `f` on the whole pixels of `px` 4 at a time (16 bytes; a shorter
    /// tail through a zero-padded copy, of which only whole pixels are
    /// written back). `f` gets the chunk index and the 16 bytes, and
    /// returns the new ones.
    #[inline]
    #[target_feature(enable = "neon")]
    fn for_pixels(px: &mut [u8], mut f: impl FnMut(usize, uint8x16_t) -> uint8x16_t) {
        let (chunks, tail) = px.as_chunks_mut::<16>();
        for (i, ch) in chunks.iter_mut().enumerate() {
            let v = f(i, ld_u8(ch));
            st_u8(ch, v);
        }
        let n = tail.len() / 4 * 4;
        if n > 0 {
            let mut t = [0u8; 16];
            t[..n].copy_from_slice(&tail[..n]);
            let v = f(chunks.len(), ld_u8(&t));
            st_u8(&mut t, v);
            tail[..n].copy_from_slice(&t[..n]);
        }
    }

    /// Scalar: per channel `(S * alpha + D * (1 - alpha) + 0.5) as u8`, with
    /// `S * alpha` computed once per channel.
    #[target_feature(enable = "neon")]
    pub fn blend_span(px: &mut [u8], paint: &Paint, alpha: f64) {
        let a = splat(alpha);
        let [s0, s1] = color(paint.rgba);
        let c = [mul(s0, a), mul(s1, a)];
        let k = splat(1.0 - alpha);
        for_pixels(px, |_, old| {
            let d = widen(old);
            narrow(std::array::from_fn(|j| over(c[j % 2], d[j], k)))
        });
    }

    /// One pixel of `blend_coverage`: `c` holds its raw coverage in both
    /// lanes, `d` its two vectors. Unpainted pixels keep `d` (which narrows
    /// back to the same bytes).
    #[inline]
    #[target_feature(enable = "neon")]
    fn blend_cov1(c: F, d: [F; 2], s: [F; 2], unit_alpha: F) -> [F; 2] {
        let one = splat(1.0);
        let paint = gt(c, splat(COVERAGE_EPS));
        let full = ge(c, splat(1.0 - COVERAGE_EPS));
        let c = sel(full, one, c); // snap()
        let alpha = mul(unit_alpha, c);
        let k = sub(one, alpha);
        [0, 1].map(|j| sel(paint, over(mul(s[j], alpha), d[j], k), d[j]))
    }

    /// Four pixels of `blend_coverage`, coverages in `c01` and `c23`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn blend_cov4(old: uint8x16_t, c01: F, c23: F, s: [F; 2], ua: F) -> uint8x16_t {
        let d = widen(old);
        let cs = [
            vdupq_laneq_f64::<0>(c01),
            vdupq_laneq_f64::<1>(c01),
            vdupq_laneq_f64::<0>(c23),
            vdupq_laneq_f64::<1>(c23),
        ];
        let mut out = d;
        for (p, &c) in cs.iter().enumerate() {
            let [a, b] = blend_cov1(c, [d[2 * p], d[2 * p + 1]], s, ua);
            out[2 * p] = a;
            out[2 * p + 1] = b;
        }
        narrow(out)
    }

    /// Scalar: runs of equal coverage blend as spans (`fill_solid` for an
    /// opaque paint at coverage 1, which the formula reproduces exactly:
    /// `S * 1 + D * 0 + 0.5` truncates to `S`); nothing at or below EPS.
    #[target_feature(enable = "neon")]
    pub fn blend_coverage(px: &mut [u8], cov: &[f64], paint: &Paint) {
        let s = color(paint.rgba);
        let ua = splat(paint.unit_alpha);
        let n = cov.len().min(px.len() / 4);
        let px = &mut px[..4 * n];
        for_pixels(px, |i, old| {
            let c = &cov[4 * i..(4 * i + 4).min(n)];
            // lanes past the end: coverage 0 (not painted, not stored)
            let (c01, c23) = (load_f64(c), load_f64(c.get(2..).unwrap_or(&[])));
            blend_cov4(old, c01, c23, s, ua)
        });
    }

    /// Scattered pixels, 4 per step: copied into a vector, the
    /// `blend_coverage` arithmetic, and the painted ones copied back.
    #[target_feature(enable = "neon")]
    pub fn blend_cells(px: &mut [u8], offsets: &[usize], cov: &[f64], paint: &Paint) {
        let n = offsets.len().min(cov.len());
        let limit = px.len().checked_sub(4);
        // Nothing is written unless every offset is in range (the scalar
        // version panics at the first bad one, as slice indexing does).
        assert!(
            offsets[..n].iter().all(|&o| limit.is_some_and(|l| o <= l)),
            "blend_cells: pixel offset out of range"
        );
        let s = color(paint.rgba);
        let ua = splat(paint.unit_alpha);
        let eps = COVERAGE_EPS;
        for (offs, cv) in offsets[..n].chunks(4).zip(cov[..n].chunks(4)) {
            if !cv.iter().any(|&c| c > eps) {
                continue;
            }
            let mut t = [0u8; 16];
            for (l, &o) in offs.iter().enumerate() {
                t[4 * l..4 * l + 4].copy_from_slice(&px[o..o + 4]);
            }
            let (c01, c23) = (load_f64(cv), load_f64(cv.get(2..).unwrap_or(&[])));
            let v = blend_cov4(ld_u8(&t), c01, c23, s, ua);
            st_u8(&mut t, v);
            for (l, (&o, &c)) in offs.iter().zip(cv).enumerate() {
                if c > eps {
                    px[o..o + 4].copy_from_slice(&t[4 * l..4 * l + 4]);
                }
            }
        }
    }

    /// Byte lanes of the alpha channels in 4 pixels.
    const ALPHAS: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];

    #[target_feature(enable = "neon")]
    pub fn composite_span(dst: &mut [u8], src: &[u8], opacity: f64) {
        let op = splat(opacity);
        let (one, zero, k255) = (splat(1.0), splat(0.0), splat(255.0));
        let alphas = ld_u8(&ALPHAS);
        let n = dst.len().min(src.len()) / 4;
        let (dst, src) = (&mut dst[..4 * n], &src[..4 * n]);
        // Layers are mostly transparent: skip 16 pixels of alpha 0 at a time
        // without touching `dst` (as the scalar loop skips them one by one).
        for (d16, s16) in dst.chunks_mut(64).zip(src.chunks(64)) {
            if let Some(s) = s16.first_chunk::<64>() {
                let (a, b) = s.split_at(32);
                let (a, b) = (a.as_chunks::<16>().0, b.as_chunks::<16>().0);
                let v = vorrq_u8(
                    vorrq_u8(ld_u8(&a[0]), ld_u8(&a[1])),
                    vorrq_u8(ld_u8(&b[0]), ld_u8(&b[1])),
                );
                if vmaxvq_u8(vandq_u8(v, alphas)) == 0 {
                    continue;
                }
            }
            let (s4, s_tail) = s16.as_chunks::<16>();
            let mut s_last = [0u8; 16];
            s_last[..s_tail.len()].copy_from_slice(s_tail);
            for_pixels(d16, |i, old| {
                let sv = ld_u8(s4.get(i).unwrap_or(&s_last));
                if vmaxvq_u8(vandq_u8(sv, alphas)) == 0 {
                    return old;
                }
                let s = widen(sv);
                let mut out = widen(old);
                for p in 0..4 {
                    let sa = vdupq_laneq_f64::<1>(s[2 * p + 1]);
                    let keep = not(eq(sa, zero));
                    // 1.0 - sa / 255.0 * opacity
                    let k = sub(one, mul(div(sa, k255), op));
                    for j in [2 * p, 2 * p + 1] {
                        out[j] = sel(keep, over(mul(s[j], op), out[j], k), out[j]);
                    }
                }
                narrow(out)
            });
        }
    }

    // --- polygon rows --------------------------------------------------------

    /// Scalar: `run += d; out = run + c` per column, in order. A block of 8
    /// columns whose deltas are all `+-0` leaves `run`'s bits unchanged
    /// (`run` is never `-0`: it starts at `+0`, and a round-to-nearest sum
    /// is `-0` only if both terms are), so it costs one add per pair of
    /// columns; other blocks run the scalar loop.
    #[target_feature(enable = "neon")]
    pub fn prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        let n = cells.len().min(deltas.len()).min(cov.len());
        let (cells, deltas, cov) = (&cells[..n], &deltas[..n], &mut cov[..n]);
        let mut run = 0.0f64;
        let (c8, c_tail) = cells.as_chunks::<8>();
        let (d8, d_tail) = deltas.as_chunks::<8>();
        let (o8, o_tail) = cov.as_chunks_mut::<8>();
        for ((c, d), o) in c8.iter().zip(d8).zip(o8.iter_mut()) {
            let (cp, dp) = (c.as_chunks::<2>().0, d.as_chunks::<2>().0);
            let zero = |k: usize| vceqzq_f64(ld(&dp[k]));
            let all_zero = and(and(zero(0), zero(1)), and(zero(2), zero(3)));
            if vminvq_u32(vreinterpretq_u32_u64(all_zero)) != 0 {
                let runs = splat(run);
                for (k, out) in o.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    st(out, add(runs, ld(&cp[k])));
                }
            } else {
                for ((c, d), out) in c.iter().zip(d).zip(o.iter_mut()) {
                    run += d;
                    *out = run + c;
                }
            }
        }
        for ((c, d), out) in c_tail.iter().zip(d_tail).zip(o_tail.iter_mut()) {
            run += d;
            *out = run + c;
        }
        run
    }

    #[target_feature(enable = "neon")]
    pub fn edge_cells(cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
        let (xa, xb) = (splat(xa), splat(xb));
        let (half, dydx, zero) = (splat(0.5), splat(dydx), splat(0.0));
        let one = vdupq_n_s64(1);
        for (k, chunk) in cells.chunks_mut(2).enumerate() {
            // `c as f64` and `(c + 1) as f64` per lane: the same conversion
            // (scvtf rounds to nearest, as `as` does).
            let c = c0.wrapping_add(2 * k as i64);
            let ci = ld_i64(&[c, c.wrapping_add(1)]);
            let cf = vcvtq_f64_s64(ci);
            let c1f = vcvtq_f64_s64(vaddq_s64(ci, one));
            let p = sel(gt(xa, cf), xa, cf); // if xa > cf { xa } else { cf }
            let q = sel(lt(xb, c1f), xb, c1f); // if xb < c1f { xb } else { c1f }
            let left = sel(gt(cf, xa), sub(cf, xa), zero); // if cf > xa { cf - xa } else { 0 }
            // dydx * ((q - p) * (c1f - (p + q) * 0.5) + left)
            let mid = sub(c1f, mul(add(p, q), half));
            let area = add(mul(sub(q, p), mid), left);
            store_f64(chunk, add(load_f64(chunk), mul(dydx, area)));
        }
    }

    // --- circles -------------------------------------------------------------

    /// `s(u, r) = sqrt((r - u) * (r + u))` where positive, else 0.
    #[inline]
    #[target_feature(enable = "neon")]
    fn s_vec(u: F, r: F) -> F {
        let v = mul(sub(r, u), add(r, u));
        maskz(gt(v, splat(0.0)), vsqrtq_f64(v))
    }

    /// [`atan2`] on arrays (for tests).
    #[target_feature(enable = "neon")]
    pub fn atan2_lanes(y: [f64; 2], x: [f64; 2]) -> [f64; 2] {
        to_array(atan2(ld(&y), ld(&x)))
    }

    /// `crate::atan2::atan2(y, x)` per lane, bit for bit: every lane runs
    /// the scalar operations of its own branch. The branches' operands are
    /// selected per lane before the one division (`x0..x3` are each one
    /// quotient of operands computed as the scalar code computes them), the
    /// polynomial is shared, and the results are selected with masks; the
    /// comparisons are ordered (false for NaN), as Rust's `<`, `>=`, `==`
    /// on `f64`, so NaN lanes take the scalar's branches too.
    #[inline]
    #[target_feature(enable = "neon")]
    fn atan2(y: F, x: F) -> F {
        use crate::atan2::{AT, ATANHI, ATANLO, HUGE, PI, PI_LO, TINY};
        let c = splat;
        let zero = c(0.0);
        let half_pi = c(ATANHI[3] + ATANLO[3]);
        // atan_pos(|y| / |x|)
        let q = div(vabsq_f64(y), vabsq_f64(x));
        let below = |k: f64| lt(q, c(k));
        let m_huge = ge(q, c(HUGE));
        let m_low = below(0.4375);
        let m_tiny = and(m_low, below(TINY));
        let m_a = and(not(m_low), below(1.1875));
        let m0 = and(m_a, below(0.6875));
        let m1 = and(m_a, not(m0));
        let m2 = and(and(not(m_low), not(m_a)), below(2.4375));
        // the rest (also NaN): branch 3, -1 / q
        let mut num = c(-1.0);
        let mut den = q;
        num = sel(m2, sub(q, c(1.5)), num);
        den = sel(m2, add(c(1.0), mul(c(1.5), q)), den);
        num = sel(m1, sub(q, c(1.0)), num);
        den = sel(m1, add(q, c(1.0)), den);
        num = sel(m0, sub(mul(c(2.0), q), c(1.0)), num);
        den = sel(m0, add(c(2.0), q), den);
        let xr = sel(m_low, q, div(num, den));
        let (mut hi, mut lo) = (c(ATANHI[3]), c(ATANLO[3]));
        for (m, i) in [(m2, 2), (m1, 1), (m0, 0)] {
            hi = sel(m, c(ATANHI[i]), hi);
            lo = sel(m, c(ATANLO[i]), lo);
        }
        let z = mul(xr, xr);
        let w = mul(z, z);
        let horner = |coef: &[usize]| {
            let mut acc = c(AT[*coef.last().unwrap_or(&0)]);
            for &k in coef.iter().rev().skip(1) {
                acc = add(c(AT[k]), mul(w, acc));
            }
            acc
        };
        let s1 = mul(z, horner(&[0, 2, 4, 6, 8, 10]));
        let s2 = mul(w, horner(&[1, 3, 5, 7, 9]));
        let s12 = add(s1, s2);
        let r_low = sub(xr, mul(xr, s12));
        let r_hi = sub(hi, sub(sub(mul(xr, s12), lo), xr));
        let mut zv = sel(m_low, r_low, r_hi);
        zv = sel(m_tiny, q, zv);
        zv = sel(m_huge, half_pi, zv);
        // quadrant
        let y_neg = lt(y, zero);
        let y_pos = gt(y, zero);
        let t = sub(c(PI), sub(zv, c(PI_LO)));
        let mut out = sel(gt(x, zero), zv, t);
        out = sel(y_neg, neg(out), out);
        // x == 0: +-pi/2 by the sign of y, 0 for y == 0 (and NaN y)
        let on_axis = sel(y_neg, neg(half_pi), maskz(y_pos, half_pi));
        sel(eq(x, zero), on_axis, out)
    }

    /// `circle::integral_s(a, b, r)` on the lanes of `m` (0 elsewhere),
    /// given `sa = s(a, r)` and `sb = s(b, r)`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn integral_s((a, sa): (F, F), (b, sb): (F, F), rr: F, m: M) -> F {
        let zero = splat(0.0);
        // if b <= a { return 0 }
        let m = and(m, not(le(b, a)));
        if !any(m) {
            return zero;
        }
        let den = add(sa, sb);
        // if den == 0 { return 0 }
        let m = and(m, not(eq(den, zero)));
        if !any(m) {
            return zero;
        }
        let bma = sub(b, a);
        let apb = add(a, b);
        // (b - a) * (sb - a * (a + b) / den)
        let t1 = mul(bma, sub(sb, div(mul(a, apb), den)));
        // b * sa + a * sb
        let d = add(mul(b, sa), mul(a, sb));
        let tm = and(m, not(eq(d, zero)));
        let theta = if any(tm) {
            // atan2(r * r * (b - a) * (b + a) / d, sa * sb + a * b)
            let y = div(mul(mul(rr, bma), apb), d);
            let x = add(mul(sa, sb), mul(a, b));
            maskz(tm, atan2(y, x))
        } else {
            zero
        };
        // 0.5 * (t1 + r * r * theta)
        maskz(m, mul(splat(0.5), add(t1, mul(rr, theta))))
    }

    /// `circle::cell_area(x0, x0 + 1, y0, y0 + 1, r)` per lane, on the lanes
    /// of `lanes` (0 elsewhere): the AVX-512 kernel's 7 clamped cuts per
    /// lane (`avx512::imp::cell_area` explains why the sum is the scalar
    /// one), with every `max` / `min` written as the scalar comparison.
    #[inline]
    #[target_feature(enable = "neon")]
    fn cell_area(x0: F, y0: F, r: f64, lanes: M) -> F {
        let zero = splat(0.0);
        let one = splat(1.0);
        let (rv, nr) = (splat(r), splat(-r));
        let x1 = add(x0, one);
        let y1 = add(y0, one);
        let lo = sel(gt(nr, x0), nr, x0);
        let hi = sel(lt(rv, x1), rv, x1);
        // if lo >= hi || y0 >= r || y1 <= -r { return 0 }
        let valid = and(
            and(lanes, not(ge(lo, hi))),
            and(not(ge(y0, rv)), not(le(y1, nr))),
        );
        if !any(valid) {
            return zero;
        }
        let (c0, c1) = (s_vec(y0, rv), s_vec(y1, rv));
        let near = sel(lt(c1, c0), c1, c0);
        let far = sel(gt(c0, c1), c0, c1);
        let cands = [neg(far), neg(near), zero, near, far];
        let rr = splat(r * r);
        let half = splat(0.5);
        let mut total = zero;
        let mut a = lo;
        // s(a, r), when the previous window computed it as its s(b, r)
        let mut s_a: Option<F> = None;
        // The window ends: the candidates clamped to [lo, hi], then hi.
        let ends = cands
            .map(|k| {
                let k = sel(gt(k, lo), k, lo);
                sel(lt(k, hi), k, hi)
            })
            .into_iter()
            .chain([hi]);
        for b in ends {
            let wide = and(valid, gt(b, a));
            if !any(wide) {
                (a, s_a) = (b, None);
                continue;
            }
            let mut s_b = None;
            let sm = s_vec(mul(add(a, b), half), rv);
            let nsm = neg(sm);
            let top_lim = sel(lt(sm, y1), sm, y1);
            let bot_lim = sel(gt(nsm, y0), nsm, y0);
            // if top_lim <= bot_lim { continue }
            let act = and(wide, not(le(top_lim, bot_lim)));
            if any(act) {
                let wd = sub(b, a);
                let need = and(act, or(ge(y1, sm), le(y0, nsm)));
                let integral = if any(need) {
                    let sa = s_a.unwrap_or_else(|| s_vec(a, rv));
                    let sb = s_vec(b, rv);
                    s_b = Some(sb);
                    integral_s((a, sa), (b, sb), rr, need)
                } else {
                    zero
                };
                // top = if y1 < sm { y1 * wd } else { integral }
                let top = sel(lt(y1, sm), mul(y1, wd), integral);
                // bottom = if y0 > -sm { y0 * wd } else { -integral }
                let bottom = sel(gt(y0, nsm), mul(y0, wd), neg(integral));
                total = sel(act, add(total, sub(top, bottom)), total);
            }
            (a, s_a) = (b, s_b);
        }
        // total.clamp(0.0, 1.0)
        let total = sel(lt(total, zero), zero, total);
        let total = sel(gt(total, one), one, total);
        maskz(valid, total)
    }

    /// Up to 2 integers from the front of `s`, as floats (`as f64`: scvtf
    /// rounds to nearest, as `as` does).
    #[inline]
    #[target_feature(enable = "neon")]
    fn load_i64_as_f64(s: &[i64]) -> F {
        let mut a = [0i64; 2];
        let n = s.len().min(2);
        a[..n].copy_from_slice(&s[..n]);
        vcvtq_f64_s64(ld_i64(&a))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn ring_cells(
        out: &mut [f64],
        xs: &[i64],
        ys: &[i64],
        flags: &[u8],
        cx: f64,
        cy: f64,
        r_out: f64,
        r_in: f64,
    ) {
        use crate::circle::{INNER_PARTIAL, OUTER_FULL};
        let n = out.len().min(xs.len()).min(ys.len()).min(flags.len());
        let (cxv, cyv) = (splat(cx), splat(cy));
        let mut i = 0;
        while i < n {
            let m = (n - i).min(2);
            let lanes = mask([true, m == 2]);
            let u0 = sub(load_i64_as_f64(&xs[i..i + m]), cxv); // x as f64 - cx
            let y0 = sub(load_i64_as_f64(&ys[i..i + m]), cyv); // y as f64 - cy
            let f = |l: usize, bit: u8| l < m && flags[i + l] & bit != 0;
            let full = mask([f(0, OUTER_FULL), f(1, OUTER_FULL)]);
            let inner = mask([f(0, INNER_PARTIAL), f(1, INNER_PARTIAL)]);
            let outer = cell_area(u0, y0, r_out, and(lanes, not(full)));
            let mut cov = sel(full, splat(1.0), outer);
            if any(inner) {
                let ic = cell_area(u0, y0, r_in, inner);
                cov = sel(inner, sub(cov, ic), cov);
            }
            store_f64(&mut out[i..i + m], cov);
            i += m;
        }
    }
}
