//! AVX2 kernels (`rust-avx2`): the scalar kernels, four float64 lanes at a
//! time, giving the same bits and bytes. For x86-64 CPUs without AVX-512
//! (most consumer CPUs before Zen 4), which would otherwise run the scalar
//! kernels.
//!
//! A port of the AVX-512 kernels (`avx512`; read its module comment for
//! why float64 and how each kernel keeps the scalar float order), with
//! 4-lane `__m256d` vectors instead of 8-lane ones: every kernel performs,
//! per lane, the scalar kernel's float64 operations in the scalar kernel's
//! order (`vmulpd`, `vaddpd`, `vsubpd`, `vdivpd` and `vsqrtpd` round like
//! their scalar forms). Only AVX2 (and what it implies: AVX, SSE4.2 and
//! below) is enabled, not FMA, and no `a * b + c` is fused (Rust does not
//! contract the intrinsics). AVX2 has no mask registers: comparisons give
//! all-ones/all-zeros lane masks, `if m { a } else { b }` is
//! `_mm256_blendv_pd`, a zeroing mask is an AND, and the lanes past a
//! slice's end are handled by copying through a 4-element array (no masked
//! loads or stores).
//!
//! Kernels:
//!
//! * `blend_span`, `blend_coverage`, `blend_cells`, `composite_span`: one
//!   RGBA8 pixel per vector (its four channels in the four lanes), four
//!   pixels per step (16 bytes widened, narrowed back with saturating
//!   packs); a pixel's coverage, alpha and `1 - alpha` (one value per pixel,
//!   so not worth lanes) are computed with the scalar operations;
//! * `prefix_row`: the running sum stays sequential; a block of 4 columns
//!   without nonzero deltas costs one vector add (a `+-0` delta leaves the
//!   running sum's bits unchanged), other blocks run the scalar loop;
//! * `edge_cells`: the per-column areas of a polygon edge, 4 columns per step;
//! * `ring_cells`: exact disc/ring coverage of 4 pixels per step, with the
//!   7 clamped cut candidates and prawn's `atan2` on 4 lanes, exactly as
//!   the AVX-512 kernel does on 8.
//!
//! Safety: an [`Avx2`] value exists only after runtime detection of AVX2
//! (and the features it implies, `is_x86_feature_detected!`), so calling
//! the `#[target_feature]` functions through it is sound. The only other
//! `unsafe` is unaligned vector loads and stores of whole, in-bounds
//! 16- and 32-byte blocks, in the helpers at the top of `imp`.

use super::Kernels;
#[cfg(target_arch = "x86_64")]
use super::Paint;
use std::sync::OnceLock;

/// The AVX2 kernels. Construct with [`Avx2::new`] (None if the CPU lacks
/// the features, or `PRAWN_RS_DISABLE` lists `avx2`).
#[derive(Debug, Clone, Copy)]
pub struct Avx2 {
    _detected: (),
}

impl Avx2 {
    /// The kernels, if this CPU can run them and `PRAWN_RS_DISABLE` does
    /// not list `avx2`. Decided once per process, on the first call (as
    /// `avx512::Avx512::new`, for the same reasons).
    pub fn new() -> Option<Avx2> {
        static KERNELS: OnceLock<Option<Avx2>> = OnceLock::new();
        *KERNELS.get_or_init(|| {
            if super::disabled_by_env("avx2") {
                None
            } else {
                Avx2::detect()
            }
        })
    }

    /// `crate::atan2::atan2` on 4 lanes, as the circle kernels evaluate it
    /// (exposed for the bit-for-bit tests in `tests/simd.rs`).
    pub fn atan2_4(&self, y: [f64; 4], x: [f64; 4]) -> [f64; 4] {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `self` exists only after AVX2 detection.
            unsafe { imp::atan2_lanes(y, x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (y, x);
            unreachable!("an Avx2 value cannot exist off x86-64")
        }
    }

    /// The kernels, if this CPU has AVX2 (ignoring `PRAWN_RS_DISABLE`).
    /// Always None off x86-64.
    ///
    /// `#[target_feature(enable = "avx2")]` also enables what Rust implies
    /// by it (AVX, and the SSE levels up to 4.2), and the compiler may use
    /// any of them, so those are checked too (a hypervisor can mask CPUID
    /// bits one by one). FMA is deliberately not enabled.
    pub fn detect() -> Option<Avx2> {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx2")
                && has!("avx")
                && has!("sse4.2")
                && has!("sse4.1")
                && has!("ssse3")
                && has!("sse3")
            {
                return Some(Avx2 { _detected: () });
            }
        }
        None
    }
}

// Off x86-64 an `Avx2` can never be constructed; the scalar defaults keep
// the crate compiling.
#[cfg(not(target_arch = "x86_64"))]
impl Kernels for Avx2 {}

// Every method below: SAFETY: `self` is an `Avx2`, which `Avx2::detect`
// creates only when the CPU supports every feature `imp` is compiled for.
#[cfg(target_arch = "x86_64")]
impl Kernels for Avx2 {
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

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::Paint;
    use crate::kernels::scalar::{COVERAGE_EPS, snap};
    use std::arch::x86_64::*;

    // --- memory: the only unsafe besides the entry points ---------------------

    /// Up to 4 floats from the front of `s`; lanes past its end are 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_f64(s: &[f64]) -> __m256d {
        if s.len() >= 4 {
            // SAFETY: reads s[0..4], inside `s`.
            return unsafe { _mm256_loadu_pd(s.as_ptr()) };
        }
        let mut a = [0.0f64; 4];
        a[..s.len()].copy_from_slice(s);
        // SAFETY: reads the 4-element array `a`.
        unsafe { _mm256_loadu_pd(a.as_ptr()) }
    }

    /// Store lanes `0..min(4, s.len())` of `v` into `s`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_f64(s: &mut [f64], v: __m256d) {
        if s.len() >= 4 {
            // SAFETY: writes s[0..4], inside `s`.
            return unsafe { _mm256_storeu_pd(s.as_mut_ptr(), v) };
        }
        let a = to_array(v);
        let n = s.len();
        s.copy_from_slice(&a[..n]);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_array(v: __m256d) -> [f64; 4] {
        let mut a = [0.0f64; 4];
        // SAFETY: writes the 4-element array `a`.
        unsafe { _mm256_storeu_pd(a.as_mut_ptr(), v) };
        a
    }

    #[inline]
    fn le32(s: &[u8]) -> i32 {
        i32::from_le_bytes([s[0], s[1], s[2], s[3]])
    }

    #[inline]
    fn le64(s: &[u8]) -> i64 {
        i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    }

    /// The whole pixels among the first 16 bytes of `s` (up to 4); the
    /// other bytes are 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_px(s: &[u8]) -> __m128i {
        match s.len() {
            // SAFETY: reads s[0..16], inside `s`.
            16.. => unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) },
            12.. => _mm_insert_epi32::<2>(_mm_cvtsi64_si128(le64(s)), le32(&s[8..])),
            8.. => _mm_cvtsi64_si128(le64(s)),
            4.. => _mm_cvtsi32_si128(le32(s)),
            _ => _mm_setzero_si128(),
        }
    }

    /// Store `v` into the whole pixels among the first 16 bytes of `s`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_px(s: &mut [u8], v: __m128i) {
        let lo = _mm_cvtsi128_si64(v).to_le_bytes();
        match s.len() {
            // SAFETY: writes s[0..16], inside `s`.
            16.. => unsafe { _mm_storeu_si128(s.as_mut_ptr() as *mut __m128i, v) },
            12.. => {
                s[..8].copy_from_slice(&lo);
                s[8..12].copy_from_slice(&_mm_extract_epi32::<2>(v).to_le_bytes());
            }
            8.. => s[..8].copy_from_slice(&lo),
            4.. => s[..4].copy_from_slice(&lo[..4]),
            _ => {}
        }
    }

    // --- pixels --------------------------------------------------------------

    /// 16 bytes (4 RGBA pixels) to four vectors, one pixel each.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widen(b: __m128i) -> [__m256d; 4] {
        let px = |v: __m128i| _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(v));
        [
            px(b),
            px(_mm_srli_si128::<4>(b)),
            px(_mm_srli_si128::<8>(b)),
            px(_mm_srli_si128::<12>(b)),
        ]
    }

    /// Four pixel vectors back to 16 bytes, each lane exactly as Rust's
    /// `v as u8` (truncate, saturate to 0..=255, NaN to 0): `vmaxpd`
    /// returns its second operand (0) when the first is NaN; after the
    /// clamp, the saturating packs are exact.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn narrow(v: [__m256d; 4]) -> __m128i {
        let (zero, top) = (_mm256_setzero_pd(), _mm256_set1_pd(255.0));
        let i = v.map(|p| _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(p, zero), top)));
        _mm_packus_epi16(_mm_packs_epi32(i[0], i[1]), _mm_packs_epi32(i[2], i[3]))
    }

    /// `(c + d * k) + 0.5`, the rounding rule before truncation.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn over(c: __m256d, d: __m256d, k: __m256d) -> __m256d {
        _mm256_add_pd(_mm256_add_pd(c, _mm256_mul_pd(d, k)), _mm256_set1_pd(0.5))
    }

    /// Straight color as float lanes `[r, g, b, 255]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn color(rgba: [u8; 4]) -> __m256d {
        let [r, g, b, _] = rgba.map(|v| v as f64);
        _mm256_setr_pd(r, g, b, 255.0)
    }

    /// Scalar: per channel `(S * alpha + D * (1 - alpha) + 0.5) as u8`, with
    /// `S * alpha` computed once per channel.
    #[target_feature(enable = "avx2")]
    pub fn blend_span(px: &mut [u8], paint: &Paint, alpha: f64) {
        let c = _mm256_mul_pd(color(paint.rgba), _mm256_set1_pd(alpha));
        let k = _mm256_set1_pd(1.0 - alpha);
        for chunk in px.chunks_mut(16) {
            let d = widen(load_px(chunk));
            store_px(chunk, narrow(d.map(|d| over(c, d, k))));
        }
    }

    /// One pixel `d` of `blend_coverage` at raw coverage `cov`: unchanged
    /// at or below EPS, else blended at `unit_alpha * snap(cov)` (the
    /// scalar operations; `fill_solid` for an opaque paint at coverage 1
    /// is reproduced exactly: `S * 1 + D * 0 + 0.5` truncates to `S`). An
    /// unchanged pixel's lanes are exact integers, which `narrow` returns
    /// as the same bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend_cov1(cov: f64, d: __m256d, s: __m256d, unit_alpha: f64) -> __m256d {
        if cov > COVERAGE_EPS {
            let alpha = unit_alpha * snap(cov);
            let c = _mm256_mul_pd(s, _mm256_set1_pd(alpha));
            over(c, d, _mm256_set1_pd(1.0 - alpha))
        } else {
            d
        }
    }

    /// Scalar: runs of equal coverage blend as spans; the result is per
    /// pixel, so pixel by pixel gives the same bytes.
    #[target_feature(enable = "avx2")]
    pub fn blend_coverage(px: &mut [u8], cov: &[f64], paint: &Paint) {
        let s = color(paint.rgba);
        let ua = paint.unit_alpha;
        for (chunk, c) in px.chunks_mut(16).zip(cov.chunks(4)) {
            let mut d = widen(load_px(chunk));
            // Lanes past the end of `cov` (or of `chunk`) are not stored.
            for (v, &c) in d.iter_mut().zip(c) {
                *v = blend_cov1(c, *v, s, ua);
            }
            store_px(chunk, narrow(d));
        }
    }

    /// Scattered pixels, 4 per step: the painted ones gathered into one
    /// vector of bytes, the `blend_coverage` arithmetic, written back.
    #[target_feature(enable = "avx2")]
    pub fn blend_cells(px: &mut [u8], offsets: &[usize], cov: &[f64], paint: &Paint) {
        let n = offsets.len().min(cov.len());
        let limit = px.len().checked_sub(4);
        // Checked up front, so a bad offset panics before anything is written.
        assert!(
            offsets[..n].iter().all(|&o| limit.is_some_and(|l| o <= l)),
            "blend_cells: pixel offset out of range"
        );
        let s = color(paint.rgba);
        let ua = paint.unit_alpha;
        for (o, c) in offsets[..n].chunks(4).zip(cov[..n].chunks(4)) {
            let mut g = [0i32; 4];
            let mut any = false;
            for ((g, &o), &c) in g.iter_mut().zip(o).zip(c) {
                if c > COVERAGE_EPS {
                    *g = le32(&px[o..o + 4]);
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let mut d = widen(_mm_setr_epi32(g[0], g[1], g[2], g[3]));
            for (v, &c) in d.iter_mut().zip(c) {
                *v = blend_cov1(c, *v, s, ua);
            }
            let mut out = [0u8; 16];
            store_px(&mut out, narrow(d));
            for (l, (&o, &c)) in o.iter().zip(c).enumerate() {
                if c > COVERAGE_EPS {
                    px[o..o + 4].copy_from_slice(&out[4 * l..4 * l + 4]);
                }
            }
        }
    }

    /// Scalar: `1 - sa / 255 * opacity` per pixel, then per channel
    /// `(S * opacity + D * k + 0.5) as u8`; pixels with alpha 0 untouched.
    #[target_feature(enable = "avx2")]
    pub fn composite_span(dst: &mut [u8], src: &[u8], opacity: f64) {
        let op = _mm256_set1_pd(opacity);
        let (one, k255) = (_mm256_set1_pd(1.0), _mm256_set1_pd(255.0));
        let alphas = _mm256_set1_epi32(0xff00_0000u32 as i32);
        // Layers are mostly transparent: skip 16, then 4, pixels of alpha 0
        // without touching `dst` (as the scalar loop skips them one by one).
        for (d16, s16) in dst.chunks_mut(64).zip(src.chunks(64)) {
            if s16.len() == 64 {
                // SAFETY: reads s16[0..32] and s16[32..64], inside `s16`.
                let (a, b) = unsafe {
                    let p = s16.as_ptr() as *const __m256i;
                    (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
                };
                if _mm256_testz_si256(_mm256_or_si256(a, b), alphas) != 0 {
                    continue;
                }
            }
            for (d, s) in d16.chunks_mut(16).zip(s16.chunks(16)) {
                // Pixels past the end of a shorter `src` read as alpha 0: untouched.
                let sv = load_px(s);
                if _mm_testz_si128(sv, _mm256_castsi256_si128(alphas)) != 0 {
                    continue;
                }
                let sp = widen(sv);
                let mut dp = widen(load_px(d));
                for (dv, &sv) in dp.iter_mut().zip(&sp) {
                    let sa = _mm256_permute4x64_pd::<0xff>(sv);
                    // alpha 0: keep the pixel (its lanes are exact integers)
                    let keep = _mm256_cmp_pd::<_CMP_NEQ_UQ>(sa, _mm256_setzero_pd());
                    // 1.0 - sa / 255.0 * opacity
                    let k = _mm256_sub_pd(one, _mm256_mul_pd(_mm256_div_pd(sa, k255), op));
                    let v = over(_mm256_mul_pd(sv, op), *dv, k);
                    *dv = _mm256_blendv_pd(*dv, v, keep);
                }
                store_px(d, narrow(dp));
            }
        }
    }

    // --- polygon rows --------------------------------------------------------

    /// Scalar: `run += d; out = run + c` per column. A delta that is `+-0`
    /// leaves `run`'s bits unchanged (`run` is never `-0`: it starts at `+0`,
    /// and a round-to-nearest sum is `-0` only if both terms are), so a
    /// block whose deltas are all `+-0` is one vector add of `run`; other
    /// blocks (and the tail) run the scalar loop.
    #[target_feature(enable = "avx2")]
    pub fn prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        let n = cells.len().min(deltas.len()).min(cov.len());
        let zero = _mm256_setzero_pd();
        let mut run = 0.0f64;
        let (cells, deltas, cov) = (&cells[..n], &deltas[..n], &mut cov[..n]);
        let (cb, ct) = cells.as_chunks::<4>();
        let (db, dt) = deltas.as_chunks::<4>();
        let (ob, ot) = cov.as_chunks_mut::<4>();
        for ((c, d), o) in cb.iter().zip(db).zip(ob.iter_mut()) {
            let dv = load_f64(d);
            if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_UQ>(dv, zero)) == 0 {
                store_f64(o, _mm256_add_pd(_mm256_set1_pd(run), load_f64(c)));
            } else {
                for ((c, d), o) in c.iter().zip(d).zip(o.iter_mut()) {
                    run += d;
                    *o = run + c;
                }
            }
        }
        for ((c, d), o) in ct.iter().zip(dt).zip(ot.iter_mut()) {
            run += d;
            *o = run + c;
        }
        run
    }

    /// Lanes `[base, base + 1, base + 2, base + 3]` as floats (exact: |base| < 2^53).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn columns(base: i64) -> __m256d {
        let iota = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
        _mm256_add_pd(_mm256_set1_pd(base as f64), iota)
    }

    #[target_feature(enable = "avx2")]
    pub fn edge_cells(cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
        let (xa, xb) = (_mm256_set1_pd(xa), _mm256_set1_pd(xb));
        let (one, half, dydx) = (
            _mm256_set1_pd(1.0),
            _mm256_set1_pd(0.5),
            _mm256_set1_pd(dydx),
        );
        for (k, chunk) in cells.chunks_mut(4).enumerate() {
            let cf = columns(c0 + 4 * k as i64);
            let c1f = _mm256_add_pd(cf, one);
            // vmaxpd/vminpd return the first operand only if it compares
            // greater/less: exactly the scalar selections.
            let p = _mm256_max_pd(xa, cf); // if xa > cf { xa } else { cf }
            let q = _mm256_min_pd(xb, c1f); // if xb < c1f { xb } else { c1f }
            let right = _mm256_cmp_pd::<_CMP_GT_OQ>(cf, xa);
            let left = _mm256_and_pd(right, _mm256_sub_pd(cf, xa)); // if cf > xa { cf - xa } else { 0 }
            // dydx * ((q - p) * (c1f - (p + q) * 0.5) + left)
            let mid = _mm256_sub_pd(c1f, _mm256_mul_pd(_mm256_add_pd(p, q), half));
            let area = _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(q, p), mid), left);
            let v = _mm256_add_pd(load_f64(chunk), _mm256_mul_pd(dydx, area));
            store_f64(chunk, v);
        }
    }

    // --- circles -------------------------------------------------------------

    // Lane masks: all-ones (true) or all-zeros (false) per lane, as the
    // comparisons give them.

    #[inline]
    #[target_feature(enable = "avx2")]
    fn any(m: __m256d) -> bool {
        _mm256_movemask_pd(m) != 0
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn and(a: __m256d, b: __m256d) -> __m256d {
        _mm256_and_pd(a, b)
    }

    /// `a & !b`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn and_not(a: __m256d, b: __m256d) -> __m256d {
        _mm256_andnot_pd(b, a)
    }

    /// `if m { v } else { src }` per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn select(m: __m256d, v: __m256d, src: __m256d) -> __m256d {
        _mm256_blendv_pd(src, v, m)
    }

    /// `if m { v } else { +0 }` per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn keep(m: __m256d, v: __m256d) -> __m256d {
        _mm256_and_pd(m, v)
    }

    /// `s(u, r) = sqrt((r - u) * (r + u))` where positive, else 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn s_vec(u: __m256d, r: __m256d) -> __m256d {
        let v = _mm256_mul_pd(_mm256_sub_pd(r, u), _mm256_add_pd(r, u));
        let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(v, _mm256_setzero_pd());
        keep(pos, _mm256_sqrt_pd(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn neg(v: __m256d) -> __m256d {
        _mm256_xor_pd(v, _mm256_set1_pd(-0.0))
    }

    /// [`atan2`] on arrays (for tests).
    #[target_feature(enable = "avx2")]
    pub fn atan2_lanes(y: [f64; 4], x: [f64; 4]) -> [f64; 4] {
        to_array(atan2(load_f64(&y), load_f64(&x)))
    }

    /// `crate::atan2::atan2(y, x)` per lane, bit for bit: every lane runs
    /// the scalar operations of its own branch. All branches are evaluated
    /// for all lanes and the lane's one is selected with masks; the
    /// comparisons are ordered (false for NaN), as Rust's `<`, `>=`, `==`
    /// on `f64`, so NaN lanes take the scalar's branches too.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn atan2(y: __m256d, x: __m256d) -> __m256d {
        use crate::atan2::{AT, ATANHI, ATANLO, HUGE, PI, PI_LO, TINY};
        let c = _mm256_set1_pd;
        let zero = _mm256_setzero_pd();
        let half_pi = c(ATANHI[3] + ATANLO[3]);
        let abs = |v: __m256d| _mm256_andnot_pd(c(-0.0), v);
        // atan_pos(|y| / |x|)
        let q = _mm256_div_pd(abs(y), abs(x));
        let lt = |v: __m256d, k: f64| _mm256_cmp_pd::<_CMP_LT_OQ>(v, c(k));
        let m_huge = _mm256_cmp_pd::<_CMP_GE_OQ>(q, c(HUGE));
        let m_low = lt(q, 0.4375);
        let m_tiny = and(m_low, lt(q, TINY));
        let m_a = and_not(lt(q, 1.1875), m_low);
        let m0 = and(m_a, lt(q, 0.6875));
        let m1 = and_not(m_a, m0);
        let m2 = and_not(and_not(lt(q, 2.4375), m_low), m_a);
        // the rest (also NaN): branch 3
        let x0 = _mm256_div_pd(
            _mm256_sub_pd(_mm256_mul_pd(c(2.0), q), c(1.0)),
            _mm256_add_pd(c(2.0), q),
        );
        let x1 = _mm256_div_pd(_mm256_sub_pd(q, c(1.0)), _mm256_add_pd(q, c(1.0)));
        let x2 = _mm256_div_pd(
            _mm256_sub_pd(q, c(1.5)),
            _mm256_add_pd(c(1.0), _mm256_mul_pd(c(1.5), q)),
        );
        let x3 = _mm256_div_pd(c(-1.0), q);
        let mut xr = x3;
        xr = select(m2, x2, xr);
        xr = select(m1, x1, xr);
        xr = select(m0, x0, xr);
        xr = select(m_low, q, xr);
        let (mut hi, mut lo) = (c(ATANHI[3]), c(ATANLO[3]));
        for (m, i) in [(m2, 2), (m1, 1), (m0, 0)] {
            hi = select(m, c(ATANHI[i]), hi);
            lo = select(m, c(ATANLO[i]), lo);
        }
        let z = _mm256_mul_pd(xr, xr);
        let w = _mm256_mul_pd(z, z);
        let horner = |coef: &[usize]| {
            let mut acc = c(AT[*coef.last().unwrap_or(&0)]);
            for &k in coef.iter().rev().skip(1) {
                acc = _mm256_add_pd(c(AT[k]), _mm256_mul_pd(w, acc));
            }
            acc
        };
        let s1 = _mm256_mul_pd(z, horner(&[0, 2, 4, 6, 8, 10]));
        let s2 = _mm256_mul_pd(w, horner(&[1, 3, 5, 7, 9]));
        let s12 = _mm256_add_pd(s1, s2);
        let r_low = _mm256_sub_pd(xr, _mm256_mul_pd(xr, s12));
        let r_hi = _mm256_sub_pd(
            hi,
            _mm256_sub_pd(_mm256_sub_pd(_mm256_mul_pd(xr, s12), lo), xr),
        );
        let mut zv = select(m_low, r_low, r_hi);
        zv = select(m_tiny, q, zv);
        zv = select(m_huge, half_pi, zv);
        // quadrant
        let y_neg = _mm256_cmp_pd::<_CMP_LT_OQ>(y, zero);
        let y_pos = _mm256_cmp_pd::<_CMP_GT_OQ>(y, zero);
        let x_pos = _mm256_cmp_pd::<_CMP_GT_OQ>(x, zero);
        let x_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(x, zero);
        let t = _mm256_sub_pd(c(PI), _mm256_sub_pd(zv, c(PI_LO)));
        let mut out = select(x_pos, zv, t);
        out = select(y_neg, neg(out), out);
        // x == 0: +-pi/2 by the sign of y, 0 for y == 0 (and NaN y)
        let on_axis = keep(y_pos, half_pi);
        let on_axis = select(y_neg, neg(half_pi), on_axis);
        select(x_zero, on_axis, out)
    }

    /// `circle::integral_s(a, b, r)` on the lanes of `m` (0 elsewhere),
    /// given `sa = s(a, r)` and `sb = s(b, r)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn integral_s(
        (a, sa): (__m256d, __m256d),
        (b, sb): (__m256d, __m256d),
        rr: __m256d,
        m: __m256d,
    ) -> __m256d {
        let zero = _mm256_setzero_pd();
        // if b <= a { return 0 }
        let m = and(m, _mm256_cmp_pd::<_CMP_NLE_UQ>(b, a));
        if !any(m) {
            return zero;
        }
        let den = _mm256_add_pd(sa, sb);
        // if den == 0 { return 0 }
        let m = and(m, _mm256_cmp_pd::<_CMP_NEQ_UQ>(den, zero));
        if !any(m) {
            return zero;
        }
        let bma = _mm256_sub_pd(b, a);
        let apb = _mm256_add_pd(a, b);
        // (b - a) * (sb - a * (a + b) / den)
        let t1 = _mm256_mul_pd(
            bma,
            _mm256_sub_pd(sb, _mm256_div_pd(_mm256_mul_pd(a, apb), den)),
        );
        // b * sa + a * sb
        let d = _mm256_add_pd(_mm256_mul_pd(b, sa), _mm256_mul_pd(a, sb));
        let tm = and(m, _mm256_cmp_pd::<_CMP_NEQ_UQ>(d, zero));
        let theta = if !any(tm) {
            zero
        } else {
            // atan2(r * r * (b - a) * (b + a) / d, sa * sb + a * b): prawn's
            // atan2, all 4 lanes at once with the scalar operations.
            let y = _mm256_div_pd(_mm256_mul_pd(_mm256_mul_pd(rr, bma), apb), d);
            let x = _mm256_add_pd(_mm256_mul_pd(sa, sb), _mm256_mul_pd(a, b));
            keep(tm, atan2(y, x))
        };
        // 0.5 * (t1 + r * r * theta)
        let v = _mm256_mul_pd(
            _mm256_set1_pd(0.5),
            _mm256_add_pd(t1, _mm256_mul_pd(rr, theta)),
        );
        keep(m, v)
    }

    /// `circle::cell_area(x0, x0 + 1, y0, y0 + 1, r)` per lane, on the lanes
    /// of `lanes` (0 elsewhere). The AVX-512 kernel's algorithm (7 clamped
    /// cuts per lane; read the proof there that it sums the scalar windows
    /// in the scalar order), on 4 lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn cell_area(x0: __m256d, y0: __m256d, r: f64, lanes: __m256d) -> __m256d {
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let (rv, nr) = (_mm256_set1_pd(r), _mm256_set1_pd(-r));
        let x1 = _mm256_add_pd(x0, one);
        let y1 = _mm256_add_pd(y0, one);
        let lo = select(_mm256_cmp_pd::<_CMP_GT_OQ>(nr, x0), nr, x0);
        let hi = select(_mm256_cmp_pd::<_CMP_LT_OQ>(rv, x1), rv, x1);
        // if lo >= hi || y0 >= r || y1 <= -r { return 0 }
        let valid = and(
            and(lanes, _mm256_cmp_pd::<_CMP_NGE_UQ>(lo, hi)),
            and(
                _mm256_cmp_pd::<_CMP_NGE_UQ>(y0, rv),
                _mm256_cmp_pd::<_CMP_NLE_UQ>(y1, nr),
            ),
        );
        if !any(valid) {
            return zero;
        }
        let (c0, c1) = (s_vec(y0, rv), s_vec(y1, rv));
        let near = _mm256_min_pd(c1, c0); // if c1 < c0 { c1 } else { c0 }
        let far = _mm256_max_pd(c0, c1); // the other one
        let cands = [neg(far), neg(near), zero, near, far];
        let rr = _mm256_set1_pd(r * r);
        let half = _mm256_set1_pd(0.5);
        let mut total = zero;
        let mut a = lo;
        // s(a, r), when the previous window computed it as its s(b, r)
        let mut s_a: Option<__m256d> = None;
        // The window ends: the clamped candidates, then hi.
        let ends = cands
            .map(|k| _mm256_min_pd(_mm256_max_pd(k, lo), hi))
            .into_iter()
            .chain([hi]);
        for b in ends {
            let wide = and(valid, _mm256_cmp_pd::<_CMP_GT_OQ>(b, a));
            if !any(wide) {
                (a, s_a) = (b, None);
                continue;
            }
            let mut s_b = None;
            let sm = s_vec(_mm256_mul_pd(_mm256_add_pd(a, b), half), rv);
            let nsm = neg(sm);
            let top_lim = select(_mm256_cmp_pd::<_CMP_LT_OQ>(sm, y1), sm, y1);
            let bot_lim = select(_mm256_cmp_pd::<_CMP_GT_OQ>(nsm, y0), nsm, y0);
            // if top_lim <= bot_lim { continue }
            let act = and(wide, _mm256_cmp_pd::<_CMP_NLE_UQ>(top_lim, bot_lim));
            if any(act) {
                let wd = _mm256_sub_pd(b, a);
                let need = and(
                    act,
                    _mm256_or_pd(
                        _mm256_cmp_pd::<_CMP_GE_OQ>(y1, sm),
                        _mm256_cmp_pd::<_CMP_LE_OQ>(y0, nsm),
                    ),
                );
                let integral = if !any(need) {
                    zero
                } else {
                    let sa = s_a.unwrap_or_else(|| s_vec(a, rv));
                    let sb = s_vec(b, rv);
                    s_b = Some(sb);
                    integral_s((a, sa), (b, sb), rr, need)
                };
                // top = if y1 < sm { y1 * wd } else { integral }
                let top = select(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(y1, sm),
                    _mm256_mul_pd(y1, wd),
                    integral,
                );
                // bottom = if y0 > -sm { y0 * wd } else { -integral }
                let bottom = select(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(y0, nsm),
                    _mm256_mul_pd(y0, wd),
                    neg(integral),
                );
                let sum = _mm256_add_pd(total, _mm256_sub_pd(top, bottom));
                total = select(act, sum, total);
            }
            (a, s_a) = (b, s_b);
        }
        // total.clamp(0.0, 1.0)
        let total = select(_mm256_cmp_pd::<_CMP_LT_OQ>(total, zero), zero, total);
        let total = select(_mm256_cmp_pd::<_CMP_GT_OQ>(total, one), one, total);
        keep(valid, total)
    }

    /// Up to 4 integers from the front of `s`, as floats (`i as f64`, as the
    /// scalar code converts them; AVX2 has no int64 conversion); 0 past its end.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_i64_as_f64(s: &[i64]) -> __m256d {
        let mut a = [0.0f64; 4];
        for (d, &v) in a.iter_mut().zip(s) {
            *d = v as f64;
        }
        load_f64(&a)
    }

    /// All-ones lanes where `pick(lane)` holds, for lanes `0..4`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lane_mask(pick: impl Fn(usize) -> bool) -> __m256d {
        let m = |l: usize| -(pick(l) as i64);
        _mm256_castsi256_pd(_mm256_setr_epi64x(m(0), m(1), m(2), m(3)))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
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
        let (cxv, cyv) = (_mm256_set1_pd(cx), _mm256_set1_pd(cy));
        let mut i = 0;
        while i < n {
            let m = (n - i).min(4);
            let f = &flags[i..i + m];
            let lanes = lane_mask(|l| l < m);
            let full = lane_mask(|l| l < m && f[l] & OUTER_FULL != 0);
            let inner = lane_mask(|l| l < m && f[l] & INNER_PARTIAL != 0);
            let u0 = _mm256_sub_pd(load_i64_as_f64(&xs[i..i + m]), cxv); // x as f64 - cx
            let y0 = _mm256_sub_pd(load_i64_as_f64(&ys[i..i + m]), cyv); // y as f64 - cy
            let outer = cell_area(u0, y0, r_out, and_not(lanes, full));
            let mut cov = select(full, _mm256_set1_pd(1.0), outer);
            if any(inner) {
                let ic = cell_area(u0, y0, r_in, inner);
                cov = select(inner, _mm256_sub_pd(cov, ic), cov);
            }
            store_f64(&mut out[i..i + m], cov);
            i += m;
        }
    }
}
