//! AVX-512 kernels (`rust-avx512`): the scalar kernels, eight float64 lanes
//! at a time, giving the same bits and bytes.
//!
//! **Why float64, not 16-lane float32.** The output is defined by the
//! reference's float64 arithmetic (DESIGN.md 6): coverage as exact areas,
//! then `floor(S * alpha + D * (1 - alpha) + 0.5)`. Float32 would move
//! roundings across `.5` ties and coverage by ~1e-7, so bytes would differ
//! (within tolerance, but no longer the reference's). Every kernel here
//! performs, per lane, the scalar kernel's float64 operations in the
//! scalar kernel's order: `vmulpd`, `vaddpd`, `vsubpd`, `vdivpd` and
//! `vsqrtpd` are correctly rounded like their scalar forms, no `a * b + c`
//! is fused (Rust does not contract the intrinsics), and selections
//! (`if a > b { a } else { b }`) map to compares and blends with the same
//! NaN behaviour. `atan2` (circle coverage) is prawn's own (`crate::atan2`,
//! only `+ - * /` and comparisons), evaluated with every lane running its
//! scalar branch's operations (`imp::atan2`). `tests/simd.rs` checks every kernel bit for bit on
//! randomized and adversarial inputs, and whole renders byte for byte.
//!
//! Kernels:
//!
//! * `blend_span`, `blend_coverage`, `composite_span`: four RGBA8 pixels
//!   per step (16 bytes widened to two vectors of 8 lanes, two pixels
//!   each), masked loads and stores for the tail;
//! * `prefix_row`: the polygon row prefix sum stays sequential (the float
//!   order is part of the result), but only nonzero deltas are added (a
//!   zero delta leaves the running sum's bits unchanged), so a block of 8
//!   columns without edges costs one add;
//! * `edge_cells`: the per-column areas of a polygon edge, 8 columns per step;
//! * `ring_cells`: exact disc/ring coverage of 8 pixels of a row per step.
//!   The scalar `circle::cell_area` sorts and de-duplicates up to 7 cut
//!   points per pixel; here the cuts are `lo`, the five candidates
//!   `-c_far, -c_near, 0, c_near, c_far` (sorted once per row, they do not
//!   depend on the pixel) clamped to `[lo, hi]`, and `hi`. Clamping keeps
//!   them sorted, and a candidate outside `(lo, hi)` or a duplicate becomes
//!   a zero-width window, which adds exactly `+-0` to the running total
//!   (proved in the comment on `cell_area` below), so the sum is the scalar
//!   one, in the scalar order.
//!
//! Safety: an [`Avx512`] value exists only after runtime detection of
//! AVX-512 F, BW, VL and DQ (`is_x86_feature_detected!`), so calling the
//! `#[target_feature]` functions through it is sound. The only other
//! `unsafe` is masked vector loads and stores whose masks never select an
//! element outside the slice (masked-off lanes are not accessed: they
//! cannot fault), in the four helpers at the top of `imp`.

use super::Kernels;
#[cfg(target_arch = "x86_64")]
use super::Paint;
use std::sync::OnceLock;

/// The AVX-512 kernels. Construct with [`Avx512::new`] (None if the CPU
/// lacks the features, or `PRAWN_RS_DISABLE` lists `avx512`).
#[derive(Debug, Clone, Copy)]
pub struct Avx512 {
    _detected: (),
}

impl Avx512 {
    /// The kernels, if this CPU can run them and `PRAWN_RS_DISABLE` does
    /// not list `avx512`. Decided once per process, on the first call (the
    /// Python module makes it at import): renders run with the GIL released
    /// and must not call `getenv`, which races a concurrent `setenv` (a
    /// write to `os.environ`) in C, and the answer must not change after
    /// the registry has seen it.
    pub fn new() -> Option<Avx512> {
        static KERNELS: OnceLock<Option<Avx512>> = OnceLock::new();
        *KERNELS.get_or_init(|| {
            if super::disabled_by_env("avx512") {
                None
            } else {
                Avx512::detect()
            }
        })
    }

    /// `crate::atan2::atan2` on 8 lanes, as the circle kernels evaluate it
    /// (exposed for the bit-for-bit tests in `tests/simd.rs`).
    pub fn atan2_8(&self, y: [f64; 8], x: [f64; 8]) -> [f64; 8] {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `self` exists only after AVX-512 F/BW/VL/DQ detection.
            unsafe { imp::atan2_lanes(y, x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (y, x);
            unreachable!("an Avx512 value cannot exist off x86-64")
        }
    }

    /// The kernels, if this CPU has AVX-512 F, BW, VL and DQ (ignoring
    /// `PRAWN_RS_DISABLE`). Always None off x86-64.
    ///
    /// `#[target_feature(enable = "avx512f")]` also enables what Rust
    /// implies by it (AVX2, FMA, F16C, and through AVX2 the SSE levels),
    /// and the compiler may use any of them, so those are checked too:
    /// every real AVX-512 CPU has them, but a hypervisor can mask CPUID
    /// bits one by one.
    pub fn detect() -> Option<Avx512> {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx512f")
                && has!("avx512bw")
                && has!("avx512vl")
                && has!("avx512dq")
                && has!("avx2")
                && has!("avx")
                && has!("fma")
                && has!("f16c")
                && has!("sse4.2")
                && has!("sse4.1")
                && has!("ssse3")
                && has!("sse3")
            {
                return Some(Avx512 { _detected: () });
            }
        }
        None
    }
}

// Off x86-64 an `Avx512` can never be constructed; the scalar defaults
// keep the crate compiling.
#[cfg(not(target_arch = "x86_64"))]
impl Kernels for Avx512 {}

// Every method below: SAFETY: `self` is an `Avx512`, which `Avx512::detect`
// creates only when the CPU supports every feature `imp` is compiled for.
#[cfg(target_arch = "x86_64")]
impl Kernels for Avx512 {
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
    fn prefix_row_take(&self, cells: &mut [f64], deltas: &mut [f64], cov: &mut [f64]) -> f64 {
        unsafe { imp::prefix_row_take(cells, deltas, cov) }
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
    use crate::kernels::scalar::COVERAGE_EPS;
    use std::arch::x86_64::*;

    // --- memory: the only unsafe besides the entry points ---------------------

    /// Mask of the first `n` (at most 8) lanes.
    #[inline]
    fn first8(n: usize) -> __mmask8 {
        if n >= 8 {
            0xff
        } else {
            ((1u32 << n) - 1) as u8
        }
    }

    // Full vectors use plain loads and stores; masked ones only for a
    // float tail. (A load that overlaps a recent masked store cannot take
    // its data from the store buffer and stalls until the store retires:
    // rasterizers blend short adjacent spans, so this matters.)

    /// Up to 8 floats from the front of `s`; lanes past its end are 0.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn load_f64(s: &[f64]) -> __m512d {
        if s.len() >= 8 {
            // SAFETY: reads s[0..8], inside `s`.
            return unsafe { _mm512_loadu_pd(s.as_ptr()) };
        }
        // SAFETY: the mask selects lanes 0..s.len(), all inside `s`;
        // masked-off lanes are not read.
        unsafe { _mm512_maskz_loadu_pd(first8(s.len()), s.as_ptr()) }
    }

    /// Store lanes `0..min(8, s.len())` of `v` into `s`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn store_f64(s: &mut [f64], v: __m512d) {
        if s.len() >= 8 {
            // SAFETY: writes s[0..8], inside `s`.
            return unsafe { _mm512_storeu_pd(s.as_mut_ptr(), v) };
        }
        // SAFETY: as in `load_f64`; masked-off lanes are not written.
        unsafe { _mm512_mask_storeu_pd(s.as_mut_ptr(), first8(s.len()), v) }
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
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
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

    /// Store into the whole pixels among the first 16 bytes of `s` the bytes
    /// of `new` selected by `keep`, and of `old` (what `load_px` read) elsewhere.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn store_px(s: &mut [u8], new: __m128i, old: __m128i, keep: __mmask16) {
        let v = _mm_mask_blend_epi8(keep, old, new);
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

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn to_array(v: __m512d) -> [f64; 8] {
        let mut a = [0.0f64; 8];
        store_f64(&mut a, v);
        a
    }

    // --- pixels --------------------------------------------------------------

    /// 16 bytes (4 RGBA pixels) to two vectors: pixels 0-1 and pixels 2-3.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn widen(b: __m128i) -> (__m512d, __m512d) {
        let w = _mm512_cvtepu8_epi32(b);
        (
            _mm512_cvtepi32_pd(_mm512_castsi512_si256(w)),
            _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(w)),
        )
    }

    /// Two vectors back to 16 bytes, each lane exactly as Rust's `v as u8`
    /// (truncate, saturate to 0..=255, NaN to 0): `vmaxpd` returns its
    /// second operand (0) when the first is NaN.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn narrow(a: __m512d, b: __m512d) -> __m128i {
        let (zero, top) = (_mm512_setzero_pd(), _mm512_set1_pd(255.0));
        let a = _mm512_min_pd(_mm512_max_pd(a, zero), top);
        let b = _mm512_min_pd(_mm512_max_pd(b, zero), top);
        let w = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvttpd_epi32(a)),
            _mm512_cvttpd_epi32(b),
        );
        _mm512_cvtepi32_epi8(w)
    }

    /// `(c + d * k) + 0.5`, the rounding rule before truncation.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn over(c: __m512d, d: __m512d, k: __m512d) -> __m512d {
        _mm512_add_pd(_mm512_add_pd(c, _mm512_mul_pd(d, k)), _mm512_set1_pd(0.5))
    }

    /// Straight color as float lanes `[r, g, b, 255]` twice.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn color(rgba: [u8; 4]) -> __m512d {
        let [r, g, b, _] = rgba.map(|v| v as f64);
        _mm512_setr_pd(r, g, b, 255.0, r, g, b, 255.0)
    }

    /// Scalar: per channel `(S * alpha + D * (1 - alpha) + 0.5) as u8`, with
    /// `S * alpha` computed once per channel.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn blend_span(px: &mut [u8], paint: &Paint, alpha: f64) {
        let c = _mm512_mul_pd(color(paint.rgba), _mm512_set1_pd(alpha));
        let k = _mm512_set1_pd(1.0 - alpha);
        for chunk in px.chunks_mut(16) {
            let old = load_px(chunk);
            let (lo, hi) = widen(old);
            store_px(chunk, narrow(over(c, lo, k), over(c, hi, k)), old, 0xffff);
        }
    }

    /// Two pixels of `blend_coverage`: `cov` holds each pixel's raw coverage
    /// in its four lanes. Returns the blended lanes and which to store.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn blend_cov2(
        cov: __m512d,
        d: __m512d,
        s: __m512d,
        unit_alpha: __m512d,
    ) -> (__m512d, __mmask8) {
        let one = _mm512_set1_pd(1.0);
        let paint = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(cov, _mm512_set1_pd(COVERAGE_EPS));
        let full = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(cov, _mm512_set1_pd(1.0 - COVERAGE_EPS));
        let c = _mm512_mask_blend_pd(full, cov, one); // snap()
        let alpha = _mm512_mul_pd(unit_alpha, c);
        let k = _mm512_sub_pd(one, alpha);
        (over(_mm512_mul_pd(s, alpha), d, k), paint)
    }

    /// Scalar: runs of equal coverage blend as spans (`fill_solid` for an
    /// opaque paint at coverage 1, which the formula reproduces exactly:
    /// `S * 1 + D * 0 + 0.5` truncates to `S`); nothing at or below EPS.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn blend_coverage(px: &mut [u8], cov: &[f64], paint: &Paint) {
        let s = color(paint.rgba);
        let ua = _mm512_set1_pd(paint.unit_alpha);
        let lo_idx = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
        let hi_idx = _mm512_setr_epi64(2, 2, 2, 2, 3, 3, 3, 3);
        for (chunk, c) in px.chunks_mut(16).zip(cov.chunks(4)) {
            let c = load_f64(c); // lanes past the end: coverage 0, not stored
            let old = load_px(chunk);
            let (dlo, dhi) = widen(old);
            let (lo, mlo) = blend_cov2(_mm512_permutexvar_pd(lo_idx, c), dlo, s, ua);
            let (hi, mhi) = blend_cov2(_mm512_permutexvar_pd(hi_idx, c), dhi, s, ua);
            store_px(chunk, narrow(lo, hi), old, mlo as u16 | (mhi as u16) << 8);
        }
    }

    /// Scattered pixels, 8 per step: a masked gather of the painted ones
    /// (4 bytes each), the `blend_coverage` arithmetic, a masked scatter.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn blend_cells(px: &mut [u8], offsets: &[usize], cov: &[f64], paint: &Paint) {
        let n = offsets.len().min(cov.len());
        let limit = px.len().checked_sub(4);
        // The bounds the gather and scatter below rely on.
        assert!(
            offsets[..n].iter().all(|&o| limit.is_some_and(|l| o <= l)),
            "blend_cells: pixel offset out of range"
        );
        let s = color(paint.rgba);
        let ua = _mm512_set1_pd(paint.unit_alpha);
        let eps = _mm512_set1_pd(COVERAGE_EPS);
        let idx = [
            _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1),
            _mm512_setr_epi64(2, 2, 2, 2, 3, 3, 3, 3),
            _mm512_setr_epi64(4, 4, 4, 4, 5, 5, 5, 5),
            _mm512_setr_epi64(6, 6, 6, 6, 7, 7, 7, 7),
        ];
        let mut i = 0;
        while i < n {
            let m = (n - i).min(8);
            let c = load_f64(&cov[i..i + m]);
            let painted = first8(m) & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(c, eps);
            if painted != 0 {
                let mut o = [0i64; 8];
                for (d, &v) in o.iter_mut().zip(&offsets[i..i + m]) {
                    *d = v as i64; // <= px.len() - 4 <= isize::MAX
                }
                // SAFETY: `o` is an 8-element array.
                let off = unsafe { _mm512_loadu_epi64(o.as_ptr()) };
                // SAFETY: each selected lane reads the 4 bytes at px + o[l],
                // inside `px` (asserted above); other lanes are not accessed.
                let g = unsafe {
                    _mm512_mask_i64gather_epi32::<1>(
                        _mm256_setzero_si256(),
                        painted,
                        off,
                        px.as_ptr() as *const i32,
                    )
                };
                let (d0, d1) = widen(_mm256_castsi256_si128(g));
                let (d2, d3) = widen(_mm256_extracti128_si256::<1>(g));
                let r0 = blend_cov2(_mm512_permutexvar_pd(idx[0], c), d0, s, ua).0;
                let r1 = blend_cov2(_mm512_permutexvar_pd(idx[1], c), d1, s, ua).0;
                let r2 = blend_cov2(_mm512_permutexvar_pd(idx[2], c), d2, s, ua).0;
                let r3 = blend_cov2(_mm512_permutexvar_pd(idx[3], c), d3, s, ua).0;
                let v = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(narrow(r0, r1)),
                    narrow(r2, r3),
                );
                // SAFETY: writes the same in-bounds 4-byte cells it gathered.
                unsafe {
                    _mm512_mask_i64scatter_epi32::<1>(px.as_mut_ptr() as *mut i32, painted, off, v)
                };
            }
            i += m;
        }
    }

    /// Two pixels of `composite_span`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn composite2(s: __m512d, d: __m512d, opacity: __m512d) -> (__m512d, __mmask8) {
        let alpha_idx = _mm512_setr_epi64(3, 3, 3, 3, 7, 7, 7, 7);
        let sa = _mm512_permutexvar_pd(alpha_idx, s);
        let keep = _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(sa, _mm512_setzero_pd());
        // 1.0 - sa / 255.0 * opacity
        let k = _mm512_sub_pd(
            _mm512_set1_pd(1.0),
            _mm512_mul_pd(_mm512_div_pd(sa, _mm512_set1_pd(255.0)), opacity),
        );
        (over(_mm512_mul_pd(s, opacity), d, k), keep)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn composite_span(dst: &mut [u8], src: &[u8], opacity: f64) {
        let op = _mm512_set1_pd(opacity);
        // Byte lanes of the alpha channels in 16 pixels.
        let alphas = _mm512_set1_epi32(0xff00_0000u32 as i32);
        // Layers are mostly transparent: skip 16, then 4, pixels of alpha 0
        // without touching `dst` (as the scalar loop skips them one by one).
        for (d16, s16) in dst.chunks_mut(64).zip(src.chunks(64)) {
            if s16.len() == 64 {
                // SAFETY: reads s16[0..64], inside `s16`.
                let v = unsafe { _mm512_loadu_si512(s16.as_ptr() as *const __m512i) };
                if _mm512_test_epi32_mask(v, alphas) == 0 {
                    continue;
                }
            }
            for (d, s) in d16.chunks_mut(16).zip(s16.chunks(16)) {
                // Pixels past the end of a shorter `src` read as alpha 0: untouched.
                let sv = load_px(s);
                let keep = _mm_test_epi32_mask(sv, _mm512_castsi512_si128(alphas));
                if keep == 0 {
                    continue;
                }
                let (slo, shi) = widen(sv);
                let old = load_px(d);
                let (dlo, dhi) = widen(old);
                let (lo, mlo) = composite2(slo, dlo, op);
                let (hi, mhi) = composite2(shi, dhi, op);
                store_px(d, narrow(lo, hi), old, mlo as u16 | (mhi as u16) << 8);
            }
        }
    }

    // --- polygon rows --------------------------------------------------------

    /// Scalar: `run += d; out = run + c` per column. A delta that is `+-0`
    /// leaves `run`'s bits unchanged (`run` is never `-0`: it starts at `+0`,
    /// and a round-to-nearest sum is `-0` only if both terms are), so only
    /// the nonzero ones (and NaN, unordered) are added, in column order.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        let n = cells.len().min(deltas.len()).min(cov.len());
        let zero = _mm512_setzero_pd();
        let mut run = 0.0f64;
        let mut i = 0;
        while i < n {
            let m = (n - i).min(8);
            let d = load_f64(&deltas[i..i + m]);
            let mut bits = _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(d, zero) & first8(m);
            let mut runs = _mm512_set1_pd(run);
            if bits != 0 {
                let ds = to_array(d);
                while bits != 0 {
                    let lane = bits.trailing_zeros();
                    run += ds[lane as usize];
                    // lanes >= lane hold the new running sum
                    runs = _mm512_mask_mov_pd(runs, 0xffu8 << lane, _mm512_set1_pd(run));
                    bits &= bits - 1;
                }
            }
            let c = load_f64(&cells[i..i + m]);
            store_f64(&mut cov[i..i + m], _mm512_add_pd(runs, c));
            i += m;
        }
        run
    }

    /// `prefix_row`, zeroing `cells` and `deltas` as it goes (same sums).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn prefix_row_take(cells: &mut [f64], deltas: &mut [f64], cov: &mut [f64]) -> f64 {
        let n = cells.len().min(deltas.len()).min(cov.len());
        let zero = _mm512_setzero_pd();
        let mut run = 0.0f64;
        let mut i = 0;
        while i < n {
            let m = (n - i).min(8);
            let d = load_f64(&deltas[i..i + m]);
            let mut bits = _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(d, zero) & first8(m);
            let mut runs = _mm512_set1_pd(run);
            if bits != 0 {
                let ds = to_array(d);
                while bits != 0 {
                    let lane = bits.trailing_zeros();
                    run += ds[lane as usize];
                    runs = _mm512_mask_mov_pd(runs, 0xffu8 << lane, _mm512_set1_pd(run));
                    bits &= bits - 1;
                }
            }
            let c = load_f64(&cells[i..i + m]);
            store_f64(&mut cov[i..i + m], _mm512_add_pd(runs, c));
            store_f64(&mut cells[i..i + m], zero);
            store_f64(&mut deltas[i..i + m], zero);
            i += m;
        }
        run
    }

    /// Lanes `[base, base + 1, ..., base + 7]` as floats (exact: |base| < 2^53).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn columns(base: i64) -> __m512d {
        let iota = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        _mm512_add_pd(_mm512_set1_pd(base as f64), iota)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn edge_cells(cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
        let (xa, xb) = (_mm512_set1_pd(xa), _mm512_set1_pd(xb));
        let (one, half, dydx) = (
            _mm512_set1_pd(1.0),
            _mm512_set1_pd(0.5),
            _mm512_set1_pd(dydx),
        );
        for (k, chunk) in cells.chunks_mut(8).enumerate() {
            let cf = columns(c0 + 8 * k as i64);
            let c1f = _mm512_add_pd(cf, one);
            let p = _mm512_max_pd(xa, cf); // if xa > cf { xa } else { cf }
            let q = _mm512_min_pd(xb, c1f); // if xb < c1f { xb } else { c1f }
            let right = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(cf, xa);
            let left = _mm512_maskz_sub_pd(right, cf, xa); // if cf > xa { cf - xa } else { 0 }
            // dydx * ((q - p) * (c1f - (p + q) * 0.5) + left)
            let mid = _mm512_sub_pd(c1f, _mm512_mul_pd(_mm512_add_pd(p, q), half));
            let area = _mm512_add_pd(_mm512_mul_pd(_mm512_sub_pd(q, p), mid), left);
            let v = _mm512_add_pd(load_f64(chunk), _mm512_mul_pd(dydx, area));
            store_f64(chunk, v);
        }
    }

    // --- circles -------------------------------------------------------------

    /// `s(u, r) = sqrt((r - u) * (r + u))` where positive, else 0.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn s_vec(u: __m512d, r: __m512d) -> __m512d {
        let v = _mm512_mul_pd(_mm512_sub_pd(r, u), _mm512_add_pd(r, u));
        let pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(v, _mm512_setzero_pd());
        _mm512_maskz_sqrt_pd(pos, v)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn neg(v: __m512d) -> __m512d {
        _mm512_xor_pd(v, _mm512_set1_pd(-0.0))
    }

    /// [`atan2`] on arrays (for tests).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn atan2_lanes(y: [f64; 8], x: [f64; 8]) -> [f64; 8] {
        to_array(atan2(load_f64(&y), load_f64(&x)))
    }

    /// `crate::atan2::atan2(y, x)` per lane, bit for bit: every lane runs
    /// the scalar operations of its own branch. All branches are evaluated
    /// for all lanes and the lane's one is selected with masks; the
    /// comparisons are ordered (false for NaN), as Rust's `<`, `>=`, `==`
    /// on `f64`, so NaN lanes take the scalar's branches too.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(super) fn atan2(y: __m512d, x: __m512d) -> __m512d {
        use crate::atan2::{AT, ATANHI, ATANLO, HUGE, PI, PI_LO, TINY};
        let c = _mm512_set1_pd;
        let zero = _mm512_setzero_pd();
        let half_pi = c(ATANHI[3] + ATANLO[3]);
        let abs = |v: __m512d| _mm512_andnot_pd(c(-0.0), v);
        // atan_pos(|y| / |x|)
        let q = _mm512_div_pd(abs(y), abs(x));
        let lt = |v: __m512d, k: f64| _mm512_cmp_pd_mask::<_CMP_LT_OQ>(v, c(k));
        let m_huge = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(q, c(HUGE));
        let m_low = lt(q, 0.4375);
        let m_tiny = m_low & lt(q, TINY);
        let m_a = !m_low & lt(q, 1.1875);
        let m0 = m_a & lt(q, 0.6875);
        let m1 = m_a & !m0;
        let m2 = !m_low & !m_a & lt(q, 2.4375);
        // the rest (also NaN): branch 3
        let x0 = _mm512_div_pd(
            _mm512_sub_pd(_mm512_mul_pd(c(2.0), q), c(1.0)),
            _mm512_add_pd(c(2.0), q),
        );
        let x1 = _mm512_div_pd(_mm512_sub_pd(q, c(1.0)), _mm512_add_pd(q, c(1.0)));
        let x2 = _mm512_div_pd(
            _mm512_sub_pd(q, c(1.5)),
            _mm512_add_pd(c(1.0), _mm512_mul_pd(c(1.5), q)),
        );
        let x3 = _mm512_div_pd(c(-1.0), q);
        let mut xr = x3;
        xr = _mm512_mask_mov_pd(xr, m2, x2);
        xr = _mm512_mask_mov_pd(xr, m1, x1);
        xr = _mm512_mask_mov_pd(xr, m0, x0);
        xr = _mm512_mask_mov_pd(xr, m_low, q);
        let (mut hi, mut lo) = (c(ATANHI[3]), c(ATANLO[3]));
        for (m, i) in [(m2, 2), (m1, 1), (m0, 0)] {
            hi = _mm512_mask_mov_pd(hi, m, c(ATANHI[i]));
            lo = _mm512_mask_mov_pd(lo, m, c(ATANLO[i]));
        }
        let z = _mm512_mul_pd(xr, xr);
        let w = _mm512_mul_pd(z, z);
        let horner = |coef: &[usize]| {
            let mut acc = c(AT[*coef.last().unwrap_or(&0)]);
            for &k in coef.iter().rev().skip(1) {
                acc = _mm512_add_pd(c(AT[k]), _mm512_mul_pd(w, acc));
            }
            acc
        };
        let s1 = _mm512_mul_pd(z, horner(&[0, 2, 4, 6, 8, 10]));
        let s2 = _mm512_mul_pd(w, horner(&[1, 3, 5, 7, 9]));
        let s12 = _mm512_add_pd(s1, s2);
        let r_low = _mm512_sub_pd(xr, _mm512_mul_pd(xr, s12));
        let r_hi = _mm512_sub_pd(
            hi,
            _mm512_sub_pd(_mm512_sub_pd(_mm512_mul_pd(xr, s12), lo), xr),
        );
        let mut zv = _mm512_mask_mov_pd(r_hi, m_low, r_low);
        zv = _mm512_mask_mov_pd(zv, m_tiny, q);
        zv = _mm512_mask_mov_pd(zv, m_huge, half_pi);
        // quadrant
        let y_neg = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(y, zero);
        let y_pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(y, zero);
        let x_pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, zero);
        let x_zero = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(x, zero);
        let t = _mm512_sub_pd(c(PI), _mm512_sub_pd(zv, c(PI_LO)));
        let mut out = _mm512_mask_mov_pd(t, x_pos, zv);
        out = _mm512_mask_mov_pd(out, y_neg, neg(out));
        // x == 0: +-pi/2 by the sign of y, 0 for y == 0 (and NaN y)
        let on_axis = _mm512_mask_mov_pd(zero, y_pos, half_pi);
        let on_axis = _mm512_mask_mov_pd(on_axis, y_neg, neg(half_pi));
        _mm512_mask_mov_pd(out, x_zero, on_axis)
    }

    /// `circle::integral_s(a, b, r)` on the lanes of `m` (0 elsewhere),
    /// given `sa = s(a, r)` and `sb = s(b, r)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn integral_s(
        (a, sa): (__m512d, __m512d),
        (b, sb): (__m512d, __m512d),
        rr: __m512d,
        m: __mmask8,
    ) -> __m512d {
        let zero = _mm512_setzero_pd();
        // if b <= a { return 0 }
        let m = m & _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(b, a);
        if m == 0 {
            return zero;
        }
        let den = _mm512_add_pd(sa, sb);
        // if den == 0 { return 0 }
        let m = m & _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(den, zero);
        if m == 0 {
            return zero;
        }
        let bma = _mm512_sub_pd(b, a);
        let apb = _mm512_add_pd(a, b);
        // (b - a) * (sb - a * (a + b) / den)
        let t1 = _mm512_mul_pd(
            bma,
            _mm512_sub_pd(sb, _mm512_div_pd(_mm512_mul_pd(a, apb), den)),
        );
        // b * sa + a * sb
        let d = _mm512_add_pd(_mm512_mul_pd(b, sa), _mm512_mul_pd(a, sb));
        let tm = m & _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(d, zero);
        let theta = if tm == 0 {
            zero
        } else {
            // atan2(r * r * (b - a) * (b + a) / d, sa * sb + a * b): prawn's
            // atan2, all 8 lanes at once with the scalar operations.
            let y = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(rr, bma), apb), d);
            let x = _mm512_add_pd(_mm512_mul_pd(sa, sb), _mm512_mul_pd(a, b));
            _mm512_maskz_mov_pd(tm, atan2(y, x))
        };
        // 0.5 * (t1 + r * r * theta)
        let v = _mm512_mul_pd(
            _mm512_set1_pd(0.5),
            _mm512_add_pd(t1, _mm512_mul_pd(rr, theta)),
        );
        _mm512_maskz_mov_pd(m, v)
    }

    /// `circle::cell_area(x0, x0 + 1, y0, y0 + 1, r)` per lane, on the lanes
    /// of `lanes` (0 elsewhere).
    ///
    /// The scalar code sums the windows between its sorted, distinct cuts:
    /// `lo`, `hi`, and those of `0, +-s(y0), +-s(y1)` strictly between them.
    /// Here every lane has the 7 cuts `lo, K1..K5, hi`, where `K` are the
    /// candidates `-far, -near, 0, near, far` (`near <= far` the two `s`
    /// values; `s(y) = 0` when `|y| >= r`, a duplicate of the 0 candidate)
    /// clamped to `[lo, hi]`. Clamping keeps them sorted, so the distinct
    /// cuts are the scalar ones in the same order, and every other window
    /// has zero width. A zero-width window `(a, a)` would add `top - bottom`
    /// with `top` one of `y1 * 0`, `integral_s(a, a) = 0` and `bottom` one
    /// of `y0 * 0`, `-0`: a signed zero, and `total + +-0` is `total`
    /// (`total` is never `-0`: it starts at `+0`), so they are skipped.
    /// A signed zero as a cut (`-near` for `near = 0`) gives the same
    /// window values as `+0`: it only meets products with a nonzero factor,
    /// sums with a nonzero term, or `0 + +-0 = +0` (`sa * sb + a * b` with
    /// `sa * sb = 0`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn cell_area(x0: __m512d, y0: __m512d, r: f64, lanes: __mmask8) -> __m512d {
        let zero = _mm512_setzero_pd();
        let one = _mm512_set1_pd(1.0);
        let (rv, nr) = (_mm512_set1_pd(r), _mm512_set1_pd(-r));
        let x1 = _mm512_add_pd(x0, one);
        let y1 = _mm512_add_pd(y0, one);
        let lo = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_GT_OQ>(nr, x0), x0, nr);
        let hi = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_LT_OQ>(rv, x1), x1, rv);
        // if lo >= hi || y0 >= r || y1 <= -r { return 0 }
        let valid = lanes
            & _mm512_cmp_pd_mask::<_CMP_NGE_UQ>(lo, hi)
            & _mm512_cmp_pd_mask::<_CMP_NGE_UQ>(y0, rv)
            & _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(y1, nr);
        if valid == 0 {
            return zero;
        }
        let (c0, c1) = (s_vec(y0, rv), s_vec(y1, rv));
        let near = _mm512_min_pd(c1, c0); // if c1 < c0 { c1 } else { c0 }
        let far = _mm512_max_pd(c0, c1); // the other one
        let cands = [neg(far), neg(near), zero, near, far];
        let rr = _mm512_set1_pd(r * r);
        let half = _mm512_set1_pd(0.5);
        let mut total = zero;
        let mut a = lo;
        // s(a, r), when the previous window computed it as its s(b, r)
        let mut s_a: Option<__m512d> = None;
        // The window ends: the clamped candidates, then hi.
        let ends = cands
            .map(|k| _mm512_min_pd(_mm512_max_pd(k, lo), hi))
            .into_iter()
            .chain([hi]);
        for b in ends {
            let wide = valid & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(b, a);
            if wide == 0 {
                (a, s_a) = (b, None);
                continue;
            }
            let mut s_b = None;
            let sm = s_vec(_mm512_mul_pd(_mm512_add_pd(a, b), half), rv);
            let nsm = neg(sm);
            let top_lim = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_LT_OQ>(sm, y1), y1, sm);
            let bot_lim = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_GT_OQ>(nsm, y0), y0, nsm);
            // if top_lim <= bot_lim { continue }
            let act = wide & _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(top_lim, bot_lim);
            if act != 0 {
                let wd = _mm512_sub_pd(b, a);
                let need = act
                    & (_mm512_cmp_pd_mask::<_CMP_GE_OQ>(y1, sm)
                        | _mm512_cmp_pd_mask::<_CMP_LE_OQ>(y0, nsm));
                let integral = if need == 0 {
                    zero
                } else {
                    let sa = s_a.unwrap_or_else(|| s_vec(a, rv));
                    let sb = s_vec(b, rv);
                    s_b = Some(sb);
                    integral_s((a, sa), (b, sb), rr, need)
                };
                // top = if y1 < sm { y1 * wd } else { integral }
                let top = _mm512_mask_blend_pd(
                    _mm512_cmp_pd_mask::<_CMP_LT_OQ>(y1, sm),
                    integral,
                    _mm512_mul_pd(y1, wd),
                );
                // bottom = if y0 > -sm { y0 * wd } else { -integral }
                let bottom = _mm512_mask_blend_pd(
                    _mm512_cmp_pd_mask::<_CMP_GT_OQ>(y0, nsm),
                    neg(integral),
                    _mm512_mul_pd(y0, wd),
                );
                total = _mm512_mask_add_pd(total, act, total, _mm512_sub_pd(top, bottom));
            }
            (a, s_a) = (b, s_b);
        }
        // total.clamp(0.0, 1.0)
        let total = _mm512_mask_mov_pd(total, _mm512_cmp_pd_mask::<_CMP_LT_OQ>(total, zero), zero);
        let total = _mm512_mask_mov_pd(total, _mm512_cmp_pd_mask::<_CMP_GT_OQ>(total, one), one);
        _mm512_maskz_mov_pd(valid, total)
    }

    /// Up to 8 integers from the front of `s`, as floats (exact below 2^53).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn load_i64_as_f64(s: &[i64]) -> __m512d {
        // SAFETY: the mask selects lanes 0..min(8, s.len()), all inside `s`.
        let v = unsafe { _mm512_maskz_loadu_epi64(first8(s.len()), s.as_ptr()) };
        _mm512_cvtepi64_pd(v)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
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
        let (cxv, cyv) = (_mm512_set1_pd(cx), _mm512_set1_pd(cy));
        let mut i = 0;
        while i < n {
            let m = (n - i).min(8);
            let lanes = first8(m);
            let u0 = _mm512_sub_pd(load_i64_as_f64(&xs[i..i + m]), cxv); // x as f64 - cx
            let y0 = _mm512_sub_pd(load_i64_as_f64(&ys[i..i + m]), cyv); // y as f64 - cy
            let (mut full, mut inner) = (0u8, 0u8);
            for (l, &f) in flags[i..i + m].iter().enumerate() {
                full |= ((f & OUTER_FULL != 0) as u8) << l;
                inner |= ((f & INNER_PARTIAL != 0) as u8) << l;
            }
            let outer = cell_area(u0, y0, r_out, lanes & !full);
            let mut cov = _mm512_mask_mov_pd(outer, full, _mm512_set1_pd(1.0));
            if inner != 0 {
                let ic = cell_area(u0, y0, r_in, inner);
                cov = _mm512_mask_sub_pd(cov, inner, cov, ic);
            }
            store_f64(&mut out[i..i + m], cov);
            i += m;
        }
    }
}
