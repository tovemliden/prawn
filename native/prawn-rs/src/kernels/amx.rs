//! Intel AMX kernels (`rust-amx`, experimental, opt-in by name): the
//! polygon row accumulation as a tile matrix multiply.
//!
//! AMX is a tile matrix-multiply unit: eight 1 KiB tile registers (16 rows
//! of 64 bytes) and `tdpb**d`, which multiplies a 16 x 64 INT8 tile by a
//! 64 x 16 INT8 tile into a 16 x 16 INT32 tile (or BF16 into FP32). It is
//! not a natural fit for rasterization; of the uses DESIGN.md 7.2 lists,
//! only one maps onto the native renderer:
//!
//! * (a) affine transforms: none are left at raster time (the display list
//!   is in device space, DISPLAYLIST.md 2), so there is nothing to batch;
//! * (c) many primitives against a pixel tile: coverage is exact float64
//!   areas (and `atan2` for circles); INT8 or BF16 (8-bit mantissa)
//!   products cannot express it, so it would change the output;
//! * (b) the scanline accumulation: a polygon row's coverage is
//!   `run_k + cells[k]`, `run_k` the prefix sum of the per-column deltas,
//!   and a prefix sum is a multiply by a triangular ones matrix. That is
//!   what this module implements.
//!
//! **Exact integer formulation.** The deltas are float64. They are
//! quantized to 64-bit fixed point (`x = round(d * 2^48)`, ties to even;
//! only if every `|d| <= 2^13 / (n + 1)`, so no prefix can overflow, which
//! holds for every real row of up to 8191 columns: only edges where the
//! region starts or ends add deltas, so a column's delta is at most 1 in
//! magnitude), and each `x` is split into its eight little-endian bytes
//! (limbs). A tile row holds one limb of 64 consecutive columns; with 8
//! limbs, one A tile covers 128 columns. `tdpbusd` (unsigned A bytes times
//! signed B bytes) against the constant triangular tiles `B_q[i][n] = (i <=
//! 16 q + n)`, `q = 0..3`, gives the per-limb prefix sums within each block
//! of 64 columns (at most 64 * 255: exact in INT32), and `sum_l P_l << 8 l`
//! (wrapping i64 arithmetic: exact, because the true prefix fits in i64)
//! plus the carry of the earlier blocks is the exact integer prefix sum.
//! Then `cov[k] = (P_k as f64) * 2^-48 + cells[k]`. The AMX kernel gives the
//! same bits as the scalar fixed-point version ([`fixed_prefix_row`]), and
//! `tests/amx.rs` checks that bit for bit.
//!
//! **Not byte-identical to `rust`.** The scalar kernels sum the float64
//! deltas sequentially (rounding at each step); this sums them exactly
//! after rounding each to 2^-49. Both are within ~1e-15 of the true
//! coverage, so the bytes differ only where `S * a + D * (1 - a) + 0.5`
//! lands within that of an integer (`tests/test_amx_backend.py` measures
//! the conformance corpus). A row whose deltas fail the range check (only
//! rows wider than 8191 columns, in practice) uses the float path, so it
//! gives `rust`'s bits.
//!
//! **Cost.** A sequential prefix sum is O(1) per column; the matrix form
//! is O(64) multiply-adds per column (done in hardware, but each `tdpbusd`
//! has a throughput of about 16 cycles for 16 x 16 outputs), plus the
//! quantization and limb split before and the limb recombination after,
//! which are themselves AVX-512 passes as long as the AVX-512 prefix sum
//! (which adds only the nonzero deltas). Rows narrower than
//! [`AMX_MIN_COLS`] use an AVX-512 fixed-point scan instead (same bits:
//! integer addition is associative, so 8 lanes can be scanned in 3
//! shifted adds, which a float sum cannot), so short rows do not pay for
//! the tile configuration. Everything else (blending,
//! compositing, edge areas, circles) is the AVX-512 kernels: an [`Amx`]
//! holds an [`Avx512`].
//!
//! **Availability.** x86-64 Linux, a CPU with AMX-TILE and AMX-INT8 (CPUID
//! leaf 7) whose palette 1 has 8 tiles of 16 rows x 64 bytes (leaves 0x1D
//! and 0x1E: the configuration loaded here is fixed), the OS enabling tile state in XCR0, the AVX-512 kernels
//! available, and the kernel granting this process tile data
//! (`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`, requested once
//! per process, on the first [`Amx::status`] call; it refuses, for example,
//! when a thread has a signal stack too small for the AMX state). The
//! stable `std::arch` has no AMX intrinsics or target features (Rust 1.97),
//! so the tile instructions are inline `asm!`. `PRAWN_RS_DISABLE=amx`
//! turns the variant off.
//!
//! Safety: an [`Amx`] value exists only after all of the above succeeded,
//! so executing tile instructions through it cannot fault; tile loads and
//! stores use 64-aligned 1 KiB (or 4 KiB) buffers owned by the call, with
//! stride 64 and 16 rows, so they stay inside them.

use super::Kernels;
#[cfg(target_arch = "x86_64")]
use super::Paint;
use super::avx512::Avx512;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Fraction bits of the fixed-point deltas.
pub const FRAC_BITS: i32 = 48;
const SCALE: f64 = (1u64 << FRAC_BITS) as f64;
const INV_SCALE: f64 = 1.0 / SCALE;
/// Rows of at least this many columns go through the tiles; shorter ones
/// through the AVX-512 fixed-point scan (same bits). Measured with
/// `examples/amx_prefix.rs`: below it, the tile setup (about 80 ns per
/// call) dominates. (Above it the AVX-512 scan is faster too: the tiles
/// are used there only because this variant exists to measure them.)
pub const AMX_MIN_COLS: usize = 128;

static MIN_COLS: AtomicUsize = AtomicUsize::new(AMX_MIN_COLS);

/// Set the row width from which rows go through the tiles (default
/// [`AMX_MIN_COLS`]; 0: every row, `usize::MAX`: none); returns the old
/// value. A benchmarking and testing knob, process-wide: it cannot change
/// the output, since both paths give the same bits.
pub fn set_min_cols(n: usize) -> usize {
    MIN_COLS.swap(n, Ordering::Relaxed)
}

/// Linux `arch_prctl` codes and the tile data feature number.
pub const ARCH_GET_XCOMP_PERM: u64 = 0x1022;
pub const ARCH_REQ_XCOMP_PERM: u64 = 0x1023;
pub const XFEATURE_XTILEDATA: u64 = 18;

/// Why the AMX kernels are unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unavailable {
    /// `PRAWN_RS_DISABLE` lists `amx`.
    Disabled,
    /// Not x86-64 Linux (the permission request is Linux-only).
    Platform,
    /// The AVX-512 kernels (which `Amx` builds on) are unavailable.
    NoAvx512,
    /// CPUID lacks AMX-TILE or AMX-INT8, or palette 1 with 16 x 64-byte tiles.
    NoCpuSupport,
    /// The OS does not enable tile state (XCR0 bits 17 and 18).
    NoOsSupport,
    /// The kernel refused `ARCH_REQ_XCOMP_PERM` (the negated errno).
    PermissionDenied(i64),
}

impl Unavailable {
    pub fn reason(self) -> String {
        match self {
            Unavailable::Disabled => "disabled by PRAWN_RS_DISABLE".into(),
            Unavailable::Platform => "AMX kernels need x86-64 Linux".into(),
            Unavailable::NoAvx512 => "the AVX-512 kernels are unavailable".into(),
            Unavailable::NoCpuSupport => {
                "the CPU lacks AMX-TILE/AMX-INT8 (with 16 x 64-byte tiles)".into()
            }
            Unavailable::NoOsSupport => "the OS does not enable AMX tile state".into(),
            Unavailable::PermissionDenied(e) => {
                format!("the kernel refused AMX tile data (arch_prctl errno {})", -e)
            }
        }
    }
}

/// What CPUID and XCR0 say about AMX.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuAmx {
    pub amx_tile: bool,
    pub amx_int8: bool,
    /// CPUID leaves 0x1D/0x1E describe palette 1 with at least 8 tiles of
    /// 16 rows x 64 bytes, and a TMUL taking K = 16 and N = 64 bytes: the
    /// fixed configuration this module loads (anything else would fault).
    pub palette_ok: bool,
    /// XCR0 has XTILECFG (17) and XTILEDATA (18).
    pub os_tile_state: bool,
}

impl CpuAmx {
    /// Query CPUID (leaf 7) and XCR0. All false off x86-64.
    pub fn detect() -> CpuAmx {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{__cpuid_count, __get_cpuid_max};
            let (max_leaf, _) = __get_cpuid_max(0);
            if max_leaf < 7 {
                return CpuAmx::default();
            }
            let l7 = __cpuid_count(7, 0);
            let palette_ok = max_leaf >= 0x1e && {
                let info = __cpuid_count(0x1d, 0); // eax: highest palette
                let p1 = __cpuid_count(0x1d, 1);
                let tmul = __cpuid_count(0x1e, 0);
                info.eax >= 1
                    && p1.ebx & 0xffff >= 64 // bytes per row
                    && p1.ebx >> 16 >= 8 // tile names
                    && p1.ecx & 0xffff >= 16 // rows
                    && tmul.ebx & 0xff >= 16 // tmul_maxk
                    && (tmul.ebx >> 8) & 0xffff >= 64 // tmul_maxn (bytes)
            };
            let osxsave = __cpuid_count(1, 0).ecx & (1 << 27) != 0;
            let os_tile_state = osxsave && {
                let (lo, _hi): (u32, u32);
                // SAFETY: XGETBV with ECX = 0 is valid when CPUID reports
                // OSXSAVE (checked just above); it only reads XCR0.
                unsafe {
                    std::arch::asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") _hi,
                        options(nomem, nostack, preserves_flags));
                }
                lo & (3 << 17) == 3 << 17
            };
            CpuAmx {
                amx_tile: l7.edx & (1 << 24) != 0,
                amx_int8: l7.edx & (1 << 25) != 0,
                palette_ok,
                os_tile_state,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        CpuAmx::default()
    }
}

/// Ask Linux for permission to use AMX tile data in this process
/// (`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`): `Err(-errno)`
/// if refused. Idempotent: asking again once granted succeeds.
pub fn request_tile_permission() -> Result<(), i64> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let ret = arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
        if ret == 0 { Ok(()) } else { Err(ret) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    Err(-38) // ENOSYS
}

/// The raw `arch_prctl` system call (no libc dependency): the return value
/// (0 or a negated errno).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub fn arch_prctl(code: u64, arg: u64) -> i64 {
    let ret: i64;
    // SAFETY: arch_prctl (syscall 158) with these codes reads no user
    // memory (REQ) or writes one u64 at `arg` (GET: callers pass the
    // address of a live u64); the syscall clobbers rcx and r11 only.
    unsafe {
        std::arch::asm!("syscall", inlateout("rax") 158i64 => ret, in("rdi") code, in("rsi") arg,
            lateout("rcx") _, lateout("r11") _, options(nostack));
    }
    ret
}

/// The availability decision, given its inputs (a pure function, so the
/// refusal paths are testable): `request` is called (once) only when
/// everything else is present.
pub fn decide(
    disabled: bool,
    avx512: bool,
    cpu: CpuAmx,
    request: impl FnOnce() -> Result<(), i64>,
) -> Result<(), Unavailable> {
    if disabled {
        return Err(Unavailable::Disabled);
    }
    if !cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        return Err(Unavailable::Platform);
    }
    if !avx512 {
        return Err(Unavailable::NoAvx512);
    }
    if !(cpu.amx_tile && cpu.amx_int8 && cpu.palette_ok) {
        return Err(Unavailable::NoCpuSupport);
    }
    if !cpu.os_tile_state {
        return Err(Unavailable::NoOsSupport);
    }
    request().map_err(Unavailable::PermissionDenied)
}

/// The AMX kernels (AVX-512 for everything but the row accumulation).
#[derive(Debug, Clone, Copy)]
pub struct Amx {
    avx: Avx512,
}

static DISABLED: OnceLock<bool> = OnceLock::new();

/// Read `PRAWN_RS_DISABLE` for `amx` now (once; later calls do nothing).
/// The Python module calls this at import, so the permission request,
/// which happens later (on the first [`Amx::status`]), never reads the
/// environment from a detached render.
pub fn read_env() -> bool {
    *DISABLED.get_or_init(|| super::disabled_by_env("amx"))
}

impl Amx {
    /// The kernels, or why not. Decided once per process, on the first
    /// call, which is also when the tile permission is requested.
    pub fn status() -> Result<Amx, Unavailable> {
        static STATUS: OnceLock<Result<Amx, Unavailable>> = OnceLock::new();
        *STATUS.get_or_init(|| {
            let avx = Avx512::new();
            decide(
                read_env(),
                avx.is_some(),
                CpuAmx::detect(),
                request_tile_permission,
            )?;
            Ok(Amx {
                avx: avx.expect("checked by decide"),
            })
        })
    }

    pub fn new() -> Option<Amx> {
        Amx::status().ok()
    }

    /// The AVX-512 kernels this builds on.
    pub fn avx512(&self) -> Avx512 {
        self.avx
    }

    /// The fixed-point row prefix sum through the tiles, whatever the row
    /// length: the same bits as [`fixed_prefix_row`] (None, and `cov`
    /// untouched, where that is None).
    pub fn tile_prefix_row(&self, cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> Option<f64> {
        #[cfg(target_arch = "x86_64")]
        {
            let n = cells.len().min(deltas.len()).min(cov.len());
            // SAFETY: `self` proves AVX-512 and AMX (with permission).
            unsafe {
                if !imp::range_ok(&deltas[..n]) {
                    return None;
                }
                Some(imp::tile_prefix_row(
                    &cells[..n],
                    &deltas[..n],
                    &mut cov[..n],
                ))
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (cells, deltas, cov);
            unreachable!("no Amx value off x86-64")
        }
    }

    /// The fixed-point row prefix sum with the AVX-512 integer scan (no
    /// tiles): the same bits as [`fixed_prefix_row`].
    pub fn vector_prefix_row(&self, cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> Option<f64> {
        #[cfg(target_arch = "x86_64")]
        {
            let n = cells.len().min(deltas.len()).min(cov.len());
            // SAFETY: `self` proves AVX-512.
            unsafe {
                if !imp::range_ok(&deltas[..n]) {
                    return None;
                }
                Some(imp::vector_prefix_row(
                    &cells[..n],
                    &deltas[..n],
                    &mut cov[..n],
                ))
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (cells, deltas, cov);
            unreachable!("no Amx value off x86-64")
        }
    }

    /// One `tdpbusd` (`c[m][n] = sum_k a[m][k] * b[k / 4][4 n + k % 4]`,
    /// `a` unsigned, `b` signed; 16 x 64 bytes each, row-major) through the
    /// tiles: the primitive, exposed for tests.
    pub fn dpbusd(&self, a: &[u8; 1024], b: &[i8; 1024]) -> [i32; 256] {
        // SAFETY: as in `tile_prefix_row`.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            imp::dot(a, b, false)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a, b);
            unreachable!("no Amx value off x86-64")
        }
    }

    /// One `tdpbssd` (as [`Amx::dpbusd`], with `a` signed).
    pub fn dpbssd(&self, a: &[i8; 1024], b: &[i8; 1024]) -> [i32; 256] {
        let a: [u8; 1024] = a.map(|v| v as u8);
        // SAFETY: as in `tile_prefix_row`.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            imp::dot(&a, b, true)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a, b);
            unreachable!("no Amx value off x86-64")
        }
    }
}

/// Whether the fixed-point path applies to these deltas: every `|d| <=
/// 2^13 / (n + 1)` (false for NaN), so `|x| <= 2^61 / (n + 1) + 1/2` and
/// no prefix of the `n` quantized deltas reaches 2^62.
pub fn fixed_range_ok(deltas: &[f64]) -> bool {
    let limit = range_limit(deltas.len());
    deltas.iter().all(|d| d.abs() <= limit)
}

#[inline]
fn range_limit(n: usize) -> f64 {
    8192.0 / (n as f64 + 1.0)
}

/// The quantized delta: `round(d * 2^48)`, ties to even (in range),
/// whatever the thread's MXCSR rounding mode (`round_ties_even` compiles to
/// `rint`, which follows it): `d * 2^48` is exact, truncation ignores the
/// mode, and `t - trunc(t)` is exact.
#[inline]
pub fn quantize(d: f64) -> i64 {
    let t = d * SCALE;
    let i = t as i64;
    let frac = t - i as f64;
    let away = frac.abs() > 0.5 || (frac.abs() == 0.5 && i & 1 != 0);
    if away { i + frac.signum() as i64 } else { i }
}

/// The fixed-point row prefix sum, scalar: `cov[k] = (P_k as f64) * 2^-48
/// + cells[k]`, `P_k` the exact (wrapping, never actually wrapping) sum of
/// `quantize(deltas[..=k])`; returns the final `P` as a float. None (and
/// `cov` untouched) if [`fixed_range_ok`] is false.
pub fn fixed_prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> Option<f64> {
    let n = cells.len().min(deltas.len()).min(cov.len());
    if !fixed_range_ok(&deltas[..n]) {
        return None;
    }
    let mut run = 0i64;
    for k in 0..n {
        run = run.wrapping_add(quantize(deltas[k]));
        cov[k] = run as f64 * INV_SCALE + cells[k];
    }
    Some(run as f64 * INV_SCALE)
}

#[cfg(not(target_arch = "x86_64"))]
impl Kernels for Amx {}

// SAFETY (every method): `self` is an `Amx`, which exists only once the
// AVX-512 features and AMX (with the OS permission) are present.
#[cfg(target_arch = "x86_64")]
impl Kernels for Amx {
    const BATCH: bool = true;

    #[inline]
    fn blend_span(&self, px: &mut [u8], paint: &Paint, alpha: f64) {
        self.avx.blend_span(px, paint, alpha)
    }

    #[inline]
    fn blend_coverage(&self, px: &mut [u8], cov: &[f64], paint: &Paint) {
        self.avx.blend_coverage(px, cov, paint)
    }

    #[inline]
    fn blend_cells(&self, px: &mut [u8], offsets: &[usize], cov: &[f64], paint: &Paint) {
        self.avx.blend_cells(px, offsets, cov, paint)
    }

    #[inline]
    fn composite_span(&self, dst: &mut [u8], src: &[u8], opacity: f64) {
        self.avx.composite_span(dst, src, opacity)
    }

    /// The fixed-point prefix sum (tiles for rows of [`AMX_MIN_COLS`] or
    /// more, the AVX-512 scan below: same bits); the float AVX-512 one if
    /// the deltas are out of the fixed-point range.
    #[inline]
    fn prefix_row(&self, cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        let n = cells.len().min(deltas.len()).min(cov.len());
        let fixed = if n >= MIN_COLS.load(Ordering::Relaxed) {
            self.tile_prefix_row(cells, deltas, cov)
        } else {
            self.vector_prefix_row(cells, deltas, cov)
        };
        match fixed {
            Some(run) => run,
            None => self.avx.prefix_row(cells, deltas, cov),
        }
    }

    #[allow(clippy::too_many_arguments)]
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
        self.avx.ring_cells(out, xs, ys, flags, cx, cy, r_out, r_in)
    }

    #[inline]
    fn edge_cells(&self, cells: &mut [f64], c0: i64, xa: f64, xb: f64, dydx: f64) {
        self.avx.edge_cells(cells, c0, xa, xb, dydx)
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::{INV_SCALE, SCALE, range_limit};
    use std::arch::asm;
    use std::arch::x86_64::*;

    /// A 64-aligned tile buffer: 16 rows of 64 bytes.
    #[repr(C, align(64))]
    pub struct Tile(pub [u8; 1024]);

    /// Four tiles back to back.
    #[repr(C, align(64))]
    struct Tiles4([u8; 4096]);

    /// Tile configuration (palette 1): all eight tiles 16 rows x 64 bytes.
    #[repr(C, align(64))]
    struct Config([u8; 64]);

    static CONFIG: Config = {
        let mut c = [0u8; 64];
        c[0] = 1; // palette
        let mut t = 0;
        while t < 8 {
            c[16 + 2 * t] = 64; // colsb (u16, little-endian)
            c[48 + t] = 16; // rows
            t += 1;
        }
        Config(c)
    };

    /// `B_q[k][4 n + j] = 1 if 4 k + j <= 16 q + n`: inner index `i = 4k + j`
    /// (the column within a 64-column block), output column `16 q + n`.
    static TRIANGLES: Tiles4 = {
        let mut b = [0u8; 4096];
        let mut q = 0;
        while q < 4 {
            let mut k = 0;
            while k < 16 {
                let mut n = 0;
                while n < 16 {
                    let mut j = 0;
                    while j < 4 {
                        if 4 * k + j <= 16 * q + n {
                            b[q * 1024 + k * 64 + 4 * n + j] = 1;
                        }
                        j += 1;
                    }
                    n += 1;
                }
                k += 1;
            }
            q += 1;
        }
        Tiles4(b)
    };

    const STRIDE: usize = 64;

    /// Releases the tile state when dropped (also on unwinding).
    struct Release;

    impl Drop for Release {
        fn drop(&mut self) {
            // SAFETY: TILERELEASE is valid whenever AMX is usable (the
            // only way to get here), configured or not.
            unsafe { asm!("tilerelease", options(nostack, nomem)) }
        }
    }

    /// Configure the tiles (palette 1, 16 x 64 each); release on drop.
    ///
    /// Safety: AMX-TILE usable with permission.
    #[inline]
    unsafe fn configure() -> Release {
        // SAFETY: CONFIG is a valid 64-byte palette-1 configuration.
        unsafe {
            asm!("ldtilecfg [{cfg}]", cfg = in(reg) CONFIG.0.as_ptr(), options(nostack, readonly))
        };
        Release
    }

    /// One tile dot product, `c = a * b` (`tdpbssd` if `signed_a`, else
    /// `tdpbusd`).
    ///
    /// Safety: AMX-TILE and AMX-INT8 usable with permission.
    pub unsafe fn dot(a: &[u8; 1024], b: &[i8; 1024], signed_a: bool) -> [i32; 256] {
        let ta = Tile(*a);
        let tb = Tile(b.map(|v| v as u8));
        let mut tc = Tile([0; 1024]);
        // SAFETY: the caller guarantees AMX; every tile access reads or
        // writes 16 rows of 64 bytes at stride 64 from a 1 KiB buffer.
        unsafe {
            let _r = configure();
            asm!(
                "tileloadd tmm0, [{a} + {s}*1]",
                "tileloadd tmm1, [{b} + {s}*1]",
                "tilezero tmm2",
                a = in(reg) ta.0.as_ptr(), b = in(reg) tb.0.as_ptr(), s = in(reg) STRIDE,
                options(nostack, readonly),
            );
            if signed_a {
                asm!("tdpbssd tmm2, tmm0, tmm1", options(nostack, nomem));
            } else {
                asm!("tdpbusd tmm2, tmm0, tmm1", options(nostack, nomem));
            }
            asm!(
                "tilestored [{c} + {s}*1], tmm2",
                c = in(reg) tc.0.as_mut_ptr(), s = in(reg) STRIDE,
                options(nostack),
            );
        }
        let mut out = [0i32; 256];
        for (o, w) in out.iter_mut().zip(tc.0.chunks_exact(4)) {
            *o = i32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        }
        out
    }

    /// Mask of the first `n` (at most 8) lanes.
    #[inline]
    fn first8(n: usize) -> __mmask8 {
        if n >= 8 {
            0xff
        } else {
            ((1u32 << n) - 1) as u8
        }
    }

    /// `x` to i64, rounded to nearest even regardless of MXCSR (embedded
    /// rounding), as `super::quantize` does.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn quantize8(x: __m512d) -> __m512i {
        _mm512_cvt_roundpd_epi64::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x)
    }

    /// `fixed_range_ok`, 8 lanes at a time (the same decision: `|d| <=
    /// limit` per element, false for NaN).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn range_ok(deltas: &[f64]) -> bool {
        let n = deltas.len();
        let limit = _mm512_set1_pd(range_limit(n));
        let mut i = 0;
        while i < n {
            let m = (n - i).min(8);
            let k = first8(m);
            // SAFETY: the mask selects lanes inside `deltas[i..i + m]`.
            let d = unsafe { _mm512_maskz_loadu_pd(k, deltas.as_ptr().add(i)) };
            let ok = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(_mm512_abs_pd(d), limit);
            if ok & k != k {
                return false;
            }
            i += m;
        }
        true
    }

    /// The fixed-point prefix sum, 8 columns per step: quantize, an
    /// inclusive scan in 3 shifted adds (exact: integers), plus the carry.
    ///
    /// Safety: none beyond the features (`range_ok(deltas)` for the
    /// result to mean anything; out of range it is garbage, not UB).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub fn vector_prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        let n = deltas.len().min(cells.len()).min(cov.len());
        let scale = _mm512_set1_pd(SCALE);
        let inv = _mm512_set1_pd(INV_SCALE);
        let zero = _mm512_setzero_si512();
        let mut carry = _mm512_setzero_si512();
        let last = _mm512_set1_epi64(7);
        let mut i = 0;
        while i < n {
            let k = first8(n - i);
            // SAFETY: the mask selects lanes inside [i, n) of each slice.
            let (d, c) = unsafe {
                (
                    _mm512_maskz_loadu_pd(k, deltas.as_ptr().add(i)),
                    _mm512_maskz_loadu_pd(k, cells.as_ptr().add(i)),
                )
            };
            let mut x = quantize8(_mm512_mul_pd(d, scale));
            // lane j += lane j - 1, then j - 2, then j - 4 (zeros shifted in)
            x = _mm512_add_epi64(x, _mm512_alignr_epi64::<7>(x, zero));
            x = _mm512_add_epi64(x, _mm512_alignr_epi64::<6>(x, zero));
            x = _mm512_add_epi64(x, _mm512_alignr_epi64::<4>(x, zero));
            x = _mm512_add_epi64(x, carry);
            let f = _mm512_add_pd(_mm512_mul_pd(_mm512_cvtepi64_pd(x), inv), c);
            // SAFETY: as above.
            unsafe { _mm512_mask_storeu_pd(cov.as_mut_ptr().add(i), k, f) };
            carry = _mm512_permutexvar_epi64(last, x); // masked-off lanes add 0
            i += 8;
        }
        _mm_cvtsi128_si64(_mm512_castsi512_si128(carry)) as f64 * INV_SCALE
    }

    /// The fixed-point prefix sum through the tiles (deltas in range, all
    /// slices of one length).
    ///
    /// Safety: AVX-512 F/BW/VL/DQ, AMX-TILE and AMX-INT8 usable with
    /// permission; `range_ok(deltas)`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub unsafe fn tile_prefix_row(cells: &[f64], deltas: &[f64], cov: &mut [f64]) -> f64 {
        let n = deltas.len();
        debug_assert!(cells.len() == n && cov.len() == n);
        let mut a = Tile([0; 1024]);
        let mut c = Tiles4([0; 4096]);
        let scale = _mm512_set1_pd(SCALE);
        let inv = _mm512_set1_pd(INV_SCALE);
        // SAFETY: the caller guarantees AMX; TRIANGLES is 4 KiB, four tiles.
        let _release = unsafe {
            let r = configure();
            let b = TRIANGLES.0.as_ptr();
            asm!(
                "tileloadd tmm1, [{b0} + {s}*1]",
                "tileloadd tmm2, [{b1} + {s}*1]",
                "tileloadd tmm3, [{b2} + {s}*1]",
                "tileloadd tmm4, [{b3} + {s}*1]",
                b0 = in(reg) b, b1 = in(reg) b.add(1024), b2 = in(reg) b.add(2048),
                b3 = in(reg) b.add(3072), s = in(reg) STRIDE,
                options(nostack, readonly),
            );
            r
        };
        let mut carry = 0i64;
        let mut s0 = 0;
        while s0 < n {
            // Limb split: row 8 b + l of `a` holds byte l of the 64
            // quantized deltas of block b (zeros past the end).
            for blk in 0..2 {
                for g in 0..8 {
                    let i = s0 + 64 * blk + 8 * g;
                    let m = n.saturating_sub(i).min(8);
                    let d = if m == 0 {
                        _mm512_setzero_pd()
                    } else {
                        // SAFETY: the mask selects lanes inside deltas[i..i + m].
                        unsafe { _mm512_maskz_loadu_pd(first8(m), deltas.as_ptr().add(i)) }
                    };
                    let x = quantize8(_mm512_mul_pd(d, scale));
                    for l in 0..8 {
                        let shifted = _mm512_srl_epi64(x, _mm_cvtsi64_si128(8 * l as i64));
                        let bytes = _mm512_cvtepi64_epi8(shifted);
                        let at = (8 * blk + l) * 64 + 8 * g;
                        // SAFETY: at + 8 <= 1024: 8 bytes inside `a`.
                        unsafe {
                            _mm_storel_epi64(a.0.as_mut_ptr().add(at) as *mut __m128i, bytes)
                        };
                    }
                }
            }
            // SAFETY: the caller guarantees AMX; `a` is one tile, `c` four.
            unsafe {
                let cp = c.0.as_mut_ptr();
                asm!(
                    "tileloadd tmm0, [{a} + {s}*1]",
                    "tilezero tmm5",
                    "tdpbusd tmm5, tmm0, tmm1",
                    "tilestored [{c0} + {s}*1], tmm5",
                    "tilezero tmm6",
                    "tdpbusd tmm6, tmm0, tmm2",
                    "tilestored [{c1} + {s}*1], tmm6",
                    "tilezero tmm7",
                    "tdpbusd tmm7, tmm0, tmm3",
                    "tilestored [{c2} + {s}*1], tmm7",
                    "tilezero tmm5",
                    "tdpbusd tmm5, tmm0, tmm4",
                    "tilestored [{c3} + {s}*1], tmm5",
                    a = in(reg) a.0.as_ptr(), s = in(reg) STRIDE,
                    c0 = in(reg) cp, c1 = in(reg) cp.add(1024), c2 = in(reg) cp.add(2048),
                    c3 = in(reg) cp.add(3072),
                    options(nostack),
                );
            }
            // Recombine: P = carry + sum_l (limb-l prefix) << 8 l, 16
            // columns (two vectors of 8 i64) per tile row segment.
            for blk in 0..2 {
                let base = s0 + 64 * blk;
                if base >= n {
                    break;
                }
                let mut last = carry;
                for q in 0..4 {
                    let mut lo = _mm512_set1_epi64(carry);
                    let mut hi = lo;
                    for l in 0..8 {
                        let at = q * 1024 + (8 * blk + l) * 64;
                        // SAFETY: at + 64 <= 4096: one 64-byte row of `c`.
                        let v =
                            unsafe { _mm512_load_si512(c.0.as_ptr().add(at) as *const __m512i) };
                        let cnt = _mm_cvtsi64_si128(8 * l as i64);
                        let vlo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
                        let vhi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(v));
                        lo = _mm512_add_epi64(lo, _mm512_sll_epi64(vlo, cnt));
                        hi = _mm512_add_epi64(hi, _mm512_sll_epi64(vhi, cnt));
                    }
                    for (h, v) in [(0, lo), (8, hi)] {
                        let col = base + 16 * q + h;
                        if col < n {
                            let k = first8(n - col);
                            let f = _mm512_mul_pd(_mm512_cvtepi64_pd(v), inv);
                            // SAFETY: the mask selects lanes inside [col, n).
                            unsafe {
                                let cl = _mm512_maskz_loadu_pd(k, cells.as_ptr().add(col));
                                _mm512_mask_storeu_pd(
                                    cov.as_mut_ptr().add(col),
                                    k,
                                    _mm512_add_pd(f, cl),
                                );
                            }
                        }
                    }
                    if q == 3 {
                        // the prefix at the block's column 63 (zeros past n)
                        last = _mm256_extract_epi64::<3>(_mm512_extracti64x4_epi64::<1>(hi));
                    }
                }
                carry = last;
            }
            s0 += 128;
        }
        carry as f64 * INV_SCALE
    }
}
