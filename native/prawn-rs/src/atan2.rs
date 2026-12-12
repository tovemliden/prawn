//! prawn's atan2: a port of `prawn.backends.reference.atan2`, operation for
//! operation (read its docstring).
//!
//! Circle coverage needs an arctangent, and every backend must compute it
//! bit for bit alike. The C library's `atan2` differs between platforms and
//! cannot run in SIMD lanes, so prawn defines its own (fdlibm's algorithm)
//! with only `+ - * /` and comparisons: IEEE 754 rounds each correctly and
//! Rust never fuses `a * b + c`, so the result is the reference's everywhere.
//! The AVX-512 and AVX2 kernels evaluate the same steps on 8 and 4 lanes
//! (`kernels::avx512::imp::atan2`, `kernels::avx2::imp::atan2`).

// The constants are written with fdlibm's (and the reference's) digits; each
// parses to the same double as its shortest form, so the extra digits only
// make them easy to compare with those sources (some equal std constants
// such as PI: kept as written, the table is fdlibm's).
#![allow(clippy::excessive_precision, clippy::approx_constant)]

/// fdlibm's `atanhi`: atan(0.5), atan(1), atan(1.5), atan(inf), high parts.
pub const ATANHI: [f64; 4] = [
    4.636_476_090_008_060_935_15e-1,
    7.853_981_633_974_482_789_99e-1,
    9.827_937_232_473_290_540_82e-1,
    1.570_796_326_794_896_558_00e0,
];
/// The low parts.
pub const ATANLO: [f64; 4] = [
    2.269_877_745_296_168_709_24e-17,
    3.061_616_997_868_383_017_93e-17,
    1.390_331_103_123_099_845_16e-17,
    6.123_233_995_736_766_035_87e-17,
];
/// The odd polynomial's coefficients.
pub const AT: [f64; 11] = [
    3.333_333_333_333_293_180_27e-1,
    -1.999_999_999_987_648_324_76e-1,
    1.428_571_427_250_346_637_11e-1,
    -1.111_111_040_546_235_578_80e-1,
    9.090_887_133_436_506_561_96e-2,
    -7.691_876_205_044_829_994_95e-2,
    6.661_073_137_387_531_206_69e-2,
    -5.833_570_133_790_573_486_45e-2,
    4.976_877_994_615_932_360_17e-2,
    -3.653_157_274_421_691_552_70e-2,
    1.628_582_011_536_578_236_23e-2,
];
pub const PI: f64 = 3.141_592_653_589_793_116_0;
pub const PI_LO: f64 = 1.224_646_799_147_353_177_2e-16;
/// 2^66: above it atan is pi/2 to double precision.
pub const HUGE: f64 = 73_786_976_294_838_206_464.0;
/// 2^-28: below it atan(x) rounds to x.
pub const TINY: f64 = 3.725_290_298_461_914_062_5e-9;

/// atan(x) for x >= 0 (or NaN).
#[inline]
fn atan_pos(x: f64) -> f64 {
    if x >= HUGE {
        return ATANHI[3] + ATANLO[3];
    }
    let (i, x) = if x < 0.4375 {
        if x < TINY {
            return x;
        }
        (None, x)
    } else if x < 1.1875 {
        if x < 0.6875 {
            (Some(0), (2.0 * x - 1.0) / (2.0 + x))
        } else {
            (Some(1), (x - 1.0) / (x + 1.0))
        }
    } else if x < 2.4375 {
        (Some(2), (x - 1.5) / (1.0 + 1.5 * x))
    } else {
        // also NaN
        (Some(3), -1.0 / x)
    };
    let z = x * x;
    let w = z * z;
    let s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
    let s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
    match i {
        None => x - x * (s1 + s2),
        Some(i) => ATANHI[i] - ((x * (s1 + s2) - ATANLO[i]) - x),
    }
}

/// The angle of `(x, y)` in [-pi, pi]: prawn's definition (see the module).
pub fn atan2(y: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if y > 0.0 {
            ATANHI[3] + ATANLO[3]
        } else if y < 0.0 {
            -(ATANHI[3] + ATANLO[3])
        } else {
            0.0
        };
    }
    let z = atan_pos(y.abs() / x.abs());
    if x > 0.0 {
        return if y < 0.0 { -z } else { z };
    }
    let t = PI - (z - PI_LO);
    if y < 0.0 { -t } else { t }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's golden values (`tests/unit/backends/test_atan2.py`).
    const GOLDEN: [(f64, f64, u64); 12] = [
        (0.3, 0.7, 0x3fd9e9bf3d20dc71),
        (1.0, 1.0, 0x3fe921fb54442d18),
        (2.5, 0.25, 0x3ff789bd2c160054),
        (-0.6, 0.9, 0xbfe2d0ead6066395),
        (1e-12, 3.0, 0x3d5774ccac3d3817),
        (123.456, 0.001, 0x3ff921f2d5ecda27),
        (0.5, 0.5000000001, 0x3fe921fb54366ea8),
        (7.0, 3.0, 0x3ff2a78b84fbf5fc),
        (1.2, 1.0, 0x3fec08aae496efa6),
        (0.42, 1.0, 0x3fd972bcace3f311),
        (-3.0, -4.0, 0xc003fc176b7a8560),
        (5e-324, 1.0, 0x0000000000000001),
    ];

    #[test]
    fn golden_values_match_the_reference() {
        for (y, x, want) in GOLDEN {
            assert_eq!(atan2(y, x).to_bits(), want, "atan2({y}, {x})");
        }
    }

    #[test]
    fn close_to_libm() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..200_000 {
            let y = (next() - 0.5) * 2e3;
            let x = (next() - 0.5) * 2e3;
            let (got, want) = (atan2(y, x), y.atan2(x));
            assert!(
                (got - want).abs() <= 2.0 * f64::EPSILON * want.abs().max(1e-300),
                "{y} {x}"
            );
        }
    }

    #[test]
    fn special_values() {
        assert_eq!(atan2(0.0, 0.0), 0.0);
        assert_eq!(atan2(1.0, 0.0), ATANHI[3] + ATANLO[3]);
        assert_eq!(atan2(-1.0, 0.0), -(ATANHI[3] + ATANLO[3]));
        assert_eq!(atan2(2f64.powi(-30), 1.0), 2f64.powi(-30));
        assert_eq!(atan2(2f64.powi(70), 1.0), ATANHI[3] + ATANLO[3]);
        assert!(atan2(f64::NAN, 1.0).is_nan());
        assert!(atan2(1.0, f64::NAN).is_nan());
    }
}
