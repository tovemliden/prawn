//! The Python extension module `prawn_rs._native`.
//!
//! Every entry point copies what it needs out of the Python buffers while
//! attached to the interpreter (one owned copy per call, never a shared
//! memoryview: DESIGN.md 7.2), validates the copy completely, and renders
//! detached from the interpreter (the GIL is released on GIL builds), so
//! other Python threads run meanwhile. Malformed input raises
//! `prawn.lower.DisplayListError`; nothing panics across the boundary (an
//! internal panic would surface as `RuntimeError`).

use crate::dl::{DisplayList, DlError, Header};
use crate::kernels::Variant;
use crate::render::Options;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// `prawn.lower.DisplayListError(msg)`, or ValueError if prawn is not importable.
fn dl_error(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    let msg = msg.into();
    let made = py
        .import("prawn.lower.displaylist")
        .and_then(|m| m.getattr("DisplayListError"))
        .and_then(|cls| cls.call1((msg.clone(),)));
    match made {
        Ok(exc) => PyErr::from_value(exc),
        Err(_) => PyValueError::new_err(msg),
    }
}

fn from_dl(py: Python<'_>, e: DlError) -> PyErr {
    dl_error(py, e.0)
}

/// Run `f` detached from the interpreter, turning a panic into RuntimeError
/// (a panic must never unwind into CPython; PyO3 would raise its
/// BaseException-derived PanicException, which `except Exception` misses).
fn detached<T: Send>(py: Python<'_>, f: impl FnOnce() -> Result<T, DlError> + Send) -> PyResult<T> {
    match py.detach(|| catch_unwind(AssertUnwindSafe(f))) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(from_dl(py, e)),
        Err(_) => Err(PyRuntimeError::new_err(
            "prawn_rs: internal error (a bug: please report it)",
        )),
    }
}

/// A one-dimensional contiguous buffer of one of `formats` with `itemsize`,
/// as `DisplayList.validate` requires of a section (`_check_section`).
fn checked_buffer(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
    formats: &[&str],
    itemsize: usize,
) -> PyResult<PyUntypedBuffer> {
    let buf = PyUntypedBuffer::get(obj).map_err(|_| {
        dl_error(
            py,
            format!(
                "{name} section is a {}, not a buffer",
                obj.get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_default()
            ),
        )
    })?;
    let raw = buf.format().to_string_lossy();
    let fmt = raw.trim_start_matches(['@', '=', '<']);
    if !formats.contains(&fmt)
        || buf.item_size() != itemsize
        || buf.dimensions() != 1
        || !buf.is_c_contiguous()
    {
        return Err(dl_error(
            py,
            format!(
                "{name} section has element format {raw:?} ({} bytes), expected {:?} ({itemsize} bytes)",
                buf.item_size(),
                formats[0]
            ),
        ));
    }
    Ok(buf)
}

/// Copy a checked buffer into an owned vector of `T` (4- or 1-byte plain data).
fn copy_out<T: Copy + Default>(buf: &PyUntypedBuffer) -> Vec<T> {
    let bytes = buf.len_bytes();
    let n = bytes / std::mem::size_of::<T>();
    let mut out = vec![T::default(); n];
    if n > 0 {
        // SAFETY: the buffer is contiguous with len_bytes bytes (checked by
        // checked_buffer) and stays exported while `buf` lives; `out` has
        // room for exactly n * size_of::<T>() <= len_bytes bytes, and T is
        // plain data valid for every bit pattern (u8, u32, f32).
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.buf_ptr() as *const u8,
                out.as_mut_ptr() as *mut u8,
                n * std::mem::size_of::<T>(),
            );
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn load(
    py: Python<'_>,
    width: f64,
    height: f64,
    background: Option<(u8, u8, u8, u8)>,
    n_ops: &Bound<'_, PyAny>,
    ops: &Bound<'_, PyAny>,
    f32s: &Bound<'_, PyAny>,
    u32s: &Bound<'_, PyAny>,
    u8s: &Bound<'_, PyAny>,
) -> PyResult<DisplayList> {
    // A count that is not a u64 can never equal the number of ops found.
    let n_ops: u64 = n_ops.extract().unwrap_or(u64::MAX);
    let ops = copy_out::<u32>(&checked_buffer(py, ops, "ops", &["I", "L"], 4)?);
    let f32s = copy_out::<f32>(&checked_buffer(py, f32s, "f32", &["f"], 4)?);
    let u32s = copy_out::<u32>(&checked_buffer(py, u32s, "u32", &["I", "L"], 4)?);
    let u8s = copy_out::<u8>(&checked_buffer(py, u8s, "u8", &["B"], 1)?);
    let header = Header {
        width,
        height,
        background: background.map(|(r, g, b, a)| [r, g, b, a]),
        n_ops,
    };
    // Validation is linear; run it detached too (it can be large).
    detached(py, move || DisplayList::new(header, &ops, f32s, u32s, u8s))
}

fn variant(name: &str) -> PyResult<Variant> {
    match Variant::from_name(name) {
        Some(v) if v.supported() => Ok(v),
        Some(_) => Err(PyRuntimeError::new_err(format!(
            "kernel {name:?} is not supported on this CPU"
        ))),
        None => Err(PyValueError::new_err(format!("unknown kernel {name:?}"))),
    }
}

/// Render a validated list onto the target buffer (a writable contiguous
/// bytearray of `4 * width * height` bytes): copy in, render detached, copy back.
fn render_onto(
    py: Python<'_>,
    kernel: Variant,
    dl: DisplayList,
    target: &Bound<'_, PyAny>,
    width: usize,
    height: usize,
    opts: Options,
) -> PyResult<()> {
    let tb = PyUntypedBuffer::get(target)?;
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| PyValueError::new_err("image too large"))?;
    let fmt = tb.format().to_string_lossy();
    if tb.readonly()
        || tb.dimensions() != 1
        || !tb.is_c_contiguous()
        || tb.item_size() != 1
        || fmt.trim_start_matches(['@', '=', '<']) != "B"
        || tb.len_bytes() != expected
    {
        return Err(PyValueError::new_err(format!(
            "target must be a writable contiguous byte buffer of {expected} bytes"
        )));
    }
    let mut pixels = copy_out::<u8>(&tb);
    detached(py, || kernel.render(&dl, &mut pixels, width, height, opts))?;
    // SAFETY: tb is a writable contiguous buffer of exactly expected ==
    // pixels.len() bytes, still exported (so it cannot have been resized).
    unsafe {
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), tb.buf_ptr() as *mut u8, pixels.len());
    }
    drop(tb);
    Ok(())
}

/// render(kernel, width, height, background, n_ops, ops, f32, u32, u8, target,
/// target_width, target_height, antialias, threads)
///
/// Validate the display list given as its header values and four sections,
/// and composite it onto `target`.
#[pyfunction]
#[pyo3(signature = (kernel, width, height, background, n_ops, ops, f32s, u32s, u8s, target, target_width, target_height, antialias = true, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn render(
    py: Python<'_>,
    kernel: &str,
    width: f64,
    height: f64,
    background: Option<(u8, u8, u8, u8)>,
    n_ops: &Bound<'_, PyAny>,
    ops: &Bound<'_, PyAny>,
    f32s: &Bound<'_, PyAny>,
    u32s: &Bound<'_, PyAny>,
    u8s: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    target_width: usize,
    target_height: usize,
    antialias: bool,
    threads: usize,
) -> PyResult<()> {
    let v = variant(kernel)?;
    let dl = load(py, width, height, background, n_ops, ops, f32s, u32s, u8s)?;
    let opts = Options { antialias, threads };
    render_onto(py, v, dl, target, target_width, target_height, opts)
}

/// A new image's pixels, handed to the detached render (raw parts of a
/// bytearray that only `render_new` refers to).
struct Pixels(*mut MaybeUninit<u8>, usize);

// SAFETY: the memory belongs to a bytearray that nothing else can reach
// while `render_new` renders into it (see there).
unsafe impl Send for Pixels {}

/// render_new(kernel, width, height, background, n_ops, ops, f32, u32, u8,
/// image_width, image_height, antialias, threads) -> bytearray
///
/// Validate the display list like `render`, then render it into a new
/// `image_width` x `image_height` RGBA8 bytearray and return it: no zeroed
/// image to allocate first and no copies in or out. The bytearray starts
/// uninitialized, and `render_fresh` writes every byte of it.
#[pyfunction]
#[pyo3(signature = (kernel, width, height, background, n_ops, ops, f32s, u32s, u8s, image_width, image_height, antialias = true, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn render_new<'py>(
    py: Python<'py>,
    kernel: &str,
    width: f64,
    height: f64,
    background: Option<(u8, u8, u8, u8)>,
    n_ops: &Bound<'py, PyAny>,
    ops: &Bound<'py, PyAny>,
    f32s: &Bound<'py, PyAny>,
    u32s: &Bound<'py, PyAny>,
    u8s: &Bound<'py, PyAny>,
    image_width: usize,
    image_height: usize,
    antialias: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyByteArray>> {
    let v = variant(kernel)?;
    let dl = load(py, width, height, background, n_ops, ops, f32s, u32s, u8s)?;
    let len = image_width
        .checked_mul(image_height)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n > 0 && n <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("bad image size"))?;
    // SAFETY: with a NULL source CPython allocates `len` bytes and leaves
    // them uninitialized (a new reference, or NULL with an exception set).
    let obj = unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            ffi::PyByteArray_FromStringAndSize(std::ptr::null(), len as ffi::Py_ssize_t),
        )?
    };
    let image = obj.cast_into::<PyByteArray>()?;
    // SAFETY: `image` is a bytearray of `len` > 0 bytes.
    let ptr = unsafe { ffi::PyByteArray_AsString(image.as_ptr()) } as *mut MaybeUninit<u8>;
    let pixels = Pixels(ptr, len);
    let opts = Options { antialias, threads };
    detached(py, move || {
        let pixels = pixels;
        // SAFETY: the bytearray was created above and only `image` refers
        // to it, held for the whole call: no Python code can read, write or
        // resize it until it is returned, so the detached render has the
        // `len` bytes to itself. They may be uninitialized, which
        // MaybeUninit allows; render_fresh writes every one.
        let buf = unsafe { std::slice::from_raw_parts_mut(pixels.0, pixels.1) };
        v.render_fresh(&dl, buf, image_width, image_height, opts)
    })?;
    Ok(image)
}

/// render_bytes(kernel, data, target, target_width, target_height, antialias, threads):
/// the same for a serialized display list (`DisplayList.to_bytes()`).
#[pyfunction]
#[pyo3(signature = (kernel, data, target, target_width, target_height, antialias = true, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn render_bytes(
    py: Python<'_>,
    kernel: &str,
    data: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    target_width: usize,
    target_height: usize,
    antialias: bool,
    threads: usize,
) -> PyResult<()> {
    let v = variant(kernel)?;
    let dl = parse_bytes(py, data)?;
    let opts = Options { antialias, threads };
    render_onto(py, v, dl, target, target_width, target_height, opts)
}

fn parse_bytes(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<DisplayList> {
    let buf = PyUntypedBuffer::get(data)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("data must be a contiguous buffer"));
    }
    let bytes = copy_out::<u8>(&buf);
    drop(buf);
    detached(py, move || DisplayList::from_bytes(&bytes))
}

/// validate_bytes(data): parse and validate a serialized display list.
#[pyfunction]
fn validate_bytes(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<usize> {
    Ok(parse_bytes(py, data)?.ops.len())
}

/// validate(width, height, background, n_ops, ops, f32, u32, u8): validate the
/// sections as `render` does; returns the number of ops.
#[pyfunction]
#[pyo3(signature = (width, height, background, n_ops, ops, f32s, u32s, u8s))]
#[allow(clippy::too_many_arguments)]
fn validate(
    py: Python<'_>,
    width: f64,
    height: f64,
    background: Option<(u8, u8, u8, u8)>,
    n_ops: &Bound<'_, PyAny>,
    ops: &Bound<'_, PyAny>,
    f32s: &Bound<'_, PyAny>,
    u32s: &Bound<'_, PyAny>,
    u8s: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    Ok(
        load(py, width, height, background, n_ops, ops, f32s, u32s, u8s)?
            .ops
            .len(),
    )
}

/// supported(kernel): whether this CPU (and OS) can run the kernel variant
/// (False for unknown names). For `amx`, the first call asks Linux for the
/// AMX tile-data permission (once per process).
#[pyfunction]
fn supported(kernel: &str) -> bool {
    Variant::from_name(kernel).is_some_and(|v| v.supported())
}

/// unavailable_reason(kernel): why the variant is unsupported, or None.
#[pyfunction]
fn unavailable_reason(kernel: &str) -> Option<String> {
    match Variant::from_name(kernel) {
        Some(v) => v.unavailable_reason(),
        None => Some(format!("unknown kernel {kernel:?}")),
    }
}

/// set_amx_min_cols(n): rows of at least `n` columns use the AMX tiles in
/// the `amx` variant (default 128; 0 = all, a huge value = none); returns
/// the previous value. Process-wide, for benchmarks and tests; it cannot
/// change the output (both paths give the same bits).
#[pyfunction]
fn set_amx_min_cols(n: usize) -> usize {
    crate::kernels::amx::set_min_cols(n)
}

/// kernels(): the kernel variants this CPU can run, best first, then the
/// experimental ones (`amx`; asks for the AMX permission, as
/// `supported("amx")` does).
#[pyfunction]
fn kernels() -> Vec<&'static str> {
    let supported = Variant::ALL.iter().rev().filter(|v| v.supported());
    let (experimental, regular): (Vec<&Variant>, Vec<&Variant>) =
        supported.partition(|v| v.experimental());
    regular
        .into_iter()
        .chain(experimental)
        .map(|v| v.name())
        .collect()
}

/// mask_cache_info(): (entries, bytes, cap) of the process-wide glyph mask
/// cache (`maskcache`; masks kept across renders).
#[pyfunction]
fn mask_cache_info() -> (usize, usize, usize) {
    crate::maskcache::info()
}

/// mask_cache_clear(): drop every cached glyph mask.
#[pyfunction]
fn mask_cache_clear() {
    crate::maskcache::clear()
}

/// set_mask_cache_budget(n): cap the glyph mask cache at `n` bytes (0 turns
/// it off), evicting down to it; returns the previous cap. Process-wide; it
/// cannot change the output.
#[pyfunction]
fn set_mask_cache_budget(n: usize) -> usize {
    crate::maskcache::set_budget(n)
}

/// default_threads(): the number of threads `threads=0` uses.
#[pyfunction]
fn default_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule(gil_used = false)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Detect the kernel variants (and read PRAWN_RS_DISABLE) now, once:
    // renders, which run detached, then never touch the environment. The
    // AMX permission request waits for the first `supported("amx")` (only
    // `rust-amx` asks, so merely importing does not enlarge the process's
    // signal frames); its PRAWN_RS_DISABLE entry is read now.
    for v in Variant::ALL {
        if *v == Variant::Amx {
            crate::kernels::amx::read_env();
        } else {
            v.supported();
        }
    }
    m.add_function(wrap_pyfunction!(render, m)?)?;
    m.add_function(wrap_pyfunction!(render_new, m)?)?;
    m.add_function(wrap_pyfunction!(render_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    m.add_function(wrap_pyfunction!(validate_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(kernels, m)?)?;
    m.add_function(wrap_pyfunction!(supported, m)?)?;
    m.add_function(wrap_pyfunction!(set_amx_min_cols, m)?)?;
    m.add_function(wrap_pyfunction!(unavailable_reason, m)?)?;
    m.add_function(wrap_pyfunction!(default_threads, m)?)?;
    m.add_function(wrap_pyfunction!(mask_cache_info, m)?)?;
    m.add_function(wrap_pyfunction!(mask_cache_clear, m)?)?;
    m.add_function(wrap_pyfunction!(set_mask_cache_budget, m)?)?;
    m.add("FORMAT_VERSION", crate::dl::FORMAT_VERSION)?;
    Ok(())
}
