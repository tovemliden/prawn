//! The renderer: walks a validated display list and paints it (DISPLAYLIST.md 4).
//!
//! The image is cut into horizontal bands that render in parallel (rayon),
//! each on its own rows of the target and with its own layers. Every
//! rasterizer computes a band of rows bit-for-bit as it would compute them
//! in a full-height render (the reference's band invariance), so the output
//! does not depend on the number of bands or threads.
//!
//! Work that every band would repeat (where each polygon item's contours
//! start, and its vertical extent) is done once up front, so a band skips
//! items outside its rows in O(1).

use crate::circle;
use crate::dl::{DisplayList, DlError, Join, Op};
use crate::glyphs::{self, GlyphPrep, GlyphScratch, Masks};
use crate::kernels::{Kernels, Paint};
use crate::rect;
use crate::scanline::PolyScratch;
use crate::stroke::{Pieces, ROUND_TOLERANCE, StrokeStyle};
use crate::surface::{BBox, PaintSink};
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Explicit thread counts above this share one pool of this size.
pub const MAX_THREADS: usize = 256;

/// Render settings.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub antialias: bool,
    /// Worker threads: 0 = rayon's default (one per core), 1 = the calling thread only.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            antialias: true,
            threads: 0,
        }
    }
}

/// Where an item's data starts, and its vertical extent (for band culling).
#[derive(Debug, Clone, Copy)]
struct Item {
    contour: usize, // index of its first contour in contour_counts (FillPolygons)
    vertex: usize,  // index of its first vertex in xy
    n: usize,       // contours (FillPolygons) or vertices (Polylines)
    y_min: f64,
    y_max: f64,
}

enum Prepared {
    None,
    Items(Vec<Item>),
    Glyphs(GlyphPrep),
}

fn y_bounds(xy: &[f32]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for p in xy.as_chunks::<2>().0 {
        let y = p[1] as f64;
        lo = lo.min(y);
        hi = hi.max(y);
    }
    (lo, hi)
}

/// Per op, what every band would otherwise repeat; and the render's glyph masks.
fn prepare<K: Kernels>(
    k: &K,
    dl: &DisplayList,
    width: usize,
    height: usize,
    aa: bool,
    parallel: bool,
) -> (Vec<Prepared>, Masks) {
    let has_glyphs = dl.ops.iter().any(|op| matches!(op, Op::Glyphs(_)));
    let (mut glyph_preps, masks) = if has_glyphs {
        glyphs::prepare(k, dl, width, height, aa, parallel)
    } else {
        (Vec::new(), Masks::default())
    };
    let prep = dl
        .ops
        .iter()
        .enumerate()
        .map(|(i, op)| match op {
            Op::FillPolygons(f) => {
                let ic = f.item_contours.of(&dl.u32s);
                let cc = f.contour_counts.of(&dl.u32s);
                let mut items = Vec::with_capacity(f.n_items);
                let (mut k, mut v) = (0usize, 0usize);
                for &nc in ic {
                    let nc = nc as usize;
                    let nv: usize = cc[k..k + nc].iter().map(|&c| c as usize).sum();
                    items.push(Item {
                        contour: k,
                        vertex: v,
                        n: nc,
                        y_min: 0.0,
                        y_max: 0.0,
                    });
                    k += nc;
                    v += nv;
                }
                let xy = f.xy.of(&dl.f32s);
                let ends: Vec<usize> = items
                    .iter()
                    .skip(1)
                    .map(|it| it.vertex)
                    .chain(std::iter::once(xy.len() / 2))
                    .collect();
                let bounds = |(it, end): (&mut Item, usize)| {
                    (it.y_min, it.y_max) = y_bounds(&xy[2 * it.vertex..2 * end]);
                };
                if parallel {
                    items.par_iter_mut().zip(ends).for_each(bounds);
                } else {
                    items.iter_mut().zip(ends).for_each(bounds);
                }
                Prepared::Items(items)
            }
            Op::Polylines(p) => {
                let counts = p.counts.of(&dl.u32s);
                let xy = p.xy.of(&dl.f32s);
                let mut items = Vec::with_capacity(p.n);
                let mut v = 0usize;
                for &c in counts {
                    let c = c as usize;
                    let (y_min, y_max) = y_bounds(&xy[2 * v..2 * (v + c)]);
                    items.push(Item {
                        contour: 0,
                        vertex: v,
                        n: c,
                        y_min,
                        y_max,
                    });
                    v += c;
                }
                Prepared::Items(items)
            }
            Op::Glyphs(_) => match glyph_preps[i].take() {
                Some(g) => Prepared::Glyphs(g),
                None => Prepared::None,
            },
            _ => Prepared::None,
        })
        .collect();
    (prep, masks)
}

#[derive(Clone, Copy)]
struct Geom {
    width: i64,
    y_lo: i64,
    y_hi: i64,
}

impl Geom {
    fn sink<'a, K: Kernels>(
        self,
        k: &'a K,
        buf: &'a mut [u8],
        bbox: &'a mut BBox,
        rgba: [u8; 4],
    ) -> PaintSink<'a, K> {
        PaintSink {
            kernels: k,
            buf,
            width: self.width,
            y_lo: self.y_lo,
            y_hi: self.y_hi,
            bbox,
            paint: Paint::new(rgba),
        }
    }
}

struct Layer {
    buf: Vec<u8>,
    bbox: BBox,
    opacity: f64,
}

/// Per-band state: scratch buffers reused across items.
struct Band {
    poly: PolyScratch,
    pieces: Pieces,
    glyphs: GlyphScratch,
}

impl Band {
    fn new() -> Band {
        Band {
            poly: PolyScratch::new(),
            pieces: Pieces::default(),
            glyphs: GlyphScratch::default(),
        }
    }
}

/// Render `dl` onto `target` (premultiplied RGBA8, `width` x `height`).
pub fn render<K: Kernels>(
    k: &K,
    dl: &DisplayList,
    target: &mut [u8],
    width: usize,
    height: usize,
    opts: Options,
) -> Result<(), DlError> {
    // SAFETY: MaybeUninit<u8> has u8's layout, and Init::Keep only ever
    // writes initialized bytes through this view.
    let t = unsafe { &mut *(target as *mut [u8] as *mut [MaybeUninit<u8>]) };
    render_into(k, dl, t, width, height, opts, false)
}

/// Render `dl` into `target`, a new image whose bytes are uninitialized:
/// every byte is written (never read first), giving exactly what `render`
/// gives on a zeroed buffer. Each band is initialized just before its ops
/// run, so the image is written once, while its band is in cache; an
/// opaque background that covers the whole image is written directly.
pub fn render_fresh<K: Kernels>(
    k: &K,
    dl: &DisplayList,
    target: &mut [MaybeUninit<u8>],
    width: usize,
    height: usize,
    opts: Options,
) -> Result<(), DlError> {
    render_into(k, dl, target, width, height, opts, true)
}

/// How a band's memory is set up before its ops run.
#[derive(Clone, Copy)]
enum Init {
    /// Initialized by the caller (`render`): leave it.
    Keep,
    /// Transparent black, the start of a new image.
    Zero,
    /// An opaque background covering the whole image: the result of
    /// painting it on a new image, so its op is skipped.
    Solid([u8; 4]),
}

/// Initialize `buf` per `init` and view it as bytes.
fn init_band(buf: &mut [MaybeUninit<u8>], init: Init) -> &mut [u8] {
    match init {
        Init::Keep => {}
        Init::Zero => buf.fill(MaybeUninit::new(0)),
        Init::Solid(px) if px.iter().all(|&b| b == px[0]) => buf.fill(MaybeUninit::new(px[0])),
        Init::Solid(px) => {
            let px = px.map(MaybeUninit::new);
            for c in buf.as_chunks_mut::<4>().0 {
                *c = px;
            }
        }
    }
    // SAFETY: Keep: the caller's buffer was initialized (it came from a
    // &mut [u8] in `render`); Zero and Solid wrote every byte (bands are
    // whole rows, a multiple of 4 bytes long).
    unsafe { &mut *(buf as *mut [MaybeUninit<u8>] as *mut [u8]) }
}

fn render_into<K: Kernels>(
    k: &K,
    dl: &DisplayList,
    target: &mut [MaybeUninit<u8>],
    width: usize,
    height: usize,
    opts: Options,
    fresh: bool,
) -> Result<(), DlError> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| DlError("image too large".into()))?;
    if target.len() != expected {
        return Err(DlError(format!(
            "target has {} bytes, expected {expected} for {width} x {height} RGBA8",
            target.len()
        )));
    }
    if width == 0 || height == 0 {
        return Ok(());
    }
    if width > i32::MAX as usize || height > i32::MAX as usize {
        return Err(DlError("image too large".into()));
    }
    let init = match dl.header.background {
        _ if !fresh => Init::Keep,
        // Opaque and covering every pixel completely (the document is at
        // least as large as the image): painting it on a new image gives
        // exactly the background color everywhere.
        Some(bg)
            if bg[3] == 255
                && dl.header.width >= width as f64
                && dl.header.height >= height as f64 =>
        {
            Init::Solid(bg)
        }
        _ => Init::Zero,
    };
    let paint_background = !matches!(init, Init::Solid(_));
    let stride = 4 * width;
    if opts.threads == 1 {
        // On the calling thread only: one band, no rayon.
        let (prep, masks) = prepare(k, dl, width, height, opts.antialias, false);
        let mut band = Band::new();
        let buf = init_band(target, init);
        run_band(
            k,
            dl,
            &prep,
            &masks,
            buf,
            width,
            0,
            height,
            opts.antialias,
            paint_background,
            &mut band,
        );
        return Ok(());
    }
    let pool = pool(opts.threads.min(MAX_THREADS));
    let n_threads = match &pool {
        Some(p) => p.current_num_threads(),
        None => rayon::current_num_threads(),
    };
    // Item bounds in parallel only when there are many items: below that a
    // pool round trip costs more than the work.
    let parallel_prep = dl.ops.iter().any(|op| match op {
        Op::FillPolygons(f) => f.n_items >= PARALLEL_PREP_ITEMS,
        Op::Glyphs(g) => g.n_glyphs >= PARALLEL_PREP_GLYPHS,
        _ => false,
    });
    let aa = opts.antialias;
    let (prep, masks) = match (&pool, parallel_prep) {
        (_, false) => prepare(k, dl, width, height, aa, false),
        (Some(p), true) => p.install(|| prepare(k, dl, width, height, aa, true)),
        (None, true) => prepare(k, dl, width, height, aa, true),
    };
    // A few bands per thread for balance; at least 8 rows each.
    let n_bands = (n_threads * 4).min(height.div_ceil(8)).max(1);
    let rows = height.div_ceil(n_bands);
    // Bands are claimed in order from a shared counter by the calling thread
    // and by up to `n_threads - 1` pool workers. The caller starts at once,
    // so a small image is not delayed by workers waking up: a worker that
    // arrives late finds no band left and returns.
    let bands: Vec<Mutex<Option<&mut [MaybeUninit<u8>]>>> = target
        .chunks_mut(rows * stride)
        .map(|b| Mutex::new(Some(b)))
        .collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let b = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = bands.get(b) else { return };
            let Some(buf) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                continue;
            };
            let lo = b * rows;
            let hi = lo + buf.len() / stride;
            let buf = init_band(buf, init);
            let mut band = Band::new();
            run_band(
                k,
                dl,
                &prep,
                &masks,
                buf,
                width,
                lo,
                hi,
                opts.antialias,
                paint_background,
                &mut band,
            );
        }
    };
    let helpers = n_threads.min(bands.len()).saturating_sub(1);
    let work = &work;
    match &pool {
        Some(p) => p.in_place_scope(|s| {
            (0..helpers).for_each(|_| s.spawn(move |_| work()));
            work();
        }),
        None => rayon::in_place_scope(|s| {
            (0..helpers).for_each(|_| s.spawn(move |_| work()));
            work();
        }),
    }
    Ok(())
}

/// `FillPolygons` ops with at least this many items get their item bounds
/// computed in parallel.
const PARALLEL_PREP_ITEMS: usize = 4096;

/// `Glyphs` ops with at least this many glyphs get their masks computed in
/// parallel.
const PARALLEL_PREP_GLYPHS: usize = 64;

/// A cached rayon pool per explicit thread count (None for 0 or 1, or if
/// the threads cannot be started: then the global pool is used).
fn pool(n: usize) -> Option<Arc<rayon::ThreadPool>> {
    type Pools = Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>>;
    static POOLS: OnceLock<Pools> = OnceLock::new();
    if n <= 1 {
        return None;
    }
    let pools = POOLS.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = pools.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, p)) = guard.iter().find(|(m, _)| *m == n) {
        return Some(p.clone());
    }
    let p = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("prawn-rs-{i}"))
            .build()
            .ok()?,
    );
    guard.push((n, p.clone()));
    Some(p)
}

/// The surface ops paint on: the innermost layer, or the band itself.
/// Layers get their memory when first painted on, so nested layers that
/// stay empty (in this band) cost nothing.
fn current<'a>(
    base: &'a mut [u8],
    base_bbox: &'a mut BBox,
    stack: &'a mut [Layer],
) -> (&'a mut [u8], &'a mut BBox) {
    match stack.last_mut() {
        Some(l) => {
            if l.buf.is_empty() {
                // Zeroed lazily by the allocator (calloc): only the pages a
                // layer is painted on get touched, so 1024 nested layers
                // that each paint a little cost little (tests/memory.rs).
                l.buf = vec![0u8; base.len()];
            }
            (&mut l.buf, &mut l.bbox)
        }
        None => (base, base_bbox),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_band<K: Kernels>(
    k: &K,
    dl: &DisplayList,
    prep: &[Prepared],
    masks: &Masks,
    buf: &mut [u8],
    width: usize,
    lo: usize,
    hi: usize,
    aa: bool,
    paint_background: bool,
    band: &mut Band,
) {
    let (w, lo_i, hi_i) = (width as i64, lo as i64, hi as i64);
    let mut base_bbox = BBox::empty();
    let mut stack: Vec<Layer> = Vec::new();
    let geom = Geom {
        width: w,
        y_lo: lo_i,
        y_hi: hi_i,
    };
    if let Some(bg) = dl.header.background.filter(|_| paint_background) {
        let mut s = geom.sink(k, &mut *buf, &mut base_bbox, bg);
        rect::fill_rect(&mut s, 0.0, 0.0, dl.header.width, dl.header.height, aa);
    }
    let (f32s, u32s, u8s) = (&dl.f32s, &dl.u32s, &dl.u8s);
    let (flo, fhi, fw) = (lo as f64, hi as f64, width as f64);
    for (op, pre) in dl.ops.iter().zip(prep) {
        match op {
            Op::LayerBegin { opacity } => stack.push(Layer {
                buf: Vec::new(),
                bbox: BBox::empty(),
                opacity: *opacity,
            }),
            Op::LayerEnd => {
                let Some(layer) = stack.pop() else { continue };
                if layer.bbox.is_empty() || layer.opacity <= 0.0 {
                    continue;
                }
                let (dst, dst_bbox) = current(buf, &mut base_bbox, &mut stack);
                composite(k, dst, dst_bbox, &layer, width, lo_i);
            }
            Op::FillPolygons(f) => {
                let Prepared::Items(items) = pre else {
                    continue;
                };
                let colors = f.colors.of(u8s);
                let rules = f.rules.of(u8s);
                let cc = f.contour_counts.of(u32s);
                let xy = f.xy.of(f32s);
                for (i, it) in items.iter().enumerate() {
                    if colors[4 * i + 3] == 0 || it.y_max <= flo || it.y_min >= fhi {
                        continue;
                    }
                    let poly = &mut band.poly;
                    poly.begin();
                    let mut v = it.vertex;
                    for &n in &cc[it.contour..it.contour + it.n] {
                        let n = n as usize;
                        poly.add_contour_f32(&xy[2 * v..2 * (v + n)], fw, flo, fhi);
                        v += n;
                    }
                    let rgba = [
                        colors[4 * i],
                        colors[4 * i + 1],
                        colors[4 * i + 2],
                        colors[4 * i + 3],
                    ];
                    let (cb, cbb) = current(buf, &mut base_bbox, &mut stack);
                    let mut s = geom.sink(k, cb, cbb, rgba);
                    poly.fill(&mut s, k, rules[i] == 1, aa);
                }
            }
            Op::Circles(c) => {
                let (cx, cy, r) = (c.cx.of(f32s), c.cy.of(f32s), c.r.of(f32s));
                let hw = c.stroke_width / 2.0;
                let reach = hw.max(0.0);
                for i in 0..c.n {
                    let (x, y, rr) = (cx[i] as f64, cy[i] as f64, r[i] as f64);
                    if y + rr + reach < flo - 1.0 || y - rr - reach > fhi + 1.0 {
                        continue;
                    }
                    let (cb, cbb) = current(buf, &mut base_bbox, &mut stack);
                    if let Some(fc) = c.fill.color(u8s, i)
                        && fc[3] != 0
                        && rr > 0.0
                    {
                        circle::fill_disc(
                            &mut geom.sink(k, &mut *cb, &mut *cbb, fc),
                            k,
                            x,
                            y,
                            rr,
                            aa,
                        );
                    }
                    if let Some(sc) = c.stroke.color(u8s, i)
                        && sc[3] != 0
                        && hw > 0.0
                    {
                        circle::fill_ring(
                            &mut geom.sink(k, cb, cbb, sc),
                            k,
                            x,
                            y,
                            rr - hw,
                            rr + hw,
                            aa,
                        );
                    }
                }
            }
            Op::Rects(rc) => {
                let (xs, ys, ws, hs) = (rc.x.of(f32s), rc.y.of(f32s), rc.w.of(f32s), rc.h.of(f32s));
                let (hx, hy) = (rc.stroke_wx / 2.0, rc.stroke_wy / 2.0);
                for i in 0..rc.n {
                    let (x, y, wd, ht) = (xs[i] as f64, ys[i] as f64, ws[i] as f64, hs[i] as f64);
                    if y + ht + hy < flo - 1.0 || y - hy > fhi + 1.0 {
                        continue;
                    }
                    let (cb, cbb) = current(buf, &mut base_bbox, &mut stack);
                    if let Some(fc) = rc.fill.color(u8s, i)
                        && fc[3] != 0
                    {
                        let mut s = geom.sink(k, &mut *cb, &mut *cbb, fc);
                        rect::fill_rect(&mut s, x, y, x + wd, y + ht, aa);
                    }
                    if let Some(sc) = rc.stroke.color(u8s, i)
                        && sc[3] != 0
                        && (hx > 0.0 || hy > 0.0)
                    {
                        rect::fill_frame(
                            &mut geom.sink(k, cb, cbb, sc),
                            (x - hx, y - hy, x + wd + hx, y + ht + hy),
                            Some((x + hx, y + hy, x + wd - hx, y + ht - hy)),
                            aa,
                        );
                    }
                }
            }
            Op::Lines(l) => {
                let st = StrokeStyle {
                    half_width: l.width / 2.0,
                    cap: l.cap,
                    join: Join::Miter,
                    miter_limit: 4.0,
                    ux: l.ux,
                    uy: l.uy,
                    tol: ROUND_TOLERANCE,
                };
                if l.stroke.is_none() || !(st.half_width > 0.0) {
                    continue;
                }
                let reach = st.half_width * 1.5;
                let (x1, y1, x2, y2) = (l.x1.of(f32s), l.y1.of(f32s), l.x2.of(f32s), l.y2.of(f32s));
                for i in 0..l.n {
                    let Some(sc) = l.stroke.color(u8s, i) else {
                        continue;
                    };
                    let (ya, yb) = (y1[i] as f64, y2[i] as f64);
                    if sc[3] == 0 || ya.max(yb) + reach < flo || ya.min(yb) - reach > fhi {
                        continue;
                    }
                    let pts = [(x1[i] as f64, ya), (x2[i] as f64, yb)];
                    if stroke_edges(band, pts.into_iter(), &st, fw, flo, fhi) {
                        let (cb, cbb) = current(buf, &mut base_bbox, &mut stack);
                        band.poly.fill(&mut geom.sink(k, cb, cbb, sc), k, false, aa);
                    }
                }
            }
            Op::Glyphs(g) => {
                let Prepared::Glyphs(gp) = pre else {
                    continue;
                };
                for (i, lab) in gp.labels.iter().enumerate() {
                    if lab.is_empty() || lab.y1 <= lo_i || lab.y0 >= hi_i {
                        continue;
                    }
                    let Some(rgba) = g.colors.color(u8s, i) else {
                        continue;
                    };
                    let (cb, cbb) = current(buf, &mut base_bbox, &mut stack);
                    glyphs::draw_label(
                        k,
                        &mut geom.sink(k, cb, cbb, rgba),
                        dl,
                        g,
                        gp,
                        masks,
                        lab,
                        &mut band.poly,
                        &mut band.glyphs,
                        aa,
                    );
                }
            }
            Op::Polylines(p) => {
                let Prepared::Items(items) = pre else {
                    continue;
                };
                let st = StrokeStyle {
                    half_width: p.width / 2.0,
                    cap: p.cap,
                    join: p.join,
                    miter_limit: p.miter_limit,
                    ux: p.ux,
                    uy: p.uy,
                    tol: ROUND_TOLERANCE,
                };
                if p.stroke.is_none() || !(st.half_width > 0.0) {
                    continue;
                }
                let reach = st.half_width
                    * if p.join == Join::Miter {
                        p.miter_limit.max(1.5)
                    } else {
                        1.5
                    };
                let xy = p.xy.of(f32s);
                for (i, it) in items.iter().enumerate() {
                    let Some(sc) = p.stroke.color(u8s, i) else {
                        continue;
                    };
                    if sc[3] == 0 || it.n < 2 || it.y_max + reach < flo || it.y_min - reach > fhi {
                        continue;
                    }
                    let pts = xy[2 * it.vertex..2 * (it.vertex + it.n)]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|q| (q[0] as f64, q[1] as f64));
                    if stroke_edges(band, pts, &st, fw, flo, fhi) {
                        let (cb, cbb) = current(buf, &mut base_bbox, &mut stack);
                        band.poly.fill(&mut geom.sink(k, cb, cbb, sc), k, false, aa);
                    }
                }
            }
        }
    }
}

/// Stroke one path into pieces and load their edges; false if nothing to fill.
fn stroke_edges(
    band: &mut Band,
    pts: impl Iterator<Item = (f64, f64)>,
    st: &StrokeStyle,
    width: f64,
    y_lo: f64,
    y_hi: f64,
) -> bool {
    band.pieces.clear();
    band.pieces.stroke_open(pts, st);
    band.poly.begin();
    for piece in band.pieces.iter() {
        band.poly.add_contour_f64(piece, width, y_lo, y_hi);
    }
    band.poly.n_edges() > 0
}

fn composite<K: Kernels>(
    k: &K,
    dst: &mut [u8],
    dst_bbox: &mut BBox,
    layer: &Layer,
    width: usize,
    base: i64,
) {
    let b = layer.bbox;
    if b.is_empty() || layer.opacity <= 0.0 {
        return;
    }
    let stride = 4 * width;
    for y in b.y_min..b.y_max {
        let row = (y - base) as usize * stride;
        let (x0, x1) = (row + 4 * b.x_min as usize, row + 4 * b.x_max as usize);
        k.composite_span(&mut dst[x0..x1], &layer.buf[x0..x1], layer.opacity);
    }
    dst_bbox.mark(b.y_min, b.x_min, b.x_max);
    dst_bbox.mark(b.y_max - 1, b.x_min, b.x_max);
}
