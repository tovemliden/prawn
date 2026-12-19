//! The `Glyphs` op (DISPLAYLIST.md 4, "Glyphs"): labels of glyph masks.
//!
//! A glyph's mask is the coverage of its outline, shifted by its subpixel
//! offset `(fx, fy)` (vertices `u + fx`, `v + fy` in float64), filled by the
//! polygon rasterizer (`scanline`) on a `w x h` canvas of its own, each value
//! snapped as a paint would snap it (at most `COVERAGE_EPS`: 0; within it of
//! 1: 1). So a mask is the same wherever the glyph is, and every backend
//! that fills polygons like the reference computes the same values. A label
//! paints the float64 sum of its glyphs' masks at each pixel, in glyph
//! order starting from 0.0, clamped to 1, blended once.
//!
//! Masks are gathered once per render ([`prepare`]) for every distinct
//! (outline table, outline, subpixel offset, fill rule) a glyph on the
//! canvas uses, up to [`MASK_BUDGET`] bytes: taken from the cross-render
//! cache ([`crate::maskcache`], keyed by the outline's content) where an
//! earlier render left them, else computed in parallel and added to it.
//! Beyond the budget a band computes the rest when it needs them, and drops
//! them after use. Bands
//! only read the cache, so it needs no locking. A band accumulates a label
//! in strips of at most [`STRIP_VALUES`] pixels, so its memory is bounded
//! whatever the label's extent.

use crate::dl::{DisplayList, Glyphs};
use crate::kernels::Kernels;
use crate::kernels::scalar::{COVERAGE_EPS, snap};
use crate::maskcache::{self, OutlineRef, Request};
use crate::scanline::PolyScratch;
use crate::surface::SpanSink;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Bytes of masks a render caches (float64 values).
pub const MASK_BUDGET: usize = 64 << 20;

/// Pixels of one strip of a label's accumulation buffer.
pub const STRIP_VALUES: usize = 1 << 16;

/// No mask: the glyph is off the canvas, or its outline has no contours.
pub const NO_MASK: u32 = u32::MAX;
/// A mask not in the cache (over the budget): computed where it is used.
pub const UNCACHED: u32 = u32::MAX - 1;

/// Masks computed per parallel task (below this, one thread computes them).
const PARALLEL_MASKS: usize = 16;

/// One glyph mask: `w x h` coverage values, row by row.
#[derive(Debug, Clone, Default)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub cov: Vec<f64>,
}

/// A label's glyphs and the pixels their masks cover (unclipped; empty if
/// it paints nothing: no visible glyph, or a transparent color).
#[derive(Debug, Clone, Copy)]
pub struct Label {
    pub first: usize,
    pub n: usize,
    pub x0: i64,
    pub x1: i64,
    pub y0: i64,
    pub y1: i64,
}

impl Label {
    pub fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }
}

/// What a band needs to draw one Glyphs op.
#[derive(Debug, Clone, Default)]
pub struct GlyphPrep {
    pub labels: Vec<Label>,
    /// Per glyph: an index into [`Masks::masks`], [`NO_MASK`] or [`UNCACHED`].
    pub mask_of: Vec<u32>,
    /// Index of the op's outline table in [`Masks::starts`].
    pub table: usize,
}

/// The masks of a render, and where each outline table's outlines start.
#[derive(Debug, Default)]
pub struct Masks {
    pub masks: Vec<Arc<Mask>>,
    /// Per distinct outline table: (first contour, first vertex) of every outline.
    pub starts: Vec<Vec<(usize, usize)>>,
}

/// A multiply-rotate hasher for the small integer keys of the mask index
/// (std's SipHash costs more than the lookups it serves).
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

type Index<K> = HashMap<K, u32, BuildHasherDefault<KeyHasher>>;

/// A mask to compute: op, outline, subpixel offset.
type Job = (usize, usize, u32);

/// (first contour, first vertex) of every outline of `op`'s table.
fn outline_starts(dl: &DisplayList, op: &Glyphs) -> Vec<(usize, usize)> {
    let cc = op.contour_counts.of(&dl.u32s);
    let mut out = Vec::with_capacity(op.n_outlines);
    let (mut k, mut v) = (0usize, 0usize);
    for o in 0..op.n_outlines {
        out.push((k, v));
        let nc = op.mask_size(&dl.u32s, o).2;
        v += cc[k..k + nc].iter().map(|&c| c as usize).sum::<usize>();
        k += nc;
    }
    out
}

/// Index every glyph of every Glyphs op on a `width x height` canvas, and
/// compute the masks the cache can hold (in parallel if `parallel`).
/// Returns, per op, its [`GlyphPrep`] (None for other ops).
pub fn prepare<K: Kernels>(
    k: &K,
    dl: &DisplayList,
    width: usize,
    height: usize,
    aa: bool,
    parallel: bool,
) -> (Vec<Option<GlyphPrep>>, Masks) {
    let u32s = &dl.u32s;
    let (wi, hi) = (width as i64, height as i64);
    let mut tables: Index<[u32; 6]> = Index::default();
    let mut starts: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut index: Index<(u32, u32, u32)> = Index::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut bytes = 0usize;
    let mut preps = Vec::with_capacity(dl.ops.len());
    for (oi, op) in dl.ops.iter().enumerate() {
        let crate::dl::Op::Glyphs(g) = op else {
            preps.push(None);
            continue;
        };
        let table = *tables.entry(g.table).or_insert_with(|| {
            starts.push(outline_starts(dl, g));
            (starts.len() - 1) as u32
        });
        let mut prep = GlyphPrep {
            labels: Vec::with_capacity(g.n_labels),
            mask_of: vec![NO_MASK; g.n_glyphs],
            table: table as usize,
        };
        let counts = g.label_glyphs.of(u32s);
        let mut first = 0usize;
        for (i, &n) in counts.iter().enumerate() {
            let n = n as usize;
            let mut lab = Label {
                first,
                n,
                x0: i64::MAX,
                x1: i64::MIN,
                y0: i64::MAX,
                y1: i64::MIN,
            };
            let visible = g.colors.color(&dl.u8s, i).is_some_and(|c| c[3] != 0);
            let slots = if visible {
                &mut prep.mask_of[first..first + n]
            } else {
                &mut [][..]
            };
            for (j, slot) in (first..).zip(slots.iter_mut()) {
                let o = g.outline(u32s, j);
                let (w, h, nc) = g.mask_size(u32s, o);
                let (x16, y16) = (g.x16(u32s, j), g.y16(u32s, j));
                let (gx, gy) = ((x16 >> 4) as i64, (y16 >> 4) as i64);
                if nc == 0 || gx >= wi || gx + w as i64 <= 0 || gy >= hi || gy + h as i64 <= 0 {
                    continue;
                }
                let sub = (x16 & 15) as u32 | ((y16 & 15) as u32) << 4;
                let key = (table, o as u32, sub << 1 | g.evenodd as u32);
                let m = *index.entry(key).or_insert_with(|| {
                    if bytes + 8 * w * h <= MASK_BUDGET {
                        bytes += 8 * w * h;
                        jobs.push((oi, o, sub));
                        (jobs.len() - 1) as u32
                    } else {
                        UNCACHED
                    }
                });
                *slot = m;
                lab.x0 = lab.x0.min(gx);
                lab.x1 = lab.x1.max(gx + w as i64);
                lab.y0 = lab.y0.min(gy);
                lab.y1 = lab.y1.max(gy + h as i64);
            }
            prep.labels.push(lab);
            first += n;
        }
        preps.push(Some(prep));
    }
    // the masks earlier renders left in the cross-render cache
    let mut outlines: Index<(u32, u32)> = Index::default();
    let mut refs: Vec<(OutlineRef<'_>, u64)> = Vec::new();
    let requests: Vec<Request<'_>> = jobs
        .iter()
        .map(|&(oi, o, sub)| {
            let crate::dl::Op::Glyphs(g) = &dl.ops[oi] else {
                unreachable!("jobs name Glyphs ops")
            };
            let t = preps[oi].as_ref().map_or(0, |p| p.table);
            let i = *outlines.entry((t as u32, o as u32)).or_insert_with(|| {
                let r = outline_ref(dl, g, starts[t][o], o);
                refs.push((r, r.hash()));
                (refs.len() - 1) as u32
            });
            let (outline, outline_hash) = refs[i as usize];
            Request {
                outline,
                outline_hash,
                flags: maskcache::flags(sub, g.evenodd, aa),
            }
        })
        .collect();
    let mut found = maskcache::lookup(&requests);
    let missing: Vec<usize> = (0..jobs.len()).filter(|&i| found[i].is_none()).collect();
    let compute = |poly: &mut PolyScratch, &i: &usize| {
        let (oi, o, sub) = jobs[i];
        let crate::dl::Op::Glyphs(g) = &dl.ops[oi] else {
            unreachable!("jobs name Glyphs ops")
        };
        let t = preps[oi].as_ref().map_or(0, |p| p.table);
        Arc::new(mask(k, poly, dl, g, starts[t][o], o, sub, aa))
    };
    let computed: Vec<Arc<Mask>> = if parallel && missing.len() >= PARALLEL_MASKS {
        missing
            .par_iter()
            .with_min_len(PARALLEL_MASKS / 4)
            .map_init(PolyScratch::new, compute)
            .collect()
    } else {
        let mut poly = PolyScratch::new();
        missing.iter().map(|i| compute(&mut poly, i)).collect()
    };
    let added: Vec<(Request<'_>, Arc<Mask>)> = missing
        .iter()
        .zip(&computed)
        .map(|(&i, m)| (requests[i], m.clone()))
        .collect();
    maskcache::insert(&added);
    for (&i, m) in missing.iter().zip(computed) {
        found[i] = Some(m);
    }
    let masks = found
        .into_iter()
        .map(|m| m.expect("every mask is found or computed"))
        .collect();
    (preps, Masks { masks, starts })
}

/// Outline `o` of `op` (starting at `start`) as a cache key.
fn outline_ref<'a>(
    dl: &'a DisplayList,
    op: &Glyphs,
    start: (usize, usize),
    o: usize,
) -> OutlineRef<'a> {
    let (w, h, nc) = op.mask_size(&dl.u32s, o);
    let cc = op.contour_counts.of(&dl.u32s);
    let (c0, v0) = start;
    let counts = &cc[c0..c0 + nc];
    let nv: usize = counts.iter().map(|&c| c as usize).sum();
    OutlineRef {
        w,
        h,
        counts,
        xy: &op.xy.of(&dl.f32s)[2 * v0..2 * (v0 + nv)],
    }
}

/// Receives a mask's coverage (raw), storing each value snapped.
struct MaskSink<'a> {
    w: usize,
    h: usize,
    cov: &'a mut [f64],
}

impl SpanSink for MaskSink<'_> {
    fn width(&self) -> i64 {
        self.w as i64
    }
    fn y_lo(&self) -> i64 {
        0
    }
    fn y_hi(&self) -> i64 {
        self.h as i64
    }
    fn span(&mut self, y: i64, x0: i64, x1: i64, coverage: f64) {
        if coverage <= COVERAGE_EPS || x1 <= x0 {
            return;
        }
        let o = y as usize * self.w;
        self.cov[o + x0 as usize..o + x1 as usize].fill(snap(coverage));
    }
    fn row(&mut self, y: i64, x0: i64, cov: &[f64]) {
        let o = y as usize * self.w + x0 as usize;
        for (d, &c) in self.cov[o..o + cov.len()].iter_mut().zip(cov) {
            *d = if c > COVERAGE_EPS { snap(c) } else { 0.0 };
        }
    }
}

/// The mask of outline `o` of `op` at subpixel offset `sub` (`fx = (sub &
/// 15) / 16`, `fy = (sub >> 4) / 16`).
#[allow(clippy::too_many_arguments)]
pub fn mask<K: Kernels>(
    k: &K,
    poly: &mut PolyScratch,
    dl: &DisplayList,
    op: &Glyphs,
    start: (usize, usize),
    o: usize,
    sub: u32,
    aa: bool,
) -> Mask {
    let mut m = Mask::default();
    mask_into(k, poly, dl, op, start, o, sub, aa, &mut m);
    m
}

/// [`mask`], into `m` (reusing its memory).
#[allow(clippy::too_many_arguments)]
pub fn mask_into<K: Kernels>(
    k: &K,
    poly: &mut PolyScratch,
    dl: &DisplayList,
    op: &Glyphs,
    start: (usize, usize),
    o: usize,
    sub: u32,
    aa: bool,
    m: &mut Mask,
) {
    let (w, h, nc) = op.mask_size(&dl.u32s, o);
    let (fx, fy) = ((sub & 15) as f64 / 16.0, (sub >> 4) as f64 / 16.0);
    let cc = op.contour_counts.of(&dl.u32s);
    let xy = op.xy.of(&dl.f32s);
    let (c0, mut v) = start;
    poly.begin();
    let mut pts: Vec<f64> = Vec::new();
    for &n in &cc[c0..c0 + nc] {
        let n = n as usize;
        pts.clear();
        pts.extend(
            xy[2 * v..2 * (v + n)]
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|p| [p[0] as f64 + fx, p[1] as f64 + fy]),
        );
        poly.add_contour_f64(&pts, w as f64, 0.0, h as f64);
        v += n;
    }
    m.w = w;
    m.h = h;
    m.cov.clear();
    m.cov.resize(w * h, 0.0);
    let mut sink = MaskSink {
        w,
        h,
        cov: &mut m.cov,
    };
    poly.fill(&mut sink, k, op.evenodd, aa);
}

/// Per-band scratch for drawing labels.
#[derive(Default)]
pub struct GlyphScratch {
    acc: Vec<f64>,
    tmp: Mask,
}

/// Draw label `lab` of `op` into `sink` (rows `[sink.y_lo, sink.y_hi)`,
/// columns `[0, sink.width)`): per pixel, the sum of its glyph masks in
/// glyph order, clamped to 1, as one row of coverage per strip row.
#[allow(clippy::too_many_arguments)]
pub fn draw_label<K: Kernels, S: SpanSink>(
    k: &K,
    sink: &mut S,
    dl: &DisplayList,
    op: &Glyphs,
    prep: &GlyphPrep,
    masks: &Masks,
    lab: &Label,
    poly: &mut PolyScratch,
    scratch: &mut GlyphScratch,
    aa: bool,
) {
    let u32s = &dl.u32s;
    let (ya, yb) = (lab.y0.max(sink.y_lo()), lab.y1.min(sink.y_hi()));
    let (xa, xb) = (lab.x0.max(0), lab.x1.min(sink.width()));
    if ya >= yb || xa >= xb {
        return;
    }
    let cols = (xb - xa) as usize;
    let rows_per_strip = (STRIP_VALUES / cols).max(1) as i64;
    let mut s0 = ya;
    while s0 < yb {
        let s1 = (s0 + rows_per_strip).min(yb);
        let acc = &mut scratch.acc;
        acc.clear();
        acc.resize((s1 - s0) as usize * cols, 0.0);
        for j in lab.first..lab.first + lab.n {
            let mi = prep.mask_of[j];
            if mi == NO_MASK {
                continue;
            }
            let o = op.outline(u32s, j);
            let (w, h, _) = op.mask_size(u32s, o);
            let (x16, y16) = (op.x16(u32s, j), op.y16(u32s, j));
            let (gx, gy) = ((x16 >> 4) as i64, (y16 >> 4) as i64);
            // the rows and columns of this mask inside the strip and the canvas
            let (r0, r1) = (gy.max(s0), (gy + h as i64).min(s1));
            let (q0, q1) = (gx.max(xa), (gx + w as i64).min(xb));
            if r0 >= r1 || q0 >= q1 {
                continue;
            }
            let m = if mi == UNCACHED {
                let sub = (x16 & 15) as u32 | ((y16 & 15) as u32) << 4;
                let start = masks.starts[prep.table][o];
                mask_into(k, poly, dl, op, start, o, sub, aa, &mut scratch.tmp);
                &scratch.tmp
            } else {
                &*masks.masks[mi as usize]
            };
            let n = (q1 - q0) as usize;
            for y in r0..r1 {
                let src = (y - gy) as usize * w + (q0 - gx) as usize;
                let dst = (y - s0) as usize * cols + (q0 - xa) as usize;
                for (d, &c) in acc[dst..dst + n].iter_mut().zip(&m.cov[src..src + n]) {
                    *d += c;
                }
            }
        }
        for (r, row) in acc.chunks_exact_mut(cols).enumerate() {
            for c in row.iter_mut() {
                *c = c.min(1.0);
            }
            sink.row(s0 + r as i64, xa, row);
        }
        s0 = s1;
    }
}
