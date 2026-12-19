//! The display list (docs/DISPLAYLIST.md, format version 1): parsing and validation.
//!
//! A [`DisplayList`] owns copies of the four sections, so nothing another
//! thread does to the Python buffers can change it after validation
//! (DISPLAYLIST.md 5, "Concurrency"). [`DisplayList::new`] (sections passed
//! separately, as the Python side holds them) and [`DisplayList::from_bytes`]
//! (the serialized form) run every check of DISPLAYLIST.md 5 and accept
//! exactly the inputs `DisplayList.validate()` accepts. A validated list keeps
//! every range as checked offsets, so the renderer only ever slices inside
//! the pools; all arithmetic on untrusted counts is 64-bit.

use std::fmt;

pub const MAGIC: &[u8; 8] = b"PRAWNDL\0";
pub const FORMAT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 64;
pub const FLAG_BACKGROUND: u16 = 1;
pub const MAX_LAYER_DEPTH: usize = 1024;
const U32_LIMIT: u64 = 1 << 32;

pub const OP_LAYER_BEGIN: u32 = 1;
pub const OP_LAYER_END: u32 = 2;
pub const OP_FILL_POLYGONS: u32 = 3;
pub const OP_CIRCLES: u32 = 4;
pub const OP_LINES: u32 = 5;
pub const OP_RECTS: u32 = 6;
pub const OP_POLYLINES: u32 = 7;
pub const OP_GLYPHS: u32 = 8;

/// Largest glyph mask side, in pixels (DISPLAYLIST.md 4, "Glyphs").
pub const MAX_GLYPH_MASK: u32 = 256;
/// Room every mask keeps right of and below its outline for the subpixel offset.
pub const GLYPH_SLACK: f64 = 15.0 / 16.0;

/// Exact record length in words (opcode and nwords included), by opcode.
fn nwords(code: u32) -> Option<usize> {
    Some(match code {
        OP_LAYER_BEGIN => 3,
        OP_LAYER_END => 2,
        OP_FILL_POLYGONS => 10,
        OP_CIRCLES => 11,
        OP_LINES => 13,
        OP_RECTS => 13,
        OP_POLYLINES => 14,
        OP_GLYPHS => 15,
        _ => return None,
    })
}

/// A malformed display list. Never a panic: every check returns this.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlError(pub String);

impl fmt::Display for DlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DlError {}

fn err<T>(msg: impl Into<String>) -> Result<T, DlError> {
    Err(DlError(msg.into()))
}

/// A checked range of a pool, in elements: `off .. off + len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub off: usize,
    pub len: usize,
}

impl Span {
    #[inline]
    pub fn of<'a, T>(&self, pool: &'a [T]) -> &'a [T] {
        &pool[self.off..self.off + self.len]
    }
}

/// Line caps and joins (DISPLAYLIST.md 3, enumerations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cap {
    Butt,
    Round,
    Square,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    Miter,
    Round,
    Bevel,
}

/// A paint column: none, one shared color, or one color per item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaintColumn {
    None,
    Shared([u8; 4]),
    /// Byte offset of item 0's color in the u8 pool (4 bytes per item, checked).
    PerItem(usize),
}

impl PaintColumn {
    /// The straight-alpha RGBA8 of item `i`, or None for no paint.
    #[inline]
    pub fn color(&self, u8s: &[u8], i: usize) -> Option<[u8; 4]> {
        match *self {
            PaintColumn::None => None,
            PaintColumn::Shared(c) => Some(c),
            PaintColumn::PerItem(off) => {
                let o = off + 4 * i;
                Some([u8s[o], u8s[o + 1], u8s[o + 2], u8s[o + 3]])
            }
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, PaintColumn::None)
    }
}

#[derive(Debug, Clone)]
pub struct FillPolygons {
    pub n_items: usize,
    pub colors: Span,         // u8, 4 * n_items
    pub rules: Span,          // u8, n_items
    pub item_contours: Span,  // u32, n_items
    pub contour_counts: Span, // u32, n_contours
    pub xy: Span,             // f32, 2 * n_vertices
}

#[derive(Debug, Clone)]
pub struct Circles {
    pub n: usize,
    pub cx: Span,
    pub cy: Span,
    pub r: Span,
    pub fill: PaintColumn,
    pub stroke: PaintColumn,
    pub stroke_width: f64,
}

#[derive(Debug, Clone)]
pub struct Lines {
    pub n: usize,
    pub x1: Span,
    pub y1: Span,
    pub x2: Span,
    pub y2: Span,
    pub stroke: PaintColumn,
    pub width: f64,
    pub cap: Cap,
    pub ux: f64,
    pub uy: f64,
}

#[derive(Debug, Clone)]
pub struct Rects {
    pub n: usize,
    pub x: Span,
    pub y: Span,
    pub w: Span,
    pub h: Span,
    pub fill: PaintColumn,
    pub stroke: PaintColumn,
    pub stroke_wx: f64,
    pub stroke_wy: f64,
}

#[derive(Debug, Clone)]
pub struct Polylines {
    pub n: usize,
    pub counts: Span, // u32, n
    pub xy: Span,     // f32, 2 * n_vertices
    pub stroke: PaintColumn,
    pub width: f64,
    pub cap: Cap,
    pub join: Join,
    pub miter_limit: f64,
    pub ux: f64,
    pub uy: f64,
}

/// Labels of filled glyphs drawn from coverage masks (DISPLAYLIST.md 4, "Glyphs").
#[derive(Debug, Clone)]
pub struct Glyphs {
    pub n_labels: usize,
    pub colors: PaintColumn, // Shared or PerItem (checked)
    pub evenodd: bool,
    pub label_glyphs: Span, // u32, n_labels (sum: n_glyphs, checked)
    pub n_glyphs: usize,
    /// u32, 3 * n_glyphs: outline indices (each < n_outlines, checked), then
    /// x16, then y16 (int32 bit patterns).
    pub glyphs: Span,
    pub n_outlines: usize,
    /// u32, 3 * n_outlines: widths, heights (each in [1, MAX_GLYPH_MASK]),
    /// contour counts (sum: the length of `contour_counts`).
    pub outlines: Span,
    pub contour_counts: Span, // u32 (sum: the vertices of `xy`)
    pub xy: Span,             // f32, 2 * n_vertices, every vertex inside its mask
    /// The outline table's record words (offsets and counts): ops with equal
    /// tables share outlines, so their masks are shared too.
    pub table: [u32; 6],
}

impl Glyphs {
    #[inline]
    pub fn outline(&self, u32s: &[u32], g: usize) -> usize {
        u32s[self.glyphs.off + g] as usize
    }
    #[inline]
    pub fn x16(&self, u32s: &[u32], g: usize) -> i32 {
        u32s[self.glyphs.off + self.n_glyphs + g] as i32
    }
    #[inline]
    pub fn y16(&self, u32s: &[u32], g: usize) -> i32 {
        u32s[self.glyphs.off + 2 * self.n_glyphs + g] as i32
    }
    /// (width, height, contours) of outline `k`.
    #[inline]
    pub fn mask_size(&self, u32s: &[u32], k: usize) -> (usize, usize, usize) {
        let t = self.outlines.off;
        let n = self.n_outlines;
        (
            u32s[t + k] as usize,
            u32s[t + n + k] as usize,
            u32s[t + 2 * n + k] as usize,
        )
    }
}

#[derive(Debug, Clone)]
pub enum Op {
    LayerBegin { opacity: f64 },
    LayerEnd,
    FillPolygons(FillPolygons),
    Circles(Circles),
    Lines(Lines),
    Rects(Rects),
    Polylines(Polylines),
    Glyphs(Glyphs),
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Op::LayerBegin { .. } => "LayerBegin",
            Op::LayerEnd => "LayerEnd",
            Op::FillPolygons(_) => "FillPolygons",
            Op::Circles(_) => "Circles",
            Op::Lines(_) => "Lines",
            Op::Rects(_) => "Rects",
            Op::Polylines(_) => "Polylines",
            Op::Glyphs(_) => "Glyphs",
        }
    }
}

/// The header values that are not section lengths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Header {
    pub width: f64,
    pub height: f64,
    pub background: Option<[u8; 4]>,
    pub n_ops: u64,
}

/// A fully validated display list with owned sections.
#[derive(Debug, Clone)]
pub struct DisplayList {
    pub header: Header,
    pub f32s: Vec<f32>,
    pub u32s: Vec<u32>,
    pub u8s: Vec<u8>,
    pub ops: Vec<Op>,
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn rd_f64(b: &[u8], o: usize) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    f64::from_le_bytes(a)
}

impl DisplayList {
    /// Parse and validate the serialized (little-endian) form.
    pub fn from_bytes(data: &[u8]) -> Result<DisplayList, DlError> {
        if data.len() < HEADER_SIZE {
            return err(format!(
                "truncated: {} bytes, the header needs {HEADER_SIZE}",
                data.len()
            ));
        }
        if &data[0..8] != MAGIC {
            return err("bad magic: not a prawn display list");
        }
        let version = rd_u16(data, 8);
        if version != FORMAT_VERSION {
            return err(format!("unsupported format version {version}"));
        }
        let flags = rd_u16(data, 10);
        let header_size = rd_u32(data, 12);
        if header_size as usize != HEADER_SIZE {
            return err(format!("bad header size {header_size}"));
        }
        if data[56..64].iter().any(|&b| b != 0) {
            return err("reserved header bytes must be zero");
        }
        if flags & !FLAG_BACKGROUND != 0 {
            return err(format!("unknown header flags {flags:#x}"));
        }
        let rgba = [data[32], data[33], data[34], data[35]];
        if flags & FLAG_BACKGROUND == 0 && rgba != [0; 4] {
            return err("background bytes must be zero without the background flag");
        }
        let width = rd_f64(data, 16);
        let height = rd_f64(data, 24);
        let n_ops = rd_u32(data, 36) as u64;
        let ops_words = rd_u32(data, 40) as u64;
        let f32_len = rd_u32(data, 44) as u64;
        let u32_len = rd_u32(data, 48) as u64;
        let u8_len = rd_u32(data, 52) as u64;
        let expected = HEADER_SIZE as u64 + 4 * ops_words + 4 * f32_len + 4 * u32_len + u8_len;
        if expected != data.len() as u64 {
            return err(format!(
                "size mismatch: sections need {expected} bytes, got {}",
                data.len()
            ));
        }
        let mut pos = HEADER_SIZE;
        let mut words = |n: u64| -> Vec<u32> {
            let n = n as usize;
            let v = data[pos..pos + 4 * n]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            pos += 4 * n;
            v
        };
        let ops = words(ops_words);
        let f32s: Vec<f32> = words(f32_len).into_iter().map(f32::from_bits).collect();
        let u32s = words(u32_len);
        let u8s = data[data.len() - u8_len as usize..].to_vec();
        let background = (flags & FLAG_BACKGROUND != 0).then_some(rgba);
        DisplayList::new(
            Header {
                width,
                height,
                background,
                n_ops,
            },
            &ops,
            f32s,
            u32s,
            u8s,
        )
    }

    /// Validate sections passed separately (the in-memory form).
    ///
    /// `ops` is only read here (the decoded ops hold everything the renderer
    /// needs); the pools are moved into the result.
    pub fn new(
        header: Header,
        ops: &[u32],
        f32s: Vec<f32>,
        u32s: Vec<u32>,
        u8s: Vec<u8>,
    ) -> Result<DisplayList, DlError> {
        let Header { width, height, .. } = header;
        if !(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0) {
            return err(format!("bad size {width:?} x {height:?}"));
        }
        for (name, n) in [
            ("ops", ops.len()),
            ("f32", f32s.len()),
            ("u32", u32s.len()),
            ("u8", u8s.len()),
        ] {
            if n as u64 >= U32_LIMIT {
                return err(format!(
                    "{name} section has {n} elements, more than 2^32 - 1"
                ));
            }
        }
        // DISPLAYLIST.md 5.3: a float64 sum of fewer than 2^32 float32 values
        // cannot overflow, so it is finite exactly when every value is.
        let mut sum = 0.0f64;
        for &v in &f32s {
            sum += v as f64;
        }
        if !sum.is_finite() {
            return err("f32 pool contains a non-finite value");
        }
        let decoded = walk(ops, header.n_ops, &f32s, &u32s, &u8s)?;
        Ok(DisplayList {
            header,
            f32s,
            u32s,
            u8s,
            ops: decoded,
        })
    }
}

struct Walker<'a> {
    nf: u64,
    nu: u64,
    nb: u64,
    u32s: &'a [u32],
    u8s: &'a [u8],
    index: usize,
}

impl Walker<'_> {
    fn rng(&self, pool: &str, size: u64, off: u32, count: u64) -> Result<Span, DlError> {
        // count is at most 4 * (2^32 - 1): no u64 overflow anywhere here.
        let end = off as u64 + count;
        if end > size {
            return err(format!(
                "op {}: {pool} range [{off}, {end}) exceeds the pool ({size})",
                self.index
            ));
        }
        Ok(Span {
            off: off as usize,
            len: count as usize,
        })
    }

    fn fparam(&self, word: u32, what: &str, lo: f32, hi: f32) -> Result<f64, DlError> {
        let v = f32::from_bits(word);
        if !(v.is_finite() && lo <= v && v <= hi) {
            return err(format!("op {}: {what} {v:?} out of range", self.index));
        }
        Ok(v as f64)
    }

    fn paint(&self, mode: u32, off: u32, n: u64) -> Result<PaintColumn, DlError> {
        match mode {
            0 => {
                if off != 0 {
                    return err(format!(
                        "op {}: paint offset must be 0 for no paint",
                        self.index
                    ));
                }
                Ok(PaintColumn::None)
            }
            1 => {
                let s = self.rng("u8", self.nb, off, 4)?;
                let c = s.of(self.u8s);
                Ok(PaintColumn::Shared([c[0], c[1], c[2], c[3]]))
            }
            2 => {
                let s = self.rng("u8", self.nb, off, 4 * n)?;
                Ok(PaintColumn::PerItem(s.off))
            }
            _ => err(format!("op {}: bad paint mode {mode}", self.index)),
        }
    }

    fn cap(&self, v: u32) -> Result<Cap, DlError> {
        Ok(match v {
            0 => Cap::Butt,
            1 => Cap::Round,
            2 => Cap::Square,
            _ => return err(format!("op {}: bad cap {v}", self.index)),
        })
    }

    fn join(&self, v: u32) -> Result<Join, DlError> {
        Ok(match v {
            0 => Join::Miter,
            1 => Join::Round,
            2 => Join::Bevel,
            _ => return err(format!("op {}: bad join {v}", self.index)),
        })
    }

    fn sum_u32(&self, s: Span) -> u64 {
        s.of(self.u32s).iter().map(|&v| v as u64).sum()
    }

    /// A Glyphs record, checked in the order of DISPLAYLIST.md 5.
    fn glyphs(&self, a: &[u32], f32s: &[f32]) -> Result<Glyphs, DlError> {
        let i = self.index;
        let (n_labels, mode, rule) = (a[0] as u64, a[1], a[3]);
        let n_glyphs = a[5] as u64;
        let (n_outlines, n_contours, n_vertices) = (a[7] as u64, a[9] as u64, a[11] as u64);
        if mode != 1 && mode != 2 {
            return err(format!("op {i}: bad paint mode {mode}"));
        }
        let colors = self.paint(mode, a[2], n_labels)?;
        if rule > 1 {
            return err(format!("op {i}: bad fill rule {rule}"));
        }
        let label_glyphs = self.rng("u32", self.nu, a[4], n_labels)?;
        if self.sum_u32(label_glyphs) != n_glyphs {
            return err(format!(
                "op {i}: label glyph counts do not sum to {n_glyphs}"
            ));
        }
        let glyphs = self.rng("u32", self.nu, a[6], 3 * n_glyphs)?;
        let ng = n_glyphs as usize;
        if let Some(&bad) = glyphs.of(self.u32s)[..ng]
            .iter()
            .max()
            .filter(|&&k| k as u64 >= n_outlines)
        {
            return err(format!(
                "op {i}: glyph outline index {bad} out of range ({n_outlines})"
            ));
        }
        let outlines = self.rng("u32", self.nu, a[8], 3 * n_outlines)?;
        let no = n_outlines as usize;
        let table = outlines.of(self.u32s);
        if table[..2 * no]
            .iter()
            .any(|&v| !(1..=MAX_GLYPH_MASK).contains(&v))
        {
            return err(format!(
                "op {i}: glyph mask size out of [1, {MAX_GLYPH_MASK}]"
            ));
        }
        let contours = &table[2 * no..];
        if contours.iter().map(|&v| v as u64).sum::<u64>() != n_contours {
            return err(format!(
                "op {i}: outline contour counts do not sum to {n_contours}"
            ));
        }
        let contour_counts = self.rng("u32", self.nu, a[10], n_contours)?;
        if self.sum_u32(contour_counts) != n_vertices {
            return err(format!(
                "op {i}: contour vertex counts do not sum to {n_vertices}"
            ));
        }
        let xy = self.rng("f32", self.nf, a[12], 2 * n_vertices)?;
        let (cc, pts) = (contour_counts.of(self.u32s), xy.of(f32s));
        let (mut k, mut v) = (0usize, 0usize);
        for o in 0..no {
            let (w, h, nc) = (table[o] as f64, table[no + o] as f64, contours[o] as usize);
            let nv: usize = cc[k..k + nc].iter().map(|&c| c as usize).sum();
            k += nc;
            for p in pts[2 * v..2 * (v + nv)].as_chunks::<2>().0 {
                let (x, y) = (p[0] as f64, p[1] as f64);
                if x < 0.0 || x + GLYPH_SLACK > w || y < 0.0 || y + GLYPH_SLACK > h {
                    return err(format!("op {i}: glyph vertex outside its mask"));
                }
            }
            v += nv;
        }
        Ok(Glyphs {
            n_labels: n_labels as usize,
            colors,
            evenodd: rule == 1,
            label_glyphs,
            n_glyphs: ng,
            glyphs,
            n_outlines: no,
            outlines,
            contour_counts,
            xy,
            table: [a[8], a[7], a[10], a[9], a[12], a[11]],
        })
    }
}

fn walk(
    ops: &[u32],
    n_ops: u64,
    f32s: &[f32],
    u32s: &[u32],
    u8s: &[u8],
) -> Result<Vec<Op>, DlError> {
    let mut w = Walker {
        nf: f32s.len() as u64,
        nu: u32s.len() as u64,
        nb: u8s.len() as u64,
        u32s,
        u8s,
        index: 0,
    };
    let inf = f32::INFINITY;
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut pos = 0usize;
    let end = ops.len();
    while pos < end {
        w.index = out.len();
        if end - pos < 2 {
            return err(format!("op {}: truncated op header", w.index));
        }
        let code = ops[pos];
        let nw = ops[pos + 1];
        let Some(want) = nwords(code) else {
            return err(format!("op {}: unknown opcode {code}", w.index));
        };
        if nw as usize != want {
            return err(format!(
                "op {}: opcode {code} needs {want} words, got {nw}",
                w.index
            ));
        }
        if end - pos < want {
            return err(format!("op {}: truncated op record", w.index));
        }
        let a = &ops[pos + 2..pos + want];
        pos += want;
        let op = match code {
            OP_LAYER_BEGIN => {
                depth += 1;
                if depth > MAX_LAYER_DEPTH {
                    return err(format!("layers nested deeper than {MAX_LAYER_DEPTH}"));
                }
                Op::LayerBegin {
                    opacity: w.fparam(a[0], "opacity", 0.0, 1.0)?,
                }
            }
            OP_LAYER_END => {
                if depth == 0 {
                    return err(format!("op {}: LayerEnd without LayerBegin", w.index));
                }
                depth -= 1;
                Op::LayerEnd
            }
            OP_FILL_POLYGONS => {
                let (n_items, n_contours, n_vertices) = (a[0] as u64, a[4] as u64, a[6] as u64);
                let colors = w.rng("u8", w.nb, a[1], 4 * n_items)?;
                let rules = w.rng("u8", w.nb, a[2], n_items)?;
                if let Some(&bad) = rules.of(u8s).iter().find(|&&r| r > 1) {
                    return err(format!("op {}: bad fill rule {bad}", w.index));
                }
                let item_contours = w.rng("u32", w.nu, a[3], n_items)?;
                if w.sum_u32(item_contours) != n_contours {
                    return err(format!(
                        "op {}: item contour counts do not sum to {n_contours}",
                        w.index
                    ));
                }
                let contour_counts = w.rng("u32", w.nu, a[5], n_contours)?;
                if w.sum_u32(contour_counts) != n_vertices {
                    return err(format!(
                        "op {}: contour vertex counts do not sum to {n_vertices}",
                        w.index
                    ));
                }
                let xy = w.rng("f32", w.nf, a[7], 2 * n_vertices)?;
                Op::FillPolygons(FillPolygons {
                    n_items: n_items as usize,
                    colors,
                    rules,
                    item_contours,
                    contour_counts,
                    xy,
                })
            }
            OP_CIRCLES => {
                let n = a[0] as u64;
                let r = w.rng("f32", w.nf, a[3], n)?;
                if r.of(f32s).iter().any(|&v| v < 0.0) {
                    return err(format!("op {}: negative radius", w.index));
                }
                Op::Circles(Circles {
                    n: n as usize,
                    cx: w.rng("f32", w.nf, a[1], n)?,
                    cy: w.rng("f32", w.nf, a[2], n)?,
                    r,
                    fill: w.paint(a[4], a[5], n)?,
                    stroke: w.paint(a[6], a[7], n)?,
                    stroke_width: w.fparam(a[8], "stroke width", 0.0, inf)?,
                })
            }
            OP_LINES => {
                let n = a[0] as u64;
                Op::Lines(Lines {
                    n: n as usize,
                    x1: w.rng("f32", w.nf, a[1], n)?,
                    y1: w.rng("f32", w.nf, a[2], n)?,
                    x2: w.rng("f32", w.nf, a[3], n)?,
                    y2: w.rng("f32", w.nf, a[4], n)?,
                    stroke: w.paint(a[5], a[6], n)?,
                    width: w.fparam(a[7], "stroke width", 0.0, inf)?,
                    cap: w.cap(a[8])?,
                    ux: w.fparam(a[9], "ux", -inf, inf)?,
                    uy: w.fparam(a[10], "uy", -inf, inf)?,
                })
            }
            OP_RECTS => {
                let n = a[0] as u64;
                let rw = w.rng("f32", w.nf, a[3], n)?;
                let rh = w.rng("f32", w.nf, a[4], n)?;
                if rw.of(f32s).iter().chain(rh.of(f32s)).any(|&v| v < 0.0) {
                    return err(format!("op {}: negative rectangle size", w.index));
                }
                Op::Rects(Rects {
                    n: n as usize,
                    x: w.rng("f32", w.nf, a[1], n)?,
                    y: w.rng("f32", w.nf, a[2], n)?,
                    w: rw,
                    h: rh,
                    fill: w.paint(a[5], a[6], n)?,
                    stroke: w.paint(a[7], a[8], n)?,
                    stroke_wx: w.fparam(a[9], "stroke width x", 0.0, inf)?,
                    stroke_wy: w.fparam(a[10], "stroke width y", 0.0, inf)?,
                })
            }
            OP_GLYPHS => Op::Glyphs(w.glyphs(a, f32s)?),
            _ => {
                // OP_POLYLINES (nwords() knows no other code)
                let n = a[0] as u64;
                let n_vertices = a[2] as u64;
                let counts = w.rng("u32", w.nu, a[1], n)?;
                if w.sum_u32(counts) != n_vertices {
                    return err(format!(
                        "op {}: polyline counts do not sum to {n_vertices}",
                        w.index
                    ));
                }
                Op::Polylines(Polylines {
                    n: n as usize,
                    counts,
                    xy: w.rng("f32", w.nf, a[3], 2 * n_vertices)?,
                    stroke: w.paint(a[4], a[5], n)?,
                    width: w.fparam(a[6], "stroke width", 0.0, inf)?,
                    cap: w.cap(a[7])?,
                    join: w.join(a[8])?,
                    miter_limit: w.fparam(a[9], "miter limit", 1.0, inf)?,
                    ux: w.fparam(a[10], "ux", -inf, inf)?,
                    uy: w.fparam(a[11], "uy", -inf, inf)?,
                })
            }
        };
        out.push(op);
    }
    if depth != 0 {
        return err(format!("{depth} unclosed layer(s)"));
    }
    if out.len() as u64 != n_ops {
        return err(format!("header says {n_ops} ops, found {}", out.len()));
    }
    Ok(out)
}
