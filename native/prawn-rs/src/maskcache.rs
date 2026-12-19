//! Glyph masks kept across renders (DISPLAYLIST.md 4, "Glyphs"; DESIGN.md 7.2).
//!
//! A mask depends only on its outline's contours, its size, the subpixel
//! offset, the fill rule and antialiasing, so repeated renders of the same
//! (or similar) text can reuse the masks of earlier ones, also when they
//! come from different display lists. Entries are keyed by that content: a
//! hash of it picks a bucket, and a hit needs a full comparison of the size,
//! the contour counts and the float32 bits of every vertex, the offset, the
//! rule and antialiasing, never a pointer or a table index alone.
//!
//! The cache is process-wide, behind one mutex taken twice per render
//! (once to look up all of a render's masks, once to add the ones it
//! computed; masks are computed with the lock released). Its size is capped
//! at [`CACHE_BUDGET`] bytes (adjustable with [`set_budget`]), charged per
//! entry for the mask's float64 values, a copy of its outline and a fixed
//! overhead; past the cap the least recently used entries are dropped
//! (down to 3/4 of the cap, so eviction is amortized). Masks are shared
//! with the renders that use them (`Arc`), so an evicted mask lives on
//! until those renders end; a render itself holds at most
//! `glyphs::MASK_BUDGET` bytes of masks.

use crate::glyphs::Mask;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

/// Default cap on the cache's bytes (masks, outlines and overhead).
pub const CACHE_BUDGET: usize = 64 << 20;

/// Bytes charged per entry besides its mask and outline.
const ENTRY_OVERHEAD: usize = 128;

static BUDGET: AtomicUsize = AtomicUsize::new(CACHE_BUDGET);

static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(|| Mutex::new(Cache::default()));

/// An outline as a key: its mask size, contour counts and vertices.
#[derive(Debug, Clone, Copy)]
pub struct OutlineRef<'a> {
    pub w: usize,
    pub h: usize,
    pub counts: &'a [u32],
    pub xy: &'a [f32],
}

impl OutlineRef<'_> {
    /// A hash of the content (multiply-rotate over every word).
    pub fn hash(&self) -> u64 {
        let mut s = Mix(0x9e37_79b9_7f4a_7c15);
        s.add(self.w as u64);
        s.add(self.h as u64);
        s.add(self.counts.len() as u64);
        for &c in self.counts {
            s.add(c as u64);
        }
        for p in self.xy.chunks(2) {
            let hi = p.get(1).map_or(0, |v| v.to_bits() as u64);
            s.add(p[0].to_bits() as u64 | hi << 32);
        }
        s.0
    }

    fn owned(&self) -> Outline {
        Outline {
            w: self.w,
            h: self.h,
            counts: self.counts.into(),
            xy: self.xy.iter().map(|v| v.to_bits()).collect(),
        }
    }
}

struct Mix(u64);

impl Mix {
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

/// A stored outline (vertices as float32 bits).
#[derive(Debug)]
struct Outline {
    w: usize,
    h: usize,
    counts: Box<[u32]>,
    xy: Box<[u32]>,
}

impl Outline {
    fn matches(&self, o: &OutlineRef<'_>) -> bool {
        self.w == o.w
            && self.h == o.h
            && *self.counts == *o.counts
            && self.xy.len() == o.xy.len()
            && self.xy.iter().zip(o.xy).all(|(&a, b)| a == b.to_bits())
    }

    fn bytes(&self) -> usize {
        4 * (self.counts.len() + self.xy.len())
    }
}

/// One mask to look up or add: its outline, and `sub << 2 | evenodd << 1 | aa`.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub outline: OutlineRef<'a>,
    pub outline_hash: u64,
    pub flags: u32,
}

impl Request<'_> {
    fn hash(&self) -> u64 {
        let mut s = Mix(self.outline_hash);
        s.add(self.flags as u64);
        s.0
    }
}

/// The flags of a request.
pub fn flags(sub: u32, evenodd: bool, aa: bool) -> u32 {
    sub << 2 | (evenodd as u32) << 1 | aa as u32
}

struct Entry {
    outline: Arc<Outline>,
    flags: u32,
    mask: Arc<Mask>,
    tick: u64,
    cost: usize,
}

#[derive(Default)]
struct Cache {
    buckets: HashMap<u64, Vec<Entry>>,
    bytes: usize,
    entries: usize,
    tick: u64,
}

impl Cache {
    fn find(&mut self, hash: u64, r: &Request<'_>) -> Option<&mut Entry> {
        self.buckets
            .get_mut(&hash)?
            .iter_mut()
            .find(|e| e.flags == r.flags && e.outline.matches(&r.outline))
    }

    /// Drop the least recently used entries until at most `target` bytes remain.
    fn evict(&mut self, target: usize) {
        if self.bytes <= target {
            return;
        }
        let mut ticks: Vec<(u64, usize)> = self
            .buckets
            .values()
            .flatten()
            .map(|e| (e.tick, e.cost))
            .collect();
        ticks.sort_unstable();
        let mut left = self.bytes;
        let mut cut = 0u64; // entries with tick <= cut go
        for (t, c) in ticks {
            if left <= target {
                break;
            }
            left -= c;
            cut = t;
        }
        let (mut bytes, mut entries) = (0usize, 0usize);
        self.buckets.retain(|_, v| {
            v.retain(|e| e.tick > cut);
            bytes += v.iter().map(|e| e.cost).sum::<usize>();
            entries += v.len();
            !v.is_empty()
        });
        self.bytes = bytes;
        self.entries = entries;
    }
}

fn lock() -> MutexGuard<'static, Cache> {
    // A panic while holding the lock leaves the cache consistent (every
    // update is a few field writes after the fallible work), so poisoning
    // is ignored.
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The cached masks of `requests` (None where there is none), in order.
pub fn lookup(requests: &[Request<'_>]) -> Vec<Option<Arc<Mask>>> {
    if requests.is_empty() || BUDGET.load(Ordering::Relaxed) == 0 {
        return vec![None; requests.len()];
    }
    let mut c = lock();
    requests
        .iter()
        .map(|r| {
            c.tick += 1;
            let tick = c.tick;
            let e = c.find(r.hash(), r)?;
            e.tick = tick;
            Some(e.mask.clone())
        })
        .collect()
}

/// Add computed masks (one per request), then evict down to the cap.
pub fn insert(items: &[(Request<'_>, Arc<Mask>)]) {
    let budget = BUDGET.load(Ordering::Relaxed);
    if items.is_empty() || budget == 0 {
        return;
    }
    // copy the outlines before taking the lock, once per distinct outline
    let mut seen: HashMap<u64, Vec<Arc<Outline>>> = HashMap::new();
    let mut owned: Vec<Arc<Outline>> = Vec::with_capacity(items.len());
    for (r, _) in items {
        let same = seen.entry(r.outline_hash).or_default();
        let o = match same.iter().find(|o| o.matches(&r.outline)) {
            Some(o) => o.clone(),
            None => {
                let o = Arc::new(r.outline.owned());
                same.push(o.clone());
                o
            }
        };
        owned.push(o);
    }
    let mut c = lock();
    for ((r, mask), outline) in items.iter().zip(owned) {
        let cost = ENTRY_OVERHEAD + 8 * mask.cov.len() + outline.bytes();
        if cost > budget {
            continue;
        }
        let hash = r.hash();
        c.tick += 1;
        let tick = c.tick;
        if let Some(e) = c.find(hash, r) {
            e.tick = tick; // another render added it meanwhile
            continue;
        }
        c.buckets.entry(hash).or_default().push(Entry {
            outline,
            flags: r.flags,
            mask: mask.clone(),
            tick,
            cost,
        });
        c.bytes += cost;
        c.entries += 1;
    }
    if c.bytes > budget {
        c.evict(budget / 4 * 3);
    }
}

/// (entries, bytes, cap) of the cache.
pub fn info() -> (usize, usize, usize) {
    let c = lock();
    (c.entries, c.bytes, BUDGET.load(Ordering::Relaxed))
}

/// Drop every entry.
pub fn clear() {
    let mut c = lock();
    c.buckets.clear();
    c.bytes = 0;
    c.entries = 0;
}

/// Set the cap (0 turns the cache off), evicting down to it; returns the
/// previous cap. Process-wide, for tests and memory-constrained processes.
pub fn set_budget(bytes: usize) -> usize {
    let mut c = lock();
    let old = BUDGET.swap(bytes, Ordering::Relaxed);
    c.evict(bytes);
    old
}
