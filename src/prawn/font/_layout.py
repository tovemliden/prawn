"""Internal: OpenType layout for Western scripts (DESIGN.md 4.6).

* GSUB: standard ligatures, the ``liga`` feature (lookup type 4, and type 7
  extensions wrapping it).
* GPOS: pair kerning, the ``kern`` feature (lookup type 2, formats 1 and 2,
  and type 9 extensions wrapping it).
* ``kern`` table (format 0), used only when GPOS has no ``kern`` feature.

Features are collected from the default language system of the ``DFLT``,
``latn``, ``grek`` and ``cyrl`` scripts. Lookup flags IgnoreBaseGlyphs,
IgnoreLigatures and IgnoreMarks are honored (with GDEF glyph classes);
mark attachment types and mark filtering sets are not. Other lookup types
in these features are skipped.

Coverage and class tables are read once into sorted arrays and searched
with ``bisect``; pair values and ligature sets are read on demand. Hostile
fonts can make tables overlap (many lookups or subtables at one offset), so
two budgets bound the work: parsing (``Layout``) may read at most
``INIT_BASE`` plus half the layout tables' bytes in array entries and
references, with subtables at the same offset parsed once; and one shaping
call may do at most ``SHAPE_BASE + SHAPE_PER_GLYPH * len(glyphs)`` subtable
probes and component comparisons. Exceeding either raises ``FontError``.
"""

import bisect
from collections.abc import Callable

from prawn.font._binary import Buf, FontError

INIT_BASE = 1 << 16
SHAPE_BASE = 1 << 16
SHAPE_PER_GLYPH = 128
_PAIR_MEMO_LIMIT = 1 << 16  # memoized glyph pairs per kerning lookup

SCRIPTS = ("DFLT", "dflt", "latn", "grek", "cyrl")

type Value = tuple[int, int, int]  # x placement, y placement, x advance


class Work:
    """A countdown of work units; spending past zero raises ``FontError``."""

    __slots__ = ("left", "what")

    def __init__(self, units: int, what: str) -> None:
        self.left = units
        self.what = what

    def spend(self, units: int = 1) -> None:
        self.left -= units
        if self.left < 0:
            raise FontError(f"{self.what}: layout tables need too much work (hostile font?)")


def shaping_work(num_glyphs: int, what: str) -> Work:
    """The work budget of one shaping call over ``num_glyphs`` glyphs."""
    return Work(SHAPE_BASE + SHAPE_PER_GLYPH * num_glyphs, what)


class Coverage:
    __slots__ = ("_ends", "_firsts", "_starts")

    def __init__(self, t: Buf, work: Work) -> None:
        fmt = t.u16(0)
        n = t.u16(2)
        work.spend(n)
        if fmt == 1:
            glyphs = t.u16s(4, n)
            self._starts = glyphs
            self._ends = glyphs
            self._firsts = tuple(range(n))
        elif fmt == 2:
            flat = t.u16s(4, 3 * n)
            self._starts, self._ends, self._firsts = flat[0::3], flat[1::3], flat[2::3]
        else:
            raise t.fail(f"unknown coverage format {fmt}")

    def index(self, g: int) -> int:
        i = bisect.bisect_left(self._ends, g)
        if i == len(self._ends) or g < self._starts[i]:
            return -1
        return self._firsts[i] + g - self._starts[i]


class ClassDef:
    __slots__ = ("_classes", "_ends", "_start", "_starts")

    def __init__(self, t: Buf, work: Work) -> None:
        fmt = t.u16(0)
        if fmt == 1:
            self._start = t.u16(2)
            work.spend(t.u16(4))
            self._classes = t.u16s(6, t.u16(4))
            self._starts = self._ends = ()
        elif fmt == 2:
            n = t.u16(2)
            work.spend(n)
            flat = t.u16s(4, 3 * n)
            self._starts, self._ends, self._classes = flat[0::3], flat[1::3], flat[2::3]
            self._start = -1
        else:
            raise t.fail(f"unknown class definition format {fmt}")

    def get(self, g: int) -> int:
        if self._start >= 0:
            k = g - self._start
            return self._classes[k] if 0 <= k < len(self._classes) else 0
        i = bisect.bisect_left(self._ends, g)
        if i == len(self._ends) or g < self._starts[i]:
            return 0
        return self._classes[i]


def _value_size(fmt: int) -> int:
    return 2 * (fmt & 0xFF).bit_count()


def _read_value(t: Buf, off: int, fmt: int) -> Value:
    xp = yp = xa = 0
    if fmt & 1:
        xp = t.i16(off)
        off += 2
    if fmt & 2:
        yp = t.i16(off)
        off += 2
    if fmt & 4:
        xa = t.i16(off)
    return xp, yp, xa


class _Parsed:
    """Coverage and class tables by absolute offset, so shared ones parse once."""

    __slots__ = ("classdefs", "coverages", "work")

    def __init__(self, work: Work) -> None:
        self.work = work
        self.coverages: dict[int, Coverage] = {}
        self.classdefs: dict[int, ClassDef] = {}

    def coverage(self, t: Buf) -> Coverage:
        cov = self.coverages.get(t.start)
        if cov is None:
            cov = self.coverages[t.start] = Coverage(t, self.work)
        return cov

    def classdef(self, t: Buf) -> ClassDef:
        cd = self.classdefs.get(t.start)
        if cd is None:
            cd = self.classdefs[t.start] = ClassDef(t, self.work)
        return cd


class PairPos:
    """One GPOS pair adjustment subtable (format 1 or 2)."""

    __slots__ = ("_c1", "_c2", "_class1", "_class2", "_cov", "_rec", "_sets", "_t", "vf1", "vf2")

    def __init__(self, t: Buf, parsed: _Parsed) -> None:
        fmt = t.u16(0)
        self._t = t
        self._cov = parsed.coverage(t.sub(t.u16(2)))
        self.vf1, self.vf2 = t.u16(4), t.u16(6)
        self._rec = _value_size(self.vf1) + _value_size(self.vf2)
        if fmt == 1:
            parsed.work.spend(t.u16(8))
            self._sets = t.u16s(10, t.u16(8))
            self._c1 = self._c2 = 0
        elif fmt == 2:
            self._sets = None
            self._c1, self._c2 = t.u16(12), t.u16(14)
            t.need(16, self._c1 * self._c2 * self._rec)
            self._class1 = parsed.classdef(t.sub(t.u16(8)))
            self._class2 = parsed.classdef(t.sub(t.u16(10)))
        else:
            raise t.fail(f"unknown pair adjustment format {fmt}")

    def pair(self, first: int, second: int) -> tuple[Value, Value] | None:
        ci = self._cov.index(first)
        if ci < 0:
            return None
        t = self._t
        rec = self._rec
        if self._sets is not None:
            if ci >= len(self._sets):
                return None
            ps = t.sub(self._sets[ci])
            size = 2 + rec
            count = ps.u16(0)
            ps.need(2, count * size)
            lo, hi = 0, count
            while lo < hi:
                mid = (lo + hi) // 2
                g = ps.u16(2 + mid * size)
                if g < second:
                    lo = mid + 1
                elif g > second:
                    hi = mid
                else:
                    off = 2 + mid * size + 2
                    return (
                        _read_value(ps, off, self.vf1),
                        _read_value(ps, off + _value_size(self.vf1), self.vf2),
                    )
            return None
        c1, c2 = self._class1.get(first), self._class2.get(second)
        if c1 >= self._c1 or c2 >= self._c2:
            return None
        off = 16 + (c1 * self._c2 + c2) * rec
        return _read_value(t, off, self.vf1), _read_value(t, off + _value_size(self.vf1), self.vf2)


type Ligatures = tuple[tuple[int, tuple[int, ...]], ...]


class LigatureSubst:
    """One GSUB ligature substitution subtable (format 1)."""

    __slots__ = ("_cache", "_cov", "_num_glyphs", "_sets", "_t")

    def __init__(self, t: Buf, num_glyphs: int, parsed: _Parsed) -> None:
        self._num_glyphs = num_glyphs
        if t.u16(0) != 1:
            raise t.fail(f"unknown ligature substitution format {t.u16(0)}")
        self._t = t
        self._cov = parsed.coverage(t.sub(t.u16(2)))
        parsed.work.spend(t.u16(4))
        self._sets = t.u16s(6, t.u16(4))
        self._cache: dict[int, Ligatures] = {}

    def ligatures(self, first: int, work: Work) -> Ligatures:
        """``(ligature_glyph, following_components)`` candidates, in priority order.

        Reading a ligature set for the first time spends its size from ``work``.
        """
        ci = self._cov.index(first)
        if ci < 0 or ci >= len(self._sets):
            return ()
        cached = self._cache.get(ci)
        if cached is not None:
            return cached
        ls = self._t.sub(self._sets[ci])
        count = ls.u16(0)
        work.spend(count)
        offsets = ls.u16s(2, count)
        out = []
        for off in offsets:
            lig = ls.sub(off)
            n = lig.u16(2)
            if n == 0:
                raise lig.fail("ligature with zero components")
            work.spend(n)
            glyph = lig.u16(0)
            if glyph >= self._num_glyphs:
                raise lig.fail(
                    f"ligature glyph {glyph} is out of range ({self._num_glyphs} glyphs)"
                )
            out.append((glyph, lig.u16s(4, n - 1)))
        result = tuple(out)
        self._cache[ci] = result  # benign race: every thread computes the same value
        return result


def _feature_lookups(t: Buf, feature: str, work: Work) -> list[int]:
    script_list = t.sub(t.u16(4))
    feature_list = t.sub(t.u16(6))
    lookup_list = t.sub(t.u16(8))
    lookup_count = lookup_list.u16(0)
    lookup_list.need(2, 2 * lookup_count)
    num_features = feature_list.u16(0)
    feature_list.need(2, 6 * num_features)
    langsys_seen: set[int] = set()
    features: set[int] = set()
    num_scripts = script_list.u16(0)
    work.spend(num_scripts)
    for i in range(num_scripts):
        tag = script_list.tag(2 + 6 * i)
        if tag not in SCRIPTS:
            continue
        script = script_list.sub(script_list.u16(6 + 6 * i))
        lang_off = script.u16(0)
        if lang_off == 0:
            continue
        lang = script.sub(lang_off)
        if lang.start in langsys_seen:
            continue
        langsys_seen.add(lang.start)
        count = lang.u16(4)
        work.spend(count)
        indices = list(lang.u16s(6, count))
        if (required := lang.u16(2)) != 0xFFFF:
            indices.append(required)
        for fi in indices:
            if fi >= num_features:
                raise t.fail(f"feature index {fi} out of range ({num_features} features)")
            features.add(fi)
    wanted: set[int] = set()
    for fi in sorted(features):
        if feature_list.tag(2 + 6 * fi) != feature:
            continue
        feat = feature_list.sub(feature_list.u16(6 + 6 * fi))
        count = feat.u16(2)
        work.spend(count)
        for li in feat.u16s(4, count):
            if li >= lookup_count:
                raise t.fail(f"lookup index {li} out of range ({lookup_count} lookups)")
            wanted.add(li)
    return sorted(wanted)


def _lookup(t: Buf, index: int, ext_type: int, work: Work) -> tuple[int, list[tuple[int, Buf]]]:
    """A lookup's flag and its ``(type, subtable)`` list, with extensions resolved.

    A subtable listed twice in one lookup is kept once: applying it again
    can never match where the first application did not.
    """
    lookup_list = t.sub(t.u16(8))
    lk = lookup_list.sub(lookup_list.u16(2 + 2 * index))
    ltype, flag, n = lk.u16(0), lk.u16(2), lk.u16(4)
    work.spend(n)
    subtables: list[tuple[int, Buf]] = []
    seen: set[int] = set()
    for off in lk.u16s(6, n):
        st = lk.sub(off)
        stype = ltype
        if ltype == ext_type:
            if st.u16(0) != 1:
                raise st.fail("unknown extension subtable format")
            stype = st.u16(2)
            if stype == ext_type:
                raise st.fail("an extension subtable may not point to another extension")
            st = st.sub(st.u32(4))
        if st.start not in seen:
            seen.add(st.start)
            subtables.append((stype, st))
    return flag, subtables


class Layout:
    """Kerning and ligatures of one font, parsed on first use."""

    __slots__ = (
        "_class_memo",
        "_glyph_class",
        "_pair_memos",
        "kern_lookups",
        "kern_pairs",
        "liga_lookups",
    )

    def __init__(
        self,
        num_glyphs: int,
        gpos: Buf | None,
        gsub: Buf | None,
        kern: Buf | None,
        gdef: Buf | None,
    ) -> None:
        size = sum(len(t) for t in (gpos, gsub, gdef) if t is not None)
        work = Work(INIT_BASE + size // 2, "layout")
        self._glyph_class: ClassDef | None = None
        if gdef is not None and len(gdef) >= 6 and (off := gdef.u16(4)):
            work.what = "GDEF"
            self._glyph_class = ClassDef(gdef.sub(off), work)
        self.liga_lookups: list[tuple[int, list[LigatureSubst]]] = []
        if gsub is not None:
            work.what = "GSUB"
            parsed = _Parsed(work)
            built: dict[int, LigatureSubst] = {}
            for li in _feature_lookups(gsub, "liga", work):
                flag, subs = _lookup(gsub, li, 7, work)
                ligs = []
                for ty, st in subs:
                    if ty == 4:
                        if (obj := built.get(st.start)) is None:
                            obj = built[st.start] = LigatureSubst(st, num_glyphs, parsed)
                        ligs.append(obj)
                self.liga_lookups.append((flag, ligs))
        self.kern_lookups: list[tuple[int, list[PairPos]]] = []
        has_kern_feature = False
        if gpos is not None:
            work.what = "GPOS"
            parsed = _Parsed(work)
            pair_built: dict[int, PairPos] = {}
            lookups = _feature_lookups(gpos, "kern", work)
            has_kern_feature = bool(lookups)
            for li in lookups:
                flag, subs = _lookup(gpos, li, 9, work)
                pairs = []
                for ty, st in subs:
                    if ty == 2:
                        if (pp := pair_built.get(st.start)) is None:
                            pp = pair_built[st.start] = PairPos(st, parsed)
                        pairs.append(pp)
                if pairs:
                    self.kern_lookups.append((flag, pairs))
        self.kern_pairs: dict[int, int] = {}
        if kern is not None and not has_kern_feature:
            self.kern_pairs = _parse_kern(kern)
        # Memos of pure lookups, shared by threads: single dict reads and
        # writes of immutable values, so a race only repeats the same work.
        self._class_memo: dict[int, int] = {}
        self._pair_memos: list[dict[int, tuple[int, tuple[Value, Value] | None, bool]]] = [
            {} for _ in self.kern_lookups
        ]

    def _skipper(self, flag: int) -> Callable[[int], bool] | None:
        cd = self._glyph_class
        mask = flag & 0x0E
        if cd is None or not mask:
            return None
        skipped = {c for bit, c in ((2, 1), (4, 2), (8, 3)) if mask & bit}
        memo = self._class_memo

        def skip(g: int) -> bool:
            c = memo.get(g)
            if c is None:
                c = memo[g] = cd.get(g)  # at most one entry per glyph id
            return c in skipped

        return skip

    def ligate(self, glyphs: list[int], clusters: list[int], work: Work) -> None:
        """Apply standard ligatures in place (linear in the text length)."""
        work.what = "GSUB"
        for flag, subtables in self.liga_lookups:
            skip = self._skipper(flag)
            n = len(glyphs)
            # Components merged into a ligature are flagged here and removed
            # after the pass. Between a ligature's first glyph and its last
            # component there are only skipped glyphs, so no match started
            # later can reach a flagged position.
            dead: bytearray | None = None
            i = 0
            while i < n:
                g = glyphs[i]
                if (dead is not None and dead[i]) or (skip is not None and skip(g)):
                    i += 1
                    continue
                done = False
                for st in subtables:
                    work.spend()
                    for lig, rest in st.ligatures(g, work):
                        matched = _match(glyphs, i, rest, skip, work)
                        if matched is not None:
                            glyphs[i] = lig
                            if dead is None:
                                dead = bytearray(n)
                            for k in matched:
                                dead[k] = 1
                            done = True
                            break
                    if done:
                        break
                i += 1
            if dead is not None:
                glyphs[:] = [g for g, d in zip(glyphs, dead, strict=True) if not d]
                clusters[:] = [c for c, d in zip(clusters, dead, strict=True) if not d]

    def kern(
        self,
        glyphs: list[int],
        x_adv: list[float],
        x_off: list[float],
        y_off: list[float],
        work: Work,
    ) -> None:
        """Apply pair kerning to the positions in place."""
        work.what = "GPOS"
        n = len(glyphs)
        for (flag, subtables), memo in zip(self.kern_lookups, self._pair_memos, strict=True):
            skip = self._skipper(flag)
            i = 0
            while i < n:
                if skip is not None and skip(glyphs[i]):
                    i += 1
                    continue
                j = i + 1
                while j < n and skip is not None and skip(glyphs[j]):
                    j += 1
                if j >= n:
                    break
                nxt = j
                key = (glyphs[i] << 16) | glyphs[j]
                hit = memo.get(key)
                if hit is None:
                    # The first time: probe the subtables, spending as we go.
                    probes = 0
                    found: tuple[Value, Value] | None = None
                    second = False
                    for st in subtables:
                        work.spend()
                        probes += 1
                        found = st.pair(glyphs[i], glyphs[j])
                        if found is not None:
                            second = bool(st.vf2)
                            break
                    if len(memo) < _PAIR_MEMO_LIMIT:
                        memo[key] = (probes, found, second)
                else:  # spend what probing spent, so budgets fail alike
                    probes, found, second = hit
                    work.spend(probes)
                if found is not None:
                    (xp1, yp1, xa1), (xp2, yp2, xa2) = found
                    x_off[i] += xp1
                    y_off[i] += yp1
                    x_adv[i] += xa1
                    x_off[j] += xp2
                    y_off[j] += yp2
                    x_adv[j] += xa2
                    if second:
                        nxt = j + 1
                i = nxt
        if self.kern_pairs:
            pairs = self.kern_pairs
            for i in range(n - 1):
                v = pairs.get((glyphs[i] << 16) | glyphs[i + 1])
                if v:
                    x_adv[i] += v


def _match(
    glyphs: list[int],
    i: int,
    rest: tuple[int, ...],
    skip: Callable[[int], bool] | None,
    work: Work,
) -> list[int] | None:
    positions = []
    j = i
    n = len(glyphs)
    for comp in rest:
        j += 1
        if skip is not None:
            k = j
            while j < n and skip(glyphs[j]):
                j += 1
            work.spend(j - k)
        work.spend()
        if j >= n or glyphs[j] != comp:
            return None
        positions.append(j)
    return positions


def _parse_kern(t: Buf) -> dict[int, int]:
    """Horizontal format 0 pairs of a Microsoft 'kern' table (version 0)."""
    if len(t) < 4 or t.u16(0) != 0:
        return {}  # Apple's 32-bit version is not supported: no kerning
    out: dict[int, int] = {}
    pos = 4
    for _ in range(t.u16(2)):
        length, coverage = t.u16(pos + 2), t.u16(pos + 4)
        fmt = coverage >> 8
        if fmt == 0:
            n = t.u16(pos + 6)
            t.need(pos + 14, 6 * n)
            size = 14 + 6 * n
            if coverage & 0x07 == 0x01:  # horizontal, not minimum, not cross-stream
                for k in range(n):
                    left, right = t.u16(pos + 14 + 6 * k), t.u16(pos + 16 + 6 * k)
                    key = (left << 16) | right
                    out[key] = out.get(key, 0) + t.i16(pos + 18 + 6 * k)
            # Some fonts overflow the 16-bit length of a big subtable.
            pos += max(length, size) if length >= 6 else size
        else:
            if length < 6:
                raise t.fail("subtable length is too small")
            pos += length
    return out
