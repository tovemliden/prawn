"""GLSL sources (OpenGL 4.3 core, fp64, EXT_shader_framebuffer_fetch).

Every program writes an RGBA8UI color attachment and blends in the
fragment shader: it reads the destination with framebuffer fetch (which is
coherent and ordered by primitive) and stores the reference's rounding
rule exactly (DESIGN.md 6), in double precision::

    alpha = (A / 255) * coverage
    out   = floor(S * alpha + D * (1 - alpha) + 0.5)

Coverage is computed in double precision with the reference's formulas,
in the same order of operations: circles and rects analytically per
fragment (instanced quads), polygons by a compute-shader port of the
reference's exact-area scanline (one invocation per item and pixel row),
followed by a cover pass that blends the coverage of each item row.
Glyph masks (DISPLAYLIST.md 4, "Glyphs") run the same polygon passes on
per-mask canvases, are packed into a mask buffer, summed per label in
glyph order (one dispatch per glyph rank, so no two invocations of a
dispatch add to the same pixel) and blended once per label.

Double literals carry the ``LF`` suffix: a plain ``1e-9`` would be a
float32 constant.
"""

__all__ = [
    "CIRCLE_FS",
    "CIRCLE_VS",
    "COVER_FS",
    "COVER_VS",
    "GLYPH_ACC_CS",
    "GLYPH_COVER_FS",
    "GLYPH_COVER_VS",
    "GLYPH_PACK_CS",
    "LAYER_FS",
    "LAYER_VS",
    "POLY_CS",
    "RECT_FS",
    "RECT_VS",
]

_HEADER = """#version 430 core
uniform ivec4 u_tile;   // origin x, origin y, width, height of the tile being rendered
uniform int u_width;    // canvas width in pixels (polygons are clipped to [0, u_width])
uniform int u_aa;       // 1: exact area coverage, 0: sampled at pixel centers

uvec4 unpack_rgba(uint c) {
    return uvec4(c & 255u, (c >> 8) & 255u, (c >> 16) & 255u, c >> 24);
}
"""

_FS_HEADER = _HEADER.replace(
    "#version 430 core\n",
    "#version 430 core\n#extension GL_EXT_shader_framebuffer_fetch : require\n",
    1,
)

_VS_QUAD = """
// One instance = one quad covering the pixel bounds [lo, hi) (whole pixels).
vec4 quad(dvec2 lo, dvec2 hi) {
    dvec2 o = dvec2(u_tile.xy);
    dvec2 s = dvec2(u_tile.zw);
    dvec2 a = clamp(lo, o - 1.0LF, o + s + 1.0LF);
    dvec2 b = clamp(hi, o - 1.0LF, o + s + 1.0LF);
    if (!(b.x > a.x && b.y > a.y)) {
        return vec4(4.0, 4.0, 0.0, 1.0);  // empty: a degenerate quad outside the viewport
    }
    int v = gl_VertexID;
    dvec2 p = dvec2((v & 1) != 0 ? b.x : a.x, (v & 2) != 0 ? b.y : a.y);
    return vec4(vec2((p - o) / s * 2.0LF - 1.0LF), 0.0, 1.0);
}
const vec4 NOWHERE = vec4(4.0, 4.0, 0.0, 1.0);
"""

_FS_BLEND = """
layout(location = 0) inout uvec4 o_color;

ivec2 pixel() { return ivec2(gl_FragCoord.xy) + u_tile.xy; }

// Source-over of a straight-alpha RGBA8 paint with coverage, the reference rounding rule.
void paint(uvec4 rgba, double cov) {
    if (!(cov > 1e-9LF) || rgba.a == 0u) {
        discard;
    }
    if (cov >= 1.0LF - 1e-9LF) {
        cov = 1.0LF;
    }
    precise double alpha = (double(rgba.a) / 255.0LF) * cov;
    precise double k = 1.0LF - alpha;
    precise dvec4 v = dvec4(dvec3(rgba.rgb), 255.0LF) * alpha + dvec4(o_color) * k + 0.5LF;
    o_color = uvec4(floor(v));
}

"""

_PAINT_COLUMNS = """
layout(std430, binding = 6) readonly buffer FillColors { uint fill_colors[]; };
layout(std430, binding = 7) readonly buffer StrokeColors { uint stroke_colors[]; };
uniform int u_fill_mode;     // 0 none, 1 shared, 2 per item
uniform int u_stroke_mode;
uniform uint u_fill_color;   // shared colors, packed little-endian RGBA
uniform uint u_stroke_color;
uniform int u_parts;         // instances per item (fill and/or stroke)
uniform int u_first_part;    // 0: fill first, 1: stroke only

// The paint of instance part (0 fill, 1 stroke) of an item; alpha 0 = nothing.
uvec4 part_color(int item, int part) {
    if (part == 0) {
        if (u_fill_mode == 0) return uvec4(0u);
        return unpack_rgba(u_fill_mode == 1 ? u_fill_color : fill_colors[item]);
    }
    if (u_stroke_mode == 0) return uvec4(0u);
    return unpack_rgba(u_stroke_mode == 1 ? u_stroke_color : stroke_colors[item]);
}
"""

# --- circles ---

CIRCLE_VS = (
    _HEADER
    + _VS_QUAD
    + _PAINT_COLUMNS
    + """
layout(std430, binding = 0) readonly buffer CX { float cx[]; };
layout(std430, binding = 1) readonly buffer CY { float cy[]; };
layout(std430, binding = 2) readonly buffer CR { float cr[]; };
uniform double u_hw;  // half the stroke width
flat out dvec4 v_c;   // cx, cy, r_in, r_out
flat out uvec4 v_rgba;

void main() {
    int item = gl_InstanceID / u_parts;
    int part = gl_InstanceID % u_parts + u_first_part;
    double x = double(cx[item]);
    double y = double(cy[item]);
    double r = double(cr[item]);
    uvec4 rgba = part_color(item, part);
    double r_in = -1.0LF;
    double r_out = r;
    bool visible = rgba.a != 0u;
    if (part == 0) {
        visible = visible && r > 0.0LF;
    } else {
        r_in = r - u_hw;
        r_out = r + u_hw;
        visible = visible && u_hw > 0.0LF;
    }
    visible = visible && r_out > 0.0LF && r_in < r_out;
    v_c = dvec4(x, y, r_in, r_out);
    v_rgba = rgba;
    // Sampled rows go one past ceil(y + r_out), as in the reference: with a
    // far-away center, j + 0.5 - y rounds and can still be within r_out there.
    dvec2 extra = dvec2(0.0LF, u_aa == 0 ? 1.0LF : 0.0LF);
    gl_Position = visible
        ? quad(floor(dvec2(x, y) - r_out), ceil(dvec2(x, y) + r_out) + extra)
        : NOWHERE;
}
"""
)

_DATAN = """
// prawn's atan2 (prawn.backends.reference.atan2: fdlibm's algorithm with
// only + - * / and comparisons, part of the raster contract), ported
// operation for operation. Every arithmetic result is `precise`, so the
// compiler cannot fuse a * b + c into one rounding: the result is then the
// reference's bit for bit.
const double ATANHI[4] = double[](
    4.63647609000806093515e-01LF, 7.85398163397448278999e-01LF,
    9.82793723247329054082e-01LF, 1.57079632679489655800e+00LF);
const double ATANLO[4] = double[](
    2.26987774529616870924e-17LF, 3.06161699786838301793e-17LF,
    1.39033110312309984516e-17LF, 6.12323399573676603587e-17LF);
const double AT[11] = double[](
    3.33333333333329318027e-01LF, -1.99999999998764832476e-01LF,
    1.42857142725034663711e-01LF, -1.11111104054623557880e-01LF,
    9.09088713343650656196e-02LF, -7.69187620504482999495e-02LF,
    6.66107313738753120669e-02LF, -5.83357013379057348645e-02LF,
    4.97687799461593236017e-02LF, -3.65315727442169155270e-02LF,
    1.62858201153657823623e-02LF);
const double PI = 3.1415926535897931160E+00LF;
const double PI_LO = 1.2246467991473531772E-16LF;

double datan_pos(double x) {  // x >= 0 (inf and NaN allowed)
    if (x >= 73786976294838206464.0LF) {  // 2^66
        precise double h = ATANHI[3] + ATANLO[3];
        return h;
    }
    int id;
    precise double xr;
    if (x < 0.4375LF) {
        if (x < 3.7252902984619140625e-09LF) {  // 2^-28
            return x;
        }
        id = -1;
        xr = x;
    } else if (x < 1.1875LF) {
        if (x < 0.6875LF) {
            id = 0;
            xr = (2.0LF * x - 1.0LF) / (2.0LF + x);
        } else {
            id = 1;
            xr = (x - 1.0LF) / (x + 1.0LF);
        }
    } else if (x < 2.4375LF) {
        id = 2;
        xr = (x - 1.5LF) / (1.0LF + 1.5LF * x);
    } else {  // also NaN
        id = 3;
        xr = -1.0LF / x;
    }
    precise double z = xr * xr;
    precise double w = z * z;
    precise double s1 =
        z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
    precise double s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
    if (id < 0) {
        precise double r0 = xr - xr * (s1 + s2);
        return r0;
    }
    precise double r = ATANHI[id] - ((xr * (s1 + s2) - ATANLO[id]) - xr);
    return r;
}

double datan2(double y, double x) {
    precise double h = ATANHI[3] + ATANLO[3];
    if (x == 0.0LF) {
        return y > 0.0LF ? h : (y < 0.0LF ? -h : 0.0LF);
    }
    precise double q = abs(y) / abs(x);
    double z = datan_pos(q);
    if (x > 0.0LF) {
        return y < 0.0LF ? -z : z;
    }
    precise double t = PI - (z - PI_LO);
    return y < 0.0LF ? -t : t;
}
"""

CIRCLE_FS = (
    _FS_HEADER
    + _FS_BLEND
    + _DATAN
    + """
flat in dvec4 v_c;
flat in uvec4 v_rgba;

double s_of(double u, double r) {
    precise double v = (r - u) * (r + u);
    return v > 0.0LF ? sqrt(v) : 0.0LF;
}

// Integral of sqrt(r^2 - u^2) over [a, b] (a, b of one sign), cancellation-free.
double integral_s(double a, double b, double r) {
    if (b <= a) return 0.0LF;
    double sa = s_of(a, r);
    double sb = s_of(b, r);
    double den = sa + sb;
    if (den == 0.0LF) return 0.0LF;
    precise double t1 = (b - a) * (sb - a * (a + b) / den);
    precise double d = b * sa + a * sb;
    double theta = 0.0LF;
    if (d != 0.0LF) {
        precise double num = r * r * (b - a) * (b + a) / d;
        precise double den2 = sa * sb + a * b;
        theta = datan2(num, den2);
    }
    precise double out_ = 0.5LF * (t1 + r * r * theta);
    return out_;
}

// Area of the disc of radius r at the origin inside [x0, x1] x [y0, y1].
double cell_area(double x0, double x1, double y0, double y1, double r) {
    double lo = max(x0, -r);
    double hi = min(x1, r);
    if (lo >= hi || y0 >= r || y1 <= -r) return 0.0LF;
    double cuts[7];
    int n = 0;
    cuts[n++] = lo;
    cuts[n++] = hi;
    if (lo < 0.0LF && 0.0LF < hi) cuts[n++] = 0.0LF;
    for (int k = 0; k < 2; k++) {
        double y = k == 0 ? y0 : y1;
        if (abs(y) < r) {
            double c = s_of(y, r);
            if (lo < c && c < hi) cuts[n++] = c;
            if (lo < -c && -c < hi) cuts[n++] = -c;
        }
    }
    for (int i = 1; i < n; i++) {
        double t = cuts[i];
        int j = i;
        while (j > 0 && cuts[j - 1] > t) {
            cuts[j] = cuts[j - 1];
            j--;
        }
        cuts[j] = t;
    }
    precise double total = 0.0LF;
    double a = cuts[0];
    for (int i = 1; i < n; i++) {
        double b = cuts[i];
        if (b == a) continue;
        double sm = s_of((a + b) * 0.5LF, r);
        if (!(min(y1, sm) <= max(y0, -sm))) {
            precise double w = b - a;
            double integral = (y1 >= sm || y0 <= -sm) ? integral_s(a, b, r) : 0.0LF;
            precise double top = y1 < sm ? y1 * w : integral;
            precise double bottom = y0 > -sm ? y0 * w : -integral;
            total += top - bottom;
        }
        a = b;
    }
    return min(max(total, 0.0LF), 1.0LF);
}

// The columns a disc touches in a row, and those it covers fully, clipped to [0, width].
bool profile(double cx, double y0, double y1, double r, out ivec4 p) {
    p = ivec4(0);
    if (r <= 0.0LF || y0 >= r || y1 <= -r) return false;
    double near_ = (y0 <= 0.0LF && 0.0LF <= y1) ? 0.0LF : min(abs(y0), abs(y1));
    double far_ = max(abs(y0), abs(y1));
    double lim = double(u_width) + 1.0LF;
    double wo = s_of(near_, r);
    double t0 = clamp(floor(cx - wo), -1.0LF, lim);
    double t1 = clamp(ceil(cx + wo), -1.0LF, lim);
    double f0;
    double f1;
    if (far_ < r) {
        double wi = s_of(far_, r);
        f0 = clamp(ceil(cx - wi), -1.0LF, lim);
        f1 = clamp(floor(cx + wi), -1.0LF, lim);
        if (f1 <= f0) {
            f0 = t1;
            f1 = t1;
        }
    } else {
        f0 = t1;
        f1 = t1;
    }
    double wd = double(u_width);
    p = ivec4(clamp(dvec4(t0, f0, f1, t1), 0.0LF, wd));
    return p.w > p.x;
}

int state(bool has, ivec4 p, int i) {
    if (!has || i < p.x || i >= p.w) return 0;
    return (p.y <= i && i < p.z) ? 2 : 1;
}

void main() {
    ivec2 px = pixel();
    int i = px.x;
    int j = px.y;
    if (i < 0 || i >= u_width) discard;
    double cx = v_c.x;
    double cy = v_c.y;
    double r_in = v_c.z;
    double r_out = v_c.w;
    if (u_aa == 0) {
        precise double dy = double(j) + 0.5LF - cy;
        if (abs(dy) > r_out) discard;
        // precise: the reference's left-to-right roundings (a sub-ulp hole
        // must vanish exactly as it does there, not by reassociation)
        precise double half_ = s_of(dy, r_out);
        precise double a = max(0.0LF, ceil(cx - half_ - 0.5LF));
        precise double b = min(double(u_width), floor(cx + half_ - 0.5LF) + 1.0LF);
        double di = double(i);
        if (!(a <= di && di < b)) discard;
        if (r_in > 0.0LF && abs(dy) < r_in) {
            precise double hole = s_of(dy, r_in);
            precise double h0 = floor(cx - hole - 0.5LF) + 1.0LF;
            precise double h1 = ceil(cx + hole - 0.5LF);
            if (h1 > h0 && h0 <= di && di < h1) discard;
        }
        paint(v_rgba, 1.0LF);
        return;
    }
    double y0 = double(j) - cy;
    double y1 = y0 + 1.0LF;
    ivec4 po;
    ivec4 pi;
    bool ho = profile(cx, y0, y1, r_out, po);
    bool hi = profile(cx, y0, y1, r_in, pi);
    int so = state(ho, po, i);
    int si = state(hi, pi, i);
    if (so == 0 || si == 2) discard;
    double cov;
    if (so == 2 && si == 0) {
        cov = 1.0LF;
    } else {
        double u0 = double(i) - cx;
        cov = so == 2 ? 1.0LF : cell_area(u0, u0 + 1.0LF, y0, y1, r_out);
        if (si == 1) {
            cov -= cell_area(u0, u0 + 1.0LF, y0, y1, r_in);
        }
    }
    paint(v_rgba, cov);
}
"""
)

# --- rects (and the background) ---

RECT_VS = (
    _HEADER
    + _VS_QUAD
    + _PAINT_COLUMNS
    + """
layout(std430, binding = 0) readonly buffer RX { float rx[]; };
layout(std430, binding = 1) readonly buffer RY { float ry[]; };
layout(std430, binding = 2) readonly buffer RW { float rw[]; };
layout(std430, binding = 3) readonly buffer RH { float rh[]; };
uniform double u_hx;      // half stroke widths
uniform double u_hy;
uniform int u_background; // 1: one rect from u_bg (float64 bounds), shared fill color
uniform dvec4 u_bg;
flat out dvec4 v_outer;   // x0, y0, x1, y1
flat out dvec4 v_inner;   // empty (x1 <= x0) when there is no hole
flat out uvec4 v_rgba;

void main() {
    int item = gl_InstanceID / u_parts;
    int part = gl_InstanceID % u_parts + u_first_part;
    uvec4 rgba = part_color(item, part);
    dvec4 outer;
    dvec4 inner = dvec4(0.0LF);
    bool visible = rgba.a != 0u;
    if (u_background == 1) {
        outer = u_bg;
    } else {
        double x = double(rx[item]);
        double y = double(ry[item]);
        double w = double(rw[item]);
        double h = double(rh[item]);
        precise double x1 = x + w;
        precise double y1 = y + h;
        if (part == 0) {
            outer = dvec4(x, y, x1, y1);
        } else {
            visible = visible && (u_hx > 0.0LF || u_hy > 0.0LF);
            precise dvec4 o = dvec4(x - u_hx, y - u_hy, x1 + u_hx, y1 + u_hy);
            precise dvec4 n = dvec4(x + u_hx, y + u_hy, x1 - u_hx, y1 - u_hy);
            outer = o;
            inner = n;
        }
    }
    visible = visible && outer.z > outer.x && outer.w > outer.y;
    if (!(inner.z > inner.x && inner.w > inner.y)) {
        inner = dvec4(0.0LF);
    }
    v_outer = outer;
    v_inner = inner;
    v_rgba = rgba;
    gl_Position = visible ? quad(floor(outer.xy), ceil(outer.zw)) : NOWHERE;
}
"""
)

RECT_FS = (
    _FS_HEADER
    + _FS_BLEND
    + """
flat in dvec4 v_outer;
flat in dvec4 v_inner;
flat in uvec4 v_rgba;

double overlap(int i, double lo, double hi) {
    precise double v = min(double(i) + 1.0LF, hi) - max(double(i), lo);
    return max(0.0LF, v);
}

void main() {
    ivec2 px = pixel();
    int i = px.x;
    int j = px.y;
    if (i < 0 || i >= u_width) discard;
    bool has_inner = v_inner.z > v_inner.x;
    if (u_aa == 0) {
        double wd = double(u_width);
        double di = double(i);
        double dj = double(j);
        double a = clamp(ceil(v_outer.x - 0.5LF), 0.0LF, wd);
        double b = clamp(ceil(v_outer.z - 0.5LF), 0.0LF, wd);
        if (!(a <= di && di < b)) discard;
        if (!(ceil(v_outer.y - 0.5LF) <= dj && dj < ceil(v_outer.w - 0.5LF))) discard;
        if (has_inner) {
            double h0 = clamp(ceil(v_inner.x - 0.5LF), 0.0LF, wd);
            double h1 = clamp(ceil(v_inner.z - 0.5LF), 0.0LF, wd);
            double r0 = ceil(v_inner.y - 0.5LF);
            double r1 = ceil(v_inner.w - 0.5LF);
            if (h1 > h0 && r1 > r0 && r0 <= dj && dj < r1 && h0 <= di && di < h1) discard;
        }
        paint(v_rgba, 1.0LF);
        return;
    }
    double cy_out = overlap(j, v_outer.y, v_outer.w);
    double cy_in = has_inner ? overlap(j, v_inner.y, v_inner.w) : 0.0LF;
    precise double cov = overlap(i, v_outer.x, v_outer.z) * cy_out;
    if (cy_in != 0.0LF) {
        cov -= overlap(i, v_inner.x, v_inner.z) * cy_in;
    }
    paint(v_rgba, cov);
}
"""
)

# --- layers ---

LAYER_VS = """#version 430 core
void main() {
    int v = gl_VertexID;
    gl_Position = vec4((v & 1) != 0 ? 1.0 : -1.0, (v & 2) != 0 ? 1.0 : -1.0, 0.0, 1.0);
}
"""

LAYER_FS = (
    _FS_HEADER
    + _FS_BLEND
    + """
uniform usampler2D u_layer;
uniform double u_opacity;

void main() {
    uvec4 l = texelFetch(u_layer, ivec2(gl_FragCoord.xy), 0);
    if (l.a == 0u) discard;
    precise double k = 1.0LF - double(l.a) / 255.0LF * u_opacity;
    precise dvec4 v = dvec4(l) * u_opacity + dvec4(o_color) * k + 0.5LF;
    o_color = uvec4(floor(v));
}
"""
)

# --- polygons: binning, exact-area coverage per item row, cover ---

_POLY_BUFFERS = """
layout(std430, binding = 0) readonly buffer XY { float xy[]; };          // vertices of the chunk
layout(std430, binding = 1) readonly buffer CStart { uint cstart[]; };   // nc + 1 vertex starts
layout(std430, binding = 2) readonly buffer IStart { uint istart[]; };   // ni + 1 contour starts
layout(std430, binding = 3) readonly buffer Info { uvec2 info[]; };      // color, rule per item
layout(std430, binding = 4) buffer YRange { int yrange[]; };             // rows per item (lo, hi)
layout(std430, binding = 5) buffer RBase { uint rbase[]; };              // ni + 1 slot starts
layout(std430, binding = 6) buffer Count { uint cnt[]; };                // entries per slot
layout(std430, binding = 7) buffer XRange { int xrange[]; };             // slot columns (lo, hi)
layout(std430, binding = 8) buffer EOff { uint eoff[]; };                // R + 1 entry starts
layout(std430, binding = 9) buffer Rec { dvec4 rec[]; };                 // 2 per entry
layout(std430, binding = 10) buffer COff { uint coff[]; };               // R + 1 column starts
layout(std430, binding = 11) buffer Acc { double acc[]; };               // cells | deltas
layout(std430, binding = 12) buffer Cuts { double cuts[]; };             // row scratch (8n + 4)
layout(std430, binding = 13) buffer Pcs { dvec4 pcs[]; };                // piece scratch
layout(std430, binding = 14) buffer Desc { ivec4 desc[]; };              // x0, row, w, item
"""

POLY_CS = (
    _HEADER
    + _POLY_BUFFERS
    + """
layout(local_size_x = 64) in;
uniform uint u_n;        // invocations (vertices or slots)
uniform uint u_stride;   // invocations per row of the dispatch grid
uniform uint u_v0;       // absolute index of the chunk's first vertex
uniform uint u_k0;       // absolute index of the chunk's first contour
uniform uint u_nc;       // contours in the chunk
uniform uint u_ni;       // items in the chunk
uniform int u_rlo;       // rows [u_rlo, u_rhi) are rendered
uniform int u_rhi;
uniform int u_mask;      // 1: glyph masks (info.y = rule | sub << 1 | width << 9)

// The item's canvas: the whole width, or (glyph masks) the mask's own width,
// with the vertices moved by the subpixel offset (DISPLAYLIST.md 4, "Glyphs").
int g_width;
double g_fx;
double g_fy;

void set_item(uint item) {
    if (u_mask != 0) {
        uint y = info[item].y;
        g_width = int(y >> 9u);
        g_fx = double((y >> 1u) & 15u) / 16.0LF;
        g_fy = double((y >> 5u) & 15u) / 16.0LF;
    } else {
        g_width = u_width;
        g_fx = 0.0LF;
        g_fy = 0.0LF;
    }
}

uint gid() { return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * u_stride; }

// --- edges: the reference's _add_edge (cut at x = 0 and x = width, clipped to the rows) ---

struct Piece { dvec4 a; dvec4 b; };  // a: lo, hi, xa, ya; b: dx, dy, direction, key

int edge_pieces(uint va, out Piece P[3], out uint item) {
    item = 0u;
    uint lo = 0u;
    uint hi = u_nc;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (cstart[mid] <= va) lo = mid; else hi = mid;
    }
    uint c = lo;
    uint st = cstart[c];
    uint n = cstart[c + 1u] - st;
    if (n < 3u) return 0;
    uint ca = u_k0 + c;
    lo = 0u;
    hi = u_ni;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (istart[mid] <= ca) lo = mid; else hi = mid;
    }
    item = lo;
    set_item(item);
    if ((info[item].x >> 24) == 0u) return 0;
    uint pv = va == st ? st + n - 1u : va - 1u;
    precise double xa = double(xy[2u * (pv - u_v0)]);
    precise double ya = double(xy[2u * (pv - u_v0) + 1u]);
    precise double xb = double(xy[2u * (va - u_v0)]);
    precise double yb = double(xy[2u * (va - u_v0) + 1u]);
    if (u_mask != 0) {
        xa += g_fx;
        ya += g_fy;
        xb += g_fx;
        yb += g_fy;
    }
    if (ya == yb) return 0;
    double dir = 1.0LF;
    if (ya > yb) {
        double t = xa; xa = xb; xb = t;
        t = ya; ya = yb; yb = t;
        dir = -1.0LF;
    }
    double ylo = double(u_rlo);
    double yhi = double(u_rhi);
    if (yb <= ylo || ya >= yhi) return 0;
    precise double dx = xb - xa;
    precise double dy = yb - ya;
    double width = double(g_width);
    double cut[4];
    int nc = 0;
    cut[nc++] = ya;
    cut[nc++] = yb;
    for (int k = 0; k < 2; k++) {
        double bound = k == 0 ? 0.0LF : width;
        precise double side = (xa - bound) * (xb - bound);
        if (side < 0.0LF) {
            precise double y = ya + dy * ((bound - xa) / dx);
            if (ya < y && y < yb) cut[nc++] = y;
        }
    }
    for (int i = 1; i < nc; i++) {
        double t = cut[i];
        int j = i;
        while (j > 0 && cut[j - 1] > t) { cut[j] = cut[j - 1]; j--; }
        cut[j] = t;
    }
    int np = 0;
    for (int i = 0; i + 1 < nc; i++) {
        double p = cut[i];
        double q = cut[i + 1];
        double plo = max(p, ylo);
        double phi = min(q, yhi);
        if (phi <= plo) continue;
        precise double xm = xa + dx * (((p + q) * 0.5LF - ya) / dy);
        double key = double(va) * 4.0LF + double(i);
        if (xm <= 0.0LF) {
            P[np].a = dvec4(plo, phi, 0.0LF, ya);
            P[np].b = dvec4(0.0LF, dy, dir, key);
        } else if (xm >= width) {
            P[np].a = dvec4(plo, phi, width, ya);
            P[np].b = dvec4(0.0LF, dy, dir, key);
        } else {
            P[np].a = dvec4(plo, phi, xa, ya);
            P[np].b = dvec4(dx, dy, dir, key);
        }
        np++;
    }
    return np;
}

// x of a piece at height y, clamped to [0, width] (the reference's _x)
double xat(dvec4 a, dvec4 b, double y) {
    precise double x = a.z + b.x * ((y - a.w) / b.y);
    return clamp(x, 0.0LF, double(g_width));
}

#if PASS == 0
// Rows touched by each item.
void main() {
    uint g = gid();
    if (g >= u_n) return;
    Piece P[3];
    uint item;
    int np = edge_pieces(u_v0 + g, P, item);
    for (int k = 0; k < np; k++) {
        int r0 = int(floor(P[k].a.x));
        int r1 = int(ceil(P[k].a.y));
        if (r1 > r0) {
            atomicMin(yrange[2u * item], r0);
            atomicMax(yrange[2u * item + 1u], r1);
        }
    }
}
#elif PASS == 1 || PASS == 3
// PASS 1: count the entries of each slot (item row) and its column range.
// PASS 3: scatter the pieces into their slots.
void main() {
    uint g = gid();
    if (g >= u_n) return;
    Piece P[3];
    uint item;
    int np = edge_pieces(u_v0 + g, P, item);
    for (int k = 0; k < np; k++) {
        int r0 = int(floor(P[k].a.x));
        int r1 = int(ceil(P[k].a.y));
        int ylo = yrange[2u * item];
        int yhi = yrange[2u * item + 1u];
        r0 = max(r0, ylo);
        r1 = min(r1, yhi);
        for (int r = r0; r < r1; r++) {
            uint s = rbase[item] + uint(r - ylo);
            if (s >= rbase[item + 1u]) break;
#if PASS == 1
            atomicAdd(cnt[s], 1u);
            double ya = max(P[k].a.x, double(r));
            double yb = min(P[k].a.y, double(r + 1));
            double x0 = xat(P[k].a, P[k].b, ya);
            double x1 = xat(P[k].a, P[k].b, yb);
            atomicMin(xrange[2u * s], int(floor(min(x0, x1))) - 1);
            atomicMax(xrange[2u * s + 1u], int(floor(max(x0, x1))));
#else
            uint idx = atomicAdd(cnt[s], 1u);
            uint e = eoff[s] + idx;
            if (e < eoff[s + 1u]) {
                rec[2u * e] = P[k].a;
                rec[2u * e + 1u] = P[k].b;
            }
#endif
        }
    }
}
#elif PASS == 2
// Per slot: its item, row and column range; the width goes to coff for the prefix sum.
void main() {
    uint s = gid();
    if (s >= u_n) return;
    uint lo = 0u;
    uint hi = u_ni;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (rbase[mid] <= s) lo = mid; else hi = mid;
    }
    uint item = lo;
    set_item(item);
    int row = yrange[2u * item] + int(s - rbase[item]);
    int x0 = max(0, xrange[2u * s]);
    int x1 = min(g_width, xrange[2u * s + 1u] + 2);
    int w = cnt[s] == 0u ? 0 : max(0, x1 - x0);
    desc[s] = ivec4(x0, row, w, int(item));
    coff[s] = uint(w);
}
#elif PASS == 4
// Per slot: the reference's row coverage (exact area, crossings cut exactly).
int g_x0;
int g_w;
uint g_cb;
bool g_evenodd;

void add_cell(int c, double v) {
    int k = c - g_x0;
    if (k >= 0 && k < g_w) acc[g_cb + uint(k)] += v;
}

void add_delta(int c, double v) {
    int k = c - g_x0;
    if (k >= 0 && k < g_w) acc[g_cb + uint(g_w + k)] += v;
}

void edge_area(double xa, double xb, double h) {
    if (xa > xb) { double t = xa; xa = xb; xb = t; }
    int c0 = int(xa);
    if (c0 >= g_width) return;
    int c1 = max(c0, int(ceil(xb)) - 1);
    if (c0 == c1) {
        precise double v = h * (double(c0 + 1) - (xa + xb) * 0.5LF);
        add_cell(c0, v);
    } else {
        precise double dydx = h / (xb - xa);
        int cend = min(c1, g_width - 1);
        for (int c = c0; c <= cend; c++) {
            double dc = double(c);
            double p = xa > dc ? xa : dc;
            double q = xb < dc + 1.0LF ? xb : dc + 1.0LF;
            precise double left = dc > xa ? dc - xa : 0.0LF;
            precise double v = dydx * ((q - p) * (double(c + 1) - (p + q) * 0.5LF) + left);
            add_cell(c, v);
        }
    }
    if (c1 + 1 < g_width) add_delta(c1 + 1, h);
}

bool inside_(int w) { return g_evenodd ? (w & 1) == 1 : w != 0; }

int role_(int wl, int d) {
    if (g_evenodd) return (wl & 1) != 0 ? -1 : 1;
    if (wl == 0) return 1;
    return wl + d == 0 ? -1 : 0;
}

bool pc_less(dvec4 u, dvec4 v) {
    if (u.x != v.x) return u.x < v.x;
    if (u.y != v.y) return u.y < v.y;
    return u.z < v.z;
}

const uint GAPS[16] = uint[](510801u, 227023u, 100899u, 44844u, 19930u, 8858u, 3937u, 1750u,
                             701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);

void sort_pcs(uint base, uint n) {
    for (int g = 0; g < 16; g++) {
        uint gap = GAPS[g];
        for (uint i = gap; i < n; i++) {
            dvec4 t = pcs[base + i];
            uint j = i;
            while (j >= gap && pc_less(t, pcs[base + j - gap])) {
                pcs[base + j] = pcs[base + j - gap];
                j -= gap;
            }
            pcs[base + j] = t;
        }
    }
}

void sort_cuts(uint base, uint n) {
    for (int g = 0; g < 16; g++) {
        uint gap = GAPS[g];
        for (uint i = gap; i < n; i++) {
            double t = cuts[base + i];
            uint j = i;
            while (j >= gap && t < cuts[base + j - gap]) {
                cuts[base + j] = cuts[base + j - gap];
                j -= gap;
            }
            cuts[base + j] = t;
        }
    }
}

// Entries of the slot in the reference's edge order: by top, then by creation (key).
bool rec_less(uint e, uint f) {
    double ye = rec[2u * e].x;
    double yf = rec[2u * f].x;
    if (ye != yf) return ye < yf;
    return rec[2u * e + 1u].w < rec[2u * f + 1u].w;
}

void sort_rec(uint base, uint n) {
    for (int g = 0; g < 16; g++) {
        uint gap = GAPS[g];
        for (uint i = gap; i < n; i++) {
            dvec4 ta = rec[2u * (base + i)];
            dvec4 tb = rec[2u * (base + i) + 1u];
            uint j = i;
            while (j >= gap) {
                uint f = base + j - gap;
                dvec4 fa = rec[2u * f];
                dvec4 fb = rec[2u * f + 1u];
                bool less = ta.x != fa.x ? ta.x < fa.x : tb.w < fb.w;
                if (!less) break;
                rec[2u * (base + j)] = fa;
                rec[2u * (base + j) + 1u] = fb;
                j -= gap;
            }
            rec[2u * (base + j)] = ta;
            rec[2u * (base + j) + 1u] = tb;
        }
    }
}

void accumulate(double h, uint base, uint m, int w0) {
    int winding = w0;
    bool inside = inside_(w0);
    for (uint t = 0u; t < m; t++) {
        dvec4 p = pcs[base + t];
        winding += int(p.w);
        bool now = inside_(winding);
        if (now != inside) {
            edge_area(p.x, p.y, now ? h : -h);
            inside = now;
        }
    }
}

bool key_less(double y, int c, uint q, double y2, int c2, uint q2) {
    if (y != y2) return y < y2;
    if (c != c2) return c < c2;
    return q < q2;
}

void crossing_band(double a, double b, uint base, uint m, int w0) {
    precise double h = b - a;
    int winding = w0;
    for (uint i = 0u; i < m; i++) {
        dvec4 P = pcs[base + i];
        int d = int(P.w);
        int role = role_(winding, d);
        uint e = uint(P.z);
        dvec4 ra = rec[2u * e];
        dvec4 rb = rec[2u * e + 1u];
        int w = winding;
        double top = a;
        double x_top = P.x;
        bool have_last = false;
        double ly = 0.0LF;
        int lc = 0;
        uint lq = 0u;
        while (true) {
            bool found = false;
            double by = 0.0LF;
            int bc = 0;
            uint bq = 0u;
            for (uint q = 0u; q < m; q++) {
                if (q == i) continue;
                dvec4 Q = pcs[base + q];
                double y;
                int ch;
                if (q < i) {
                    if (!(Q.y > P.y)) continue;
                    precise double gap = P.x - Q.x;
                    precise double yy = a + h * (gap / (gap + (Q.y - P.y)));
                    y = yy;
                    ch = -int(Q.w);
                } else {
                    if (!(P.y > Q.y)) continue;
                    precise double gap = Q.x - P.x;
                    precise double yy = a + h * (gap / (gap + (P.y - Q.y)));
                    y = yy;
                    ch = int(Q.w);
                }
                if (have_last && !key_less(ly, lc, lq, y, ch, q)) continue;
                if (!found || key_less(y, ch, q, by, bc, bq)) {
                    found = true;
                    by = y;
                    bc = ch;
                    bq = q;
                }
            }
            if (!found) break;
            have_last = true;
            ly = by;
            lc = bc;
            lq = bq;
            w += bc;
            int nr = role_(w, d);
            if (nr == role) continue;
            if (by > top) {
                double x = xat(ra, rb, by);
                if (role != 0) edge_area(x_top, x, double(role) * (by - top));
                top = by;
                x_top = x;
            }
            role = nr;
        }
        if (role != 0 && b > top) edge_area(x_top, P.y, double(role) * (b - top));
        winding += d;
    }
}

const double CLUSTER_WORK = 1024.0LF;  // the reference's scanline.CLUSTER_WORK

// Change events (height, code) of the row clusters, sorted by height, then code.
void sort_events(uint base, uint n) {
    for (int g = 0; g < 16; g++) {
        uint gap = GAPS[g];
        for (uint i = gap; i < n; i++) {
            double th = cuts[base + 2u * i];
            double tc = cuts[base + 2u * i + 1u];
            uint j = i;
            while (j >= gap) {
                double fh = cuts[base + 2u * (j - gap)];
                double fc = cuts[base + 2u * (j - gap) + 1u];
                if (!(th < fh || (th == fh && tc < fc))) break;
                cuts[base + 2u * j] = fh;
                cuts[base + 2u * j + 1u] = fc;
                j -= gap;
            }
            cuts[base + 2u * j] = th;
            cuts[base + 2u * j + 1u] = tc;
        }
    }
}

// The reference's _clusters for the slot's n entries (rec[e0..], in edge
// order). Writes, per position p of the cluster order, cuts[cb + p] =
// 2 * entry rank + (1 if p ends a cluster): clusters left to right, each
// in edge order. Scratch: pcs[e0..e0+n), events at cuts[cb + 3n + 2..],
// the difference array at cuts[cb + 7n + 2..] (n + 1).
void cluster_row(uint e0, uint n, uint cb, double top, double bottom) {
    bool nan_ = false;
    for (uint t = 0u; t < n; t++) {
        dvec4 ra = rec[2u * (e0 + t)];
        dvec4 rb = rec[2u * (e0 + t) + 1u];
        double x0 = xat(ra, rb, ra.x > top ? ra.x : top);
        double x1 = xat(ra, rb, ra.y < bottom ? ra.y : bottom);
        if (isnan(x0) || isnan(x1)) nan_ = true;
        pcs[e0 + t] = x0 <= x1 ? dvec4(x0, x1, double(t), 0.0LF) : dvec4(x1, x0, double(t), 0.0LF);
    }
    if (nan_) {  // no order: one cluster
        for (uint t = 0u; t < n; t++) cuts[cb + t] = double(2u * t + (t + 1u == n ? 1u : 0u));
        return;
    }
    sort_pcs(e0, n);  // x order: (min x, max x, rank)
    uint ev = cb + 3u * n + 2u;
    uint ne = 0u;
    for (uint p = 0u; p < n; p++) {
        uint t = uint(pcs[e0 + p].z);
        dvec4 ra = rec[2u * (e0 + t)];
        int d = int(rec[2u * (e0 + t) + 1u].z);
        if (ra.x > top) {
            cuts[ev + 2u * ne] = ra.x;
            cuts[ev + 2u * ne + 1u] = double(2u * p + (d > 0 ? 1u : 0u));
            ne++;
        }
        if (ra.y < bottom) {
            cuts[ev + 2u * ne] = ra.y;
            cuts[ev + 2u * ne + 1u] = double(2u * p + (d < 0 ? 1u : 0u));
            ne++;
        }
    }
    sort_events(ev, ne);
    uint dif = cb + 7u * n + 2u;
    for (uint p = 0u; p <= n; p++) cuts[dif + p] = 0.0LF;
    // Per height, the positions between two events where the summed change
    // of everything up to them is not zero are marked.
    uint q = 0u;
    while (q < ne) {
        double y = cuts[ev + 2u * q];
        int sum = 0;
        while (q < ne && cuts[ev + 2u * q] == y) {
            uint pos = uint(cuts[ev + 2u * q + 1u]) >> 1;
            while (q < ne && cuts[ev + 2u * q] == y && (uint(cuts[ev + 2u * q + 1u]) >> 1) == pos) {
                sum += (uint(cuts[ev + 2u * q + 1u]) & 1u) == 1u ? 1 : -1;
                q++;
            }
            if (sum != 0) {
                uint next = (q < ne && cuts[ev + 2u * q] == y)
                    ? uint(cuts[ev + 2u * q + 1u]) >> 1 : n;
                cuts[dif + pos] += 1.0LF;
                cuts[dif + next] -= 1.0LF;
            }
        }
    }
    // Cluster ids: a new one at a gap in x where nothing is marked.
    double g = 0.0LF;
    double reach = pcs[e0].y;
    double marked = 0.0LF;
    for (uint p = 0u; p < n; p++) {
        dvec4 P = pcs[e0 + p];
        if (p > 0u && P.x > reach && marked == 0.0LF) g += 1.0LF;
        if (P.y > reach) reach = P.y;
        marked += cuts[dif + p];
        pcs[e0 + p] = dvec4(g, P.z, 0.0LF, 0.0LF);
    }
    sort_pcs(e0, n);  // (cluster, rank)
    for (uint p = 0u; p < n; p++) {
        bool last = p + 1u == n || pcs[e0 + p + 1u].x != pcs[e0 + p].x;
        cuts[cb + p] = 2.0LF * pcs[e0 + p].y + (last ? 1.0LF : 0.0LF);
    }
}

// Fill the cluster at positions [p0, p1) of the cluster order, entered with
// winding w0; returns its net direction.
int row_part(uint e0, uint n, uint cb, uint p0, uint p1, double top, double bottom, int w0) {
    uint gc = cb + n;
    uint nc = 0u;
    int net = 0;
    cuts[gc + nc++] = top;
    cuts[gc + nc++] = bottom;
    for (uint p = p0; p < p1; p++) {
        uint e = e0 + (uint(cuts[cb + p]) >> 1);
        dvec4 ra = rec[2u * e];
        if (ra.x > top) cuts[gc + nc++] = ra.x;
        if (ra.y < bottom) cuts[gc + nc++] = ra.y;
        if (ra.x <= top) net += int(rec[2u * e + 1u].z);
    }
    sort_cuts(gc, nc);
    double a = cuts[gc];
    for (uint q = 1u; q < nc; q++) {
        double b = cuts[gc + q];
        if (b == a) continue;
        uint m = 0u;
        for (uint p = p0; p < p1; p++) {
            uint e = e0 + (uint(cuts[cb + p]) >> 1);
            dvec4 ra = rec[2u * e];
            dvec4 rb = rec[2u * e + 1u];
            if (ra.x <= a && ra.y >= b) {
                pcs[e0 + m] = dvec4(xat(ra, rb, a), xat(ra, rb, b), double(e), rb.z);
                m++;
            }
        }
        if (m > 0u) {
            sort_pcs(e0, m);
            bool crossing = false;
            for (uint t = 1u; t < m; t++) {
                if (pcs[e0 + t].y < pcs[e0 + t - 1u].y) {
                    crossing = true;
                    break;
                }
            }
            if (crossing) {
                crossing_band(a, b, e0, m, w0);
            } else {
                accumulate(b - a, e0, m, w0);
            }
        }
        a = b;
    }
    return net;
}

void main() {
    uint s = gid();
    if (s >= u_n) return;
    ivec4 dsc = desc[s];
    g_x0 = dsc.x;
    g_w = dsc.z;
    int j = dsc.y;
    uint item = uint(dsc.w);
    g_cb = 2u * coff[s];
    set_item(item);
    g_evenodd = (info[item].y & 1u) == 1u;
    uint e0 = eoff[s];
    uint n = eoff[s + 1u] - e0;
    if (n == 0u || g_w <= 0) return;
    sort_rec(e0, n);
    if (u_aa == 0) {
        // Sampled at the pixel centers of the row (the reference's _fill_sampled).
        double yc = double(j) + 0.5LF;
        uint m = 0u;
        for (uint t = 0u; t < n; t++) {
            dvec4 ra = rec[2u * (e0 + t)];
            dvec4 rb = rec[2u * (e0 + t) + 1u];
            if (ra.x <= yc && ra.y > yc) {
                pcs[e0 + m] = dvec4(xat(ra, rb, yc), rb.z, 0.0LF, 0.0LF);
                m++;
            }
        }
        sort_pcs(e0, m);
        int winding = 0;
        double start = 0.0LF;
        for (uint t = 0u; t < m; t++) {
            dvec4 p = pcs[e0 + t];
            bool was = inside_(winding);
            winding += int(p.y);
            bool now = inside_(winding);
            if (now && !was) {
                start = p.x;
            } else if (was && !now) {
                int p0 = max(0, int(ceil(start - 0.5LF)));
                int p1 = min(g_width, int(ceil(p.x - 0.5LF)));
                for (int c = p0; c < p1; c++) {
                    int k = c - g_x0;
                    if (k >= 0 && k < g_w) acc[g_cb + uint(k)] = 1.0LF;
                }
            }
        }
        return;
    }
    double top = double(j);
    double bottom = top + 1.0LF;
    uint cb = 8u * e0 + 4u * s;
    // Clusters of the row (the reference's _fill_coverage): one, in edge
    // order, unless (edge ends inside the row) x (edges) > CLUSTER_WORK.
    uint ends = 0u;
    for (uint t = 0u; t < n; t++) {
        dvec4 ra = rec[2u * (e0 + t)];
        if (ra.x > top) ends++;
        if (ra.y < bottom) ends++;
    }
    if (double(ends) * double(n) > CLUSTER_WORK) {
        cluster_row(e0, n, cb, top, bottom);
    } else {
        for (uint t = 0u; t < n; t++) cuts[cb + t] = double(2u * t + (t + 1u == n ? 1u : 0u));
    }
    int winding = 0;
    uint p0 = 0u;
    while (p0 < n) {
        uint p1 = p0;
        while ((uint(cuts[cb + p1]) & 1u) == 0u) p1++;
        p1++;
        winding += row_part(e0, n, cb, p0, p1, top, bottom, winding);
        p0 = p1;
    }
    // Running sum of the deltas: coverage per column, written over the cells.
    precise double run = 0.0LF;
    for (int k = 0; k < g_w; k++) {
        run += acc[g_cb + uint(g_w + k)];
        precise double cov = run + acc[g_cb + uint(k)];
        acc[g_cb + uint(k)] = cov;
    }
}
#endif
"""
)

COVER_VS = (
    _HEADER
    + _VS_QUAD
    + """
layout(std430, binding = 14) readonly buffer Desc { ivec4 desc[]; };
flat out int v_slot;

void main() {
    int s = gl_InstanceID;
    ivec4 d = desc[s];
    v_slot = s;
    gl_Position = d.z > 0
        ? quad(dvec2(double(d.x), double(d.y)), dvec2(double(d.x + d.z), double(d.y + 1)))
        : NOWHERE;
}
"""
)

COVER_FS = (
    _FS_HEADER
    + _FS_BLEND
    + """
layout(std430, binding = 3) readonly buffer Info { uvec2 info[]; };
layout(std430, binding = 10) readonly buffer COff { uint coff[]; };
layout(std430, binding = 11) readonly buffer Acc { double acc[]; };
layout(std430, binding = 14) readonly buffer Desc { ivec4 desc[]; };
flat in int v_slot;

void main() {
    ivec4 d = desc[v_slot];
    int k = pixel().x - d.x;
    if (k < 0 || k >= d.z) discard;
    double cov = acc[2u * coff[v_slot] + uint(k)];
    paint(unpack_rgba(info[d.w].x), cov);
}
"""
)

# --- glyph masks: pack, sum per label, cover ---

_CS_INDEX = """
layout(local_size_x = 64) in;
uniform uint u_n;        // invocations
uniform uint u_stride;   // invocations per row of the dispatch grid

uint gid() { return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * u_stride; }
"""

# After the polygon passes on mask canvases (u_mask = 1): each slot's row
# coverage, snapped the reference's way (a span is emitted only above
# COVERAGE_EPS, snapped to 1 within it), goes to its mask's row. The masks'
# ranges were zeroed first, so pixels without a slot stay 0.
GLYPH_PACK_CS = (
    "#version 430 core\n"
    + _CS_INDEX
    + """
layout(std430, binding = 0) readonly buffer MBase { uint mbase[]; };     // per item: mask start
layout(std430, binding = 1) buffer Masks { double masks[]; };
layout(std430, binding = 3) readonly buffer Info { uvec2 info[]; };      // color, rule | sub | w
layout(std430, binding = 10) readonly buffer COff { uint coff[]; };
layout(std430, binding = 11) readonly buffer Acc { double acc[]; };
layout(std430, binding = 14) readonly buffer Desc { ivec4 desc[]; };     // x0, row, w, item

void main() {
    uint s = gid();
    if (s >= u_n) return;
    ivec4 d = desc[s];
    if (d.z <= 0) return;
    uint item = uint(d.w);
    uint w = info[item].y >> 9u;
    uint base = mbase[item] + uint(d.y) * w + uint(d.x);
    uint cb = 2u * coff[s];
    for (int k = 0; k < d.z; k++) {
        double c = acc[cb + uint(k)];
        masks[base + uint(k)] = c > 1e-9LF ? (c >= 1.0LF - 1e-9LF ? 1.0LF : c) : 0.0LF;
    }
}
"""
)

# One glyph rank: every entry is the k-th visible glyph of a different label,
# clipped to its label's band, so each invocation (one pixel of one entry)
# owns its accumulator cell. Entry: (mask start, accumulator start, columns,
# mask width), (accumulator row length, 0, 0, 0); pre: pixel prefix sums.
GLYPH_ACC_CS = (
    "#version 430 core\n"
    + _CS_INDEX
    + """
layout(std430, binding = 0) readonly buffer Ent { uvec4 ent[]; };
layout(std430, binding = 1) readonly buffer Pre { uint pre[]; };
layout(std430, binding = 2) readonly buffer Masks { double masks[]; };
layout(std430, binding = 3) buffer LAcc { double lacc[]; };
uniform uint u_e0;   // the rank's entries [u_e0, u_e1)
uniform uint u_e1;

void main() {
    uint g = gid();
    if (g >= u_n) return;
    uint p = pre[u_e0] + g;
    uint lo = u_e0;
    uint hi = u_e1;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (pre[mid] <= p) lo = mid; else hi = mid;
    }
    uvec4 e = ent[2u * lo];
    uint bw = ent[2u * lo + 1u].x;
    uint i = p - pre[lo];
    uint r = i / e.z;
    uint c = i - r * e.z;
    uint a = e.y + r * bw + c;
    precise double v = lacc[a] + masks[e.x + r * e.w + c];
    lacc[a] = v;
}
"""
)

# One instance per label band: (accumulator start, x0, y0, columns), (y1, color).
GLYPH_COVER_VS = (
    _HEADER
    + _VS_QUAD
    + """
layout(std430, binding = 4) readonly buffer Labels { ivec4 labels[]; };
flat out int v_label;

void main() {
    int s = gl_InstanceID;
    ivec4 a = labels[2 * s];
    ivec4 b = labels[2 * s + 1];
    v_label = s;
    gl_Position = a.w > 0 && b.x > a.z
        ? quad(dvec2(double(a.y), double(a.z)), dvec2(double(a.y + a.w), double(b.x)))
        : NOWHERE;
}
"""
)

GLYPH_COVER_FS = (
    _FS_HEADER
    + _FS_BLEND
    + """
layout(std430, binding = 3) readonly buffer LAcc { double lacc[]; };
layout(std430, binding = 4) readonly buffer Labels { ivec4 labels[]; };
flat in int v_label;

void main() {
    ivec4 a = labels[2 * v_label];
    ivec4 b = labels[2 * v_label + 1];
    ivec2 q = pixel() - a.yz;
    if (q.x < 0 || q.x >= a.w || q.y < 0 || pixel().y >= b.x) discard;
    double cov = lacc[uint(a.x) + uint(q.y) * uint(a.w) + uint(q.x)];
    paint(unpack_rgba(uint(b.y)), cov < 1.0LF ? cov : 1.0LF);
}
"""
)
