"""Maps, moving air and type. Everything is drawn at W x H (1920 x 1080); a still camera with a slow push.

View      an azimuthal map (ortho = globe, stereo = regional) with a dark relief base, drawn once
Flow      drifting air that any runner can start part-way through and match its neighbours
Kit       fonts, labels, leader lines, colour keys
"""
import json, os
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(HERE, "..", "assets")
W, H, FPS = 1920, 1080, 30
INK, SEA, SEA2, LAND = (10, 15, 34), (11, 18, 42), (19, 31, 63), (43, 54, 88)
IVORY, MUTED, APRICOT, GOLD, TEAL, ROSE, BLUE = (247, 241, 230), (200, 208, 228), (247, 178, 122), (250, 217, 155), (104, 208, 204), (238, 128, 120), (112, 158, 232)
cv2.setNumThreads(int(os.environ.get("UTJ_THREADS", 4)))

def ease(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def fade(t, a, b=1e9, d=.8): return float(ease((t - a) / d) * ease((b - t) / d + 0.0 if b < 1e8 else 1))
def ramp(stops):
    """stops: [(value, (r, g, b), alpha)] -> f(field) -> rgb float32, alpha"""
    v = np.array([s[0] for s in stops], np.float32); c = np.array([s[1] for s in stops], np.float32); a = np.array([s[2] for s in stops], np.float32)
    lo, hi, n = v[0], v[-1], 1024; x = np.linspace(lo, hi, n); L = np.stack([np.interp(x, v, q) for q in (c[:, 0], c[:, 1], c[:, 2], a)], 1).astype(np.float32)
    def f(z): i = np.clip((np.nan_to_num(z, nan=lo) - lo) / (hi - lo) * (n - 1), 0, n - 1).astype(np.int32); q = L[i]; return q[..., :3], q[..., 3]
    f.stops = stops; return f

# ── maps ────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(None)
def dem(name):
    z = np.load(f"{A}/geo/dem_{name}.npz"); return z["dem"].astype(np.float32), 256 * 2 ** int(z["z"]), float(z["ox"]), float(z["oy"])

@lru_cache(None)
def rings(name):
    out = []
    for f in json.load(open(f"{A}/geo/{name}.geojson"))["features"]:
        g = f["geometry"]; t = g["type"]; c = g["coordinates"]
        for poly in ([c] if t in ("Polygon", "MultiLineString") else c if t == "MultiPolygon" else [[c]]):
            out += [np.asarray(r, np.float64)[:, :2] for r in poly]
    return out

class View:
    def __init__(s, lon, lat, km_px, kind="stereo", cx=.5, cy=.5, relief=1.0, demname="atlantic", coast="ne_10m_land", borders=0.0, grat=True):
        s.lon0, s.lat0, s.kind, s.R = np.radians(lon), np.radians(lat), kind, 6371 / km_px; s.cx, s.cy = W * cx, H * cy
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); s.lon, s.lat, s.inside = s.inv(xx, yy); s.km = km_px
        s.base = s._base(demname, coast, borders, relief, grat); s._maps = {}
    def fwd(s, lon, lat):
        l, p = np.radians(np.asarray(lon, float)) - s.lon0, np.radians(np.asarray(lat, float)); cc = np.sin(s.lat0) * np.sin(p) + np.cos(s.lat0) * np.cos(p) * np.cos(l)
        k = np.ones_like(cc) if s.kind == "ortho" else 2 / np.maximum(1 + cc, .05)
        return s.cx + s.R * k * np.cos(p) * np.sin(l), s.cy - s.R * k * (np.cos(s.lat0) * np.sin(p) - np.sin(s.lat0) * np.cos(p) * np.cos(l)), cc > (0.02 if s.kind == "ortho" else -.5)
    def inv(s, x, y):
        X, Y = (x - s.cx) / s.R, (s.cy - y) / s.R; r = np.hypot(X, Y) + 1e-9; ok = r < 1 if s.kind == "ortho" else np.ones_like(r, bool)
        c = np.arcsin(np.minimum(r, 1)) if s.kind == "ortho" else 2 * np.arctan(r / 2)
        lat = np.arcsin(np.clip(np.cos(c) * np.sin(s.lat0) + Y * np.sin(c) * np.cos(s.lat0) / r, -1, 1)); lon = s.lon0 + np.arctan2(X * np.sin(c), r * np.cos(s.lat0) * np.cos(c) - Y * np.sin(s.lat0) * np.sin(c))
        return ((np.degrees(lon) + 180) % 360 - 180).astype(np.float32), np.degrees(lat).astype(np.float32), ok
    def lines(s, name, width, colour=255, pad=60):
        """Outlines as an anti-aliased mask, drawn at 2x and reduced."""
        m = np.zeros((H * 2, W * 2), np.uint8)
        for r in rings(name):
            x, y, ok = s.fwd(r[:, 0], r[:, 1]); ok &= (x > -pad) & (x < W + pad) & (y > -pad) & (y < H + pad)
            if not ok.any(): continue
            for seg in np.split(np.arange(len(r)), np.where(~ok)[0]):
                seg = seg[ok[seg]]
                if len(seg) > 1: cv2.polylines(m, [np.round(np.stack([x[seg], y[seg]], 1) * 2 * 16).astype(np.int32)], False, colour, width, cv2.LINE_AA, 4)
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    def _base(s, name, coast, borders, relief, grat):
        D, n, ox, oy = dem(name); mx = ((s.lon + 180) / 360 * n - ox).astype(np.float32); la = np.clip(s.lat, -84, 84.5); my = ((1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n - oy).astype(np.float32)
        if name == "world": mx = np.clip(mx, 0, D.shape[1] - 1.01)
        h = cv2.remap(D, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); h = cv2.GaussianBlur(h, (0, 0), .8)
        # land from the outlines, not from height: polders and lakes stay right
        land = np.zeros((H * 2, W * 2), np.uint8); P = []
        for r in rings(coast):
            x, y, ok = s.fwd(r[:, 0], r[:, 1])
            if not ok.any() or x.max() < -50 or x.min() > W + 50 or y.max() < -50 or y.min() > H + 50: continue
            if s.kind == "ortho" and not ok.all():
                a = np.arctan2(y - s.cy, x - s.cx); q = ~ok; x = np.where(q, s.cx + s.R * np.cos(a), x); y = np.where(q, s.cy + s.R * np.sin(a), y)
            P.append(np.round(np.stack([np.clip(x, -9000, 9000), np.clip(y, -9000, 9000)], 1) * 32).astype(np.int32))
        cv2.fillPoly(land, P, 255, cv2.LINE_AA, 4); s.land = land = cv2.resize(land, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        L = h * land; gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8; z = 1.6 / (s.km * 1000) * 22 * relief
        nx, ny = -gx * z, -gy * z; inv = 1 / np.sqrt(nx ** 2 + ny ** 2 + 1); shade = (nx * -.55 + ny * -.55 + .63) * inv; sh = np.clip(.5 + (shade - .63) * .9, 0, 1.25)
        hi = np.clip(h / 2600, 0, 1)[..., None]; lc = np.array(LAND, np.float32) * (1 - hi) + np.array((112, 122, 158), np.float32) * hi; lc = lc * (.55 + .9 * sh[..., None])
        dp = np.clip(np.exp(np.minimum(h, 0) / 1500), 0, 1)[..., None]; sc = np.array(SEA, np.float32) * (1 - dp) + np.array(SEA2, np.float32) * dp
        im = sc * (1 - land[..., None]) + lc * land[..., None]
        glow = cv2.GaussianBlur(land, (0, 0), 14)[..., None] * (1 - land[..., None]); im += glow * np.array((14, 24, 40), np.float32)
        if grat:
            g = np.zeros((H, W), np.float32)
            for q in (s.lon, s.lat):
                d = np.abs((q + 5) % 10 - 5); gr = np.hypot(cv2.Sobel(q, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(q, cv2.CV_32F, 0, 1, ksize=3)) / 8; g = np.maximum(g, np.clip(1.1 - d / np.maximum(gr, 1e-6), 0, 1) * (gr < 1))
            im += (g * .05)[..., None] * 255 * (1 - .5 * land[..., None])
        s.coast = s.lines(coast, 2 if s.km > 1.6 else 3); im = im * (1 - .42 * s.coast[..., None]) + np.array((150, 170, 212), np.float32) * .42 * s.coast[..., None]
        s.border = s.lines("ne_10m_admin_0_boundary_lines_land", 2) if borders else None
        if borders: im += s.border[..., None] * borders * 90
        if s.kind == "ortho":
            r = np.hypot(np.arange(W)[None] - s.cx, np.arange(H)[:, None] - s.cy) / s.R; inn = np.clip((1 - r) * s.R + .5, 0, 1); limb = np.clip(1 - r, 0, 1) ** .35
            sky = np.array(INK, np.float32) + (np.exp(-np.maximum(r - 1, 0) * 16))[..., None] * np.array((26, 62, 104), np.float32)
            im = im * (.35 + .75 * limb)[..., None] * inn[..., None] + sky * (1 - inn[..., None]); s.disc = (inn * np.clip((1 - r) * 9, 0, 1)).astype(np.float32)
        else: s.disc = None
        v = 1 - .34 * ((np.arange(W)[None] / W * 2 - 1) ** 2 * .5 + (np.arange(H)[:, None] / H * 2 - 1) ** 2 * .5) ** 1.2
        return (im * v[..., None]).astype(np.float32)
    def sample(s, f, ext, cubic=True, down=2):
        """A lat/lon grid (row 0 north) on this map; read at 1/down size, then enlarged smoothly."""
        k = (f.shape, tuple(ext), down)
        if k not in s._maps:
            wlon, e, so, n = ext; lo = s.lon[::down, ::down]; la = s.lat[::down, ::down]; s._maps[k] = (((lo - wlon) % 360 / (e - wlon) * (f.shape[1] - 1)).astype(np.float32), ((n - la) / (n - so) * (f.shape[0] - 1)).astype(np.float32))
        mx, my = s._maps[k]; g = cv2.remap(f.astype(np.float32), mx, my, cv2.INTER_CUBIC if cubic else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return g if down == 1 else cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)

def wash(im, colour, alpha): a = alpha[..., None]; im *= 1 - a; im += colour * a; return im
def screen(im, colour, alpha): im += (255 - im) * (np.asarray(colour, np.float32) / 255) * alpha[..., None]; return im

def isolines(z, step, width=1.5, sm=0):
    """Contours of a full-size field as an even, anti-aliased mask."""
    if sm: z = cv2.GaussianBlur(z, (0, 0), sm)
    gr = np.hypot(cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3)) / 8 + 1e-6
    d = np.abs((z + step / 2) % step - step / 2); return np.clip(width / 2 + .5 - d / gr, 0, 1)

class Flow:
    """Particles carried by a wind on a map. A part that starts mid-scene first probes the winds of the frames before it, then replays
    them, so its air carries on from the part before without a jump."""
    LIFE = 150; probe = False
    def __init__(s, view, n, seed, speed, decay=.93, box=None):
        s.v, s.n, s.speed, s.decay = view, n, speed, decay; s.rng = lambda i, c: np.random.default_rng([seed, i, c]); s.off = np.random.default_rng(seed).integers(0, s.LIFE, n); s.f = None; s.seen = []; s.box = box or (-80, -80, W + 80, H + 80)
        x, y = np.meshgrid(np.arange(0, W + 8, 8, dtype=np.float32), np.arange(0, H + 8, 8, dtype=np.float32)); lo, la, _ = view.inv(x, y); s.lo, s.la = lo, la
        x1, y1, _ = view.fwd(lo + .05, la); x2, y2, _ = view.fwd(lo, la + .05); q = lambda a, b: (np.hypot(a, b) + 1e-6)
        s.ex, s.ey = (x1 - x) / q(x1 - x, y1 - y), (y1 - y) / q(x1 - x, y1 - y); s.nx, s.ny = (x2 - x) / q(x2 - x, y2 - y), (y2 - y) / q(x2 - x, y2 - y)
    def field(s, u, v, ext):
        """Winds on the coarse screen grid, turned to screen directions."""
        w, e, so, n = ext; mx = ((s.lo - w) % 360 / (e - w) * (u.shape[1] - 1)).astype(np.float32); my = ((n - s.la) / (n - so) * (u.shape[0] - 1)).astype(np.float32)
        a, b = (cv2.remap(q.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in (u, v)); return (a * s.ex + b * s.nx).astype(np.float32), (a * s.ey + b * s.ny).astype(np.float32), np.hypot(a, b)
    def _spawn(s, idx, cyc):
        g = np.random.default_rng([7, int(cyc[0]) if len(cyc) else 0, int(idx[0]) if len(idx) else 0, len(idx)]); x0, y0, x1, y1 = s.box
        s.p[idx, 0] = g.uniform(x0, x1, len(idx)); s.p[idx, 1] = g.uniform(y0, y1, len(idx))
    def step(s, f, wind):
        if Flow.probe: s.seen.append((f, wind(f))); return np.zeros((H, W), np.float32)
        if s.f is None or f != s.f + 1:
            seen = sorted(s.seen, key=lambda q: q[0]) + [(f, wind(f))]; s.seen = []; ks = [q[0] for q in seen]
            def past(k):
                i = int(np.searchsorted(ks, k, "right"))
                if i == 0: return seen[0][1]
                (k0, a), (k1, b) = seen[i - 1], seen[min(i, len(seen) - 1)]; q = (k - k0) / max(k1 - k0, 1); return tuple((x * (1 - q) + y * q).astype(np.float32) for x, y in zip(a, b))
            s.p = np.zeros((s.n, 2), np.float32); s.buf = np.zeros((H, W), np.float32); s.f = f - 2 * s.LIFE; s._spawn(np.arange(s.n), np.array([0]))
            while s.f < f - 1: s._one(s.f + 1, past(s.f + 1))
        s._one(f, wind(f)); return s.buf
    def _one(s, f, F):
        age = (f + s.off) % s.LIFE; new = np.where(age == 0)[0]
        if len(new): s._spawn(new, np.array([(f + 10 ** 6)]))
        U, V, S = F; mx, my = (s.p[:, 0] / 8)[None], (s.p[:, 1] / 8)[None]; g = lambda q: cv2.remap(q, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        d = np.stack([g(U), g(V)], 1) * s.speed; q = s.p + d; sp = g(S.astype(np.float32)); s.buf *= s.decay; b = np.zeros((H, W), np.uint8)
        al = np.minimum(1, np.minimum(age, s.LIFE - age) / 25) * np.clip(sp / 14, .12, 1); ok = (q[:, 0] > -50) & (q[:, 0] < W + 50) & (q[:, 1] > -50) & (q[:, 1] < H + 50)
        for lv in range(1, 9):
            m = ok & (np.round(al * 8) == lv)
            if m.any(): cv2.polylines(b, list(np.round(np.stack([s.p[m], q[m]], 1) * 16).astype(np.int32)), False, int(lv * 31), 1, cv2.LINE_AA, 4)
        s.buf = np.maximum(s.buf, b.astype(np.float32) / 255); s.p = q; s.f = f

# ── type ────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(None)
def font(kind, size):
    if kind in ("serif", "italic"): return ImageFont.truetype(f"{A}/fonts/InstrumentSerif-{'Regular' if kind == 'serif' else 'Italic'}.ttf", size)
    f = ImageFont.truetype(f"{A}/fonts/Figtree.ttf", size); f.set_variation_by_axes([dict(sans=450, semi=600, bold=700)[kind]]); return f

def _pad(size): return max(40, int(size * .46))      # room for the soft shadow, or its edge shows as a box
@lru_cache(600)
def _text(txt, kind, size, colour, anchor, spacing, shadow):
    f = font(kind, size); L = txt.split("\n"); p = _pad(size); w = int(max(f.getlength(l) for l in L)) + 2 * p; lh = int(size * spacing); h = lh * len(L) + size + 2 * p
    m = Image.new("L", (w, h), 0); d = ImageDraw.Draw(m)
    for i, l in enumerate(L): d.text(({"l": p, "m": w / 2, "r": w - p}[anchor], p + i * lh), l, 255, f, anchor={"l": "la", "m": "ma", "r": "ra"}[anchor])
    a = np.asarray(m, np.float32) / 255; s = np.clip(cv2.GaussianBlur(a, (0, 0), size * .13 + 4) * 1.9 + cv2.GaussianBlur(a, (0, 0), 2.5) * .8, 0, 1) * shadow
    return a, s, np.asarray(colour, np.float32)

def text(im, xy, txt, kind="sans", size=28, colour=IVORY, alpha=1.0, anchor="l", spacing=1.12, shadow=.78):
    if alpha <= .004 or not txt: return
    a, s, c = _text(txt, kind, size, tuple(colour), anchor, spacing, shadow); h, w = a.shape; p = _pad(size); x = xy[0] - {"l": p, "m": w / 2, "r": w - p}[anchor]; y = xy[1] - p; X, Y = int(np.floor(x)), int(np.floor(y)); fx, fy = x - X, y - Y
    if fx > .02 or fy > .02: M = np.float32([[1, 0, fx], [0, 1, fy]]); a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR)
    x0, y0, x1, y1 = max(X, 0), max(Y, 0), min(X + w, W), min(Y + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - Y:y1 - Y, x0 - X:x1 - X]; r = im[y0:y1, x0:x1]; sh = (s[q] * alpha)[..., None]; r *= 1 - sh; r += np.array(INK, np.float32) * sh; k = (a[q] * alpha)[..., None]; r *= 1 - k; r += c * k

def shape(im, fn, colour, alpha=1.0, glow=0, box=None):
    """fn(draw on a uint8 mask, 4 fractional bits) -> blended once, optionally with a soft glow."""
    if alpha <= .004: return
    m = np.zeros((H, W), np.uint8); fn(m); x, y, w, h = cv2.boundingRect(m)      # blend only the part that was drawn
    if not w: return
    g = int(glow * 4) + 2; q = np.s_[max(0, y - g):y + h + g, max(0, x - g):x + w + g]; a = m[q].astype(np.float32) / 255; r = im[q]
    if glow: screen(r, colour, np.clip(cv2.GaussianBlur(a, (0, 0), glow) * 1.2, 0, 1) * alpha * .8)
    wash(r, np.asarray(colour, np.float32), a * alpha)
def P(pts): return np.round(np.asarray(pts, float) * 16).astype(np.int32)
def line(im, pts, colour=IVORY, width=2, alpha=1.0, glow=0, upto=1.0):
    pts = np.asarray(pts, float)
    if upto < 1:
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]); q = d[-1] * upto; k = int(np.searchsorted(d, q)); 
        if k < 1: return
        t = (q - d[k - 1]) / max(d[k] - d[k - 1], 1e-6); pts = np.vstack([pts[:k], pts[k - 1] + (pts[k] - pts[k - 1]) * t])
    shape(im, lambda m: cv2.polylines(m, [P(pts)], False, 255, width, cv2.LINE_AA, 4), colour, alpha, glow)
def dot(im, xy, r=6, colour=IVORY, alpha=1.0, ring=0, glow=0):
    shape(im, lambda m: cv2.circle(m, tuple(P([xy])[0]), int(r * 16), 255, ring or -1, cv2.LINE_AA, 4), colour, alpha, glow)
def note(im, at, to, txt, alpha, colour=IVORY, size=30, sub=None, anchor=None):
    """A leader line from a point on the map to words beside it."""
    if alpha <= .004: return
    anchor = anchor or ("l" if to[0] >= at[0] else "r"); sx = 14 if anchor == "l" else -14
    line(im, [at, to], colour, 2, alpha * .8, upto=min(1, alpha * 1.3)); dot(im, at, 5, colour, alpha); y = to[1] - size * .72
    text(im, (to[0] + sx, y), txt, "semi", size, colour, alpha, anchor)
    if sub: text(im, (to[0] + sx, y + size * 1.25 + (txt.count("\n") * size * 1.12)), sub, "sans", max(22, int(size * .78)), MUTED, alpha, anchor)
def key(im, stops, x, y, w, labels, title, alpha, base=(24, 34, 62)):
    if alpha <= .004: return
    f = ramp(stops); lo, hi = stops[0][0], stops[-1][0]; c, a = f(np.linspace(lo, hi, w)[None].repeat(12, 0)); a = np.clip(a * 1.15, 0, 1)[..., None]
    q = np.array(base, np.float32) * (1 - a) + c * a; r = im[y:y + 12, x:x + w]; r *= 1 - alpha; r += q * alpha
    text(im, (x, y - 40), title, "sans", 23, MUTED, alpha)
    for v, l in labels: text(im, (x + (v - lo) / (hi - lo) * w, y + 20), l, "semi", 22, IVORY, alpha, "m")
