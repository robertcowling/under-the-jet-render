"""Venice's hidden sea wall. python episodes/venice-gates/film.py --stills OUT t t t | --part i n OUT | --sheet OUT
Every scene is a function of time only, so any runner can draw any frame."""
import json, os, subprocess, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from utj.engine import *
HERE = os.path.dirname(os.path.abspath(__file__))

T = json.load(open(f"{HERE}/timing.json")); PT = json.load(open(f"{HERE}/points.json")); Z = np.load(f"{HERE}/data.npz"); D = {}
BEAT = {b["id"]: b for b in T["beats"]}; SC = {s["scene"]: s for s in T["scenes"]}; DUR = T["duration"]; N = int(round(DUR * FPS)); DEXT, SEXT = tuple(Z["dext"]), tuple(Z["sext"])
SCALE = dict(dp=50, du=100, dv=100, sp=50, su=100, sv=100)
def get(k):
    if k not in D: D[k] = Z[k].astype(np.float32) / SCALE[k] + (1000 if k[1] == 'p' else 0)
    return D[k]
def at(k, h):
    """dp du dv: December, hours from 00:00 GMT 18 Dec, 3-hourly. sp su sv: 1966, hours from 00:00 GMT 3 Nov."""
    a = get(k); q = h / 3 if k[0] == "d" else h; i = int(np.clip(q, 0, len(a) - 2)); return a[i] * (1 - (q - i)) + a[i + 1] * (q - i)
def b0(i): return BEAT[i]["start"]
def b1(i): return BEAT[i]["end"]
def cue(i, word, k=0):
    q = [w[0] for w in BEAT[i]["words"] if "".join(c for c in w[2].lower() if c.isalnum() or c in "'") == word]
    if not q: raise KeyError(f"{i}: {word}: {[w[2] for w in BEAT[i]['words']]}")
    return q[k]
_V, _F = {}, {}
def view(k, *a, **q):
    if k not in _V: _V[k] = View(*a, **q)
    return _V[k]
def flow(k, *a, **q):
    if k not in _F: _F[k] = Flow(*a, **q)
    return _F[k]
YELLOW, WATER, CALMC = (252, 206, 92), (70, 150, 206), (74, 176, 190)
WIND = [(8, (56, 96, 150), 0), (14, (70, 150, 178), .3), (20, (104, 208, 204), .52), (27, (250, 217, 155), .74), (35, (248, 158, 104), .86), (45, (238, 100, 92), .95)]; WR = ramp(WIND)
def bg(im): yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((13, 20, 46), np.float32) * (1 - yy) + np.array((24, 34, 68), np.float32) * yy
def frame_text(im, src, when=None, a=1.0):
    text(im, (64, 1010), "Under the Jet", "serif", 32, IVORY, .9 * a); text(im, (246, 1018), src, "sans", 21, MUTED, .95 * a)
    if when: text(im, (W - 64, 54), when, "semi", 28, IVORY, a, "r")
def title(im, t, s, kicker, head, hold=None):
    a = fade(t, s + .5, hold or 1e9, .9); text(im, (64, 52), kicker, "semi", 25, APRICOT, a); text(im, (62, 84), head, "serif", 72, IVORY, a, spacing=1.0)
def arrow(im, pts, colour, w, a, upto=1.0, glow=0):
    pts = np.asarray(pts, float); n = max(2, int(len(pts) * min(upto, 1))); p = pts[:n]; line(im, p, colour, w, a, glow); d = p[-1] - p[max(0, n - 4)]; d /= np.hypot(*d) + 1e-6; q = np.array([-d[1], d[0]]); L = 10 + w * 3
    shape(im, lambda m: cv2.fillPoly(m, [P([p[-1] + d * L, p[-1] + q * L * .55, p[-1] - q * L * .55])], 255, cv2.LINE_AA, 4), colour, a * (upto > .05))
def seg(a, b, k=20): return np.stack([np.linspace(a[0], b[0], k), np.linspace(a[1], b[1], k)], 1)
def rect(im, x0, y0, x1, y1, c, a, glow=0, edge=0):
    if x1 > x0 and y1 > y0: shape(im, lambda m: cv2.rectangle(m, tuple(P([(x0, y0)])[0]), tuple(P([(x1, y1)])[0]), 255, edge or -1, cv2.LINE_AA, 4), c, a, glow)
def poly(im, p, c, a, glow=0): shape(im, lambda m: cv2.fillPoly(m, [P(p)], 255, cv2.LINE_AA, 4), c, a, glow)
def dim(im, x0, k=.5, w=260): im *= (1 - k * ease((np.arange(W, dtype=np.float32) - x0) / w))[None, :, None]
def moon(im, x, y, r, lit, a, glow=26):
    """lit -1..1: share and side of the lit part; 1 is full, negative is lit on the left."""
    if a <= .004: return
    dot(im, (x, y), r, (52, 62, 100), a); q = np.radians(np.linspace(-90, 90, 60)); s = np.sign(lit) or 1; k = 1 - 2 * abs(lit)
    p = np.concatenate([np.stack([x + s * r * np.cos(q), y + r * np.sin(q)], 1), np.stack([x + s * k * r * np.cos(q[::-1]), y + r * np.sin(q[::-1])], 1)]); poly(im, p, (250, 240, 214), a, glow)

# ── the lagoon ──────────────────────────────────────────────────────────────────────────────────────
def chain():
    if "sea" not in D:
        c = [PT["coast"][i] for i in (0, 13, 19, 8, 7, 9, 10, 12, 11, 3, 6, 5, 14, 17, 18, 16, 15, 2, 4, 20)]; D["sea"] = np.array([[12.36, 45.0]] + [p for w in c for p in w] + [[12.95, 45.6], [13.8, 45.72], [13.8, 45.0]])
    return D["sea"]
class Lagoon:
    """Real shapes from OpenStreetMap: sea, lagoon, islands, marsh."""
    def __init__(s, lon, lat, km, cx, cy=.5):
        s.v = v = View(lon, lat, km, cx=cx, cy=cy, demname="adria", grat=False); q = lambda r: np.stack(v.fwd(*np.array(r).T)[:2], 1); on = lambda p: p[:, 0].max() > -20 and p[:, 0].min() < W + 20 and p[:, 1].max() > -20 and p[:, 1].min() < H + 20
        def mask(rs, hole=()):
            m = np.zeros((H * 2, W * 2), np.uint8)
            for r, c in [(r, 255) for r in rs] + [(r, 0) for r in hole]:
                p = np.clip(q(r), -9000, 9000)
                if on(p): cv2.fillPoly(m, [np.round(p * 32).astype(np.int32)], c, cv2.LINE_AA, 4)
            return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        def strokes(rs, w, shut=True):
            m = np.zeros((H * 2, W * 2), np.uint8)
            for r in rs:
                p = np.clip(q(r), -9000, 9000)
                if on(p): cv2.polylines(m, [np.round(p * 32).astype(np.int32)], shut, 255, w, cv2.LINE_AA, 4)
            return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        MOUTH = [[[12.4085, 45.4372], [12.4195, 45.4372], [12.4395, 45.4305], [12.4365, 45.4212], [12.4265, 45.4165], [12.4045, 45.4275]], [[12.3225, 45.3375], [12.3305, 45.3378], [12.3435, 45.3336], [12.3450, 45.3290], [12.3300, 45.3325], [12.3215, 45.3342]], [[12.2920, 45.2343], [12.3010, 45.2343], [12.3125, 45.2335], [12.3135, 45.2290], [12.2995, 45.2300], [12.2915, 45.2307]]]
        s.sea = mask([chain()]); s.lag = np.maximum(mask(PT["outer"], PT["inner"]), 0); s.isl = mask(PT["inner"]) * (1 - s.sea); s.gap = mask(MOUTH) * (1 - s.sea) * (1 - s.lag); s.marsh = mask(PT["marsh"]) * (1 - s.sea); s.lag = np.maximum(s.lag, s.gap) * (1 - s.sea) * (1 - s.marsh * .0)
        s.can = strokes(PT["canals"], max(2, int(.03 / km)), False) if km < .02 else np.zeros((H, W), np.float32); lit = strokes([chain()], 2, False) + strokes(PT["inner"], 2) * .7
        im = np.zeros((H, W, 3), np.float32); im[:] = (33, 43, 74); im += (np.random.default_rng(2).normal(0, 1, (H // 6, W // 6)).astype(np.float32).repeat(6, 0).repeat(6, 1) * 0)[..., None]
        glow = cv2.GaussianBlur(1 - np.maximum(s.sea, s.lag), (0, 0), 16); sea = np.array((15, 26, 56), np.float32) + glow[..., None] * np.array((20, 44, 70), np.float32); lag = np.array((24, 58, 88), np.float32) + glow[..., None] * np.array((14, 34, 40), np.float32)
        wash(im, lag, s.lag); wash(im, np.array((56, 102, 102), np.float32), s.marsh * .55); wash(im, np.array((112, 120, 152) if km > .02 else (92, 100, 134), np.float32), s.isl * .85 * (1 - s.marsh)); wash(im, lag, np.clip(s.can, 0, 1) * .95); wash(im, sea, s.sea); im += np.clip(lit, 0, 1)[..., None] * np.array((60, 76, 100), np.float32)
        s.base = im; s.gates = [q(g) for g in PT["gates"]]; s.near = cv2.GaussianBlur(s.sea, (0, 0), 60)
    def draw(s, im): im[:] = s.base
    def wall(s, im, a, w=7, c=YELLOW, glow=11):
        for g in s.gates: m = g.mean(0); line(im, m + (g - m) * 1.25, c, w, a, glow); dot(im, m, 22, c, a * .28, 0, 16)
    def xy(s, lon, lat): x, y, _ = s.v.fwd(lon, lat); return float(x), float(y)
def lagoon(k, *a):
    if k not in _V: _V[k] = Lagoon(*a)
    return _V[k]
MAIN = ("lag", 12.36, 45.375, .0455, .40)
CITY = ("city", 12.345, 45.4365, .0051, .47)
OSM = "Map: © OpenStreetMap contributors"
VEN, GAPS = (12.335, 45.437), ((12.424, 45.426, "Lido"), (12.331, 45.335, "Malamocco"), (12.301, 45.232, "Chioggia"))
def seawind(im, L, f, name, h, a, n=1500, seed=20):
    fl = flow(name, L.v, n, seed, .16); U, V_ = at("du", h), at("dv", h); wash(im, np.array((220, 236, 250), np.float32), fl.step(f, lambda k: fl.field(U, V_, DEXT)) * a)

# ── the gauge ───────────────────────────────────────────────────────────────────────────────────────
def tube(im, x, y0, k, top, a, w=120, marks=((80, "St Mark's Square"), (110, "12% of the city"), (140, "more than half")), show=None, side=1):
    """A glass gauge: zero at y0, k pixels a centimetre."""
    rect(im, x, y0 - top * k, x + w, y0, (22, 32, 66), a * .75); rect(im, x, y0 - top * k, x + w, y0, (150, 166, 206), a * .8, edge=2)
    for c in range(0, int(top) + 1, 10): L = 26 if c % 50 == 0 else 13; line(im, [(x, y0 - c * k), (x + L, y0 - c * k)], (150, 166, 206), 2, a * .7)
    for i, (c, n) in enumerate(marks):
        q = a if show is None else a * show[i]; y = y0 - c * k; line(im, [(x - 8, y), (x + w + 14, y)], IVORY, 2, q * .9); text(im, (x + w + 26, y - 30), f"{c} cm", "serif", 40, IVORY, q); text(im, (x + w + 26, y + 14), n, "sans", 25, MUTED, q)
def level(im, x, y0, k, z0, z1, c, a, t, w=120, wave=2.5):
    if z1 <= z0 or a <= .004: return
    xs = np.linspace(x + 2, x + w - 2, 24); top = y0 - z1 * k + wave * np.sin(xs / 17 + t * 2.1); poly(im, np.vstack([np.stack([xs, top], 1), [[x + w - 2, y0 - z0 * k], [x + 2, y0 - z0 * k]]]), c, a); line(im, np.stack([xs, top], 1), IVORY, 2, a * .7)

# ── the slice down the Adriatic, Venice on the left ─────────────────────────────────────────────────
KM = {"VE19": 0, "RA10": 115, "AN15": 230, "SB36": 310, "VI12": 460, "OT15": 740}; NAMES = {"VE19": "Venice", "RA10": "Ravenna", "AN15": "Ancona", "SB36": "San Benedetto", "VI12": "Vieste", "OT15": "Otranto"}
SPOT = {"VE19": (12.427, 45.418), "RA10": (12.283, 44.492), "AN15": (13.507, 43.625), "SB36": (13.89, 42.955), "VI12": (16.177, 41.888), "OT15": (18.497, 40.146)}
AX = [(12.45, 45.40), (12.75, 45.25), (13.1, 44.8), (13.6, 44.2), (14.2, 43.6), (14.8, 43.0), (15.6, 42.6), (16.8, 42.1), (17.8, 41.6), (18.5, 40.9), (18.8, 40.3), (18.9, 40.0)]
TILT = {k: float(Z["res_" + k][288 + 54:288 + 78].mean() / 10) for k in KM}          # 09:00 to 13:00 GMT, 20 December
SX0, SX1, SY = 210, 1790, 470
def axis():
    if "ax" not in D:
        a = np.array(AX); d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(a[:, 0]) * 82, np.diff(a[:, 1]) * 111))]); q = np.linspace(0, d[-1], 420); lo, la = np.interp(q, d, a[:, 0]), np.interp(q, d, a[:, 1]); M, n, ox, oy = dem("adria")
        mx = ((lo + 180) / 360 * n - ox).astype(np.float32); my = ((1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n - oy).astype(np.float32); z = cv2.remap(cv2.GaussianBlur(M, (0, 0), 4), mx[None], my[None], cv2.INTER_LINEAR)[0]
        D["ax"] = q / q[-1], np.maximum(-cv2.GaussianBlur(z[None], (0, 0), 5)[0], 12), q[-1]
    return D["ax"]
def slc(im, t, disp, wind=0.0, cm=2.3):
    """disp(x 0..1) -> cm above normal. Depth and height are both stretched."""
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((16, 25, 58), np.float32) * (1 - yy) + np.array((58, 68, 108), np.float32) * yy; u, z, _ = axis(); X = SX0 + u * (SX1 - SX0); X = np.concatenate([X, [W]]); u2 = np.concatenate([u, [1.05]]); fl = SY + 26 + np.sqrt(np.concatenate([z, z[-1:]])) * 11.5
    top = SY - disp(u2) * cm + 2.2 * np.sin(X / 23 + t * 2.4) + 1.4 * np.sin(X / 11 - t * 1.7); body = np.vstack([np.stack([X, top], 1), np.stack([X, fl], 1)[::-1]]); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [P(body)], 255, cv2.LINE_AA, 4); m = m.astype(np.float32) / 255
    q = np.clip((np.arange(H, dtype=np.float32)[:, None] - SY) / 420, 0, 1)[..., None]; wash(im, np.array((66, 148, 196), np.float32) * (1 - q) + np.array((18, 44, 96), np.float32) * q, m * .95)
    poly(im, np.vstack([[[0, H], [0, SY - 34], [SX0 - 60, SY - 34], [SX0, SY + 20]], np.stack([X, fl], 1), [[W, H]]]), (38, 48, 82), 1); line(im, np.vstack([[[0, SY - 34], [SX0 - 60, SY - 34], [SX0, SY + 20]], np.stack([X, fl], 1)]), (140, 156, 198), 3, .8)
    line(im, [(SX0, SY), (W, SY)], IVORY, 1, .35); line(im, np.stack([X, top], 1), (206, 236, 250), 4, .95, 7)
    for i, (x, w, h) in enumerate(((22, 30, 44), (56, 22, 30), (82, 12, 92), (98, 34, 36), (136, 14, 28))):      # a few roofs, and a bell tower
        y = SY - 34; rect(im, x, y - h, x + w, y, (178, 160, 150), .95); poly(im, [(x - 3, y - h), (x + w / 2, y - h - (26 if i == 2 else 11)), (x + w + 3, y - h)], (222, 128, 100), .95)
    if wind > 0:
        for k in range(26): r = np.random.default_rng(k + 7); p = (t * .11 * r.uniform(.8, 1.3) + r.uniform()) % 1; x = W + 160 - p * (W - 60); y = r.uniform(230, SY - 60 - 60 * (x < 800)); xs = np.linspace(x, x + 130, 16); line(im, np.stack([xs, y + 5 * np.sin(xs / 40 + k)], 1), GOLD, 3, wind * .55 * np.sin(np.pi * min(p * 1.02, 1)))
    return X, top

# ── scenes ──────────────────────────────────────────────────────────────────────────────────────────
def hook(im, t, f):
    L = lagoon(*MAIN); L.draw(im); up = ease((t + .2) / 3.2); e3 = fade(t, b0("hook3") - .3)
    rise = ease((t - cue("hook2", "adriatic")) / 3) * (1 - e3 * .7); wash(im, np.array((226, 120, 98), np.float32), L.sea * rise * .34 * (.5 + .5 * (1 - L.near * .3))); wash(im, np.array(CALMC, np.float32), L.lag * (.10 + .20 * fade(t, cue("hook2", "inside") - .2)))
    seawind(im, L, f, "hook", 54, .42 * (1 - .72 * (L.lag + L.isl).clip(0, 1))); L.wall(im, .35 + .65 * up, 8, YELLOW, 6 + 9 * up); x, y = L.xy(*VEN); dot(im, (x, y), 5, IVORY, 1); text(im, (x - 16, y - 62), "Venice", "serif", 60, IVORY, 1, "r", shadow=.95)
    q = 1 - fade(t, b0("hook2") - .2, d=.7); text(im, (1180, 250), "78 steel gates", "serif", 118, IVORY, q, shadow=.85); text(im, (1184, 378), "just cut Venice off\nfrom the sea", "italic", 80, GOLD, q, shadow=.85, spacing=1.05)
    a = fade(t, b0("hook2")) * (1 - e3); text(im, (1180, 320), "Outside", "serif", 74, (255, 176, 150), a); text(im, (1182, 402), "about 115 cm on the city's gauge", "semi", 32, IVORY, a); a = fade(t, cue("hook2", "inside") - .2) * (1 - e3); text(im, (1180, 520), "Inside", "serif", 74, (150, 226, 226), a); text(im, (1182, 602), "breakfast", "semi", 32, IVORY, a)
    a = fade(t, cue("hook3", "perhaps") - .3) * (1 - fade(t, cue("hook3", "so") - .3)); text(im, (1180, 250), "5", "serif", 170, TEAL, a); text(im, (1300, 334), "times a year, at most:\nthe plan", "semi", 34, IVORY, a); c = fade(t, cue("hook3", "this") - .1) * (1 - fade(t, cue("hook3", "so") - .3)); n = int(round(np.interp(t, [cue("hook3", "this"), cue("hook3", "45") + .3], [5, 45]))); text(im, (1180, 480), str(n), "serif", 230, GOLD, c, shadow=.9); text(im, (1410, 590), "times in 2026", "semi", 38, IVORY, c)
    a = fade(t, cue("hook3", "what") - .3); text(im, (1180, 300), "What keeps pushing\nthe sea uphill?", "serif", 88, IVORY, a, spacing=1.02, shadow=.9); text(im, (1184, 530), "And how long can a wall\nkeep up with it?", "italic", 62, GOLD, fade(t, cue("hook3", "how") - .3), shadow=.9)
    frame_text(im, OSM + ". Wind: ECMWF", "Monday 21 December 2026, before sunrise" if t < b0("hook3") else None)

def city(im, t, f):
    L = lagoon(*MAIN); L.draw(im); s = SC["lagoon"]["start"]; seawind(im, L, f, "gaps", 54, .22 * L.sea, seed=25); title(im, t, s, "The Venetian Lagoon, north-east Italy", "Three gaps in a strip of sand"); wash(im, np.array(CALMC, np.float32), L.lag * .16 * fade(t, cue("city1", "shallow") - .3))
    x, y = L.xy(*VEN); a = fade(t, s + .6); dot(im, (x, y), 6, IVORY, a, glow=10); text(im, (x - 18, y - 62), "Venice", "serif", 60, IVORY, a, "r", shadow=.95); x, y = L.xy(12.262, 45.385); note(im, (x, y), (330, 400), "The lagoon", fade(t, cue("city1", "lagoon") - .4), (170, 232, 232), 42, "about a metre deep\non average", "r")
    for i, (lo, la, n) in enumerate(GAPS): a = fade(t, cue("city1", "three") - .2 + i * .35, d=.5); x, y = L.xy(lo, la); p = (t * .5 + i * .3) % 1; arrow(im, seg((x + 210 - 60 * p, y + 34 - 10 * p), (x + 90 - 60 * p, y + 14 - 10 * p)), GOLD, 7, a * np.sin(np.pi * p) ** .6, 1, 8); dot(im, (x, y), 24, GOLD, a, 3, 5); text(im, (x + 240, y + 6), n, "serif", 52, GOLD, a)
    x, y = L.xy(12.36, 45.26); text(im, (1300, 300), "Adriatic Sea", "italic", 58, (150, 176, 226), fade(t, s + .8), "m"); a = fade(t, s + 1); x0 = 1480; km = 10 / .0455; line(im, [(x0, 940), (x0 + km, 940)], IVORY, 3, a); text(im, (x0 + km / 2, 952), "10 km", "semi", 25, IVORY, a, "m"); frame_text(im, OSM)

def heights(im, t, f):
    L = lagoon(*CITY); L.draw(im); s = SC["heights"]["start"]; dim(im, 1080, .42); c80, c110, c140 = cue("city2", "80cm"), cue("city2", "110"), cue("city2", "140"); z = float(np.interp(t, [s + 2, c80, c80 + 1.2, c110 - .3, c110 + 1, c140 - .3, c140 + 1.2], [36, 62, 80, 82, 110, 112, 140])); q = np.clip((z - 78) / 62, 0, 1)
    wash(im, np.array((84, 180, 210), np.float32), np.maximum(L.lag, L.can) * (.1 + .3 * q)); title(im, t, s, "Heights on the city's own tide gauge, zero fixed in 1897", "How high is a high tide?")
    x, y = L.xy(12.3387, 45.4342); note(im, (x, y), (x - 120, y + 200), "St Mark's Square", fade(t, cue("city2", "st") - .3), GOLD, 38, "one of the lowest places in the city")
    X, Y, k = 1330, 940, 4.3; a = fade(t, s + .9); tube(im, X, Y, k, 160, a, show=[fade(t, c80 - .3), fade(t, c110 - .2), fade(t, c140 - .2)], marks=((80, "water enters St Mark's Square"), (110, "about 12% of the city wet"), (140, "more than half the city wet"))); level(im, X, Y, k, 0, z, WATER, a * .92, t); text(im, (X - 18, Y - z * k - 34), f"{z:.0f}", "serif", 64, IVORY, a, "r"); text(im, (X + 146, Y - 18), "0: the 1897 mark", "sans", 25, MUTED, a)
    frame_text(im, OSM + ". Flood levels: ISPRA and City of Venice")

ASTRO = np.array(PT["astro"]); BASE = 37.4
def moonscene(im, t, f):
    bg(im); s = SC["moon"]["start"]; title(im, t, s, "Layer one", "The moon"); X = lambda d: 110 + (d - 1) / 35 * 1130; Y = lambda z: 690 - z * 3.1; r = ease((t - cue("moon1", "first")) / 3.4); n = max(2, int(len(ASTRO) * r)); d = 1 + np.arange(len(ASTRO)) / 48
    a = fade(t, cue("moon1", "first") - .4); line(im, [(110, Y(0)), (1240, Y(0))], (140, 156, 200), 1, a * .6); poly(im, np.vstack([np.stack([X(d[:n]), Y(ASTRO[:n])], 1), [[X(d[n - 1]), Y(0)], [X(1), Y(0)]]]), WATER, a * .25); line(im, np.stack([X(d[:n]), Y(ASTRO[:n])], 1), (150, 214, 236), 2, a, 4)
    for q, lab in ((1, "1 Dec"), (9, "9"), (17, "17"), (24, "24 Dec"), (32, "1 Jan")): text(im, (X(q), 910), lab, "sans", 25, MUTED, a, "m")
    for q, lit, nm in ((1, -.5, "Last quarter"), (9.2, 0.001, "New"), (17, .5, "First quarter"), (24.1, 1, "Full"), (30.8, -.5, "Last quarter")): moon(im, X(q) + (26 if q == 1 else 0), 320, 38, lit, a * fade(r * 35 + 1, q - 1, d=1.5), 14 if lit == 1 else 6); text(im, (X(q) + (26 if q == 1 else 0), 376), nm, "sans", 25, MUTED, a * fade(r * 35 + 1, q - 1, d=1.5), "m")
    q = fade(t, cue("moon1", "strongest") - .2); note(im, (X(23.4), Y(46)), (X(23.4) - 90, Y(46) - 52), "+46 cm", q, GOLD, 46, None)
    XX, YY, k = 1440, 940, 4.3; b = fade(t, s + .8); tube(im, XX, YY, k, 160, b, marks=((80, "St Mark's Square"), (110, "12% of the city"), (140, "more than half"))); level(im, XX, YY, k, 0, BASE, (62, 96, 160), b * .95, t, wave=0); text(im, (XX - 16, YY - BASE * k * .5 - 30), "Average\nsea level", "semi", 27, MUTED, b, "r"); g = ease((t - cue("moon1", "lift") + .3) / 2); level(im, XX, YY, k, BASE, BASE + 45 * g, (196, 208, 236), .95, t); text(im, (XX - 16, YY - (BASE + 24) * k - 14), "Moon", "serif", 46, IVORY, g, "r")
    q = fade(t, cue("moon2", "everything") - .2); arrow(im, seg((XX + 60, YY - 88 * k), (XX + 60, YY - 146 * k)), APRICOT, 8, q, q, 8); text(im, (XX - 16, YY - 124 * k - 26), "Weather", "italic", 58, APRICOT, q, "r"); frame_text(im, "Tide calculated from ISPRA's constants for Punta della Salute, Venice")

def sirocco(im, t, f):
    s = SC["sirocco"]["start"]; k3 = fade(t, b0("wind3") - .5, d=1.1); w2 = fade(t, b0("wind2") - .3, d=1.2)
    def part(im, w2):
        v = view("adria", 14.6, 42.7, .98, demname="adria"); im[:] = v.base; h = 48 + ease((t - b0("wind2")) / 20) * 14 if w2 else 70 + ease((t - s) / 16) * 5; p = v.sample(at("dp", h), DEXT); U, V_ = at("du", h), at("dv", h); sp = v.sample(np.hypot(U, V_) * 2.23694, DEXT); im += v.coast[..., None] * 40
        wash(im, np.array((72, 130, 204), np.float32), np.clip((1009 - p) / 8, 0, 1) ** 1.3 * .72 * (1 - w2)); wash(im, np.array((232, 236, 250), np.float32), isolines(p, 2, 1.7, 2) * (.5 - .3 * w2)); c, a = WR(sp); wash(im, c, a * w2 * (.95 - .6 * v.land)); fl = flow("adria" if w2 else "adria0", v, 2600, 21, .24); wash(im, np.array((255, 246, 230), np.float32), fl.step(f, lambda k: fl.field(U, V_, DEXT)) * (.2 + .45 * w2))
        title(im, t, s, "Layer two", "The weight of the air", b0("wind2") - .2); title(im, t, b0("wind2") - .3, "Layer three", "The sirocco"); e = 1 - w2
        P0 = at("dp", 73.); ii, jj = int((DEXT[3] - 46) * 4), int((6 - DEXT[0]) * 4); q = P0[ii:ii + 32, jj:jj + 36]; i, j = np.unravel_index(cv2.GaussianBlur(q, (0, 0), 1.5).argmin(), q.shape); D["low"] = (6 + j / 4, 46 - i / 4); x, y, _ = v.fwd(*D["low"]); a = fade(t, cue("wind1", "low") - .2) * e; text(im, (x, y), "Low", "serif", 84, (190, 218, 255), a, "m"); a = fade(t, cue("wind1", "centimetre") - .8) * e; text(im, (1230, 300), "1 millibar less\n= 1 centimetre more", "serif", 66, IVORY, a, shadow=.9, spacing=1.08); text(im, (1234, 460), "Air pressing down on the sea, let off a little", "sans", 28, MUTED, a)
        A = [v.fwd(*q)[:2] for q in ((18.6, 40.6), (17.2, 41.9), (15.6, 42.9), (14.2, 43.8), (13.2, 44.7))]; g = ease((t - cue("wind2", "adriatic") + .4) / 2.6) * w2; u = np.linspace(0, 1, 60); cu = np.stack([np.interp(u, np.linspace(0, 1, 5), [q[i] for q in A]) for i in (0, 1)], 1); cu = np.stack([cv2.GaussianBlur(np.pad(cu[:, i], 12, "reflect", reflect_type="odd")[None], (0, 0), 5)[0][12:-12] for i in (0, 1)], 1); arrow(im, cu, GOLD, 12, g, g, 14)
        x, y, _ = v.fwd(16.6, 43.1); text(im, (x + 26, y - 74), "800 km", "serif", 78, IVORY, fade(t, cue("wind2", "800") - .1) * w2, shadow=.95)
        for lo, la, n, w in ((13.55, 42.35, "Apennines", "mountains"), (17.7, 44.75, "Dinaric Alps", "mountains")): x, y, _ = v.fwd(lo, la); text(im, (x, y), n, "italic", 44, IVORY, fade(t, cue("wind2", w) - .1) * w2, "m", shadow=.95)
        x, y, _ = v.fwd(12.34, 45.44); a = fade(t, s + 1); dot(im, (x, y), 7, IVORY, a, glow=8); text(im, (x - 18, y - 50), "Venice", "serif", 50, IVORY, a, "r", shadow=.95); q = fade(t, cue("wind2", "closed") - .2); dot(im, (x, y), 30, ROSE, q, 3, 6); key(im, WIND, 1420, 1000, 420, [(10, "10"), (20, "20"), (30, "30"), (40, "40")], "Wind, mph", w2); frame_text(im, "Data: ECMWF analysis and short forecast", f"{('Sun 20', 'Mon 21')[int(h >= 72)]} Dec 2026, {int(h % 24) // 3 * 3:02d}:00 GMT")
    if w2 < 1: part(im, 0.0)
    if 0 < w2 and k3 < 1:
        A0 = im.copy(); part(im, 1.0)
        if w2 < 1: im[:] = A0 * (1 - w2) + im * w2
    if k3 > 0:
        B = im.copy(); g = ease((t - b0("wind3") - .3) / 7); X, top = slc(im, t, lambda u: g * (56 * (1 - np.clip(u, 0, 1)) ** 1.6 - 9 * u), k3); title(im, t, b0("wind3") - .5, "A slice down the middle of the Adriatic", "Nowhere to go"); text(im, (84, SY + 14), "Venice", "serif", 46, IVORY, k3, "m", shadow=.9); text(im, (SX1 - 40, SY + 40), "Strait of Otranto", "italic", 42, IVORY, k3, "m"); text(im, (1500, 176), "Sirocco", "italic", 60, GOLD, k3)
        arrow(im, seg((1300, SY + 74), (900, SY + 60)), IVORY, 6, fade(t, cue("wind3", "drags") - .2) * .85, 1); a = fade(t, cue("wind3", "shallow") - .3); u, z, _ = axis(); note(im, (SX0 + 190, SY + 26 + 11.5 * np.interp(.12, u, z) ** .5), (SX0 + 260, 790), "about 40 m deep", a, IVORY, 36); note(im, (SX0 + 190, SY), (SX0 + 190, SY), "", 0); text(im, (1440, 770), "more than\n1,000 m", "semi", 36, IVORY, a, "m"); frame_text(im, "Sea floor is real (ETOPO1, NOAA, via Mapzen terrain tiles). Depth and height are stretched")
        if k3 < 1: im[:] = B * (1 - k3) + im * k3

def tilt(im, t, f):
    s = SC["tilt"]["start"]; k = fade(t, b0("tilt2") - .5, d=1.1); wcue = {"OT15": cue("tilt1", "otranto"), "VI12": cue("tilt1", "ancona") - 1.6, "SB36": cue("tilt1", "ancona") - 1, "AN15": cue("tilt1", "ancona"), "RA10": cue("tilt1", "venice") - .8, "VE19": cue("tilt1", "venice")}
    if k < 1:
        v = view("adria", 14.6, 42.7, .98, demname="adria"); im[:] = v.base; im *= .8; im += v.coast[..., None] * 40; U, V_ = at("du", 58), at("dv", 58); fl = flow("tilt", v, 2600, 24, .24); wash(im, np.array((255, 246, 230), np.float32), fl.step(f, lambda q: fl.field(U, V_, DEXT)) * .22); title(im, t, s, "Real tide gauges, with the moon's share taken away", "A sea with a slope")
        for c, (lo, la) in SPOT.items():
            x, y, _ = v.fwd(lo, la); dot(im, (x, y), 7, IVORY, fade(t, cue("tilt1", "real") + .1 * KM[c] / 100)); a = fade(t, wcue[c] - .2, d=.5); z = TILT[c] * ease((t - wcue[c] + .2) / 1.4); col = TEAL if z < 0 else tuple(np.array((130, 206, 220)) * (1 - min(z / 52, 1)) + np.array((248, 150, 100)) * min(z / 52, 1)); big = c in ("OT15", "AN15", "VE19"); y1 = y - z * 3.4; x -= 34 * (c == "RA10")
            rect(im, x - 15, min(y, y1), x + 15, max(y, y1), col, a * .95, 6); q = round(z / 5) * 5 if c == "VE19" else round(z); sd = -1 if c in ("RA10", "SB36") else 1; an = "l" if sd > 0 else "r"; ty = (min(y, y1) - 30 if big else y - 58) if z > 0 else y - 34; text(im, (x + 28 * sd, ty), (f"+{q:.0f} cm" if q > 0 else f"−{abs(q):.0f} cm"), "serif", 62 if big else 42, col, a, an, shadow=.95); text(im, (x + 30 * sd, ty + (66 if big else 46)), NAMES[c], "semi", 30 if big else 25, IVORY, a, an, shadow=.95)
        frame_text(im, "Tide gauges: ISPRA and IOC/UNESCO. Difference from the usual tide, averaged over the four hours", "Sun 20 Dec 2026, 09:00 to 13:00 GMT")
    if k > 0:
        B = im.copy(); kk = sorted(KM, key=KM.get); xs = [KM[c] / 775 for c in kk]; zs = [TILT[c] for c in kk]; g = ease((t - b0("tilt2")) / 2); X, top = slc(im, t, lambda u: g * cv2.GaussianBlur(np.interp(np.linspace(-.2, 1.2, 600), xs, zs)[None], (0, 0), 14)[0][np.clip(((np.clip(u, 0, 1) + .2) / 1.4 * 599).astype(int), 0, 599)], k * .8); title(im, t, b0("tilt2") - .5, "The same morning, seen from the side", "The whole sea, tilted")
        for i, c in enumerate(kk):
            x = SX0 + xs[i] * (SX1 - SX0); y = float(np.interp(x, X, top)); 
            if c in ("VE19", "AN15", "OT15"): a = fade(t, b0("tilt2") + 1.4 + i * .1); dot(im, (x + 6, y), 8, IVORY, a); text(im, (x + (22 if i == 0 else 0), y - 112), (f"+{round(zs[i] / 5) * 5 if c == 'VE19' else round(zs[i])} cm" if zs[i] > 0 else f"−{abs(round(zs[i]))} cm"), "serif", 58, GOLD if i == 0 else IVORY, a, "l" if i == 0 else "m", shadow=.9); text(im, (x + (22 if i == 0 else 0), y - 50), NAMES[c], "semi", 27, IVORY, a, "l" if i == 0 else "m", shadow=.9)
        a = fade(t, cue("tilt2", "door") - .3); text(im, (620, 760), "Front door: about 1 m up", "serif", 58, IVORY, a, "m", shadow=.9); text(im, (620, 834), "Half of it, gone", "italic", 58, GOLD, fade(t, cue("tilt2", "entire") - .5), "m", shadow=.9); frame_text(im, "Between the gauges the line is drawn smoothly. Depth and height are stretched")
        if k < 1: im[:] = B * (1 - k) + im * k

def seiche(im, t, f):
    s = SC["seiche"]["start"]; t0 = cue("sei1", "wind") + .4; hr = max(0, (t - t0)) * np.interp(t, [t0, b0("sei2"), b1("sei2")], [2.6, 2.6, 2.6]); g = lambda h: 50 * np.cos(2 * np.pi * h / 22) * np.exp(-h / 60); A = g(hr); X, top = slc(im, t, lambda u: A * np.cos(np.pi / 2 * np.clip(u, 0, 1)), 1 - fade(t, t0 - .3, d=1.2)); title(im, t, s, "Layer four", "The slosh"); text(im, (84, SY + 14), "Venice", "serif", 46, IVORY, 1, "m", shadow=.9)
    a = fade(t, t0 + .3); text(im, (W - 64, 90), f"{hr:.0f} hours after the wind drops", "semi", 36, IVORY, a, "r"); d = np.sin(2 * np.pi * hr / 22); q = np.clip(abs(d) * 1.6 - .3, 0, 1) * a
    if q > 0: arrow(im, seg((760, SY + 76), (1120, SY + 92)) if d > 0 else seg((1120, SY + 92), (760, SY + 76)), IVORY, 7, q)
    x0, x1, y0 = 380, 1150, 880; b = fade(t, cue("sei2", "full") - .5); xx = lambda h: x0 + h / 70 * (x1 - x0); hh = np.linspace(0, min(hr, 70), max(2, int(min(hr, 70) * 4))); line(im, [(x0, y0), (x1, y0)], (150, 166, 206), 1, b * .7); line(im, np.stack([xx(hh), y0 - g(hh) * 1.7], 1), (176, 226, 240), 4, b, 6); dot(im, (xx(hh[-1]), y0 - g(hh[-1]) * 1.7), 8, IVORY, b); text(im, (x0 - 22, y0 - 30), "Water level\nat Venice", "semi", 27, MUTED, b, "r")
    for i in (1, 2): q = b * fade(hr, 22 * i - 1, d=1); line(im, [(xx(22 * i), y0 - g(22 * i) * 1.7 - 12), (xx(22 * i), y0 + 60)], GOLD, 2, q * .7); text(im, (xx(22 * i), y0 - g(22 * i) * 1.7 - 66), f"+{22 * i} hours", "serif", 42, GOLD, q, "m", shadow=.9)
    frame_text(im, "Simplified. The real slosh is messier: it rides on the tide, and the next weather joins in")

def storm(im, t, f):
    s = SC["storm66"]["start"]; h = float(np.interp(t, [s, b1("big1"), b0("big3") - 1, b1("big3")], [18, 41, 43, 48])); v = view("adria", 14.6, 42.7, .98, demname="adria"); im[:] = v.base; E = np.clip((v.lon - 5.6) / 3, 0, 1) * np.clip((25.6 - v.lon) / 2, 0, 1); p = v.sample(at("sp", h), SEXT); U, V_ = at("su", h), at("sv", h); sp = v.sample(np.hypot(U, V_) * 2.23694, SEXT); c, a = WR(sp); wash(im, c, a * E * (.95 - .5 * v.land)); im += v.coast[..., None] * 40; wash(im, np.array((232, 236, 250), np.float32), isolines(p, 2, 1.7, 2) * .24 * E); fl = flow("st", v, 3000, 22, .24); wash(im, np.array((255, 246, 230), np.float32), fl.step(f, lambda k: fl.field(U, V_, SEXT)) * .6 * E)
    dim(im, 1000, .5, 400); title(im, t, s, "The storm of 4 November 1966", "Everything at once"); x, y, _ = v.fwd(12.34, 45.44); dot(im, (x, y), 7, IVORY, 1, glow=8); text(im, (x - 18, y - 50), "Venice", "serif", 50, IVORY, 1, "r", shadow=.95); e = 1 - fade(t, b0("big2") - .3); e2 = fade(t, b0("big2")) * (1 - fade(t, cue("big3", "venice") - .3))
    n = int(np.interp(t, [cue("big1", "reached"), cue("big1", "194") + .8], [100, 194])); a = fade(t, cue("big1", "reached") - .2) * e; text(im, (1200, 250), f"{n} cm", "serif", 190, GOLD, a, shadow=.9); text(im, (1208, 464), "the highest tide ever measured in Venice", "semi", 32, IVORY, fade(t, cue("big1", "highest") - .3) * e); a = fade(t, cue("big1", "110") - .4) * e; text(im, (1200, 560), "22 hours", "serif", 110, IVORY, a); text(im, (1208, 690), "above the flood mark of 110 cm", "semi", 32, IVORY, a)
    if e2 > 0:
        x0, x1, y0 = 1130, 1800, 520; u = np.linspace(0, 1, 120); tide = lambda q: 62 * np.cos(2 * np.pi * (q * 1.35 - .32)); X = x0 + u * (x1 - x0); a = e2; rect(im, x0 - 40, 210, x1 + 40, 800, (16, 24, 52), a * .55); text(im, (x0 - 10, 226), "The moon's tide that day", "semi", 30, MUTED, a); line(im, np.stack([X, y0 - tide(u)], 1), (150, 214, 236), 4, a, 6); lo, hi = (.5 + .32) / 1.35, .32 / 1.35; pk = lambda c_: x0 + c_ * (x1 - x0)
        q = fade(t, cue("big2", "peak") - .1) * a; arrow(im, seg((pk(lo), y0 + 250), (pk(lo), y0 + 90)), ROSE, 6, q, 1, 6); text(im, (pk(lo), y0 + 200 - 8), "", "semi", 30); text(im, (pk(lo) + 24, y0 + 160), "Storm peak:\nlow tide", "semi", 34, ROSE, q); q = fade(t, cue("big2", "earlier") - .4) * a; arrow(im, seg((pk(lo) - 20, y0 - 130), (pk(hi) + 40, y0 - 130)), GOLD, 5, q, q); text(im, (pk(lo) + 6, y0 - 160), "A few hours earlier:", "semi", 30, GOLD, q); text(im, (pk(lo) + 6, y0 - 118), "+30 cm or more", "serif", 54, GOLD, q)
        text(im, (x0 - 10, 762), "Simplified curve", "sans", 22, MUTED, a)
    x, y, _ = v.fwd(11.26, 43.77); note(im, (x, y), (x - 110, y + 80), "Florence", fade(t, cue("big3", "florence") - .3), IVORY, 40, "flooded the same day"); a = fade(t, cue("big3", "how") - .3); text(im, (1140, 380), "How do you\nstop the sea?", "serif", 130, IVORY, a, shadow=.95, spacing=1.0); key(im, WIND, 1420, 1000, 420, [(10, "10"), (20, "20"), (30, "30"), (40, "40")], "Wind, mph", fade(t, s + 1)); hh = int(h); frame_text(im, "Weather: ERA5 reanalysis, Copernicus, via Open-Meteo. Tide study: Trincardi and others, 2016", f"{3 + hh // 24} Nov 1966, {hh % 24:02d}:00 GMT")

def gatecut(im, t, th, water, seaup, boat):
    """One gate from the side: lagoon left, sea right. th degrees, water = share of the box still full."""
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((18, 27, 62), np.float32) * (1 - yy) + np.array((70, 78, 116), np.float32) * yy; S, HX, HY, LL, TH = 22, 1230, 830, 29 * 22, 98; y0 = HY - 14 * S
    c, s_ = np.cos(np.radians(th)), np.sin(np.radians(th)); at_ = lambda u, v: (HX - c * u - s_ * v, HY - s_ * u + c * v); xs = np.linspace(-10, W + 10, 200); up = (1 - ease((th - 24) / 14)); gx = at_(LL * .8, 0)[0]
    lev = y0 - seaup * (np.where(xs > gx, 1, up)) + 3 * np.sin(xs / 41 + t * 1.8) + 2 * np.sin(xs / 19 - t * 1.4) * (xs > gx); q = np.clip((np.arange(H, dtype=np.float32)[:, None] - y0 + 40) / 420, 0, 1)[..., None]; m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [P(np.vstack([np.stack([xs, lev], 1), [[W + 10, H], [-10, H]]]))], 255, cv2.LINE_AA, 4); wash(im, np.array((62, 144, 188), np.float32) * (1 - q) + np.array((20, 54, 104), np.float32) * q, m.astype(np.float32) / 255 * .95); line(im, np.stack([xs, lev], 1), (206, 236, 250), 3, .8, 5)
    poly(im, [(-10, H + 10), (-10, HY), (HX - LL - 34, HY), (HX - LL - 14, HY + TH + 34), (HX - 150, HY + TH + 34), (HX - 40, HY + 44), (HX + 34, HY + 44), (HX + 34, HY), (W + 10, HY), (W + 10, H + 10)], (46, 50, 76), 1); line(im, [(-10, HY), (HX - LL - 34, HY), (HX - LL - 14, HY + TH + 34), (HX - 150, HY + TH + 34), (HX - 40, HY + 44), (HX + 34, HY + 44), (HX + 34, HY), (W + 10, HY)], (150, 160, 196), 3, .8)
    B = [(6, 0), (LL, 0), (LL - 26, TH), (170, TH), (56, 34), (6, 26)]; G = np.array([at_(*p) for p in B]); poly(im, G, (238, 244, 250), 1)
    if water > .02:
        uw = LL * water; w = [(6, 0), (uw, 0), (uw, min(TH, 34 + (uw - 56) * .56) if uw > 56 else 26), (min(uw, 170), TH if uw > 170 else 34), (56, 34), (6, 26)]; poly(im, [at_(*p) for p in w], (74, 150, 204), 1)
    line(im, np.vstack([G, G[:1]]), YELLOW, 9, 1, 5); dot(im, at_(14, 14), 15, YELLOW, 1); dot(im, at_(14, 14), 6, INK, 1)
    if boat is not None: bx, by = boat, y0 - 6 + 2 * np.sin(t * 1.6); poly(im, [(bx - 150, by - 34), (bx + 170, by - 34), (bx + 130, by + 20), (bx - 130, by + 20)], (226, 230, 240), 1); rect(im, bx - 110, by - 78, bx + 20, by - 34, (190, 200, 222), 1); [rect(im, bx - 100 + i * 24, by - 68, bx - 86 + i * 24, by - 52, (60, 84, 130), 1) for i in range(5)]; line(im, [(bx - 40, by - 78), (bx - 40, by - 126)], IVORY, 3, 1)
    return at_, LL, y0
def wallrow(im, t, r):
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((22, 30, 66), np.float32) * (1 - yy) + np.array((176, 126, 122), np.float32) * np.clip(yy * 2.1, 0, 1) ** 2 * .8 + np.array((40, 44, 80), np.float32) * yy; hz, base = 470, 640
    rect(im, 0, hz, W, H, (40, 86, 132), 1)
    for i in range(46): g = np.random.default_rng(i); y = hz + 4 + (base - hz) * g.uniform() ** 1.5; x = (g.uniform(0, W) + t * (8 + (y - hz) * .2)) % (W + 200) - 100; line(im, [(x, y), (x + 40 + (y - hz) * .7, y)], (170, 206, 230), 2, .35)
    n = 20; w = W / n
    for i in range(n):
        q = ease(r * 1.9 - .9 * abs((i * 7) % n) / n); top = base - 118 * q + 4 * np.sin(t * 1.3 + i * 1.9) * q; x = i * w
        if q > .02: poly(im, [(x + 5, top), (x + w - 5, top), (x + w - 2, base + 8), (x + 2, base + 8)], tuple(np.array(YELLOW) * (.86 + .12 * np.sin(i * 2.4))), min(1, q * 4)); rect(im, x + 5, top, x + w - 5, top + 9, (255, 236, 176), min(1, q * 4)); line(im, [(x + w / 2, top + 12), (x + w / 2, base)], (190, 142, 50), 2, .5 * q)
    yy = np.arange(base, H, dtype=np.float32)[:, None, None]; k = np.clip((yy - base) / 200, 0, 1); im[base:] = np.array((62, 104, 140), np.float32) * (1 - k) + np.array((20, 40, 80), np.float32) * k
    for i in range(n): q = ease(r * 1.9 - .9 * abs((i * 7) % n) / n); x = i * w; poly(im, [(x + 4, base + 6), (x + w - 4, base + 6), (x + w - 8, base + 6 + 90 * q), (x + 8, base + 6 + 90 * q)], YELLOW, .16 * q)
def gates(im, t, f):
    s = SC["gates"]["start"]; k2, kr, k4 = fade(t, b0("gate2") - .5, d=1), fade(t, cue("gate3", "side") - .6, d=1), fade(t, b0("gate4") - .5, d=1); L = []
    def m1(im):
        G = lagoon(*MAIN); G.draw(im); title(im, t, s, "Four barriers, 78 gates", "Fifty years in the making"); G.wall(im, fade(t, s + .6), 9)
        for (lo, la, n), c in zip(GAPS, ("21 + 20 gates", "19 gates", "18 gates")): x, y = G.xy(lo, la); note(im, (x + 14, y), (x + 130, y + 10), n, fade(t, s + 1.2), YELLOW, 38, c)
        a = fade(t, cue("gate1", "mose") - .3); text(im, (1250, 330), "Mosè", "serif", 210, IVORY, a, shadow=.9); text(im, (1262, 580), "MOdulo Sperimentale Elettromeccanico", "semi", 29, GOLD, a); text(im, (1262, 632), "and the Italian for Moses", "italic", 48, IVORY, fade(t, cue("gate1", "moses") - .4)); frame_text(im, OSM + ". Gates: mosevenezia.eu")
    def m2(im):
        th = 43 * ease((t - cue("gate3", "start") + .4) / 6.2); wt = 1 - .72 * ease((t - cue("gate3", "compressed") + .2) / 5); bx = np.interp(t, [cue("gate2", "boats") - 2.2, b1("gate2") + 2.2], [-260, W + 260]) if t < b1("gate2") + 2.2 else None
        A, LL, y0 = gatecut(im, t, th, wt, 40 * ease((t - b0("gate3") + .5) / 4), bx); title(im, t, b0("gate2") - .5, "One gate, seen from the side", "A box full of water", b0("gate3") - .2); title(im, t, b0("gate3") - .3, "One gate, seen from the side", "A box full of air"); text(im, (120, y0 + 60), "Lagoon", "italic", 58, IVORY, 1); text(im, (W - 120, y0 + 60), "Sea", "italic", 58, IVORY, 1, "r")
        e = 1 - fade(t, b0("gate3") - .2); x, y = A(LL / 2, 50); text(im, (x, y - 26), "20 m wide, up to 29 m long", "semi", 34, IVORY, fade(t, cue("gate2", "20") - .3) * e, "m", shadow=.9); x, y = A(0, 14); note(im, (x + 20, y), (x + 150, y + 90), "Hinge", fade(t, cue("gate2", "lie") - .2, cue("gate3", "side") - 1), YELLOW, 34); a = fade(t, cue("gate3", "compressed") - .1); q = a * (1 - fade(t, cue("gate3", "start") + 2.4))
        for i in range(24): g = np.random.default_rng(i); p = (t * .5 + g.uniform()) % 1; x, y = A(LL * g.uniform(.35, .95) , TH_ := g.uniform(20, 80)); dot(im, (x, y - 14 * p), g.uniform(3, 8), (150, 200, 232), a * .7 * np.sin(np.pi * p) * (wt < .9), 2)
        for i in range(16): g = np.random.default_rng(i + 40); p = (t * .7 + g.uniform()) % 1; x, y = A(60, 34); dot(im, (x - 26 * p - g.uniform(0, 40), y + 26 * p + g.uniform(-10, 24)), g.uniform(3, 6), (110, 186, 232), q * np.sin(np.pi * p))
        note(im, A(LL * .8, 40), (max(A(LL * .8, 40)[0] - 160, 330), A(LL * .8, 40)[1] - 150), "Air in", q, IVORY, 40); note(im, (A(60, 34)[0], A(60, 34)[1]), (HX_ := A(60, 34)[0] - 40, 985), "Water out", q, (150, 210, 240), 40, None, "r"); frame_text(im, "Not to scale. After the drawings published by the MOSE project")
    def m3(im): wallrow(im, t, (t - cue("gate3", "side") + .9) / 3.4); text(im, (64, 60), "Seen from the lagoon", "semi", 25, APRICOT, 1); text(im, (W / 2, 170), "A wall held up by air", "serif", 120, IVORY, fade(t, cue("gate3", "only") - .3), "m", shadow=.8); text(im, (W / 2, 700), "Drawing: 20 of the 78 gates", "sans", 25, MUTED, 1, "m"); frame_text(im, "Illustration")
    def m4(im):
        bg(im); q0 = b0("gate4"); title(im, t, q0 - .5, "The three highest tides on record at Venice", "The day it worked"); Y = lambda z: 880 - z * 3.1; a = fade(t, q0); line(im, [(150, Y(0)), (1100, Y(0))], (150, 166, 206), 2, a)
        for i, (yr, z, sub, c, w) in enumerate((("1966", 194, "city flooded", (92, 128, 190), cue("gate4", "two") - .2), ("2019", 189, "city flooded", (92, 128, 190), cue("gate4", "two") + .2), ("2022", 173, "gates up", YELLOW, cue("gate4", "173") - .6))): x = 190 + i * 310; g = ease((t - w) / 1.2); rect(im, x, Y(z * g), x + 200, Y(0), c, .95, 6 if i == 2 else 0); text(im, (x + 100, Y(z * g) - 86), f"{z} cm", "serif", 66, IVORY, fade(t, w + .4), "m"); text(im, (x + 100, 896), yr, "semi", 34, IVORY, fade(t, w), "m"); text(im, (x + 100, 936), sub, "sans", 25, MUTED, fade(t, w), "m")
        a = fade(t, cue("gate4", "city") - .2); text(im, (1240, 420), "Inside:", "serif", 90, IVORY, a); text(im, (1240, 520), "dry", "italic", 210, (150, 226, 226), a, spacing=1); text(im, (1244, 780), "22 November 2022", "semi", 32, MUTED, a); frame_text(im, "Heights: City of Venice tide centre and ISPRA. 2022 measured outside the gates")
    m1(im) if k2 < 1 else None
    for k, fn in ((k2, m2), (kr, m3), (k4, m4)):
        if k <= 0: continue
        if fn is m2 and kr >= 1 or fn is m3 and k4 >= 1: continue
        if k < 1: B = im.copy(); fn(im); im[:] = B * (1 - k) + im * k
        else: fn(im)

VE = Z["ve"][:910] / 10.
def december(im, t, f):
    bg(im); s = SC["december"]["start"]; title(im, t, s, "The sea just outside the gates", "Three mornings in a row"); X = lambda i: 170 + (i - 216) / (694) * 1590; Y = lambda z: 850 - (z + 35) * 3.55; i = np.arange(216, 910); r = ease((t - s - .4) / 7); n = max(2, int(len(i) * r)); a = fade(t, s + .3)
    for z in (0, 50, 100): line(im, [(170, Y(z)), (1760, Y(z))], (120, 136, 180), 1, .35 * a); text(im, (150, Y(z) - 16), f"{z}", "sans", 25, MUTED, a, "r")
    line(im, [(170, Y(110)), (1760, Y(110))], ROSE, 2, .9 * a); text(im, (1760, Y(110) - 44), "110 cm: gates rise when this is forecast", "semi", 27, ROSE, a, "r")
    for d in range(20, 25): text(im, (X((d - 18) * 144 + 72) if d < 24 else X(885), 900), ("Sun 20", "Mon 21", "Tue 22", "Wed 23", "Thu 24")[d - 20], "sans", 26, MUTED, a, "m"); line(im, [(X((d - 18) * 144), Y(-34)), (X((d - 18) * 144), Y(120))], (120, 136, 180), 1, .22 * a)
    q = np.stack([X(i[:n]), Y(VE[216:216 + n])], 1); poly(im, np.vstack([q, [[q[-1, 0], Y(-35)], [q[0, 0], Y(-35)]]]), WATER, .26 * a); line(im, q, (160, 220, 240), 4, a, 7)
    for d, w in ((20, "20th"), (21, "21st"), (22, "22nd")): c = fade(t, cue("dec1", w) - .2); j = (d - 18) * 144 + int(np.argmax(VE[(d - 18) * 144:(d - 18) * 144 + 72])); x, y = X(j), Y(VE[j]); dot(im, (x, y), 10, GOLD, c, glow=10); u = fade(t, cue("dec1", "gates", 1) - .2 + (d - 20) * .25); rect(im, x - 46, Y(VE[j]) - 104, x + 46, Y(VE[j]) - 60, YELLOW, u); text(im, (x, Y(VE[j]) - 100), "Shut", "semi", 30, INK, u, "m", shadow=0)
    c = fade(t, cue("dec2", "aim") - .2); rect(im, 170, Y(90), 1760, Y(-35), CALMC, c * .08); line(im, [(170, Y(90)), (1760, Y(90))], TEAL, 3, c, 6); text(im, (190, Y(-14)), "Inside the lagoon: kept below 90 cm", "semi", 32, TEAL, c); frame_text(im, "Tide gauge: Venice Lido, ISPRA and IOC/UNESCO, set to the city's datum by Under the Jet. Centimetres")

LIFTS = [(2021, 20, "2021"), (2022, 11, "11"), (2023, 25, "25"), (2024, 28, "28"), (2025, 27, "27"), (2026, 45, "45")]
def count(im, t, f):
    bg(im); s = SC["count"]["start"]; k = fade(t, b0("cnt3") - .4, d=1)
    if k < 1:
        title(im, t, s, "Times the gates have been raised, each year", "Built for five. Used for forty-five."); X = lambda i: 250 + i * 245; Y = lambda z: 860 - z * 13; a = fade(t, cue("cnt1", "they") - .3); rect(im, 170, Y(5), 1720, Y(2), TEAL, a * .4); line(im, [(170, Y(0)), (1720, Y(0))], (150, 166, 206), 2, fade(t, s + .5)); text(im, (1740, Y(5) - 36), "The plan:\n2 to 5", "semi", 30, TEAL, a, "l")
        ws = [cue("cnt1", "20")] + [cue("cnt1", w) for w in ("11", "25", "28", "27", "45")]
        for i, ((yr, n, _), w) in enumerate(zip(LIFTS, ws)): g = ease((t - w + .2) / .9); q = fade(t, w - .3, d=.5); c = GOLD if yr == 2026 else (112, 158, 214); rect(im, X(i), Y(n * g), X(i) + 150, Y(0), c, .95 * q, 8 if yr == 2026 else 0); text(im, (X(i) + 75, Y(n * g) - (96 if yr == 2026 else 76)), str(int(round(n * g))), "serif", 84 if yr == 2026 else 62, IVORY, q, "m"); text(im, (X(i) + 75, 876), str(yr), "semi", 30, IVORY if yr == 2026 else MUTED, fade(t, cue("cnt1", "this") - .2), "m")
        q = fade(t, cue("cnt2", "2024") - .2); x = X(3) + 118; line(im, [(x, Y(38)), (x, Y(0))], ROSE, 3, q); text(im, (x - 14, Y(44)), "October 2024: gates now\nrise at 110 cm, not 120", "semi", 30, ROSE, q, "r"); q = fade(t, cue("cnt2", "forecast") - .4); text(im, (64, 186), "Decided hours ahead, from a forecast", "italic", 46, IVORY, q); frame_text(im, "Counts: Venice lagoon authority, VeneziaToday. 2026 to 23 December. 2020, a part year: 13")
    if k > 0:
        B = im.copy(); bg(im); q0 = b0("cnt3"); title(im, t, q0 - .4, "The sea outside the gates, 26 January to 21 February 2026", "Thirty times in twenty-four days"); F = Z["feb"] / 10.; F = np.where(F < -500, np.nan, F); X = lambda i: 150 + i / len(F) * 1620; Y = lambda z: 850 - (z + 20) * 3.4; r = ease((t - q0 - .3) / 6); n = max(2, int(len(F) * r)); a = fade(t, q0)
        line(im, [(150, Y(110)), (1770, Y(110))], ROSE, 2, .9 * a); text(im, (1770, Y(110) - 210), "110 cm", "semi", 27, ROSE, 0, "r"); text(im, (134, Y(110) - 16), "110", "semi", 27, ROSE, a, "r"); text(im, (134, Y(50) - 16), "50", "sans", 25, MUTED, a, "r"); text(im, (134, Y(0) - 16), "0", "sans", 25, MUTED, a, "r"); i = np.arange(n); g = F[:n]; ok = np.isfinite(g)
        for sg in np.split(i, np.where(~ok)[0]):
            sg = sg[ok[sg]]
            if len(sg) > 3: p = np.stack([X(sg), Y(g[sg])], 1); line(im, p, (130, 196, 226), 2, a, 4); hi = np.maximum(g[sg], 110); poly(im, np.vstack([np.stack([X(sg), Y(hi)], 1), [[X(sg[-1]), Y(110)], [X(sg[0]), Y(110)]]]), ROSE, a * .9)
        for d, lab in ((0, "26 Jan"), (6, "1 Feb"), (13, "8 Feb"), (20, "15 Feb")): text(im, (X(d * 144), 900), lab, "sans", 25, MUTED, a, "l")
        c = fade(t, cue("cnt3", "storms") - .3); text(im, (W / 2, 210), "“Not the storms. The sea underneath them.”", "italic", 1, GOLD, 0, "m"); c = fade(t, cue("cnt3", "sea") - .3); line(im, [(150, Y(BASE + 5)), (1770, Y(BASE + 5))], GOLD, 5, 0, 9); text(im, (W / 2, 196), "Ordinary storms, on a higher sea", "italic", 60, GOLD, c, "m"); frame_text(im, "The gates rise on the forecast, so there are more lifts than peaks. Gauge: ISPRA, IOC/UNESCO (gap: no readings). Count: La Nuova Venezia")
        if k < 1: im[:] = B * (1 - k) + im * k

MSL = np.array(PT["msl"]); DEC = {1950: 13, 1960: 30, 1970: 31, 1980: 27, 1990: 44, 2000: 54, 2010: 95}
def levels(im, t, f):
    bg(im); s = SC["level"]["start"]; k2, k3 = fade(t, b0("lev2") - .2, d=1), fade(t, b0("lev3") - .4, d=1)
    if k3 < 1:
        title(im, t, s, "Average height of the sea at Venice, each year", "The slow rise underneath"); X = lambda y: 150 + (y - 1872) / 153 * 1130; Y = lambda z: 850 - (z + 12) * 10.6; a = fade(t, s + .5); yr = np.arange(1872, 1872 + len(MSL)); r = ease((t - cue("lev1", "every") + .4) / 4.5); n = max(2, int(len(MSL) * r)); sm = np.array([MSL[max(0, i - 5):i + 6].mean() for i in range(len(MSL))])
        for z in (0, 10, 20, 30, 40): line(im, [(150, Y(z)), (1280, Y(z))], IVORY if z == 0 else (120, 136, 180), 2 if z == 0 else 1, (.8 if z == 0 else .35) * a); text(im, (134, Y(z) - 16), f"{z}", "sans", 25, MUTED, a, "r")
        for y in (1880, 1920, 1960, 2000): text(im, (X(y), 880), str(y), "sans", 25, MUTED, a, "m")
        c = ramp([(-10, (92, 140, 224), 1), (15, (130, 206, 214), 1), (28, (250, 212, 146), 1), (41, (246, 130, 96), 1)]); cc = c(MSL)[0]; b = Y(-12); xx = X(yr)
        for i in range(n): line(im, [(xx[i], Y(0)), (xx[i], Y(MSL[i]))], cc[i], 5, .8 * a)
        line(im, np.stack([X(yr[:n]), Y(sm[:n])], 1), IVORY, 4, .95 * a, 6); text(im, (1278, Y(0) + 10), "0: the old mark", "semi", 26, IVORY, a, "r")
        q = fade(t, cue("lev1", "ocean") - .3) * (1 - k2); text(im, (1390, 330), "Ocean rising", "serif", 60, (246, 160, 110), q); text(im, (1392, 402), "as the world warms", "sans", 30, IVORY, q); q = fade(t, cue("lev1", "itself") - .5) * (1 - k2); text(im, (1390, 500), "City sinking", "serif", 60, (150, 190, 236), q); text(im, (1392, 572), "slowly, on soft ground", "sans", 30, IVORY, q)
        q = fade(t, cue("lev2", "40") - .3); note(im, (X(2025), Y(37.4)), (X(2025) - 150, Y(41.8)), "+37 cm", q, GOLD, 50, None)
        for i, (nm, base) in enumerate((("Then", 0), ("Now", 37))): q = k2; x = 1430 + i * 210; yb = 850; kk = 3.0; rect(im, x, yb - base * kk, x + 130, yb, (246, 160, 110), q * .95); g = ease((t - cue("lev2", "storm") + .6) / 1.2); rect(im, x, yb - (base + 85 * g) * kk, x + 130, yb - base * kk, (112, 158, 214), q * .95); text(im, (x + 65, 870), nm, "semi", 32, IVORY, q, "m"); text(im, (x + 65, yb - (base + 52) * kk), "same\nstorm", "semi", 28, INK, g * q, "m", shadow=0)
        yy = 850 - 110 * 3.0; line(im, [(1400, yy), (1800, yy)], ROSE, 3, k2); text(im, (1400, yy - 44), "flood mark", "semi", 27, ROSE, k2); frame_text(im, "Sea level: ISPRA, Venice Punta della Salute, 1872 to 2025. White line: 11-year average. Centimetres")
    if k3 > 0:
        B = im.copy(); bg(im); q0 = b0("lev3"); title(im, t, q0 - .4, "Tides of 110 cm or more, each ten years", "Thirteen, then ninety-five"); Y = lambda z: 860 - z * 6.4; line(im, [(170, Y(0)), (1750, Y(0))], (150, 166, 206), 2, 1)
        for i, (y, n) in enumerate(DEC.items()): w = q0 + .3 + (i * .28 if i else 0) + (0 if i < 6 else cue("lev3", "95") - q0 - 2.6); w = cue("lev3", "13") - 1 if i == 0 else cue("lev3", "13") + .6 + i * .3 if i < 6 else cue("lev3", "95") - .5; g = ease((t - w) / .9); x = 200 + i * 222; hot = i in (0, 6); rect(im, x, Y(n * g), x + 150, Y(0), GOLD if hot else (92, 128, 190), .95, 7 if hot else 0); text(im, (x + 75, Y(n * g) - (100 if hot else 66)), str(n), "serif", 88 if hot else 50, IVORY if hot else MUTED, fade(t, w + .3), "m"); text(im, (x + 75, 876), f"{y}s", "semi", 30, IVORY if hot else MUTED, 1, "m")
        frame_text(im, "Counts: City of Venice tide centre")
        if k3 < 1: im[:] = B * (1 - k3) + im * k3

def price(im, t, f):
    L = lagoon(*MAIN); L.draw(im); s = SC["price"]["start"]; k = fade(t, b0("pri2") - .3, d=1); br = np.sin(2 * np.pi * (t - s) / 7.5); wash(im, np.array((92, 206, 206), np.float32), L.lag * (.12 + .1 * br) * (1 - .6 * k)); title(im, t, s, "What the lagoon needs", "It breathes, twice a day", b0("pri2") - .3); title(im, t, b0("pri2") - .3, "Salt marsh, the lagoon's own flood defence", "The wall that starves a wall")
    for lo, la, n in GAPS: x, y = L.xy(lo, la); d = np.sign(br) or 1; c = np.sqrt(abs(br)) * (1 - k); o = 26 * (t * 1.2 % 1) * d; a, b = (x + 190 - o, y + 30), (x - 30 - o, y - 6); arrow(im, seg(a, b) if d > 0 else seg((x - 10 - o, y - 6), (x + 200 - o, y + 30)), GOLD if d > 0 else TEAL, 9, c * fade(t, cue("pri1", "breathes") - .3), 1, 9)
    for i, (w, n) in enumerate((("water", "Clean water"), ("oxygen", "Oxygen"), ("fish", "Fish"), ("port", "A working port"))): text(im, (1260, 300 + i * 104), n, "serif", 74, IVORY, fade(t, cue("pri1", w) - .3) * (1 - k), shadow=.9)
    pu = .55 + .12 * np.sin(t * 1.5); cut = fade(t, cue("pri2", "third") - .4); screen(im, (90, 220, 150), cv2.GaussianBlur(L.marsh, (0, 0), 7) * k * .5 * (1 - .4 * cut)); wash(im, np.array((126, 222, 160), np.float32), L.marsh * k * pu * (1 - .35 * cut)); a = k * (1 - fade(t, cue("pri2", "one") - .3)); x, y = L.xy(12.47, 45.52); note(im, (x, y), (x + 170, y + 110), "Salt marsh", a, (150, 232, 180), 44, "grows on mud that high tides carry in")
    a = fade(t, cue("pri2", "one") - .2); text(im, (1240, 300), "Mud reaching the marshes", "semi", 36, IVORY, a); g = ease((t - cue("pri2", "cut")) / 1.6); rect(im, 1240, 372, 1240 + 500, 410, (60, 74, 116), a); rect(im, 1240, 372, 1240 + 500 * (1 - .32 * g), 410, (150, 232, 180), a, 5); text(im, (1240, 440), "−32%", "serif", 150, GOLD, fade(t, cue("pri2", "third") - .5)); text(im, (1246, 616), "during tides when the gates were shut", "sans", 29, MUTED, fade(t, cue("pri2", "third") - .2)) ; frame_text(im, OSM + ". Marsh study: University of Padua, Nature Water, 2026")

def future(im, t, f):
    bg(im); s = SC["future"]["start"]; title(im, t, s, "Days a year the gates would have to shut, 2095 to 2099", "One year, at the end of the century"); q0 = cue("fut1", "gates") - .2; q1 = cue("fut1", "250") + 1; n = 250 * ease((t - q0) / (q1 - q0)); a = fade(t, s + .5); mdays = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31); order = D.setdefault("ord", np.argsort(np.random.default_rng(5).permutation(365)))
    cold = D.setdefault("cold", np.argsort(np.argsort(np.abs(((np.arange(365) + 182 - 330) % 365) - 182) + np.random.default_rng(6).uniform(0, 80, 365))))
    m = [np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)]; i = 0
    for r, k in enumerate(mdays):
        for d in range(k): c = tuple(P([(250 + d * 30.5, 246 + r * 60)])[0]); cv2.circle(m[int(cold[i] < n)], c, 11 * 16, 255, -1, cv2.LINE_AA, 4); i += 1
        text(im, (212, 230 + r * 60), "JFMAMJJASOND"[r], "semi", 27, MUTED, a, "r")
    for mm, c, g in ((m[0], (74, 98, 150), 0), (m[1], YELLOW, 6)): shape(im, lambda z, mm=mm: np.copyto(z, mm), c, a, g)
    b = fade(t, q0); text(im, (1330, 270), "about", "italic", 50, IVORY, b); text(im, (1330, 310), f"{int(round(n / 10) * 10)}", "serif", 230, GOLD, b, spacing=1); text(im, (1336, 556), "days a year,\nif emissions stay very high", "semi", 34, IVORY, b, spacing=1.2); text(im, (1336, 670), "Low emissions: about half that", "sans", 30, TEAL, fade(t, cue("fut1", "250") + .8)); text(im, (1330, 760), "Not a gate. A dam.", "italic", 74, IVORY, fade(t, cue("fut1", "dam") - .3)); frame_text(im, "Study: OGS Trieste, Scientific Reports, October 2026. Which days are shut is illustrative")

SE = np.array(PT["ens"]["se"], np.float32); TH = 27.5
def newyear(im, t, f):
    bg(im); s = SC["newyear"]["start"]; k = fade(t, b0("new2") - .3, d=1); i0, i1 = 32, 80; win = slice(56, 80); hit = np.nanmax(SE[:, win], 1) >= TH
    if k < 1:
        title(im, t, s, "South-easterly wind in the middle of the Adriatic, 51 forecasts", "A New Year sirocco?"); X = lambda i: 170 + (i - i0) / (i1 - 1 - i0) * 1090; Y = lambda z: 850 - (z + 30) * 8.2; a = fade(t, s + .4); r = ease((t - cue("new1", "recording")) / 4.5); n = max(2, int((i1 - i0) * r)); g = fade(t, cue("new1", "third") - .4)
        for z in (-20, 0, 20): line(im, [(170, Y(z)), (1260, Y(z))], (120, 136, 180), 1, .35 * a); text(im, (152, Y(z) - 16), str(z).replace("-", "−"), "sans", 25, MUTED, a, "r")
        line(im, [(170, Y(TH)), (1260, Y(TH))], ROSE, 2, a); text(im, (180, Y(TH) - 44), "As strong as 20 December", "semi", 27, ROSE, a)
        J = np.argsort(hit); G = [q for q in J if hit[q] and g > 0]; xy = lambda j: P(np.stack([X(np.arange(i0, i0 + n)), Y(SE[j, i0:i0 + n])], 1))
        for grp, c, w, al in [([q for q in J if q not in G][u::4], (126, 166, 214), 2, .36 - .16 * g) for u in range(4)] + [(G[u::4], tuple(np.array((126, 166, 214)) * (1 - g) + np.array(GOLD) * g), 2 if g < .5 else 3, .36 + .49 * g) for u in range(4)]: shape(im, lambda m: cv2.polylines(m, [xy(j) for j in grp], False, 255, w, cv2.LINE_AA, 4) if grp else None, c, al * a)
        for d in range(6): text(im, (X(i0 + d * 8 + 4), 890), ("28 Dec", "29", "30", "31 Dec", "1 Jan", "2")[d], "sans", 25, MUTED, a, "m")
        text(im, (1400, 360), f"{int(hit.sum())} of 51", "serif", 130, GOLD, g); text(im, (1406, 520), "forecasts reach it\nbetween 31 December\nand 2 January", "semi", 34, IVORY, g, spacing=1.25); frame_text(im, "ECMWF ensemble via Open-Meteo, downloaded 24 Dec 2026. Miles an hour; below zero blows the other way", "Made Christmas Eve 2026")
    if k > 0:
        B = im.copy(); bg(im); q0 = b0("new2"); title(im, t, q0 - .3, "The moon's share of the tide", "The same wind, a week later"); X = lambda d: 150 + (d - 20) / 15 * 1560; Y = lambda z: 640 - z * 4.2; d = 1 + np.arange(len(ASTRO)) / 48; m = (d >= 20) & (d <= 35); a = fade(t, q0); r = ease((t - q0) / 3); n = max(2, int(m.sum() * r)); p = np.stack([X(d[m]), Y(ASTRO[m])], 1)[:n]; line(im, [(150, Y(0)), (1710, Y(0))], (140, 156, 200), 1, .6 * a); poly(im, np.vstack([p, [[p[-1, 0], Y(0)], [p[0, 0], Y(0)]]]), WATER, a * .25); line(im, p, (150, 214, 236), 4, a, 6)
        for q, lab in ((20.5, "20 Dec"), (24, "24 Dec"), (28, "28 Dec"), (32, "1 Jan"), (34.6, "4 Jan")): text(im, (X(q), 930), lab, "sans", 25, MUTED, a, "m")
        for dd, z, lab, c, w in ((23.4, 46, "+46 cm", GOLD, cue("new2", "moon")), (32.4, 30, "+30 cm", TEAL, cue("new2", "weakest") - .2)): q = fade(t, w); line(im, [(X(dd) - 90, Y(z)), (X(dd) + 90, Y(z))], c, 4, q, 6); text(im, (X(dd), Y(z) - 92), lab, "serif", 68, c, q, "m"); moon(im, X(dd), Y(z) - 156, 46, 1 if dd < 30 else -.4, q)
        a = fade(t, cue("new2", "15") - .3); text(im, (X(28), 262), "15 cm lower", "italic", 70, IVORY, a, "m"); frame_text(im, "Tide calculated from ISPRA's constants for Punta della Salute, Venice")
        if k < 1: im[:] = B * (1 - k) + im * k

LAYER = [("The slow rise", "rise", 37, (246, 160, 110)), ("The moon", "moon", 42, (196, 208, 236)), ("The air", "air", 10, (92, 140, 214)), ("The wind", "wind", 34, (104, 208, 204)), ("The slosh", "slosh", 14, (170, 150, 226))]
def close(im, t, f):
    s = SC["close"]["start"]; L = lagoon(*MAIN); k = fade(t, b0("end2") - .3, d=1); k3 = fade(t, b0("end3") - .3, d=1); L.draw(im); seawind(im, L, f, "close", 54, .3 * (1 - .7 * (L.lag + L.isl).clip(0, 1)), seed=23); L.wall(im, .3 + .7 * k3, 7, YELLOW, 8); x, y = L.xy(*VEN); dot(im, (x, y), 5, IVORY, 1); text(im, (x - 16, y - 62), "Venice", "serif", 60, IVORY, 1 - k * (1 - k3), "r", shadow=.95); im *= 1 - .45 * k * (1 - k3); e = 1 - k
    XX, YY, kk = 1240, 940, 4.6; z = 0; tube(im, XX, YY, kk, 160, e * fade(t, s + .6), marks=((110, "gates shut"),))
    for n, w, dz, c in LAYER: g = ease((t - cue("end1", w) + .3) / .9); level(im, XX, YY, kk, z, z + dz * g, c, e * .96, t, wave=1.5 if g < 1 else 0); text(im, (XX - 24, YY - (z + dz * g / 2) * kk - 26), n, "serif", 46, c, g * e, "r", shadow=.95); z += dz * g
    text(im, (XX + 146, YY - 24), "Sizes are an example", "sans", 24, MUTED, e * fade(t, s + 1)); title(im, t, s, "Why the sea climbs", "Never one thing", b0("end2") - .3)
    q = k * (1 - k3); a = fade(t, cue("end2", "button") - .5) * q; text(im, (W / 2, 130), "When would you shut the gates?", "serif", 104, IVORY, a, "m", shadow=.9)
    for x, n, hd, w, c in ((560, "110", "Keep the streets dry", "110", TEAL), (1360, "130", "Let the lagoon breathe", "130", GOLD)): a = fade(t, cue("end2", w) - .3) * q; text(im, (x, 330), n, "serif", 330, c, a, "m", shadow=.9, spacing=1); text(im, (x, 690), hd, "semi", 40, IVORY, a, "m")
    text(im, (W / 2, 470), "or", "italic", 90, IVORY, fade(t, cue("end2", "or") - .2) * q, "m"); text(im, (W / 2, 820), "Tell me below", "italic", 60, IVORY, fade(t, cue("end2", "tell") - .3) * q, "m")
    a = fade(t, cue("end3", "this", 1) - .3, d=1.2); text(im, (1410, 330), "Under the Jet", "serif", 130, IVORY, a, "m", shadow=.85); text(im, (1410, 480), "Send this to someone who\nkeeps meaning to go", "italic", 50, GOLD, fade(t, cue("end3", "send") - .3), "m", shadow=.85)
    text(im, (W / 2, 960), "Map © OpenStreetMap contributors. Weather: ECMWF, Copernicus ERA5. Tides: ISPRA, City of Venice, IOC/UNESCO. Voice: AI generated.", "sans", 22, MUTED, a, "m")
    if a < .5: frame_text(im, OSM + ". Wind: ECMWF", a=1 - a)

FN = dict(hook=hook, lagoon=city, heights=heights, moon=moonscene, sirocco=sirocco, tilt=tilt, seiche=seiche, storm66=storm, gates=gates, december=december, count=count, level=levels, price=price, future=future, newyear=newyear, close=close)
XF = .9
GRAIN = np.random.default_rng(1).normal(0, 1.1, (H + 64, W + 64, 1)).astype(np.float32)
def scene(s, t, f):
    im = np.zeros((H, W, 3), np.float32); FN[s["scene"]](im, t, f); z = 1 + .022 * (t - s["start"]) / max(s["end"] - s["start"], 1); return im, z
def probe(f):
    """Before a part that starts at frame f: read the winds of the ten seconds before it."""
    Flow.probe = True
    for k in sorted({*range(max(0, f - 300), f, 10), *(q for q in (int(np.ceil((s["start"] - XF / 2) * FPS)) for s in T["scenes"]) if f - 300 <= q < f and q > 0)}): frame(k)
    Flow.probe = False
def frame(f):
    t = f / FPS; S = T["scenes"]; i = max(k for k, s in enumerate(S) if s["start"] - XF / 2 <= t or k == 0); im, _ = scene(S[i], t, f)
    if i and t < S[i]["start"] + XF / 2: k = float(ease((t - S[i]["start"] + XF / 2) / XF)); im = scene(S[i - 1], t, f)[0] * (1 - k) + im * k
    if t > DUR - 1.4: im = im * float(ease((DUR - t) / 1.4))
    g = np.random.default_rng(f).integers(0, 64, 2); return np.clip(im + GRAIN[g[0]:g[0] + H, g[1]:g[1] + W], 0, 255).astype(np.uint8)

if __name__ == "__main__":
    a = sys.argv; out = a[2] if a[1] != "--part" else a[4]; os.makedirs(out, exist_ok=True)
    if a[1] in ("--stills", "--sheet"):
        ts = [float(x) for x in a[3:]] if a[1] == "--stills" else [b["end"] - .5 for b in T["beats"]]
        for t in ts: cv2.imwrite(f"{out}/s{t:06.1f}.jpg", frame(int(t * FPS))[..., ::-1], [1, 92]); print(t, flush=True)
    else:
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); lo, hi = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", "60", f"{out}/part_{i:03d}.mp4"], stdin=subprocess.PIPE)
        probe(lo)
        for f in range(lo, hi):
            p.stdin.write(frame(f).tobytes())
            if (f - lo) % 60 == 0: print(f - lo, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
