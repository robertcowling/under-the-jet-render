"""Christmas Eve 2026, the recut. python episodes/xmas-recut/film.py --stills OUT t t | --part i n OUT | --sheet OUT
One camera that never cuts: maps fly into one another, matched on the ground. Every frame depends on time alone."""
import glob, json, os, subprocess, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import utj.engine as E
from utj.engine import *
HERE = os.path.dirname(os.path.abspath(__file__))

T = json.load(open(f"{HERE}/timing.json")); PT = json.load(open(f"{HERE}/points.json")); Z = np.load(f"{HERE}/data.npz"); X_ = np.load(f"{HERE}/extra.npz"); D = {}
BEAT = {b["id"]: b for b in T["beats"]}; SC = {s["scene"]: s for s in T["scenes"]}; DUR = T["duration"]; N = int(round(DUR * FPS)); EXT = tuple(Z["ext"]); STEP = Z["steps"].astype(float); JEXT = (-180, 179.5, 0, 90)
SKYB, VIOLET = (150, 196, 255), (176, 140, 246)

# ── words fade as a scene leaves, so they never ride along with the flying camera ──
E.MUTED = (224, 228, 244); INKA = [1.0]; _t, _n, _k = E.text, E.note, E.key
def text(im, xy, txt, kind="sans", size=28, colour=IVORY, alpha=1.0, *a, **k): _t(im, xy, txt, kind, size, colour, alpha * INKA[0], *a, **k)
E.text = text
def note(im, at, to, txt, alpha, *a, **k):
    if alpha * INKA[0] > .004: o = INKA[0]; INKA[0] = 1; _n(im, at, to, txt, alpha * o, *a, **k); INKA[0] = o
def key(im, st, x, y, w, lab, ti, alpha, *a): o = INKA[0]; INKA[0] = 1; _k(im, st, x, y, w, lab, ti, alpha * o, *a); INKA[0] = o

def get(k):
    if k not in D: D[k] = Z[k].astype(np.float32) / float(Z[k + "_s"])
    return D[k]
def at(k, h):
    a = get(k); i = int(np.clip(np.searchsorted(STEP, h, "right") - 1, 0, len(a) - 2)); q = float(np.clip((h - STEP[i]) / (STEP[i + 1] - STEP[i]), 0, 1)); return a[i] * (1 - q) + a[i + 1] * q
def b0(i): return BEAT[i]["start"]
def b1(i): return BEAT[i]["end"]
MISS = []
def cue(i, words, k=0, frac=.5):
    n = lambda w: "".join(c for c in w.lower() if c.isalnum() or c == ".").strip(".")
    for word in words.split("|"):
        q = [w[0] for w in BEAT[i]["words"] if n(w[2]).startswith(word)]
        if q: return q[min(k, len(q) - 1)]
    if (i, words) not in MISS: MISS.append((i, words)); print("no cue", i, words, flush=True)
    return b0(i) + (b1(i) - b0(i)) * frac
def clock(h): h += .02; d = 24 + int(h // 24); return f"{ {23: 'Wed', 24: 'Thu', 25: 'Fri', 26: 'Sat', 27: 'Sun'}.get(d, '')} {d} Dec, {int(h % 24):02d}:00 GMT"

class CView(View):
    """A map drawn once, seen through a camera: z is the zoom, (lon, lat) the place held at the middle."""
    M = np.float32([[1, 0, 0], [0, 1, 0]])
    def raw(s, lon, lat): return View.fwd(s, lon, lat)
    def fwd(s, lon, lat): x, y, ok = View.fwd(s, lon, lat); return s.M[0, 0] * x + s.M[0, 2], s.M[1, 1] * y + s.M[1, 2], ok
    def shoot(s, im, z, lon=None, lat=None, at=(.5, .5)):
        x, y = (W / 2, H / 2) if lon is None else [float(q) for q in View.fwd(s, lon, lat)[:2]]; tx, ty = W * at[0] - z * x, H * at[1] - z * y
        tx, ty = min(0, max(W - z * W, tx)), min(0, max(H - z * H, ty)); s.M = np.float32([[z, 0, tx], [0, z, ty]]); im[:] = cv2.warpAffine(im, s.M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
ID = np.float32([[1, 0, 0], [0, 1, 0]]); _V, _F = {}, {}
def view(k, *a, **q):
    if k not in _V: _V[k] = CView(*a, **q)
    _V[k].M = ID; return _V[k]
def flow(k, v, *a, **q):
    if k not in _F: _F[k] = Flow(v, *a, **q)
    return _F[k]
def run(t, a, b): return float(ease((t - a) / max(b - a, .1)))
def glide(t, a, b): u = float(np.clip((t - a) / max(b - a, .1), 0, 1)); return u * u * u * (u * (6 * u - 15) + 10)

JET = [(80, (60, 92, 176), 0), (105, (66, 150, 204), .4), (130, (84, 214, 206), .68), (155, (226, 230, 160), .84), (175, (255, 200, 110), .93), (200, (255, 140, 92), .97), (225, (246, 84, 110), .98)]
TW = [(-6, (70, 72, 190), .82), (-1, (56, 122, 214), .76), (3, (66, 176, 212), .66), (6, (112, 206, 178), .56), (8.5, (236, 210, 130), .68), (11, (255, 176, 92), .84), (13, (250, 122, 82), .9), (15, (232, 78, 98), .92)]
T2 = [(-8, (92, 70, 190), .9), (-2, (66, 108, 214), .88), (3, (62, 166, 216), .84), (6.5, (92, 206, 186), .82), (9.5, (226, 220, 138), .85), (12, (255, 178, 92), .9), (14, (250, 116, 84), .94), (17, (226, 66, 104), .95)]
T8 = [(-12, (88, 66, 186), .9), (-6, (62, 104, 214), .86), (-1, (62, 164, 218), .8), (4, (100, 208, 184), .7), (8, (250, 206, 116), .82), (12, (252, 128, 84), .92), (15, (232, 74, 100), .94)]
GUST = [(20, (60, 90, 160), 0), (30, (66, 140, 206), .55), (40, (92, 210, 196), .75), (50, (255, 204, 110), .88), (60, (250, 112, 92), .95)]
SNOW = [(2, (70, 90, 200), 0), (10, (72, 122, 226), .5), (30, (96, 188, 244), .74), (55, (208, 236, 255), .9), (75, (255, 255, 255), .97), (95, (255, 196, 236), .98)]
JETR, TWR, T2R, T8R, GR, SR = (ramp(x) for x in (JET, TW, T2, T8, GUST, SNOW)); SRC = "Forecast: ECMWF, 00:00 GMT run, 24 Dec 2026"
TCOL = ramp([(-8, (120, 96, 230), 1), (-2, (78, 126, 236), 1), (3, (72, 184, 232), 1), (6.5, (110, 220, 190), 1), (9.5, (246, 224, 130), 1), (12, (255, 168, 88), 1), (15, (248, 92, 96), 1)])
def tc(q): return TCOL(np.array([float(q)], np.float32))[0][0]
def frame_text(im, src=SRC, when=None, a=1.0):
    text(im, (64, 1010), "Under the Jet", "serif", 32, IVORY, .9 * a); text(im, (246, 1018), src, "sans", 21, MUTED, .95 * a)
    if when: text(im, (W - 64, 54), when, "semi", 30, IVORY, a, "r")
def title(im, t, s, kicker, head, hold=None):
    a = fade(t, s + .5, hold or 1e9, .7); text(im, (66, 52), kicker, "semi", 27, APRICOT, a); text(im, (62, 84), head, "serif", 88, IVORY, a, spacing=1.0)
def bg(im, a=(14, 16, 48), b=(40, 30, 78)): yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array(a, np.float32) * (1 - yy) + np.array(b, np.float32) * yy
def jetlayer(im, v, h, f, fl, ext=None, amount=1.0, u="u300", w="v300"):
    ext = ext or EXT; U, V_ = at(u, h), at(w, h); z = v.sample(np.hypot(U, V_) * 2.23694, ext); c, a = JETR(z); m = amount * (v.disc if v.disc is not None else 1)
    screen(im, c, cv2.GaussianBlur(np.clip((z - 120) / 80, 0, 1), (0, 0), 26) * .34 * m); wash(im, c, a * m * .92)
    buf = fl.step(f, lambda k: fl.field(U, V_, ext)); im += ((255 - im) * (buf * m * np.clip((z - 40) / 90, .1, .85))[..., None]) * np.array((1, .96, .88), np.float32); return z
def isobars(im, v, h, alpha=.5, step=4): z = v.sample(cv2.GaussianBlur(at("msl", h), (0, 0), 1.0), EXT); wash(im, np.array((240, 240, 255), np.float32), isolines(z, step, 1.7, 1.5) * alpha); return z
def extreme(h, lo, box):
    a = at("msl", h); w, e, s, n = box; y0, y1, x0, x1 = int((EXT[3] - n) * 4), int((EXT[3] - s) * 4), int((w - EXT[0]) * 4), int((e - EXT[0]) * 4); q = a[y0:y1, x0:x1]; k = q.argmin() if lo else q.argmax(); i, j = np.unravel_index(k, q.shape); return w + j / 4, n - i / 4, float(q[i, j])
def coast(im, v, k): im += v.coast[..., None] * k
def pin(im, v, lon, lat, name, val, a, colour, dx=16, size=60, anchor="l", dy=0):
    x, y, _ = v.fwd(lon, lat); x, y = float(x), float(y); dot(im, (x, y), 8, colour, a, glow=10); text(im, (x + dx, y - size * .95 + dy), val, "serif", size, colour, a, anchor, shadow=.95); text(im, (x + dx, y + size * .06 + dy), name, "semi", 28, IVORY, a, anchor, shadow=.95)

# ── satellite: frames half an hour apart, joined along the movement between them ──
SATX = dict(air=(-72, 42, 27, 71), geo=(-27, 21, 45, 64.5)); _S = {}
def sath(p): q = os.path.basename(p)[4:10]; return (int(q[:2]) - 24) * 24 + int(q[2:4]) + int(q[4:]) / 60
SATF = {k: sorted((sath(p), p) for p in glob.glob(f"{HERE}/sat/{k}_*.jpg")) for k in SATX}
def _sat(k, i):
    if (k, i) not in _S:
        if len(_S) > 14: _S.pop(next(iter(_S)))
        _S[(k, i)] = cv2.imread(SATF[k][i][1])[..., ::-1].copy()
    return _S[(k, i)]
def _of(k, i):
    q = ("of", k, i)
    if q not in _S:
        g = [cv2.cvtColor(cv2.resize(_sat(k, j), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for j in (i, i + 1)]; o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); _S[q] = tuple(cv2.GaussianBlur(o.calc(a, b, None), (0, 0), 4) for a, b in (g, g[::-1]))
    return _S[q]
def sat(v, k, h):
    """The satellite picture at any moment, on this map."""
    F = SATF[k]; hs = [q[0] for q in F]; h = float(np.clip(h, hs[0], hs[-1])); i = int(np.clip(np.searchsorted(hs, h, "right") - 1, 0, len(F) - 2)); q = (h - hs[i]) / (hs[i + 1] - hs[i]); w, e, s, n = SATX[k]
    if ("m", k) not in v._maps:
        hh, ww = _sat(k, i).shape[:2]; v._maps[("m", k)] = ((v.lon - w) / (e - w) * ww - .5).astype(np.float32), ((n - v.lat) / (n - s) * hh - .5).astype(np.float32)
    mx, my = v._maps[("m", k)]; A, B = _of(k, i); r = lambda a, x, y: cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); sm = lambda o: cv2.resize(r(o, mx[::4, ::4] / 2, my[::4, ::4] / 2), (W, H), interpolation=cv2.INTER_LINEAR) * 2
    a, b = sm(A), sm(B); return r(_sat(k, i), mx - a[..., 0] * q, my - a[..., 1] * q).astype(np.float32) * (1 - q) + r(_sat(k, i + 1), mx - b[..., 0] * (1 - q), my - b[..., 1] * (1 - q)).astype(np.float32) * q
def inside(v, k, m=2.5):
    if ("in", k) not in v._maps: w, e, s, n = SATX[k]; v._maps[("in", k)] = (ease((v.lon - w) / m) * ease((e - v.lon) / m) * ease((v.lat - s) / m) * ease((n - v.lat) / m)).astype(np.float32)
    return v._maps[("in", k)]

# ── scenes ──────────────────────────────────────────────────────────────────────────────────────────
def s_sat(im, t, f):
    s = SC["sat"]; v = view("sat", -14, 50, 2.75); h = float(np.interp(t, [0, s["end"]], [-14, 18.4])); im[:] = np.clip(sat(v, "air", h) * 1.06 + 4, 0, 255); coast(im, v, 120); j = fade(t, cue("hook2", "jet") - 1.0, d=1.2)
    if j > 0:
        U, V_ = at("u300", max(h, 0)), at("v300", max(h, 0)); z = v.sample(np.hypot(U, V_) * 2.23694, EXT); fl = flow("sj", v, 3000, 21, .12); b = fl.step(f, lambda k: fl.field(U, V_, EXT)); m = np.clip((z - 95) / 55, 0, 1) * j; screen(im, np.array((255, 232, 190), np.float32), cv2.GaussianBlur(np.clip((z - 135) / 60, 0, 1), (0, 0), 16) * .30 * j); wash(im, np.array((255, 252, 240), np.float32), np.clip(b * 1.15, 0, 1) * m)
    v.shoot(im, 1.03 + .13 * glide(t, 0, s["end"]), -10, 50)
    q = 1 - fade(t, b0("hook2") - .3, d=.6); im *= 1 - .22 * q; text(im, (W / 2, 356), "The warmest Christmas night", "serif", 146, IVORY, q, "m", shadow=.85); text(im, (W / 2, 508), "ever measured in Britain?", "italic", 118, GOLD, q, "m", shadow=.85)
    for lon, lat, w, n, c in ((-33, 53.5, "reds", "Cold, dry air", (255, 214, 236)), (-13.5, 42.6, "greens", "Warm, subtropical air", (196, 250, 196))): x, y, _ = v.fwd(lon, lat); text(im, (float(x), float(y)), n, "italic", 62, c, fade(t, cue("hook2", w) - .2, d=.5), "m", shadow=.95)
    x, y, _ = v.fwd(-21.5, 52.2); note(im, (float(x), float(y)), (float(x) + 210, float(y) + 60), "The jet stream", fade(t, cue("hook2", "jet") + .1), IVORY, 48, "200 mph, 9 km up"); frame_text(im, "Contains modified EUMETSAT Meteosat data 2026, airmass view", clock(h + .01))

CITY = [("Edinburgh", -3.2, 55.95, 14, 1), ("Heathrow", -.45, 51.48, 14, 1), ("Lisbon", -9.1, 38.7, 14, 1), ("Athens", 23.7, 37.9, 11, -1), ("Rome", 12.5, 41.9, 9, 1), ("Madrid", -3.7, 40.4, 6, 1)]
def s_obs(im, t, f):
    s = SC["obs"]; v = view("obs", 4, 46.8, 2.75, cx=.54); im[:] = v.base; h = float(np.interp(t, [s["start"], cue("obs1", "seven|7") + .6], [11, 19])); z = v.sample(at("t2", h), EXT); c, a = T2R(z); wash(im, c, a * (.06 + .88 * v.land)); coast(im, v, 90); fl = flow("ob", v, 2300, 22, .15); U, V_ = at("u10", h), at("v10", h); wash(im, np.array((255, 250, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .34)
    v.shoot(im, 1.0 + .04 * glide(t, s["start"], s["end"])); title(im, t, s["start"], "Temperature this evening", "Edinburgh, or Lisbon?")
    for (n, lo, la, q, d), w in zip(CITY, ("edinburgh", "edinburgh", "lisbon", "athens", "rome", "madrid")): pin(im, v, lo, la, n, f"{q}°", fade(t, cue("obs1", w) - .15 + (.7 if n == "Heathrow" else 0), d=.4), (255, 250, 240) if q < 14 else (255, 226, 150), 20 * d, 100 if n in ("Edinburgh", "Lisbon") else 74, "l" if d > 0 else "r")
    frame_text(im, "Colours: ECMWF forecast. Numbers: airport observations, 19:00 GMT", clock(h))

def s_jet(im, t, f):
    s = SC["jet"]; v = view("jet", -20, 53, 3.7); im[:] = v.base; h = 12 + run(t, s["start"], s["end"]) * 9; g = fade(t, cue("jet1", "underneath|strong", frac=.25) - .6, d=1.6); c, a = T8R(v.sample(at("t850", h), EXT)); wash(im, c, a * g * .82); jetlayer(im, v, h, f, flow("jet", v, 3200, 2, .1), amount=1 - .12 * g); v.shoot(im, 1.0 + .16 * glide(t, s["start"], s["end"]), -17, 55)
    title(im, t, s["start"], "The jet stream, about 9 km up", "Why it's so fast"); U = np.hypot(at("u300", h), at("v300", h)) * 2.23694; q = U[80:160, 180:345]; i, j = np.unravel_index(q.argmax(), q.shape); x, y, _ = v.fwd(EXT[0] + (180 + j) / 4, EXT[3] - (80 + i) / 4); x, y = float(x), float(y)
    note(im, (x, y), (x + 170, y - 130), "200 mph", fade(t, s["start"] + 1.2), IVORY, 58, "the fastest wind on this map")
    for w, lo, la, n, c in (("cold", -36, 62.5, "Cold air", (190, 214, 255)), ("warm", -19, 45, "Warm air", (255, 214, 150))): x, y, _ = v.fwd(lo, la); text(im, (float(x), float(y)), n, "italic", 88, c, fade(t, cue("jet1", w) - .2, d=.5), "m", shadow=.9)
    key(im, JET, 1420, 1000, 420, [(100, "100"), (150, "150"), (200, "200")], "Wind speed, mph", fade(t, s["start"] + 1)); frame_text(im, SRC + ". Colour beneath: temperature a mile up", clock(h))

def arc(cx, cy, r, a, b, k=60): q = np.radians(np.linspace(a, b, k)); return np.stack([cx + r * np.cos(q), cy + r * np.sin(q)], 1)
def arrow(im, pts, colour, w, a, upto=1.0, glow=0):
    pts = np.asarray(pts, float); n = max(2, int(len(pts) * min(upto, 1))); p = pts[:n]; line(im, p, colour, w, a, glow); d = p[-1] - p[max(0, n - 4)]; d /= np.hypot(*d) + 1e-6; q = np.array([-d[1], d[0]]); L = 10 + w * 3; shape(im, lambda m: cv2.fillPoly(m, [P([p[-1] + d * L, p[-1] + q * L * .55, p[-1] - q * L * .55])], 255, cv2.LINE_AA, 4), colour, a * (upto > .05))
PRES = ramp([(950, (112, 70, 214), .95), (968, (78, 104, 230), .9), (985, (64, 158, 226), .8), (1000, (74, 196, 206), .66), (1012, (120, 200, 170), .5), (1022, (244, 206, 118), .66), (1031, (255, 158, 88), .85), (1040, (244, 98, 92), .92)])
def s_pressure(im, t, f):
    s = SC["pressure"]; v = view("press", -17, 54.2, 3.95); im[:] = v.base; h = 15 + run(t, s["start"], s["end"]) * 6; U, V_ = at("u850", h), at("v850", h); fl = flow("press", v, 4200, 3, .19); c, a = PRES(v.sample(at("msl", h), EXT)); wash(im, c, a * .82); coast(im, v, 70); wash(im, np.array((255, 250, 240), np.float32), np.clip(fl.step(f, lambda k: fl.field(U, V_, EXT)) * .8, 0, 1)); isobars(im, v, h, .5); v.shoot(im, 1.0 + .08 * glide(t, s["start"], s["end"]), -14, 53)
    title(im, t, s["start"], "Air pressure at the surface", "Caught in between")
    for low, box, word, nm, c in ((True, (-45, 0, 52, 72), "low", "Low", (222, 214, 255)), (False, (-12, 4, 38, 47), "high", "High", (255, 232, 190))):
        lon, lat, p = extreme(h, low, box); x, y, _ = v.fwd(lon, lat); x, y = float(x), float(y); a = fade(t, cue("press1", word) - .2, d=.5); text(im, (x, y - 66), nm, "serif", 92, c, a, "m", shadow=.9); text(im, (x, y + 32), f"{p:.0f} hPa", "semi", 30, IVORY, a, "m", shadow=.9); g = fade(t, cue("press1", "anti" if low else "clockwise", 0 if low else 1) - .2, d=1.4)
        if g > 0: arrow(im, arc(x, y + 6, 150, 200, -90) if low else arc(x, y + 6, 160, 160, 450), IVORY, 7, .95 * g * INKA[0], g, 9)
    a = fade(t, cue("press1", "funnel") - .3, d=1.3)
    for k in range(5):                          # the stream between them, drawn as a broad ribbon of lines
        q = np.linspace(-31 + k * 1.2, -7 + k * 1.6, 50); la = 37 - k * 1.1 + 18.5 * ((q - q[0]) / (q[-1] - q[0])) ** 1.2; x, y, _ = v.fwd(q, la); arrow(im, np.stack([x, y], 1), (255, 236, 176), 6, .85 * a * INKA[0], a, 12)
    frame_text(im, when=clock(h))

SWc = ramp([(33, (255, 96, 92), 1), (39, (255, 150, 84), 1), (45, (255, 208, 120), 1), (51, (220, 240, 190), 1), (58, (150, 224, 250), 1)])
def s_swarm(im, t, f):
    s = SC["swarm"]; v = view("sw", -17, 46.5, 2.75); SW, sh = X_["swarm"], X_["sh"]; tb, ta = b0("traj1") + 2.2, cue("traj2", "azores"); te = b1("traj2") - .4
    h = float(np.interp(t, [tb, ta - .4, ta + 1.6, te], [30, -18, -18, 30])); im[:] = v.base; g = inside(v, "air"); a = .92 * g; S = sat(v, "air", h) * .62; im *= 1 - a[..., None]; im += S * a[..., None]; coast(im, v, 90); buf = np.zeros((H, W, 3), np.uint8)
    lon, lat = SW[:, 0], SW[:, 1]; i = float(np.interp(h, sh, np.arange(len(sh)))); L = 16; n = lon.shape[1]; back = t < ta + .6; ks = np.clip(i + np.linspace(L if back else -L, 0, 17), 0, len(sh) - 1.001); k0 = ks.astype(int); q = (ks - k0)[:, None]; lo = lon[k0] * (1 - q) + lon[k0 + 1] * q; la = lat[k0] * (1 - q) + lat[k0 + 1] * q; x, y, _ = View.fwd(v, lo, la); col = SWc(la[-1])[0]; pts = np.round(np.stack([x, y], 2) * 16).astype(np.int32); vis = fade(t, s["start"] + .3, d=1)
    for m in range(1, 17):
        w = .8 * (m / 16) ** 1.7
        for j in range(n): cv2.line(buf, tuple(int(q) for q in pts[m - 1, j]), tuple(int(q) for q in pts[m, j]), tuple(float(c) * w for c in col[j]), 1, cv2.LINE_AA, 4)
    for j in range(n): cv2.circle(buf, tuple(int(q) for q in pts[-1, j]), 44, tuple(float(c) * .75 + 62 for c in col[j]), -1, cv2.LINE_AA, 4)
    B = buf.astype(np.float32) * vis; gl = cv2.resize(cv2.GaussianBlur(cv2.resize(B, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3.5), (W, H)); k_ = np.clip(B.max(2, keepdims=True) / 150, 0, 1); im += (255 - im) * np.clip(gl / 255 * .55, 0, .75); im *= 1 - k_; im += np.maximum(B, 0) * k_ + 0
    v.shoot(im, float(np.interp(t, [s["start"], ta, te], [1.22, 1.02, 1.12])), float(np.interp(t, [s["start"], ta, te], [-9, -18, -11])), float(np.interp(t, [s["start"], ta, te], [51, 45, 50])))
    title(im, t, s["start"], "420 pieces of air, followed hour by hour", "Where our air has been"); x, y, _ = v.fwd(-27.5, 38.6); note(im, (float(x), float(y)), (float(x) - 120, float(y) - 190), "The Azores", fade(t, ta - .3, te - 3.2), IVORY, 52, "Wednesday morning"); text(im, (W - 64, 52), clock(h), "semi", 34, GOLD, vis, "r"); frame_text(im, "Traced through ECMWF winds. Contains modified EUMETSAT data 2026")

def s_wbpt(im, t, f):
    s = SC["wbpt"]; v = view("wb", -9, 52.5, 2.75); im[:] = v.base; h = 21 + run(t, s["start"], s["end"]) * 18; c, a = TWR(v.sample(at("tw", h), EXT)); wash(im, c, a * .94); coast(im, v, 90); isobars(im, v, h, .26); fl = flow("wb", v, 2600, 5, .17); U, V_ = at("u850", h), at("v850", h); wash(im, np.array((255, 252, 244), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .5); v.shoot(im, 1.0 + .14 * glide(t, s["start"], s["end"]), -7, 53)
    title(im, t, s["start"], "Tracing the air by its heat and moisture", "The warm sector")
    def edge(lat, l0, l1, rising): r = cv2.GaussianBlur(at("tw", h), (0, 0), 2)[int((EXT[3] - lat) * 4)]; j0, j1 = int((l0 - EXT[0]) * 4), int((l1 - EXT[0]) * 4); d = np.diff((r[j0:j1] > 8.5).astype(int)); k = np.where(d == (1 if rising else -1))[0]; return EXT[0] + (j0 + (k[0] if rising else k[-1]) + .5) / 4 if len(k) else (l0 + l1) / 2
    x, y, _ = v.fwd(-20, 45.6); text(im, (float(x), float(y)), "Subtropical air", "italic", 72, IVORY, fade(t, cue("mass1", "subtropical") - .3), "m", shadow=.8)
    for w, la, l0, l1, to, nm, c in (("warm", 56, -8, 24, (150, -100), "Warm front", (255, 200, 180)), ("cold", 56, -40, -3, (-160, -90), "Cold front", (190, 220, 255))): x, y, _ = v.fwd(edge(la, l0, l1, w == "cold"), la); x, y = float(x), float(y); note(im, (x, y), (min(x + to[0], 1600) if w == "warm" else x + to[0], y + to[1]), nm, fade(t, cue("mass1", w) - .2), c, 46, None, "l" if w == "warm" else "r")
    key(im, TW, 1420, 1000, 420, [(-4, ""), (12, "")], "Polar air                       Subtropical air", fade(t, s["start"] + 1)); frame_text(im, SRC, clock(h))

def ukmap(cx=.36): return view(f"uk{cx}", -3.6, 54.9, 1.12, cx=cx, demname="uk")
RP = [("Rhyl", "North Wales coast", (255, 160, 92)), ("London", "London", (255, 222, 130)), ("Edinburgh", "Edinburgh", (110, 196, 255))]
def s_night(im, t, f):
    s = SC["night"]; v = ukmap(.30); im[:] = v.base; ts = b0("night2"); h = float(np.interp(t, [s["start"], ts, b1("night2") - .8], [19, 24, 48])); c, a = T2R(v.sample(at("t2", h), EXT)); wash(im, c, a * (.05 + .9 * v.land)); coast(im, v, 90); fl = flow("nt", v, 2000, 6, .17); U, V_ = at("u10", h), at("v10", h); wash(im, np.array((255, 250, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .42); im *= (1 - .62 * ease((np.arange(W, dtype=np.float32) - 760) / 480))[None, :, None]; v.shoot(im, 1.0 + .04 * run(t, s["start"], s["end"]))
    title(im, t, s["start"], "Hour by hour, tonight and Christmas Day", "The number to beat"); a = fade(t, cue("night1", "twelve|12") - .3, b0("night2") - .1, .5); x = 1090; text(im, (x, 330), "12.4°", "serif", 330, APRICOT, a); text(im, (x + 8, 690), "Christmas Day 2023: the mildest\nplaces never got colder than this", "semi", 40, IVORY, a)
    g = fade(t, b0("night2") + .1, d=.8); X0, X1, Y0, Y1 = 1040, 1830, 280, 860; XX = lambda q: X0 + (q - 18) / 31 * (X1 - X0); YY = lambda q: Y1 - (q - 7) / 8 * (Y1 - Y0)
    if g > 0:
        shape(im, lambda m: cv2.rectangle(m, tuple(P([(XX(24), Y0 - 20)])[0]), tuple(P([(XX(48), Y1)])[0]), 255, -1, cv2.LINE_AA, 4), (150, 150, 230), .13 * g); text(im, (XX(36), Y0 - 66), "Christmas Day", "italic", 40, IVORY, g, "m")
        for q in (8, 10, 12, 14): text(im, (X0 - 14, YY(q) - 15), f"{q}°", "sans", 25, MUTED, g, "r"); line(im, [(X0, YY(q)), (X1, YY(q))], (150, 160, 210), 1, .2 * g)
        k = h - 18
        for n, lab, c in RP:
            A = np.array(PT["race"][n]); m = np.arange(A.shape[1]); hi = int(np.floor(k)) + 1; q = lambda r: np.vstack([np.stack([XX(18 + m[:hi]), YY(r[:hi])], 1), [[XX(18 + k), YY(np.interp(k, m, r))]]]); B = np.zeros((H, W), np.uint8)
            for lv in (5, 15, 25): lo_, hi_ = np.percentile(A, [lv, 100 - lv], 0); M = np.zeros((H, W), np.uint8); cv2.fillPoly(M, [P(np.vstack([q(hi_), q(lo_)[::-1]]))], 255, cv2.LINE_AA, 4); wash(im, np.array(c, np.float32), M.astype(np.float32) / 255 * .22 * g)
            md = q(np.median(A, 0)); line(im, md, c, 5, g, 8); dot(im, md[-1], 9, IVORY, g, glow=10); text(im, (md[-1][0] - 14, md[-1][1] + (-66 if n == "Rhyl" else 26)), lab, "semi", 28, c, g * fade(t, b0("night2") + 1.2) , "r", shadow=.95)
        line(im, [(X0, YY(12.4)), (X1, YY(12.4))], (255, 120, 110), 3, g, 8); text(im, (X0 + 6, YY(12.4) + 12), "Record: 12.4°", "semi", 28, (255, 170, 160), g, "l", shadow=.95)
        for q, l in ((18, "18:00"), (24, "midnight"), (36, "midday"), (48, "midnight")): text(im, (XX(q), Y1 + 16), l, "sans", 24, MUTED, g, "m")
    frame_text(im, "ECMWF: map, and the range of 51 forecasts", clock(h))

OD = sorted(PT["odds"], key=lambda o: o[1])
def s_odds(im, t, f):
    s = SC["odds"]; bg(im); cx = 960; X = lambda q: 150 + (q - 11.8) / 2.2 * 1640; G = 880; st = {}; g = np.random.default_rng(3); order = g.permutation(len(OD)); ta, tb = b0("odds1") + .4, b1("odds1") - .4; won = fade(t, cue("odds2", "seven|7") - .2, d=.8); yy = np.arange(H, dtype=np.float32)[:, None, None]
    x = X(12.45); w_ = ease((np.arange(W, dtype=np.float32) - x) / 60)[None, :, None]; im += w_ * np.array((86, 34, 30), np.float32) * np.clip((yy - 200) / 700, 0, 1) * (.35 + .65 * won) * fade(t, ta)
    title(im, t, s["start"], "140 forecasts from four weather centres", "Will it go?"); line(im, [(x, 300), (x, G + 16)], (255, 150, 130), 4, fade(t, ta), 10); text(im, (x, 236), "Record, 12.4°", "semi", 34, (255, 178, 160), fade(t, ta), "m")
    for q in (12, 12.5, 13, 13.5): text(im, (X(q), G + 34), f"{q:g}°", "sans", 28, MUTED, fade(t, ta), "m")
    text(im, (150, G + 78), "Mildest low in the UK on Christmas Day, one dot for each forecast", "sans", 27, MUTED, fade(t, ta)); r = 17.4
    for k, (o, rk) in enumerate(zip(OD, np.argsort(order))):
        b = round(o[1] * 10); j = st.get(b, 0); st[b] = j + 1; t0 = ta + rk / len(OD) * (tb - ta - .9); u = np.clip((t - t0) / .9, 0, 1)
        if u <= 0: continue
        px, py = X(b / 10) + (18.6 if j % 2 else -18.6), G - 24 - (j // 2) * 37.2; fall = 1 - (1 - u) ** 2; bounce = np.sin(np.pi * np.clip((u - .72) / .28, 0, 1)) * 14; y = -40 + (py + 40) * min(1, u / .72) ** 2 - bounce if u < 1 else py; hot = o[1] >= 12.45; c = np.array((255, 168, 88) if hot else (92, 150, 250), np.float32); c = c * (1 if hot else 1 - .45 * won) + (np.array((40, 24, 0)) * won if hot else 0); dot(im, (px, y), r, tuple(c), 1, glow=9 * hot * won); dot(im, (px - 5, y - 6), 5, (255, 255, 255), .28)
    p = .7 * run(t, cue("odds2", "seventy|70", 0, .5) - .9, cue("odds2", "seventy|70", 0, .5) + .5); text(im, (W - 90, 190), f"{int(round(p * 100))}%", "serif", 250, APRICOT, fade(t, cue("odds2", "seventy|70", 0, .5) - 1.0), "r"); text(im, (W - 100, 440), "Under the Jet's estimate", "semi", 36, IVORY, fade(t, cue("odds2", "estimate") - .3), "r"); a = fade(t, cue("odds2", "daytime") - .2); text(im, (W - 100, 520), "Under 10%", "serif", 76, (130, 190, 255), a, "r"); text(im, (W - 100, 606), "for the daytime record, 15.6°", "semi", 30, IVORY, a, "r")
    frame_text(im, "Our estimate, from ECMWF, DWD, NOAA and Met Office ensembles at 21 places, hourly values, via Open-Meteo")

DEC = np.vstack([X_["dec"], X_["dec26"][None]]); YRS = np.append(X_["yrs"], 2026); UU = np.linspace(0, 30, 121); from scipy.interpolate import PchipInterpolator as _I; ROW = np.stack([_I(np.arange(31), r)(UU) for r in DEC])
def s_ridge(im, t, f):
    """Every December as a curtain of light, 1940 at the back. Real perspective, painted back to front."""
    s = SC["ridge"]; bg(im, (10, 10, 36), (30, 22, 66)); a, b, c, e = s["start"], b0("ridge2"), b0("ridge3"), s["end"]; K = lambda *q: float(np.interp(0, [0], [0])) if False else None
    def cam(q): kt = [a, (a + b) / 2, b + .3, cue("ridge2", "tomorrow") + .3, c + .5, e]; u = np.searchsorted(kt, t) - 1; u = int(np.clip(u, 0, 4)); r = glide(t, kt[u], kt[u + 1]); return q[u] * (1 - r) + q[u + 1] * r
    yaw, pit, dist, ty = np.radians(cam([-34, -16, 0, 10, 4, -12])), np.radians(cam([20, 27, 27, 24, 30, 27])), cam([6.4, 6.6, 6.0, 5.3, 7.0, 6.7]), cam([-.6, 0, .3, .7, 0, 0]); F = 1900
    tx = cam([.1, .3, 1.0, 1.25, .25, .1])
    def pr(x, y, z): x = x - tx; xx = x * np.cos(yaw) - (y - ty) * np.sin(yaw); yy = x * np.sin(yaw) + (y - ty) * np.cos(yaw); dd = dist - yy * np.cos(pit) - z * np.sin(pit); zz = z * np.cos(pit) - yy * np.sin(pit); return np.stack([W / 2 + F * xx / dd, cam([640, 640, 640, 640, 800, 800]) - F * zz / dd], -1), dd
    xs = (UU - 15) / 15 * 2.35; grow = lambda i: float(ease((t - a + .6 - i / 87 * 3.0) / .9)); Q = np.zeros((H, W, 3), np.uint8); n = len(ROW); xm = 24 * 4; seam = []; hz = lambda v_: (v_ + 6) / 19 * .95
    for i in range(n):
        yv = (i / (n - 1) - .5) * 5.4; k = grow(i); top, dd = pr(xs, np.full(121, yv), hz(ROW[i]) * k); bot, _ = pr(xs, np.full(121, yv), np.zeros(121)); dep = float(np.clip(1.25 - (dd.mean() - 3) / 7.5, .35, 1.1)); col = TCOL(ROW[i].astype(np.float32))[0] * dep
        if k <= 0: continue
        tp, bt = np.round(top).astype(np.int32), np.round(bot).astype(np.int32); md = np.round(top * .45 + bot * .55).astype(np.int32)
        for j in range(120): cc = col[j]; cv2.fillConvexPoly(Q, np.array([tp[j], tp[j + 1], md[j + 1], md[j]]), tuple(float(q) * .52 for q in cc)); cv2.fillConvexPoly(Q, np.array([md[j], md[j + 1], bt[j + 1], bt[j]]), tuple(float(q) * .22 + p_ for q, p_ in zip(cc, (8, 7, 22))))
        T16 = np.round(top * 16).astype(np.int32)
        for j in range(120): cv2.line(Q, tuple(int(q) for q in T16[j]), tuple(int(q) for q in T16[j + 1]), tuple(float(min(255, q * 1.12)) for q in col[j]), 3 if i == n - 1 else 2, cv2.LINE_AA, 4)
        seam.append((top[xm], ROW[i][xm], k))
        cv2.circle(Q, tuple(int(q) for q in np.round(top[xm] * 16)), int((3 + 9 / max(dd[xm], 1.5) * 1.7) * 16), (255, 250, 236), -1, cv2.LINE_AA, 4) if fade(t, cue("ridge1", "bright|line", frac=.8) - .4) > .5 or t > b else None
    B = Q.astype(np.float32); m = B.max(2, keepdims=True) > 0; im[:] = np.where(m, B, im); gl = cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(B - 120, 0, 255), (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 5), (W, H)); im += gl * .8
    g = fade(t, cue("ridge1", "bright|line", frac=.8) - .4)
    if len(seam) > 3 and g > 0: line(im, np.array([q[0] for q in seam]), (255, 244, 214), 2, .5 * g * INKA[0], 10)
    title(im, t, a, "Every December day in London since 1940", "A landscape of Decembers")
    for yr, w, bt_, lab, sub in ((2010, "twenty|2010|there", "ridge2", "2010", "−4.6°"), (2023, "2023|warmest", "ridge2", "2023", "12.2°"), (2026, "tomorrow", "ridge2", "Tomorrow", "12.3° forecast")):
        i = yr - 1940; q = fade(t, cue(bt_, w, frac=.1) - .2, c + .1, .5); p = seam[i][0] if i < len(seam) else (0, 0); off = {2010: (-280, -150), 2023: (-150, -300), 2026: (170, -190)}[yr]; note(im, p, (p[0] + off[0], p[1] + off[1]), lab, q, GOLD if yr == 2026 else IVORY, 50, sub)
    for d, x_ in ((1, 0), (10, 9), (20, 19), (31, 30)): p, _ = pr(np.array([(x_ - 15) / 15 * 2.35]), np.array([2.82]), np.array([0.])); text(im, (p[0][0], p[0][1] + 8), f"{d} Dec", "sans", 25, MUTED, fade(t, a + 3) * (1 - fade(t, b)), "m")
    q = fade(t, cue("ridge3", "landscape") - .2); text(im, (W - 80, 140), "+2.5°", "serif", 210, APRICOT, fade(t, cue("ridge3", "two|2.5|2") - .3), "r", shadow=.9); text(im, (W - 90, 368), "Average Christmas Day: 3.6° in 1941 to 1970,\n6.1° in 1996 to 2025", "semi", 30, IVORY, fade(t, cue("ridge3", "two|2.5|2") + .5), "r", shadow=.95)
    frame_text(im, "Daily averages: ERA5 reanalysis (Copernicus) via Open-Meteo. 2026: ECMWF")

RG = PT["rain"]; RC = ramp([(0, (70, 120, 220), 1), (4, (72, 190, 240), 1), (12, (110, 236, 200), 1), (22, (255, 220, 120), 1), (34, (255, 130, 100), 1), (40, (246, 90, 130), 1)])
def s_rain(im, t, f):
    s = SC["rain"]; v = ukmap(.5); q = fade(t, b0("rain2") - .5, d=1.2); h = float(np.interp(t, [s["start"] + .8, cue("rain1", "nearly|forty|40", frac=.55) + .8], [.5, 19])); Zm = 1.04 + .05 * run(t, s["start"], s["end"]); a = 1 - q
    if q < 1:
        im[:] = v.base; m = inside(v, "geo", .8)[..., None]; im *= 1 - .8 * m; im += sat(v, "geo", h) * .62 * m; coast(im, v, 90); v.shoot(im, Zm)
        lay = np.zeros((H, W, 3), np.uint8); P_ = []
        for lo, la, n, ev in RG: P_.append((la, lo, sum(b * min(1, max(0, (h - u) * 4 + 1)) for u, b in ev if u <= h + .01)))
        A = np.array(sorted(P_, reverse=True)); x, y, _ = v.fwd(A[:, 1], A[:, 0]); C = RC(A[:, 2].astype(np.float32))[0]
        for i in range(len(A)):
            px, py, r = float(x[i]), float(y[i]), A[i, 2]; c = tuple(float(k) for k in C[i])
            if r < .3: cv2.circle(lay, (int(px * 16), int(py * 16)), 24, (104, 122, 172), -1, cv2.LINE_AA, 4); continue
            L = 5.2 * r; w = 2.6; cv2.fillPoly(lay, [P([(px - w, py), (px + w, py), (px + w, py - L), (px - w, py - L)])], tuple(k * .8 for k in c), cv2.LINE_AA, 4); cv2.circle(lay, (int(px * 16), int((py - L) * 16)), 74, tuple(min(255, k * .7 + 80) for k in c), -1, cv2.LINE_AA, 4)
        B = lay.astype(np.float32); gl = cv2.resize(cv2.GaussianBlur(cv2.resize(B, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3), (W, H)); k = np.clip(B.max(2, keepdims=True) / 90, 0, 1); im *= 1 - k; im += B * k + gl * .7
    if q > 0:
        G = np.zeros_like(im); G[:] = v.base; c, al = GR(v.sample(get("gust"), EXT)); wash(G, c, al * .92); coast(G, v, 100); fl = flow("rn", v, 2600, 9, .24); U, V_ = at("u10", 36), at("v10", 36); wash(G, np.array((255, 252, 244), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .6); v.shoot(G, Zm); im[:] = im * (1 - q) + G * q
    elif Flow.probe: pass
    title(im, t, s["start"], "Real rain gauges, since midnight", "The hills take the rain", b0("rain2") - .3); title(im, t, b0("rain2") - .3, "Strongest gusts to the end of Boxing Day", "And the wind")
    x, y, _ = v.fwd(-5.0, 56.425); note(im, (float(x), float(y) - 200), (float(x) - 260, float(y) + 20), "39 mm", fade(t, cue("rain1", "forty|40") - .2) * a, IVORY, 64, "Glen Strae, Argyll"); x, y, _ = v.fwd(.3, 52.5); note(im, (float(x), float(y)), (float(x) + 200, float(y) - 70), "Almost nothing", fade(t, cue("rain1", "eastern") - .2) * a, GOLD, 52, "typical gauge: 0 mm")
    x, y, _ = v.fwd(-7.4, 58.2); note(im, (float(x), float(y)), (float(x) - 130, float(y) + 90), "50 to 60 mph", fade(t, cue("rain2", "gusts") - .2), IVORY, 50, "on exposed coasts"); w = fade(t, cue("rain2", "swim") - .4); text(im, (W - 80, 640), "Check before you swim", "serif", 62, GOLD, w, "r"); text(im, (W - 82, 722), "metoffice.gov.uk   gov.uk/check-flooding", "semi", 28, IVORY, w, "r")
    if a > 0: text(im, (W - 64, 52), f"{int(h):02d}:{int(h % 1 * 4) * 15:02d} GMT", "semi", 40, GOLD, a, "r")
    key(im, GUST, 1420, 1000, 420, [(30, "30"), (40, "40"), (50, "50"), (60, "60")], "Gust, mph", q); frame_text(im, "Gauges: SEPA, Environment Agency. Contains modified EUMETSAT data 2026" if q < .5 else SRC)

SN = X_["snow"].astype(np.float32) / 10; SNX = tuple(X_["snext"])
def s_alps(im, t, f):
    s = SC["alps"]; k = glide(t, cue("alps1", "drops|alps") - .4, cue("alps1", "drops|alps") + 2.0)
    def wide(im):
        v = view("eu", 4, 53, 2.7); im[:] = v.base; h = 20 + run(t, s["start"], s["start"] + 9) * 10; jetlayer(im, v, h, f, flow("eu", v, 2800, 11, .1)); v.shoot(im, 1.0 + .1 * k, 10, 49.5); title(im, t, s["start"], "The same jet, further downstream", "Straight into the Alps", cue("alps1", "drops|alps") + .4); frame_text(im, when=clock(h)); return v
    def close(im):
        v = view("al", 12.6, 47.35, .32, demname="alps"); im[:] = v.base * .8; h = float(np.interp(t, [cue("alps1", "drops|alps") + .8, cue("alps1", "end", frac=.9) + .3], [0, 48])); i = min(int(h / 3), 15); q = h / 3 - i; F_ = SN[i] * (1 - q) + SN[i + 1] * q; c, a = SR(v.sample(F_, SNX)); wash(im, c, a * .82); L = np.clip((v.base.mean(2) - 60) / 90, -.5, .8); im *= (1 + .38 * L * a)[..., None]
        fl = flow("al", v, 2200, 12, .2); U, V_ = at("u850", 6 + h * .6), at("v850", 6 + h * .6); wash(im, np.array((255, 226, 176), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .55); g = np.random.default_rng(5); n = 900; x, y, r = g.uniform(0, W, n), g.uniform(0, H, n), g.uniform(1.2, 3.4, n); xx = (x + t * (46 + 26 * r)) % W; yy = (y + t * (60 + 40 * r)) % H; m = np.zeros((H, W), np.uint8); [cv2.circle(m, (int(p * 16), int(q_ * 16)), int(z_ * 16), 255, -1, cv2.LINE_AA, 4) for p, q_, z_ in zip(xx, yy, r)]; den = cv2.GaussianBlur(a, (0, 0), 20); im += (255 - im) * (m.astype(np.float32) / 255 * den * .6)[..., None]
        v.shoot(im, 1.0 + .10 * run(t, cue("alps1", "drops|alps"), s["end"]), 13.2, 47.45); title(im, t, cue("alps1", "drops|alps") + 1.1, "New snow, building up hour by hour", "A wall in the way")
        x, y, _ = v.fwd(13.6, 47.47); cm = 90 * np.clip(float(np.interp(h, STEP[:17], [0, .1, 1.2, 3.1, 9.5, 18, 25.5, 31.1, 40.3, 44.8, 52.6, 61.2, 68.1, 74.7, 81.1, 87.1, 91.4])) / 91.4, 0, 1); note(im, (float(x), float(y)), (float(x) + 130, float(y) - 210), f"{cm:.0f} cm", fade(t, cue("alps1", "drops|alps") + 2), IVORY, 72, "Dachstein, Austria"); x, y, _ = v.fwd(13.04, 47.8); dot(im, (float(x), float(y)), 6, IVORY, INKA[0]); text(im, (float(x) - 14, float(y) - 18), "Salzburg", "semi", 28, IVORY, 1, "r"); x, y, _ = v.fwd(11.4, 47.27); dot(im, (float(x), float(y)), 6, IVORY, INKA[0]); text(im, (float(x) - 14, float(y) - 18), "Innsbruck", "semi", 28, IVORY, 1, "r")
        a = fade(t, cue("alps2", "avalanches") - .3); text(im, (66, 800), "High avalanche risk", "serif", 76, IVORY, a, shadow=.95); text(im, (68, 892), "avalanche.report   lawinen.at", "semi", 32, GOLD, a, shadow=.95); key(im, SNOW, 1420, 1000, 420, [(10, "10"), (30, "30"), (55, "55"), (90, "90")], "New snow, cm", 1.0); frame_text(im, SRC + ". 1 mm of water taken as 1 cm of snow", clock(h)); return v
    if k <= 0: return wide(im)
    if k >= 1: return close(im)
    o = INKA[0]; INKA[0] = 0; A = np.zeros_like(im); va = wide(A); Ma = va.M; B = np.zeros_like(im); vb = close(B); INKA[0] = o; fly(im, A, B, (va, Ma), (vb, vb.M), k); return vb

def s_front(im, t, f):
    s = SC["front"]; v = view("fr", -3, 53.6, 1.75); im[:] = v.base; h = float(np.interp(t, [s["start"], cue("flip1", "eleven|11") - .3, cue("flip1", "eleven|11") + 1.2, cue("flip1", "midnight") - .3], [44, 54, 55, 72])); z = v.sample(at("t850", h), EXT); c, a = T8R(z); wash(im, c, a * .92); coast(im, v, 110); isobars(im, v, h, .34); fl = flow("fr", v, 2800, 14, .22); U, V_ = at("u850", h), at("v850", h); wash(im, np.array((255, 252, 244), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .55); v.shoot(im, 1.0 + .12 * glide(t, s["start"], s["end"]), -2, 53)
    title(im, t, s["start"], "Boxing Day, a mile above our heads", "The cold comes back"); x, y, _ = v.fwd(-.1, 51.5); x, y = float(x), float(y); q = float(at("t850", h)[114, 340]); a = fade(t, cue("flip1", "london") - .3); note(im, (x, y), (x + 170, y - 40), f"{q:.0f}°".replace("-", "−"), a, IVORY, 130); text(im, (x + 188, y + 72), "a mile above London", "semi", 32, IVORY, a, shadow=.95); key(im, T8, 1420, 1000, 420, [(-10, "−10°"), (-5, "−5°"), (0, "0°"), (5, "5°"), (10, "10°")], "Temperature a mile up", fade(t, s["start"] + 1)); frame_text(im, when=clock(h))

EN = np.array([[np.nan if q is None else q for q in m] for m in PT["ens"]["t"]], float); EN = np.stack([np.convolve(np.pad(m, 1, "edge"), (.25, .5, .25), "valid") for m in EN])
def s_plume(im, t, f):
    s = SC["plume"]; bg(im); n = EN.shape[1]; u = np.linspace(0, n - 1, (n - 1) * 3 + 1); 
    if "en" not in D: from scipy.interpolate import PchipInterpolator as I; D["en"] = np.stack([I(np.arange(n), np.nan_to_num(m, nan=np.nanmean(m)))(u) for m in EN])
    M = D["en"]; X = lambda i: 150 + i / (n - 1) * 1640; Y = lambda q: 890 - (q + 7) / 23 * 660; g = fade(t, s["start"] + .4)
    for q in (-5, 0, 5, 10, 15): line(im, [(150, Y(q)), (1790, Y(q))], (140, 150, 210), 1, .28 * g); text(im, (130, Y(q) - 17), f"{q}°".replace("-", "−"), "sans", 27, MUTED, g, "r")
    for d in range(14): text(im, (X(d * 8 + 4), 908), ("24", "25 Dec", "26", "27", "28", "29", "30", "31", "1 Jan", "2", "3", "4", "5", "6")[d], "semi" if d in (1, 8) else "sans", 28 if d in (1, 8) else 26, IVORY if d in (1, 8) else MUTED, g, "m")
    lim = float(np.interp(t, [b0("plume1") + .8, b1("plume1") - .6, cue("plume2", "apart") - .8, cue("plume2", "apart") + 2.2], [0, 7.4 * 8, 7.9 * 8, n - 1])); k = int(lim * 3); B = np.zeros((H, W, 3), np.float32)
    if k > 2:
        xs = X(u[:k]); med = np.median(M, 0); bins = {}; L = np.zeros((H, W, 3), np.uint8)
        for m in M:
            p = np.round(np.stack([xs, Y(m[:k])], 1) * 16).astype(np.int32); q = np.clip(np.round(m[:k]), -8, 16).astype(int)
            for j in np.arange(0, k - 1, 3): bins.setdefault(q[j], []).append(p[j:j + 4])
        for q, ls in bins.items(): O = np.zeros((H, W), np.uint8); cv2.polylines(O, ls, False, 255, 2, cv2.LINE_AA, 4); B = np.maximum(B, (O.astype(np.float32) / 255)[..., None] * tc(q))
        gl = cv2.resize(cv2.GaussianBlur(cv2.resize(B, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6), (W, H)); im += (255 - im) * np.clip(B / 255 * .85 + gl / 255 * .4, 0, 1); line(im, np.stack([xs, Y(med[:k])], 1), IVORY, 4, .9, 10); dot(im, (xs[-1], Y(med[k - 1])), 9, IVORY, INKA[0] * (k < len(u) - 3), glow=12)
    title(im, t, s["start"], "London, 51 forecasts for the next two weeks", "Then they fly apart"); a = fade(t, cue("plume1", "confident|together", frac=.8) - .4, b0("plume2") + .6); text(im, (X(20), Y(15.6)), "Close together: fairly sure", "italic", 46, GOLD, a, "m", shadow=.9); a = fade(t, cue("plume2", "north") - .3); note(im, (X(82), Y(10.5)), (X(82) + 110, Y(14.2)), "Storm to our north", a, (255, 190, 120), 46, "mild, very windy"); a = fade(t, cue("plume2", "south") - .3); note(im, (X(82), Y(-1.5)), (X(82) + 110, Y(-4.6)), "Storm to our south", a, (140, 200, 255), 46, "we stay cold")
    frame_text(im, "ECMWF ensemble via Open-Meteo, 24 Dec 2026. White: the middle forecast")

def s_close(im, t, f):
    s = SC["close"]; v = view("globe", -12, 38, 7.0, "ortho", cy=.80, demname="world", coast="ne_50m_land"); im[:] = v.base; h = 24 + (t - s["start"]) * .5; jetlayer(im, v, h, f, flow("globe2", v, 2800, 15, .08), JEXT, 1.0, "ju", "jv"); v.shoot(im, 1.14 - .14 * run(t, s["start"], s["end"])); q = 1 - fade(t, cue("end1", "happy") - .5, d=.6)
    text(im, (W / 2, 300), "How warm is it where you are?", "serif", 118, IVORY, fade(t, s["start"] + .8) * q, "m", shadow=.85); text(im, (W / 2, 438), "Your town, and your temperature", "italic", 64, GOLD, fade(t, cue("end1", "town") - .3) * q, "m", shadow=.85); a = fade(t, cue("end1", "happy") - .1, d=.9); text(im, (W / 2, 250), "Under the Jet", "serif", 176, IVORY, a, "m", shadow=.85); text(im, (W / 2, 450), "Happy Christmas", "italic", 78, GOLD, a, "m", shadow=.85)
    text(im, (W / 2, 1006), "ECMWF open data (CC BY 4.0). Contains modified EUMETSAT Meteosat data 2026. Terrain: Mapzen/AWS. Outlines: Natural Earth.", "sans", 22, MUTED, a, "m")
    if a < .5: frame_text(im, a=1 - 2 * a)

# ── the flying camera ───────────────────────────────────────────────────────────────────────────────
FN = dict(sat=s_sat, obs=s_obs, jet=s_jet, pressure=s_pressure, swarm=s_swarm, wbpt=s_wbpt, night=s_night, odds=s_odds, ridge=s_ridge, rain=s_rain, alps=s_alps, front=s_front, plume=s_plume, close=s_close)
GEO = dict(sat="sat", obs="obs", jet="jet", pressure="press", swarm="sw", wbpt="wb", night="uk0.3", rain="uk0.5", front="fr", close="globe"); XF = 1.5
def fly(im, A, B, ga, gb, u):
    """A becomes B: both follow one camera path, matched on two places, so the land stays put. The wider map always fills
    the screen; the closer one blooms out of it (or sinks back in) with a wide soft edge, so no frame is ever seen."""
    if ga and gb:
        def pt(g, lo, la): x, y, _ = View.fwd(g[0], lo, la); M = g[1]; return complex(M[0, 0] * x + M[0, 2], M[1, 1] * y + M[1, 2])
        al = _V.get("al"); q = ((11., 47.), (15., 48.)) if al is not None and al in (ga[0], gb[0]) else ((-4., 53.), (2., 50.)); a1, a2 = (pt(ga, *k) for k in q); c1, c2 = (pt(gb, *k) for k in q); s = (c2 - c1) / (a2 - a1)
        if abs(s) < 1: return fly(im, B, A, gb, ga, 1 - u)
        e = float(ease(u)); d = c1 - s * a1; su = s ** e; du = d * ((su - 1) / (s - 1) if abs(s - 1) > 1e-3 else e); r = su / s; db = du - r * d
        w = lambda I, m, n: cv2.warpAffine(I, np.float32([[m.real, -m.imag, n.real], [m.imag, m.real, n.imag]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        X, Y = np.meshgrid(np.arange(0, W, 8, dtype=np.float32), np.arange(0, H, 8, dtype=np.float32)); p = (X + 1j * Y - db) / r; g = float(ease((u - .55) / .45)); sm = lambda v, n, m: ease(np.clip((np.minimum(v, n - v) + g * m) / m, 0, 1))
        soft = cv2.GaussianBlur((sm(p.real, W, 620.) * sm(p.imag, H, 400.)).astype(np.float32), (0, 0), 3); k = float(ease((u - .15) / .75)); al = np.clip(cv2.resize(soft, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * k, 0, 1); im[:] = w(A, su, du) * (1 - al) + w(B, r, db) * al
    else:
        e = float(ease(u)); z = lambda I, s: cv2.warpAffine(I, np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101); im[:] = z(A, 1 + .22 * e) * (1 - e) + z(B, 1 + .10 * (1 - e)) * e
GRAIN = np.random.default_rng(1).normal(0, 1.1, (H + 64, W + 64, 1)).astype(np.float32)
def scene(s, t, f): im = np.zeros((H, W, 3), np.float32); v = FN[s["scene"]](im, t, f); k = s["scene"]; g = _V.get(GEO.get(k)) if k != "alps" else v; return im, (g, g.M.copy()) if g is not None else None
def probe(f):
    Flow.probe = True
    for k in sorted({*range(max(0, f - 300), f, 10), *(q for q in (int(np.ceil((s["start"] - XF / 2) * FPS)) for s in T["scenes"]) if f - 300 <= q < f and q > 0)}): frame(k)
    Flow.probe = False
def frame(f):
    t = f / FPS; S = T["scenes"]; i = max(k for k, s in enumerate(S) if s["start"] - XF / 2 <= t or k == 0); INKA[0] = 1.0
    if i + 1 < len(S): INKA[0] = float(1 - ease((t - (S[i + 1]["start"] - XF / 2 - .45)) / .45))
    if i and t < S[i]["start"] + XF / 2:                 # out of the Alps the scale changes five-fold: melt, do not fly
        u = float((t - S[i]["start"] + XF / 2) / XF); INKA[0] = 0; A, ga = scene(S[i - 1], t, f); INKA[0] = 0; B, gb = scene(S[i], t, f); im = np.zeros_like(A); fly(im, A, B, ga if S[i - 1]["scene"] != "alps" else None, gb, u)
    else: INKA[0] *= float(ease((t - S[i]["start"] - XF / 2) / .4)) if i else 1; im, _ = scene(S[i], t, f)
    if t > DUR - 1.6: im = im * float(ease((DUR - t) / 1.6))
    g = np.random.default_rng(f).integers(0, 64, 2); return np.clip(im + GRAIN[g[0]:g[0] + H, g[1]:g[1] + W], 0, 255).astype(np.uint8)

if __name__ == "__main__":
    a = sys.argv; out = a[2] if a[1] != "--part" else a[4]; os.makedirs(out, exist_ok=True)
    if a[1] in ("--stills", "--sheet"):
        import time
        for t in ([float(x) for x in a[3:]] if a[1] == "--stills" else [b["end"] - .4 for b in T["beats"]]): t0 = time.time(); cv2.imwrite(f"{out}/s{t:06.1f}.jpg", frame(int(t * FPS))[..., ::-1], [1, 92]); print(t, round(time.time() - t0, 1), flush=True)
    else:
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); lo, hi = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", "60", f"{out}/part_{i:03d}.mp4"], stdin=subprocess.PIPE)
        probe(lo)
        for f in range(lo, hi):
            p.stdin.write(frame(f).tobytes())
            if (f - lo) % 60 == 0: print(f - lo, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
