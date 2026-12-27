"""The river in the sky, California, New Year 2026-27. Every frame depends only on its own time.
python film.py --stills OUT t t ... | --part i n OUT   (UTJ_H=1080 for the film, 720 to look)"""
import glob, json, os, subprocess, sys, time
from functools import lru_cache
import cv2, numpy as np, contourpy
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, ROOT)
from utj.gl import *; from utj.wind import Air, ramp; from utj.type import *
DATA = os.environ.get("UTJ_DATA", f"{ROOT}/cache/ar"); X_ = f"{DATA}/x"
H = int(os.environ.get("UTJ_H", 1080)); W = H * 16 // 9; FPS = 60; TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
G = GL(W, H, float(os.environ.get("UTJ_SS", 1.0))); Q = H / 1440; G.texture("day", cv2.imread(f"{X_}/world.jpg")[..., ::-1], wrap=True)
def cue(b, w, n=0): return [x[0] for x in BT[b]["words"] if x[2].lower().strip(".,?!") in w.split("|")][n]
def b0(b): return BT[b]["start"]
def b1(b): return BT[b]["end"]
def mix(a, b, u): return a + (b - a) * u
def lin(c): return (np.array(c, float) / 255) ** 2.2
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]
GOLD, AQUA, CORAL, SNOW = (255, 206, 92), (120, 232, 232), (255, 128, 104), (236, 244, 255)
def path(keys, sm=.9):
    """lon, lat, height seen in km, lens. The narrow lens keeps the map flat; only the opening is a globe"""
    ks = [k[0] for k in keys]; T = np.arange(ks[0] - 4, ks[-1] + 4, 1 / 60); A = np.array([k[1:] for k in keys], float); A[:, 2] = np.log(A[:, 2]); V = np.stack([gaussian_filter1d(np.interp(T, ks, A[:, i]), sm * 60, mode="nearest") for i in range(A.shape[1])], 1)
    def f(t): v = [np.interp(t, T, V[:, i]) for i in range(V.shape[1])]; fov = v[3]; return Cam(v[0], v[1], np.exp(v[2]) / 2 / np.tan(np.radians(fov / 2)), 0, 0, fov=fov, shift=(v[4], v[5]) if len(v) > 4 else (0, 0))
    return f
# ── words on the picture ──
_text = text
def text(im, x, y, txt, k="s", s=48, col=IVORY, a=1.0, an="l", track=0, dy=0.0, shadow=1.45): _text(im, x, y, txt, k, s, col, a, an, track, dy, shadow)
def rise(im, t, t0, t1, x, y, txt, k="d", s=120, col=IVORY, an="l", by=24): text(im, x, y, txt, k, s, col, fade(t, t0, t1, .5, .3), an, 0, by * (1 - float(out((t - t0) / .8))))
def credit(im, txt, a=1.0): text(im, 72, 1362, txt, "s", 30, IVORY, .86 * a)
def head(im, t, a, z, big, small=None, x=72):
    rise(im, t, a, z, x, 62, big, "d", 112)
    if small: rise(im, t, a + .15, z, x + 4, 206, small, "s", 48, IVORY, by=12)
def veil(im, a, y0=0, y1=330):
    """a soft shade under a heading, so it reads over a bright map"""
    if a < .01: return
    h = int(y1 * Q); g = (1 - np.linspace(0, 1, h) ** 1.6)[:, None, None] * .50 * a; im[:h] = (im[:h] * (1 - g) + np.array((4, 16, 34)) * g).astype(np.uint8)
def P_(c, lo, la, h=0.0): (x, y), ok = c.project(xyz(lo, la, h), 2560, 1440); return x, y, bool(ok)
def pin(im, c, lo, la, name, a=1.0, side="r", s=54, col=IVORY, big=None, r=11, k="b"):
    if a < .01: return
    x, y, ok = P_(c, lo, la)
    if not ok or not -50 < x < 2610 or not -50 < y < 1490: return
    ring(im, x, y, r, col, a); X = x + (30 if side == "r" else -30); an = "l" if side == "r" else "r"
    if big: text(im, X, y - 150, big, "d", 130, col, a, an); text(im, X + (4 if side == "r" else -4), y + 6, name, k, s, IVORY, a, an)
    else: text(im, X, y - s * .66, name, k, s, col, a, an)
def ring(im, x, y, r, col, a):
    L = np.zeros(im.shape[:2], np.uint8); p = (int(x * Q * 16), int(y * Q * 16)); cv2.circle(L, p, int((r + 6) * Q * 16), 255, -1, cv2.LINE_AA, 4); blend(im, L, (8, 24, 44), a * .8); L[:] = 0; cv2.circle(L, p, int(r * Q * 16), 255, -1, cv2.LINE_AA, 4); blend(im, L, col, a)
def blend(im, m, col, a=1.0):
    y = np.where(m.any(1))[0]
    if not len(y): return
    x = np.where(m.any(0))[0]; s = np.s_[y[0]:y[-1] + 1, x[0]:x[-1] + 1]; w = (m[s].astype(np.float32) * (a / 255))[..., None]; im[s] = (im[s] * (1 - w) + np.array(col, np.float32) * w + .5).astype(np.uint8)
# ── data ──
@lru_cache(None)
def npz(n): z = np.load(f"{DATA}/{n}.npz", allow_pickle=True); return {k: z[k] for k in z.files}
RUN0 = np.datetime64("2026-12-27T06"); D3 = npz("main")["steps"].astype(float)
def at3(n, h):
    a = main_(n); i = int(np.clip(np.searchsorted(D3, h, "right") - 1, 0, len(D3) - 2)); u = float(np.clip((h - D3[i]) / 3, 0, 1)); return a[i] * (1 - u) + a[i + 1] * u
@lru_cache(None)
def main_(n): return npz("main")[n].astype(np.float32)
@lru_cache(None)
def ivt_(): return np.hypot(main_("iu"), main_("iv"))
def hr(iso): return float((np.datetime64(iso) - RUN0) / np.timedelta64(1, "m")) / 60
def pst(h): d = RUN0 + np.timedelta64(int(round(h * 60)) - 480, "m"); return d
DAYS = "Mon Tue Wed Thu Fri Sat Sun".split()
def clock(h, every=1):
    d = pst(np.floor(h / every + 1e-6) * every); s = str(d); w = DAYS[(d.astype("datetime64[D]").astype(int) + 3) % 7]; q = int(s[11:13]); return f"{w} {'Dec' if s[5:7] == '12' else 'Jan'} {int(s[8:10])}", f"{(q - 1) % 12 + 1} {'pm' if q > 11 else 'am'}"
# ── screen <-> map ──
def sky(c, w, h):
    j, i = np.mgrid[0:h, 0:w]; x = ((i + .5) / w * 2 - 1) * W / H - c.shift[0]; y = 1 - (j + .5) / h * 2 - c.shift[1]; d = c.f + c.t * (x[..., None] * c.r + y[..., None] * c.u); d /= np.linalg.norm(d, axis=-1, keepdims=True); b = d @ c.eye; q = b * b - (c.eye @ c.eye - 1); hit = (q > 0) & (b < 0); P = c.eye + d * (-b - np.sqrt(np.maximum(q, 0)))[..., None]; return np.degrees(np.arctan2(P[..., 1], P[..., 0])), np.degrees(np.arcsin(np.clip(P[..., 2], -1, 1))), np.where(hit, np.clip(-(P * d).sum(-1) * 5, 0, 1), 0).astype(np.float32)
def samp(a, lo, la, lo0, la0, d, wrap=False):
    if wrap: a = np.concatenate([a, a[:, :2]], 1); lo = (lo - lo0) % 360 + lo0
    return cv2.remap(a.astype(np.float32), ((lo - lo0) / d).astype(np.float32), ((la0 - la) / d).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
# ── maps ──
BB = dict(pacx=(-179.9, 0, -90, 70), west=(-136, 26, -104, 52), goes=(-178, 12, -106, 60)); SUN = xyz(-140, 40)
def globe(c, tex="pacx", gain=1.0, haze=.55, **k):
    if G.satname != tex: G.satellite(tex, cv2.imread(f"{X_}/{tex}.jpg")[..., ::-1])
    G.earth(c, bb=BB[tex], relief=0, sunk=0, haze=haze, world=gain, night=0, steps=2, gain=gain, sun=SUN, **k)
GLOW = [(0, (0, 0, 0)), (.10, (0, 26, 34)), (.30, (10, 110, 130)), (.52, (60, 214, 214)), (.75, (190, 250, 226)), (1, (255, 226, 150))]
def river(c, f, a=1.0, lo_=190, hi_=900, gain=1.0):
    """moisture on the move, as light"""
    w, h = 960, 540; lo, la, v = sky(c, w, h); q = np.clip((samp(f, lo, la, -180, 90, .5, True) - lo_) / (hi_ - lo_), 0, 1) * v; x = np.linspace(0, 1, 512); L = np.stack([np.interp(x, [s[0] for s in GLOW], [(s[1][i] / 255) ** 2.2 for s in GLOW]) for i in range(3)], -1).astype(np.float32); G.image(L[(q * 511).astype(int)] * a * gain * v[..., None])
THREAD = ramp([(30, 150, 170), (130, 245, 240), (235, 255, 240), (255, 226, 150)])
@lru_cache(6)
def threads(h0, per, secs, n, box, reach=900., life=170, trail=40, seed=3): u, v = main_("iu") / 13, main_("iv") / 13; return Air(u, v, 90 - np.arange(361) * .5, -180 + np.arange(720) * .5, D3, lambda k: h0 + max(k, -60) / 60 * per, int(secs * 60) + 60, n=n, life=life, trail=trail, reach=reach, box=box, seed=seed, height=4)
@lru_cache(None)
def geo(k):
    L = [np.asarray(x, float) for x in npz("x/geo")[k]]; L = [p for p in L if k not in ("c10", "c50") or np.ptp(p, 0).max() > (.22 if k == "c10" else .8)]; return np.concatenate([xyz(p[:, 0], p[:, 1]) for p in L]), np.cumsum([0] + [len(p) for p in L])
def draw(im, c, k, col, w, a=1.0, halo=.0):
    """crisp map lines, drawn after the light so they are always clear"""
    if a < .01: return
    X, B = geo(k); xy, ok = c.project(X, W, H); ok &= (np.abs(xy[:, 0] - W / 2) < W) & (np.abs(xy[:, 1] - H / 2) < H * 1.2); stroke(im, [(xy[i:j], ok[i:j]) for i, j in zip(B[:-1], B[1:]) if ok[i:j].any()], col, w, a, halo)
def stroke(im, S, col, w, a=1.0, halo=0.0):
    m = np.zeros((H, W), np.uint8); R = []
    for p, ok in S:
        e = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        for i, j in zip(e[::2], e[1::2]):
            if j - i > 1:
                q = p[i:j]; d = np.r_[True, np.abs(np.diff(q, axis=0)).sum(1) > .01]; R.append(np.round(q[d] * 16).astype(np.int32))
    if halo: cv2.polylines(m, R, False, 255, max(1, int(round((w + 4) * Q))), cv2.LINE_AA, 4); blend(im, cv2.GaussianBlur(m, (0, 0), 2.5 * Q + .3), (6, 22, 42), halo * a); m[:] = 0
    cv2.polylines(m, R, False, 255, max(1, int(round(w * Q))), cv2.LINE_AA, 4); blend(im, m, col, a)
def borders(im, c, a=1.0):
    w = float(ease((c.dist * c.t * 2 - 4700) / 900))                 # the plainer far coast takes over gently as the view widens
    if w < 1: b = a * (1 - w); draw(im, c, "st", IVORY, 2.4, .62 * b, .4); draw(im, c, "bd", IVORY, 2.4, .62 * b, .4); draw(im, c, "c10", (255, 252, 240), 2.8, .95 * b, .35)
    if w > 0: b = a * w; draw(im, c, "st", IVORY, 1.8, .45 * b, .3); draw(im, c, "c50", (255, 252, 240), 2.8, .9 * b, .4)
# ── rain colours: one scale for every rain map in the film ──
RN = [0, .5, 1, 2, 3, 4, 6, 8, 12, 16]; RC = np.array([(92, 128, 150), (96, 158, 196), (74, 176, 232), (52, 206, 214), (120, 226, 160), (252, 226, 104), (255, 164, 60), (240, 84, 66), (214, 48, 132), (250, 190, 240)], np.float32)
def rcol(v): return np.stack([np.interp(v, RN, RC[:, i]) for i in range(3)], -1)
def scale(im, x, y, w, a, unit="inches of rain", mm=True):
    if a < .01: return
    u = np.linspace(0, 1, int(w * Q)); T = [0, 1, 2, 4, 8, 12]; b = rcol(np.interp(u, np.linspace(0, 1, 6), T)); h = int(30 * Q); X, Y = int(x * Q), int(y * Q); im[Y:Y + h, X:X + len(u)] = (im[Y:Y + h, X:X + len(u)] * (1 - a) + b[None] * a).astype(np.uint8)
    for i, v in enumerate(T): text(im, x + w * i / 5, y + 40, f"{v}+" if v == 12 else str(v), "b", 46, IVORY, a, "m")
    text(im, x - 34, y - 12, unit, "s", 46, IVORY, a, "r")
CA = npz("x/ca"); CB = tuple(CA["box"])
@lru_cache(64)
def state(key, w, kind="rain"):
    """California cut out, coloured by a field on the quarter-degree grid (128W, 50N first)"""
    f, st, la0, lo0 = FIELD[key](); h = int(w * CA["mask"].shape[0] / CA["mask"].shape[1]); X, Y = np.meshgrid(np.linspace(CB[0], CB[2], w), np.linspace(CB[3], CB[1], h)); f = np.maximum(samp(cv2.GaussianBlur(np.nan_to_num(f).astype(np.float32), (0, 0), .45), X, Y, lo0, la0, st), 0); C = rcol(f) if kind == "rain" else kind(f); s = cv2.resize(CA["rel"], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 110; m = cv2.resize(CA["mask"], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; C = np.clip(C * (.50 + .52 * s), 0, 255)
    e = np.clip(cv2.GaussianBlur(m, (0, 0), max(1.3 * Q, .7)) * (1 - cv2.GaussianBlur(m, (0, 0), max(1.3 * Q, .7))) * 4, 0, 1)[..., None] * .8; C = C * (1 - e) + np.array((255, 252, 240)) * e; p = int(40 * Q); big = cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT); return C.astype(np.float32), np.clip(m + e[..., 0] * .5, 0, 1), cv2.GaussianBlur(big, (0, 0), 16 * Q), p
def put(im, key, x, y, w, a=1.0, kind="rain", dy=0.0):
    """x, y: top left, w: width, in 1440-high units"""
    if a < .01: return
    C, m, sh, p = state(key, int(round(w * Q)), kind); h_, w_ = m.shape; X, Y = int(round(x * Q)), int(round((y + dy) * Q))
    for A, col, k, o in ((sh, (2, 12, 28), .75, p), (m, C, 1, 0)):
        hh, ww = A.shape; x0, y0 = X - o, Y - o + (int(10 * Q) if o else 0); a0, a1, b0_, b1_ = max(0, -y0), min(hh, H - y0), max(0, -x0), min(ww, W - x0)
        if a1 <= a0 or b1_ <= b0_: continue
        s = np.s_[y0 + a0:y0 + a1, x0 + b0_:x0 + b1_]; q = np.s_[a0:a1, b0_:b1_]; g = (A[q] * k * a)[..., None]; im[s] = (im[s] * (1 - g) + (np.array(col, np.float32) if o else col[q]) * g).astype(np.uint8)
def on(x, y, w, lo, la): return x + (lo - CB[0]) / (CB[2] - CB[0]) * w, y + (CB[3] - la) / (CB[3] - CB[1]) * w * CA["mask"].shape[0] / CA["mask"].shape[1]
def page(t, k):
    """the open Pacific, quiet, with the same moving air: the ground the charts lie on"""
    u = t - S_(k); c = path([(-1, -152, 33, 2700, 12, 0, 0), (60, -146, 35, 2700, 12, 0, 0)], 1)(u); globe(c, gain=.62, haze=.3); river(c, at3x(60 + u * .15), .20, lo_=150); threads(60, .15, Z_(k) - S_(k) + 1, 2600, (-172, -128, 20, 48), 330., 200, 60).draw(G, c, max(u, 0) * 60, THREAD, gain=.13, width=.0026, floor=8, full=48); return G.end(bloom=.3, th=.8, vig=.25)
IN = 25.4; FIELD = {}
def fld(k, f, st=.25, la=50, lo=-128): FIELD[k] = lambda: (f(), st, la, lo)
fld("ecm", lambda: npz("past")["tp"][-1, 0] / IN); fld("gfs", lambda: npz("gfspast")["tp"][-1] / IN); fld("ukmo", lambda: npz("ukmo")["tp"].squeeze() / IN); fld("gem", lambda: npz("gem")["tp"].squeeze() / IN)
def official(): k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16; return cv2.filter2D(npz("wpc")["tp"] / IN, -1, k)[::2, ::2]
fld("wpc", official)
for i in range(51): fld(f"m{i}", lambda i=i: npz("past")["tp"][-1, i] / IN)
for i in range(12): fld(f"p{i}", lambda i=i: (npz("past")["tp"][i] / IN >= 4).mean(0) * 100)
for k in ("y1997", "y2023", "y2024", "dec2026"): FIELD[k] = lambda k=k: (npz("hist")[k][::-1] / IN if npz("hist")["lat"][0] < npz("hist")["lat"][-1] else npz("hist")[k] / IN, .25, 49.875, -129.875)
def val(k, lo, la): f, st, a, o = FIELD[k](); return float(f[int(round((a - la) / st)), int(round((lo - o) / st))])
SF, LA, SB, EUR, BIG, DON = (-122.42, 37.77), (-118.25, 34.05), (-119.70, 34.42), (-124.16, 40.80), (-121.5, 36.1), (-120.33, 39.32)
# ═════════════ scenes ═════════════
EC = "Forecast: ECMWF, run of 06 UTC, December 27"
def hook(t):
    q, r = b0("hook2") - .2, b0("hook3") - .3; z = Z_("hook"); c = path([(-2, -146, 30, 13600, 34, .52, 0), (1.0, -144, 31, 12200, 34, .52, 0), (q + 2.6, -123, 37.0, 2300, 12, .10, .0), (r - .4, -122, 36.9, 2050, 12, .10, .0), (r + 3.6, -148, 34.0, 5600, 22, 0, -.02), (z + 1, -149, 34.0, 5300, 22, 0, -.02)], .75)(t); h = 66 + t * .5; globe(c, haze=.6); river(c, at3x(h), gain=1.0); threads(66, .5, z + 1, 9000, (-180, -100, 12, 55), 760.).draw(G, c, t * 60, THREAD, gain=.42, width=.0021, floor=16, full=62); im = G.end(bloom=.5, th=.7, vig=.25)
    borders(im, c, fade(t, .2, 99, .8))
    e = 1 - float(ease((t - q + .1) / .35)); text(im, 90, 440, "A river", "d", 260, IVORY, e); text(im, 90, 730, "in the sky", "d", 260, IVORY, e)
    w = r - .35; a1, a2, a3 = cue("hook2", "quarter") - .3, cue("hook2", "feet") - .2, cue("hook2", "flash") - .5
    for a, big, small, y in ((a1, "¼ of a year's rain", "Los Angeles, in under four days", 150), (a2, "Feet of snow", "the Sierra Nevada", 520), (a3, "Flash floods", "a real risk, midweek", 890)): rise(im, t, a, w, 90, y, big, "d", 146, (GOLD, SNOW, AQUA)[(a1, a2, a3).index(a)]); rise(im, t, a + .15, w, 98, y + 184, small, "s", 56, IVORY, by=12)
    pin(im, c, *LA, "Los Angeles", fade(t, a1, w), "r", 58, GOLD); pin(im, c, -119.6, 38.2, "Sierra Nevada", fade(t, a2, w), "r", 58, SNOW)
    m = cue("hook3", "miles") - .7; rise(im, t, m, 999, 90, 90, "3,000+ miles long", "d", 170, IVORY); m = cue("hook3", "twenty|20") - .5; rise(im, t, m, 999, 90, 980, "20 Mississippis", "d", 200, GOLD); rise(im, t, m + .2, 999, 98, 1215, "of water, carried through the air. Our estimate", "s", 54, IVORY, by=12); credit(im, EC); return im
def at3x(h): f = ivt_(); i = int(np.clip(np.searchsorted(D3, h, "right") - 1, 0, len(D3) - 2)); u = float(np.clip((h - D3[i]) / 3, 0, 1)); return f[i] * (1 - u) + f[i + 1] * u
@lru_cache(None)
def frames(): f = sorted(glob.glob(f"{DATA}/goes/g_*.webp")); return f, [np.datetime64(f"2026-{os.path.basename(x)[2:4]}-{os.path.basename(x)[4:6]}T{os.path.basename(x)[6:8]}:{os.path.basename(x)[8:10]}") for x in f]
@lru_cache(None)
def lift(): m = np.array([np.percentile(cv2.imread(x, 0)[::12, ::12], 60) for x in frames()[0]]); return gaussian_filter1d(np.interp(m, [18, 90], [2.7, 1.5]), 8, mode="nearest")
def sat(t):
    a, z = S_("sat"), Z_("sat"); f, T = frames(); i = int(np.clip(30 + (t - a) / (z - a) * 92, 0, len(f) - 1)); c = path([(a - 1, -140.5, 43.6, 3800, 14, 0, 0), (z + 1, -141, 42.6, 3650, 14, 0, 0)], 1)(t); n = f"goes{i}"
    if G.satname != n: G.satellite(n, cv2.imread(f[i])[..., ::-1])
    G.earth(c, bb=BB["goes"], relief=0, sunk=0, haze=.35, world=.5, night=.6, steps=2, gain=float(lift()[i]), sun=SUN); im = G.end(bloom=.25, th=.9, vig=.2, sat=1.2); draw(im, c, "c10", IVORY, 2.6, .85, .4); draw(im, c, "st", IVORY, 2.0, .45, .3); veil(im, 1.25); w = cue("sat1", "behind") - .3; foot(im, 1.3)
    d = T[i] - np.timedelta64(480, "m"); s = str(d); q = int(s[11:13]); head(im, t, a + .2, 999, "The real Pacific", "One photograph every ten minutes"); text(im, 2488, 78, f"Dec {int(s[8:10])}, {(q - 1) % 12 + 1} {'pm' if q > 11 else 'am'}", "d", 96, IVORY, fade(t, a + .3), "r")
    h = float((T[i] - np.datetime64("2026-12-26T12:00")) / np.timedelta64(1, "h")); lo, la = np.interp(h, [0, 6, 12, 18], [-133, -132.5, -131.5, -131.5]), np.interp(h, [0, 6, 12, 18], [47.5, 49.5, 52, 53.5]); x, y, ok = P_(c, lo, la); g = fade(t, cue("sat1", "swirl") - .3, w, .5); L = np.zeros((H, W), np.uint8); cv2.circle(L, (int(x * Q * 16), int(y * Q * 16)), int(mix(260, 190, float(out((t - cue("sat1", "swirl") + .3) / .9))) * Q * 16), 255, max(2, int(6 * Q)), cv2.LINE_AA, 4); blend(im, L, GOLD, g)
    b = cue("sat1", "bomb") - .3; rise(im, t, b, w, 72, 1060, "“Bomb cyclone”", "d", 150, GOLD); rise(im, t, b + .15, w, 80, 1244, "955 mb on Saturday morning, off the coast", "s", 54, IVORY, by=12); rise(im, t, w + .3, 999, 72, 1110, "And more behind it", "d", 150, GOLD); credit(im, "Pictures: NOAA GOES-18. Pressure: ECMWF analysis"); return im
def foot(im, a):
    h = int(440 * Q); g = (np.linspace(0, 1, h) ** 1.2)[:, None, None] * .50 * a; im[-h:] = (im[-h:] * (1 - g) + np.array((4, 16, 34)) * g).astype(np.uint8)
def when(t):
    a, z = S_("when"), Z_("when"); k1, k2, k3, k4 = cue("when1", "tuesday") - .2, cue("when1", "evening") - .2, cue("when1", "slides") - .1, cue("when1", "heaviest"); K = [(a, 50), (k1, 55), (k1 + 1.6, 56), (k2 + .6, 62), (k3 + .5, 69), (k4, 116), (z, 124)]; X = np.arange(a - 2, z + 2, 1 / 30); hs = gaussian_filter1d(np.interp(X, *zip(*K)), 12); h = float(np.interp(t, X, hs)); c = path([(a - 1, -128, 38.6, 3000, 12, 0, 0), (k2, -125.5, 38.8, 2350, 12, 0, 0), (z + 1, -123.2, 36.6, 2000, 12, 0, 0)], 1.2)(t)
    globe(c); river(c, at3x(h), lo_=220, hi_=880); threads(50, 3.2, z - a + 1, 6500, (-150, -108, 24, 50), 420., 150, 44).draw(G, c, max(t - a, 0) * 60, THREAD, gain=.42, width=.0021, floor=18, full=62); im = G.end(bloom=.42, th=.75, vig=.2); borders(im, c); veil(im, fade(t, a, 1e3), 0, 520); d, q = clock(h, 1)
    text(im, 72, 56, d, "d", 150, IVORY, fade(t, a + .2)); text(im, 80, 250, q + " Pacific time", "s", 56, IVORY, fade(t, a + .2)); f = at3x(h); lit = lambda p: float(np.clip((f[int(round((90 - p[1]) * 2)), int(round((p[0] - .6 + 180) * 2))] - 220) / 160, 0, 1)); 
    for p, n in ((EUR, "Eureka"), (SF, "San Francisco"), (SB, "Santa Barbara"), (LA, "Los Angeles")): pin(im, c, *p, n, fade(t, a + .5), "l" if n[:5] == "Santa" else "r", 62, tuple(np.array(IVORY) * (1 - lit(p)) + np.array(GOLD) * lit(p)), r=13)
    rise(im, t, k4 - .4, 999, 72, 372, "Heaviest rain", "d", 124, GOLD); rise(im, t, cue("when1", "heaviest") - .15, 999, 72, 505, "in the south", "d", 124, GOLD); credit(im, "Moisture flow: ECMWF, run of 06 UTC, December 27"); return im
@lru_cache(8)
def iso(h):
    p = cv2.GaussianBlur(at3("msl", h), (0, 0), 1.3); g = contourpy.contour_generator(-180 + np.arange(p.shape[1]) * .5, 72 - np.arange(p.shape[0]) * .5, p); return [(v, [xyz(l[:, 0], l[:, 1]) for l in g.lines(v) if len(l) > 24]) for v in range(968, 1045, 8)]
def low(t):
    a, z = S_("low"), Z_("low"); h = 72.0; c = path([(a - 1, -146, 44.0, 5200, 18, 0, .0), (z + 1, -144, 43.0, 4900, 18, 0, .0)], 1)(t); globe(c, haze=.45); g = float(ease((t - cue("low1", "squeezed") + .4) / 1.2)); river(c, at3x(h), .30 + .70 * g, lo_=230); threads(72, .02, z - a + 1, 6500, (-180, -105, 14, 62), 620.).draw(G, c, max(t - a, 0) * 60, THREAD, gain=.16 + .34 * g, width=.0021, floor=14, full=58); im = G.end(bloom=.4, th=.75, vig=.2); borders(im, c); clean = im.copy(); e = fade(t, a + .2, 1e3, 1.0)
    for v, L in iso(h):
        S = [c.project(X, W, H) for X in L]; stroke(im, [(p, o & (np.abs(p[:, 0] - W / 2) < W)) for p, o in S], (255, 255, 255), 3.6, .9 * e, .35)
        if v in (992, 1008, 1024):
            p, o = max(S, key=lambda q: len(q[0])); q = p / Q; k = np.where(o & (q[:, 1] > 620) & (q[:, 1] < 1180) & (q[:, 0] > 260) & (q[:, 0] < 1500))[0]
            if len(k): x, y = q[k[np.argmin(np.abs(q[k, 0] - {976: 960, 992: 1010, 1008: 830, 1024: 420}[v]))]]; m = np.zeros((H, W), np.uint8); cv2.ellipse(m, (int(x * Q), int(y * Q)), (int(78 * Q), int(34 * Q)), 0, 0, 360, 255, -1, cv2.LINE_AA); blend(im, m, (12, 40, 78), .92 * e); text(im, x, y - 32, str(v), "b", 48, IVORY, e, "m", shadow=.3)
    n = int(420 * Q); gx = np.clip((1700 - np.arange(W) / Q) / 260, 0, 1)[None, :, None]; gy = np.clip((330 - np.arange(n) / Q) / 70, 0, 1)[:, None, None]; im[:n] = (im[:n] * (1 - gx * gy) + clean[:n] * gx * gy).astype(np.uint8); p = at3("msl", h); la, lo = 72 - np.arange(p.shape[0]) * .5, -180 + np.arange(p.shape[1]) * .5
    for tag, fn, box, col, w0 in (("L", np.argmin, (-160, -122, 42, 60), (170, 216, 255), cue("low1", "low") - .2), ("H", np.argmax, (-178, -140, 24, 42), GOLD, cue("low1", "high") - .4)):
        m = (la[:, None] > box[2]) & (la[:, None] < box[3]) & (lo[None] > box[0]) & (lo[None] < box[1]); i, j = np.unravel_index(fn(np.where(m, p, 9e3 if tag == "L" else 0)), p.shape); x, y, ok = P_(c, lo[j], la[i]); f = fade(t, w0, 1e3, .5); L = np.zeros((H, W), np.uint8); cv2.ellipse(L, (int(x * Q), int((y + 10) * Q)), (int(150 * Q), int(180 * Q)), 0, 0, 360, 255, -1, cv2.LINE_AA); blend(im, cv2.GaussianBlur(L, (0, 0), 34 * Q), (8, 34, 72), .85 * f); text(im, x, y - 180, tag, "d", 250, col, f, "m"); text(im, x, y + 92, f"{p[i, j]:.0f} mb", "b", 62, IVORY, f, "m")
    veil(im, 1); head(im, t, a + .2, 999, "What's aiming it", "Tuesday, December 29, 10 pm. Lines join equal pressure"); pin(im, c, *SF, "San Francisco", e, "r", 52); credit(im, "Pressure and moisture: ECMWF, run of 06 UTC, December 27"); return im
MODELS = [("ecm", "Europe"), ("gfs", "US"), ("ukmo", "UK"), ("gem", "Canada"), ("wpc", "US official")]
GABS = [(la_, lo_) for la_ in (34.25, 34.5) for lo_ in np.arange(-118.25, -117.49, .25)]
def peak(k): return max(val(k, lo_, la_) for la_, lo_ in GABS)
def rain(t):
    a, z = S_("rain"), Z_("rain"); im = page(t, "rain"); pitch, w0 = 488, 648; x0 = -4; s1, s2, s3 = b0("rain2") - .3, b0("rain3") - .3, b0("rain4") - .3; u = float(ease((t - s2 + .2) / 1.5)); L_ = "Rain forecast, Tuesday 4 am to Friday 4 pm, Pacific time"
    head(im, t, a + .15, 999, "How much rain?", L_); top, bot = 318, 1032
    for i, (k, n) in enumerate(MODELS):
        e = a + .5 + i * .28; f = fade(t, e, 1e3, .6); X0 = mix(x0, 40, u) + i * pitch; view(im, k, X0, top, w0, u, f, 26 * (1 - float(out((t - e) / .9))))
        for r_, l in enumerate(n.split()): lx = mix(X0 + w0 * .475, X0 + 40, u); ly = mix(top - 2 + 62 * r_, top + 62 * r_, u); text(im, lx, ly, l, "b", 60, IVORY, f)
        for p, u0, u1, fn in ((SF, s1, s2, lambda k: val(k, *SF)), (LA, s2, s3, lambda k: val(k, *LA)), ((-117.9, 34.33), s3, 999, peak)):
            g = fade(t, u0 + i * .12, u1, .35, .25)
            if g > .01: v = fn(k); X, Y = spot(X0, top, w0, u, *(p if u0 < s3 else spotof(k))); ring(im, X, Y, 15, IVORY, g); cx = X0 + pitch * .5 + 10; text(im, cx, bot, f"{v:.1f}″", "d", 164, tuple(np.minimum(rcol(v) * .72 + 80, 255)), g, "m"); text(im, cx, bot + 182, f"{v * 25.4:.0f} mm", "s", 46, IVORY, g, "m")
    for u0, u1, n in ((s1, s2, "San Francisco"), (s2, s3, "Los Angeles"), (s3, 999, "Mountains behind LA")): rise(im, t, u0, u1, 2488, 56, n, "d", 104, GOLD, "r")
    rise(im, t, s3 + .2, 999, 2488, 200, "wettest spot in each forecast", "s", 48, IVORY, "r", 10); scale(im, 1500, 1296, 900, fade(t, a + 1.2), "inches"); credit(im, CRED); return im
CRED = "Dec 27 runs: ECMWF 06 UTC, GFS 12 UTC, UK 00 UTC, Canada 12 UTC, NOAA WPC 12 UTC"
SOC = (-118.55, 34.35)
def zoomed(x, y, w, u):
    """where the full state map sits as the window closes in on Southern California: left, top, width"""
    W2 = mix(w, w * 2.45, u); px, py = on(0, 0, W2, *SOC); cx, cy = x + 244, y + 356; ax, ay = on(x, y, w, *SOC); return mix(ax, cx, u) - px, mix(ay, cy, u) - py, W2
def spot(x, y, w, u, lo, la): X, Y, W2 = zoomed(x, y, w, u); return on(X, Y, W2, lo, la)
def spotof(k): b = max(GABS, key=lambda p: val(k, p[1], p[0])); return b[1], b[0]
def view(im, key, x, y, w, u, a, dy=0.0):
    if a < .01: return
    C, m, sh, p = state(key, 1500); X, Y, W2 = zoomed(x, y + dy, w, u); q = W2 * Q / 1500; ox, oy = int(np.floor(max(0, (x - 40) * Q))), int(290 * Q); ex, ey = int(min(W, (x + 700) * Q)), int(1040 * Q); ww, hh = ex - ox, ey - oy; M_ = np.float32([[1 / q, 0, (ox - X * Q) / q], [0, 1 / q, (oy - Y * Q) / q]]); fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP; k = max(1 / q, 1); src, sm = (C, m) if k < 1.3 else soft(key, round(k, 1)); c_ = cv2.warpAffine(src, M_, (ww, hh), flags=fl); m_ = cv2.warpAffine(sm, M_, (ww, hh), flags=fl)
    if u > 0: gx, gy = np.arange(ox, ex) / Q, np.arange(oy, ey) / Q; r = lambda v, lo, hi: np.clip((v - lo) / 26, 0, 1) * np.clip((hi - v) / 26, 0, 1); win = r(gx, mix(x - 40, x + 14, min(u * 1.6, 1)), mix(x + 690, x + 478, min(u * 1.6, 1)))[None] * r(gy, mix(y - 60, y - 10, u), mix(y + 760, y + 712, u))[:, None]; m_ = m_ * win
    s = np.s_[oy:ey, ox:ex]; d = cv2.GaussianBlur(m_, (0, 0), 13 * Q)[..., None] * .6 * a * (1 - u); im[s] = (im[s] * (1 - d) + np.array((2, 12, 28)) * d).astype(np.uint8); g = (m_ * a)[..., None]; im[s] = (im[s] * (1 - g) + c_ * g).astype(np.uint8)
@lru_cache(40)
def soft(key, k): C, m, _, _ = state(key, 1500); return cv2.GaussianBlur(C, (0, 0), .42 * k), cv2.GaussianBlur(m, (0, 0), .42 * k)
def axes(im, x0, x1, y0, y1, ys, top, a, unit="″"):
    for v in ys: Y = y1 - (y1 - y0) * v / top; m = np.zeros((H, W), np.uint8); cv2.line(m, (int(x0 * Q), int(Y * Q)), (int(x1 * Q), int(Y * Q)), 255, max(1, int(2 * Q)), cv2.LINE_AA); blend(im, m, IVORY, .25 * a); text(im, x0 - 26, Y - 36, f"{v}{unit}", "b", 54, IVORY, a, "r")
def curve(im, P, col, w, a=1.0, upto=None, halo=.4):
    P = np.array(P, float)
    if upto is not None: k = P[:, 0] <= upto; P = np.concatenate([P[k], [[upto, np.interp(upto, P[:, 0], P[:, 1])]]]) if k.any() and upto < P[-1, 0] else P[k]
    if len(P) > 1: stroke(im, [(P * Q, np.ones(len(P), bool))], col, w, a, halo)
    return P[-1] if len(P) else None
def glow(im, P, col, w, a=1.0, upto=None):
    """a line with light round it"""
    if a < .01: return P[-1]
    P = np.array(P, float); P = np.concatenate([P[P[:, 0] <= upto], [[upto, np.interp(upto, P[:, 0], P[:, 1])]]]) if upto is not None and upto < P[-1, 0] else P; m = np.zeros((H // 2, W // 2), np.uint8); cv2.polylines(m, [np.round(P * Q * 8).astype(np.int32)], False, 255, max(1, int(w * Q)), cv2.LINE_AA, 4); m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 13 * Q), (W, H)); im[:] = np.clip(im + m[..., None] / 255.0 * np.array(col) * .9 * a, 0, 255).astype(np.uint8); return curve(im, P, tuple(np.array(col) * .55 + 255 * .45), w, a, None, 0)
def area(im, P, col, a): m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(P) * Q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); blend(im, m, col, a)
RT = lambda r: (np.datetime64(f"{r[:4]}-{r[4:6]}-{r[6:8]}T{r[8:10]}") - np.datetime64("2026-12-22T00")).astype("timedelta64[h]").astype(float)
def conv(t):
    a, m, z = S_("conv"), b0("conv3") - .3, Z_("conv"); im = page(t, "conv")
    if t < m:
        e = 1 - float(ease((t - m + .3) / .3)); X0, X1, Y0, Y1, top = 260, 2200, 330, 1190, 7.99; x = lambda r: X0 + 40 + (X1 - X0 - 40) * RT(r) / RT(str(npz("gfspast")["runs"][-1])); y = lambda v: Y1 - (Y1 - Y0) * v / top; i, j = int(round((50 - LA[1]) / .25)), int(round((LA[0] + 128) / .25)); text(im, 72, 62, "Los Angeles: how the forecast changed", "d", 112, IVORY, fade(t, a + .2) * e); text(im, 76, 206, "Rain forecast for Tuesday to Friday", "s", 48, IVORY, fade(t, a + .3) * e); axes(im, X0, X1 + 40, Y0, Y1, (0, 2, 4, 6), top, fade(t, a + .3) * e)
        for d, n in ((22, "Mon"), (23, "Tue"), (24, "Wed"), (25, "Thu"), (26, "Fri")): text(im, x(f"202612{d}12"), 1212, n, "b", 54, IVORY, fade(t, a + .3) * e, "m")
        text(im, X1 + 6, 1212, "Now", "b", 60, GOLD, fade(t, a + .3) * e, "m"); text(im, (X0 + X1) / 2, 1288, "when the forecast was made, Pacific time", "s", 46, IVORY, .9 * e * fade(t, a + .4), "m")
        from scipy.interpolate import PchipInterpolator as Pc; zp = npz("past"); xr = np.array([x(str(r)) for r in zp["runs"]]); V = zp["tp"][:, :, i, j] / IN; xs = np.linspace(xr[0], xr[-1], 240); g = cue("conv1", "wind") - .2; U = mix(xr[0], xr[-1], float(ease((t - g) / 3.0))); f = fade(t, g, 1e3, .5) * e; k = xs <= max(U, xr[0] + 4); qn = lambda q: Pc(xr, np.percentile(V, q, axis=1))(xs)
        dn = 1 - .45 * fade(t, cue("conv2", "american") - .4)
        if f > .01:
            for q in (0, 3, 8, 15, 23, 32, 41): area(im, list(zip(xs[k], y(qn(100 - q)[k]))) + list(zip(xs[k][::-1], y(qn(q)[k])[::-1])), (70, 214, 232), .17 * f * dn)
            glow(im, list(zip(xs[k], y(qn(50)[k]))), AQUA, 11, f * dn); d = fade(t, cue("conv2", "dry") - .3) * e; glow(im, list(zip(xs[k], y(qn(0)[k]))), GOLD, 9, d); text(im, xr[-1] - 20, y(V[-1].min()) + 34, "driest of the 51", "b", 56, GOLD, d, "r"); text(im, xs[14], y(5.72), "European model, 51 forecasts", "b", 60, AQUA, fade(t, cue("conv1", "european") - .3) * e); o = fade(t, cue("conv1", "middle") - .2) * e; ring(im, xr[-1], y(np.median(V[-1])), 13, AQUA, o); text(im, X1 + 62, y(np.median(V[-1])) + 10, f"{np.median(V[-1]):.1f}″", "d", 100, AQUA, o)
        w0 = cue("conv2", "american") - .2
        if t > w0:
            zf = npz("gfspast"); G_ = [(x(str(r)), y(q[i, j] / IN)) for r, q in zip(zf["runs"], zf["tp"])]; u = mix(G_[0][0], G_[-1][0], float(np.clip((t - w0 - .3) / max(b1("conv2") - .9 - w0, 1), 0, 1))); p = glow(im, G_, CORAL, 10, e, u); ring(im, *p, 16, CORAL, e); text(im, xs[14], y(6.75), "American model", "b", 60, CORAL, fade(t, w0) * e); en = fade(t, b1("conv2") - .9) * e; text(im, X1 + 62, y(zf["tp"][-1][i, j] / IN) - 100, f"{zf['tp'][-1][i, j] / IN:.1f}″", "d", 100, CORAL, en)
        credit(im, "ECMWF ensemble and GFS, runs of Dec 21 to 27", e); return im
    head(im, t, m, 999, "Chance of 4 inches or more", "51 European forecasts"); w = 740
    for n, (k, lab) in enumerate((("p0", "Monday"), ("p6", "Thursday"), ("p11", "Now"))): x = 110 + n * 810; e = m + .25 + n * .5; f = fade(t, e, 1e3, .5); put(im, k, x, 310, w, f, chance); text(im, x + w * .485, 316, lab, "d", 104, IVORY, f)
    f = fade(t, m + .6); u = np.linspace(0, 1, int(760 * Q)); X, Y = int(1130 * Q), int(1260 * Q); im[Y:Y + int(30 * Q), X:X + len(u)] = (im[Y:Y + int(30 * Q), X:X + len(u)] * (1 - f) + chance(u * 100)[None] * f).astype(np.uint8)
    for v in (0, 50, 100): text(im, 1130 + 7.6 * v, 1298, f"{v}%", "b", 46, IVORY, f, "m")
    credit(im, "ECMWF ensemble, runs from Dec 21 to Dec 26, Pacific time", 1); return im
def chance(v): s = [(0, (86, 112, 134)), (15, (78, 140, 190)), (40, (66, 206, 214)), (65, (252, 226, 104)), (100, (255, 118, 60))]; return np.stack([np.interp(v, [q[0] for q in s], [q[1][i] for q in s]) for i in range(3)], -1)
STALL, MOVE = 21, 5
def unc(t, side=None):
    a, p, q, z = S_("unc"), b0("unc2") - .3, b0("unc3") - .3, Z_("unc")
    if t < p:
        im = page(t, "unc"); e = 1 - float(ease((t - p + .3) / .3)); w = 880; head(im, t, a + .2, p - .3, "1. Does it stall?", "Two of the 51 forecasts, made at the same moment")
        for x, k, n, c0 in ((240, STALL, "It parks", cue("unc1", "one") - .1), (1420, MOVE, "It moves on", cue("unc1", "other") - .2)):
            f = fade(t, a + .5, 1e3) * e; put(im, f"m{k}", x, 290, w, f); text(im, x + w * .485, 310, n, "d", 112, GOLD, fade(t, c0, 1e3) * e)
            for pl, nm in ((BIG, "Big Sur"), (LA, "Los Angeles")): X, Y = on(x, 290, w, *pl); v = val(f"m{k}", *pl); ring(im, X, Y, 14, IVORY, f); g = fade(t, c0 + .2, 1e3) * e; dx, dy = (40, -80) if nm == "Big Sur" else (96, 14); text(im, X - dx, Y + dy, f"{v:.0f}″", "d", 130, IVORY, g, "r"); text(im, X - dx, Y + dy + 142, nm, "b", 54, IVORY, g, "r")
        scale(im, 1090, 1318, 760, 0); credit(im, "ECMWF ensemble, run of 06 UTC, December 27. Tuesday 4 am to Friday 4 pm", e); return im
    if t < q if side is None else side == 0:
        im = page(t, "unc"); e = 1 - float(ease((t - q + .3) / .3)); head(im, t, p, q - .3, "2. When does it peak?", "Rain adding up in Los Angeles, 51 forecasts"); E_ = npz("ens"); i, j = int(round((50 - LA[1]) * 4)), int(round((LA[0] + 128) * 4)); T = E_["steps"][1:16]; V = E_["tp"][:, 1:16, i, j] / IN; V = V - V[:, :1]; X0, X1, Y0, Y1, top = 260, 1960, 330, 1190, 7; x = lambda h: X0 + (X1 - X0) * (h - 54) / 84; y = lambda v: Y1 - (Y1 - Y0) * v / top; axes(im, X0, X1, Y0, Y1, (0, 2, 4, 6), top, fade(t, p + .2) * e); from scipy.interpolate import PchipInterpolator as Pc; hh = np.linspace(54, 138, 240); C = [Pc(T, v)(hh) for v in V]; hl = np.array([np.interp(.5, c / c[-1], hh) for c in C]); o = np.argsort(hl); U = X0 + (X1 - X0) * float(ease((t - p - .2) / 2.4))
        for h, n in ((62, "Tue"), (86, "Wed"), (110, "Thu"), (130, "Fri")): text(im, x(h + 4 if n != "Fri" else h), 1222, n, "b", 58, IVORY, fade(t, p + .2) * e, "m")
        for h in (74, 98, 122): L = np.zeros((H, W), np.uint8); cv2.line(L, (int(x(h) * Q), int(Y0 * Q)), (int(x(h) * Q), int(Y1 * Q)), 255, 1, cv2.LINE_AA); blend(im, L, IVORY, .22 * e * fade(t, p + .2))
        for c in C: curve(im, np.stack([x(hh), y(c)], 1), (150, 206, 226), 3, .26 * e, U)
        for n0, w0, n, col, dx, dy, an in ((o[5], cue("unc2", "half") - .3, "half by", AQUA, -40, -210, "r"), (o[45], cue("unc2", "friday") - 1.0, "half by", CORAL, 0, 0, "l")):
            c = C[n0]; f = fade(t, w0) * e
            if f > .01: v = hl[n0]; q_ = c[-1] / 2; g = X0 + (X1 - X0) * float(ease((t - w0) / 1.3)); glow(im, np.stack([x(hh), y(c)], 1), col, 11, f, max(g, X0 + 2)); r = fade(t, w0 + .8) * e; ring(im, x(v), y(q_), 17, IVORY, r); dd, hr_ = clock(v); lx, ly = (x(v) + dx, y(q_) + dy) if an == "r" else (2010, y(c[-1]) - 40); text(im, lx, ly, "Half down by", "s", 54, IVORY, r, an); text(im, lx, ly + 60, f"{dd[:3]} {hr_}", "d", 110, col, r, an)
        credit(im, "ECMWF ensemble, run of 06 UTC, December 27", e); return im
    c = path([(q - 1, -121.6, 37.6, 1600, 10, .06, 0), (z + 1, -121.0, 37.3, 1400, 10, .06, 0)], 1)(t); globe(c, "west", gain=.55); im = G.end(bloom=.2, vig=.2); lo, la, v = sky(c, W // 2, H // 2); f = fade(t, q + .1, 1e3, .8); E_ = npz("ens"); tp, sf = (cv2.GaussianBlur((E_[k][:, 15] - E_[k][:, 1]).mean(0) / IN, (0, 0), .7) for k in ("tp", "sf")); S2 = lambda F: samp(F, lo, la, -128, 50, .25); st = lambda x_, a_, b_: (lambda q_: q_ * q_ * (3 - 2 * q_))(np.clip((x_ - a_) / (b_ - a_), 0, 1)); T_, F_ = S2(tp), S2(sf / np.maximum(tp, .05)); ld = np.where((lo > -127.9) & (lo < -112.1) & (la < 49.9) & (la > 30.1), samp(landmask(), lo, la, -128, 50, .02), 0).clip(0, 1); up = lambda q_: cv2.resize(q_.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; snow = up(st(F_, .44, .56) * st(T_ * F_, .6, 1.4) * ld) * .97 * f; wet_ = up((1 - st(F_, .44, .56)) * st(T_, .8, 2.6) * ld) * .80 * f; rl = up(samp(npz("x/wrel")["rel"], lo, la, -136, 52, 32 / 2560) / 110.0); o = im.astype(np.float32); o = o * (1 - wet_) + np.array((44, 146, 240)) * (.45 + .55 * rl) * wet_; o = o * (1 - snow) + np.minimum(np.array((252, 253, 255)) * (.50 + .52 * rl), 255) * snow; im = np.clip(o, 0, 255).astype(np.uint8); borders(im, c); veil(im, 1); head(im, t, q, 999, "3. Rain, or snow?", "White: falls as snow. Blue: falls as rain"); d = cue("unc3", "seven") - .3; pin(im, c, *DON, "chance of 7 feet or more", 0); X, Y, _ = P_(c, *DON); ring(im, X, Y, 14, IVORY, fade(t, q + .6)); g = fade(t, d, 1e3); L = np.zeros((H, W), np.uint8); cv2.rectangle(L, (int(1840 * Q), int(500 * Q)), (int(2560 * Q), int(830 * Q)), 255, -1); blend(im, cv2.GaussianBlur(L, (0, 0), 70 * Q), (20, 26, 36), .72 * g); text(im, 2488, 490, "About 80%", "d", 168, IVORY, g, "r"); text(im, 2484, 696, "chance of 7 feet or more", "b", 62, IVORY, g, "r"); text(im, 2484, 780, "Donner Pass, Tuesday to Friday", "s", 56, IVORY, g, "r"); X, Y, _ = P_(c, *DON); text(im, X - 34, Y - 34, "Donner Pass", "b", 52, IVORY, fade(t, q + .6), "r"); pin(im, c, *LA, "Los Angeles", fade(t, q + .4), "r", 52); pin(im, c, *SF, "San Francisco", fade(t, q + .4), "l", 52); credit(im, "Map: ECMWF ensemble, December 27. Snow odds: National Weather Service Sacramento"); return im
@lru_cache(None)
def landmask():
    B = (-128, 30, -112, 50); w, h = 800, 1000; m = np.zeros((h, w), np.uint8)
    for p in npz("x/geo")["c10"]: p = np.asarray(p, float); cv2.fillPoly(m, [np.round(np.stack([(p[:, 0] - B[0]) / 16 * w, (B[3] - p[:, 1]) / 20 * h], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255
def hist(t):
    a, m, z = S_("hist"), b0("hist2") - .3, Z_("hist"); im = page(t, "hist"); w = 1010
    if t < m: e = 1 - float(ease((t - m + .3) / .3)); put(im, "y1997", 1330, 130, w, fade(t, a + .1) * e); rise(im, t, a + .2, m - .3, 90, 130, "New Year 1997", "d", 170, GOLD); rise(im, t, cue("hist1", "warm") - .3, m - .3, 96, 380, "Warm rain, on deep snow", "s", 64); g = cue("hist1", "hundred|100") - .4; rise(im, t, g, m - .3, 90, 620, "100,000+", "d", 270, IVORY); rise(im, t, g + .2, m - .3, 100, 950, "people had to leave their homes", "s", 60, by=12); scale(im, 430, 1200, 760, fade(t, a + .4) * e, "inches"); credit(im, "Eight days of measured rain, Dec 26 to Jan 3: NOAA CPC. Evacuations: NOAA CNRFC", e); return im
    k = cue("hist2", "forecast") - .4; j = cue("hist2", "month") - 1.6; put(im, "y2024", 1330, 130, w, fade(t, m) * (1 - float(ease((t - k) / .4)))); put(im, "ecm", 1330, 130, w, fade(t, k + .2)); X, Y = on(1330, 130, w, *LA); ring(im, X, Y, 16, IVORY, fade(t, m + .3)); text(im, X - 40, Y + 40, "Los Angeles", "b", 56, IVORY, fade(t, m + .3), "r"); rise(im, t, m, k, 90, 130, "February 2024", "d", 170, GOLD); rise(im, t, k + .15, 999, 90, 130, "This forecast", "d", 170, GOLD); text(im, 96, 380, "Rain in downtown Los Angeles", "s", 64, IVORY, fade(t, m + .3))
    for w0, v, n, col, y in ((cue("hist2", "eight") - .3, 8.51, "Feb 2024, three days", CORAL, 520), (k + .3, 4.0, "This storm, forecast", GOLD, 760), (j, 3.81, "Dec 1, 2026, two days", AQUA, 1000)):
        f = fade(t, w0); g = float(out((t - w0) / 1.0)); L = v * 96 * g; s = np.s_[int((y + 78) * Q):int((y + 150) * Q), int(100 * Q):int((100 + L) * Q)]
        if f > .01: im[s] = (im[s] * (1 - f) + np.array(col) * f).astype(np.uint8); text(im, 100, y, n, "b", 54, IVORY, f); text(im, 100 + L + 28, y + 44, "about 4″" if v == 4.0 else f"{v:.1f}″", "d", 116, col, f)
    credit(im, "Measured: National Weather Service. Maps: NOAA CPC gauges, then ECMWF, on one color scale"); return im
ARC = [(120, 200, 255), (110, 226, 170), (252, 226, 104), (255, 150, 60), (232, 60, 90)]
def grade(s):
    b = 0; i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] >= 250: j += 1
        if j > i: x, d = s[i:j].max(), (j - i) * 3; b = max(b, 1 + (x >= 500) + (x >= 750) + (x >= 1000) + (x >= 1250) - (d < 24) + (d >= 48))
        i = max(j, i + 1)
    return int(np.clip(b, 0, 5))
@lru_cache(None)
def shore():
    """the coast, cut in short steps, each with its grade from the main run"""
    q = np.array([(-124.2, 42), (-124.4, 40.4), (-123.8, 39.3), (-123, 38.2), (-122.5, 37.5), (-121.9, 36.6), (-121.3, 35.7), (-120.65, 34.6), (-119.6, 34.4), (-118.5, 34.0), (-117.9, 33.6), (-117.1, 32.6)]); u = np.linspace(0, 11, 56); P = np.stack([np.interp(u, range(12), q[:, i]) for i in range(2)], 1); I = ivt_()[16:47]; g = [grade(I[:, int(round((90 - b) * 2)), int(round((a - .3 + 180) * 2))]) for a, b in P]; from scipy.ndimage import median_filter; return P, median_filter(np.array(g), 5)
def poly(im, c, R, col, a):
    m = np.zeros((H, W), np.uint8); L = []
    for r in R:
        r = np.asarray(r, float)
        if r.ndim == 2 and len(r) > 3:
            xy, ok = c.project(xyz(r[:, 0], r[:, 1]), W, H)
            if ok.all(): L.append(np.round(xy * 16).astype(np.int32))
    if L: cv2.fillPoly(m, L, 255, cv2.LINE_AA, 4); blend(im, m, col, a)
def patches(im, c, L, a):
    """areas in order, the later on top, one colour in each place, on land only"""
    if a < .01: return
    C = np.zeros((H, W, 3), np.uint8); M_ = np.zeros((H, W), np.uint8)
    for R, col in L:
        for r in R:
            r = np.asarray(r, float); xy, ok = c.project(xyz(r[:, 0], r[:, 1]), W, H)
            if ok.all(): q = [np.round(xy * 16).astype(np.int32)]; cv2.fillPoly(C, q, col, cv2.LINE_AA, 4); cv2.fillPoly(M_, q, 255, cv2.LINE_AA, 4)
    lo, la, v = sky(c, W // 2, H // 2); g = np.where((lo > -127.9) & (lo < -112.1), samp(landmask(), lo, la, -128, 50, .02), 1); g = (cv2.resize(g.astype(np.float32), (W, H)).clip(0, 1) * M_ / 255 * a)[..., None]; im[:] = (im * (1 - g) + C * g).astype(np.uint8)
def rings(g): return [r for P in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]] if g["type"] == "Polygon" else [x for q in g["geometries"] for x in (q["coordinates"] if q["type"] == "MultiPolygon" else [q["coordinates"]])]) for r in P[:1]]
@lru_cache(None)
def js(n): return json.load(open(f"{DATA}/{n}.json"))
def warn(t):
    a, p, q, z = S_("warn"), b0("warn2") - .3, b0("warn3") - .3, Z_("warn"); c = path([(a - 1, -122.3, 37.2, 1560, 10, .40, 0), (z + 1, -122.0, 37.1, 1480, 10, .40, 0)], 1)(t); globe(c, "west"); im = G.end(bloom=.15, vig=.2)
    if t < p:
        f = fade(t, a + .3, p - .35); borders(im, c); P, g = shore(); k = int(len(P) * float(ease((t - a - .4) / 1.6)))
        for i in range(max(k - 1, 0)): X, ok = c.project(xyz(P[i:i + 2, 0] - .25, P[i:i + 2, 1]), W, H); stroke(im, [(X, ok)], ARC[max(g[i], 1) - 1], 34, f, 0)
        side(im); rise(im, t, a + .15, p - .3, 90, 110, "How strong?", "d", 150, GOLD); text(im, 96, 320, "Atmospheric river scale, our estimate", "s", 54, IVORY, f)
        for i, n in enumerate(("Weak", "Moderate", "Strong", "Extreme", "Exceptional")): y = 460 + i * 160; on_ = i in (2, 3); s = np.s_[int(y * Q):int((y + 120) * Q), int(96 * Q):int(216 * Q)]; u = f * (1 if on_ else .55); im[s] = (im[s] * (1 - u) + np.array(ARC[i]) * u).astype(np.uint8); text(im, 156, y + 2, str(i + 1), "d", 92, (14, 30, 52), f, "m", shadow=0); text(im, 256, y + 22, n, "b" if on_ else "s", 66, IVORY, u)
        pin(im, c, *SF, "San Francisco", f, "r", 52); pin(im, c, *SB, "Santa Barbara", f, "r", 52); credit(im, "Our estimate from ECMWF, December 27. Models differ by about one step. Scale: Ralph 2019"); return im
    if t < q:
        f = fade(t, p, q - .35); d = js("ero"); g = float(ease((t - cue("warn2", "moderate") - .6) / .6)); K = {"Mar": (130, 200, 130), "Sli": (252, 226, 104), "Mod": (240, 70, 70), "Hig": (230, 60, 200)}
        for n, u in (("4", 1 - g), ("5", g)):
            patches(im, c, [(rings(x["geometry"]), K[x["properties"]["OUTLOOK"][:3]]) for x in sorted(d[n]["features"], key=lambda x: x["properties"]["dn"])], .94 * f * u)
        borders(im, c); side(im); rise(im, t, p + .1, q - .3, 90, 110, "Flash flood risk", "d", 150, GOLD); text(im, 96, 320, "Wednesday, Dec 30", "d", 84, IVORY, f * (1 - g)); text(im, 96, 320, "Thursday, Dec 31", "d", 84, IVORY, f * g)
        for i, (n, k) in enumerate((("4  High", "Hig"), ("3  Moderate", "Mod"), ("2  Slight", "Sli"), ("1  Marginal", "Mar"))): y = 500 + i * 130; s = np.s_[int(y * Q):int((y + 90) * Q), int(96 * Q):int(186 * Q)]; u = f; im[s] = (im[s] * (1 - u) + np.array(K[k]) * u).astype(np.uint8); text(im, 226, y + 6, n, "b" if k == "Mod" else "s", 66, IVORY, f * (1 if k == "Mod" else .62))
        pin(im, c, *SF, "San Francisco", f, "l", 52); pin(im, c, *LA, "Los Angeles", f, "r", 52); credit(im, "NOAA Weather Prediction Center, issued early December 27"); return im
    d = js("alerts"); f = fade(t, q, 1e3)
    w1, w2, w3 = cue("warn3", "flood") - .3, cue("warn3", "wind") - .4, cue("warn3", "coastal") - .3; BL, OR_, TE = (84, 176, 255), (244, 180, 56), (70, 226, 200)
    for ev, col, w0, w9 in (("Flood Watch", BL, w1, w2), ("High Wind Watch", OR_, w2, w3), ("Coastal Flood Watch", TE, w3, 1e3)): poly(im, c, [r for x in d["alerts"] if x["event"] == ev for s in x["zones"] for r in rings(d["zones"][s]["geo"])], col, .80 * fade(t, w0, w9, .5, .5))
    borders(im, c); side(im); rise(im, t, q + .1, 999, 90, 110, "In force now", "d", 150, GOLD); text(im, 96, 310, "Sunday, December 27, 9:05 am PT", "s", 52, IVORY, f)
    for y, w0, w9, col, n, s in ((470, w1, w2, BL, "Flood watch", "Tuesday to late Friday"), (740, w2, w3, OR_, "High wind watch", "Tuesday to Wednesday"), (1010, w3, 1e3, TE, "Coastal flood watch", "Tuesday evening to Friday")): k = 1 - .45 * float(ease((t - w9) / .5)); u = 24 * (1 - float(out((t - w0) / .8))); text(im, 96, y, n, "d", 92, col, fade(t, w0) * k, "l", 0, u); text(im, 100, y + 122, s, "s", 56, IVORY, fade(t, w0 + .15) * k, "l", 0, u)
    pin(im, c, *SF, "San Francisco", f, "l", 52); credit(im, "National Weather Service, watches in California"); return im
def side(im): w = int(1250 * Q); g = (1 - np.linspace(0, 1, w) ** 2.2)[None, :, None] * .62; im[:, :w] = (im[:, :w] * (1 - g) + np.array((6, 22, 44)) * g).astype(np.uint8)
def end(t):
    a, m, z = S_("end"), b0("end2") - .3, Z_("end"); c = path([(a - 1, -124.5, 36.8, 2100, 12, 0, 0), (m - 1.5, -125.5, 36.6, 2300, 12, 0, 0), (m + 3.0, -144, 32, 10500, 32, .5, 0), (z + 2, -146, 31, 12200, 34, .52, 0)], 1.0)(t); h = 100 + (t - a) * .8; globe(c, haze=.55); river(c, at3x(h)); threads(100, .8, z - a + 1, 8500, (-180, -100, 12, 55), 640.).draw(G, c, max(t - a, 0) * 60, THREAD, gain=.42, width=.0021, floor=16, full=62); im = G.end(bloom=.45, th=.7, vig=.25); borders(im, c); w = cue("end1", "latest") - .4
    veil(im, 1 - float(ease((t - m) / .8)), 0, 420); rise(im, t, cue("end1", "stalls") - .5, w, 90, 90, "Slower: more rain", "d", 132, GOLD); rise(im, t, cue("end1", "hurries") - .4, w, 90, 260, "Faster: less", "d", 132, AQUA); rise(im, t, w + .3, m, 90, 90, "weather.gov", "d", 215, IVORY); f = fade(t, m + 1.2); text(im, 90, 440, "Where will", "d", 230, IVORY, f); text(im, 90, 700, "it stop?", "d", 230, IVORY, f); credit(im, EC); u = float(ease((t - z + 1.6) / 1.4)); return (im * (1 - u)).astype(np.uint8) if u > 0 else im
SCN = dict(hook=hook, sat=sat, when=when, low=low, rain=rain, conv=conv, unc=unc, hist=hist, warn=warn, end=end)
@lru_cache(None)
def cuts():
    n = [x["scene"] for x in TM["scenes"]]; k = [(x["start"], SCN[a], SCN[x["scene"]]) for a, x in zip(n, TM["scenes"][1:])]; return k + [(b0("unc3") - .3, lambda t: unc(t, 0), lambda t: unc(t, 1))]
def frame(t):
    for k, a, b in cuts():                                    # one picture melts into the next
        u = (t - k) / .5 + .5
        if 0 < u < 1: u = float(ease(u)); return np.clip(a(t).astype(np.float32) * (1 - u) + b(t).astype(np.float32) * u + .5, 0, 255).astype(np.uint8)
    n = [s["scene"] for s in TM["scenes"] if s["start"] <= t + 1e-6][-1]; return SCN[n](t)
if __name__ == "__main__":
    A = sys.argv
    if A[1] == "--stills":
        os.makedirs(A[2], exist_ok=True)
        for t in A[3:]: s = time.time(); im = frame(float(t)); cv2.imwrite(f"{A[2]}/{float(t):07.2f}.jpg", im[..., ::-1], [1, 93]); print(t, round(time.time() - s, 2), "s", flush=True)
    else:
        import imageio_ffmpeg; i, n = int(A[2]), int(A[3]); N = int(round(DUR * FPS)); a, b = N * i // n, N * (i + 1) // n; os.makedirs(A[4], exist_ok=True); p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-g", "60", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", f"{A[4]}/part_{i:03d}.mp4"], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0
