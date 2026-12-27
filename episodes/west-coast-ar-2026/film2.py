"""The river in the sky, California, second look: the lit Earth, real city lights, the moving air as silk. Every frame depends only on its own time.
python film2.py --stills OUT t t ... | --part i n OUT | --clip a b FILE   (UTJ_H=1440 for the film, 720 to look; UTJ_TIMING for another timing file)
Everything hangs on beats and on words in them; a word that is no longer there falls back to its place in the beat."""
import glob, json, os, subprocess, sys, time
from functools import lru_cache
import cv2, numpy as np, contourpy
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator as Pc
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, ROOT)
from utj.gl import *; from utj.wind import Air, ramp; from utj.type import *
DATA = os.environ.get("UTJ_DATA", f"{ROOT}/cache/ar"); NEW = os.environ.get("UTJ_DATA", f"{ROOT}/cache/ar2")
def fil(n): p = f"{NEW}/{n}"; return p if os.path.exists(p) else f"{DATA}/{n}"
H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; FPS = 60; Q = H / 1440
TM = json.load(open(os.environ.get("UTJ_TIMING", next(p for p in (f"{HERE}/timing2.json", f"{HERE}/timing.json") if os.path.exists(p))), encoding="utf8"))
DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
G = GL(W, H, float(os.environ.get("UTJ_SS", 1.0))); _end = G.end
def finish(bloom=.9, th=.48, vig=.18, sat=1.12, **k): G.fb.scissor = None; G.fb.use(); return _end(bloom=bloom, th=th, vig=vig, sat=sat, **k)
def cue(b, w, at=.5, n=0):
    """when a word is said; if the line has changed, that share of the way through it"""
    B = BT[b]; k = [x[0] for x in B["words"] if x[2].lower().strip(".,?!'’") in w.split("|")]; return k[n] if len(k) > n else B["start"] + at * (B["end"] - B["start"])
def b0(b): return BT[b]["start"]
def b1(b): return BT[b]["end"]
def mix(a, b, u): return a + (b - a) * u
def lin(c): return (np.array(c, float) / 255) ** 2.2
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]
AQUA, CORAL, SNOW = (120, 232, 232), (255, 128, 104), (236, 244, 255)
def path(keys, sm=.9):
    """longitude, latitude, distance km, tilt, turn, lens, and where on the screen the target sits"""
    keys = [tuple(k) + (0, 0) * (len(k) < 8) for k in keys]; ks = [k[0] for k in keys]; T = np.arange(ks[0] - 4, ks[-1] + 4, 1 / 60); A = np.array([k[1:] for k in keys], float); A[:, 2] = np.log(A[:, 2]); V = np.stack([gaussian_filter1d(np.interp(T, ks, A[:, i]), sm * 60, mode="nearest") for i in range(A.shape[1])], 1)
    def f(t): v = [np.interp(t, T, V[:, i]) for i in range(V.shape[1])]; v[2] = np.exp(v[2]); return Cam(*v[:5], fov=v[5], shift=(v[6], v[7]))
    return f
# ── words on the picture ──
_text = text
BOX = []
def clash():
    """words printed over other words in the last picture"""
    L = [(b, c) for i, b in enumerate(BOX) for c in BOX[i + 1:] if min(b[2], c[2]) - max(b[0], c[0]) > 6 and min(b[3], c[3]) - max(b[1], c[1]) > 6]; off = [b for b in BOX if b[0] < 24 or b[2] > 2536 or b[3] > 1424]; return [f"CLASH {b[4]!r} / {c[4]!r}" for b, c in L] + [f"EDGE {b[4]!r}" for b in off]
def text(im, x, y, txt, k="s", s=48, col=IVORY, a=1.0, an="l", track=0, dy=0.0, shadow=1.45):
    if a > .25 and txt: w = width(txt, k, max(int(round(s * Q)), 6), track * Q) / Q; x0 = x - (w if an == "r" else w / 2 if an == "m" else 0); BOX.append((x0, y + dy + s * .28, x0 + w, y + dy + s * 1.0, txt))
    _text(im, x, y, txt, k, s, col, a, an, track, dy, shadow)
def rise(im, t, t0, t1, x, y, txt, k="d", s=120, col=IVORY, an="l", by=24): text(im, x, y, txt, k, s, col, fade(t, t0, t1, .5, .3), an, 0, by * (1 - float(out((t - t0) / .8))))
def credit(im, txt, a=1.0): text(im, 72, 1372, txt, "s", 26, IVORY, .85 * a, shadow=1.6)
def head(im, t, a, z, big, small=None, x=72, s=132):
    rise(im, t, a, z, x, 62, big, "d", s)
    if small: rise(im, t, a + .15, z, x + 6, 62 + s * 1.28, small, "s", 46, IVORY, by=12)
def blend(im, m, col, a=1.0):
    y = np.where(m.any(1))[0]
    if not len(y) or a < .004: return
    x = np.where(m.any(0))[0]; s = np.s_[y[0]:y[-1] + 1, x[0]:x[-1] + 1]; w = (m[s].astype(np.float32) * (a / 255))[..., None]; im[s] = (im[s] * (1 - w) + np.array(col, np.float32) * w + .5).astype(np.uint8)
def P_(c, lo, la, h=0.0): (x, y), ok = c.project(xyz(lo, la, h), 2560, 1440); return x, y, bool(ok)
def ring(im, x, y, r, col, a):
    if a < .01: return
    for k, cc, w in ((r + 7, (4, 16, 34), .65), (r, (255, 255, 255), 1), (r * .62, col, 1)): m = np.zeros((H, W), np.uint8); cv2.circle(m, (int(x * Q * 16), int(y * Q * 16)), int(k * Q * 16), 255, -1, cv2.LINE_AA, 4); blend(im, m, cc, a * w)
def pin(im, c, lo, la, name, a=1.0, side="r", s=54, col=IVORY, r=11):
    if a < .01: return
    x, y, ok = P_(c, lo, la)
    if ok and -50 < x < 2610 and -50 < y < 1490: ring(im, x, y, r, col, a); text(im, x + (32 if side == "r" else -32), y - s * .66, name, "b", s, col, a, "l" if side == "r" else "r", shadow=2)
def mark(im, c, lo, la, big, small, a, dx=70, dy=-150, col=IVORY, size=92, an="l", ssize=46):
    """a thin line from the place to its number"""
    if a < .01: return
    x, y, ok = P_(c, lo, la); u = float(out(a)); L = np.zeros((H, W), np.uint8); cv2.line(L, (int(x * Q * 16), int(y * Q * 16)), (int((x + dx * u) * Q * 16), int((y + dy * u) * Q * 16)), 255, max(1, int(3 * Q)), cv2.LINE_AA, 4); blend(im, L, col, .9 * a); ring(im, x, y, 11, col, a); g = 16 if an == "l" else -16; X, Y = x + dx * u + g, y + dy * u; text(im, X, Y - size * .72, big, "d", size, col, a, an, shadow=2)
    if small: text(im, X, Y + size * .58, small, "b", ssize, IVORY, a, an, shadow=2)
# ── data ──
@lru_cache(None)
def npz(n): z = np.load(fil(n + ".npz"), allow_pickle=True); return {k: z[k] for k in z.files}
@lru_cache(None)
def js(n): return json.load(open(fil(n + ".json"), encoding="utf8"))
R_ = str(npz("main")["run"]); RUN0 = np.datetime64(f"{R_[:4]}-{R_[4:6]}-{R_[6:8]}T{R_[8:]}"); RZ = f"{R_[8:]} UTC, December {int(R_[6:8])}"; D3 = npz("main")["steps"].astype(float)
@lru_cache(None)
def main_(n): return npz("main")[n].astype(np.float32)
@lru_cache(None)
def ivt_(): return np.hypot(main_("iu"), main_("iv"))
def at3(a, h): i = int(np.clip(np.searchsorted(D3, h, "right") - 1, 0, len(D3) - 2)); u = float(np.clip((h - D3[i]) / 3, 0, 1)); return a[i] * (1 - u) + a[i + 1] * u
def hr(iso): return float((np.datetime64(iso) - RUN0) / np.timedelta64(1, "m")) / 60
def pt(iso): return hr(iso) + 8                                # hours into the run of a Pacific clock time
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
def clock(h, every=1):
    d = RUN0 + np.timedelta64(int(round(np.floor(h / every + 1e-6) * every * 60)) - 480, "m"); s = str(d); w = DAYS[(d.astype("datetime64[D]").astype(int) + 3) % 7]; q = int(s[11:13]); return w, f"{'December' if s[5:7] == '12' else 'January'} {int(s[8:10])}", f"{(q - 1) % 12 + 1} {'pm' if q > 11 else 'am'}"
SF, LA, SB, EUR, BIG, DON, SD, SEA_ = (-122.42, 37.77), (-118.25, 34.05), (-119.70, 34.42), (-124.16, 40.80), (-121.5, 36.1), (-120.33, 39.32), (-117.16, 32.72), (-122.33, 47.6)
IN = 25.4; FIELD = {}
def fld(k, f, st=.25, la=50, lo=-128): FIELD[k] = lru_cache(None)(lambda: (np.nan_to_num(np.asarray(f(), np.float32)), st, la, lo))
def window(e, k="tp"): r = str(e["run"]); H_ = list(e["steps"]); s = lambda t: H_.index(int((np.datetime64(t) - np.datetime64(f"{r[:4]}-{r[4:6]}-{r[6:8]}T{r[8:]}")) / np.timedelta64(1, "h"))); return (e[k][:, s("2027-01-02T00")] - e[k][:, s("2026-12-29T12")]) / IN
@lru_cache(None)
def now51(): return window(npz("ens"))
fld("ecm", lambda: now51()[0]); fld("gfs", lambda: npz("gfspast")["tp"][-1] / IN); fld("ukmo", lambda: npz("ukmo")["tp"].squeeze() / IN); fld("gem", lambda: npz("gem")["tp"].squeeze() / IN); fld("med", lambda: np.median(now51(), 0))
fld("wpc", lambda: cv2.filter2D(npz("wpc")["tp"] / IN, -1, np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16)[::2, ::2])
for i in range(51): fld(f"m{i}", lambda i=i: now51()[i])
for i in range(len(npz("past")["runs"])): fld(f"p{i}", lambda i=i: (npz("past")["tp"][i] / IN >= 4).mean(0) * 100)
for k in ("y1997", "y2024", "dec2026"): fld(k, lambda k=k: (npz("hist")[k][::-1] if npz("hist")["lat"][0] < npz("hist")["lat"][-1] else npz("hist")[k]) / IN, .25, 49.875, -129.875)
def val(k, lo, la): f, st, a, o = FIELD[k](); return float(f[int(round((a - la) / st)), int(round((lo - o) / st))])
GABS = [(la_, lo_) for la_ in (34.25, 34.5) for lo_ in np.arange(-118.25, -117.49, .25)]
def peak(k): return max(val(k, lo_, la_) for la_, lo_ in GABS)
def spotof(k): b = max(GABS, key=lambda p: val(k, p[1], p[0])); return b[1], b[0]
MODELS = [("ecm", "Europe"), ("gfs", "US"), ("ukmo", "UK"), ("gem", "Canada"), ("wpc", "US official")]
def rz(k): r = {"ecm": R_, "gfs": str(npz("gfspast")["runs"][-1]), "ukmo": str(npz("ukmo")["run"]), "gem": str(npz("gem")["run"]), "wpc": str(npz("wpc")["run"])}[k]; return r[8:] + " UTC"
def CRED(): return f"Runs of December 27: ECMWF {rz('ecm')}, GFS {rz('gfs')}, Met Office {rz('ukmo')}, Canada {rz('gem')}, NOAA WPC {rz('wpc')}. City lights: NASA"
# ═════════════ the lit ground ═════════════
SEA = np.array((14, 47, 82)); RG = dict(west=((-136, 26, -104, 52), 5120, 4160), cal=((-126, 31.5, -113, 43), 3120, 2760), soc=((-122.6, 31.6, -113.6, 37.2), 3060, 2300))
def tone(a): return 255 * np.clip(a / 255, 0, 1) ** .66
def feats(n): return json.load(open(f"{ROOT}/assets/geo/{n}.geojson", encoding="utf8"))["features"]
@lru_cache(None)
def rings_(): return [np.array([v[:2] for v in r_], np.float64) for f in feats("ne_10m_land") for p in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]) for r_ in p]
def fill(R, B, w, h):
    m = np.zeros((h, w), np.uint8); q = np.array([w / (B[2] - B[0]), -h / (B[3] - B[1])]); P = [np.round((np.asarray(r, float) - (B[0], B[3])) * q * 16).clip(-2 ** 28, 2 ** 28).astype(np.int32) for r in R]; cv2.fillPoly(m, P, 255, cv2.LINE_AA, 4); return m.astype(np.float32) / 255
@lru_cache(None)
def water(k): B, w, h = RG[k]; return np.float16(1) - fill([r for r in rings_() if r[:, 0].max() > B[0] and r[:, 0].min() < B[2] and r[:, 1].max() > B[1] and r[:, 1].min() < B[3]], B, w, h).astype(np.float16)
@lru_cache(None)
def cali(k): B, w, h = RG[k]; return fill([np.asarray(r, float) for r in npz("x/geo")["ca"]], B, w, h).astype(np.float16)
def globe_tex():
    """the rest of the Earth in the same dusk, so a map has no edge"""
    a = cv2.imread(f"{ROOT}/assets/earth/day.jpg")[..., ::-1]; o = np.empty_like(a); wt = 1 - fill([r for r in rings_()], (-180, -90, 180, 90), a.shape[1], a.shape[0])[..., None]
    for y in range(0, len(a), 512): q = a[y:y + 512].astype(np.float32); m = q.mean(2, keepdims=True); k = np.maximum(np.clip((q[..., 2:] - q[..., :1] - 5) / 14, 0, 1), wt[y:y + 512]); o[y:y + 512] = np.clip(tone(m + (q - m) * .82) * np.array((.94, .98, 1.04)) * .78 * (1 - k) + SEA * np.array((1.15, 1.15, 1.215)) * k, 0, 255)
    G.texture("day", o, wrap=True)
globe_tex()
@lru_cache(2)
def raw(k):
    if k == "soc":
        B, w, h = RG[k]; b, w0, h0 = RG["cal"]; q = w0 / (b[2] - b[0]); x0, x1, y0, y1 = int((B[0] - b[0]) * q), int((B[2] - b[0]) * q), int((b[3] - B[3]) * q), int((b[3] - B[1]) * q); return tuple(cv2.resize(a[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_CUBIC) for a in raw("cal"))
    return tuple(cv2.imread(fil(f"{'x/' if k == 'cal' else ''}{k}_{n}.jpg"))[..., ::-1].copy() for n in ("bm", "nt"))
def slices(h, n=520): return [slice(y, min(y + n, h)) for y in range(0, h, n)]
@lru_cache(3)
def ground(k, g=.55, lights=0.0):
    A, N = raw(k); o = np.empty_like(A)
    for q in slices(len(A)):
        p = slice(max(q.start - 6, 0), q.stop + 6); a, n = A[p].astype(np.float32), N[p].max(2, keepdims=True).astype(np.float32); m = a.mean(2, keepdims=True); s = np.maximum(cv2.GaussianBlur(np.clip((a[..., 2:] - a[..., :1] - 5) / 14, 0, 1), (0, 0), .8), water(k)[p])[..., None]; a = tone(m + (a - m) * .82) * np.array((.94, .98, 1.04), np.float32) * (.50 + .55 * g) * (1 - s) + SEA.astype(np.float32) * 1.15 * s; a = a + np.clip(n - 40, 0, 255) * 1.15 * np.array((1.0, .74, .42), np.float32) * lights; o[q] = np.clip(a, 0, 255)[q.start - p.start:q.start - p.start + q.stop - q.start]
    return o
@lru_cache(1)
def hills(k, s=26): r = ground(k, .55, 0.0).mean(2, dtype=np.float32); return np.clip(r / np.maximum(cv2.GaussianBlur(r, (0, 0), s), 8), .5, 1.5).astype(np.float16)
KEEP = []
def bind(name, make, slot="sat"):
    """many pictures of the ground live on the card at once; the one asked for is put in place"""
    k = "g_" + name
    if k not in G.T:
        G.texture(k, make()); KEEP.append(k)
        while len(KEEP) > 9: G.T.pop(KEEP.pop(0)).release()
    elif k in KEEP: KEEP.remove(k); KEEP.append(k)
    G.T[slot] = G.T[k]
def earth(c, name, make, region, near=1.0, night=1.5, world=1.0, haze=1.0, wipe=-9.0, name2=None, make2=None, x=None, expo=1.0):
    """x = (left, right) in screen units: only that column is drawn"""
    if name2: bind(name2, make2, "sat2")
    bind(name, make); G.fb.scissor = None if x is None else (int(round(x[0] * Q)), 0, int(round(x[1] * Q)) - int(round(x[0] * Q)), H); G.earth(c, bb=RG[region][0], relief=0, sunk=0, haze=haze, satmix=near, night=night, world=world, steps=2, wipe=wipe, expo=expo)
def base(c, region="west", g=.55, lights=.95, **k): earth(c, f"{region}{g}{lights}", lambda: ground(region, g, lights), region, **k)
# ── coasts and state lines, fine and lit ──
@lru_cache(None)
def shores():
    def cut(R, e, far=False):
        A, B = [], []
        for q in R:
            q = np.asarray(q, np.float32); q = q if len(q) < 3 else cv2.approxPolyDP(q[:, None], e, False)[:, 0]
            if len(q) > 1: A.append(q[:-1]); B.append(q[1:])
        a, b = np.concatenate(A), np.concatenate(B); return xyz(a[:, 0], a[:, 1], .6), xyz(b[:, 0], b[:, 1], .6)
    g = npz("x/geo"); near = [r for r in g["c10"] if np.ptp(np.asarray(r, float), 0).max() > .16]; world = [r for r in rings_() if np.ptp(r, 0).max() > .5 and (r[:, 0].min() < -60 or r[:, 0].max() > 120)]
    return dict(coast=cut(world, .03), fine=cut(near, .006), st=cut(list(g["st"]) + list(g["bd"]), .008), ca=cut(g["ca"], .004))
def strip(c, k, col, g, w): a, b = shores()[k]; C = np.tile(np.r_[lin(col), g], (len(a), 1)); G.strips(c, a, b, C, C, np.full(len(a), w), np.full(len(a), w))
def outline(c, gain=1.0, ca=0.0):
    f = float(ease((3300 - c.dist * c.t / np.tan(np.radians(16))) / 900)); strip(c, "coast" if f < .5 else "fine", (150, 210, 245), .66 * gain, .0025); strip(c, "st", (235, 225, 205), .34 * gain, .0019)
    if ca > .01: strip(c, "ca", (190, 236, 255), .95 * ca, .0036); strip(c, "ca", (90, 200, 255), .20 * ca, .0120)
# ── the river of moisture: silk ──
SILK = ramp([(16, 60, 170), (26, 120, 220), (60, 200, 240), (170, 244, 246), (255, 252, 236)])
@lru_cache(2)
def silk(h0, per, secs, n, box, reach=330., life=230, trail=90, seed=5): return Air(main_("iu") / 13, main_("iv") / 13, 90 - np.arange(361) * .5, -180 + np.arange(720) * .5, D3, lambda k: h0 + max(k, -200) / 60 * per, int(secs * 60) + 60, n=n, life=life, trail=trail, reach=reach, box=box, seed=seed, height=9)
def threads(c, A, t, gain=.9, width=.0022, floor=11, full=54): A.draw(G, c, max(t, 0) * 60, SILK, gain=gain, width=width, floor=floor, full=full)
def sky(c, w, h):
    j, i = np.mgrid[0:h, 0:w]; x = ((i + .5) / w * 2 - 1) * W / H - c.shift[0]; y = 1 - (j + .5) / h * 2 - c.shift[1]; d = c.f + c.t * (x[..., None] * c.r + y[..., None] * c.u); d /= np.linalg.norm(d, axis=-1, keepdims=True); b = d @ c.eye; q = b * b - (c.eye @ c.eye - 1); hit = (q > 0) & (b < 0); P = c.eye + d * (-b - np.sqrt(np.maximum(q, 0)))[..., None]; return np.degrees(np.arctan2(P[..., 1], P[..., 0])), np.degrees(np.arcsin(np.clip(P[..., 2], -1, 1))), np.where(hit, np.clip(-(P * d).sum(-1) * 5, 0, 1), 0).astype(np.float32)
def mist(c, h, a=.35, lo_=260, hi_=1000):
    """the same moisture as a soft light under the threads"""
    if a < .01: return
    lo, la, v = sky(c, 640, 360); f = at3(ivt_(), h); f = np.concatenate([f, f[:, :2]], 1); lo = (lo + 180) % 360; q = np.clip((cv2.remap(f, (lo / .5).astype(np.float32), ((90 - la) / .5).astype(np.float32), cv2.INTER_CUBIC) - lo_) / (hi_ - lo_), 0, 1) * v; G.image((q[..., None] ** 1.2 * np.array((.03, .34, .52), np.float32) + q[..., None] ** 3 * np.array((.25, .40, .36), np.float32)) * a)
# ═════════════ rain in bands ═════════════
TH = [1, 2, 4, 6, 8, 12]; NAMES = ["under 1", "1–2", "2–4", "4–6", "6–8", "8–12", "12+"]
RAMPS = dict(a=[(52, 66, 96), (34, 84, 170), (24, 142, 214), (66, 206, 206), (196, 236, 130), (255, 196, 60), (255, 250, 240)],
             b=[(52, 66, 96), (40, 80, 176), (30, 150, 220), (110, 220, 200), (250, 228, 110), (255, 140, 50), (226, 40, 120)])
BAND = RAMPS[os.environ.get("UTJ_RAMP", "a")]
CH_T, CH_N, CH_C = [20, 40, 60, 80], ["under 20%", "20–40", "40–60", "60–80", "over 80%"], [(52, 66, 96), (58, 92, 170), (110, 130, 220), (196, 170, 240), (255, 236, 220)]
def post(c, sat=1.12, con=.25):
    """a colour as it will look once the picture is developed, so that the key and the map agree"""
    c = lin(c) * 1.06; c = c * (2.51 * c + .03) / (c * (2.43 * c + .59) + .14); l = c @ (.3, .6, .1); c = l + (c - l) * sat; c = c + (c * c * (3 - 2 * c) - c) * con; return tuple(255 * np.clip(c, 0, 1) ** (1 / 2.2))
def grid(key, k):
    B, w, h = RG[k]; f, st, la0, lo0 = FIELD[key](); X, Y = np.meshgrid(np.linspace(B[0], B[2], w, np.float32), np.linspace(B[3], B[1], h, np.float32)); return np.maximum(cv2.remap(f, ((X - lo0) / st).astype(np.float32), ((la0 - Y) / st).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0)
def steps(v, T, C):
    """flat colours with a clean edge one pixel wide, and a fine light line where the step is"""
    gy, gx = np.gradient(v); s = np.maximum(np.hypot(gx, gy), 1e-5); o = np.empty(v.shape + (3,), np.float32); o[:] = C[0]; e = np.zeros_like(v)
    for th, c in zip(T, C[1:]): d = (v - th) / s; w = np.clip(d / 1.4 + .5, 0, 1)[..., None]; o = o * (1 - w) + np.array(c, np.float32) * w; e = np.maximum(e, np.exp(-(d / 1.1) ** 2))
    return o, e
def banded(key, k="cal", T=TH, C=None, g=.30, lights=.22, mask=None, op=.93):
    """California in bands, lying on the real ground: its hills still show"""
    C = C or BAND; G0, R0, V, M0 = ground(k, g, lights), hills(k), grid(key, k), cali(k) if mask is None else mask; out_ = np.empty_like(G0)
    for q in slices(len(G0)): p = slice(max(q.start - 2, 0), q.stop + 2); o, e = steps(V[p], T, C); c = slice(q.start - p.start, q.start - p.start + q.stop - q.start); m = (M0[q].astype(np.float32) * op)[..., None]; o = o[c] * (.80 + .20 * R0[q].astype(np.float32)[..., None]); o = o + (255 - o) * (.30 * e[c][..., None]); out_[q] = np.clip(G0[q] * (1 - m) + o * m, 0, 255)
    return out_
def rainmap(key, k="cal"): return f"r{key}{k}", lambda: banded(key, k), k
def legend(im, x, y, a, names=NAMES, C=None, w=172, h=46, title="inches of rain", vert=False, s=42):
    if a < .01: return
    C = C or BAND
    for i, (n, c) in enumerate(zip(names, C)):
        X, Y = (x, y + (len(C) - 1 - i) * (h + 14)) if vert else (x + i * (w + 6), y); m = np.zeros((H, W), np.uint8); cv2.rectangle(m, (int(X * Q), int(Y * Q)), (int((X + (h * 1.7 if vert else w)) * Q), int((Y + h) * Q)), 255, -1); blend(im, m, post(c), a)
        if vert: text(im, X + h * 1.7 + 22, Y - 2, n, "b", s, IVORY, a)
        else: text(im, X + w / 2, Y + h + 8, n, "b", s, IVORY, a, "m")
    if title: text(im, x, y - (66 if not vert else 74), title, "s", s, IVORY, a)
# ── several views at once, each a window on the same lit ground ──
def panes(n, gap=10): w = (2560 - gap * (n - 1)) / n; return [(i * (w + gap), i * (w + gap) + w) for i in range(n)]
def window_cam(x, lon, lat, dist, pitch=0, head_=0, fov=32, dy=0.0): return Cam(lon, lat, dist, pitch, head_, fov, shift=(((x[0] + x[1]) / 2 - 1280) / 720, dy))
def clear(): G.fb.scissor = None; G.begin()
def view(x, c, tex, ol=.8, ca=1.0, expo=1.0): n, mk, k = tex; earth(c, n, mk, k, night=.35, haze=.55, x=x, world=.75, expo=expo); outline(c, ol * expo, ca * expo)
# ═════════════ scenes ═════════════
EC = f"Forecast: ECMWF, run of {RZ}. City lights: NASA"
def hook(t):
    """the whole Pacific, the river lit from Hawaii to California, then down to the coast"""
    q, r = b0("hook2") - .2, b0("hook3") - .3; z = Z_("hook"); c = path([(-3, -146, 27, 9200, 12, -10, 38, .34, .08), (1.2, -140, 30, 7600, 18, -4, 38, .30, .10), (q + 1.6, -124.5, 36.6, 2500, 34, 14, 36, .30, .02), (r - .6, -122.6, 36.4, 1900, 40, 20, 36, .34, .02), (r + 3.4, -143, 31, 6600, 22, 4, 38, .22, 0), (z + 1.5, -146, 31, 7200, 18, 0, 38, .20, 0)], .95)(t)
    h0 = pt("2026-12-29T16:00"); per = .45; near = float(ease((np.log(6400) - np.log(c.dist)) / .9)); far = float(np.clip(np.log(c.dist / 1900) / np.log(4), 0, 1)); base(c, near=near, night=1.6, haze=1.1); outline(c, ca=.9 * fade(t, .2, 1e9, 1.2)); mist(c, h0 + per * t, .45); threads(c, silk(h0, per, z + 1.5, 19000, (-180, -106, 15, 56)), t, gain=mix(.86, .40, far), width=.0023); im = finish(bloom=.95, th=.45, vig=.25)
    e = fade(t, -1, q + .1, .5, .5); text(im, 90, 560, "A river", "d", 290, IVORY, e, shadow=1.8); text(im, 90, 870, "in the sky", "d", 290, IVORY, e, shadow=1.8); text(im, 100, 1226, "Over 3,000 miles long", "b", 74, AQUA, fade(t, cue("hook1", "miles|thousand|3,000", .5) - .8, q + .1))
    w = r - .35; a1, a2, a3 = cue("hook2", "quarter", .25) - .3, cue("hook2", "feet|snow", .55) - .2, cue("hook2", "flash", .8) - .4
    for a, big, small, y, col in ((a1, "¼ of a year’s rain", "Los Angeles, in under four days", 130, GOLD), (a2, "Feet of snow", "the Sierra Nevada", 500, SNOW), (a3, "Flash floods", "a real risk, midweek", 870, AQUA)): rise(im, t, a, w, 90, y, big, "d", 150, col); rise(im, t, a + .15, w, 98, y + 208, small, "s", 56, IVORY, by=12)
    pin(im, c, *LA, "Los Angeles", fade(t, a1, w), "r", 58, GOLD); pin(im, c, -119.3, 38.0, "Sierra Nevada", fade(t, a2, w), "r", 58, SNOW)
    m = cue("hook3", "twenty|20", .5) - .5; rise(im, t, m, 999, 90, 960, "20 Mississippis", "d", 230, GOLD); rise(im, t, m + .2, 999, 98, 1240, "of water, carried through the air. Our estimate", "s", 54, IVORY, by=12); credit(im, EC); return im
def scrim(im, top=0, left=0, bottom=0, a=.75):
    """the edge of the picture sinks a little under the words"""
    C = np.array((5, 18, 44), np.float32)
    if top: n = int(top * Q); g = ease(1 - np.linspace(0, 1, n))[:, None, None] * a; im[:n] = (im[:n] * (1 - g) + C * g).astype(np.uint8)
    if bottom: n = int(bottom * Q); g = ease(np.linspace(0, 1, n))[:, None, None] * a; im[-n:] = (im[-n:] * (1 - g) + C * g).astype(np.uint8)
    if left: n = int(left * Q); g = ease(1 - np.linspace(0, 1, n))[None, :, None] * a; im[:, :n] = (im[:, :n] * (1 - g) + C * g).astype(np.uint8)
def melt(t, L, d=.5):
    """L: (time, picture) in order; each melts into the next. Same ground, same camera: only the paint changes"""
    i = max([0] + [k for k in range(len(L)) if t >= L[k][0]]); u = float(ease((t - L[i][0]) / d)) if i else 1.0; b = L[i][1]()
    return b if u >= 1 else np.clip(L[i - 1][1]().astype(np.float32) * (1 - u) + b * u + .5, 0, 255).astype(np.uint8)
def lit(c, tex, ol=.8, ca=1.0, bloom=.55, th=.8, night=.9, expo=1.0): n, mk, k = tex; earth(c, n, mk, k, night=night, haze=.6, world=.9, expo=expo); outline(c, ol, ca); return finish(bloom=bloom, th=th)
WX = [(-1, -122.6, 37.4, 2020, 6, 0, 36, .48, -.02), (23, -122.15, 37.25, 1910, 8, 0, 36, .48, -.02)]
def onecam(t, a): return path([(a + k[0], *k[1:]) for k in WX], 1)(t)
def rainone(t, every=None):
    """one large map; a line of light crosses and the next forecast lies in the same place"""
    a, s1 = S_("rain"), b0("rain2") - .2; st = max(min((s1 - a - 1.4) / 5, 1.75), 1.2); T = [a + .5 + i * st for i in range(5)]; i = max([0] + [k for k in range(5) if t >= T[k]]); c = onecam(t, a); n, mk, k = rainmap(MODELS[i][0], "west"); u = float(ease((t - T[i]) / .9)); w = mix(.31, .99, u) if 0 < i and u < 1 else -9.; p = rainmap(MODELS[i - 1][0], "west") if i else None
    if w > -1: earth(c, p[0], p[1], k, night=.35, haze=.55, wipe=w, name2=n, make2=mk)
    else: earth(c, n, mk, k, night=.35, haze=.55)
    outline(c, .8, 1.0); im = finish(bloom=.55, th=.80); scrim(im, left=1150, a=.55); head(im, t, a + .1, 999, "How much rain?", "Tuesday 4 am to Friday 4 pm, Pacific time"); text(im, 1010, 322, "San Francisco", "s", 46, IVORY, fade(t, a + .4), "r"); h = float(ease((t - s1) / .5))
    for j, (key, nm) in enumerate(MODELS):
        on = float(j == i) * (1 - h) + h; f = fade(t, T[j] - .1); y = 384 + j * 166; col = tuple(np.array(IVORY) * (1 - on) + np.array(GOLD) * on); text(im, 80, y + 30, nm, "b", 70, IVORY, f * mix(.72, 1, on)); text(im, 1010, y - 6, f"{val(key, *SF):.1f}″", "d", 148, col, f * mix(.72, 1, on), "r")
    pin(im, c, *SF, "San Francisco", 1, "l", 50); pin(im, c, *LA, "Los Angeles", 1, "l", 50); legend(im, 72, 1262, fade(t, a + .3), w=146, h=42, title=None, s=40); text(im, 1140, 1312, "inches", "b", 40, IVORY, fade(t, a + .3)); credit(im, CRED()); return im
VW = dict(la=(-118.45, 34.22, 1000, -.02), mt=(-118.0, 34.32, 840, .0)); PUSH = .024
def rainfive(t, k0, k1):
    """five windows, one camera that never stops closing in. The panels light up as the voice counts them; then the odd one out turns gold"""
    X = panes(5); clear(); u = float(ease((t - k1 + .3) / 1.6)); A, B = VW["la"], VW["mt"]; z = [mix(p, q, u) for p, q in zip(A, B)]; z[2] = np.exp(mix(np.log(A[2]), np.log(B[2]), u) - PUSH * (t - k0)); C = [window_cam(x, *z[:3], 0, 0, 32, z[3]) for x in X]; go = lambda a, d=.6: float(ease((t - a) / d))
    a1 = cue("rain3", "four", .16) - .1; s1 = (cue("rain3", "half", .55) - a1) / 5; g1 = cue("rain3", "only", .65) - .1; a2 = cue("rain4", "between", .42) - .1; s2 = (cue("rain4", "forecasts", .68) - a2) / 5; g2 = cue("rain4", "more", .79) - .05; L = []
    for i in range(5):                                           # how lit each panel is, and how gold its number
        o1, o2 = float(i == 3), float(i == 2); w1, w2 = go(g1), go(g2); la = (.55 + .45 * go(a1 + i * s1)) * (1 - w1 * (1 - (1.06 if o1 else .70))); mt = (.55 + .45 * go(a2 + i * s2)) * (1 - w2 * (1 - (1.06 if o2 else .70))); v = go(k1 - .3, .8); L.append((mix(la, mt, v), w1 * o1, w2 * o2, mix(w1 * (1 - o1), w2 * (1 - o2), v)))
    for x, c, (k, n), l in zip(X, C, MODELS, L): view(x, c, rainmap(k, "soc"), expo=l[0])
    im = finish(bloom=.5, th=.80); scrim(im, top=360, bottom=520, a=.66); rise(im, t, k0 - .1, k1 - .3, 72, 40, "Los Angeles", "d", 132); rise(im, t, k1, 1e3, 72, 40, "The mountains behind LA", "d", 132); rise(im, t, k1 + .15, 1e3, 2488, 122, "wettest spot in each", "s", 48, IVORY, "r", 10); text(im, 2488, 122, "Tue 4 am to Fri 4 pm", "s", 48, IVORY, fade(t, k0 - .1, k1 - .3), "r"); w = cue("rain4", "wettest", .33) - .2
    for i, (x, c, (k, n), l) in enumerate(zip(X, C, MODELS, L)):
        m = (x[0] + x[1]) / 2; q = 1 - .24 * l[3]; text(im, m, 226, n, "b", 70, IVORY, (.7 + .3 * min(1, max(0, (l[0] - .55) / .4)) if l[3] < .01 else q), "m")
        for p, v, r, a, g in ((LA, val(k, *LA), fade(t, k0, k1 - .2, .35, .25), a1 + i * s1, l[1]), (spotof(k), peak(k), fade(t, w + i * .08, 1e9, .35), a2 + i * s2, l[2])):
            f = fade(t, a, k1 - .2 if p is LA else 1e9, .35, .25) * q; col = tuple(np.array(IVORY) * (1 - g) + np.array(GOLD) * g); s = 186 + 24 * g; n_ = v * float(out((t - a) / .75))
            if r > .01: e = P_(c, *p); ring(im, e[0], e[1], 15 + 4 * g, col, r)
            if f > .01: text(im, m + width(f"{v:.1f}″", "d", int(round(s * Q))) / Q / 2, 1006 - (s - 186) * .95, f"{n_:.1f}″", "d", s, col, f, "r"); text(im, m + width(f"{v * IN:.0f} mm", "s", int(round(46 * Q))) / Q / 2, 1200, f"{n_ * IN:.0f} mm", "s", 46, IVORY, f, "r")
    legend(im, 1010, 1264, 1, w=182, h=42, title=None, s=40); text(im, 980, 1256, "inches", "b", 42, IVORY, 1, "r"); credit(im, CRED()); return im
def rain(t):
    s2, s3 = b0("rain3") - .3, b0("rain4") - .3; return melt(t, [(0, lambda: rainone(t)), (s2 - .2, lambda: rainfive(t, s2, s3))])
def paint(name, k, L, g=.34, lights=.35, op=.80, dim=None):
    """areas painted on the real ground, on land only: (rings, colour) in order, the later on top, with a light edge"""
    def mk():
        B, w, h = RG[k]; G0, R0, l = ground(k, g, lights), hills(k), water(k); I = np.zeros((h, w), np.uint8); M_ = np.zeros((h, w), np.float32); e = np.zeros((h, w), np.float32); P = [(0, 0, 0)]
        for n, (R, col) in enumerate(L, 1): m = fill(R, B, w, h); P.append(col); I[m >= .5] = n; np.maximum(M_, m, out=M_); q = cv2.GaussianBlur(m, (0, 0), 1.6); e *= 1 - m; e += np.clip(q * (1 - q) * 4, 0, 1) * (m > 0)
        P = np.array(P, np.float32); z = np.empty_like(G0); I[(I == 0) & (M_ > 0)] = 1
        for q in slices(h): d = 1 - l[q].astype(np.float32); m = (M_[q] * d * op)[..., None]; o = G0[q] * (1 - m) + P[I[q]] * (.80 + .20 * R0[q].astype(np.float32)[..., None]) * m; f = (e[q] * d)[..., None] * .55; z[q] = np.clip(o * (1 - f) + 255 * f, 0, 255)
        return z
    return name, mk, k
BSN = ["Sacramento", "San Joaquin", "Russian", "Salinas", "Santa Ana"]
def bnum(k): r = js("basins_rain")[k]; v = [r[m] for m in ("Europe", "US", "UK", "Canada", "Official")]; return float(np.median(v)), min(v), max(v)
def bandof(v): return BAND[int(np.searchsorted(TH, v, "right"))]
def basins(t, a):
    B = js("basins"); c = path([(a - 1, -122.2, 37.3, 2020, 6, 0, 36, -.06, -.05), (Z_("basin") + 1, -121.85, 37.2, 1910, 8, 0, 36, -.06, -.05)], 1)(t); sj, sa = cue("basin1", "joaquin", .3) - .3, max(cue("basin1", "ana", .7) - .3, 0); mid = lambda u: mix(sj + 2.6, max(sa - 1.6, sj + 3), u); on = [fade(t, w, 1e9, .6) for w in (mid(0), sj, mid(.5), mid(1), sa)]; im = None
    n, mk, k = paint("basins", "west", [([np.array(B[b]["ring"])], bandof(bnum(b)[0])) for b in BSN], .42, .60, .92); base_ = ("west.420.6", lambda: ground("west", .42, .60), "west"); earth(c, *base_, night=.9, haze=.6, wipe=mix(.30, 1.02, float(ease((t - a - .4) / 1.8))) if t < a + 2.2 else -9, name2=n, make2=mk) if t < a + 2.2 else earth(c, n, mk, k, night=.9, haze=.6); outline(c, .75, .35)
    for b, f in zip(BSN, on): r = np.array(B[b]["ring"]); A_, B_ = xyz(r[:-1, 0], r[:-1, 1], .8), xyz(r[1:, 0], r[1:, 1], .8); [G.strips(c, A_, B_, C, C, np.full(len(A_), w), np.full(len(A_), w)) for C, w in ((np.tile(np.r_[lin((210, 246, 255)), 1.0 * f], (len(A_), 1)), .0040), (np.tile(np.r_[lin((90, 200, 255)), .28 * f], (len(A_), 1)), .0170))]
    im = finish(bloom=.75, th=.62); scrim(im, top=330, a=.5); head(im, t, a + .1, 1e3, "Averaged by river basin", "Tuesday 4 am to Friday 4 pm")
    for b, f, (lo, la, dx, dy, an, nm) in zip(BSN, on, ((-121.5, 40.9, 470, 20, "l", "Sacramento"), (-119.6, 37.55, 430, -20, "l", "San Joaquin"), (-123.0, 38.7, -430, -40, "r", "Russian River"), (-121.2, 36.1, -520, 60, "r", "Salinas"), (-117.4, 33.9, 240, -60, "l", "Santa Ana"))): v, l, h = bnum(b); mark(im, c, lo, la, f"{v:.1f}″", f"{nm}: {l:.1f} to {h:.1f}", f, dx, dy, IVORY, 150, an, 50)
    legend(im, 72, 1262, fade(t, a + .4), w=146, h=42, title=None, s=40); text(im, 1140, 1312, "inches", "b", 40, IVORY, fade(t, a + .4)); credit(im, "Middle of five forecasts, with the range. Basins: USGS. Runs of December 27"); return im
# ── the week of forecasts, as light over the city ──
def night_sea(t, a, z):
    """the dark Pacific with the coast alight down the right side: the ground the charts lie on"""
    c = path([(a - 1, -121.9, 36.3, 1720, 14, 24, 36, 1.26, -.02), (z + 1, -121.7, 36.0, 1640, 16, 21, 36, 1.26, -.02)], 1)(t); base(c, "west", .42, .85, night=1.0, haze=.8, expo=.60); outline(c, .9, .5); threads(c, silk(pt("2026-12-31T00:00"), .6, z - a + 1, 6000, (-150, -112, 24, 48), 240., 200, 70), t - a, .20, .0022); return finish(bloom=.95, th=.42)
def stroke(im, P, col, w, a=1.0):
    if a < .01 or len(P) < 2: return
    m = np.zeros((H, W), np.uint8); cv2.polylines(m, [np.round(np.asarray(P) * Q * 16).astype(np.int32)], False, 255, max(1, int(round(w * Q))), cv2.LINE_AA, 4); blend(im, m, col, a)
def upto(P, x): P = np.asarray(P, float); return P if x >= P[-1, 0] else np.concatenate([P[P[:, 0] <= x], [[x, np.interp(x, P[:, 0], P[:, 1])]]])
def glows(im, L, r=13):
    """lines with light round them: (points, colour, width, strength)"""
    q = np.zeros((H // 4, W // 4, 3), np.float32); any_ = False
    for P, col, w, a in L:
        if a > .01 and len(P) > 1: m = np.zeros((H // 4, W // 4), np.uint8); cv2.polylines(m, [np.round(np.asarray(P) * Q * 4).astype(np.int32)], False, 255, max(1, int(round(w * Q / 2.4))), cv2.LINE_AA, 4); c_ = m[..., None] / 255.0 * np.array(col, np.float32) * a; q = np.where(m[..., None] > 0, q * (1 - m[..., None] / 255.0 * a) + c_, q) if w > 5 else q + c_ * .035; any_ = True
    if any_: q = cv2.resize(cv2.GaussianBlur(q, (0, 0), r * Q / 4) + cv2.GaussianBlur(q, (0, 0), 3 * r * Q / 4) * .8, (W, H)); np.clip(im + q, 0, 255, out=q); im[:] = q.astype(np.uint8)
    for P, col, w, a in L: stroke(im, P, tuple(np.array(col) * .55 + 255 * .45), w, a)
def grids(im, x0, x1, y, ys, a):
    for v in ys: stroke(im, [(x0, y(v)), (x1, y(v))], IVORY, 2, .20 * a); text(im, x0 - 28, y(v) - 38, f"{v}″", "b", 58, IVORY, a, "r")
RT = lambda r: (np.datetime64(f"{r[:4]}-{r[4:6]}-{r[6:8]}T{r[8:10]}") - np.datetime64("2026-12-22T00")).astype("timedelta64[h]").astype(float)
@lru_cache(None)
def atla(): i, j = int(round((50 - LA[1]) * 4)), int(round((LA[0] + 128) * 4)); zp, zf = npz("past"), npz("gfspast"); return [str(r) for r in zp["runs"]], np.sort(zp["tp"][:, :, i, j] / IN, 1), [str(r) for r in zf["runs"]], zf["tp"][:, i, j] / IN
def week(t):
    a, m = S_("conv"), b0("conv3") - .3; im = night_sea(t, a, m); scrim(im, top=300, bottom=330, a=.55); R, V, R2, V2 = atla(); last = max(RT(R[-1]), RT(R2[-1])); X0, X1, Y0, Y1, top = 250, 2090, 330, 1180, 7.99; x = lambda r: X0 + 50 + (X1 - X0 - 50) * RT(r) / last; y = lambda v: Y1 - (Y1 - Y0) * np.asarray(v) / top; head(im, t, a + .1, m - .3, "Los Angeles: the forecast, day by day", "Rain expected, Tuesday to Friday", s=112); e = fade(t, a + .3); grids(im, X0, X1 + 40, y, (0, 2, 4, 6), e)
    for d, n in ((22, "Mon"), (23, "Tue"), (24, "Wed"), (25, "Thu"), (26, "Fri")): text(im, x(f"202612{d}12"), 1206, n, "b", 58, IVORY, e, "m")
    text(im, X1, 1206, "Now", "b", 62, GOLD, e, "m"); text(im, (X0 + X1) / 2, 1290, "when each forecast was made", "s", 48, IVORY, e, "m"); xr = np.array([x(r) for r in R]); xs = np.linspace(xr[0], xr[-1], 260); g = cue("conv1", "wind|week", .3) - .2; U = mix(xr[0], xr[-1], float(ease((t - g) / 3.2))); f = fade(t, g); am = cue("conv2", "american", .55) - .3; dn = 1 - .55 * fade(t, am)
    if f > .01: C = [Pc(xr, V[:, i])(xs) for i in range(51)]; L = [(upto(np.stack([xs, y(c)], 1), U), (90, 216, 236), 2.6, .50 * f * dn) for c in C[1:]]; d = fade(t, cue("conv2", "dry", .1) - .3); L += [(upto(np.stack([xs, y(C[25])], 1), U), AQUA, 13, f * dn), (np.stack([xs, y(C[0])], 1), GOLD, 11, d)]; glows(im, L); o = fade(t, cue("conv1", "middle", .7) - .2); text(im, 330, y(6.15), "European: 51 versions", "b", 64, AQUA, fade(t, cue("conv1", "european", .4) - .3)); ring(im, xr[-1], y(V[-1, 25]), 15, AQUA, o); text(im, X1 + 80, y(V[-1, 25]) - 40, f"{V[-1, 25]:.1f}″", "d", 124, AQUA, o); ring(im, xr[-1], y(V[-1, 0]), 15, GOLD, d); text(im, X1 + 80, y(V[-1, 0]) - 60, f"{V[-1, 0]:.1f}″", "d", 124, GOLD, d); text(im, xr[-1] - 40, y(V[-1, 0]) + 34, "the driest", "b", 60, GOLD, d, "r")
    if t > am: xg = np.array([x(r) for r in R2]); xf = np.linspace(xg[0], xg[-1], 300); P = np.stack([xf, y(Pc(xg, V2)(xf))], 1); en = max(b1("conv2") - 1.0 - am, 1.5); U2 = mix(xg[0] + 3, xg[-1], float(np.clip((t - am) / en, 0, 1))); p = upto(P, U2); glows(im, [(p, CORAL, 12, 1.0)]); ring(im, *p[-1], 18, CORAL, 1); text(im, 330, y(7.25), "American", "b", 64, CORAL, fade(t, am)); z = fade(t, am + en); text(im, X1 + 80, min(y(V2[-1]) - 130, y(V[-1, 25]) - 190), f"{V2[-1]:.1f}″", "d", 124, CORAL, z)
    credit(im, f"ECMWF ensemble and GFS, runs of December 21 to 27. City lights: NASA"); return im
def chance3(t):
    m = b0("conv3") - .3; X = panes(3); clear(); n = len(npz("past")["runs"]) - 1; K = (("p0", "Monday"), ("p6", "Thursday"), (f"p{n}", "Now"))
    for i, (x, (k, _)) in enumerate(zip(X, K)): e = float(ease((t - m - .1 - i * .7) / .6)); c = window_cam(x, -119.9, 37.05 , 2560 - 14 * (t - m), 0, 0, 32, -.27); view(x, c, (f"c{k}", lambda k=k: banded(k, "west", CH_T, CH_C), "west"), expo=.12 + .88 * e)
    im = finish(bloom=.5, th=.8); scrim(im, top=400, bottom=330, a=.7); head(im, t, m, 1e3, "Chance of 4 inches or more", None, s=120)
    for i, (x, (_, l)) in enumerate(zip(X, K)): text(im, (x[0] + x[1]) / 2, 200, l, "d", 104, GOLD if i == 2 else IVORY, fade(t, m + i * .7), "m")
    legend(im, 830, 1262, fade(t, m + .4), CH_N, CH_C, 250, 42, None, s=44); credit(im, "ECMWF ensemble, 51 forecasts each time"); return im
def conv(t): return melt(t, [(0, lambda: week(t)), (b0("conv3") - .5, lambda: chance3(t))])
# ── three doubts ──
def pick():
    """the one that rains hardest on Big Sur and least on the city, and the other way about"""
    b, l = (np.array([val(f"m{i}", *p) for i in range(51)]) for p in (BIG, LA)); s = np.argsort(b / b.std() - l / l.std()); return int(s[-1]), int(s[0])
STALL, MOVE = json.loads(os.environ["UTJ_PAIR"]) if "UTJ_PAIR" in os.environ else pick()
def unc1(t):
    a, p = S_("unc"), b0("unc2") - .3; X = panes(2); clear()
    for x, k, w0 in zip(X, (STALL, MOVE), (a + .2, cue("unc1", "other", .72) - .3)): c = window_cam(x, -121.05, 36.0, 1560 - 6 * (t - a), 0, 0, 32, .05); view(x, c, rainmap(f"m{k}", "west"), expo=.16 + .84 * float(ease((t - w0) / .8)))
    im = finish(bloom=.5, th=.8); scrim(im, top=430, bottom=290, a=.7); head(im, t, a + .1, 1e3, "1. Does it stall?", None); text(im, 2488, 122, "Two of the 51 forecasts, made at the same moment", "s", 46, IVORY, fade(t, a + .3), "r")
    for x, k, n, w0 in zip(X, (STALL, MOVE), ("It parks", "It moves on"), (cue("unc1", "one", .45) - .2, cue("unc1", "other", .72) - .2)):
        c = window_cam(x, -121.05, 36.0, 1560 - 6 * (t - a), 0, 0, 32, .05); f = fade(t, w0); text(im, x[0] + 72, 240, n, "d", 130, GOLD, f)
        for pl, nm, dx, dy in ((BIG, "Big Sur", -210, 10), (LA, "Los Angeles", -330, 0)): mark(im, c, *pl, f"{val(f'm{k}', *pl):.1f}″", nm, f, dx, dy, IVORY, 140, "r", 54)
    legend(im, 1010, 1264, 1, w=182, h=42, title=None, s=40); text(im, 980, 1256, "inches", "b", 42, IVORY, 1, "r"); credit(im, f"ECMWF ensemble, run of {RZ}"); return im
def unc2(t):
    p, q = b0("unc2") - .3, b0("unc3") - .3; im = night_sea(t, p, q); scrim(im, top=300, bottom=330, a=.55); head(im, t, p + .1, 1e3, "2. When does it peak?", "Rain adding up in Los Angeles, 51 forecasts"); E_ = npz("ens"); i, j = int(round((50 - LA[1]) * 4)), int(round((LA[0] + 128) * 4)); h0, h1 = hr("2026-12-29T12:00"), hr("2027-01-02T00:00"); s = (E_["steps"] >= h0) & (E_["steps"] <= h1); T = E_["steps"][s]; V = E_["tp"][:, s, i, j] / IN; V = V - V[:, :1]; top = 7.4; X0, X1, Y0, Y1 = 250, 2010, 330, 1180; x = lambda h: X0 + (X1 - X0) * (h - h0) / (h1 - h0); y = lambda v: Y1 - (Y1 - Y0) * np.asarray(v) / top; f = fade(t, p + .2); grids(im, X0, X1, y, (0, 2, 4, 6), f); hh = np.linspace(h0, h1, 240); C = [Pc(T, v)(hh) for v in V]; hl = np.array([np.interp(.5, c / c[-1], hh) for c in C]); o = np.argsort(hl); U = mix(X0 + 3, X1, float(ease((t - p - .2) / 2.4)))
    for d, n in (("2026-12-29", "Tue"), ("2026-12-30", "Wed"), ("2026-12-31", "Thu"), ("2027-01-01", "Fri")): text(im, min(x(pt(d + "T12:00")), X1 - 40), 1210, n, "b", 62, IVORY, f, "m"); stroke(im, [(x(pt(d + "T00:00")), Y0), (x(pt(d + "T00:00")), Y1)], IVORY, 2, .22 * f if x(pt(d + "T00:00")) > X0 else 0)
    L = [(upto(np.stack([x(hh), y(c)], 1), U), (90, 206, 236), 3, .42) for c in C]; M_ = []
    for n0, w0, col in ((o[5], cue("unc2", "half", .4) - .3, AQUA), (o[45], cue("unc2", "friday|dawn", .8) - .8, CORAL)): c = C[n0]; e = fade(t, w0); L.append((upto(np.stack([x(hh), y(c)], 1), mix(X0 + 3, X1, float(ease((t - w0) / 1.3)))), col, 13, e)); M_.append((n0, w0, col))
    glows(im, L)
    for k, (n0, w0, col) in enumerate(M_): r = fade(t, w0 + .8); w, _, z = clock(hl[n0]); ring(im, x(hl[n0]), y(C[n0][-1] / 2), 19, IVORY, r); lx, ly, an = (x(hl[n0]) - 50, y(C[n0][-1] / 2) - 230, "r") if k == 0 else (2060, y(C[n0][-1]) - 60, "l"); text(im, lx, ly, "Half down by", "s", 58, IVORY, r, an); text(im, lx, ly + 62, f"{w[:3]} {z}", "d", 108, col, r, an)
    credit(im, f"ECMWF ensemble, run of {RZ}. City lights: NASA"); return im
def snowmap():
    k = "west"; B, w, h = RG[k]; E_ = npz("ens"); i0, i1 = (list(E_["steps"]).index(int(hr(x))) for x in ("2026-12-29T12:00", "2027-01-02T00:00")); tp, sf = (cv2.GaussianBlur((E_[q][:, i1] - E_[q][:, i0]).mean(0) / IN, (0, 0), .7) for q in ("tp", "sf")); X, Y = np.meshgrid(np.linspace(B[0], B[2], w, np.float32), np.linspace(B[3], B[1], h, np.float32)); S2 = lambda F: cv2.remap(F.astype(np.float32), ((X + 128) / .25).astype(np.float32), ((50 - Y) / .25).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); st = lambda v, a, b: (lambda q: q * q * (3 - 2 * q))(np.clip((v - a) / (b - a), 0, 1)); T_, F_ = S2(tp), S2(sf / np.maximum(tp, .05)); G0, R0, l = ground(k, .42, .8), hills(k), water(k); z = np.empty_like(G0)
    for q in slices(h): d, r = 1 - l[q].astype(np.float32), R0[q].astype(np.float32)[..., None]; t_, f_ = T_[q], F_[q]; a = (st(t_, 1.45, 1.6) * (1 - st(f_, .485, .515)) * d * .74)[..., None]; o = G0[q] * (1 - a) + np.array((28, 118, 226), np.float32) * (.7 + .3 * r) * a; a = (st(t_ * f_, .95, 1.05) * st(f_, .485, .515) * d * .96)[..., None]; z[q] = np.clip(o * (1 - a) + np.minimum(np.array((240, 247, 255), np.float32) * (.62 + .38 * r), 255) * a, 0, 255)
    return z
def unc3(t):
    q, z = b0("unc3") - .3, Z_("unc"); c = path([(q - 1, -121.6, 38.2, 1500, 30, 18, 36, .34, -.02), (z + 1, -120.9, 37.4, 1330, 32, 24, 36, .34, -.02)], 1.2)(t); f = float(ease((t - q - .2) / 1.4)); earth(c, "west0.420.8", lambda: ground("west", .42, .8), "west", night=1.0, haze=.9, wipe=mix(.30, 1.02, f) if f < 1 else -9, name2="snow", make2=snowmap) if f < 1 else earth(c, "snow", snowmap, "west", night=1.0, haze=.9); outline(c, .8, .5); im = finish(bloom=.7, th=.72); scrim(im, left=1250, a=.55); head(im, t, q + .1, 1e3, "3. Rain, or snow?", None, s=140); y = 300
    for w0, col, n, s in ((cue("unc3", "snow", .1) - .2, SNOW, "White: snow", "the north and the high Sierra"), (cue("unc3", "rain", .7) - .5, (110, 190, 255), "Blue: rain", "it runs straight off")): rise(im, t, w0, 1e3, 90, y, n, "d", 124, col); rise(im, t, w0 + .15, 1e3, 96, y + 156, s, "s", 58, IVORY, by=12); y += 300
    w0 = cue("unc3", "seven", .45) - .3; rise(im, t, w0, 1e3, 90, 930, "7 ft or more", "d", 150, GOLD); rise(im, t, w0 + .15, 1e3, 96, 1118, "Donner Pass: about 80% likely", "s", 58, IVORY, by=12); pin(im, c, *DON, "Donner Pass", fade(t, w0), "l", 54, GOLD, r=14); pin(im, c, *LA, "Los Angeles", fade(t, q + .5), "l", 54); pin(im, c, *SF, "San Francisco", fade(t, q + .5), "r", 54); credit(im, f"ECMWF ensemble average, run of {RZ}. Donner Pass: National Weather Service"); return im
def unc(t): return melt(t, [(0, lambda: unc1(t)), (b0("unc2") - .5, lambda: unc2(t)), (b0("unc3") - .5, lambda: unc3(t))])
# ── before ──
def hist1(t):
    a = S_("hist"); c = path([(a - 1, -122.4, 37.4, 2020, 6, 0, 36, .52, -.02), (a + 13, -122.0, 37.3, 1930, 8, 0, 36, .52, -.02)], 1)(t); im = lit(c, rainmap("y1997", "west")); scrim(im, left=1300, a=.55); rise(im, t, a + .2, 1e3, 90, 80, "New Year 1997", "d", 170, GOLD); rise(im, t, cue("hist1", "warm", .3) - .3, 1e3, 98, 300, "Warm rain, on deep snow", "s", 66); g = cue("hist1", "hundred|100", .65) - .4; rise(im, t, g, 1e3, 84, 520, "100,000+", "d", 280, IVORY); rise(im, t, g + .2, 1e3, 98, 866, "people had to leave their homes", "s", 66, by=12); legend(im, 72, 1262, fade(t, a + .4), w=146, h=42, title=None, s=40); text(im, 1140, 1312, "inches", "b", 40, IVORY, fade(t, a + .4)); credit(im, "Measured, Dec 26 to Jan 3: NOAA CPC. Evacuations: NOAA CNRFC"); return im
def hist2(t):
    m = b0("hist2") - .3; X = panes(3); clear(); K = (("y2024", "February 2024", 8.51, "three days, measured", cue("hist2", "eight", .25) - .3, m), ("ecm", "This storm", None, "forecast, roughly", cue("hist2", "forecast", .55) - .4, cue("hist2", "forecast", .55) - .6), ("dec2026", "December 1", 3.81, "two days, measured", cue("hist2", "month|weeks", .7) - 1.4, cue("hist2", "month|weeks", .7) - 1.6)); v0 = float(np.median([val(k, *LA) for k, _ in MODELS])); C = [window_cam(x, -118.45, 34.35, 900 - 3 * (t - m), 0, 0, 32, -.04) for x in X]
    for x, c, k in zip(X, C, K): view(x, c, rainmap(k[0], "soc"), expo=.14 + .86 * float(ease((t - k[5]) / .7)))
    im = finish(bloom=.5, th=.8); scrim(im, top=420, bottom=560, a=.72); head(im, t, m, 1e3, "Downtown Los Angeles", None, s=120)
    for x, c, k in zip(X, C, K): u = (x[0] + x[1]) / 2; e, f = fade(t, k[5]), fade(t, k[4]); text(im, u, 218, k[1], "d", 96, GOLD if k[0] == "ecm" else IVORY, e, "m"); q = P_(c, *LA); ring(im, q[0], q[1], 16, IVORY, e); g = float(out((t - k[4]) / 1.1)); text(im, u, 880, f"{v0 * g:.0f}″" if k[2] is None else f"{k[2] * g:.1f}″", "d", 270, GOLD if k[0] == "ecm" else IVORY, f, "m"); text(im, u, 1168, k[3], "s", 52, IVORY, f, "m")
    legend(im, 1010, 1264, 1, w=182, h=42, title=None, s=40); text(im, 980, 1256, "inches", "b", 42, IVORY, 1, "r"); credit(im, "Totals: NWS, CW3E. Maps, smoother: NOAA CPC, ECMWF"); return im
def hist(t): return melt(t, [(0, lambda: hist1(t)), (b0("hist2") - .5, lambda: hist2(t))])
# ── how serious ──
ARC = [(90, 180, 255), (90, 226, 190), (255, 226, 90), (255, 140, 50), (240, 50, 90)]
def grade(s):
    b = i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] >= 250: j += 1
        if j > i: x, d = s[i:j].max(), (j - i) * 3; b = max(b, 1 + (x >= 500) + (x >= 750) + (x >= 1000) + (x >= 1250) - (d < 24) + (d >= 48))
        i = max(j, i + 1)
    return int(np.clip(b, 0, 5))
@lru_cache(None)
def shore():
    from scipy.ndimage import median_filter
    q = np.array([(-124.2, 42), (-124.4, 40.4), (-123.8, 39.3), (-123, 38.2), (-122.5, 37.5), (-121.9, 36.6), (-121.3, 35.7), (-120.65, 34.6), (-119.6, 34.4), (-118.5, 34.0), (-117.9, 33.6), (-117.1, 32.6)]); u = np.linspace(0, 11, 56); P = np.stack([np.interp(u, range(12), q[:, i]) for i in range(2)], 1); i0 = int(hr("2026-12-29T00:00") / 3); I = ivt_()[i0:i0 + 32]; return P, median_filter(np.array([grade(I[:, int(round((90 - b) * 2)), int(round((a - .3 + 180) * 2))]) for a, b in P]), 5)
@lru_cache(None)
def edge():
    """the outer coast of California in short pieces, each with the nearest step of the scale"""
    L = max((np.asarray(q, float) for q in npz("x/geo")["c10"] if len(q) > 50 and np.any((np.abs(np.asarray(q, float)[:, 0] + 121.9) < .5) & (np.abs(np.asarray(q, float)[:, 1] - 36.6) < .5))), key=len); P, _ = shore(); L = cv2.approxPolyDP(np.asarray(L, np.float32)[:, None], .045, False)[:, 0].astype(float); L = np.stack([gaussian_filter1d(np.interp(np.linspace(0, len(L) - 1, len(L) * 12), np.arange(len(L)), L[:, i]), 9) for i in (0, 1)], 1); a, b = L[:-1], L[1:]; k = (a[:, 1] > 32.5) & (a[:, 1] < 42.05) & (a[:, 0] > -125) & (a[:, 0] < -117) & (np.hypot(*(b - a).T) < .5) & ~((a[:, 1] > 37.45) & (a[:, 1] < 38.4) & (a[:, 0] > -122.42)); a, b = a[k], b[k]; n = np.argmin(((a[:, None] - P[None]) ** 2).sum(-1), 1); return xyz(a[:, 0], a[:, 1], 1), xyz(b[:, 0], b[:, 1], 1), a[:, 1], n
def rows(im, t, L, x=96, y0=470, dy=160, big=120):
    for i, (n, col, a, bold) in enumerate(L):
        y = y0 + i * dy; m = np.zeros((H, W), np.uint8); cv2.rectangle(m, (int(x * Q), int(y * Q)), (int((x + big) * Q), int((y + big) * Q)), 255, -1); blend(im, m, col, a); text(im, x + big / 2, y + 2, n[0], "d", big * .77, (12, 24, 46), a, "m", shadow=0); text(im, x + big + 40, y + big * .18, n[1], "b" if bold else "s", 68, IVORY, a * (1 if bold else .8))
def WC(t): a, z = S_("warn"), Z_("warn"); return path([(a - 1, -122.5, 37.4, 2020, 8, 0, 36, .50, -.02), (z + 1, -122.0, 37.3, 1880, 8, 0, 36, .50, -.02)], 1)(t)
def warn1(t):
    a = S_("warn"); c = WC(t); h0 = pt("2026-12-30T10:00"); base(c, "west", .45, .95, night=1.0); outline(c, .8); P, g = shore(); A, B, y, n = edge(); C = np.array([lin(ARC[max(v, 1) - 1]) for v in g])[n]; k = 42.2 - 10 * float(ease((t - a - .3) / 1.8)); f = np.clip((y - k) / .4, 0, 1)
    if f.max() > 0:
        for w, q in ((.0210, 1.0), (.0520, .30), (.1200, .08)): D = np.c_[C, q * f]; G.strips(c, A, B, D, D, np.full(len(A), w), np.full(len(A), w))
    threads(c, silk(h0, .35, b1("warn1") - a + 3, 5000, (-150, -110, 26, 48), 220.), t - a, .34, .0021); im = finish(bloom=.8, th=.6); scrim(im, left=1250, a=.45); f = fade(t, a + .3); rise(im, t, a + .15, 1e3, 90, 80, "How strong?", "d", 170, GOLD); text(im, 98, 306, "Atmospheric river scale, our estimate", "s", 56, IVORY, f); hi = sorted(set(int(v) for v in np.unique(g) if (g == v).mean() > .03)); rows(im, t, [((str(i + 1), n), ARC[i], f * (1 if i + 1 in hi else .6), i + 1 in hi) for i, n in enumerate(("Weak", "Moderate", "Strong", "Extreme", "Exceptional"))]); pin(im, c, *SF, "San Francisco", f, "r", 54); pin(im, c, *LA, "Los Angeles", f, "r", 54); credit(im, f"Our estimate from ECMWF, run of {RZ}. Models differ by about one step. Scale: Ralph 2019"); return im
def rings(g): return [np.array(r, float) for P in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]] if g["type"] == "Polygon" else [x for q in g["geometries"] for x in (q["coordinates"] if q["type"] == "MultiPolygon" else [q["coordinates"]])]) for r in P[:1]]
EK = {"Mar": (66, 150, 120), "Sli": (250, 220, 80), "Mod": (240, 60, 60), "Hig": (236, 70, 210)}
def warn2(t):
    p = b0("warn2") - .3; c = WC(t); d = js("ero"); w = max(cue("warn2", "third|moderate", .4), b0("warn2") + 3.4)
    def one(n): return lit(c, paint("ero" + n, "west", [(rings(x["geometry"]), EK[x["properties"]["OUTLOOK"][:3]]) for x in sorted(d[n]["features"], key=lambda x: x["properties"]["dn"])], .34, .5, .82), .8, .5)
    im = melt(t, [(0, lambda: one("4")), (w, lambda: one("5"))]); scrim(im, left=1250, a=.5); f = fade(t, p); g = float(ease((t - w) / .5)); rise(im, t, p + .1, 1e3, 90, 80, "Flash flood risk", "d", 170, GOLD); text(im, 96, 300, "Wednesday, Dec 30", "d", 92, IVORY, f * (1 - g)); text(im, 96, 300, "Thursday, Dec 31", "d", 92, IVORY, f * g); rows(im, t, [((n[0], n[1:]), post(EK[k]), f * (1 if k == "Mod" else .8), k == "Mod") for n, k in (("4High", "Hig"), ("3Moderate", "Mod"), ("2Slight", "Sli"), ("1Marginal", "Mar"))], y0=500); pin(im, c, *SF, "San Francisco", f, "l", 54); pin(im, c, *LA, "Los Angeles", f, "l", 54); credit(im, "NOAA Weather Prediction Center, issued early December 27"); return im
WK = {"Flood Watch": (60, 150, 255), "High Wind Watch": (250, 180, 50), "Coastal Flood Watch": (60, 230, 200), "Winter Storm Watch": (236, 240, 255)}
def warn3(t):
    q = b0("warn3") - .3; c = WC(t); d = js("alerts"); W_ = [("Flood Watch", max(cue("warn3", "flood", .1) - .5, q + .1), "Flood watch", "Tuesday afternoon into Saturday"), ("High Wind Watch", cue("warn3", "wind", .5) - .5, "High wind watch", "Tuesday to Wednesday"), ("Coastal Flood Watch", cue("warn3", "coastal", .72) - .4, "Coastal flood watch", "Tuesday evening to Friday")]
    said = " ".join(w[2].lower() for w in BT["warn3"]["words"]); W_ = [w for w in W_ if "watch" not in said or w[0] == "Flood Watch" or w[0].split()[0].lower() in said]; W_ = sorted(W_ + ([("Winter Storm Watch", cue("warn3", "winter|snow", .3) - .4, "Winter storm watch", "Tuesday to Saturday, the mountains")] if "winter" in said or "snow" in said or "watch" not in said else []), key=lambda x: x[1]); names = [w[0] for w in W_]; tex = lambda ev: (lambda up: lit(c, paint("+".join(up), "west", [([r for x in d["alerts"] if x["event"] == e for s in x["zones"] for r in rings(d["zones"][s]["geo"])], WK[e]) for e in up], .40, .7, .80), .8, .5))(names[:names.index(ev) + 1])
    im = melt(t, [(0, lambda: lit(c, ("west.40.7", lambda: ground("west", .40, .7), "west"), .8, .5))] + [(w0, lambda ev=ev: tex(ev)) for ev, w0, _, _ in W_]); scrim(im, left=1250, a=.5); rise(im, t, q + .1, 1e3, 90, 80, "Watches in force", "d", 170, GOLD); r = str(d["read"]); h = np.datetime64(r.replace("Z", "")) - np.timedelta64(8, "h"); hh = int(str(h)[11:13]); text(im, 98, 296, f"Sunday, December 27, {(hh - 1) % 12 + 1}:{str(h)[14:16]} {'pm' if hh > 11 else 'am'} Pacific", "s", 54, IVORY, fade(t, q)); dy = {4: 215, 3: 260}.get(len(W_), 300)
    for i, (ev, w0, n, s) in enumerate(W_): last = i + 1 < len(W_) and t > W_[i + 1][1]; k = .9 if last else 1; y = 440 + i * dy; rise_ = 24 * (1 - float(out((t - w0) / .8))); text(im, 96, y, n, "d", 100, post(WK[ev]), fade(t, w0) * k, "l", 0, rise_); text(im, 100, y + 124, s, "s", 56, IVORY, fade(t, w0 + .15) * k, "l", 0, rise_)
    pin(im, c, *SF, "San Francisco", fade(t, q), "l", 54); pin(im, c, *LA, "Los Angeles", fade(t, q), "l", 54); credit(im, "National Weather Service"); return im
def warn(t): return melt(t, [(0, lambda: warn1(t)), (b0("warn2") - .5, lambda: warn2(t)), (b0("warn3") - .5, lambda: warn3(t))])
# ── seen from space; the days; the machine behind it; the end ──
@lru_cache(None)
def frames(): f = sorted(glob.glob(f"{DATA}/goes/g_*.webp")); return f, [np.datetime64(f"2026-{os.path.basename(x)[2:4]}-{os.path.basename(x)[4:6]}T{os.path.basename(x)[6:8]}:{os.path.basename(x)[8:10]}") for x in f]
@lru_cache(None)
def lift(): m = np.array([np.percentile(cv2.imread(x, 0)[::12, ::12], 60) for x in frames()[0]]); return gaussian_filter1d(np.interp(m, [18, 90], [1.75, 1.02]), 8, mode="nearest")
RG["goes"] = ((-178, 12, -106, 60), 0, 0); GOT = [None]
def sat(t):
    """real pictures, one every ten minutes, never merged"""
    a, z = S_("sat"), Z_("sat"); f, T = frames(); i = int(np.clip(14 + np.floor((t - a) * 10 + 1e-6), 0, len(f) - 1)); w = cue("sat1", "next", .72) - .3; c = path([(a - 1, -136, 43.5, 4300, 26, 6, 38, .20, .02), (w, -138, 43.0, 3900, 30, 2, 38, .16, .02), (z + 1, -146, 40, 4400, 30, -6, 38, .10, .02)], 1.2)(t)
    if GOT[0] != i: G.texture("goes", cv2.imread(f[i])[..., ::-1].copy()); GOT[0] = i
    G.T["sat"] = G.T["goes"]; G.fb.scissor = None; G.earth(c, bb=RG["goes"][0], relief=0, sunk=0, haze=1.0, world=1.0, night=1.2, steps=2, gain=float(lift()[i])); outline(c, 1.15); im = finish(bloom=.45, th=.82, vig=.2); scrim(im, bottom=620, a=.8); scrim(im, top=380, a=.5)
    d = T[i] - np.timedelta64(480, "m"); s = str(d); q = int(s[11:13]); head(im, t, a + .2, 1e3, "The real Pacific", "A real picture every ten minutes"); text(im, 2488, 78, f"Dec {int(s[8:10])}, {(q - 1) % 12 + 1} {'pm' if q > 11 else 'am'}", "d", 96, IVORY, fade(t, a + .3), "r"); h = float((T[i] - np.datetime64("2026-12-26T12:00")) / np.timedelta64(1, "h")); lo, la = np.interp(h, [0, 6, 12, 18], [-133, -132.5, -131.5, -131.5]), np.interp(h, [0, 6, 12, 18], [47.5, 49.5, 52, 53.5]); g = fade(t, cue("sat1", "swirl", .3) - .3, w, .5); th = np.linspace(0, 2 * np.pi, 90); r = mix(6.2, 4.6, float(out((t - cue("sat1", "swirl", .3) + .3) / .9))); xy, ok = c.project(xyz(lo + r / np.cos(np.radians(la)) * np.cos(th), la + r * np.sin(th)), 2560, 1440); glows(im, [(xy, GOLD, 7, g)]) if ok.all() and g > .01 else None
    b = cue("sat1", "bomb", .6) - .3; rise(im, t, b, w, 72, 1040, "“Bomb cyclone”", "d", 170, GOLD); rise(im, t, b + .15, w, 80, 1252, "955 mb on Saturday morning, off the coast", "s", 56, IVORY, by=12); rise(im, t, w + .3, 1e3, 72, 1080, "And more behind it", "d", 170, GOLD); credit(im, "Pictures: NOAA GOES-18. Pressure: ECMWF analysis"); return im
@lru_cache(1)
def silk_when(X, Y, a, secs): return Air(main_("iu") / 13, main_("iv") / 13, 90 - np.arange(361) * .5, -180 + np.arange(720) * .5, D3, lambda k: float(np.interp(a + k / 60, X, Y)), int(secs * 60) + 60, n=11000, life=170, trail=60, reach=300., box=(-156, -108, 22, 52), seed=5, height=9)
def when(t):
    a, z = S_("when"), Z_("when"); k1, k2, k3, k4 = cue("when1", "tuesday", .15) - .2, cue("when1", "francisco", .3) - .2, cue("when1", "slides", .45) - .1, cue("when1", "heaviest", .75); kb = max(cue("when1", "barbara", .6), k3 + 2.0); k4 = max(k4, kb + 1.5); K = [(a, pt("2026-12-29T00:00")), (k1, pt("2026-12-29T10:00")), (k1 + 1.4, pt("2026-12-29T12:30")), (k2 + .6, pt("2026-12-29T16:00")), (k3 + .5, pt("2026-12-30T00:00")), (kb + .6, pt("2026-12-31T21:00")), (k4 + .6, pt("2027-01-01T06:00")), (z, pt("2027-01-01T12:00"))]; X_ = np.arange(a - 4, z + 4, 1 / 30); KH = gaussian_filter1d(np.interp(X_, *zip(*K)), 14); h = float(np.interp(t, X_, KH))
    c = path([(a - 1, -127, 39.8, 3000, 22, 4, 36, .20, .02), (k2, -124.6, 38.6, 2150, 28, 10, 36, .22, .0), (z + 1, -121.2, 35.4, 1650, 32, 16, 36, .26, .02)], 1.2)(t); base(c); outline(c); mist(c, h, .5); threads(c, silk_when(tuple(X_), tuple(KH), a, z - a + 1), t - a, mix(.62, .40, float(ease((t - k3) / 4))), .0022); im = finish(bloom=.95, th=.46, vig=.22); scrim(im, top=360, a=.35); d, m, q = clock(h); text(im, 72, 50, d, "d", 170, IVORY, fade(t, a + .2)); text(im, 80, 256, f"{m}, {q} Pacific time", "s", 58, IVORY, fade(t, a + .2)); f = at3(ivt_(), h); lit_ = lambda p: float(np.clip((f[int(round((90 - p[1]) * 2)), int(round((p[0] - .6 + 180) * 2))] - 220) / 160, 0, 1))
    for p, n in ((EUR, "Eureka"), (SF, "San Francisco"), (SB, "Santa Barbara"), (LA, "Los Angeles")): u = lit_(p); pin(im, c, *p, n, fade(t, a + .5), "l" if n[:5] == "Santa" else "r", 62, tuple(np.array(IVORY) * (1 - u) + np.array(GOLD) * u), r=13)
    rise(im, t, k4 - .4, 1e3, 72, 1000, "Heaviest rain", "d", 140, GOLD); rise(im, t, k4 - .15, 1e3, 72, 1150, "in the south", "d", 140, GOLD); credit(im, EC); return im
@lru_cache(4)
def iso(h):
    p = cv2.GaussianBlur(at3(main_("msl"), h), (0, 0), 1.3); g = contourpy.contour_generator(-180 + np.arange(p.shape[1]) * .5, 72 - np.arange(p.shape[0]) * .5, p); return p, [(v, [l for l in g.lines(v) if len(l) > 24]) for v in range(952, 1045, 6)]
def low(t):
    """equal-pressure lines as rings of light, the river squeezed between"""
    a, z = S_("low"), Z_("low"); h = float(np.round(pt("2026-12-29T22:00") / 3) * 3); g = float(ease((t - cue("low1", "squeezed", .6) + .4) / 1.2)); c = path([(a - 1, -147, 40, 7400, 18, -4, 38, .06, -.06), (z + 1, -143, 39.5, 6300, 22, 0, 38, .06, -.06)], 1)(t); base(c, near=float(ease((np.log(6400) - np.log(c.dist)) / .9)), night=1.4); outline(c); mist(c, h, .20 + .45 * g); p, L = iso(h); e = fade(t, a + .2, 1e9, 1.0)
    for v, R in L:
        for l in R: A, B = xyz(l[:-1, 0], l[:-1, 1], 6), xyz(l[1:, 0], l[1:, 1], 6); col = lin((235, 244, 255) if v < 1012 else (255, 224, 160)); [G.strips(c, A, B, C, C, np.full(len(A), w), np.full(len(A), w)) for C, w in ((np.tile(np.r_[col, .80 * e], (len(A), 1)), .0036), (np.tile(np.r_[col, .10 * e], (len(A), 1)), .0160))]
    threads(c, silk(h, .02, z - a + 1, 12000, (-180, -105, 14, 62), 330.), t - a, .30 + .55 * g); im = finish(bloom=.85, th=.5, vig=.22); scrim(im, top=360, a=.45); la, lo = 72 - np.arange(p.shape[0]) * .5, -180 + np.arange(p.shape[1]) * .5
    for tag, fn, box, col, w0 in (("L", np.argmin, (-160, -122, 42, 60), (180, 224, 255), cue("low1", "low", .15) - .2), ("H", np.argmax, (-178, -140, 24, 42), GOLD, cue("low1", "high", .45) - .4)): m = (la[:, None] > box[2]) & (la[:, None] < box[3]) & (lo[None] > box[0]) & (lo[None] < box[1]); i, j = np.unravel_index(fn(np.where(m, p, 9e3 if tag == "L" else 0)), p.shape); x, y, ok = P_(c, lo[j], la[i]); f = fade(t, w0); text(im, x, y - 190, tag, "d", 280, col, f, "m", shadow=2.2); text(im, x, y + 110, f"{p[i, j]:.0f} mb", "b", 66, IVORY, f, "m", shadow=2.2)
    d, m, q = clock(h); head(im, t, a + .2, 1e3, "What’s aiming it", f"{d}, {m}, {q}. Lines join equal pressure"); pin(im, c, *SF, "San Francisco", e, "r", 54); credit(im, EC); return im
def end(t):
    a, m, z = S_("end"), b0("end2") - .3, Z_("end"); h0, per = pt("2026-12-31T06:00"), .5; c = path([(a - 1, -124.5, 36.4, 2300, 32, 14, 36, .34, .0), (m - 1.2, -123.5, 35.6, 2100, 34, 18, 36, .34, .0), (m + 3.0, -139, 32, 7000, 20, -4, 38, .32, .0), (z + 2, -146, 30, 9000, 14, -10, 38, .32, .02)], 1.0)(t); base(c, near=float(ease((np.log(6400) - np.log(c.dist)) / .9)), night=1.6, haze=1.1); outline(c); mist(c, h0 + per * (t - a), .55); threads(c, silk(h0, per, z - a + 1, 15000, (-180, -106, 16, 56), seed=8), t - a, .85, .0023, 13, 84); im = finish(bloom=.95, th=.45, vig=.25); w = cue("end1", "latest", .65) - .4
    rise(im, t, cue("end1", "stalls", .35) - .5, w, 90, 90, "Slower: more rain", "d", 150, GOLD); rise(im, t, cue("end1", "hurries", .5) - .4, w, 90, 270, "Faster: less", "d", 150, AQUA); rise(im, t, w + .3, m, 90, 90, "weather.gov", "d", 230, IVORY); f = fade(t, m + 1.2); text(im, 90, 430, "Where will", "d", 250, IVORY, f, shadow=1.8); text(im, 90, 710, "it stop?", "d", 250, IVORY, f, shadow=1.8); credit(im, EC); u = float(ease((t - z + 1.6) / 1.4)); return (im * (1 - u)).astype(np.uint8) if u > 0 else im
def cover(k):
    """the first picture anybody sees: California huge and lit, the river pouring in, a few huge words"""
    h = pt("2026-12-29T18:00")
    if k == "a": c, box = Cam(-123.4, 36.3, 1950, 26, 12, 36, (.50, .0)), (-160, -108, 20, 50)
    else: c, box = Cam(-135, 34.5, 5000, 26, -4, 38, (.16, -.30)), (-180, -106, 15, 56)
    base(c, near=1.0 if k == "a" else float(ease((np.log(6400) - np.log(c.dist)) / .9)), g=.42, night=1.9, haze=1.1); outline(c, 1.0, 1.0); mist(c, h, .45); threads(c, silk(h, .05, 4, 24000, box, 360., 230, 110), 3.5, .34 if k == "a" else .46, .0028); im = finish(bloom=1.0, th=.46, vig=.2, sat=1.2)
    for j, (w, z, col) in enumerate((("River", 400, IVORY), ("in the sky", 236, IVORY)) if k == "a" else (("Heading for", 230, IVORY), ("California", 330, GOLD))): text(im, 84, (90, 510)[j] if k == "a" else (30, 270)[j], w, "d", z, col, 1, shadow=2.2)
    return im
SCN = dict(hook=hook, sat=sat, when=when, low=low, rain=rain, basin=lambda t: basins(t, S_("basin")), conv=conv, unc=unc, hist=hist, warn=warn, end=end)
def frame(t):
    n = [s["scene"] for s in TM["scenes"]]
    for x, y in zip(TM["scenes"], TM["scenes"][1:]):             # one picture melts into the next
        u = (t - y["start"]) / .5 + .5
        if 0 < u < 1: u = float(ease(u)); return np.clip(SCN[x["scene"]](t).astype(np.float32) * (1 - u) + SCN[y["scene"]](t).astype(np.float32) * u + .5, 0, 255).astype(np.uint8)
    return SCN[[s["scene"] for s in TM["scenes"] if s["start"] <= t + 1e-6][-1]](t)
def write(file, a, b):
    import imageio_ffmpeg; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-g", "300", "-bf", "2", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", file], stdin=subprocess.PIPE)
    for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes()); k % 60 or print(k, flush=True)
    p.stdin.close(); assert p.wait() == 0
if __name__ == "__main__":
    A = sys.argv
    if A[1] == "--stills":
        os.makedirs(A[2], exist_ok=True)
        for q in A[3:]:                                          # a time, or beat+seconds, or beat*share
            t = float(q) if q[0].isdigit() else b0(q.split("+")[0]) + float(q.split("+")[1]) if "+" in q else mix(b0(q.split("*")[0]), b1(q.split("*")[0]), float(q.split("*")[1])); s = time.time(); BOX.clear(); im = frame(t); [print("  ", q, w, flush=True) for w in clash()]; cv2.imwrite(f"{A[2]}/{q.replace('*', '_').replace('+', '_')}.jpg", im[..., ::-1], [1, 92]); print(q, round(t, 2), round(time.time() - s, 1), "s", flush=True)
    elif A[1] == "--clip": write(A[4], int(float(A[2]) * FPS), int(float(A[3]) * FPS))
    elif A[1] == "--part": i, n = int(A[2]), int(A[3]); N = int(round(DUR * FPS)); os.makedirs(A[4], exist_ok=True); write(f"{A[4]}/part_{i:03d}.mp4", N * i // n, N * (i + 1) // n)
    elif A[1] == "--eval":
        for n in A[3:]: k, e = n.split("=", 1); cv2.imwrite(f"{A[2]}/{k}.jpg", eval(e)[..., ::-1], [1, 92]); print(k, flush=True)
