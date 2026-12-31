"""The scenes of the ten-day show. A film (films/DATE/film.py) says which scene comes when; nothing in here knows a date.
Flat maps only, straight from the model grids, lying on land at dusk with the real city lights. Every frame depends on its own time alone.

 flow     the moving weather map: lines of equal pressure, H and L, rain and snow, wind as silk
 jet      the jet stream over the Atlantic, with the pressure beneath it
 pair     two forecasts of the same moment side by side (coloured by temperature)
 lights   where each of the 51 puts a storm, one light each
 trails   the same storm in all 51: every one drawn as the path it takes, with the clock running
 twin     two forecasts side by side with their own moving rain, snow and pressure
 bands    one map in clear steps of colour, with a number at every town: temperature, chance, snow, rain
 rope     one town's temperature in all 51, as strands of light
 tiles    the same moment in the last few forecasts: did it say so yesterday?
 roads    two groups of the 51 side by side, their pressure and their wind
 models   the forecasting centres side by side
 ending   a calm map, words only in the top third, for the last 12 seconds (a film that points to the next one)
 ident    the Weather Wrapped globe and name over the last map: how a film closes
All sizes are for a picture 2560 by 1440. Colours, keys and checks are at the top."""
import json, os, subprocess, sys, time
from functools import lru_cache
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator as Pc
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); FILM = os.environ["N10_FILM"]; sys.path[:0] = [ROOT, HERE]
import utj.flat as _F
# the ground shows through the colours: its hills shade them and its cities shine
_F.MAP = _F.MAP.replace("void shade(", "vec3 gW=vec3(0); float gX=1.;\nvoid shade(").replace("C=mix(C,pow(c.rgb,vec3(2.2))*1.15,k);", "C=mix(C,pow(c.rgb,vec3(2.2))*1.15*gX+gW,k);").replace("float dry=1.-smoothstep(.35,.65,m);", "float dry=1.-smoothstep(.35,.65,m); gX=mix(1.,clamp(.84+(lu-.08)*1.1,.74,1.16),dry); gW=vec3(1.,.72,.36)*max(G.r-1.35*G.b-.14,0.)*.95*dry;")
assert "gW=vec3(1." in _F.MAP and "*gX+gW" in _F.MAP
from utj.flat import Flat, View, lut, M as _M; from utj.type import *; from utj.type import text as _text; from utj.wind import Air
from data import CITY; import ident as _ID
H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; Q = H / 1440; FPS = 60; NAME = os.path.basename(FILM); BASE = os.environ.get("N10_BASE", f"{ROOT}/cache/gl/n10"); PACK = os.environ.get("N10_PACK", f"{ROOT}/cache/n10/{NAME}/pack.npz")
Flat.world = lambda s: None; G = Flat(W, H)
_v = _F.LV.replace("+t*(k.x*2.-1.)*w*.18", ""); assert _v != _F.LV; G.lg = G.c.program(vertex_shader=_v, fragment_shader=_F.LG)      # glowing threads: the pieces meet without overlapping, or they look like beads
_s = cv2.imread(f"{BASE}/sea.png", 0).astype(np.float32); _e = np.clip((np.arange(_s.shape[1]) / _s.shape[1] * 145 - .3) / 4, 0, 1); _s = (255 + (_s - 255) * (_e * _e * (3 - 2 * _e))[None]).astype(np.uint8)  # the land ends at 70 west: melt it into the sea, not into a smear
G.ground(cv2.imread(f"{BASE}/ground.jpg")[..., ::-1], _s, (-70., 22., 75., 80.))
Z = dict(np.load(PACK)); J = json.loads(str(Z.pop("J"))); _l = np.load(f"{BASE}/lines.npz"); CA, CB, BA, BB_ = [_l[k] for k in ("ca", "cb", "ba", "bb")]
_t = [f"{FILM}/timing.json", f"{FILM}/guess.json"]; TM = json.load(open(os.environ.get("UTJ_TIMING", next(p for p in _t if os.path.exists(p))), encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]; b0 = lambda b: BT[b]["start"]; b1 = lambda b: BT[b]["end"]
def cue(b, w, at=.5, n=0):
    """when a word is said ("forty|40": either); if the voice said it another way, that share of the way through the line"""
    B = BT[b]; k = [x[0] for x in B["words"] if x[2].lower().strip(".,?!%'’") in w.split("|")]; return k[n] if len(k) > n else B["start"] + at * (B["end"] - B["start"])
def mix(a, b, u): return a + (b - a) * u
def E(t, a, z): return float(ease((t - a) / (z - a)))
def lin(c): return (np.array(c, float) / 255) ** 2.2
# ── dates ──
T0 = np.datetime64(J["run"]); DAYS = "Thursday Friday Saturday Sunday Monday Tuesday Wednesday".split(); MON = "January February March April May June July August September October November December".split()
def hr(iso): return float((np.datetime64(iso) - T0) / np.timedelta64(1, "m")) / 60 if isinstance(iso, str) else float(iso)
def when(h): d = T0 + np.timedelta64(int(round(h * 60)), "m"); s = str(d); return DAYS[int(d.astype("datetime64[D]").astype(int)) % 7], int(s[8:10]), MON[int(s[5:7]) - 1], int(s[11:13]), int(s[14:16])
_m = when(0); MADE = f"Forecast made {_m[1]} {_m[2]}, {_m[3]:02d}:00 GMT: ECMWF open data"
# ── words on the picture ──
WARM, COLD, SNOW, HOT, BLUE = (255, 190, 104), (158, 206, 255), (238, 246, 255), (255, 118, 96), (130, 210, 255); BOXES = []
def text(im, x, y, s, k="s", z=44, col=IVORY, a=1.0, an="l", dy=0.0, shadow=1.7):
    if a > .3 and s: w = width(s, k, max(int(round(z * Q)), 6), 0) / Q; x0 = x - (w if an == "r" else w / 2 if an == "m" else 0); BOXES.append((x0, y + dy + z * .28, x0 + w, y + dy + z * 1.0, s))
    _text(im, x, y, s, k, z, col, a, an, 0, dy, shadow if k != "d" else shadow * .76)
def clash():
    """words over words, or off the picture, in the last frame drawn"""
    B = [b for b in BOXES if b[2] > 0 and b[0] < 2560]; L = [(b, c) for i, b in enumerate(B) for c in B[i + 1:] if min(b[2], c[2]) - max(b[0], c[0]) > 4 and min(b[3], c[3]) - max(b[1], c[1]) > 4 and b[4] != c[4]]; return [f"CLASH {b[4]!r} / {c[4]!r}" for b, c in L] + [f"EDGE {b[4]!r}" for b in B if b[0] < 24 or b[2] > 2536 or b[3] > 1424]
def rise(im, t, a, z, x, y, s, k="d", size=120, col=IVORY, an="l", by=24): text(im, x, y, s, k, size, col, fade(t, a, z, .55, .35), an, by * (1 - float(out((t - a) / .9))))
def head(im, t, a, z, big, small=None, size=132, col=IVORY):
    rise(im, t, a, z, 72, 58, big, "d", size, col)
    if small: rise(im, t, a + .2, z, 80, 58 + size * 1.30, small, "s", 48, SAND, by=12)
def credit(im, s=None, a=1.0): text(im, 72, 1374, s or MADE, "s", 28, IVORY, .9 * a)
def scrim(im, top=0, bottom=0, left=0, a=.62):
    """the edge of the picture sinks a little under the words"""
    C = np.array((5, 14, 36), np.float32)
    if top: n = int(top * Q); g = ease(1 - np.linspace(0, 1, n)).astype(np.float32)[:, None, None] * a; im[:n] = (im[:n] * (1 - g) + C * g).astype(np.uint8)
    if bottom: n = int(bottom * Q); g = ease(np.linspace(0, 1, n)).astype(np.float32)[:, None, None] * a; im[-n:] = (im[-n:] * (1 - g) + C * g).astype(np.uint8)
    if left: n = int(left * Q); g = ease(1 - np.linspace(0, 1, n)).astype(np.float32)[None, :, None] * a; im[:, :n] = (im[:, :n] * (1 - g) + C * g).astype(np.uint8)
    return im
def dot(im, x, y, r, col, a=1.0):
    if a < .01: return
    q = lambda v: int(round(v * Q * 16)); R = int((r + 6) * Q) + 3; x0, y0 = int(x * Q) - R, int(y * Q) - R; s = np.s_[max(y0, 0):max(y0 + 2 * R, 0), max(x0, 0):max(x0 + 2 * R, 0)]; o = im[s].copy()
    if not o.size: return
    p = (q(x) - max(x0, 0) * 16, q(y) - max(y0, 0) * 16); cv2.circle(o, p, q(r + 4), (8, 20, 44), -1, cv2.LINE_AA, 4); cv2.circle(o, p, q(r), tuple(int(c) for c in col), -1, cv2.LINE_AA, 4); im[s] = cv2.addWeighted(o, a, im[s], 1 - a, 0)
LEFT = {"Cardiff", "Glasgow", "Belfast", "Dublin", "Plymouth", "Manchester", "Lisbon", "Reykjavik", "Madrid", "Inverness", "Paris"}
def deg(x): n = int(abs(x) + .5 + 1e-6); return f"{'−' if x < 0 and n else ''}{n}°"
def tag(im, v, lo, la, top, low=None, a=1.0, col=IVORY, size=78, an="l", ssize=40, shift=(0, 0), tile=None):
    """a place, its number, its name. tile = (x, width) when the map fills only part of the picture"""
    x0, w = tile or (0, 2560); p = v.px(lo, la, 1440, w)
    if a <= .01 or not (40 < p[0] < w - 40 and 40 < p[1] < 1400): return
    x, y = x0 + p[0], p[1]; dot(im, x, y, 9, col, a); s = -1 if an == "r" else 1; x += s * 28 + shift[0]; y += shift[1]; text(im, x, y - size * .72, top, "b", size, col, a, an); low and text(im, x + s * 2, y + size * .34, low, "s", ssize, IVORY, a, an)
# ── the camera: eased all the way, never stopping dead ──
def path(keys, sm=.9):
    """(time, longitude, latitude, height of the picture in km[, tilt, turn, shift x, shift y])"""
    K = np.array([tuple(k) + (0,) * (8 - len(k)) for k in keys], float); K[:, 3] = np.log(K[:, 3]); ks = K[:, 0]; T = np.arange(ks[0] - 4, ks[-1] + 4, 1 / 30); V = np.stack([gaussian_filter1d(np.interp(T, ks, K[:, i]), sm * 30, mode="nearest") for i in range(1, 8)], 1)
    def f(t): v = [np.interp(t, T, V[:, i]) for i in range(7)]; return View(v[0], v[1], float(np.exp(v[2])), v[3], v[4], (v[5], v[6]))
    return f
def clockwork(keys): return Pc([k[0] for k in keys], [hr(k[1]) for k in keys], extrapolate=False)      # film seconds -> forecast hours
def at(f, keys, t): return float(f(np.clip(t, keys[0][0], keys[-1][0])))
# ── colours ──
SEA, LAND, ISO = (.012, .062, .185), 1.0, (.88, .94, 1.0)
RL = lut([(0, (86, 170, 255, 0)), (.18, (86, 170, 255, 0)), (.7, (74, 160, 255, .58)), (2.5, (40, 116, 255, .86)), (7, (34, 72, 235, .95)), (14, (136, 62, 226, 1)), (28, (240, 84, 200, 1))])
SL = lut([(0, (255, 255, 255, 0)), (.16, (255, 255, 255, 0)), (.6, (246, 250, 255, .46)), (2, (250, 252, 255, .80)), (5, (255, 255, 255, .96)), (12, (255, 226, 248, 1))])
def stepped(edges, cols, lo, hi, op=.90):
    """a colour for each step, with a clean edge. cols: one more than edges; None = nothing drawn"""
    q = np.linspace(lo, hi, 256); k = np.searchsorted(edges, q, "right"); c = np.array([(0, 0, 0, 0) if x is None else (*x, op * 255) for x in cols], float)[k]; return (lo, hi), c.round().astype(np.uint8)[None]
KIND = dict(
    temp=dict(e=[-6, -4, -2, 0, 2, 4, 6, 8, 10], c=[(240, 226, 255), (196, 168, 252), (138, 128, 246), (66, 128, 246), (70, 164, 150), (136, 184, 112), (208, 200, 104), (240, 172, 80), (240, 126, 72), (222, 82, 84)], r=(-14, 18), n=["−6", "−4", "−2", "0", "2", "4", "6", "8", "10"], u="°C"),
    chance=dict(e=[20, 40, 60, 80], c=[None, (34, 88, 184), (48, 132, 232), (112, 138, 250), (164, 120, 244)], r=(0, 100), n=["20", "40", "60", "80"], u="% of the 51"),
    wet=dict(e=[20, 40, 60, 80], c=[(52, 72, 104), (40, 104, 160), (30, 146, 214), (70, 206, 224), (214, 250, 226)], r=(0, 100), n=["20", "40", "60", "80"], u="% of the 51"),
    snow=dict(e=[1, 5, 10, 25, 50, 100], c=[None, (84, 128, 190), (138, 178, 226), (200, 220, 246), (255, 255, 255), (190, 142, 250), (236, 84, 190)], r=(0, 140), n=["1", "5", "10", "25", "50", "100"], u="cm"),
    rain=dict(e=[5, 10, 25, 50, 100, 150], c=[None, (52, 92, 170), (30, 140, 220), (64, 206, 206), (196, 236, 130), (255, 196, 60), (255, 120, 90)], r=(0, 220), n=["5", "10", "25", "50", "100", "150"], u="mm"))
for _k in KIND.values(): _k["lut"] = stepped(_k["e"], _k["c"], *_k["r"])
def post(c, sat=1.12, con=.25):
    """a colour as it looks once the picture is finished, so the key and the map agree"""
    c = lin(c) * 1.15 * 1.06; c = c * (2.51 * c + .03) / (c * (2.43 * c + .59) + .14); l = c @ (.3, .6, .1); c = l + (c - l) * sat; c = c + (c * c * (3 - 2 * c) - c) * con; return tuple(255 * np.clip(c, 0, 1) ** (1 / 2.2))
def key(im, kind, a, x=80, y=1262, w=0, h=40):
    """the steps of colour, with the value written under each edge"""
    if a < .01: return
    K = KIND[kind]; w = w or (92 if len(K["n"]) > 5 else 124); c = [q for q in K["c"] if q is not None]; off = len(K["c"]) - len(c); o = im.copy()
    for i, q in enumerate(c): cv2.rectangle(o, (int((x + i * w) * Q), int(y * Q)), (int((x + (i + 1) * w - 3) * Q), int((y + h) * Q)), post(q), -1)
    np.copyto(im, cv2.addWeighted(o, a, im, 1 - a, 0))
    for i, n in enumerate(K["n"]): X = x + (i + 1 - off) * w; text(im, X if X > x else x, y + h + 4, n, "b", 38, IVORY, a, "m" if X > x else "l")
    text(im, x + len(c) * w + 18, y - 4, K["u"], "s", 40, IVORY, a)
# ── fields between the hours: pressure on a smooth curve, rain carried along by its own movement ──
ENS, FLD, HRB, HRT = (-50., 28., 45., 75.), (-25., 34., 35., 66.), (-75., 22., 50., 80.), (-35., 30., 50., 74.)
def cubic(A, S, h, k=.1, o=0.0):
    """uneven steps too: a smooth curve through the four hours around h"""
    S = np.asarray(S, float); i = int(np.clip(np.searchsorted(S, h, "right") - 1, 0, len(S) - 2)); j = [int(np.clip(i + q, 0, len(S) - 1)) for q in (-1, 0, 1, 2)]; p = [A[..., q, :, :].astype(np.float32) for q in j]; d = S[i + 1] - S[i]; u = float(np.clip((h - S[i]) / d, 0, 1)); m1 = (p[2] - p[0]) * (d / max(S[j[2]] - S[j[0]], 1)); m2 = (p[3] - p[1]) * (d / max(S[j[3]] - S[j[1]], 1)); u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * p[1] + (u3 - 2 * u2 + u) * m1 + (3 * u2 - 2 * u3) * p[2] + (u3 - u2) * m2) * k + o
def slp(n, S, h): return cv2.GaussianBlur(cubic(Z[n], S, h, .1, 1000), (0, 0), .9)
@lru_cache(16)
def _rate(p, s, st, i):
    S = Z[st]; f = lambda n, j: np.maximum(Z[n][j + 1].astype(np.float32) - Z[n][j], 0) * .1 * 3 / (S[j + 1] - S[j]); j = min(i + 1, len(S) - 2); a, b = f(p, i), f(p, j); g = lambda q: (np.clip(np.log1p(cv2.GaussianBlur(q, (0, 0), 1.4) * 3) / 4, 0, 1) * 255).astype(np.uint8); fl = cv2.calcOpticalFlowFarneback(g(a), g(b), None, .5, 5, 31, 4, 7, 1.5, cv2.OPTFLOW_FARNEBACK_GAUSSIAN); return a, b, f(s, i), f(s, j), cv2.GaussianBlur(fl, (0, 0), 6)
@lru_cache(4)
def _xy(h, w): return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
def wet(p, s, st, h):
    """(rain, snow) in mm for 3 hours, carried smoothly between the model's own steps"""
    S = Z[st].astype(float); c = (S[1:] + S[:-1]) / 2; x = float(np.clip(np.interp(h, c, np.arange(len(c))), 0, len(c) - 1.001)); i = int(x); u = x - i; a, b, sa, sb, fl = _rate(p, s, st, i); X, Y = _xy(*a.shape); w = lambda q, k: cv2.remap(q, X + fl[..., 0] * k, Y + fl[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); k = float(ease(u)) * .5 + u * .5; return w(a, -u) * (1 - k) + w(b, 1 - u) * k, w(sa, -u) * (1 - k) + w(sb, 1 - u) * k
def coast(v, a=1.0, bord=.5, w=2.2):
    G.coast(v, "all", CA, CB, (.90, .96, 1.0, .85 * a), w)
    if bord: G.coast(v, "bord", BA, BB_, (.90, .94, .98, bord * a), w * .62)
def end(**k): d = dict(bloom=.55, th=.62, vig=.16, sat=1.12); d.update(k); return G.end(**d)
# ── the wind, as silk ──
_SR = [(24, 84, 200), (44, 150, 236), (96, 214, 244), (196, 246, 246), (255, 246, 226)]; _SX = np.linspace(0, 1, 5); _SC = np.array([lin(c) for c in _SR])
class Silk:
    """threads carried through a real, changing wind. Their pace on screen is steady even when the clock is held. u, v: (step, lat north first, lon) m/s"""
    def __init__(s, u, v, box, st, clock, secs, n=2300, reach=120., trail=60, life=210, seed=5): la = np.linspace(box[3], box[1], u.shape[1]); lo = np.linspace(box[0], box[2], u.shape[2]); s.T = trail; s.A = Air(u * 3.2, v * 3.2, la, lo, np.asarray(st, float), lambda k: clock(max(k, 0) / 60), int(secs * 60) + 90, n=n, life=life, trail=trail, reach=reach, seed=seed, box=(-48, 26, 38, 69))
    def draw(s, v, t, a=1.0, w=2.2, lo=8., hi=62., step=3, tint=None):
        if a < .01: return
        A = s.A; k = int(np.clip(t * 60, 0, A.F - s.T - 2)) + s.T + 1; i = np.arange(k - s.T, k + 1, step); f = ((i - i[0]) / s.T)[:, None]; q = np.clip((A.V[i] - lo) / (hi - lo), 0, 1); al = f ** 1.6 * np.clip((1 - f) / .16, 0, 1) ** .7 * A.A[i] * (q ** .8 * .75 + .05) * a * .62; P = A.P[i]; ok = (A.age[i[1:]] > A.age[i[:-1]]) & (al[1:] > .006); C = np.concatenate([tint(P, q) if tint else np.stack([np.interp(q, _SX, _SC[:, c]) for c in range(3)], -1), al[..., None]], -1); wd = w * (.35 + .65 * f) * (.6 + .8 * q); G.lines(v, P[:-1][ok], P[1:][ok], C[:-1][ok], C[1:][ok], w=wd[:-1][ok], wb=wd[1:][ok], glow=True)
def gale(m, box):
    """the wind that goes with a pressure map (m: step, lat, lon in hPa), turned a little inwards as it is near the ground"""
    la = np.radians(np.linspace(box[3], box[1], m.shape[1]))[None, :, None]; dy = np.radians((box[3] - box[1]) / (m.shape[1] - 1)) * 6.371e6; dx = np.radians((box[2] - box[0]) / (m.shape[2] - 1)) * 6.371e6 * np.cos(la); m = np.stack([cv2.GaussianBlur(x, (0, 0), 1.2) for x in m]) * 100; py, px = -np.gradient(m, axis=1) / dy, np.gradient(m, axis=2) / dx; f = 1.2 * 1.458e-4 * np.maximum(np.sin(la), .5); u, v = -py / f * .7, px / f * .7; c, s = np.cos(.35), np.sin(.35); return (u * c - v * s).clip(-45, 45), (u * s + v * c).clip(-45, 45)
SILKS = {}
def silk(name, make):
    if name not in SILKS:
        while len(SILKS) > 2: SILKS.pop(next(iter(SILKS)))
        SILKS[name] = make()
    return SILKS[name]
# ── H and L, sitting on the real highest and lowest points ──
@lru_cache(None)
def centres(n, st, box, sg, area, at_, rad=.8):
    """the deepest low (sg 1) or strongest high (-1) inside an area (W S E N) at one hour, then followed both ways, hour by hour -> hours, (lon, lat, hPa)"""
    S = Z[st].astype(float); h = np.arange(np.ceil(S[0]), S[-1] + .1, 1.0); nz = Z[n].shape; la, lo = np.linspace(box[3], box[1], nz[-2]), np.linspace(box[0], box[2], nz[-1]); LO, LA = np.meshgrid(lo, la); F = {}; fl = lambda x: F.setdefault(x, sg * cv2.GaussianBlur(slp(n, S, x), (0, 0), 1.2)); k0 = int(np.argmin(np.abs(h - at_))); ok = (LO > area[0]) & (LO < area[2]) & (LA > area[1]) & (LA < area[3]); r = {}; j = np.unravel_index(np.where(ok, fl(h[k0]), 1e9).argmin(), LO.shape)
    for way in (1, -1):
        c, d = (LO[j], LA[j]), np.zeros(2); k = k0
        while 0 <= k < len(h): g = fl(h[k]); e = (c[0] + d[0], c[1] + d[1]); q = np.unravel_index((g + (((LO - e[0]) * np.cos(np.radians(e[1]))) ** 2 + (LA - e[1]) ** 2) * .5 / rad ** 2).argmin(), g.shape); nw = (LO[q], LA[q]); d = d * .8 + .2 * np.subtract(nw, c); c = nw; r[k] = (*c, sg * g[q]); k += way
    r = np.array([r[k] for k in range(len(h))]); js = np.hypot(np.diff(r[:, 0]) * np.cos(np.radians(r[1:, 1])), np.diff(r[:, 1])) > 2.6; lo_ = max([k + 1 for k in range(k0) if js[k]] or [0]); hi_ = min([k for k in range(k0, len(js)) if js[k]] or [len(h) - 1]); r, h = r[lo_:hi_ + 1], h[lo_:hi_ + 1]; return h, np.stack([gaussian_filter1d(r[:, k], 3 if k < 2 else 2, mode="nearest") for k in range(3)], 1)      # a jump is another storm: stop there
def press(im, v, m, box, town, a, tile=None, size=84, sub=None):
    """the air pressure over one town, read off the map as it moves"""
    la, lo = CITY[town]; y, x = (box[3] - la) / (box[3] - box[1]) * (m.shape[0] - 1), (lo - box[0]) / (box[2] - box[0]) * (m.shape[1] - 1); p = float(cv2.remap(m.astype(np.float32), np.float32([[x]]), np.float32([[y]]), cv2.INTER_LINEAR)[0, 0]); tag(im, v, lo, la, f"{p:.0f} hPa", sub or f"air pressure, {town}", a, WARM, size, "l", 42, tile=tile)
def lh(im, v, h, tr, L, a=1.0, tile=None):
    x0, w = tile or (0, 2560); T, R = tr; a *= float(np.clip((h - T[0]) / 2 + 1, 0, 1) * np.clip((T[-1] - h) / 2 + 1, 0, 1)); x, y, p = (np.interp(h, T, R[:, k]) for k in range(3)); q = v.px(x, y, 1440, w); e = np.clip(min(q[0] - 70, w - 70 - q[0], q[1] - (345 if tile else 250), 1290 - q[1]) / 60, 0, 1); a *= float(e)
    if a > .01: text(im, x0 + q[0], q[1] - 70, L, "d", 132, HOT if L == "L" else WARM, a, "m", shadow=4); text(im, x0 + q[0], q[1] + 66, f"{p:.0f}", "b", 42, IVORY, a, "m", shadow=3)
# ═════════════ scenes ═════════════
def flow(t, cam, keys, name, marks=(), wind=.9, title=None, sub=None, temp=False, dim=1.0, clock=True, note=None, rain=1.0, until=1e9, bottom=0):
    """the moving map, main forecast. cam: path(); keys: [(film second, forecast time)...]; marks: [(L or H, area W S E N, hour it is there, from second, to second) or ("P", town, None, from, to) for a live pressure reading]"""
    f = clockwork(keys); h = at(f, keys, t); v = cam(t); a = keys[0][0]; r, s = wet("hr_p", "hr_s", "hr_st", h); F = [(r, HRB, RL, rain), (s, HRB, SL, rain)]
    if temp: F = [(cubic(Z["hr_t"], Z["hr_st"], h), HRT, KIND["temp"]["lut"], .80)] + F
    G.map(v, fields=F, iso=(slp("hr_m", Z["hr_st"], h), HRB, 4, .90, 2.8, ISO), land=LAND, sea=SEA, dim=dim, on=(1, 0, 0) if temp else 0); coast(v); silk(name, lambda: Silk(Z["hr_u"] * .01, Z["hr_v"] * .01, HRB, Z["hr_st"], lambda x: at(f, keys, a + x), keys[-1][0] - a)).draw(v, t - a, wind); im = end(); scrim(im, top=300, bottom=bottom, a=.5)
    for L, area, hour, p, q in marks: press(im, v, slp("hr_m", Z["hr_st"], h), HRB, area, fade(t, p, q)) if L == "P" else lh(im, v, h, centres("hr_m", "hr_st", HRB, 1 if L == "L" else -1, area, hr(hour)), L, fade(t, p, q))
    if clock: d = when(h + .01); text(im, 80, 60, f"{d[3]:02d}:00 GMT", "s", 44, SAND, clock); text(im, 72, 108, f"{d[0]} {d[1]} {d[2]}", "d", 110, a=clock)      # clock: 0 to 1
    if title: head(im, t, a + .1, until, title, sub)
    if temp: key(im, "temp", fade(t, a + .4))
    credit(im, note or "Lines join equal air pressure. Blue is rain, white is snow. " + MADE); return im
JL = lut([(28, (30, 90, 220, 0)), (40, (34, 110, 240, .30)), (55, (70, 190, 250, .50)), (70, (255, 214, 130, .58)), (90, (255, 120, 96, .66))])
def jet(t, cam, keys, name, marks=(), title=None, sub=None, until=1e9, low=True, note=None, tail=None, dim=.80, clock=True, press_=.34):
    """the jet stream, about nine kilometres up, over the Atlantic: its fast air shaded, threads of silk riding in it, the pressure at the ground faint beneath. marks as in flow()"""
    f = clockwork(keys); h = at(f, keys, t); v = cam(t); a = keys[0][0]; u, q = (cubic(Z[k], Z["hr_st"], h, .01) for k in ("jt_u", "jt_v")); sp = cv2.GaussianBlur(np.hypot(u, q), (0, 0), 1.0)
    G.map(v, fields=[(sp, HRB, JL, 1.0)], iso=(slp("hr_m", Z["hr_st"], h), HRB, 4, press_, 2.2, ISO) if low else None, land=LAND, sea=SEA, dim=dim); coast(v, .9, .3)
    silk(name, lambda: Silk(Z["jt_u"] * .01 / 3.2, Z["jt_v"] * .01 / 3.2, HRB, Z["hr_st"], lambda x: at(f, keys, a + x), keys[-1][0] - a, n=2600, reach=105, trail=66)).draw(v, t - a, 1.0, w=2.7, lo=24., hi=88.); im = end(bloom=.7); scrim(im, top=330, bottom=170, a=.5)
    for L, area, hour, p, z in marks: lh(im, v, h, centres("hr_m", "hr_st", HRB, 1 if L == "L" else -1, area, hr(hour)), L, fade(t, p, z))
    title and head(im, t, a + .1, until, title, sub); d = when(h + .01); clock and text(im, 2488, 1300, f"{d[0]} {d[1]} {d[2]}, {d[3]:02d}:00", "b", 54, IVORY, fade(t, a + .3), "r"); tail and tail(im, v); credit(im, note or "Wind about six miles up, fastest in gold. Thin lines join equal pressure at the ground. " + MADE); return im
def cities(im, v, L, val, t, a, z=1e9, gap=.09, size=78, col=IVORY, tile=None, shift={}):
    """a number at each town, one after another. L: names, or {name: second it appears}; val: name -> words"""
    for i, c in enumerate(L): la, lo = CITY[c]; s = val(c); c_ = col(c) if callable(col) else col; tag(im, v, lo, la, s, c, fade(t, L[c] if isinstance(L, dict) else a + i * gap, z), c_, size, "r" if c in LEFT else "l", shift=shift.get(c, (6, -16) if c == "Norwich" else (0, 0)), tile=tile)
def bands(t, name, kind, cam, a, towns=(), val=None, title=None, sub=None, z=1e9, size=78, note=None, iso=None, wipe=0.0, blur=.8, mul=1.0, shift={}, gap=.09, col=IVORY, op=1.0):
    """one map in steps of colour. name: a map in the plan. mul 1 turns mm of melted snow into about 1 cm of fresh"""
    v = cam(t); A = cv2.GaussianBlur(Z["map_" + name].astype(np.float32) * .1 * mul, (0, 0), blur); G.map(v, fields=[(A, FLD, KIND[kind]["lut"], op * (E(t, a, a + wipe) if wipe else 1))], iso=(*iso, 4, .5, 2.2, ISO) if iso else None, land=LAND, sea=SEA, on=1); coast(v, 1, .55); im = end(bloom=.35, th=.9); scrim(im, top=330, bottom=230, a=.5); cities(im, v, towns, val or (lambda c: deg(J["town"][name][c][2])), t, a + .8, z, size=size, shift=shift, gap=gap, col=col); title and head(im, t, a, z, title, sub); key(im, kind, fade(t, a + .2, z)); credit(im, note); return im
def halves(n=2, gap=8): w = (2560 - gap * (n - 1)) / n; return [(i * (w + gap), w) for i in range(n)]
def pair(t, a, L, h, town, view=(-3.2, 54.4, 1300), size=300, sub=None, note=None):
    """L: [(member in the plan, words, colour, second it lights up)]. The same moment in two forecasts, coloured by temperature, with one town's value"""
    G.clear((.004, .012, .035)); v = View(*view[:2], view[2] - 7 * (t - a)); X = halves(len(L)); hh = hr(h); la, lo = CITY[town]
    for (x, w), (n, s, c, on) in zip(X, L): e = mix(.22, 1, E(t, on, on + .8)); G.tile(x, 0, w, 1440); G.map(v, fields=[(cubic(Z[n + "_t"], Z["mw_t"], hh), FLD, KIND["temp"]["lut"], .92)], iso=(slp(n + "_m", Z["mw_m"], hh), ENS, 4, .6, 2.4, ISO), land=LAND, sea=SEA, on=1, lit=e); G.coast(v, "all", CA, CB, (.9 * e, .96 * e, e, .85), 2.4)
    G.tile(); im = end(); scrim(im, top=300, bottom=420, a=.72); d = when(hh)
    for (x, w), (n, s, c, on) in zip(X, L): f = fade(t, on + .1); T = cubic(Z[n + "_t"], Z["mw_t"], hh); y, xx = (66 - la) * 4, (lo + 25) * 4; i, j = int(y), int(xx); val = float(T[i, j] * (1 - y + i) * (1 - xx + j) + T[i + 1, j] * (y - i) * (1 - xx + j) + T[i, j + 1] * (1 - y + i) * (xx - j) + T[i + 1, j + 1] * (y - i) * (xx - j)); q = v.px(lo, la, 1440, w); dot(im, x + q[0], q[1], 13, c, f); rise(im, t, on + .1, 1e9, x + 72, 890, deg(val if abs(val) > .5 else 0), "d", size, c); rise(im, t, on + .3, 1e9, x + 84, 890 + size * 1.30, s, "s", 50, IVORY, by=12)
    rise(im, t, a, 1e9, 72, 54, f"{town}, {d[0]} lunchtime" if d[3] == 12 else f"{town}, {d[0]} {d[3]:02d}:00", "d", 118); rise(im, t, a + .15, 1e9, 80, 206, sub or "Two forecasts from the same computer, made together", "s", 46, SAND, by=12); credit(im, note); return im
def lights(t, name, cam, a, dur, title, sub, z=1e9, note=None, tail=None):
    """each of the 51 puts the storm somewhere: one light each, coming on one by one from the most northern. The average pressure lies under them"""
    v = cam(t); q = J["plan"]["lows"][name]; h = hr(q["at"]); P = [p for p in J["lows"][name] if p]; P.sort(key=lambda p: -p[1]); X = np.array(P); n = len(P); tt = a + np.arange(n) / n * dur; e = np.clip((t - tt) / .5, 0, 1); G.map(v, iso=(cubic(Z["mean"], Z["st"], h, .1, 1000), ENS, 4, .30, 2.2, ISO), land=LAND, sea=SEA, dim=.62); coast(v, .9, .3); pop = np.where(e > 0, 1 + 1.4 * np.exp(-np.clip(t - tt, 0, 9) * 3.2), 0)
    if (e > 0).any(): on = e > 0; pul = 1 + .10 * np.sin(t * 1.7 + np.arange(n) * 2.1); lo, la = X[on, 0], X[on, 1]; seg = np.stack([lo, la], 1); [G.dots(v, seg, np.concatenate([np.tile(lin((255, 128, 62)) * 1.2, (on.sum(), 1)), (e * k)[on, None]], 1), (R * pul * pop ** .5)[on]) for R, k in ((52, .045), (42, .06), (33, .09), (25, .13), (18, .22))]; G.dots(v, seg, np.concatenate([np.tile(np.array((1.0, .80, .50)) * 2.4, (on.sum(), 1)), e[on, None]], 1), (10.5 * pop ** .4)[on])
    im = end(bloom=1.0, th=.7); scrim(im, top=330, a=.5); head(im, t, a - .3, z, title, sub); tail and tail(im, v); credit(im, note or "Each light is the lowest pressure of one of the 51. " + MADE); return im
@lru_cache(None)
def _trail(name, i):
    q = np.array(J["tracks"][name][i], float); return q[:, 0], Pc(q[:, 0], gaussian_filter1d(q[:, 1:3], .7, axis=0, mode="nearest"))
def side(name, i, h):
    """where forecast i has the storm at hour h: (lon, lat), or None"""
    if not J["tracks"][name][i]: return None
    T, f = _trail(name, i); return tuple(f(h)) if T[0] <= h <= T[-1] else None
def trails(t, name, cam, keys, title=None, sub=None, groups=(), z=1e9, tail=None, note=None, warm=(49.5, 56.5), mark=None):
    """warm: latitudes for the hottest and coldest colour, by where each path is at the hour `mark`. groups: [(members, second they stand out)]"""
    v = cam(t); f = clockwork(keys); h = at(f, keys, t); a = keys[0][0]; hm = hr(mark); L = [i for i in range(51) if J["tracks"][name][i]]; G.map(v, iso=(cubic(Z["mean"], Z["st"], h, .1, 1000), ENS, 4, .20, 2.0, ISO), land=LAND, sea=SEA, dim=.62); coast(v, .9, .3); last = max([s for _, s in groups if t >= s - .01] or [0]); hot = {i for g, s in groups if s == last for i in g} if last else set(); ho = E(t, last, last + .7) if last else 0
    was = {i for g, s in groups if s == max([q for _, q in groups if q < last] or [-1]) for i in g}; pw = lambda i: mix((1 if i in was else .16) if was else 1, 1 if i in hot else .16, ho) if last else 1.0
    for i in L:
        T, c = _trail(name, i); e = min(h, T[-1])
        if e <= T[0] + .05: continue
        p = np.clip(hm, T[0], T[-1]); k = np.clip((float(c(p)[1]) - warm[0]) / (warm[1] - warm[0]), 0, 1); C = heat(1 - k) * 1.0; s = np.linspace(T[0], e, max(int((e - T[0]) * 3), 4)); P = c(s); w = pw(i); al = (.25 + .75 * np.linspace(0, 1, len(s)) ** 1.5) * w; gone = float(np.clip((h - T[-1]) / 6, 0, 1)); D = lambda o: np.concatenate([np.tile(C, (len(s) - 1, 1)), (al[1:] * o)[:, None]], 1)
        G.lines(v, P[:-1], P[1:], D(.055), w=22, glow=True); G.lines(v, P[:-1], P[1:], D(.80), w=3.4); q = P[-1:]
        for R, o in ((44, .05), (30, .10), (20, .22)): G.dots(v, q, np.array([[*C * 1.2, o * w * (1 - gone)]]), np.array([R]))
        G.dots(v, q, np.array([[*(C * .4 + .75) * 1.8, w * (1 - .8 * gone)]]), np.array([9.5]))
    im = end(bloom=.8, th=.75); scrim(im, top=330, bottom=170, a=.5); title and head(im, t, a, z, title, sub); d = when(h + .01); text(im, 2488, 1300, f"{d[0]} {d[1]} {d[2]}, {d[3]:02d}:00", "b", 54, IVORY, fade(t, a + .3), "r"); tail and tail(im, v); credit(im, note or "Each line follows the centre of the storm in one of the 51. " + MADE); return im
TWL = {"Bristol", "Cardiff"}
def twin(t, a, L, keys, view=(-3.4, 53.4, 1250), towns=(), marks={}, note=None, wind=.5, temp=False):
    """L: [(member or group, (big words, small words), colour, second it lights up)]. Each part has its own rain (blue), snow (white, only where most of it falls as snow) and pressure; one clock"""
    f = clockwork(keys); h = at(f, keys, t); G.clear((.004, .012, .035)); X = halves(len(L)); v = View(view[0], view[1], view[2] - 6 * (t - a)); lit = []
    for (x, w), (n, s, c, on) in zip(X, L):
        e = mix(.30, 1, E(t, on, on + .7)); lit.append(e); G.tile(x, 0, w, 1440); r, sn = wet(n + "_p", n + "_s", "mw_p", h); sn = sn * np.clip((sn / np.maximum(r, .05) - .35) / .3, 0, 1); T = [(cubic(Z[n + "_t"], Z["mw_t"], h), FLD, KIND["temp"]["lut"], .55)] if temp else []
        G.map(v, fields=T + [(r, FLD, RL, .92), (sn, FLD, SL, .95)], iso=(slp(n + "_m", Z["mw_m"], h), ENS, 4, .85, 2.7, ISO), land=LAND, sea=SEA, lit=e, on=(1, 0, 0) if temp else 0); G.coast(v, "all", CA, CB, (.9 * e, .96 * e, e, .85), 2.2)
        def mk(n=n): m = np.stack([Z[n + "_m"][i] * .1 + 1000 for i in range(len(Z["mw_m"]))]).astype(np.float32); u, q = gale(m, ENS); return Silk(u, q, ENS, Z["mw_m"], lambda k: at(f, keys, a + k), keys[-1][0] - a, n=2400)
        silk(f"twin{n}", mk).draw(v, t - a, e * wind, w=2.8)
    G.tile(); im = end(); scrim(im, top=340, bottom=200, a=.62); d = when(h + .01); text(im, 2488, 1300, f"{d[0]} {d[1]} {d[2]}, {d[3]:02d}:00", "b", 54, IVORY, 1, "r")
    for (x, w), (n, s, c, on), e in zip(X, L, lit):
        for l, area, hour in marks.get(n, ()): lh(im, v, h, centres(n + "_m", "mw_m", ENS, 1 if l == "L" else -1, area, hr(hour)), l, e, (x, w))
        for q in towns: la, lo = CITY[q]; p = v.px(lo, la, 1440, w); dot(im, x + p[0], p[1], 9, IVORY, e); text(im, x + p[0] + (-20 if q in TWL else 20), p[1] - 32, q, "b", 42, IVORY, e, "r" if q in TWL else "l", shadow=5)
        text(im, x + 68, 46, s[0], "d", 112, c, max(e, .3)); text(im, x + 76, 192, s[1], "s", 48, IVORY, max(e, .3))
    credit(im, note or "Two of the 51. Lines join equal air pressure. Blue is rain, white is snow. " + MADE); return im
# ── all 51 for one town, as strands of light ──
class _Paper: m = np.array([[1 / 720., 0, -1280 / 720.], [0, -1 / 720., 1.0], [0, 0, 1.0]])
PAP = _Paper(); _RC = np.array([lin(c) for c in ((110, 120, 255), (70, 170, 255), (120, 236, 246), (255, 226, 150), (255, 160, 70), (255, 92, 84))])
def heat(x): x = np.clip(np.asarray(x, float), 0, 1) * 5; i = np.clip(x.astype(int), 0, 4); u = (x - i)[..., None]; return _RC[i] * (1 - u) + _RC[i + 1] * u
def plines(P, C, w, glow=False): n = P.shape[1] - 1; G.lines(PAP, P[:, :-1].reshape(-1, 2), P[:, 1:].reshape(-1, 2), np.repeat(C, n, 0), w=w if np.ndim(w) == 0 else np.repeat(w, n), glow=glow, plane_=True)
@lru_cache(None)
def _ts(town): return Pc(Z["ts_st"].astype(float), Z["ts_" + town].astype(float) * .01, axis=1)
def rope(t, town, a, keys, mark, on=(), title=None, yr=(-5, 14), ticks=(-4, 0, 4, 8, 12), spread=None, last=None, note=None, view=None, split=.0):
    """keys: [(film second, forecast hour the strands have reached)]; mark: the hour that colours them; on: [(member, second, words, side)] strands that light up; spread: (second, words)"""
    f = clockwork(keys); h = at(f, keys, t); hm = hr(mark); F = _ts(town); end_h = hr(last) if last else 234.; x0, x1, y0, y1 = 250., 2380., 300., 1190.; X = lambda q: x0 + np.asarray(q, float) / end_h * (x1 - x0); Y = lambda v: y1 - (np.asarray(v, float) - yr[0]) / (yr[1] - yr[0]) * (y1 - y0); la, lo = CITY[town]
    v = View(*(view or (lo - .3, la + .25, 520 - 3 * (t - a)))); G.map(v, land=LAND, sea=SEA, dim=.25); coast(v, .34, 0); hs = np.linspace(0, max(h, .5), 400); D = F(hs); P = np.stack([np.broadcast_to(X(hs), D.shape), Y(D)], -1); vm = F(hm); C = np.concatenate([heat((vm - vm.min()) / max(np.ptp(vm), 1)), np.ones((51, 1))], 1); hot = max([E(t, o[1], o[1] + .7) for o in on] or [0]); dm = 1 - .72 * hot
    g = [(x0 - 10, Y(q), x1 + 20, Y(q), .55 if q == 0 else .16) for q in ticks] + [(X(q), y0 + 10, X(q), y1, .16) for q in np.arange((24 - when(0)[3]) % 24, end_h + 1, 24)]; g = np.array(g, float); G.lines(PAP, g[:, :2], g[:, 2:4], np.concatenate([np.ones((len(g), 3)) * (.7, .86, 1), g[:, 4:]], 1), w=2.4, plane_=True); mk = E(t, a + .2, a + 1)
    K = C.copy(); K[:, 3] = .013 * dm; plines(P, K, 26, True)
    K = C.copy(); K[:, :3] = K[:, :3] * .9 + .04; K[:, 3] = .62 * dm; plines(P, K, 3.0)
    for i, s, *_ in on: e = E(t, s, s + .7); K = C[[i]].copy(); K[:, 3] = .10 * e; plines(P[[i]], K, 24, True); K[:, :3] = K[:, :3] * .8 + .12; K[:, 3] = e; plines(P[[i]], K, 8)
    im = end(bloom=.35, th=.95, vig=.12); scrim(im, top=300, a=.45)
    for q in ticks: text(im, x0 - 34, Y(q) - 30, deg(q), "b", 50, IVORY, .95 * mk, "r")
    dd = [q for q in np.arange((24 - when(0)[3]) % 24, end_h, 24)]; hd = int(hm // 24 * 24)
    for q in dd:
        if q + 12 < end_h: w = when(q + 12); c = WARM if q == hd else IVORY; text(im, X(q + 12), 1210, w[0][:3], "b", 46, c, mk, "m"); text(im, X(q + 12), 1264, str(w[1]), "s", 44, c, .9 * mk, "m")
    for i, s, w, side in on: q = float(F(hm)[i]); e = fade(t, s + .3); dot(im, X(hm), Y(q), 15, tuple(255 * np.clip(C[i, :3] * .55 + .45, 0, 1) ** (1 / 2.2)), e); text(im, X(hm) + 40, Y(q) + (-118 if side == "up" else 26), w, "d", 96, COLD if side == 'down' else WARM, e)
    title and head(im, t, a + .1, 1e9, title, None, 118); credit(im, note or f"Each strand is one of the 51, coloured by its {when(hm)[0]}. " + MADE); return im
def tiles(t, a, town, when_, on, title, sub, cam=(-3.0, 54.6, 1300), note=None):
    """the same moment, in each of the last forecasts, oldest first. on: {index: second it stands out}"""
    N = len(J["hist"]); w = 2560 / N; v = View(cam[0], cam[1] - .035 * (t - a), cam[2] * np.exp(-.011 * (t - a)))      # always gliding
    G.clear((.004, .012, .035)); A = [a + .15 + i * .16 for i in range(N)]; hot = max([E(t, s, s + .5) for s in on.values()] or [0]); lit = [E(t, A[i], A[i] + .5) * mix(1, mix(.42, 1, E(t, on[i], on[i] + .5)) if i in on else .42, hot) for i in range(N)]
    for i in range(N): G.tile(i * w + 4, 330, w - 8, 720); G.map(v, fields=[(cv2.GaussianBlur(Z["hist_t"][i].astype(np.float32) * .1, (0, 0), .8), FLD, KIND["temp"]["lut"], .92)], iso=(cv2.GaussianBlur(Z["hist_m"][i].astype(np.float32) * .1 + 1000, (0, 0), .9), ENS, 4, .55, 2.0, ISO), land=LAND, sea=SEA, on=1, lit=max(lit[i], .02)); G.coast(v, "all", CA, CB, (.9 * lit[i], .96 * lit[i], lit[i], .85), 2.0)
    G.tile(); im = end(); head(im, t, a, 1e9, title, sub, 118); la, lo = CITY[town]
    for i, (iso, T) in enumerate(J["hist"]): x = i * w + w / 2; q = lit[i]; d = np.datetime64(iso); s = str(d); e = T[town]; c = WARM if e >= 4 else COLD; text(im, x, 1064, deg(e), "d", 170 if i in on else 130, c, q, "m"); text(im, x, 1064 + 226, f"{int(s[8:10])} {MON[int(s[5:7]) - 1][:3]}, {'midday' if s[11:13] == '12' else 'midnight'}", "s", 40, IVORY, q, "m")
    credit(im, note or "The main ECMWF forecast, every twelve hours, all for the same moment. ECMWF open data"); return im
def roads(t, a, L, keys, view=(-7.5, 57.6, 3000), marks={}, town=None, note=None):
    """L: [(group or member, words, colour, second it lights up, second it dims)]. Two ways it can go: pressure, wind and rain, each in its own half"""
    f = clockwork(keys); h = at(f, keys, t); G.clear((.004, .012, .035)); X = halves(len(L)); v = View(view[0], view[1], view[2] - 6 * (t - a)); lit = []
    for (x, w), (n, s, c, on, off) in zip(X, L):
        e = mix(.30, 1, E(t, on, on + .8)) * mix(1, .45, E(t, off, off + .8)); lit.append(e); G.tile(x, 0, w, 1440); G.map(v, fields=[(cubic(Z[n + "_t"], Z["mw_t"], h), FLD, KIND["temp"]["lut"], .92)], on=1, iso=(slp(n + "_m", Z["mw_m"], h), ENS, 4, .95, 3.0, ISO), land=LAND, sea=SEA, lit=e); G.coast(v, "all", CA, CB, (.9 * e, .96 * e, e, .85), 2.2)
        def mk(n=n): m = np.stack([Z[n + "_m"][i] * .1 + 1000 for i in range(len(Z["mw_m"]))]).astype(np.float32); u, q = gale(m, ENS); return Silk(u, q, ENS, Z["mw_m"], lambda k: at(f, keys, a + k), keys[-1][0] - a, n=2600)
        silk(f"road{n}", mk).draw(v, t - a, e * 1.0, w=3.4)
    G.tile(); im = end(); scrim(im, top=360, bottom=230, a=.62); d = when(h + .01); text(im, 2488, 1300, f"{d[0]} {d[1]} {d[2]}, {d[3]:02d}:00", "b", 54, IVORY, 1, "r")
    for (x, w), (n, s, c, on, off), e in zip(X, L, lit):
        for l, area, hour in marks.get(n, ()): lh(im, v, h, centres(n + "_m", "mw_m", ENS, 1 if l == "L" else -1, area, hr(hour)), l, e, (x, w))
        town and press(im, v, slp(n + "_m", Z["mw_m"], h), ENS, town, e if e > .5 else 0, (x, w), sub=town)
        text(im, x + 68, 46, s[0], "d", 124, c, max(e, .3)); text(im, x + 76, 204, s[1], "s", 50, IVORY, max(e, .3))
    key(im, "temp", fade(t, a + .3), x=80, y=1262, w=84); credit(im, note or "The coldest and the mildest quarter of the 51, averaged. " + MADE); return im
def models(t, a, L, keys, town=None, view=(-3.6, 54.6, 1420), title=None, note=None, temp=True, storm=None):
    """L: [(aifs, gfs, ukmo or hr, big name, small name, second it lights up)], coloured by temperature (temp=False: rain, snow and pressure only), one clock for all. storm: (area W S E N, hour) marks the storm in each"""
    f = clockwork(keys); h = at(f, keys, t); G.clear((.004, .012, .035)); X = halves(len(L)); v = View(*view[:2], view[2] - 6 * (t - a)); lit = []
    for (x, w), (n, *_, on) in zip(X, L):
        e = mix(.26, 1, E(t, on, on + .7)); lit.append(e); m = n == "hr"; T, S = (Z["hr_t"], Z["hr_st"]) if m else (Z[n + "_t"], Z[n + "_st"]); G.tile(x, 0, w, 1440); r, s = wet(n + "_p", n + "_s", n + "_st", h)
        G.map(v, fields=([(cubic(T, S, h), HRT if m else FLD, KIND["temp"]["lut"], .90)] if temp else []) + [(r, HRB if m else FLD, RL, .85), (s, HRB if m else FLD, SL, .9)], iso=(slp(n + "_m", S, h), HRB if m else ENS, 4, .85, 2.6, ISO), land=LAND, sea=SEA, lit=e, on=(1, 0, 0) if temp else 0); G.coast(v, "all", CA, CB, (.9 * e, .96 * e, e, .85), 2.2)
    G.tile(); im = end(); scrim(im, top=330, bottom=300, a=.62); d = when(h + .01)
    for (x, w), (n, big_, low, on), e in zip(X, L, lit): text(im, x + 56, 60, big_, "d", 104, IVORY, e); text(im, x + 62, 196, low, "s", 44, SAND, e)
    text(im, 2488, 1236, f"{d[0]} {d[1]} {d[2]}, {d[3]:02d}:00", "b", 58, IVORY, 1, "r"); temp and key(im, "temp", fade(t, a + .3)); credit(im, note)
    if storm: [lh(im, v, h, centres(n + "_m", n + "_st", HRB if n == "hr" else ENS, 1, storm[0], hr(storm[1])), "L", e, (x, w)) for (x, w), (n, *_), e in zip(X, L, lit)]
    return im
def ending(t, cam, keys, name, words, a, note=None):
    """a calm map for the last seconds: words only in the top third, so two films can sit below"""
    im = flow(t, cam, keys, name, clock=False, wind=1.1, rain=.55, note=note); f = E(t, DUR - .9, DUR - .05); [rise(im, t, a + i * .5, 1e9, 72, 60 + i * 150, s, "d", 136, c) for i, (s, c) in enumerate(words)]; return (im * (1 - f)).astype(np.uint8) if f > 0 else im
IDENT = _ID.start(TM)
def ident(t, im):
    """the last scene: give it the map that is still moving underneath"""
    return im if t < IDENT else _ID.over(im, t - IDENT, DUR - t, text, rise, fade, ease)
# ═════════════ making pictures ═════════════
SPAN = [-1e9, 1e9]
def br(t):
    """the time to choose a scene's half by: while two halves dissolve, each keeps to its own. Write `if br(t) < k`, never `if t < k`"""
    return min(max(t, SPAN[0]), SPAN[1])
def run(CUT, argv=None):
    """CUT: [(second, scene, seconds of crossfade)]
    --stills OUT t t ... (a second, beat+1.5, or beat*0.5) | --sheet OUT (every beat, one late in each) | --part i n OUT | --clip a b FILE | --motion a b"""
    def frame(f):
        t = f / FPS; i = max(k for k, c in enumerate(CUT) if t >= c[0] - c[2] / 2 or k == 0); a, fn, d = CUT[i]; go = lambda j: (SPAN.__setitem__(slice(None), [CUT[j][0], CUT[j + 1][0] - 1e-6 if j + 1 < len(CUT) else 1e9]), CUT[j][1](t))[1]; im = go(i)
        if d and t < a + d / 2 and i: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, go(i - 1), 1 - u, 0)
        return im
    def write(file, a, b):
        import imageio_ffmpeg; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-g", "60", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", file], stdin=subprocess.PIPE); s = time.time()
        for k in range(a, b): p.stdin.write(frame(k).tobytes()); (k - a) % 60 or print(k - a, b - a, round(time.time() - s), flush=True)
        p.stdin.close(); assert p.wait() == 0
    A = argv or sys.argv; N = int(round(DUR * FPS)); sec = lambda q: float(q) if q[0].isdigit() else b0(q.split("+")[0]) + float(q.split("+")[1]) if "+" in q else mix(b0(q.split("*")[0]), b1(q.split("*")[0]), float(q.split("*")[1]))
    if A[1] in ("--stills", "--sheet"):
        os.makedirs(A[2], exist_ok=True); bad = 0
        for q in (A[3:] if A[1] == "--stills" else [f"{b['id']}*{s}" for b in TM["beats"] for s in (.35, .92)] + [str(DUR - 5)]):
            t = sec(q); s = time.time(); BOXES.clear()
            try: im = frame(int(t * FPS)); c = clash(); cv2.imwrite(f"{A[2]}/{t:06.1f}_{q.split('*')[0].split('+')[0]}.jpg", im[..., ::-1], [1, 92]); print(q, round(t, 1), f"{time.time() - s:.2f} s", *c, flush=True)
            except Exception: import traceback; bad += 1; print("FAILED", q, traceback.format_exc()[-900:], flush=True)
        sys.exit(bad)
    elif A[1] == "--part": i, n = int(A[2]), int(A[3]); os.makedirs(A[4], exist_ok=True); write(f"{A[4]}/part_{i:03d}.mp4", N * i // n, N * (i + 1) // n)
    elif A[1] == "--clip": write(A[4], int(sec(A[2]) * FPS), int(sec(A[3]) * FPS))
    elif A[1] == "--motion":
        p, D = None, []
        for k in range(int(sec(A[2]) * FPS), int(sec(A[3]) * FPS)): im = frame(k).astype(np.int16); D += [] if p is None else [(np.abs(im - p).mean(), k / FPS)]; p = im
        d = np.array([x[0] for x in D]); m = np.array([np.median(d[max(0, i - 20):i + 21]) for i in range(len(d))]); r = d / np.maximum(m, .15); print("median change", round(float(np.median(d)), 2), "frozen frames", int((d < .002).sum()), "jumps", [(round(D[i][1], 2), round(float(d[i]), 1), round(float(r[i]), 1)) for i in np.argsort(-r)[:8] if r[i] > 2.2])
