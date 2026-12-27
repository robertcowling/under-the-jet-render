"""New Year 2027: 51 forecasts of one night. Flat maps only, straight from the model grids. Every number on screen comes out of the pack, so a new run needs no edits here.
python episodes/new-year-2027/film.py --stills OUT t t ... | --part i n OUT   (UTJ_H=1440 for the final size)"""
import json, os, sys, time
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path[:0] = [ROOT, HERE]
from utj.flat import *; from utj.flat import plane; from utj.type import *; from utj.type import text as _text
Flat.world = lambda s: None                                           # no globe here: skip its pictures
H = int(os.environ.get("UTJ_H", 720)); W = H * 16 // 9; FPS = 60; DD = os.environ.get("UTJ_NY", f"{ROOT}/cache/gl/ny")
G = Flat(W, H); G.ground(cv2.imread(f"{DD}/ground.jpg")[..., ::-1], cv2.imread(f"{DD}/sea.png", 0), (-70., 22., 75., 80.))
Z = dict(np.load(f"{DD}/pack.npz")); J = json.loads(str(Z.pop("J"))); _l = np.load(f"{DD}/lines.npz"); CA, CB, BA, BB_ = [_l[k] for k in ("ca", "cb", "ba", "bb")]
TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]; b0 = lambda b: BT[b]["start"]; b1 = lambda b: BT[b]["end"]
def cue(b, w, n=0): return [x[0] for x in BT[b]["words"] if x[2].lower().strip(".,?!%") in w.split("|")][n]
def mix(a, b, u): return a + (b - a) * u
def E(t, a, z): return float(ease((t - a) / (z - a)))
def text(im, x, y, s, k="s", z=36, col=IVORY, a=1.0, an="l", dy=0.0): _text(im, x, y, s, k, z, col, a, an, 0, dy, 1.5 if k != "d" else 1.15)
def rise(im, t, a, z, x, y, s, k="d", size=120, col=IVORY, an="l", by=24): text(im, x, y, s, k, size, col, fade(t, a, z, .55, .35), an, by * (1 - float(out((t - a) / .9))))
def big(im, t, a, z, x, y, s, size, col=IVORY, an="l"): rise(im, t, a, z, x, y, s, "d", size, col, an)
def credit(im, s): text(im, 72, 1372, s, "s", 25, IVORY, .92)
BLUE, AMBER, SNOW, HOT = (130, 210, 255), (255, 178, 84), (236, 246, 255), (255, 112, 90)
T0 = np.datetime64(J["run"]); h_ = lambda iso: float((np.datetime64(iso) - T0) / np.timedelta64(1, "m")) / 60; MID = h_("2027-01-01T00:00")
DAYS, MON = "Thursday Friday Saturday Sunday Monday Tuesday Wednesday".split(), "January February March April May June July August September October November December".split()
def when(h): d = T0 + np.timedelta64(int(round(h * 60)), "m"); s = str(d); return DAYS[int(d.astype("datetime64[D]").astype(int)) % 7], int(s[8:10]), MON[int(s[5:7]) - 1], int(s[11:13]), int(s[14:16])
def clock(im, t, h, a=1.0, small=None):
    w, d, m, hh, _ = when(h + .01); text(im, 78, 66, small or f"{hh:02d}:00 GMT", "s", 34, SAND, a); text(im, 72, 106, f"{w} {d} {m}", "d", 92, IVORY, a)
_m = when(0); MADE = f"Forecast made {_m[1]} {_m[2]}, {_m[3]:02d}:00 GMT: ECMWF open data"
# ── colours ──
TL = lut([(-20, (150, 120, 225, .90)), (-10, (92, 104, 236, .90)), (-5, (44, 112, 240, .90)), (-1, (40, 142, 240, .88)), (1, (48, 172, 226, .86)), (3.5, (60, 186, 178, .84)), (6, (128, 190, 96, .84)), (9, (240, 178, 60, .86)), (13, (244, 120, 56, .88)), (20, (230, 76, 74, .9))])
RL = lut([(0, (86, 170, 255, 0)), (.18, (86, 170, 255, 0)), (.7, (74, 160, 255, .60)), (2.5, (40, 116, 255, .88)), (7, (34, 72, 235, .96)), (14, (136, 62, 226, 1)), (28, (240, 84, 200, 1))])
SL = lut([(0, (255, 255, 255, 0)), (.18, (255, 255, 255, 0)), (.7, (255, 255, 255, .80)), (3, (255, 255, 255, 1)), (12, (255, 220, 246, 1))])
AL = lut([(0, (255, 255, 255, 0)), (.55, (255, 255, 255, 0)), (1.1, (226, 242, 255, .82)), (4, (255, 255, 255, 1)), (10, (222, 206, 255, 1)), (20, (190, 140, 250, 1)), (40, (150, 90, 235, 1))])
PL = lut([(0, (60, 120, 220, 0)), (6, (60, 120, 220, .0)), (14, (60, 120, 236, .66)), (34, (70, 150, 246, .88)), (58, (120, 196, 250, .95)), (80, (226, 244, 255, 1)), (100, (255, 255, 255, 1))])
WL = lut([(0, (60, 120, 220, 0)), (4, (60, 130, 235, .05)), (25, (70, 150, 250, .70)), (60, (52, 96, 245, .88)), (100, (126, 70, 230, .95))])
DL = lut([(0, (60, 40, 140, 0)), (3.0, (70, 50, 170, .0)), (5.5, (130, 60, 190, .45)), (8.5, (226, 70, 130, .80)), (12, (255, 140, 70, .92)), (15.5, (255, 236, 150, 1))])
CL = lut([(0, (70, 160, 255, 0)), (4, (90, 180, 255, .25)), (15, (70, 170, 250, .72)), (35, (40, 120, 250, .86)), (70, (60, 70, 225, .93)), (120, (150, 60, 215, 1)), (200, (240, 80, 180, 1)), (320, (255, 190, 90, 1))])
ML = lut([(0, (236, 214, 150, .75)), (8, (240, 224, 160, .8)), (16, (150, 214, 200, .85)), (28, (80, 176, 250, .9)), (45, (44, 110, 245, .95)), (70, (90, 60, 220, 1)), (110, (190, 70, 210, 1))])
RD = lut([(0, (90, 190, 255, 0)), (4, (90, 190, 255, .0)), (22, (80, 180, 255, .75)), (60, (40, 120, 255, .95)), (100, (70, 220, 150, 1)), (125, (250, 230, 80, 1)), (150, (255, 140, 60, 1)), (190, (250, 70, 90, 1))])
BIG, BOX, HRB, RDB, GRB = (-50., 28., 45., 75.), (-25., 34., 35., 66.), (-60., 26., 50., 78.), (-13., 48., 4.5, 61.5), (-20., 46., 13., 64.)
ISO = (.86, .93, 1.0); LAND = .92; SEA = (.014, .060, .165)
# ── fields between the hours: pressure on a smooth curve, rain carried along by its own movement ──
def cubic(A, S, h, k=.1, o=0.0):
    x = float(np.interp(h, S, np.arange(len(S)))); i = int(np.clip(np.floor(x), 0, len(S) - 2)); u = x - i; p = [A[..., int(np.clip(i + j, 0, len(S) - 1)), :, :].astype(np.float32) for j in (-1, 0, 1, 2)]
    return (p[1] + .5 * u * (p[2] - p[0] + u * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + u * (3 * (p[1] - p[2]) + p[3] - p[0])))) * k + o
def slp(n, S, h): return cv2.GaussianBlur(cubic(Z[n], S, h, .1, 1000), (0, 0), 1.6 if n == "hr_m" else .9)
@lru_cache(24)
def _rate(p, s, i, st):
    """rain and snow in one step, as mm in 3 hours, and how it moves to the next step"""
    S = Z[st]; f = lambda n, j: np.maximum(Z[n][j + 1].astype(np.float32) - Z[n][j], 0) * .1 * 3 / (S[j + 1] - S[j]); j = min(i + 1, len(S) - 2); a, b = f(p, i), f(p, j); sa, sb = f(s, i), f(s, j); g = lambda q: (np.clip(np.log1p(cv2.GaussianBlur(q, (0, 0), 1.2) * 3) / 4, 0, 1) * 255).astype(np.uint8)
    fl = cv2.calcOpticalFlowFarneback(g(a), g(b), None, .5, 5, 31, 4, 7, 1.5, cv2.OPTFLOW_FARNEBACK_GAUSSIAN); return a, b, sa, sb, cv2.GaussianBlur(fl, (0, 0), 6)
@lru_cache(4)
def _xy(h, w): return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
def wet(p, s, st, h):
    """(rain, snow) carried smoothly between the model's own steps"""
    S = Z[st].astype(float); c = (S[1:] + S[:-1]) / 2; x = float(np.clip(np.interp(h, c, np.arange(len(c))), 0, len(c) - 1.001)); i = int(x); u = x - i; a, b, sa, sb, fl = _rate(p, s, i, st); X, Y = _xy(*a.shape); w = lambda q, k: cv2.remap(q, X + fl[..., 0] * k, Y + fl[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); k = float(ease(u)) * .5 + u * .5
    return w(a, -u) * (1 - k) + w(b, 1 - u) * k, w(sa, -u) * (1 - k) + w(sb, 1 - u) * k
def coast(v, a=1.0, bord=.45, w=2.0):
    G.coast(v, "all", CA, CB, (.90, .96, 1.0, .82 * a), w)
    if bord: G.coast(v, "bord", BA, BB_, (.90, .96, 1.0, bord * a), w * .65)
def rainmap(v, m, box, r, s, rb, op=1.0, land=LAND, dim=1.0, iw=2.6, step=4):
    G.map(v, fields=[(r, rb, RL, op), (s, rb, SL, op)], iso=(m, box, step, .92, iw, ISO), land=land, sea=SEA, dim=dim)
def end(**k): d = dict(bloom=.22, th=.9, vig=.16, sat=1.10); d.update(k); return G.end(**d)
def on(p, m=60): return m < p[0] < 2560 - m and 200 < p[1] < 1330
def tag(im, v, lo, la, top, low=None, a=1.0, col=IVORY, size=64, an="l", dx=26, dy=-34, dot=True):
    """a place, its number, its name"""
    p = v.px(lo, la)
    if a <= .01 or not (-50 < p[0] < 2610 and -50 < p[1] < 1490): return
    if dot: q = H / 1440; c = (int(round(p[0] * q * 16)), int(round(p[1] * q * 16))); o = im.copy() if a < .99 else im; cv2.circle(o, c, int(11 * q * 16), (16, 30, 60), -1, cv2.LINE_AA, 4); cv2.circle(o, c, int(7.5 * q * 16), tuple(int(x) for x in col), -1, cv2.LINE_AA, 4); a < .99 and np.copyto(im, cv2.addWeighted(o, a, im, 1 - a, 0))
    s = -1 if an == "r" else 1; text(im, p[0] + s * dx, p[1] + dy, top, "b", size * .92, col, a, an); low and text(im, p[0] + s * (dx + 3), p[1] + dy + size * 1.10, low, "s", 36, IVORY, a, an)
@lru_cache(None)
def centres(n, st, box, sg=1, area=(-15, 50, 10, 66), at=0.0, rad=.8):
    """the deepest low (sg 1) or strongest high (sg -1) inside an area (W S E N) at one hour, then followed both ways, hour by hour"""
    from scipy.ndimage import gaussian_filter1d
    S = Z[st].astype(float); h = np.arange(np.ceil(S[0]), S[-1] + .1, 1.0); nz = Z[n].shape; la, lo = np.linspace(box[3], box[1], nz[-2]), np.linspace(box[0], box[2], nz[-1]); LO, LA = np.meshgrid(lo, la); F = {}
    fl = lambda x: F.setdefault(x, sg * cv2.GaussianBlur(slp(n, S, x), (0, 0), 1.2)); k0 = int(np.argmin(np.abs(h - at))); ok = (LO > area[0]) & (LO < area[2]) & (LA > area[1]) & (LA < area[3]); r = {}
    j = np.unravel_index(np.where(ok, fl(h[k0]), 1e9).argmin(), LO.shape)
    for way in (1, -1):
        c, d = (LO[j], LA[j]), np.zeros(2); k = k0
        while 0 <= k < len(h):
            g = fl(h[k]); e = (c[0] + d[0], c[1] + d[1]); q = np.unravel_index((g + (((LO - e[0]) * np.cos(np.radians(e[1]))) ** 2 + (LA - e[1]) ** 2) * .5 / rad ** 2).argmin(), g.shape); nw = (LO[q], LA[q]); d = d * .8 + .2 * np.subtract(nw, c); c = nw; r[k] = (*c, sg * g[q]); k += way
    r = np.array([r[k] for k in range(len(h))]); js = np.hypot(np.diff(r[:, 0]) * np.cos(np.radians(r[1:, 1])), np.diff(r[:, 1])) > 2.6; lo_ = max([k + 1 for k in range(k0) if js[k]] or [0]); lo_ = max(lo_, int(r[:k0 + 1, 2].argmax()) + 2 if sg > 0 and k0 > 3 and r[:k0 + 1, 2].argmax() > 2 else 0); hi_ = min([k for k in range(k0, len(js)) if js[k]] or [len(h) - 1]); r, h = r[lo_:hi_ + 1], h[lo_:hi_ + 1]      # a jump is another storm: stop there
    return h, np.stack([gaussian_filter1d(r[:, k], 3 if k < 2 else 2) for k in range(3)], 1)
def lh(im, v, h, tr, L, a=1.0):
    T, R = tr; a *= float(np.clip((h - T[0]) / 2 + 1, 0, 1) * np.clip((T[-1] - h) / 2 + 1, 0, 1)); x, y, p = (np.interp(h, T, R[:, k]) for k in range(3)); q = v.px(x, y)
    if on(q, 90): text(im, q[0], q[1] - 62, L, "d", 118, HOT if L == "L" else AMBER, a, "m"); text(im, q[0], q[1] + 62, f"{p:.0f}", "b", 32, IVORY, a, "m")
# ── the wall of fifty-one ──
SH = np.array(J["share"]); SNOWY, BARE = J["snowy"], J["bare"]; NC, NR = 9, 6; ORD = [i for i in range(51) if i not in (SNOWY, BARE)]; ORD[2 * NC + 4:2 * NC + 4] = [SNOWY, BARE]; ORD = np.array(ORD); RANK = np.lexsort((np.arange(51), -SH))
POS = np.zeros((51, 2)); POS[ORD] = [(i % NC, i // NC) for i in range(51)]; PO2 = np.zeros((51, 2)); PO2[RANK] = [(i % NC, i // NC) for i in range(51)]
TV = View(-3.0, 54.6, 1420); _n = (CA[:, 0] > -22) & (CA[:, 0] < 16) & (CA[:, 1] > 45) & (CA[:, 1] < 65); NEAR = ("near", CA[_n], CB[_n])
@lru_cache(2)
def _grow(h): return np.maximum(cubic(Z["grow"], Z["grow_st"], h), 0)
def wall(h, z=1.0, fx=1280., fy=720., ph=240., order=0.0, only=None, dim=1.0, gap=7):
    """fx, fy: the point of the wall in the middle of the picture; z: how close; ph: height of a row. Returns where each tile landed"""
    G.clear((.006, .016, .045)); pw = 2560 / NC; g = _grow(round(h * 2) / 2); ms = cubic(Z["mem"], Z["mem_steps"], h, .1, 1000); R = {}
    for i in range(51):
        if only is not None and i not in only: continue
        c = POS[i] * (1 - order) + PO2[i] * order; x, y = 1280 + (c[0] * pw - fx) * z, 720 + (c[1] * ph - fy) * z; w, hh = pw * z, ph * z
        if x > 2560 or y > 1440 or x + w < 0 or y + hh < 0: continue
        R[i] = (x, y, w, hh); e = gap * min(z, 2) / 2; G.tile(x + e, y + e, w - 2 * e, hh - 2 * e); px = hh / 1440; G.map(TV, fields=[(g[i], GRB, AL, 1)], iso=(ms[i], BIG, 4, .55, max(1.1, 2.6 * min(1, z / 4)), ISO), land=1.0, sea=SEA, dim=dim, on=1); G.coast(TV, *NEAR, (.9, .96, 1, .8), max(1.0, 2.2 * min(1, z / 4)))
    G.tile(); return R
PWZ = 2560 / NC; CX, CY = 5 * PWZ, 2.5                                   # the seam between the two heroes: column 5, middle of row 2
def hook(t):
    a = b0("hook2"); k = cue("hook2", "fifty-one|51") - .35; u = E(t, k, k + 2.6); h = MID + 11 + 36.9 * float(np.clip((t + .3) / (a - .6), 0, 1)) ** .75; z = float(np.exp(mix(np.log(4.5), 0, u))); ph = mix(1440 / 4.5, 240, u); R = wall(h, z, mix(CX, 1280, u), mix(CY * ph, 720, u), ph, only=None if u > 0 else {SNOWY, BARE}); im = end(); q = 1 - E(t, k - .2, k + .4)
    for i, x, n, c in ((SNOWY, 78, "This one: white", SNOW), (BARE, 1280 + 60, "This one: green", AMBER)): text(im, x, 84, n, "d", 118, c, q)
    text(im, 82, 232, f"England with snow: {SH[SNOWY]:.0f}%", "s", 44, IVORY, q); text(im, 1344, 232, f"England with snow: {SH[BARE]:.0f}%", "s", 44, IVORY, q); d = when(h); text(im, 1280, 1290, f"{d[0]} {d[1]} {d[2]}", "d", 62, IVORY, q, "m"); big(im, t, k + 1.7, 1e9, 1730, 1236, "Fifty-one forecasts.", 72, IVORY); rise(im, t, k + 2.1, 1e9, 1734, 1334, "Which one do you believe?", "s", 40, AMBER); return im
def tiles(t):
    a, z_ = S_("wall"), b0("wall2") - .3; k = cue("wall1", "tile") - .4; u = E(t, a + .2, a + 2.6) * (1 - E(t, k, k + 2.8)); z = float(np.exp(mix(0, np.log(5.2), u))); c = POS[SNOWY] + .5; wall(MID + 47.9, z, mix(1280, c[0] * PWZ, u), mix(720, c[1] * 240, u)); im = end(); o = 1 - E(t, a, a + .5); text(im, 1730, 1236, "Fifty-one forecasts.", "d", 72, IVORY, o); text(im, 1734, 1334, "Which one do you believe?", "s", 40, AMBER, o); big(im, t, a + 1.7, k, 72, 96, "The map that goes round", 130); rise(im, t, a + 2.2, k, 80, 262, f"Run {SNOWY + 1} of 51. A real forecast, on its own", "s", 44, SAND); q = E(t, k + 1.6, k + 2.4); text(im, 1730, 1236, "One tile.", "d", 72, IVORY, q); text(im, 1734, 1334, "Fifty others.", "s", 40, AMBER, q); return im
# ── fifty-one lines ──
@lru_cache(None)
def _mm(k): S = Z["mem_steps"]; return Z["mem"][:, k].astype(np.float32) * .1 + 1000
def contour(A, box, v, cols, w, view, a=1.0):
    """the line of one value in each of many maps at once (marching squares, only where the line runs)"""
    n, r, c = A.shape; O = A > v; k = O[:, :-1, :-1].astype(np.int8) + O[:, :-1, 1:] + O[:, 1:, 1:] + O[:, 1:, :-1]; m, y, x = np.nonzero((k > 0) & (k < 4)); p, q, s, u = A[m, y, x] - v, A[m, y, x + 1] - v, A[m, y + 1, x + 1] - v, A[m, y + 1, x] - v; dx, dy = (box[2] - box[0]) / (c - 1), (box[3] - box[1]) / (r - 1)
    f = lambda a_, b_: a_ / np.where(np.abs(a_ - b_) < 1e-6, 1e-6, a_ - b_); e = [(p > 0) != (q > 0), (q > 0) != (s > 0), (u > 0) != (s > 0), (p > 0) != (u > 0)]; X = [x + f(p, q), x + 1.0, x + f(u, s), x + 0.0]; Y = [y + 0.0, y + f(q, s), y + 1.0, y + f(p, u)]; P0, P1, M_ = [], [], []; pt = lambda g, o: np.stack([box[0] + X[g][o] * dx, box[3] - Y[g][o] * dy], 1)
    for g in range(4):
        for h in range(g + 1, 4):
            l, l2 = sorted({0, 1, 2, 3} - {g, h}); o = np.nonzero(e[g] & e[h] & ~(e[l] & e[l2]))[0]
            if len(o): P0.append(pt(g, o)); P1.append(pt(h, o)); M_.append(m[o])
    if M_: C = cols[np.concatenate(M_)].copy(); C[:, 3] *= a; G.lines(view, np.concatenate(P0), np.concatenate(P1), C, w=w)
_md = np.array([np.interp(MID + 24, Z["lon_steps"], x) for x in Z["lon_t"]]); _rk = np.argsort(np.argsort(_md)) / 50.; _cs = [np.array(c, float) for c in ((70, 150, 255), (120, 225, 250), (250, 240, 200), (255, 180, 80), (255, 96, 80))]
def camp(x): x = np.asarray(x, float) * 4; i = np.clip(x.astype(int), 0, 3); u = (x - i)[..., None]; c = np.array(_cs); return ((c[i] * (1 - u) + c[i + 1] * u) / 255) ** 2.2
MC = np.concatenate([camp(np.clip((_md + 1) / 11, 0, 1)), np.full((51, 1), .85)], 1)          # each run keeps one colour: how warm it leaves London
def strands(v, h, vals=(984, 1000, 1016, 1032), a=1.0, w=2.6):
    A = cubic(Z["mem"], Z["mem_steps"], h, .1, 1000).transpose(1, 2, 0); A = cv2.resize(cv2.GaussianBlur(A, (0, 0), .8), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC).transpose(2, 0, 1); B = (BIG[0] - .125, BIG[1] - .125, BIG[2] + .125, BIG[3] + .125)
    for p in vals: contour(A, B, p, MC, w, v, a)
def promise(t):
    a, z = b0("wall2") - .3, Z_("wall"); k1, k2 = cue("wall2", "where") - .3, cue("wall2", "exact") - .5; h0 = float(Z["mem_steps"][0]); h = h0 + 2 + (MID + 66 - h0) * E(t, k1 - .6, k2 - .2); v = path([(a - 1, -6, 53, 3100, 0, 0, 0, 0), (k2, -8, 54, 2900, 0, 0, 0, 0), (z + 1, -12, 57, 2350, 0, 0, 0, 0)])(t); u = E(t, k2 - .2, k2 + .7); hh = MID
    if u < 1: G.map(v, land=LAND, sea=SEA, dim=.62); coast(v, .7, .2); strands(v, h); im = end(bloom=.3)
    if u > 0: G.map(v, fields=[(cubic(Z["sd"], Z["steps"], hh, .01), BIG, DL, 1)], land=LAND, sea=SEA, dim=.9); coast(v, .9, .3); i2 = end(bloom=.35); im = i2 if u >= 1 else cv2.addWeighted(im, 1 - u, i2, u, 0)
    big(im, t, a + .4, k1, 72, 96, "Where they agree", 150); big(im, t, k1 + .2, k2 - .2, 72, 96, "Where they fall apart", 150); big(im, t, k2 + .3, 1e9, 72, 96, "Where it starts", 150, AMBER); credit(im, "Each colour is one of the 51 runs. " + MADE); return im
# ── two days of real rain ──
_rt = [np.datetime64(x.replace(" ", "T")) for x in J["radar_t"]]; _lon = lambda d: (DAYS[int(d.astype("datetime64[D]").astype(int)) % 7], str(d)[11:16])
def radar(t):
    a, z = S_("now"), Z_("now"); n = len(Z["radar"]); i = int(np.clip((t - a) * 60 // 3, 0, n - 1)); v = path([(a - 1, -3.4, 55.0, 1560, 0, 0, .18, 0), (z + 1, -3.0, 54.2, 1240, 0, 0, .16, 0)])(t); G.map(v, fields=[(Z["radar"][i].astype(np.float32), RDB, RD, 1)], land=1.0, sea=SEA, dim=.96); coast(v, 1, .5); im = end(bloom=.3, th=.8); d, c = _lon(_rt[i]); text(im, 78, 66, "What really fell", "s", 40, SAND); text(im, 72, 116, d, "d", 120, IVORY); text(im, 72, 262, c, "d", 120, BLUE); q = E(t, cue("now1", "maths") - 1.2, cue("now1", "maths") - .5) if any("maths" in w[2] for w in BT["now1"]["words"]) else 0; text(im, 72, 1180, "From here, it's maths.", "d", 96, AMBER, q); credit(im, "Rain radar: Met Office, one picture every 15 minutes"); return im
# ── the week, one computer, one answer ──
@lru_cache(1)
def drift():
    """specks of air carried by the forecast wind: where each one is, every half hour"""
    S = Z["hr_st"].astype(float); T = np.arange(0, MID + 14, .5); rg = np.random.default_rng(7); n = 5200; LF = 44; P = np.zeros((len(T), n, 2), np.float32); ph = rg.integers(0, LF, n); lo, la = rg.uniform(-32, 24, n), rg.uniform(41, 66, n); sp = np.zeros((len(T), n), np.float32); A = np.zeros((len(T), n), np.float32)
    for k, h in enumerate(T):
        b = (k + ph) % LF == 0; lo[b], la[b] = rg.uniform(-32, 24, b.sum()), rg.uniform(41, 66, b.sum()); P[k, :, 0], P[k, :, 1] = lo, la; x = float(np.interp(h, S, np.arange(len(S)))); i = min(int(x), len(S) - 2); u = x - i; X, Y = ((lo + 60) * 2).astype(np.float32), ((78 - la) * 2).astype(np.float32); f = lambda q: cv2.remap((q[i] * (1 - u) + q[i + 1] * u).astype(np.float32) * .01, X[None], Y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]; U, V = f(Z["hr_u"]), f(Z["hr_v"]); sp[k] = np.hypot(U, V); g = ((k + ph) % LF) / LF; A[k] = np.clip(np.minimum(g / .2, (1 - g) / .25), 0, 1); lo += U * 1800 / 111320 / np.cos(np.radians(la)); la += V * 1800 / 111320
    return P, sp, A, ph, LF
def air(v, h, a=1.0, tail=9):
    P, sp, A, ph, LF = drift(); x = h * 2; k = int(x); u = x - k; q = []
    for j in range(tail):
        i, i2 = k - j, k - j + 1
        if i < 1 or i2 >= len(P): continue
        age = (i + ph) % LF; ok = (age < LF - 1) & (age > 0); p1 = P[i] * (1 - u) + P[i2] * u; p0 = P[i - 1] * (1 - u) + P[i] * u; s = np.clip((sp[i] - 3) / 13, 0, 1); al = A[min(k, len(A) - 1)] * (1 - j / tail) * s * a * .75; o = ok & (al > .02); q.append((p0[o], p1[o], np.concatenate([np.ones((o.sum(), 3)) * (.86, .95, 1.0), al[o, None]], 1)))
    if q: G.lines(v, *(np.concatenate([r[i] for r in q]) for i in range(3)), w=2.4)
def week(t):
    a, z = S_("week"), Z_("week"); k = cue("week2", "wednesday"); w3 = b0("week3"); key = [(a - 1, 3), (b0("week1"), 12), (k - .6, h_("2026-12-29T18:00")), (k + 4.2, h_("2026-12-30T21:00")), (w3 + 4.5, h_("2026-12-31T06:00")), (z + 1, h_("2026-12-31T21:00"))]; from scipy.interpolate import PchipInterpolator as PI; h = float(PI(*zip(*key))(t))
    v = path([(a - 1, -10, 52.5, 3500, 18, 0, 0, 0), (k - 1.5, -8, 54, 3150, 18, 0, 0, 0), (w3, -4, 56.5, 2350, 12, 0, 0, 0), (z + 1, -4, 55.5, 2050, 8, 0, 0, 0)])(t); r, s = wet("hr_p", "hr_s", "hr_st", h); m = slp("hr_m", Z["hr_st"], h); rainmap(v, m, HRB, r, s, HRB); coast(v); air(v, h, .9); im = end(); lh(im, v, h, centres("hr_m", "hr_st", HRB, 1, (-12, 54, 8, 66), h_("2026-12-30T18:00")), "L", E(t, k - 3, k - 2)); lh(im, v, h, centres("hr_m", "hr_st", HRB, -1, (-45, 32, -10, 50), h_("2026-12-30T00:00")), "H", E(t, a + 1, a + 2)); clock(im, t, h)
    g = cue("week3", "gusts") if any(x[2].lower().startswith("gusts") for x in BT["week3"]["words"]) else w3; tag(im, v, -10.0, 54.2, f"{J['gust']['Belmullet'][3]:.0f} mph", "gusts possible, Mayo", fade(t, g, g + 5), AMBER, 70); credit(im, "Lines join equal air pressure, every 4 millibars. White is snow, blue is rain. " + MADE); return im
# ── midnight ──
UKC = ["London", "Cardiff", "Birmingham", "Manchester", "Newcastle", "Edinburgh", "Glasgow", "Inverness", "Belfast", "Dublin", "Plymouth", "Norwich"]; from data import CITY; LEFT = {"Cardiff", "Glasgow", "Belfast", "Dublin", "Plymouth", "Manchester", "Lisbon", "Reykjavik", "Madrid", "Inverness"}
deg = lambda x: f"{'−' if round(x) < 0 else ''}{abs(round(x)):.0f}°"
def cities(im, v, L, f, low, t, a, z, sz=62, g=.09, col=IVORY):
    for i, c in enumerate(L): la, lo = CITY[c]; r = c in LEFT; tag(im, v, lo, la, f(c), low(c), fade(t, a + i * g, z), col, sz, "r" if r else "l")
def field(v, A, box, L, land=LAND, dim=1.0, a=1.0, iso=None): G.map(v, fields=[(A, box, L, a)], land=land, sea=SEA, dim=dim, iso=iso, on=1); coast(v)
@lru_cache(None)
def sm(n, i=None, s=1.0): A = Z[n].astype(np.float32) * .1; A = A if i is None else A[i]; return cv2.GaussianBlur(A, (0, 0), s)
def midnight(t):
    a, z = S_("mid"), Z_("mid"); k, k3, k4 = b0("mid2") - .3, b0("mid3") - .3, b0("mid4") - .3; v = path([(a - 1, -3.6, 55.1, 1330, 0, 0, .12, 0), (k3 - 1.2, -3.4, 54.6, 1230, 0, 0, .12, 0), (k3 + 1.6, 6.0, 50.3, 2650, 0, 0, .36, 0), (k4 - .4, 6.0, 50.0, 2600, 0, 0, .36, 0), (k4 + 1.8, -.4, 51.6, 430, 0, 0, .62, 0), (z + 1, -.3, 51.6, 380, 0, 0, .62, 0)])(t); u = E(t, k - .3, k + .6) * (1 - E(t, k3 - .3, k3 + .8)); u = max(u, E(t, k4 + .2, k4 + 1.2)); iso = (cubic(Z["mean"], Z["steps"], MID, .1, 1000), BIG, 4, .55, 2.2, ISO)
    G.map(v, fields=[(sm("t_mid"), BOX, TL, 1 - u), (sm("wet"), BOX, WL, u)], land=LAND, sea=SEA, iso=iso, on=1); coast(v); im = end(); w = lambda c: J["wetn"][c]
    cities(im, v, UKC, lambda c: deg(J["mid"][c][2]), lambda c: c, t, a + 1.0, k - .3); cities(im, v, UKC, lambda c: f"{w(c)}", lambda c: c, t, k + .3, k3 - .3, col=IVORY); cities(im, v, ["Paris", "Berlin", "Rome", "Lisbon", "Madrid", "Vienna", "Oslo", "Stockholm", "Copenhagen", "Warsaw", "London", "Athens", "Budapest", "Amsterdam", "Barcelona"], lambda c: deg(J["mid"][c][2]), lambda c: c, t, k3 + 1.2, k4 - .3, 58, .05)
    q = 1 - E(t, k4 - .3, k4 + .2); text(im, 78, 66, "New Year's Eve", "s", 40, SAND, q); text(im, 72, 116, "Midnight", "d", 130, IVORY, q); rise(im, t, k + .2, k3 - .2, 78, 290, "How many of the 51 runs", "s", 42, BLUE); rise(im, t, k + .3, k3 - .2, 78, 342, "have rain, 6pm to 3am", "s", 42, BLUE)
    if t > k4 + .6:                                                    # London: 51 runs, one spark each
        n = w("London"); c0, d, q = 170, 128, H / 1440
        for i in range(51):
            r = i // 9; x, y = c0 + (i % 9) * d, 480 + r * d; p = float(out((t - k4 - 1.2 - i * .035) / .5)); wt = i >= 51 - n
            if p > 0: cv2.circle(im, (int(x * q * 16), int(y * q * 16)), int(40 * p * q * 16), (70, 150, 255) if wt else (255, 205, 110), -1, cv2.LINE_AA, 4)
        big(im, t, k4 + .7, 1e9, 72, 96, f"{51 - n} dry, {n} wet", 170); rise(im, t, k4 + 1.0, 1e9, 80, 300, "London, New Year's Eve, all 51 runs", "s", 44, SAND)
    credit(im, ("Middle of the 51 runs. " if t < k or t > k3 else "") + MADE); return im
# ── ten forecasts of the same midnight ──
def history(t):
    a, z = S_("hist"), Z_("hist"); n = len(Z["hist_st"]); B = list(range(n)); x = float(np.clip((t - a - 2.0) / ((b0("hist2") + 2.6) - a - 2.0) * (n - 1), 0, n - 1)); i = min(int(x), n - 2); u = float(ease(np.clip((x - i - .45) / .55, 0, 1))); f = lambda q: Z[q][i].astype(np.float32) * (1 - u) + Z[q][i + 1].astype(np.float32) * u; v = path([(a - 1, 3.5, 55.5, 2000, 0, 0, 0, 0), (z + 1, 3, 56, 1850, 0, 0, 0, 0)])(t); m = cv2.GaussianBlur(f("hist_m") * .1 + 1000, (0, 0), .9); rainmap(v, m, BIG, np.maximum(f("hist_p") * .1 / 5 - .1, 0), np.maximum(f("hist_s") * .1 / 5 - .1, 0), BOX); coast(v)
    L = lows(); j = i + (u > .5); tr = np.array(L); im = end()
    for k in range(j + 1): p = v.px(L[k][0], L[k][1]); q = H / 1440; al = .35 + .65 * (k == j); cv2.circle(im, (int(p[0] * q * 16), int(p[1] * q * 16)), int((20 if k == j else 11) * q * 16), tuple(int(c * al) for c in HOT), -1, cv2.LINE_AA, 4)
    d = np.datetime64("2027-01-01T00") - np.timedelta64(int(240 - Z["hist_st"][j]), "h"); s = str(d); text(im, 78, 66, "Midnight on New Year's Eve, as forecast on", "s", 40, SAND); text(im, 72, 116, f"{int(s[8:10])} December, {'midday' if s[11:13] == '12' else 'midnight'}", "d", 110, IVORY); q = H / 1440
    for k in range(n): c = (int((1280 + (k - (n - 1) / 2) * 110) * q * 16), int(1290 * q * 16)); cv2.circle(im, c, int((20 if k == j else 12) * q * 16), HOT if k == j else (200, 214, 230) if k < j else (96, 112, 140), -1, cv2.LINE_AA, 4)
    credit(im, "Red dots: where each forecast put the low. ECMWF open data"); return im
@lru_cache(None)
def lows():
    la, lo = np.arange(95) * -.5 + 75, np.arange(191) * .5 - 50; ok = (la[:, None] > 49) & (la[:, None] < 69) & (lo[None] > -22) & (lo[None] < 17); r = []
    for m in Z["hist_m"]: b = np.where(ok, cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2), 1e9); j = np.unravel_index(b.argmin(), b.shape); r.append((lo[j[1]], la[j[0]]))
    return r
# ── the plume ──
class Flatpaper:                                                      # draws in picture units, 2560 by 1440
    m = np.array([[1 / 720., 0, -1280 / 720.], [0, -1 / 720., 1.0], [0, 0, 1.0]])
PAP = Flatpaper()
def paperlines(P, C, w=3.0, glow=False): A, B = P[:, :-1].reshape(-1, 2), P[:, 1:].reshape(-1, 2); n = P.shape[1] - 1; c = np.repeat(C, n, 0); G.lines(PAP, A, B, c, w=w, glow=glow, plane_=True)
_LT, _LP, _LS = Z["lon_t"], Z["lon_p"], Z["lon_steps"].astype(float); from scipy.interpolate import PchipInterpolator as _PI; _FT, _FP = _PI(_LS, _LT, axis=1), _PI(_LS, _LP, axis=1)
def plume(t):
    a, z = S_("plume"), Z_("plume"); e, k2, k3 = cue("plume1", "midnight") - .3, b0("plume2"), b0("plume3") - .2; h9 = MID + 84; key = [(a - .5, 0), (e, MID), (k2 - .1, MID + .5), (k2 + 2.0, MID + 24), (k2 + 6.0, h9), (z + 2, h9)]; h = float(np.interp(t, *zip(*key))); u = E(t, k3, k3 + 1.6)
    G.clear((.007, .020, .060)); hz = 114.; x0, wd = 230., 2180.; zz = E(t, k2 - .4, k2 + 3.5); hv = mix(MID + 10, h9, zz); X = lambda q: x0 + np.asarray(q) / hv * wd; R = E(t, k3 + .3, k3 + .4); hs = np.linspace(0, max(h, .1), 420)
    if t > k3: hs = np.linspace(0, h9 * E(t, k3 + .6, k3 + 5.6) + .1, 420); hv = h9
    def ax(T): lo, hi = (-5, 15) if T else (955, 1045); return lambda y: 1230 - (y - lo) / (hi - lo) * 900
    P, F = (True, _FT) if t < k3 else (False, _FP); Y = ax(P); D_ = F(hs); g = []
    for y in ((-4, 0, 4, 8, 12) if P else (960, 980, 1000, 1020, 1040)): g.append((x0, Y(y), 2470, Y(y), .30 if P and y == 0 else .13))
    dd = [q for q in np.arange(h_("2026-12-27T00:00"), h9 + 1, 24)]; [g.append((X(q), 330, X(q), 1230, .9 if abs(q - MID) < 1 else .13)) for q in dd]; g = np.array(g, float); G.lines(PAP, g[:, :2], g[:, 2:4], np.concatenate([np.ones((len(g), 3)) * (.7, .85, 1), g[:, 4:]], 1), w=2.2, plane_=True)
    Q = np.stack([np.broadcast_to(X(hs), D_.shape), Y(D_)], -1); al = 1 - E(t, k3 - .3, k3) if t < k3 else 1.0; C = MC.copy(); C[:, 3] = .62 * al; paperlines(Q, np.concatenate([MC[:, :3] * .0035 * al, np.ones((51, 1))], 1), 12, True); paperlines(Q, C, 3.2); im = end(bloom=.18, th=.95, vig=.1, sat=1.05)
    for y in ((-4, 0, 4, 8, 12) if P else (960, 980, 1000, 1020, 1040)): text(im, 196, Y(y) - 24, deg(y) if P else str(y), "s", 40, IVORY, .9, "r")
    for q in dd:
        w, d, m, *_ = when(q); x = X(q + 12)
        if x0 < x < 2440: text(im, x, 1252, w[:3], "s", 38, SAND, .95, "m"); text(im, x, 1296, str(d), "s", 38, IVORY, .95, "m")
    text(im, X(MID), 270, "New Year", "d", 54, AMBER, float(X(MID) < 2500), "m"); text(im, 72, 74, "London, all 51 forecasts", "d", 104, IVORY, 1 - E(t, k3 - .3, k3) if t < k3 else 0); big(im, t, k3 + .1, 1e9, 72, 74, "And the air pressure", 104)
    def span(q, s, b, c, side=1):
        A_ = _FT(q); lo, hi, x = Y(A_.min()), Y(A_.max()), X(q) + 16 * side; al = fade(t, b, k3 - .3); r = H / 1440
        if al > .01: o = im.copy(); cv2.line(o, (int(x * r), int(lo * r)), (int(x * r), int(hi * r)), c, max(1, int(7 * r)), cv2.LINE_AA); np.copyto(im, cv2.addWeighted(o, al, im, 1 - al, 0)); text(im, x + 22 * side, hi - 132, f"{np.ptp(A_):.0f} degrees", "d", 82, c, al, "r" if side < 0 else "l"); text(im, x + 24 * side, hi - 36, s, "s", 34, IVORY, al, "r" if side < 0 else "l")
    span(MID, "apart at midnight", e + 1.0, AMBER, -1); span(MID + 24, "apart one day later", k2 + 1.9, HOT); credit(im, "Each line is one of the 51 runs, coloured by how warm it leaves London on New Year's night. " + MADE); return im
# ── where the doubt is born ──
def nudge(t):
    a, z = S_("why"), b0("why2") - .3; h0 = float(Z["mem_steps"][0]); h = h0 + (MID - 20 - h0) * float(np.clip((t - a) / (z - a), 0, 1)); v = path([(a - 1, -6, 53.5, 2900, 0, 0, 0, 0), (z + 1, -11, 54.5, 2650, 0, 0, 0, 0)])(t); G.map(v, land=LAND, sea=SEA, dim=.66); coast(v, .75, .2); strands(v, h, a=1.0); im = end(bloom=.32); clock(im, t, h, small="51 runs, drawn on top of each other"); credit(im, "Lines of equal pressure from every run: 984, 1000, 1016 and 1032 millibars. " + MADE); return im
_dk = sorted(J["doubt"]); _dh = np.array([h_(k) for k in _dk]); _dv = np.array([J["doubt"][k] for k in _dk])
def doubt(t):
    a, z = b0("why2") - .3, Z_("why"); k, g = cue("why2", "thursday") - .4, b0("why3"); from scipy.interpolate import PchipInterpolator as PI; h = float(PI([a - 1, a + 2, k + 1.2, g, z - 1.2, z + 1], [MID - 60, MID - 48, MID - 2, MID + 1, MID + 54, MID + 60])(t)); v = path([(a - 1, -10, 54.5, 2650, 0, 0, 0, 0), (k + 1, -13, 56.5, 2350, 0, 0, 0, 0), (g + 1, -12, 56.5, 2350, 0, 0, 0, 0), (z + 1, -7, 55, 2500, 0, 0, 0, 0)])(t)
    sd = cubic(Z["sd"], Z["steps"], h, .01); G.map(v, fields=[(sd, BIG, DL, 1)], land=LAND, sea=SEA, iso=(cubic(Z["mean"], Z["steps"], h, .1, 1000), BIG, 4, .42, 2.2, ISO)); coast(v, 1, .4); im = end(bloom=.45, th=.8); clock(im, t, h, small="How far apart the 51 are"); i = int(np.argmin(np.abs(_dh - MID))); text(im, 1840, 80, "agree", "s", 38, IVORY, 1, "r"); text(im, 2400, 80, "don't", "s", 38, IVORY)
    r = H / 1440; x0, x1, y0, y1 = (int(c * r) for c in (1866, 2374, 78, 118)); q = np.linspace(0, 1, x1 - x0); l = DL[1][0][(q * 255).astype(int)].astype(np.float32); b = im[y0:y1, x0:x1].astype(np.float32); al = l[:, 3:] / 255; im[y0:y1, x0:x1] = (b * .25 * (1 - al) + l[:, :3] * al).astype(np.uint8); p = fade(t, k + 1.0, g + .5); tag(im, v, _dv[i][1], _dv[i][0], "There", "south of Greenland", p, IVORY, 84, "r", dx=50); credit(im, "Colour: spread of the 51 runs in air pressure. " + MADE); return im
# ── one storm, two roads ──
FA, FB = (-14, 47, 9, 58), (-46, 55, -8, 68)
def fork(t):
    a, z = S_("fork"), Z_("fork"); k = b0("fork2") - .2; h = MID - 14 + 62 * E(t, a + .6, a + 9.5) if t < k + .4 else MID - 14 + 62 * E(t, k + .6, k + 9.0); u = E(t, k - .5, k + .5); v = View(-9.0, 57.6, 2650); G.clear()
    for i, (n, near) in enumerate((("snowy", FA), ("mild", FB))):
        G.tile(i * 1284, 0, 1276, 1440); lit = mix(1, .5, u) if i == 0 else mix(.5, 1, u); hh = (h if t < k + .4 else MID + 48) if i == 0 else (MID - 14 if t < k + .4 else h); r, s = wet(n + "_p", n + "_s", "fork_steps", hh); m = slp(n + "_m", Z["fork_steps"], hh); G.map(v, fields=[(r, BOX, RL, 1), (s, BOX, SL, 1)], iso=(m, BIG, 4, .92, 2.8, ISO), land=LAND, sea=SEA, lit=lit); G.coast(v, "all", CA, CB, (.9 * lit, .96 * lit, lit, .82), 2.2); T, R = centres(n + "_m", "fork_steps", BIG, 1, near, MID + 12); o = (T <= hh + .01) & (T >= MID - 14); Q = R[o]; len(Q) > 2 and G.lines(v, Q[:-1, :2], Q[1:, :2], (1.0 * lit, .22 * lit, .14 * lit, .95), w=9)
    G.tile(); im = end()
    for i, n in enumerate(("snowy", "mild")):
        lit = (1 - u * .5) if i == 0 else (.5 + u * .5); T, R = centres(n + "_m", "fork_steps", BIG, 1, (FA, FB)[i], MID + 12); hh = (h if t < k + .4 else MID + 48) if i == 0 else (MID - 14 if t < k + .4 else h); c = [np.interp(hh, T, R[:, j]) for j in range(3)]; q = v.px(c[0], c[1], 1440, 1276); x = i * 1284 + q[0]
        if i * 1284 + 40 < x < i * 1284 + 1236 and 90 < q[1] < 1060 and T[0] - 1 < hh < T[-1] + 1: text(im, x, q[1] - 60, "L", "d", 112, HOT, lit, "m"); text(im, x, q[1] + 60, f"{c[2]:.0f}", "b", 32, IVORY, lit, "m")
        w, d, m, *_ = when(hh + .01); text(im, i * 1284 + 72, 1120, f"{w} {d} {m}", "s", 38, SAND, lit); text(im, i * 1284 + 68, 1166, ("Dives south", "Stays north")[i], "d", 120, (SNOW, AMBER)[i], lit)
    credit(im, f"Runs {SNOWY + 1} and {J['mild'] + 1} of 51. " + MADE); return im
# ── how likely is snow ──
def snow(t, part=0):
    a, z = S_("snow"), Z_("snow"); k, k3 = b0("snow2") - .3, b0("snow3") - .3
    if part != 1:
        v = path([(a - 1, -3.6, 55.2, 1380, 0, 0, .14, 0), (k + 1, -3.4, 54.7, 1300, 0, 0, .18, 0), (k3 - .6, -3.2, 54.7, 1340, 0, 0, .30, 0), (z + 1, -3.0, 54.6, 1290, 0, 0, .30, 0)])(t); field(v, sm("psnow", None, 1.2), BOX, PL); im = end(); q = part == 0
        text(im, 78, 66, "Chance of a centimetre of snow falling" if q else "1 and 2 January", "s", 40, SAND); text(im, 72, 116, "1 and 2 January" if q else "Falling isn't settling", "d", 118); cities(im, v, UKC, lambda c: f"{J['psnow'][c] / 51 * 100:.0f}%", lambda c: c, t, a + .9, 1e9, 62, .12) if q else cities(im, v, UKC, lambda c: f"{J['psnow'][c] / 51 * 100:.0f}%", lambda c: c, -1e3 + 1e4, 0, 1e9); credit(im, "Share of the 51 runs with at least 1 mm of snow, melted, about a centimetre fresh. " + MADE); return im
    u = E(t, k + .8, k + 3.0); wall(MID + 48, order=u); im = end(); r = H / 1440
    for i in range(51): c = POS[i] * (1 - u) + PO2[i] * u; al = E(t, k + 2.8, k + 3.6); text(im, c[0] * PWZ + 18, c[1] * 240 + 12, f"{SH[i]:.0f}%", "b", 38, IVORY, al)
    rise(im, t, k + .4, 1e9, 1734, 1232, "England with snow,", "d", 62); rise(im, t, k + .6, 1e9, 1734, 1310, "most to least, 1 and 2 January", "s", 42, BLUE); return im
# ── the rivals ──
RV = [("hr", "Europe", "ECMWF", "hr_st", HRB, HRB), ("aifs", "Europe's newcomer", "AIFS, taught by the past", "aifs_st", BIG, BOX), ("gfs", "America", "GFS", "gfs_st", BIG, BOX), ("ukmo", "Met Office", "Global model", "ukmo_st", BIG, BOX)]
def rivals(t):
    a, z = S_("riv"), b0("riv2") + 3.4; h = MID - 12 + 36 * E(t, a + .5, z - 2.5); v = View(-3, 55.0, 2300); G.clear()
    for i, (n, *_, st, mb, rb) in enumerate(RV): G.tile((i % 2) * 1283, (i // 2) * 723, 1277, 717); r, s = wet(n + "_p", n + "_s", st, h); m = slp(n + "_m", Z[st], h); G.map(v, fields=[(r, rb, RL, 1), (s, rb, SL, 1)], iso=(m, mb, 4, .9, 2.4, ISO), land=LAND, sea=SEA); G.coast(v, "all", CA, CB, (.9, .96, 1, .82), 1.8)
    G.tile(); im = end(); w, d, m, hh, _ = when(h + .01); f = [a + .3, cue("riv1", "one") - .2, cue("riv1", "americans") - .2, cue("riv1", "met|office") - .2]
    for i, (_, big_, low, *_) in enumerate(RV): x, y = (i % 2) * 1283 + 48, (i // 2) * 723 + 36; al = fade(t, f[i]); text(im, x, y, big_, "d", 76, IVORY, al); text(im, x + 4, y + 94, low, "s", 34, SAND, al)
    text(im, 1280, 676, f"{w} {d} {m}, {hh:02d}:00", "b", 40, IVORY, 1, "m"); return im
BM = [("aifs", "The newcomer", AMBER, -84), ("ecmwf", "Europe", (120, 200, 255), 10), ("ukmo", "Met Office", (130, 232, 170), 20), ("gfs", "America", (255, 130, 140), 60)]; BD = [("d1", 1), ("d2", 2), ("d3", 3), ("d5", 5), ("d7", 7), ("d10", 10), ("d14", 14)]
def league(t):
    a, z = b0("riv2") + 3.1, Z_("riv"); k = b0("riv3"); e1, e2 = cue("riv3", "five") - .3, cue("riv3", "two") - .3; G.clear((.007, .020, .060)); X = lambda d: 250 + (d - 1) / 13 * 1880; Y = lambda s: 1210 - s / 75 * 880; g = np.array([(250, Y(s), 2420, Y(s), .5 if s == 0 else .12) for s in (0, 25, 50, 75)], float); G.lines(PAP, g[:, :2], g[:, 2:4], np.concatenate([np.ones((4, 3)) * (.7, .85, 1), g[:, 4:]], 1), w=2.4, plane_=True); q = float(np.interp(t, [a + .5, k + .8, e1 + .8, e2 + 1.6], [1, 1.6, 5.2, 14])); hd = []
    for n, nm, c, dy in BM:
        p = [(d, J["bench"][l][n]) for l, d in BD if n in J["bench"].get(l, {})]; f = _PI(*zip(*p)); dm = min(q, p[-1][0]); x = np.linspace(1, max(dm, 1.02), 260); L = np.stack([X(x), Y(f(x))], -1)[None]; cl = np.array([[*(np.array(c) / 255) ** 2.2, 1.0]]); paperlines(L, cl * (.02, .02, .02, 1), 20, True); paperlines(L, cl, 8); hd.append((X(dm), Y(float(f(dm))), nm, c, q > p[-1][0] + .4))
    im = end(bloom=.25, th=.95, vig=.1); r = H / 1440; hd.sort(key=lambda o: o[1]); y_ = -1e9
    for x, y, nm, c, done in hd: cv2.circle(im, (int(x * r * 16), int(y * r * 16)), int(15 * r * 16), c, -1, cv2.LINE_AA, 4); yy = max(y - 30, y_ + 56); y_ = yy; text(im, x + 34, yy, nm, "b", 40, c)
    for l, d in BD: text(im, X(d), 1240, f"{d}", "d", 60, IVORY, .95, "m")
    text(im, X(1) - 60, 1310, "days ahead", "s", 36, SAND); text(im, 72, 74, "Marked against real rain", "d", 104); text(im, 78, 214, "Britain, since October. Higher is better", "s", 40, SAND); text(im, 262, Y(0) - 52, "no better than saying tomorrow will be like today", "s", 34, SAND, E(t, a + .4, a + 1)); credit(im, f"Our own scoring against gauge-corrected radar: about {J['bench_n']['d5']} forecasts each"); return im
# ── how much, and how sure ──
def totals(t, part=0):
    a, z = S_("acc"), Z_("acc"); k, k3 = b0("acc2") - .3, b0("acc3") - .3
    if part == 0:
        q = cue("acc1", "alps"); al = E(t, q - .7, q + .3); v = path([(a - 1, 5, 47.0, 2250, 0, 0, 0, 0), (k + 1, 13, 45.3, 1500, 0, 0, 0, 0)])(t); G.map(v, fields=[(sm("rain", 1, .7), BOX, CL, 1 - al), (sm("snowtot", None, .7), BOX, AL, al)], land=1.0, sea=SEA, on=1); coast(v); im = end()
        rise(im, t, a + .2, q - .6, 78, 66, "Rain by 5 January, middle of the 51", "s", 40, SAND); big(im, t, a + .3, q - .6, 72, 116, "The soaking", 130); big(im, t, q - .3, 1e9, 72, 116, "The snow that's sure", 130, SNOW); tag(im, v, 17.75, 43.5, f"{J['adria'][2]:.0f} mm", "above the Adriatic", fade(t, a + 2.2, q - .5), IVORY, 84); s = Z["snowtot"][76:88, 124:160]; m = np.unravel_index(s.argmax(), s.shape); tag(im, v, (124 + m[1]) / 4 - 25, 66 - (76 + m[0]) / 4, f"{s.max() * .1:.0f} cm", "of new snow, high in the Alps", E(t, q + .3, q + 1), IVORY, 84, dy=-60)
        credit(im, "Totals from now to 5 January. New snow: about 1 cm for each 1 mm of water. " + MADE); return im
    if part == 2:
        v = View(-1.6, 52.2, mix(960, 800, (t - k3) / (z - k3))); q = J["se"]; g = cue("acc3", "south") - .2; G.clear()
        for i, l in enumerate((2, 0)): G.tile(i * 1284, 0, 1276, 1440); G.map(v, fields=[(sm("rain", l, .7), BOX, ML, 1)], land=1.0, sea=SEA, on=1); G.coast(v, "all", CA, CB, (.9, .96, 1, .9), 2.4)
        G.tile(); im = end()
        for i, (l, n) in enumerate(((3, "Wet end"), (1, "Dry end"))): x = i * 1284 + 68; text(im, x, 84, n, "d", 110, (BLUE, AMBER)[i]); big(im, t, g + i * .5, 1e9, x, 1090, f"{q[l]:.0f} mm", 170, IVORY); rise(im, t, g + .3 + i * .5, 1e9, x + 6, 1290, "South-east England", "s", 40, SAND)
        credit(im, "Rain by 5 January. " + MADE); return im
    v = View(4.5, 50.5, 3000); G.clear(); c = [cue("acc2", w) - .3 for w in ("dry", "middle", "wet")]
    for i in range(3): G.tile(i * 856, 0, 848, 1440); e = E(t, c[i], c[i] + 1.1); G.map(v, fields=[(sm("rain", 1, .7) * (1 - e) + sm("rain", i, .7) * e, BOX, CL, 1)], land=1.0, sea=SEA, on=1, lit=mix(.62, 1, e)); G.coast(v, "all", CA, CB, (.9, .96, 1, .82), 2.0)
    G.tile(); im = end(); r = [float(J["england"][q]) for q in (1, 2, 3)]
    for i, n in enumerate(("Dry end", "Middle", "Wet end")): big(im, t, c[i], 1e9, i * 856 + 52, 84, n, 104, (AMBER, IVORY, BLUE)[i]); rise(im, t, c[i] + .4, 1e9, i * 856 + 56, 214, f"England {r[i]:.0f} mm", "s", 42)
    credit(im, "One in ten runs is drier than the left, one in ten wetter than the right. " + MADE); return im
def read(t):
    a, z = S_("read"), Z_("read"); k = [cue("read1", w) - .4 for w in ("many", "others", "yesterday")]; k[2] = [x[0] for x in BT["read1"]["words"] if x[2] == "And"][-1] - .1; p = cue("read1", "picture") - 1.4; u = E(t, p, p + 1.8); c = POS[SNOWY] + .5; zz = float(np.exp(mix(0, np.log(4.4), u))); wall(MID + 48, zz, mix(1280, c[0] * PWZ, u), mix(720, c[1] * 240, u), dim=mix(.30, 1, u)); im = end()
    for i, s in enumerate(("How many days away?", "How many others agree?", "Did it say so yesterday?")): big(im, t, k[i], p, 300, 330 + i * 270, s, 170); big(im, t, k[i], p, 150, 330 + i * 270, str(i + 1), 170, AMBER)
    big(im, t, p + 1.0, 1e9, 72, 100, "A picture, not a forecast", 130); return im
def answer(t):
    a, z = S_("end"), DUR; k, k2 = cue("end1", "after|days") - .8, b0("end2") - .3; h = MID - 6 + 12 * float(np.clip((t - a) / (k2 - a), 0, 1)); v = path([(a - 1, -3.2, 54.8, 1500, 0, 0, .10, 0), (k2 - .5, -3.2, 54.6, 1380, 0, 0, .10, 0), (k2 + 3, 6, 50.5, 2650, 0, 0, .36, 0), (z + 1, 6, 50.3, 2550, 0, 0, .36, 0)])(t); u = E(t, k2 - .4, k2 + 1.2); r, s = wet("hr_p", "hr_s", "hr_st", h); G.map(v, fields=[(sm("t_mid"), BOX, TL, mix(.75, 1, u)), (r, HRB, RL, 1 - u), (s, HRB, SL, 1 - u)], iso=(slp("hr_m", Z["hr_st"], h), HRB, 4, .8, 2.4, ISO), land=LAND, sea=SEA, on=(1, 0, 0)); coast(v); im = end(fade=1 - E(t, z - 1.2, z - .1)); q = 1 - E(t, z - 1.6, z - 1.0)
    big(im, t, a + .5, k, 72, 96, "Snow at midnight?", 130); big(im, t, a + 2.0, k, 72, 262, "Probably not. But look up", 130, AMBER); big(im, t, k, k2 - .2, 72, 96, "After that?", 130); big(im, t, k + .6, k2 - .2, 72, 262, "Ask on Thursday", 130, BLUE); cities(im, v, ["Edinburgh", "London", "Dublin", "Paris", "Berlin", "Rome", "Madrid", "Vienna", "Oslo", "Stockholm", "Warsaw"], lambda c: deg(J["mid"][c][2]), lambda c: c, t, k2 + 2.2, z - 1.5, 58, .06); big(im, t, k2 + .4, z - 1.5, 72, 96, "Where will you be", 130); big(im, t, k2 + .6, z - 1.5, 72, 250, "at midnight?", 130, AMBER)
    if q > .5: credit(im, MADE)
    return im
CUT = [(0, hook, 0), (S_("wall"), tiles, 0), (b0("wall2") - .3, promise, .5), (S_("now"), radar, .5), (S_("week"), week, .5), (S_("mid"), midnight, .5), (S_("hist"), history, .5), (S_("plume"), plume, .5), (S_("why"), nudge, .5), (b0("why2") - .3, doubt, .5), (S_("fork"), fork, .5), (S_("snow"), snow, .5), (b0("snow2") - .3, lambda t: snow(t, 1), .5), (b0("snow3") - .3, lambda t: snow(t, 2), .5), (S_("riv"), rivals, .5), (b0("riv2") + 3.4, league, .5), (S_("acc"), totals, .5), (b0("acc2") - .3, lambda t: totals(t, 1), .5), (b0("acc3") - .3, lambda t: totals(t, 2), .5), (S_("read"), read, .5), (S_("end"), answer, .5)]
def frame(f):
    t = f / FPS; i = max(k for k, c in enumerate(CUT) if t >= c[0] - c[2] / 2); a, fn, d = CUT[i]; im = fn(t)
    if d and t < a + d / 2: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, CUT[i - 1][1](t), 1 - u, 0)
    return im
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        os.makedirs(sys.argv[2], exist_ok=True)
        for t in sys.argv[3:]:
            s = time.time()
            try: cv2.imwrite(f"{sys.argv[2]}/s{float(t):06.1f}.jpg", frame(int(round(float(t) * FPS)))[..., ::-1], [1, 92]); print(t, round(time.time() - s, 2), flush=True)
            except Exception: import traceback; print("FAILED", t, traceback.format_exc()[-600:], flush=True)
    if k == "--part":
        import subprocess, imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = int(round(DUR * FPS)); a, z = round(i * N / n), round((i + 1) * N / n); os.makedirs(o, exist_ok=True); fn = f"{o}/part_{i:03d}.mp4"
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-g", "60", fn], stdin=subprocess.PIPE); s = time.time()
        for f in range(a, z):
            p.stdin.write(frame(f).tobytes())
            if (f - a) % 60 == 0: print(f - a, z - a, round(time.time() - s), flush=True)
        p.stdin.close(); assert p.wait() == 0
