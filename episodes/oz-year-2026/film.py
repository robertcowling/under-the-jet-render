"""Australia's year in weather, 2026. python film.py --stills OUT t t | --part i n OUT | --sheet OUT. Every frame depends only on its own time."""
import json, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import utj.engine as E
from utj.engine import *
HERE = os.path.dirname(os.path.abspath(__file__))

T = json.load(open(f"{HERE}/timing.json")); PT = json.load(open(f"{HERE}/points.json")); BEAT = {b["id"]: b for b in T["beats"]}; SC = {s["scene"]: s for s in T["scenes"]}; DUR = T["duration"]; N = int(round(DUR * FPS))
CORAL, WATER, DEEP, YELLOW = (255, 122, 104), (64, 156, 214), (12, 30, 66), (255, 200, 72)
E.MUTED = MUTED = (224, 228, 244); INKA = [1.0]; _t, _n, _k = E.text, E.note, E.key
def text(im, xy, txt, kind="sans", size=28, colour=IVORY, alpha=1.0, *a, **k): _t(im, xy, txt, kind, size, colour, alpha * INKA[0], *a, **k)
E.text = text
def note(im, at, to, txt, alpha, *a, **k):
    if alpha * INKA[0] > .004: o = INKA[0]; INKA[0] = 1; _n(im, at, to, txt, alpha * o, *a, **k); INKA[0] = o
def key(im, st, x, y, w, lab, ti, alpha, *a): o = INKA[0]; INKA[0] = 1; _k(im, st, x, y, w, lab, ti, alpha * o, *a); INKA[0] = o
def b0(i): return BEAT[i]["start"]
def b1(i): return BEAT[i]["end"]
MISS = []
def cue(i, words, k=0, frac=.5):
    n = lambda w: "".join(c for c in w.lower() if c.isalnum() or c == ".").strip(".")
    for word in words.split("|"):
        q = [w[0] for w in BEAT[i]["words"] if n(w[2]).startswith(word)]
        if len(q) > k: return q[k]
    if (i, words, k) not in MISS: MISS.append((i, words, k)); print("no cue", i, words, k, [w[2] for w in BEAT[i]["words"]], flush=True)
    return b0(i) + (b1(i) - b0(i)) * frac
def run(t, a, b): return float(ease((t - a) / max(b - a, .1)))
def glide(t, a, b): u = float(np.clip((t - a) / max(b - a, .1), 0, 1)); return u * u * u * (u * (6 * u - 15) + 10)
def mix(a, b, u): return tuple(np.array(a, float) * (1 - u) + np.array(b, float) * u)

# ── one projector for everything solid: a ground plane, z up, a target, a distance, a pitch from overhead and a turn ──
F_ = 1900.0
class Cam:
    def __init__(s, x, y, mpp, rot=0., pitch=0., cx=.5, cy=.5): s.x, s.y, s.d, s.r, s.p, s.cx, s.cy = x, y, mpp * F_, np.radians(rot), np.radians(pitch), W * cx, H * cy
    def raw(s, x, y, z=0.):
        x, y = np.asarray(x, float) - s.x, np.asarray(y, float) - s.y; c, q = np.cos(s.r), np.sin(s.r); X, Y = x * c + y * q, -x * q + y * c
        dd = s.d + Y * np.sin(s.p) - z * np.cos(s.p); return X, Y * np.cos(s.p) + z * np.sin(s.p), dd
    def __call__(s, x, y, z=0.): X, U, dd = s.raw(x, y, z); dd = np.maximum(dd, s.d * .02); return np.stack([s.cx + F_ * X / dd, s.cy - F_ * U / dd], -1), dd
    def ground(s, z=0.):
        c, q = np.cos(s.r), np.sin(s.r); R = np.array([[c, q, -(s.x * c + s.y * q)], [-q, c, s.x * q - s.y * c], [0, 0, 1]]); C, S_ = np.cos(s.p), np.sin(s.p)
        dp = np.array([0, S_, s.d - z * C]); return np.stack([F_ * np.array([1, 0, 0]) + s.cx * dp, -F_ * np.array([0, C, z * S_]) + s.cy * dp, dp]) @ R
    def fog(s): return 1 / np.clip(1 - (s.cy - np.arange(H)) / F_ * np.tan(s.p), .02, None)      # depth of the ground on each row, in target distances

# ── satellite pictures on the ground, UTM metres ────────────────────────────────────────────────────
RAD = ramp([(0, (0, 0, 0), 1), (255, (255, 255, 255), 1)])
@lru_cache(None)
def pic(name):
    a = cv2.imread(f"{HERE}/sat/{name}.jpg", cv2.IMREAD_GRAYSCALE if name[0] == "r" else cv2.IMREAD_COLOR); assert a is not None, name
    a = np.round(RAD(np.arange(256, dtype=np.float32))[0]).astype(np.uint8)[a] if name[0] == "r" else a[..., ::-1].copy(); e, n, r = PT["meta"][name]; L = [(a, r)]
    while min(L[-1][0].shape[:2]) > 700: L.append((cv2.resize(L[-1][0], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), L[-1][1] * 2))
    h, w = a.shape[:2]; m = np.minimum(np.minimum(np.arange(w)[None], w - 1 - np.arange(w)[None]), np.minimum(np.arange(h)[:, None], h - 1 - np.arange(h)[:, None]))[::8, ::8] / (260 if r == 10 else 700)
    return L, e, n, (np.clip(m, 0, 1) * 255).astype(np.uint8), r * 8
SHADE = (np.clip(1 - np.hypot(np.arange(W)[None] / 1150, np.arange(H)[:, None] / 330), 0, 1) ** 1.2 * .62 + np.clip((np.arange(H)[:, None] - 940) / 140, 0, 1) * np.clip(1 - np.arange(W)[None] / 1500, 0, 1) * .5)[..., None].astype(np.float32)
def photo(im, c, name, sky=(30, 34, 78), dim=1.0):
    mpp = c.d / F_; G = c.ground()
    for nm in (name + "_w", name):
        L, e, n, m, mr = pic(nm); i = 0
        while i + 1 < len(L) and L[i + 1][1] < mpp * 1.15: i += 1
        a, r = L[i]; A = lambda r: np.array([[r, 0, e + r / 2], [0, -r, n - r / 2], [0, 0, 1.0]])
        q = cv2.warpPerspective(a, G @ A(r), (W, H), flags=cv2.INTER_CUBIC if r > mpp else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE if nm != name else cv2.BORDER_CONSTANT).astype(np.float32)
        if nm != name: im[:] = q
        else: k = cv2.warpPerspective(m, G @ A(mr), (W, H), flags=cv2.INTER_LINEAR)[..., None].astype(np.float32) / 255; im[:] = im * (1 - k) + q * k
    if 1.3 < mpp < 6 and name[0] != "r": im += np.clip(im - cv2.GaussianBlur(im, (0, 0), 10 / mpp * .8), -40, 40) * .7; np.clip(im, 0, 255, im)
    if dim < 1: im *= dim
    if c.p > .2: f = np.clip((c.fog() - 1.5) / 4.5, 0, 1)[:, None, None] ** 1.1; im[:] = im * (1 - f) + np.array(sky, np.float32) * f
    im *= 1 - SHADE
def photo_at(im, c, name, z):
    L, e, n, _, _ = pic(name); mpp = c.d / F_; i = 0
    while i + 1 < len(L) and L[i + 1][1] < mpp * 1.15: i += 1
    a, r = L[i]; im[:] = cv2.warpPerspective(a, c.ground(z) @ np.array([[r, 0, e + r / 2], [0, -r, n - r / 2], [0, 0, 1.0]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def lay(im, c, pts, colour, w, a, glow=0, z=0., upto=1.0): p, dd = c([q[0] for q in pts], [q[1] for q in pts], z); line(im, p, colour, w, a, glow, upto)
def path(keys):
    """[(t, e, n, m per px, turn, pitch)] -> a camera at any time, eased through every key"""
    k = np.array([[q[0], q[1], q[2], np.log(q[3]), q[4], q[5]] for q in keys], float); f = PchipInterpolator(k[:, 0], k[:, 1:], axis=0)
    def at_(t): v = f(np.clip(t, k[0, 0], k[-1, 0])); return Cam(v[0], v[1], np.exp(v[2]), v[3], v[4])
    return at_
def frame_text(im, src, when=None, a=1.0):
    text(im, (64, 1010), "Under the Jet", "serif", 32, IVORY, .9 * a, shadow=.95); text(im, (246, 1018), src, "sans", 21, MUTED, .95 * a, shadow=.95)
    if when: text(im, (W - 64, 54), when, "semi", 30, IVORY, a, "r", shadow=.95)
def title(im, t, s, kicker, head, hold=None, size=88): a = fade(t, s + .5, hold or 1e9, .7); text(im, (66, 52), kicker, "semi", 27, APRICOT, a, shadow=.95); text(im, (62, 84), head, "serif", size, IVORY, a, spacing=1.0, shadow=.95)
def bg(im, a=(12, 16, 46), b=(34, 34, 84)): yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array(a, np.float32) * (1 - yy) + np.array(b, np.float32) * yy
def big(im, t, xy, txt, size, colour, a, anchor="l"): text(im, xy, txt, "serif", size, colour, a, anchor, shadow=.95)

# ── Australia on a flat plane, in km from 27 S 134 E ──
KX, KY = 111.2 * np.cos(np.radians(27)), 111.2; X_ = lambda lo: (np.asarray(lo, float) - 134) * KX; Y_ = lambda la: (np.asarray(la, float) + 27) * KY
day = lambda s: float((np.datetime64(s) - np.datetime64("2026-01-01")).astype(int)); MON = "January February March April May June July August September October November December".split()
DT = np.load(f"{HERE}/data.npz"); DT = {k: DT[k].astype(np.float32) for k in DT.files}
def stamp(s): return float((np.datetime64(f"2026-{s[:2]}-{s[2:4]}T{s[4:6]}:{s[6:8]}") - np.datetime64("2026-01-01T00:00")).astype(int)) / 60
GX, GY = np.meshgrid(np.arange(2400, dtype=np.float32), np.arange(1600, dtype=np.float32))
def LL(c, sx, sy, lo, la): return c.ground() @ np.array([[sx * KX, 0, (lo - 134 + sx / 2) * KX], [0, -sy * KY, (la + 27 - sy / 2) * KY], [0, 0, 1.0]])
def lay_ll(im, c, a, lo, la, sx, sy, lift=1.0, sat=1.0, sharp=.5):
    im[:] = cv2.warpPerspective(a, LL(c, sx, sy, lo, la), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(6, 8, 20)).astype(np.float32)
    im += np.clip(im - cv2.GaussianBlur(im, (0, 0), 2.2), -30, 30) * sharp
    if sat != 1: g = im.mean(2, keepdims=True); im[:] = g + (im - g) * sat
    if lift != 1: im *= lift
    np.clip(im, 0, 250, im); im *= 1 - SHADE
def geo(c, lo, la, z=0.): return c(X_(lo), Y_(la), z)[0]
def hours(n, t, a, b, pad=0.): T_ = SEQ[n][1]; return float(T_[0] + (T_[-1] - T_[0]) * np.clip((t - a) / (b - a), 0, 1))
def clock(h, off=0): z = np.datetime64("2026-01-01T00:00") + np.timedelta64(int(round((h + off) * 60)), "m"); s = str(z); m = int(s[5:7]); return f"{int(s[8:10])} {MON[m - 1]}", s[11:16]
def when(im, h, off, zone, a): d, q = clock(h, off); text(im, (W - 66, 48), d, "serif", 60, IVORY, a, "r", shadow=.95); text(im, (W - 66, 122), f"{q[:4]}0 {zone}", "semi", 30, APRICOT, a, "r", shadow=.95)
def pin(im, c, lo, la, txt, sub, a, dx=46, dy=-60, colour=YELLOW, size=54):
    if a < .004: return
    p = geo(c, lo, la); q = (p[0] + dx, p[1] + dy); line(im, [p, q], IVORY, 2, a * .85, upto=min(1, a * 1.2)); dot(im, p, 8, colour, a, glow=9); an = "l" if dx > 0 else "r"; s = 12 if dx > 0 else -12; text(im, (q[0] + s, q[1] - size * .95), txt, "serif", size, colour, a, an, shadow=.95); text(im, (q[0] + s, q[1] + size * .22), sub, "semi", 28, IVORY, a, an, shadow=.95)
RC = ramp([(0, (214, 246, 240), 1), (50, (120, 220, 232), 1), (120, (52, 160, 236), 1), (220, (54, 92, 232), 1), (330, (118, 70, 226), 1), (480, (226, 96, 220), 1)])
TC = ramp([(14, (70, 150, 236), 1), (22, (110, 214, 190), 1), (28, (246, 224, 130), 1), (34, (255, 172, 70), 1), (40, (250, 96, 58), 1), (45, (222, 34, 84), 1), (49, (255, 90, 200), 1)])
def ribbon_col(s): return s
# ── thousands of columns standing on the map ────────────────────────────────────────────────────────
CX_, CY_ = X_(DT["lon"]), Y_(DT["lat"])
from scipy.spatial import cKDTree
_d, NBR = cKDTree(np.stack([CX_, CY_], 1)).query(np.stack([CX_ - 9, CY_ + 13], 1), k=1); _d2, NB2 = cKDTree(np.stack([CX_, CY_], 1)).query(np.stack([CX_ + 9, CY_ - 13], 1), k=1)
def columns(im, c, h, col, width=6.4, glow=.16, alpha=1.0):
    col = np.clip(np.asarray(col) * np.clip(.86 + (h[NB2] - h[NBR]) * -.045, .45, 1.2)[:, None], 0, 255)
    p0, dd = c(CX_, CY_, 0.); p1, _ = c(CX_, CY_, h); L = np.zeros_like(im); M = np.zeros((H, W), np.uint8); w = np.clip(width * F_ / dd, 1.5, 40); k = (h > .3) & (p0[:, 0] > -60) & (p0[:, 0] < W + 60) & (p1[:, 1] < H + 40) & (p0[:, 1] > -40); o = np.where(k)[0]; o = o[np.argsort(-dd[o])]; a, b = np.round(p0 * 8).astype(int), np.round(p1 * 8).astype(int)
    for i in o:
        q = max(1, int(round(w[i]))); u, v = (int(a[i, 0]), int(a[i, 1])), (int(b[i, 0]), int(b[i, 1])); s = col[i]; m = (int((u[0] * .35 + v[0] * .65)), int(u[1] * .35 + v[1] * .65)); cv2.line(M, u, v, 255, q + 1, cv2.LINE_8, 3); cv2.line(L, u, v, (float(s[0] * .34), float(s[1] * .34), float(s[2] * .42)), q, cv2.LINE_8, 3); cv2.line(L, m, v, (float(s[0] * .66), float(s[1] * .66), float(s[2] * .7)), q, cv2.LINE_8, 3); cv2.circle(L, v, int(max(.6, w[i] * .5) * 8), (float(s[0]), float(s[1]), float(s[2])), -1, cv2.LINE_AA, 3)
    m = cv2.GaussianBlur(M, (3, 3), 0)[..., None].astype(np.float32) / 255 * alpha; im[:] = im * (1 - m) + L * m
    if glow: im += cv2.resize(cv2.GaussianBlur(cv2.resize(L, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 5), (W, H), interpolation=cv2.INTER_LINEAR) * glow * alpha
def tcol(v): return TC(np.asarray(v, np.float32))[0]
def tmax(d): d = float(np.clip(d, 0, len(DT["tmax"]) - 1)); i = min(int(d), len(DT["tmax"]) - 2); return DT["tmax"][i] * (1 - d + i) + DT["tmax"][i + 1] * (d - i)
def tall(v): return np.clip(v - 2, .5, None) ** 1.25 * 1.75

# ── the year, a bar for every day ────────────────────────────────────────────────────────────────────
AN = DT["anom"]; WARM, COLD = ramp([(0, (255, 214, 150), 1), (3, (255, 150, 74), 1), (6, (246, 66, 62), 1), (8.2, (216, 30, 96), 1)]), ramp([(0, (170, 226, 255), 1), (3, (74, 160, 255), 1), (6.4, (90, 84, 255), 1)])
AC = np.where((AN > 0)[:, None], WARM(np.abs(AN).astype(np.float32))[0], COLD(np.abs(AN).astype(np.float32))[0])
def box(Q, M, c, x, y, w, d, z, col, side=1):
    X = np.array([x, x + w, x + w, x, x, x + w, x + w, x], float); Y = np.array([y, y, y + d, y + d] * 2, float); Z = np.array([0] * 4 + [z] * 4, float); p, dd = c(X, Y, Z)
    if p[:, 0].max() < -30 or p[:, 0].min() > W + 30: return
    q = np.round(p * 8).astype(np.int32); s = (1, 2, 6, 5) if c.raw(x + w / 2, y, 0)[0] < 0 else (0, 3, 7, 4)
    for f, k in ((s, .42), ((0, 1, 5, 4), .8), ((4, 5, 6, 7), 1.0) if z > 0 else ((4, 5, 6, 7), .3)): cv2.fillConvexPoly(Q, q[list(f)], tuple(float(min(255, v * k)) for v in col), cv2.LINE_AA, 3); cv2.fillConvexPoly(M, q[list(f)], 255, cv2.LINE_AA, 3)
def paste(im, Q, M, a=1.0, glow=.5):
    m = M[..., None].astype(np.float32) / 255 * a; im[:] = im * (1 - m) + Q * m
    if glow: im += cv2.resize(cv2.GaussianBlur(cv2.resize(Q, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 6), (W, H), interpolation=cv2.INTER_LINEAR) * glow * a
def night(im, t):
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((9, 11, 36), np.float32) * (1 - yy) + np.array((40, 30, 84), np.float32) * yy; im += (1.15 * np.exp(-((GY[:1080, :1920] - 760) / 260) ** 2 - ((GX[:1080, :1920] - 1150) / 900) ** 2) * 1.0)[..., None] * np.array((96, 40, 30), np.float32)
def year(im, c, grow, a=1.0, hi=None):
    """grow: how many days have risen; hi: a (first, last) stretch to keep lit"""
    Q = np.zeros_like(im); M = np.zeros((H, W), np.uint8); _, dd = c(np.arange(len(AN)) * 10., 0., 0.)
    for i in np.argsort(-dd):
        u = float(ease((grow - i) / 9))
        if u > .01: k = 1 if hi is None else .22 + .78 * float(ease((min(i - hi[0], hi[1] - i) + 1.5) / 2)); box(Q, M, c, i * 10., 0., 7.6, 26., AN[i] * ZS[0] * u, AC[i] * k)
    paste(im, Q, M, a)
    for m in range(12):
        d = day(f"2026-{m + 1:02d}-01"); p, q = c(d * 10., -34., 0.); s = float(np.clip(30 * 700 / q, 15, 44))
        if -200 < p[0] < W + 100: text(im, (p[0], p[1]), MON[m], "semi", int(s), IVORY, .85 * a * min(1, max(0, (grow - d) / 10)), "l", shadow=.9)

ZS = [62.]
# ── Himawari: cloud-top temperature every two or three hours, carried smoothly, laid over the real ground ──
IR = {k: (v, np.array([stamp(q) for q in v])) for k, v in PT["ir"].items()}; IRG = dict(narelle=(105, 0), feb=(105, 0), dec=(120, -18))
@lru_cache(6)
def ir(n, i): return cv2.imread(f"{HERE}/sat/ir/{IR[n][0][i]}.jpg", 0)
@lru_cache(3)
def irflow(n, i):
    a, b = ir(n, i), ir(n, i + 1); h, w = a.shape; g = [cv2.resize(255 - z, (w // 4, h // 4), interpolation=cv2.INTER_AREA) for z in (a, b)]; F = cv2.calcOpticalFlowFarneback(g[0], g[1], None, .5, 4, 31, 5, 7, 1.5, 0); return cv2.resize(cv2.GaussianBlur(F, (0, 0), 4), (w, h), interpolation=cv2.INTER_LINEAR) * 4
def cloud_at(n, h):
    T_ = IR[n][1]; i = int(np.clip(np.searchsorted(T_, h, "right") - 1, 0, len(T_) - 2)); u = float(np.clip((h - T_[i]) / (T_[i + 1] - T_[i]), 0, 1)); a, b = ir(n, i).astype(np.float32), ir(n, i + 1).astype(np.float32); F = irflow(n, i); H_, W_ = a.shape; X, Y = GX[:H_, :W_], GY[:H_, :W_]
    return cv2.remap(a, X - F[..., 0] * u, Y - F[..., 1] * u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * (1 - u) + cv2.remap(b, X + F[..., 0] * (1 - u), Y + F[..., 1] * (1 - u), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * u
@lru_cache(1)
def bm(): return cv2.imread(f"{HERE}/sat/bm.jpg")[..., ::-1].copy()
@lru_cache(4)
def o8(i): return cv2.imread(f"{HERE}/sat/o8_{PT['o8'][i]}.jpg")[..., ::-1].copy()
@lru_cache(4)
def e8(i): return cv2.imread(f"{HERE}/sat/e8_{PT['e8'][i]}.jpg")[..., ::-1].copy()
OD = [day(d) for d in PT["o8"]]; ED = [day(d) for d in PT["e8"]]
@lru_cache(2)
def feather(w, h, q): return (ease(np.minimum(np.minimum(np.arange(w)[None], w - 1 - np.arange(w)[None]), np.minimum(np.arange(h)[:, None], h - 1 - np.arange(h)[:, None])) / q) * 255).astype(np.uint8)
def over(im, c, a, lo, la, s, q=90):
    M = LL(c, s, s, lo, la); k = cv2.warpPerspective(feather(a.shape[1], a.shape[0], q), M, (W, H), flags=cv2.INTER_LINEAR)[..., None].astype(np.float32) / 255; im[:] = im * (1 - k) + cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * k
def blend(fn, D_, d): i = int(np.clip(np.searchsorted(D_, d, "right") - 1, 0, len(D_) - 2)); u = float(np.clip((d - D_[i]) / (D_[i + 1] - D_[i]), 0, 1)); return fn(i) if u < .004 else fn(i + 1) if u > .996 else cv2.addWeighted(fn(i), 1 - u, fn(i + 1), u, 0)
def land(im, c, d, dim=1.0, grey=0.0, rivers=False):
    im[:] = cv2.warpPerspective(bm(), LL(c, .025, .025, 94, 4), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(6, 14, 36)).astype(np.float32); over(im, c, blend(o8, OD, d), 110, -9, .02)
    if rivers: water(im, c, d)
    g = im.mean(2, keepdims=True); im[:] = (g + (im - g) * (1.22 - grey)) * dim * 1.12; im += np.clip(im - cv2.GaussianBlur(im, (0, 0), 2), -26, 26) * .5; np.clip(im, 0, 250, im); im *= 1 - SHADE
@lru_cache(4)
def wet(i): z = e8(i).astype(np.float32); return (np.clip((z[..., 2] - z[..., 0] - 38) / 60, 0, 1) * 255).astype(np.uint8)
def water(im, c, d):
    k = cv2.warpPerspective(blend(wet, ED, d), LL(c, 1 / 140, 1 / 140, 132, -22), (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255; wash(im, np.array((16, 104, 190), np.float32), k * .95); im += (cv2.GaussianBlur(k, (0, 0), 9) * .35)[..., None] * np.array((30, 130, 220), np.float32)
def storm(im, c, n, h, d, dim=.95):
    land(im, c, d, dim); q = cloud_at(n, h); lo, la = IRG[n]; M = LL(c, .025, .025, lo, la); z = cv2.warpPerspective(q, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255) / 255 * 140 + 180; ek = cv2.warpPerspective(feather(q.shape[1], q.shape[0], 90), M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    a = np.clip((284 - z) / 46, 0, 1) ** 1.15 * .97 * ek; sh = cv2.GaussianBlur(z, (0, 0), 2.2); lit = np.clip(.80 + (np.roll(sh, 3, 1) - sh) * .03 + (np.roll(sh, -3, 0) - sh) * -.02 + np.clip((232 - z) / 50, 0, 1) * .16, .45, 1.12); im *= 1 - np.roll(np.roll(cv2.GaussianBlur(a, (0, 0), 5), 7, 0), 5, 1)[..., None] * .4; im[:] = im * (1 - a[..., None]) + np.array((238, 243, 252), np.float32) * lit[..., None] * a[..., None]; np.clip(im, 0, 252, im); im *= 1 - SHADE * .7
def under(im, c, d=20, dim=.5): land(im, c, d, dim, .55)
HIM = "Clouds: Himawari-9, JMA and NOAA. Ground: NASA"
def aest(im, h, a, lab="in Brisbane", off=10): z, q = clock(h, off); text(im, (W - 66, 48), z, "serif", 60, IVORY, a, "r", shadow=.95); text(im, (W - 66, 122), f"{int(q[:2])}:00 {lab}", "semi", 28, APRICOT, a, "r", shadow=.95)
def lake(c0, c1, s, e): x, y = PT["meta"]["lk04"][0] + 101000, PT["meta"]["lk04"][1] - 105000; return path([(s, x + c0[0], y + c0[1], c0[2], c0[3], c0[4]), (e, x + c1[0], y + c1[1], c1[2], c1[3], c1[4])])
TR = np.array(PT["track"]); TX = lambda h: (np.interp(h, TR[:, 0], TR[:, 1]), np.interp(h, TR[:, 0], TR[:, 2]))

def s_open(im, t, f):
    a, o2, o3, z = SC["open"]["start"], b0("open2"), b0("open3"), SC["open"]["end"]; q1 = cue("open1", "april|sea") - .7; w2, w3 = cue("open2", "winter") - .5, cue("open2", "lake") - .7; ed = [a - 9, q1, o2 - .3, w2, w3, o3 - .3]; i = max(k for k, e in enumerate(ed) if e <= t); u = float(ease((t - ed[i]) / (1.6 if i == 1 else .9))) if i else 1.0
    def shot(i, im):
        s = max(ed[i], a); v = t - s
        if i in (0, 1): photo(im, lake((9000, 9000, 50, -8, 24), (-3000, -3000, 74, 6, 34), a - 1, o2 + 1)(t), ("lk01", "lk04")[i])
        elif i == 2: c = path([(s, 700, 1050, 1.5, 0, 14), (s + 9, -500, 1000, 1.7, 0, 24)])(t); storm(im, c, "narelle", stamp("03190600") + v * 11, 78)
        elif i == 3: e, n = PT["meta"]["sn08"][0] + 17000, PT["meta"]["sn08"][1] - 15500; photo(im, path([(s, e, n - 1500, 15, -14, 40), (s + 6, e, n + 500, 11, 4, 46)])(t), "sn08")
        elif i == 4: photo(im, lake((-20000, 0, 62, 10, 40), (6000, 4000, 52, -4, 30), s, s + 8)(t), "lk07")
        else: land(im, path([(s, 0, -120, 2.7, -6, 8), (z + 1, 0, -120, 2.35, 3, 16)])(t), 130)
    shot(i, im)
    if u < 1: o = np.zeros_like(im); shot(i - 1, o); im[:] = o * (1 - u) + im * u
    k = fade(t, a + .1, q1 - .1, .5) if t > .5 else 1.0; big(im, t, (58, 60), "January", 200, IVORY, k); text(im, (72, 290), "almost 50°C", "serif", 84, YELLOW, fade(t, cue("open1", "fifty|50") - .5, q1 - .1, .5), shadow=.95); k = fade(t, q1 + .7, o2 - .2, .5); big(im, t, (58, 60), "April", 200, IVORY, k); text(im, (72, 290), "a sea in the desert", "serif", 84, TEAL, k, shadow=.95)
    k = fade(t, o2 + .3, w2 - .1, .5); big(im, t, (58, 60), "3 landfalls", 180, IVORY, k); k = fade(t, w2 + .4, w3 - .1, .5); big(im, t, (58, 60), "94 cm of snow", 170, IVORY, k); text(im, (72, 260), "where nearly 2 metres is normal", "serif", 66, YELLOW, k, shadow=.95); k = fade(t, w3 + .4, o3 - .3, .5); big(im, t, (58, 60), "Kati Thanda–Lake Eyre", 150, IVORY, k); k = fade(t, o3 + .3); big(im, t, (W / 2, 70), "Australia, 2026", 190, IVORY, k, "m"); frame_text(im, HIM if i == 2 else "NASA: VIIRS, clouds removed" if i == 5 else "Contains modified Copernicus Sentinel data 2026" + (". Snow: Snowy Hydro, Spencers Creek" if i == 3 else ""))
def tm(d): d = float(np.clip(d, 0, 6.999)); i = int(d); return DT["tmax"][i] * (1 - d + i) + DT["tmax"][i + 1] * (d - i)
def hh(v): return np.clip(v - 14, .5, None) ** 1.3 * 5.2
def s_heat(im, t, f):
    a, b, z = SC["heat"]["start"], b0("heat2"), SC["heat"]["end"]; m = cue("heat1", "marree|marie|mary|murray") - .4; d = np.interp(t, [a, a + 7, m, b - .8, z], [0, 2.4, 3, 7, 7]); c = path([(a - 1, 0, -260, 2.7, -16, 46), (m, 60, -300, 2.3, -4, 52), (b, 260, -480, 1.7, 8, 55), (z + 1, 420, -640, 1.5, 18, 56)])(t); under(im, c); v = tm(d); g = ease((t - a + .4) / 1.6); columns(im, c, hh(v) * g, tcol(v), 31); title(im, t, a, "The highest temperature each day", "", size=60); big(im, t, (62, 84), f"{24 + int(round(d))} January", 130, IVORY, fade(t, a + .5)); D_ = max(0, min(5, int(round(d)) - 2)); pin(im, c, 138.07, -29.65, "Marree", "above 48°C" + (f", day {D_} in a row" if D_ > 1 else ""), fade(t, m, b - .1) * float(D_ > 0), -230, 190, YELLOW, 84)
    pin(im, c, 137.16, -30.45, "50.0°C", "Andamooka, 29 January", fade(t, cue("heat2", "two|2") - .3), -260, 170, YELLOW, 100); pin(im, c, 142.0, -35.12, "48.9°C", "Walpeup, a new record for Victoria", fade(t, cue("heat2", "victoria") - .2), -330, 250, YELLOW, 100); frame_text(im, "Daily highs: NASA POWER. Records: Bureau of Meteorology. Map: NASA")
@lru_cache(1)
def vic(): return cv2.imread(f"{HERE}/sat/vic.jpg")[..., ::-1].astype(np.float32)
def s_fire(im, t, f):
    a, z = SC["fire"]["start"], SC["fire"]["end"]; c = path([(a - 1, 1030, -1020, .62, -5, 10), (z + 1, 1110, -1120, .36, 5, 26)])(t); lay_ll(im, c, vic(), 137, -32, 16 / 2100, 9 / 1180, 1.0, 1.05, .35); title(im, t, a, "Victoria, 11 January, from space", "Smoke over the hills", cue("fire1", "half") - .5, 92); k = fade(t, cue("fire1", "half") - .3); big(im, t, (62, 70), "450,000 hectares", 130, IVORY, k); text(im, (70, 226), "burned in Victoria by the end of January", "semi", 36, IVORY, k, shadow=.95); k = fade(t, cue("fire1", "four|400") - .3); big(im, t, (62, 300), "More than 400 homes", 100, IVORY, k); frame_text(im, "Satellite: NASA VIIRS. Fires: Bureau of Meteorology")
def s_rain(im, t, f):
    a, b, z = SC["rain"]["start"], b0("rain2"), SC["rain"]["end"]; q = cue("rain1", "here|here's") - .8; u = float(ease((t - q) / 1.2))
    if u < 1: c = path([(a - 1, 0, 500, 2.4, 0, 10), (q + 2, 60, 200, 1.9, 4, 22)])(t); h = np.interp(t, [a - 1, q + 2], [stamp("02200200"), stamp("02252000")]); storm(im, c, "feb", h, 50); title(im, t, a, "Wet air from the tropics", "February", q - .1, 120); aest(im, h, fade(t, a + .7, q))
    if u > 0:
        o = np.zeros_like(im); c = path([(q - 1, 0, -120, 2.75, -14, 50), (b, 120, -120, 2.2, 2, 54), (z + 1, 260, -60, 1.75, 14, 56)])(t); under(o, c, 40); g = np.clip((t - q) / (b + 2 - q), 0, 1) * 26.99; i = int(g); r = DT["rain"]; v = r[i] * (1 - g + i) + r[i + 1] * (g - i); columns(o, c, v * 1.5, RC(v)[0], 31); title(o, t, q + .4, "Rain so far this month", "", size=60); big(o, t, (62, 84), f"{int(g) + 2 if g > 1 else 1} February", 130, IVORY, fade(t, q + .7)); k = fade(t, cue("rain2", "three|3.5") - .4); big(o, t, (62, 250), "3.5 times", 170, YELLOW, k); text(o, (72, 450), "the usual February rain, across the Lake Eyre basin", "semi", 36, IVORY, k, shadow=.95); im[:] = im * (1 - u) + o * u
    frame_text(im, HIM if u < .5 else "Rain: NOAA CPC gauges. Basin average: Bureau of Meteorology. Map: NASA")
RV = {k: np.array(v) for k, v in PT["rivers"].items()}
def s_river(im, t, f):
    a, b, z = SC["river"]["start"], b0("river2"), SC["river"]["end"]; s = cue("river1", "these|they") - .4; c = path([(a - 1, 0, -150, 2.6, 0, 6), (s + 1, 540, 210, 1.05, -6, 24), (b, 520, 160, .92, 2, 34), (z + 1, 370, -60, .5, 10, 46)])(t); d = np.interp(t, [a, b, z], [20, 62, 118]); land(im, c, d, .92, 0, True); u = np.clip((t - s) / 5.5, 0, 1); L = np.zeros((H, W), np.float32); G = np.zeros((H, W), np.float32)
    for n, (k, r) in enumerate(RV.items()):
        p = geo(c, r[:, 0], r[:, 1]); m = int(len(p) * ease(u)); 
        if m > 1: cv2.polylines(G, [P(p[:m])], False, .75, 3, cv2.LINE_AA, 4)
        for w in range(9):
            h = ((t - s) * .055 + w / 9 + n * .13) % 1 * len(p); 
            if h < m: j = int(h); q = p[max(0, j - 7):j + 1]; (len(q) > 1) and cv2.polylines(L, [P(q)], False, 1.0, 6, cv2.LINE_AA, 4)
    screen(im, (70, 190, 255), np.clip(G * .9 + cv2.GaussianBlur(G, (0, 0), 6) * .9, 0, 1)); screen(im, (214, 246, 255), np.clip(L + cv2.GaussianBlur(L, (0, 0), 7) * .9, 0, 1)); title(im, t, a, "The heart of Australia", "Rivers that run inland", size=96); e = fade(t, s + 2.5, z - 2)
    for k, x, y, dx in (("Georgina", 138.6, -21.9, -30), ("Diamantina", 140.7, -23.0, 26), ("Thomson", 143.4, -23.2, 30), ("Cooper Creek", 140.4, -27.65, 20)): p = geo(c, x, y); text(im, (p[0] + dx, p[1] - 14), k, "serif", 42, IVORY, e, "l" if dx > 0 else "r", shadow=.95)
    pin(im, c, 137.35, -28.6, "15 m below sea level", "the lowest place in Australia", fade(t, cue("river1", "fifteen|15") - .4), -210, 40, YELLOW, 66); text(im, (W - 66, 48), dayname(d), "serif", 54, IVORY, fade(t, a + 1), "r", shadow=.95); frame_text(im, "NASA VIIRS, 8-day pictures, with water picked out in blue. Rivers: Natural Earth")
def dayname(d): z = np.datetime64("2026-01-01") + int(d); return f"{int(str(z)[8:10])} {MON[int(str(z)[5:7]) - 1]}"
def s_lake(im, t, f):
    a, b, d, z = SC["lake"]["start"], b0("lake2"), b0("lake3"), SC["lake"]["end"]; ks = [(-9, "lk01", "January"), (cue("lake1", "april") - 1.6, "lk04", "April"), (cue("lake1", "middle|winter") - .8, "lk07", "July")]; i = max(k for k, q in enumerate(ks) if q[0] <= t); u = float(ease((t - ks[i][0]) / 1.5)) if i else 1.0; x, y = PT["meta"]["lk04"][0] + 101000, PT["meta"]["lk04"][1] - 105000; c = path([(a - 1, x + 4000, y + 24000, 96, 0, 6), (b, x + 2000, y + 4000, 78, 4, 24), (cue("lake2", "wade") + 1, x + 12000, y - 14000, 38, 12, 48), (d + 2, x + 22000, y - 9000, 34, 4, 46), (z + 1, x - 10000, y + 6000, 72, -6, 34)])(t); photo(im, c, ks[i][1])
    if u < 1: o = np.zeros_like(im); photo(o, c, ks[i - 1][1]); im[:] = o * (1 - u) + im * u
    text(im, (66, 52), "Kati Thanda–Lake Eyre, from space", "semi", 27, APRICOT, fade(t, a + .5), shadow=.95); e = b - .1; big(im, t, (62, 84), ks[i][2], 150, IVORY, fade(t, a + .5, e) * u)
    if i and u < 1: big(im, t, (62, 84), ks[i - 1][2], 150, IVORY, (1 - u) * fade(t, a, e))
    w = cue("lake2", "when") - .3; k = fade(t, cue("lake2", "eighty|80") - .5, w); big(im, t, (62, 90), "About 80% covered", 130, YELLOW, k); text(im, (72, 250), "late June, a pilot's estimate", "semi", 34, IVORY, k, shadow=.95); q = cue("lake2", "wade") - .8; k = fade(t, w + .2, q); big(im, t, (62, 90), "Almost half of Wales", 120, IVORY, k); text(im, (72, 236), "about 9,500 square kilometres when full", "semi", 34, IVORY, k, shadow=.95); k = fade(t, q + .2, d - .2); big(im, t, (62, 90), "1 to 2 metres deep", 130, TEAL, k); birds(im, c, t, d, x, y); frame_text(im, "Contains modified Copernicus Sentinel data 2026. Depth and cover: ABC News")
BR_ = np.random.default_rng(5).uniform(0, 1, (170, 6))
def birds(im, c, t, d, x, y):
    k = fade(t, cue("lake3", "pelicans") - .8, 1e9, 1.5)
    if k < .01: return
    L = np.zeros((H, W), np.float32); S_ = np.zeros((H, W), np.float32)
    for b in BR_:
        fl = int(b[0] * 5); ph = (t - d) * (46 + 10 * (fl % 3)); X = -500 - fl * 330 + ph * 4.1 + (b[1] - .5) * 520; Y = 300 + fl * 120 + (b[2] - .5) * 210 + 50 * np.sin(X / 420 + fl) + abs(b[1] - .5) * 90; s = 7 + 7 * b[3]; w = np.sin(t * (6.2 + b[4]) + b[5] * 6.3); w = w if np.sin(t * .9 + b[5] * 20) > -.3 else .35
        if -40 < X < W + 40:
            q = np.array([[X - s * 1.5, Y - s * w * .8], [X - s * .6, Y - s * .28 * (1 + w * .4)], [X, Y], [X + s * .6, Y - s * .28 * (1 + w * .4)], [X + s * 1.5, Y - s * w * .8]]); cv2.polylines(L, [P(q)], False, 1.0, 3, cv2.LINE_AA, 4); cv2.polylines(S_, [P(q + [26, 60])], False, 1.0, 3, cv2.LINE_AA, 4)
    im *= 1 - (cv2.GaussianBlur(S_, (0, 0), 2.5) * .45 * k)[..., None]; wash(im, np.array((252, 250, 244), np.float32), np.clip(L, 0, 1) * k)
def s_narelle(im, t, f):
    a, b, d, z = SC["narelle"]["start"], b0("nar2"), b0("nar3"), SC["narelle"]["end"]; g, n = cue("nar1", "gulf") - .5, cue("nar1", "northern") - .3; o, w = cue("nar2", "indian") - .3, cue("nar2", "struck|western") - .3; L1, L2, L3 = stamp("03192100"), stamp("03211900"), stamp("03270600"); q = cue("nar1", "queensland") - .2; h = np.interp(t, [a - 1, q, g + .5, n + .4, b + 1, o, w, w + 3, z + 1], [stamp("03180200"), L1, L1 + 18, L2, L2 + 14, stamp("03241800"), L3, L3 + 9, L3 + 22]); x, y = TX(h); k = float(ease((t - d + 1) / 2.6)); X, Y = float(X_(np.interp(h, TR[:, 0], TR[:, 1]))), float(Y_(y)); X, Y = float(np.mean([X_(TX(h + e)[0]) for e in range(-18, 19, 6)])), float(np.mean([Y_(TX(h + e)[1]) for e in range(-18, 19, 6)])); c = Cam((X + 120 * np.sin(t / 7)) * (1 - k) - 50 * k, (Y - 260) * (1 - k) + 420 * k, 1.32 * (1 - k) + 2.35 * k, 4 * np.sin(t / 9), 20 - 6 * k); storm(im, c, "narelle", h, 78)
    j = TR[:, 0] <= h; p = geo(c, np.r_[TR[j, 1], x], np.r_[TR[j, 2], y]); line(im, p, YELLOW, 4, .9 * INKA[0], 8); dot(im, p[-1], 9, IVORY, INKA[0], glow=12); title(im, t, a, "Tropical cyclone", "Narelle", size=130); aest(im, h, fade(t, a + .6)); r_ = d - .2
    for hq, lb, sb, dx, dy, s, e in ((L1, "1", "Queensland, 20 March", 170, 120, q, g + 1.2), (L2, "2", "Northern Territory, 22 March", 90, 190, n + .4, b + 1.5), (L3, "3", "Western Australia, 27 March", 200, 110, w, d - .3)): pin(im, c, *TX(hq), lb, sb, (fade(t, s + .2, e) + fade(t, d + 1.4)), dx, dy, YELLOW, 100)
    k2 = fade(t, d + 1.5); text(im, (66, 270), "The only other: Ingrid, in 2005", "serif", 58, IVORY, fade(t, cue("nar3", "only") - .3), shadow=.95); frame_text(im, HIM + ". Track: IBTrACS, NOAA. Landfalls: Bureau of Meteorology")
def s_snow(im, t, f):
    a, z = SC["snow"]["start"], SC["snow"]["end"]; e, n = PT["meta"]["sn08"][0] + 19500, PT["meta"]["sn08"][1] - 13500; c = path([(a - 1, e - 3000, n - 3500, 19, -16, 38), (z + 1, e + 1500, n - 500, 12.5, 6, 50)])(t); photo(im, c, "sn08"); title(im, t, a, "The Snowy Mountains, 31 August", "The snow that barely came", size=88); q = cue("snow1", "two|2") - .8; r = cue("snow1", "ninety|94") - .8
    for x, v, lab, col, s in ((1370, 196, "a normal peak", IVORY, q), (1620, 94.5, "2026", YELLOW, r)):
        u = float(ease((t - s) / 1.3)); 
        if u > 0: y1 = 900 - v * 2.9 * u; shape(im, lambda m: cv2.rectangle(m, (x * 16, int(y1 * 16)), ((x + 150) * 16, 900 * 16), 255, -1, cv2.LINE_AA, 4), col, .88 * INKA[0], 8); big(im, t, (x + 75, y1 - 92), f"{v * u:.0f} cm", 64, col, min(1, u * 2), "m"); text(im, (x + 75, 916), lab, "semi", 30, IVORY, u, "m", shadow=.95)
    frame_text(im, "Contains modified Copernicus Sentinel data 2026. Snow depth at Spencers Creek: Snowy Hydro")
def s_spring(im, t, f):
    a, z = SC["spring"]["start"], SC["spring"]["end"]; c = path([(a - 1, 100, -300, 2.6, 12, 46), (z + 1, 200, -250, 2.15, -8, 54)])(t); under(im, c, 285); q = cue("spr1", "rain") - .8; g = np.clip((t - q) / (z - 1 - q), 0, 1) * 29.99; i = int(g); r = DT["octr"]; v = r[i] * (1 - g + i) + r[i + 1] * (g - i); (g > 0) and columns(im, c, v * 1.9, RC(v * 1.3)[0], 31); title(im, t, a, "September to November", "Spring", q - .2, 130)
    for lo, la, tx, sb, w in ((147, -32.6, "Warmest spring", "New South Wales", "wales"), (146.6, -42, "Warmest spring", "Tasmania", "tasmania")): pin(im, c, lo, la, tx, sb, fade(t, cue("spr1", w) - .4, q), 190, -60, YELLOW, 60)
    k = fade(t, q + .3); text(im, (66, 52), "Rain so far in October", "semi", 27, APRICOT, k, shadow=.95); big(im, t, (62, 84), f"{int(g) + 1 + (g > 29.5)} October", 130, IVORY, k); k = fade(t, cue("spr1", "double") - .4); big(im, t, (62, 260), "91% more", 150, YELLOW, k); text(im, (72, 440), "rain than normal, across the country", "semi", 36, IVORY, k, shadow=.95); frame_text(im, "Rain: NOAA CPC gauges. Averages: Bureau of Meteorology. Map: NASA")
def s_dec(im, t, f):
    a, z = SC["dec"]["start"], SC["dec"]["end"]; c = path([(a - 1, 850, -1000, 1.35, -4, 14), (z + 1, 1120, -930, 1.0, 5, 28)])(t); q = cue("dec1", "single|night") - .6; h = np.interp(t, [a - 1, q, z + 1], [stamp("12220200"), stamp("12230000"), stamp("12241600")]); storm(im, c, "dec", h, 336); title(im, t, a, "The week before Christmas", "All at once", size=110); aest(im, h, fade(t, a + .7), "in Sydney", 11)
    for lo, la, nm, w, dx, dy in ((144.96, -37.81, "Melbourne", "melbourne", 150, 90), (138.6, -34.93, "Adelaide", "adelaide", -110, -110), (147.33, -42.88, "Hobart", "hobart", 130, 20)): pin(im, c, lo, la, {"Melbourne": "38.8°C", "Adelaide": "39.6°C", "Hobart": "40°C"}[nm], nm, fade(t, cue("dec1", w) - .3, q), dx, dy, YELLOW, 84)
    pin(im, c, 151.2, -33.87, "Storms", "Sydney, Christmas Eve", fade(t, cue("dec1", "sydney") - .5), 120, -90, IVORY, 72); frame_text(im, HIM + ". Highs on 22 December: ABC News")
def s_year(im, t, f):
    a, b, z = SC["year"]["start"], b0("year2"), SC["year"]["end"]; q = [cue("year2", "heat") - .4, cue("year2", "february") - .5, cue("year2", "look|rest") - .5]; night(im, t); c = path([(a - 1, 420, 250, .72, 14, 64), (a + 3, 700, 250, .72, 10, 64), (b - 1, 3250, 250, .76, -8, 64), (q[0] + .3, 420, 230, .58, 8, 64), (q[1] - .2, 460, 230, .58, 6, 64), (q[1] + 1, 640, 200, .55, 4, 64), (q[2] - .8, 740, 200, .56, 0, 64), (q[2] + 2, 1790, 520, 2.12, 0, 58), (z + 1, 1790, 520, 2.05, 0, 56)])(t); g = np.interp(t, [a, a + 3, b - 1], [8, 74, 372]); ZS[0] = 62 + 90 * float(ease((t - q[2] + .8) / 2.8)); year(im, c, g); title(im, t, a, "Every day of 2026, against normal", "The whole year", b - .3, 120); text(im, (70, 236), "Red: warmer than normal     Blue: colder", "semi", 36, IVORY, fade(t, a + 1, b - .3), shadow=.95); big(im, t, (62, 70), "The heat", 120, YELLOW, fade(t, q[0], q[1] - .2, .5)); big(im, t, (62, 70), "The rain", 120, (170, 226, 255), fade(t, q[1], q[2] - .2, .5)); n = int(round(float((AN > 0).mean()) * 10)); k = fade(t, q[2] + 1); big(im, t, (W / 2, 60), f"{n} days in every 10", 170, YELLOW, k, "m"); text(im, (W / 2, 262), "were warmer than normal", "semi", 42, IVORY, k, "m", shadow=.95); frame_text(im, "To 21 December. Average of 18 places against 1991 to 2020: NASA POWER, our calculation")
YR = np.array(PT["years"]); YC = ramp([(-1.1, (70, 90, 226), 1), (-.4, (80, 176, 246), 1), (.1, (150, 222, 220), 1), (.55, (252, 218, 130), 1), (1.0, (255, 138, 70), 1), (1.5, (232, 44, 76), 1)]); YK = YC(YR[:, 1].astype(np.float32))[0]
def s_long(im, t, f):
    a, z = SC["long"]["start"], SC["long"]["end"]; night(im, t); w = cue("long1", "now") - .8; NY = len(YR); c = path([(a - 1, 420, 330, .8, 14, 63), (a + 5, 1000, 330, .82, 6, 63), (w - 1, 1950, 330, .84, -12, 64), (w + 2, 1170, 470, 1.6, 0, 56), (z + 1, 1170, 470, 1.54, 0, 55)])(t); g = np.interp(t, [a - .5, w - 2], [2, NY + 8]); Q = np.zeros_like(im); M = np.zeros((H, W), np.uint8); _, dd = c(np.arange(NY) * 20., 0., 0.)
    for i in np.argsort(-dd):
        u = float(ease((g - i) / 6))
        if u > .01: box(Q, M, c, i * 20., 0., 15., 40., (YR[i, 1] + 1.6) * (100 + 75 * float(ease((t - w + 1) / 3))) * u, YK[i])
    paste(im, Q, M)
    for i in range(NY):
        if YR[i, 0] % 20 == 0 or i == NY - 1: p, q = c(i * 20. + 7, -44., 0.); text(im, (p[0], p[1]), str(int(YR[i, 0])), "semi", int(np.clip(30 * 1500 / q, 18, 44)), IVORY, .9 * min(1, max(0, (g - i) / 5)), "m", shadow=.9)
    title(im, t, a, "The average temperature of Australia, every year since 1910", "116 years", w, 120); k = fade(t, cue("long1", "one|1.5") - .4); big(im, t, (W / 2, 56), "+1.5°C", 190, YELLOW, k, "m"); text(im, (W / 2, 280), "the last ten years against the first thirty", "semi", 38, IVORY, k, "m", shadow=.95); frame_text(im, "Bureau of Meteorology, to 2025. The figure for 2026 comes in January")
def s_close(im, t, f):
    a, b, z = SC["close"]["start"], b0("end2"), SC["close"]["end"]; q, w = cue("end1", "cyclone") - .5, cue("end1", "somewhere") - .6; j = cue("end2", "jet") - 1.2; ed = [a - 9, q, w, j]; i = max(k for k, e in enumerate(ed) if e <= t); u = float(ease((t - ed[i]) / 1.0)) if i else 1.0
    def shot(i, im):
        s = max(ed[i], a - 1); v = t - s
        if i == 0: photo(im, lake((0, 6000, 84, 0, 14), (0, 0, 70, 6, 28), a - 1, q + 1)(t), "lk04")
        elif i == 1: c = path([(s, -1500, 420, 1.5, 0, 14), (s + 6, -1750, 250, 1.3, 3, 22)])(t); storm(im, c, "narelle", stamp("03251200") + v * 5, 78)
        elif i == 2: x, y = PT["meta"]["lk04"][0] + 101000, PT["meta"]["lk04"][1] - 105000; c = lake((26000, -6000, 40, 6, 46), (4000, 0, 66, -5, 32), s, j + 1)(t); photo(im, c, "lk07"); birds2(im, c, t, w)
        else: land(im, path([(s, 0, -120, 2.4, 3, 12), (z + 1, 0, -120, 2.75, -2, 6)])(t), 150, .7)
    shot(i, im)
    if u < 1: o = np.zeros_like(im); shot(i - 1, o); im[:] = o * (1 - u) + im * u
    k = fade(t, b + .2, j - .1); big(im, t, (W / 2, 80), "What did you see?", 130, IVORY, k, "m"); k = fade(t, j + .6); big(im, t, (W / 2, 380), "Under the Jet", 200, IVORY, k, "m"); text(im, (W / 2, 620), "Happy New Year", "serif", 64, APRICOT, fade(t, cue("end2", "happy") - .2), "m", shadow=.95); frame_text(im, HIM if i == 1 else "NASA: VIIRS" if i == 3 else "Contains modified Copernicus Sentinel data 2026")
def birds2(im, c, t, w):
    global cue; q = cue; cue = lambda *a, **k: w; birds(im, c, t, w, 0, 0); cue = q

FN = {k[2:]: v for k, v in list(globals().items()) if k.startswith("s_")}; XF = 1.3; SAME = set()
GRAIN = np.random.default_rng(1).normal(0, 1.1, (H + 64, W + 64, 1)).astype(np.float32)
def scene(s, t, f): im = np.zeros((H, W, 3), np.float32); FN[s["scene"]](im, t, f); return im
def zoom(I, s): return cv2.warpAffine(I, np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
def probe(f): pass
def frame(f):
    t = f / FPS; S = T["scenes"]; i = max(k for k, s in enumerate(S) if s["start"] - XF / 2 <= t or k == 0); INKA[0] = 1.0
    if i + 1 < len(S): INKA[0] = float(1 - ease((t - (S[i + 1]["start"] - XF / 2 - .45)) / .45))
    if i and t < S[i]["start"] + XF / 2:
        u = float((t - S[i]["start"] + XF / 2) / XF); INKA[0] = 0; A = scene(S[i - 1], t, f); INKA[0] = 0; B = scene(S[i], t, f); e = float(ease(u)); im = A * (1 - e) + B * e if (S[i - 1]["scene"], S[i]["scene"]) in SAME else zoom(A, 1 + .16 * e) * (1 - e) + zoom(B, 1 + .08 * (1 - e)) * e
    else: INKA[0] *= float(ease((t - S[i]["start"] - XF / 2) / .4)) if i else 1; im = scene(S[i], t, f)
    if t < .8: im = im * float(.35 + .65 * ease(t / .8))
    if t > DUR - 1.6: im = im * float(ease((DUR - t) / 1.6))
    g = np.random.default_rng(f).integers(0, 64, 2); return np.clip(im + GRAIN[g[0]:g[0] + H, g[1]:g[1] + W], 0, 255).astype(np.uint8)

if __name__ == "__main__":
    a = sys.argv; out = a[2] if a[1] != "--part" else a[4]; os.makedirs(out, exist_ok=True)
    if a[1] in ("--stills", "--sheet"):
        import time, traceback
        for t in ([float(x) for x in a[3:]] if a[1] == "--stills" else [b["end"] - .4 for b in T["beats"]]):
            t0 = time.time()
            try: cv2.imwrite(f"{out}/s{t:06.1f}.jpg", frame(int(t * FPS))[..., ::-1], [1, 92]); print(t, round(time.time() - t0, 1), flush=True)
            except Exception: print("FAILED", t); traceback.print_exc()
    else:
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); lo, hi = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", "60", f"{out}/part_{i:03d}.mp4"], stdin=subprocess.PIPE)
        probe(lo)
        for f in range(lo, hi):
            p.stdin.write(frame(f).tobytes())
            if (f - lo) % 60 == 0: print(f - lo, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
