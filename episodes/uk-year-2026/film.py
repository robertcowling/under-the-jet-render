"""Britain's year in weather, 2026. python film.py --stills OUT t t | --part i n OUT | --sheet OUT
Every frame depends only on its own time. Camera and helpers shared with the Venice and drought films."""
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

# ── Britain on a flat plane, in km from 53 N 2 W ────────────────────────────────────────────────────
KX, KY = 111.2 * np.cos(np.radians(53.5)), 111.2; X_ = lambda lo: (np.asarray(lo, float) + 2) * KX; Y_ = lambda la: (np.asarray(la, float) - 53) * KY
UKD = PT["uk"]; day = lambda s: float((np.datetime64(s) - np.datetime64("2026-01-01")).astype(int)); UKD = [d for d in UKD if d <= "2026-11-26"]; UD = [day(d) for d in UKD]      # after 26 November no view was clear enough
@lru_cache(3)
def ukp(i): return cv2.imread(f"{HERE}/sat/uk_{UKD[i]}.jpg")[..., ::-1].copy()
@lru_cache(1)
def base(): a = cv2.imread(f"{HERE}/sat/base.jpg")[..., ::-1].astype(np.float32); g = a.mean(2, keepdims=True); return np.clip((g + (a - g) * .35) * np.array((.5, .56, .74), np.float32), 0, 255).astype(np.uint8)
@lru_cache(1)
def edge(w, h): q = np.minimum(np.minimum(np.arange(w)[None], w - 1 - np.arange(w)[None]), np.minimum(np.arange(h)[:, None], h - 1 - np.arange(h)[:, None])) / 110.0; return (ease(q) * 255).astype(np.uint8)
def britain(im, c, d, sky=(24, 30, 66), dim=1.0, grey=0.0):
    """The cloud-free picture for day d, blended between dates, under the camera."""
    i = int(np.clip(np.searchsorted(UD, d, "right") - 1, 0, len(UD) - 2)); u = float(np.clip((d - UD[i]) / (UD[i + 1] - UD[i]), 0, 1)); a = ukp(i); a = a if u < .003 else ukp(i + 1) if u > .997 else cv2.addWeighted(a, 1 - u, ukp(i + 1), u, 0); h, w = a.shape[:2]; sx, sy = 12.4 / w, 9.6 / h
    A = lambda sx, sy, lo, la: c.ground() @ np.array([[sx * KX, 0, (lo + 2 + sx / 2) * KX], [0, -sy * KY, (la - 53 - sy / 2) * KY], [0, 0, 1.0]]); M = A(sx, sy, -9, 59.2); im[:] = cv2.warpPerspective(base(), A(50 / 3000, 24 / 1440, -30, 66), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 26, 52)).astype(np.float32)
    k = cv2.warpPerspective(edge(w, h), M, (W, H), flags=cv2.INTER_LINEAR)[..., None].astype(np.float32) / 255; im[:] = im * (1 - k) + cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * k; m = c.d / F_
    if m < .7: im += np.clip(im - cv2.GaussianBlur(im, (0, 0), 1.4 / m), -30, 30) * .5; np.clip(im, 0, 255, im)
    if grey: g = im.mean(2, keepdims=True); im[:] = im * (1 - grey) + g * grey * np.array((.86, .94, 1.12), np.float32)
    im *= dim
    if c.p > .2: f = np.clip((c.fog() - 1.5) / 4, 0, 1)[:, None, None] ** 1.1; im[:] = im * (1 - f) + np.array(sky, np.float32) * f
MON = "January February March April May June July August September October November December".split()
def dayname(d): z = np.datetime64("2026-01-01") + int(d); m = int(str(z)[5:7]); return f"{int(str(z)[8:10])} {MON[m - 1]} 2026"

DT = np.load(f"{HERE}/data.npz"); DT = {k: DT[k].astype(np.float32) for k in DT.files}

# ── weather satellite frames, 25 W to 15 E and 44 to 64 N, laid on the same plane and carried smoothly from one to the next ──
def stamp(s): return float((np.datetime64(f"2026-{s[:2]}-{s[2:4]}T{s[4:6]}:{s[6:8]}") - np.datetime64("2026-01-01T00:00")).astype(int)) / 60      # hours
SEQ = {k: (v, np.array([stamp(q) for q in v])) for k, v in PT["seq"].items()}
@lru_cache(4)
def fr(n, i): return cv2.imread(f"{HERE}/sat/{n}/{SEQ[n][0][i]}.jpg")[..., ::-1].astype(np.float32)
@lru_cache(2)
def flow(n, i):
    g = [cv2.resize(cv2.cvtColor(fr(n, k).astype(np.uint8), cv2.COLOR_RGB2GRAY), (600, 300), interpolation=cv2.INTER_AREA) for k in (i, i + 1)]; q = cv2.createCLAHE(3, (6, 6)); F = cv2.calcOpticalFlowFarneback(q.apply(g[0]), q.apply(g[1]), None, .5, 4, 25, 4, 7, 1.5, 0); F = np.clip(cv2.GaussianBlur(F, (0, 0), 3), -14, 14); return cv2.resize(F, (2400, 1200), interpolation=cv2.INTER_LINEAR) * 4
GX, GY = np.meshgrid(np.arange(2400, dtype=np.float32), np.arange(1200, dtype=np.float32))
def sky_at(n, h):
    T_ = SEQ[n][1]; i = int(np.clip(np.searchsorted(T_, h, "right") - 1, 0, len(T_) - 2)); u = float(np.clip((h - T_[i]) / (T_[i + 1] - T_[i]), 0, 1))
    if u < .004: return fr(n, i)
    if u > .996: return fr(n, i + 1)
    F = flow(n, i); return cv2.remap(fr(n, i), GX - F[..., 0] * u, GY - F[..., 1] * u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * (1 - u) + cv2.remap(fr(n, i + 1), GX + F[..., 0] * (1 - u), GY + F[..., 1] * (1 - u), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * u
def LL(c, sx, sy, lo, la): return c.ground() @ np.array([[sx * KX, 0, (lo + 2 + sx / 2) * KX], [0, -sy * KY, (la - 53 - sy / 2) * KY], [0, 0, 1.0]])
def lay_ll(im, c, a, lo, la, sx, sy, lift=1.0, sat=1.0, sharp=.5):
    im[:] = cv2.warpPerspective(a, LL(c, sx, sy, lo, la), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(6, 8, 20)).astype(np.float32)
    im += np.clip(im - cv2.GaussianBlur(im, (0, 0), 2.2), -30, 30) * sharp
    if sat != 1: g = im.mean(2, keepdims=True); im[:] = g + (im - g) * sat
    if lift != 1: im *= lift
    np.clip(im, 0, 250, im); im *= 1 - SHADE
def meteo(im, c, n, h, lift=1.12, sat=1.15): lay_ll(im, c, sky_at(n, h), -25, 64, 40 / 2400, 20 / 1200, lift, sat)
def geo(c, lo, la, z=0.): return c(X_(lo), Y_(la), z)[0]
def hours(n, t, a, b, pad=0.): T_ = SEQ[n][1]; return float(T_[0] + (T_[-1] - T_[0]) * np.clip((t - a) / (b - a), 0, 1))
def clock(h, off=0): z = np.datetime64("2026-01-01T00:00") + np.timedelta64(int(round((h + off) * 60)), "m"); s = str(z); m = int(s[5:7]); return f"{int(s[8:10])} {MON[m - 1]}", s[11:16]
def when(im, h, off, zone, a): d, q = clock(h, off); text(im, (W - 66, 48), d, "serif", 60, IVORY, a, "r", shadow=.95); text(im, (W - 66, 122), f"{q[:4]}0 {zone}", "semi", 30, APRICOT, a, "r", shadow=.95)
def pin(im, c, lo, la, txt, sub, a, dx=46, dy=-60, colour=YELLOW, size=54):
    if a < .004: return
    p = geo(c, lo, la); q = (p[0] + dx, p[1] + dy); line(im, [p, q], IVORY, 2, a * .85, upto=min(1, a * 1.2)); dot(im, p, 8, colour, a, glow=9); an = "l" if dx > 0 else "r"; s = 12 if dx > 0 else -12; text(im, (q[0] + s, q[1] - size * .95), txt, "serif", size, colour, a, an, shadow=.95); text(im, (q[0] + s, q[1] + size * .22), sub, "semi", 28, IVORY, a, an, shadow=.95)
EUM = "Satellite: EUMETSAT, Meteosat Third Generation"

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
def under(im, c, d=236, dim=.8): britain(im, c, d, dim=dim, grey=.3, sky=(16, 20, 50)); im *= 1 - SHADE
RC = ramp([(0, (214, 246, 240), 1), (35, (120, 220, 232), 1), (75, (52, 160, 236), 1), (125, (54, 92, 232), 1), (180, (118, 70, 226), 1), (250, (226, 96, 220), 1)])
TC = ramp([(4, (70, 110, 255), 1), (12, (70, 200, 236), 1), (18, (120, 224, 170), 1), (23, (252, 222, 110), 1), (28, (255, 156, 62), 1), (33, (246, 72, 62), 1), (37, (206, 36, 110), 1)])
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
    Q = np.zeros_like(im); M = np.zeros((H, W), np.uint8); _, dd = c(np.arange(357) * 10., 0., 0.)
    for i in np.argsort(-dd):
        u = float(ease((grow - i) / 9))
        if u > .01: k = 1 if hi is None else .22 + .78 * float(ease((min(i - hi[0], hi[1] - i) + 1.5) / 2)); box(Q, M, c, i * 10., 0., 7.6, 26., AN[i] * 27 * u, AC[i] * k)
    paste(im, Q, M, a)
    for m in range(12):
        d = day(f"2026-{m + 1:02d}-01"); p, q = c(d * 10., -34., 0.); s = float(np.clip(30 * 700 / q, 15, 44))
        if -200 < p[0] < W + 100: text(im, (p[0], p[1]), MON[m], "semi", int(s), IVORY, .85 * a * min(1, max(0, (grow - d) / 10)), "l", shadow=.9)

def s_open(im, t, f):
    a, o2, o3, z = SC["open"]["start"], b0("open2"), b0("open3"), SC["open"]["end"]; q30 = cue("open1", "then") - .3; w1, w2, w3 = cue("open2", "storm") - .5, cue("open2", "heatwave") - .5, cue("open2", "one") - .5
    ed = [a - 9, q30, w1, w2, w3, o3 - .4]; i = max(k for k, e in enumerate(ed) if e <= t); u = float(ease((t - ed[i]) / .8)) if i else 1.0
    def shot(i, im):
        s = max(ed[i], a); v = t - s
        if i == 0: c = path([(a - 1, -60, -40, 1.02, 0, 10), (q30 + 1, 60, -10, .86, 5, 26)])(t); meteo(im, c, "feb", stamp("02050840") + v * .95)
        elif i == 1: c = path([(s, 120, -170, .62, -6, 20), (s + 6, 90, -120, .52, 4, 36)])(t); meteo(im, c, "aug", stamp("08130800") + v * 1.1, 1.15, 1.3)
        elif i == 2: c = path([(s, -260, -240, .8, -8, 18), (s + 5, -200, -260, .6, 6, 26)])(t); meteo(im, c, "goretti", stamp("01081500") + v * 1.7, 1.2, 1.2)
        elif i == 3: c = path([(s, 60, -40, .8, 14, 50), (s + 4, 60, -60, .72, 22, 54)])(t); under(im, c); h = tmax(20 + 5 * float(ease(v / 2))); columns(im, c, tall(h), tcol(h))
        elif i == 4: c = path([(s, -100, -60, 1.1, 0, 12), (s + 6, -100, -100, .95, 0, 22)])(t); meteo(im, c, "eclipse", stamp("08121700") + v * .24, 1.25, 1.1)
        else: c = path([(s, 1000, 130, .8, 10, 64), (z + 1, 2300, 170, .95, -6, 64)])(t); night(im, t); year(im, c, 357 * float(np.clip((v + 1.2) / 4.5, 0, 1)))
    shot(i, im)
    if u < 1: o = np.zeros_like(im); shot(i - 1, o); im[:] = zoom(o, 1 + .1 * u) * (1 - u) + im * u
    k = fade(t, a + .1, q30 - .1, .5) if t > .5 else 1.0; big(im, t, (58, 60), "40 days", 250, IVORY, k); text(im, (74, 340), "of rain in a row, in the wettest places", "serif", 84, TEAL, k, shadow=.95)
    k = fade(t, q30 + .4, w1 - .2, .5); big(im, t, (58, 60), "40 days", 250, IVORY, k); text(im, (74, 340), "above 30°C", "serif", 84, YELLOW, k, shadow=.95)
    k = fade(t, w1 + .2, w2 - .1, .4); big(im, t, (58, 60), "99 mph", 230, IVORY, k); k = fade(t, w2 + .3, w3 - .1, .4); big(im, t, (58, 60), "35.1°C", 230, YELLOW, k); text(im, (74, 320), "in May", "serif", 84, IVORY, k, shadow=.95)
    k = fade(t, w3 + .4, o3 - .5, .4); big(im, t, (58, 60), "12 August", 170, IVORY, k)
    k = fade(t, o3 + .2); big(im, t, (W / 2, 74), "Britain, 2026", 190, IVORY, k, "m"); text(im, (W / 2, 300), "the warmest year we've measured, almost certainly", "serif", 58, APRICOT, fade(t, cue("open3", "warmest") - .3), "m", shadow=.95)
    frame_text(im, EUM if i in (0, 1, 2, 4) else "Highs: NOAA CPC. Map: NASA GIBS" if i == 3 else "Each day against normal: ERA5 via Open-Meteo, 16 places, our calculation")
@lru_cache(2)
def snowpic(k): return cv2.imread(f"{HERE}/sat/snow{k}.jpg")[..., ::-1].astype(np.float32)
FL = np.random.default_rng(8).uniform(0, 1, (520, 5))
def s_snow(im, t, f):
    a, b, z = SC["snow"]["start"], b0("snow2"), SC["snow"]["end"]; n = cue("snow1", "norfolk") - 1.2; c = path([(a - 1, -110, 340, .5, -6, 18), (a + 5, -120, 300, .42, -2, 26), (n + 1.6, 100, -20, .3, 6, 24), (z + 1, 130, -50, .25, 14, 30)])(t); lay_ll(im, c, snowpic(4), -11, 60.5, 15 / 2700, 11.2 / 2016, .86, 1.15, .25)
    x = (FL[:, 0] * 2100 + 60 * np.sin(t * .7 + FL[:, 1] * 9) + (t - a) * 26 * (1 + FL[:, 2])) % 2060 - 70; y = (FL[:, 1] * 1200 + (t - a) * (70 + 150 * FL[:, 2])) % 1180 - 50; L = np.zeros((H, W), np.float32); k = fade(t, a, n + 2, 1.5)
    for q in range(520): cv2.circle(L, (int(x[q] * 16), int(y[q] * 16)), int((1.2 + 3.4 * FL[q, 2] ** 2) * 16), float(.35 + .6 * FL[q, 3]), -1, cv2.LINE_AA, 4)
    screen(im, IVORY, np.clip(cv2.GaussianBlur(L, (0, 0), 1.1), 0, 1) * .8 * k); title(im, t, a, "The first week of January", "Snow", n + .4, 130); text(im, (W - 66, 56), "4 January 2026", "serif", 54, IVORY, fade(t, a + .8), "r", shadow=.95)
    pin(im, c, .55, 52.65, "-12.5°C".replace("-", "−"), "Marham, Norfolk, 6 January", fade(t, cue("snow1", "minus") - .4), -130, -210, (170, 226, 255), 120); frame_text(im, "Satellite: NASA MODIS Terra. Temperature: Met Office")
def s_goretti(im, t, f):
    a, b, z = SC["goretti"]["start"], b0("gor2"), SC["goretti"]["end"]; h = np.interp(t, [a - 1, b - 1, z + 1], [stamp("01080900"), stamp("01081900"), stamp("01090130")]); c = path([(a - 1, -330, -240, 1.25, -8, 8), (b - 2, -270, -300, .8, 2, 22), (b + 3, -260, -330, .5, 8, 34), (z + 1, -180, -330, .55, 16, 40)])(t); meteo(im, c, "goretti", h, 1.2, 1.2)
    title(im, t, a, "Thursday, 8 January", "Storm Goretti", size=112); when(im, h, 0, "GMT", fade(t, a + .7)); k = cue("gor2", "ninety|99") - .4; m = cue("gor2", "michael") - .5; pin(im, c, -6.3, 49.92, "99 mph", "St Mary's, Isles of Scilly", fade(t, k), -120, 150, YELLOW, 100); pin(im, c, -5.48, 50.12, "4 in 5 trees down", "St Michael's Mount, by the head gardener's count", fade(t, m), 150, -170, (190, 240, 190), 66); frame_text(im, EUM + ". Gust: Met Office")
JT = [q for q in PT["norm"] if q[0] < -11.5]
def ribbons(im, c, P_, t, col, a, w=2, span=9, speed=.55, lo=0., hi=1e9, z=0.):
    """bright dashes running along curves of points (lon, lat, strength)"""
    n = P_.shape[1]; q, dd = c(X_(P_[..., 0]), Y_(P_[..., 1]), z); s = P_[..., 2]; L = np.zeros_like(im); C_ = col(s.ravel().astype(np.float32))[0].reshape(*s.shape, 3)
    for i in range(len(P_)):
        if s[i].mean() < lo: continue
        ph = ((i * .6180339) + t * speed * (.5 + s[i].mean() / 60)) % 1 * (n + span) - span; k0 = max(0, int(ph)); k1 = min(n - 1, int(ph + span)); life = np.sin(np.pi * np.clip((ph + span) / (n + span), 0, 1))
        for k in range(k0, k1): g = float(np.clip((k - ph) / span, 0, 1)) * life; cv2.line(L, tuple(np.round(q[i, k] * 8).astype(int).tolist()), tuple(np.round(q[i, k + 1] * 8).astype(int).tolist()), tuple(float(v * g) for v in C_[i, k]), w, cv2.LINE_AA, 3)
    im += L * a; im += cv2.GaussianBlur(L, (0, 0), 7) * a * .7; np.clip(im, 0, 255, im)
JC = ramp([(14, (40, 90, 200), 1), (28, (60, 190, 250), 1), (38, (150, 246, 226), 1), (48, (255, 226, 130), 1)])
@lru_cache(1)
def bm(): a = cv2.imread(f"{HERE}/sat/bm.jpg")[..., ::-1].astype(np.float32); g = a.mean(2, keepdims=True); return (g + (a - g) * .7) * np.array((.8, .86, 1.05), np.float32) + 6
def s_rain(im, t, f):
    a, b, z = SC["rain"]["start"], b0("rain2"), SC["rain"]["end"]; q5 = cue("rain2", "one", 1) - .6
    if t < b + .8:
        c = path([(a - 1, -190, 90, .98, -18, 50), (b - 6, -240, 10, .84, 0, 55), (b + 1, -230, -90, .7, 12, 57)])(t); under(im, c); e = b1("rain1") - 1.5; g = np.clip((t - a - .4) / (e - a - .4), 0, 1) * 38.99; i = min(int(g), 37); r = DT["rain"]; h = (r[i] + (r[i + 1] - r[i]) * (g - i)) if g >= 1 else r[0] * g; columns(im, c, h * 1.05, RC(h)[0]); title(im, t, a, "Rain so far this year", "1 January to 8 February", b, 92); big(im, t, (62, 210), f"Day {min(39, int(g + 1)) + (1 if g > 38.2 else 0)}", 200, YELLOW, fade(t, a + .7, b - .1)); text(im, (72, 440), "Taller and purpler: more rain", "semi", 32, IVORY, fade(t, a + 1, b - .1), shadow=.95)
        for lo, la, nm, dx, dy in ((-3.9, 50.77, "North Wyke, Devon", 60, 150), (-4.67, 50.5, "Cardinham, Cornwall", -140, 90), (-1.94, 52.29, "Astwood Bank, Worcestershire", 90, 190)): pin(im, c, lo, la, "40 days", nm, fade(t, cue("rain1", "devon" if "Dev" in nm else "cornwall" if "Corn" in nm else "worcestershire") - .2, b - .1), dx, dy, YELLOW, 60)
    if t > b - .5:
        o = np.zeros_like(im); c = path([(b - 1, -900, -100, 2.35, 0, 22), (q5, -700, -140, 2.0, 4, 30), (q5 + 2.4, -240, 40, 1.12, 2, 14), (z + 1, -270, 90, .88, 5, 26)])(t); h = np.interp(t, [q5 - 1, z + 1], [stamp("02050900"), stamp("02051900")]); j = float(ease((t - q5 + .2) / 1.6))
        if j < 1:
            lay_ll(o, c, bm(), -75, 74, 105 / 3150, 50 / 1500, .8, .9, 0)
            if "jet" in DT:
                ribbons(o, c, DT["jet"], t, JC, 1.0, 4, 13, .2, 20, z=9 * 8)
                if JT: line(o, geo(c, np.array(JT)[:, 0], np.array(JT)[:, 1]), IVORY, 3, .85 * fade(t, cue("rain2", "south") - 1.2), 0); p = geo(c, -21, np.interp(-21, *np.array(JT).T)); text(o, (p[0] - 30, p[1] - 80), "where it usually runs in January", "semi", 30, IVORY, fade(t, cue("rain2", "south") - .8), "m", shadow=.95)
            title(o, t, b, "10 kilometres up", "The jet stream", q5, 110)
        if j > 0: s_ = np.zeros_like(im); meteo(s_, c, "feb", h, .95, 1.2); o[:] = o * (1 - j) + s_ * j
        pin(o, c, -5.94, 54.2, "140 mm", "Trassey Slievenaman, County Down, 5 February", fade(t, cue("rain2", "hundred|140") - .3), -150, -150, YELLOW, 120); text(o, (62, 60), "A year's worth of London rain: about 615 mm", "semi", 34, IVORY, 0); u = float(ease((t - b + .5) / 1.3)); im[:] = im * (1 - u) + o * u if t < b + .8 else o
    frame_text(im, "Rain: NOAA CPC gauges, Met Office. Map: NASA GIBS" if t < b else "Average wind at 10 km, 1 January to 8 February: NOAA GFS. Usual track: NCEP. Rain: Met Office. " + ("Satellite: EUMETSAT" if t > q5 else ""))
def s_may(im, t, f):
    a, b, z = SC["may"]["start"], b0("may2"), SC["may"]["end"]; hot = cue("may2", "thirty|35") - .4; d = np.interp(t, [a, b - .8, hot + .6, z], [4, 6, 25, 25]); c = path([(a - 1, -110, 330, .86, -14, 52), (b - 1, -130, 230, .86, -4, 54), (hot + 1, -60, 10, .72, 10, 56), (z + 1, -20, -30, .62, 20, 58)])(t); under(im, c, 200); v = tmax(d); g = ease((t - a + .4) / 1.6); columns(im, c, tall(v) * g, tcol(v)); dd = int(round(d + 1)); title(im, t, a, "Afternoon temperatures, day by day", "", size=60); big(im, t, (62, 84), f"{dd} May", 150, IVORY, fade(t, a + .5))
    pin(im, c, -4.4, 58.29, "−6.1°C", "Altnaharra, overnight", fade(t, cue("may1", "minus") - .4, b - .1), 170, -190, (170, 226, 255), 100); pin(im, c, -.29, 51.48, "35.1°C", "Kew Gardens, 26 May", fade(t, hot), 150, -330, YELLOW, 130); k = fade(t, cue("may2", "record") - .3); text(im, (70, 880), "The old May record: 32.8°C, in 1922", "semi", 38, IVORY, k, shadow=.95); frame_text(im, "Afternoon highs: NOAA CPC. Records: Met Office. Map: NASA GIBS")
def s_june(im, t, f):
    a, b, z = SC["june"]["start"], b0("june2"), SC["june"]["end"]; h = np.interp(t, [a - 1, b, z + 1], [stamp("06260500"), stamp("06261100"), stamp("06261430")]); c = path([(a - 1, 60, -20, .78, 0, 14), (b - 2, 60, -60, .68, 6, 26), (b + 4, -130, -190, 1.24, 0, 10), (z + 1, -100, -190, 1.12, 0, 14)])(t); meteo(im, c, "june", h, 1.12, 1.3)
    k = fade(t, a + .5, b - .3); text(im, (66, 52), "Norfolk", "semi", 27, APRICOT, k, shadow=.95); big(im, t, (60, 80), "−12.5°C", 150, (170, 226, 255), fade(t, cue("june1", "minus") - .3, b - .3)); text(im, (72, 254), "6 January", "semi", 34, IVORY, fade(t, cue("june1", "minus"), b - .3), shadow=.95); q = cue("june1", "thirty|38") - .4; big(im, t, (60, 330), "38.0°C", 230, YELLOW, fade(t, q, b - .3)); text(im, (72, 590), "26 June, a new June record for the UK", "semi", 38, IVORY, fade(t, q + .3, b - .3), shadow=.95); p = geo(c, 1.43, 52.62); dot(im, p, 11, YELLOW, fade(t, a + 1, b - .3), glow=14); text(im, (p[0] + 26, p[1] - 20), "Lingwood", "semi", 32, IVORY, fade(t, a + 1, b - .3), shadow=.95); when(im, h, 1, "BST", fade(t, a + .7))
    k = fade(t, cue("june2", "high") - .5)
    if k > 0:
        for v, l in PT.get("iso", []): line(im, geo(c, np.array(l)[:, 0], np.array(l)[:, 1]), IVORY, 2, k * .5)
        if "high" in PT:
            p = geo(c, 8.5, 48.2); text(im, (p[0], p[1] - 70), "HIGH", "serif", 96, IVORY, k, "m", shadow=.95); sk = fade(t, cue("june2", "sinks") - .5)
            for n in range(14): th = n * 2.4; r = 120 + 330 * ((n * .618) % 1); u = ((t * .32 + n * .37) % 1); X, Y = p[0] + r * np.cos(th) * 1.5, p[1] + r * np.sin(th) * .6 - 40 + u * 90; aa = sk * np.sin(np.pi * u) * .85; line(im, [(X, Y - 46), (X, Y)], (255, 206, 130), 4, aa, 5); line(im, [(X - 13, Y - 14), (X, Y), (X + 13, Y - 14)], (255, 206, 130), 4, aa)
        title(im, t, b, "Lines of equal pressure, 25 and 26 June", "Under a high, clouds melt away", size=84)
    frame_text(im, EUM + ". Temperature: Met Office" + (". Pressure: ERA5 via Open-Meteo" if k > .3 else ""))
def s_july(im, t, f):
    a, b, z = SC["july"]["start"], b0("july2"), SC["july"]["end"]; u = float(ease((t - b + .6) / 1.2))
    if u < 1:
        e, n = PT["meta"]["do07"][0] + 13000, PT["meta"]["do07"][1] - 9200; c = path([(a - 1, e - 2500, n + 500, 13, -14, 44), (b - 5, e, n - 400, 8.5, 0, 48), (b + 1, e + 700, n - 500, 6.8, 8, 52)])(t); photo(im, c, "do07"); g = float(np.clip((t - cue("july1", "sun") + .3) / max(cue("july1", "hours") + .6 - cue("july1", "sun"), 1), 0, 1)); L = np.zeros((H, W), np.float32); N_ = 31 * g
        for i in range(31):
            q = float(np.clip(N_ - i, 0, 1))
            if q <= 0: break
            th = np.linspace(np.pi, np.pi * (1 - q), 60); R = 1; x = 960 + 1010 * np.cos(th); y = 1010 - (520 + 13.5 * i) * np.sin(th); cv2.polylines(L, [P(np.stack([x, y], 1))], False, .95 if q < 1 else .62, 7 if q < 1 else 4, cv2.LINE_AA, 4)
            if q < 1: cv2.circle(L, (int(x[-1] * 16), int(y[-1] * 16)), 30 * 16, 1.0, -1, cv2.LINE_AA, 4)
        screen(im, (255, 214, 110), np.clip(L * .8 + cv2.GaussianBlur(L, (0, 0), 16) * .9, 0, 1)); title(im, t, a, "Weymouth and Portland, Dorset, from space", "July", b - .4, 120); k = fade(t, cue("july1", "four|409") - 1.2, b - .4); big(im, t, (960, 470), f"{409.2 * g:.0f} hours", 200, IVORY, k, "m"); text(im, (960, 700), "of sunshine, one arc for each day in July", "semi", 38, IVORY, k, "m", shadow=.95)
    if u > 0:
        o = np.zeros_like(im); c = path([(b - 1, 60, -70, .82, -4, 12), (b + 4, 90, -80, .72, 0, 20), (z + 1, 110, -90, .6, 6, 34)])(t); d = 174 + (234 - 174) * glide(t, cue("july2", "same") - .8, z - 2.2); britain(o, c, d); o *= 1 - SHADE; title(o, t, b, "Britain with the clouds taken out", "Midsummer to late August", size=88); text(o, (W - 70, 60), dayname(d), "serif", 66, IVORY, fade(t, b + .6), "r", shadow=.95); im[:] = im * (1 - u) + o * u
    frame_text(im, "Contains modified Copernicus Sentinel data 2026. Sunshine: Met Office" if t < b else "NASA GIBS: MODIS and VIIRS. Each picture joins the clearest views from about three weeks")
def s_eclipse(im, t, f):
    a, b, z = SC["eclipse"]["start"], b0("ecl2"), SC["eclipse"]["end"]; m = cue("ecl2", "ninety|95") - .3; bk = cue("ecl2", "light"); h = np.interp(t, [a - 1, b, m, m + 2, bk + 1, z + 1], [stamp("08121655"), stamp("08121742"), stamp("08121806"), stamp("08121812"), stamp("08121840"), stamp("08121915")]); c = path([(a - 1, -200, -60, 1.3, 0, 4), (b, -200, -80, 1.14, -2, 12), (z + 1, -250, -130, .9, 3, 24)])(t); meteo(im, c, "eclipse", h, 1.35, 1.05)
    title(im, t, a, "Wednesday, 12 August", "The shadow of the moon", size=104); when(im, h, 1, "BST", fade(t, a + .7)); pin(im, c, -5.1, 50.25, "About 95%", "of the sun covered, in Cornwall", fade(t, m, bk + .5), -170, 120, YELLOW, 92); text(im, (66, 200), "The deepest eclipse here since 1999", "semi", 38, IVORY, fade(t, cue("ecl2", "since") - 1), shadow=.95); frame_text(im, EUM + ", real view, brightened")
def suns(im, x0, y0, n, r, dx, per, up, colour, a):
    L = np.zeros((H, W), np.float32)
    for i in range(n):
        q = float(ease(up - i)); 
        if q > 0: cv2.circle(L, (int((x0 + (i % per) * dx) * 16), int((y0 + (i // per) * dx) * 16)), int(r * (.4 + .6 * q) * 16), q, -1, cv2.LINE_AA, 4)
    im *= 1 - (L * a * .9)[..., None]; im += np.array(colour, np.float32) * (L * a)[..., None]; screen(im, colour, np.clip(cv2.GaussianBlur(L, (0, 0), 18) * .8, 0, 1) * a)
def s_hot(im, t, f):
    a, b, d, z = SC["hot"]["start"], b0("hot2"), b0("hot3"), SC["hot"]["end"]; h = np.interp(t, [a - 1, b], [stamp("08130700"), stamp("08131600")]); c = path([(a - 1, 60, -120, .8, -6, 10), (b, 0, -140, .46, 4, 30), (d, 30, -100, .46, 10, 36), (z + 1, 60, -60, .7, 14, 40)])(t); k2 = float(ease((t - b + .8) / 1.4)); k3 = float(ease((t - d + .8) / 1.6))
    if k3 < 1: meteo(im, c, "aug", h, 1.15 * (1 - .72 * k2), 1.3)
    title(im, t, a, "Thursday, 13 August", "The hottest day", b - .6, 112); when(im, h, 1, "BST", fade(t, a + .7, b - .8)); pin(im, c, -2.3, 51.9, "38.2°C", "Hartpury, Gloucestershire", fade(t, cue("hot1", "thirty|38") - .4, b - .6), 160, -170, YELLOW, 150)
    e = d - .7; q = cue("hot2", "twenty|22") - 1.2; r = cue("hot2", "one", 0) - .3; r = cue("hot2", "forty|40") - 1.4; k = fade(t, q - .8, e); big(im, t, (90, 76), "Days above 30°C, somewhere in the UK", 74, IVORY, k)
    if k > 0: text(im, (96, 250), "1976", "serif", 90, IVORY, k, shadow=.95); suns(im, 410, 270, 22, 30, 72, 14, (t - q) * 14, (255, 200, 120), k); big(im, t, (1790, 210), "22", 130, IVORY, fade(t, q + 1.2, e), "r"); kk = fade(t, r - .5, e); text(im, (96, 560), "2026", "serif", 90, YELLOW, kk, shadow=.95); suns(im, 410, 510, 40, 30, 72, 14, (t - r) * 18, (255, 116, 70), kk); big(im, t, (1790, 480), "40", 260, YELLOW, fade(t, r + 1.2, e), "r"); text(im, (96, 830), "The hottest summer on record: 16.5°C. The one before it: 16.1°C, in 2025", "semi", 42, IVORY, fade(t, cue("hot2", "hottest") - .3, e), shadow=.95)
    if k3 > 0:
        o = np.zeros_like(im); c = path([(d - 2, 40, 40, .95, 0, 14), (z + 1, 40, 60, .8, 0, 26)])(t); lay_ll(o, c, sky_at("dec", stamp("11302200") + (t - d) * .12), -25, 64, 40 / 2400, 20 / 1200, .9, .9); big(o, t, (62, 84), "5,258 lives", 190, IVORY, fade(t, cue("hot3", "five|5") - .3)); text(o, (72, 306), "linked to the heat in England, May to September", "semi", 38, IVORY, fade(t, cue("hot3", "five|5")), shadow=.95); im[:] = im * (1 - k3) + o * k3
    frame_text(im, "Provisional estimate, 4,410 to 6,105: UK Health Security Agency. Night picture: EUMETSAT" if t > d else EUM + ". Temperatures and day counts: Met Office")
def s_autumn(im, t, f):
    a, b, z = SC["autumn"]["start"], b0("aut2"), SC["autumn"]["end"]; u = float(ease((t - b + .7) / 1.3))
    if u < 1: h = np.interp(t, [a - 1, b + 1], [stamp("10221900"), stamp("10230700")]); c = path([(a - 1, -420, -80, 1.45, 0, 8), (b + 1, -140, -230, .82, 8, 28)])(t); meteo(im, c, "oct", h, 1.25, 1.15); title(im, t, a, "Friday, 23 October", "Storm Austen", b - .4, 112); when(im, h, 1, "BST", fade(t, a + .7, b - .5))
    if u > 0: o = np.zeros_like(im); c = path([(b - 1, 100, -40, .72, 8, 30), (z + 1, 60, -20, .62, -4, 14)])(t); d = 240 + (328 - 240) * glide(t, b + .1, z - .6); britain(o, c, d); o *= 1 - SHADE; title(o, t, b, "Britain with the clouds taken out", "The green comes back", size=100); text(o, (W - 70, 60), dayname(d), "serif", 66, IVORY, fade(t, b + .3), "r", shadow=.95); im[:] = im * (1 - u) + o * u
    frame_text(im, EUM if t < b else "NASA GIBS: MODIS and VIIRS, clearest views")
def s_dec(im, t, f):
    a, z = SC["dec"]["start"], SC["dec"]["end"]; h = np.interp(t, [a - 1, z + 1], [stamp("11301800"), stamp("12010830")]); c = path([(a - 1, -80, 90, 1.0, 6, 12), (z + 1, -120, 420, .8, -4, 20)])(t); meteo(im, c, "dec", h, 1.3, 1.2); title(im, t, a, "Tuesday, 1 December", "A July night, in winter", size=104); when(im, h, 0, "GMT", fade(t, a + .7)); pin(im, c, -3.56, 57.65, "12.7°C", "the lowest it got, at Kinloss", fade(t, cue("dec1", "twelve|12") - .4), 190, -130, YELLOW, 130); frame_text(im, EUM + ". Temperature: Met Office")
def s_year(im, t, f):
    a, b, z = SC["year"]["start"], b0("year2"), SC["year"]["end"]; q = [cue("year2", "snow") - .3, cue("year2", "may") - .5, cue("year2", "here") - .2, cue("year2", "count|account") - .4]; night(im, t); c = path([(a - 1, 330, 60, .72, 14, 64), (a + 3, 700, 60, .72, 10, 64), (b - 1.5, 3300, 80, .8, -8, 64), (q[0] + .2, 420, 40, .7, 8, 64), (q[1] - .3, 700, 40, .7, 6, 64), (q[1] + .6, 1480, 60, .6, 4, 64), (q[2] + .8, 1880, 80, .62, -4, 64), (q[3] - 1.5, 1950, 80, .66, -8, 64), (q[3] + 2, 1780, 160, 1.95, 0, 58), (z + 1, 1780, 160, 1.85, 0, 56)])(t); g = np.interp(t, [a, a + 3, b - 1.5], [8, 74, 372]); k = float(ease((t - q[2]) / .8) * ease((q[3] - t) / .8 + .4)); e0 = day("2026-07-30"); year(im, c, g, 1.0, (e0 - 46 - 400 * (1 - k), e0 + 400 * (1 - k)) if k > .01 else None)
    title(im, t, a, "Every day of 2026, against normal", "The whole year", b - .3, 120); text(im, (70, 236), "Red: warmer than normal     Blue: colder", "semi", 36, IVORY, fade(t, a + 1, b - .3), shadow=.95); big(im, t, (62, 70), "The snow", 110, (170, 226, 255), fade(t, q[0], q[1] - .2, .5)); big(im, t, (62, 70), "That week in May", 110, YELLOW, fade(t, q[1], q[2] - .2, .5)); k = fade(t, q[2], q[3] - .2, .5); big(im, t, (58, 56), "47 days", 190, YELLOW, k); text(im, (72, 280), "in a row, all warmer than normal", "semi", 40, IVORY, k, shadow=.95); k = fade(t, cue("year2", "seven") - .5); big(im, t, (W / 2, 60), "7 days in every 10", 170, YELLOW, k, "m"); text(im, (W / 2, 262), "were warmer than normal", "semi", 42, IVORY, k, "m", shadow=.95); frame_text(im, "To 23 December. Average of 16 places against 1991 to 2020: ERA5 via Open-Meteo, our calculation")
YR = np.array(PT["years"]); YC = ramp([(6.8, (70, 90, 226), 1), (7.8, (80, 176, 246), 1), (8.6, (150, 222, 220), 1), (9.1, (252, 218, 130), 1), (9.6, (255, 138, 70), 1), (10.3, (232, 44, 76), 1)]); YK = YC(YR[:, 1].astype(np.float32))[0]
def s_long(im, t, f):
    a, b, z = SC["long"]["start"], b0("long2"), SC["long"]["end"]; night(im, t); tn = cue("long1", "ten", 1) - .4; c = path([(a - 1, 300, 150, .95, 16, 63), (a + 5, 1100, 170, 1.0, 6, 63), (cue('long1', 'warmest') + 1, 2520, 190, .86, -12, 64), (tn + 1.5, 2420, 190, .84, -14, 63), (b + 2, 1440, 170, 1.62, 0, 56), (z + 1, 1440, 170, 1.54, 3, 54)])(t); g = np.interp(t, [a - .5, cue("long1", "warmest")], [2, 150]); Q = np.zeros_like(im); M = np.zeros((H, W), np.uint8); _, dd = c(np.arange(143) * 20., 0., 0.); top = set(np.argsort(-YR[:-1, 1])[:10].tolist()) | {142}; k = float(ease((t - tn) / .8) * ease((b - t) / .8 + .5))
    for i in np.argsort(-dd):
        u = float(ease((g - i) / 6))
        if u > .01: box(Q, M, c, i * 20., 0., 15., 40., (YR[i, 1] - 6.2) * 78 * u, YK[i] * (1 if i in top else 1 - .72 * k))
    im += cv2.GaussianBlur(cv2.warpAffine(Q, np.float32([[1, 0, 0], [0, 1, 0]]), (W, H)), (0, 0), 30) * .3; paste(im, Q, M)
    for i in range(0, 143):
        if YR[i, 0] % 20 == 0 or i == 142: p, q = c(i * 20. + 7, -44., 0.); text(im, (p[0], p[1]), str(int(YR[i, 0])), "semi", int(np.clip(30 * 1500 / q, 18, 44)), IVORY, .9 * min(1, max(0, (g - i) / 5)), "m", shadow=.9)
    title(im, t, a, "The average temperature of the UK, every year since 1884", "143 years", cue("long1", "ten") - .6, 120); k = fade(t, cue("long1", "ten") - .4, tn - .1); big(im, t, (62, 70), "10.24°C", 190, YELLOW, k); text(im, (72, 292), "expected for 2026. Last year: 10.10°C", "semi", 36, IVORY, k, shadow=.95); k = fade(t, tn, b - .2); big(im, t, (62, 70), "The ten warmest before it", 100, IVORY, k); text(im, (70, 200), "all since 2006", "serif", 66, YELLOW, k, shadow=.95); k = fade(t, cue("long2", "about|two") - .4); big(im, t, (W / 2, 56), "+2.2°C", 190, YELLOW, k, "m"); text(im, (W / 2, 280), "2026 against the average of 1884 to 1913", "semi", 38, IVORY, k, "m", shadow=.95); frame_text(im, "UK average temperature: Met Office. 2026 is provisional until January")
def s_close(im, t, f):
    a, b, z = SC["close"]["start"], b0("end2"), SC["close"]["end"]; q = cue("end1", "heat") + .6; w = cue("end1", "shadow") - .5; ed = [a - 9, cue("end1", "forty|40", 1) - .3, q, w, b - .4]; i = max(k for k, e in enumerate(ed) if e <= t); u = float(ease((t - ed[i]) / .9)) if i else 1.0
    def shot(i, im):
        s = max(ed[i], a - 1); v = t - s
        if i == 0: c = path([(s, -100, -60, .95, 0, 14), (s + 7, -60, -60, .85, 3, 22)])(t); meteo(im, c, "feb", stamp("02050700") + v * 1.2)
        elif i == 1: c = path([(s, 90, -160, .6, 0, 18), (s + 5, 80, -130, .55, 4, 26)])(t); meteo(im, c, "june", stamp("06261100") + v * .8, 1.15, 1.3)
        elif i == 2: c = path([(s, -240, -260, .8, 0, 18), (s + 4, -220, -260, .7, 4, 24)])(t); meteo(im, c, "goretti", stamp("01081930") + v * 1.0)
        elif i == 3: c = path([(s, -120, -80, 1.1, 0, 14), (s + 9, -120, -90, 1.0, 0, 20)])(t); meteo(im, c, "eclipse", stamp("08121728") + v * .09, 1.3, 1.1)
        else: c = path([(s, 40, 40, .95, -4, 10), (z + 1, 30, 60, 1.15, 2, 6)])(t); lay_ll(im, c, sky_at("dec", stamp("11302100") + v * .25), -25, 64, 40 / 2400, 20 / 1200, .85, 1.1)
    shot(i, im)
    if u < 1: o = np.zeros_like(im); shot(i - 1, o); im[:] = o * (1 - u) + im * u
    for j, (tx, co) in enumerate((("40 days of rain", TEAL), ("40 days of heat", YELLOW), ("A storm", IVORY), ("A shadow", IVORY))): big(im, t, (62, 60), tx, 150, co, fade(t, max(ed[j], a) + .4, ed[j + 1] - .1 if j < 3 else cue("end1", "one|county") - .3, .4))
    k = fade(t, cue("end1", "minus") - .4, b - .4); big(im, t, (62, 60), "−12.5 to 38°C", 150, YELLOW, k); text(im, (72, 244), "Norfolk", "semi", 40, IVORY, k, shadow=.95); k = fade(t, b + .1, cue("end2", "jet") - .8); big(im, t, (W / 2, 90), "Which day will you remember?", 110, IVORY, k, "m"); k = fade(t, cue("end2", "jet") - .5); big(im, t, (W / 2, 400), "Under the Jet", 200, IVORY, k, "m"); text(im, (W / 2, 640), "Happy New Year", "serif", 64, APRICOT, fade(t, cue("end2", "happy") - .2), "m", shadow=.95); frame_text(im, EUM)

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
