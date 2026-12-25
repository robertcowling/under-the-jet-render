"""Who got the white Christmas? python film.py --stills OUT t t | --part i n OUT | --sheet OUT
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

# ── one equal-area plane for Europe, km from 52 N 10 E ──────────────────────────────────────────────
DT = np.load(f"{HERE}/data.npz"); DT = {k: DT[k] for k in DT.files}; ICE, GOLD = (170, 226, 255), (255, 206, 110)
_a0, _o0 = np.radians(52), np.radians(10)
def P2(lo, la): lo, la = np.radians(np.asarray(lo, float)) - _o0, np.radians(np.asarray(la, float)); k = np.sqrt(2 / (1 + np.sin(_a0) * np.sin(la) + np.cos(_a0) * np.cos(la) * np.cos(lo))) * 6371.; return k * np.cos(la) * np.sin(lo), k * (np.cos(_a0) * np.sin(la) - np.sin(_a0) * np.cos(la) * np.cos(lo))
EU, WI = (-2900, 2350, 2.0), (-6400, 3000, 4.0)
def plane(c, a, g, interp=cv2.INTER_LINEAR, bv=0, bm_=cv2.BORDER_CONSTANT): x0, y1, r = g; return cv2.warpPerspective(a, c.ground() @ np.array([[r, 0, x0 + r / 2], [0, -r, y1 - r / 2], [0, 0, 1.0]]), (W, H), flags=interp, borderMode=bm_, borderValue=bv)
@lru_cache(None)
def img(n, g=1): a = cv2.imread(f"{HERE}/sat/{n}", 1 if g else 0); assert a is not None, n; return a[..., ::-1].copy() if g else a
@lru_cache(1)
def night_eu():
    a = img("eu.jpg").astype(np.float32); s = img("eush.jpg", 0).astype(np.float32)[..., None] / 128; g = a.mean(2, keepdims=True); sea = (a[..., 2:] > a[..., :1] * 1.25) & (a[..., 2:] > a[..., 1:2] * 1.05)
    land = (g + (a - g) * .75) * np.array((.60, .72, .80), np.float32) * (.45 + .62 * s) + np.array((4, 12, 26), np.float32); w = (g + (a - g) * .6) * np.array((.40, .66, .74), np.float32) + np.array((6, 18, 36), np.float32); k = cv2.GaussianBlur(sea.astype(np.float32), (0, 0), .8)[..., None]; return np.clip(land * (1 - k) + w * k, 0, 255).astype(np.uint8)
def step(x, a, b): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
BD = [q for q in (np.array(q, float) for q in PT["borders"]) if q[:, 0].max() < 3400 and q[:, 0].min() > -3600]
def borders(im, c, a):
    L = np.zeros((H, W), np.uint8)
    for q in BD:
        p, d = c(q[:, 0], q[:, 1])
        if (d > c.d * .1).all() and p[:, 0].max() > 0 and p[:, 0].min() < W and p[:, 1].max() > 0 and p[:, 1].min() < H: cv2.polylines(L, [np.round(np.clip(p, -9000, 9000) * 8).astype(np.int32)], True, 255, 1, cv2.LINE_AA, 3)
    screen(im, (150, 190, 230), L.astype(np.float32) / 255 * a)
def europe(im, c, m, g=EU, a=1.0, dim=1.0, bord=.26):
    """the night map with that day's snow lying on it"""
    im[:] = plane(c, night_eu(), EU, cv2.INTER_CUBIC, (8, 18, 44)).astype(np.float32) * dim; s = plane(c, img("eush.jpg", 0), EU).astype(np.float32) / 128
    if bord: borders(im, c, bord)
    q = plane(c, m, g).astype(np.float32) / 255; k = step(q, .34, .60) * a; col = np.array((206, 222, 246), np.float32) * np.clip(.10 + .84 * s, .30, 1.2)[..., None]; e = (k * (1 - k) * 4)[..., None]; im[:] = im * (1 - k[..., None] * .96) + col * (k[..., None] * .96) + e * np.array((20, 60, 110), np.float32) * .5
    im += cv2.resize(cv2.GaussianBlur(cv2.resize(k, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 9), (W, H))[..., None] * np.array((14, 26, 48), np.float32); f = np.clip((c.fog() - 1.5) / 3.5, 0, 1)[:, None, None] if c.p > .2 else 0; im[:] = im * (1 - f) + np.array((14, 22, 56), np.float32) * f; im *= 1 - SHADE; np.clip(im, 0, 255, im)
def snow(d):      # day of December 2026, blended
    d = float(np.clip(d, 14, 24)); i = min(int(d), 23); u = d - i; return cv2.addWeighted(img(f"sn{i}.jpg", 0), 1 - u, img(f"sn{i + 1}.jpg", 0), u, 0)
def camp(keys): return path([(t, *P2(lo, la), m, r, p) for t, lo, la, m, r, p in keys])
NAVY = (22, 46, 104)
def spot(im, c, lo, la, txt, sub, a, dx=46, dy=-60, colour=YELLOW, size=60):
    dk = colour == NAVY; ink, sh_ = (NAVY, 0) if dk else (IVORY, .95)
    if a < .01: return
    p = c(*P2(lo, la))[0]; q = (p[0] + dx, p[1] + dy); line(im, np.array([p, q]), ink, 2, .8 * a, 0); dot(im, p, 8, colour, a, glow=12); an = "r" if dx < 0 else "l"; o = -10 if dx < 0 else 10; text(im, (q[0] + o, q[1] - size - 8), txt, "serif", size, colour, a, an, shadow=sh_); text(im, (q[0] + o, q[1] + 2), sub, "semi", 28, ink, a, an, shadow=sh_)
def pct(im, v, lab, a, col=IVORY): big(im, 0, (58, 74), f"{v:.0f}%", 210, col, a); text(im, (72, 306), lab, "semi", 34, IVORY, a, shadow=.95)
# ── the satellite, from Bermuda to Moscow ───────────────────────────────────────────────────────────
WH = np.array([(np.datetime64(f"2026-12-{q[2:4]}T{q[4:6]}:{q[6:8]}") - np.datetime64("2026-12-21T00:00")).astype(int) / 60 for q in PT["w"]]); _gx, _gy = np.meshgrid(np.arange(2500, dtype=np.float32), np.arange(1700, dtype=np.float32))
@lru_cache(3)
def wf(i): return cv2.imread(f"{HERE}/sat/w/{PT['w'][i]}.jpg")[..., ::-1].astype(np.float32)
@lru_cache(2)
def wflow(i):
    a, b = [cv2.resize(wf(k), (1250, 850), interpolation=cv2.INTER_AREA).mean(2).astype(np.uint8) for k in (i, i + 1)]; d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); return [cv2.resize(cv2.GaussianBlur(d.calc(p, q, None), (0, 0), 5), (2500, 1700)) * 2 for p, q in ((a, b), (b, a))]
@lru_cache(1)
def wmask(): return cv2.GaussianBlur(cv2.erode(cv2.resize(cv2.imread(f"{HERE}/sat/wm.png", 0), (2500, 1700)), np.ones((41, 41), np.uint8)).astype(np.float32) / 255, (0, 0), 26)[..., None]
@lru_cache(1)
def wbase(): a = img("wi.jpg").astype(np.float32); return a * np.array((.45, .6, .85), np.float32) + 4
def wsat(h, lift=1.15):
    i = int(np.clip(np.searchsorted(WH, h, "right") - 1, 0, len(WH) - 2)); u = float(np.clip((h - WH[i]) / (WH[i + 1] - WH[i]), 0, 1)); f, b = wflow(i); r = lambda a, q, k: cv2.remap(a, _gx - q[..., 0] * k, _gy - q[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); a = r(wf(i), f, u) * (1 - u) + r(wf(i + 1), b, 1 - u) * u
    g = a.mean(2, keepdims=True); a = np.clip(g + (a - g) * 1.25, 0, 255) * lift; m = wmask(); return a * m + wbase() * (1 - m)
def sky(im, c, h, lift=1.15): im[:] = np.clip(plane(c, wsat(h, lift), WI, cv2.INTER_LINEAR, (8, 18, 44)), 0, 255); im *= 1 - SHADE
def when(im, h, a): z = np.datetime64("2026-12-21T00:00") + np.timedelta64(int(round(h * 60)), "m"); s = str(z); text(im, (W - 66, 48), f"{int(s[8:10])} December", "serif", 60, IVORY, a, "r", shadow=.95); text(im, (W - 66, 122), f"{s[11:13]}:00 GMT", "semi", 30, IVORY, a, "r", shadow=.95)
AIR = DT["air"]; LAST = np.array([np.where(np.isfinite(AIR[:, i, 0]))[0].max() for i in range(AIR.shape[1])]); XMAS = LAST >= 96
def air(im, c, h, a=1.0, tail=11, only=False):
    """every bright thread is air that ended up over the Tyrol; gold is what arrived on Christmas morning"""
    k = h; L = np.zeros_like(im)
    for i in range(AIR.shape[1]):
        g = XMAS[i]
        if only and not g: continue
        hi = min(k, LAST[i]); lo = max(0, k - tail - 1.5)
        if hi - lo < 1 and k > 1.5: continue
        q = np.linspace(max(lo, 0), max(hi, .4), 9); x, y = [np.interp(q, np.arange(LAST[i] + 1), AIR[:LAST[i] + 1, i, j]) for j in (0, 1)]; p, _ = c(x, y); p = np.round(np.clip(p, -4000, 6000) * 8).astype(int); col = np.array(GOLD if g else (90, 190, 235), float) * (1.0 if g else .5)
        for j in range(8): cv2.line(L, tuple(p[j].tolist()), tuple(p[j + 1].tolist()), (col * ((j + 1) / 8) ** 1.6).tolist(), 2, cv2.LINE_AA, 3)
        if g and k <= LAST[i]: cv2.circle(L, tuple(p[-1].tolist()), 26, (255, 240, 200), -1, cv2.LINE_AA, 3)
    im += L * a * .55; im += cv2.GaussianBlur(L, (0, 0), 8) * a * .35; np.clip(im, 0, 255, im)
# ── mountains in the round: real heights, seen by an eye standing in them ───────────────────────────
class Eye:
    def __init__(s, x, y, z, yaw, hor, F=1500., ex=1.): s.x, s.y, s.z, s.hor, s.F, s.ex = x, y, z, hor, F, ex; a = np.radians(yaw); s.f, s.r = (np.sin(a), np.cos(a)), (np.cos(a), -np.sin(a))
    def __call__(s, x, y, z): dx, dy = np.asarray(x, float) - s.x, np.asarray(y, float) - s.y; d = np.maximum(dx * s.f[0] + dy * s.f[1], .02); return np.stack([W / 2 + s.F * (dx * s.r[0] + dy * s.r[1]) / d, s.hor - s.F * (np.asarray(z, float) * s.ex - s.z) / d], -1), d
def eyes(keys, F=1500., ex=1.):
    """[(t, x, y, z km, yaw, horizon row)]"""
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1:], axis=0); return lambda t: Eye(*f(np.clip(t, k[0, 0], k[-1, 0])), F=F, ex=ex)
WOOD = .86; SS = 1.5; SW, SH = int(W * SS), int(H * SS)
def ground(e, dem, r, near, far, n=1000):
    """for every pixel: where on the ground it lands (grid column, row), how far, and how much of it is sky"""
    d = np.geomspace(near, far, n).astype(np.float32); u = ((np.arange(SW) + .5) / SS - W / 2) / e.F; X = (e.x + d[:, None] * (e.f[0] + u * e.r[0])) / r - .5; Y = dem.shape[0] - (e.y + d[:, None] * (e.f[1] + u * e.r[1])) / r - .5
    h = cv2.remap(dem, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); row = (e.hor - e.F * (h * e.ex / 1000 - e.z) / d[:, None]) * SS; run = -np.minimum.accumulate(row, 0); y = -(np.arange(SH) + .5); D = np.empty((SH, SW), np.float32)
    for j in range(SW): D[::-1, j] = np.interp(y[::-1], run[:, j], d)
    a = np.clip(-run[-1][None] - (np.arange(SH)[:, None] + .5) + .5, 0, 1); return ((e.x + D * (e.f[0] + u * e.r[0])) / r - .5).astype(np.float32), (dem.shape[0] - (e.y + D * (e.f[1] + u * e.r[1])) / r - .5).astype(np.float32), D, a.astype(np.float32)
def relief(dem, r, az, el, ex=1.0): gy, gx = np.gradient(dem.astype(np.float32) / 1000 * ex, r); a, b = np.radians(az), np.radians(el); return ((-gx * np.sin(a) * np.cos(b) + gy * np.cos(a) * np.cos(b) + np.sin(b)) / np.sqrt(gx ** 2 + gy ** 2 + 1)).astype(np.float32)
from scipy.ndimage import gaussian_filter as _gf
NOISE = sum(w * (lambda q: q / q.std())(_gf(np.random.default_rng(k).normal(0, 1, (1080, 1920)).astype(np.float32), g, mode="wrap")) for k, g, w in ((5, (34, 90), 1.), (6, (12, 34), .5)))
@lru_cache(None)
def kit():
    d = DT["kit"].astype(np.float32); t = img("kit.jpg").astype(np.float32); s = cv2.GaussianBlur(relief(d, .01, 235, 30, 1.7), (0, 0), 1.0); nz = cv2.GaussianBlur(np.random.default_rng(2).normal(0, 1, (750, 750)).astype(np.float32), (0, 0), 3); nz = cv2.resize(nz / nz.std(), (3000, 3000), interpolation=cv2.INTER_CUBIC); dark = np.clip(1 - cv2.GaussianBlur(t.mean(2), (0, 0), 1.2) / 105, 0, 1); return d, t, cv2.GaussianBlur(t, (0, 0), 3.0), s, nz, dark
TOWN, HAHN = (16.48, 16.51, .775), (14.12, 12.72, 1.667); LG = np.random.default_rng(12)
@lru_cache(None)
def lights():
    d = kit()[0]; o = []
    while len(o) < 420:
        x, y = TOWN[0] + LG.normal(0, .55), TOWN[1] + LG.normal(0, .8); h = d[int(np.clip(3000 - y * 100, 0, 2999)), int(x * 100)]
        if h < 860: o.append((x, y, h / 1000 + .006, LG.uniform(.35, 1), LG.uniform(0, 6)))
    return np.array(o)
def kitz(im, e, t, sun=0., line_=1000., lamp=1.0, snow_=1.0, far=26.):
    """Kitzbuehel. sun 0: a dim snowy dawn. sun 1: the clear morning after."""
    d, tx, tb, s, nz, dark = kit(); X, Y, D, sk = ground(e, d, .01, .25, far); g = lambda a: cv2.remap(a, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); w = np.clip((D - 12) / 14, 0, 1)[..., None]; col = g(tx) * (1 - w) + g(tb) * w; h = g(d) + g(nz) * 45; sh = g(s); k = step(h, line_ - 110, line_ + 130) * snow_; k = k * (1 - WOOD * step(g(dark), .30, .72))
    li = .34 + .86 * np.clip(sh, 0, 1) if sun < .01 else (.34 + .86 * np.clip(sh, 0, 1)) * (1 - sun) + (.34 + .95 * np.clip(sh, 0, 1)) * sun; A = np.array((.66, .74, .92), np.float32) * (1 - sun) + np.array((1.02, 1.0, .98), np.float32) * sun; sn = np.array((206, 222, 250), np.float32) * (1 - sun) + (np.array((178, 206, 250), np.float32) + np.clip(sh, 0, 1)[..., None] * np.array((78, 46, 0), np.float32)) * sun
    col = col * li[..., None] * A * (1 - k[..., None]) + sn * (li * (1.22 - .2 * sun))[..., None] * k[..., None]; fg = np.array((138, 134, 176), np.float32) * (1 - sun) + np.array((170, 200, 238), np.float32) * sun; q = (1 - np.exp(-(D / (15 + 22 * sun)) ** 2.0))[..., None]; col = col * (1 - q) + fg * q
    yy = np.clip((np.arange(SH) / SS / max(e.hor, 1)), 0, 1)[:, None, None].astype(np.float32); top = np.array((34, 46, 104), np.float32) * (1 - sun) + np.array((44, 98, 186), np.float32) * sun; low = np.array((190, 164, 184), np.float32) * (1 - sun) + np.array((196, 220, 246), np.float32) * sun; S = top * (1 - yy) + low * yy; nx = cv2.resize(cv2.warpAffine(NOISE, np.float32([[1, 0, -t * 9 % 1920], [0, 1, 0]]), (1920, 1080), borderMode=cv2.BORDER_WRAP), (SW, SH)); S = S + (nx * 9 * (1 - sun))[..., None]
    a = sk[..., None]; im[:] = cv2.resize(np.clip(col * (1 - a) + S * a, 0, 255), (W, H), interpolation=cv2.INTER_AREA)
    if lamp > .01:
        q = lights(); p, dd = e(q[:, 0], q[:, 1], q[:, 2]); L = np.zeros_like(im)
        for (x, y), z, b, ph in zip(p, dd, q[:, 3], q[:, 4]):
            if 0 < x < W and 0 < y < H and z > .3: cv2.circle(L, (int(x * 8), int(y * 8)), int(np.clip(13 / z, 1.7, 6) * 8), tuple(float(v * b * (.85 + .15 * np.sin(t * 1.7 + ph))) for v in (255, 190, 104)), -1, cv2.LINE_AA, 3)
        im += (L + cv2.GaussianBlur(L, (0, 0), 10) * 2.0) * lamp * (1 - sun); np.clip(im, 0, 255, im)
    im *= 1 - SHADE * .8
FK = np.random.default_rng(21).uniform(0, 1, (1500, 6))
def weather(im, e, t, a=1.0, line_=1.0, wind=.5, n=1500):
    """flakes above the melting level, drops below it, falling through the real scene"""
    B = 1.5; z = e.z - 1.0 + (FK[:n, 2] - t * (.055 + .025 * FK[:n, 3])) % 1 * 1.8; x = e.x + ((FK[:n, 0] * B * 2 + t * wind * .12 - e.x) % (B * 2) - B); y = e.y + ((FK[:n, 1] * B * 2 - e.y) % (B * 2) - B); p, d = e(x, y, z); L = np.zeros((H, W), np.float32); R_ = np.zeros((H, W), np.float32)
    for i in range(n):
        if d[i] < .15 or not (-40 < p[i, 0] < W + 40 and -60 < p[i, 1] < H + 60): continue
        ze = z[i] + .10 * (FK[i, 4] - .5); m = float(step(ze, line_ - .05, line_ + .08)); f = min(1, 1.6 / d[i] + .25); q = (int(p[i, 0] * 8), int(p[i, 1] * 8))
        if m > .05: cv2.circle(L, q, int(np.clip(2.2 / d[i] * (1 + FK[i, 5]), 1.1, 9) * 8), f * m, -1, cv2.LINE_AA, 3)
        if m < .95: l = np.clip(30 / d[i], 12, 80); cv2.line(R_, q, (q[0] - int(l * 1.0), q[1] - int(l * 8)), f * (1 - m) * .8, 2, cv2.LINE_AA, 3)
    screen(im, IVORY, np.clip(cv2.GaussianBlur(L, (0, 0), 1.0), 0, 1) * .85 * a); screen(im, (130, 190, 255), np.clip(cv2.GaussianBlur(R_, (0, 0), .7), 0, 1) * .85 * a)
def mark(im, e, p3, txt, sub, a, dx, dy, colour=YELLOW, size=110, up=0.):
    if a < .01: return
    p = e(*p3)[0]; q = (p[0] + dx, p[1] + dy); line(im, np.array([p, q]), IVORY, 2, .85 * a, 0); dot(im, p, 9, colour, a, glow=16); an = "r" if dx < 0 else "l"; text(im, (q[0], q[1] - size - 44), txt, "serif", size, colour, a, an, shadow=.95); text(im, (q[0], q[1] - 40), sub, "semi", 32, IVORY, a, an, shadow=.95)
AR = .09
@lru_cache(None)
def alps():
    d = DT["alps"].astype(np.float32) * 5; gy, gx = np.gradient(d / 1000, AR); sl = np.sqrt(gx ** 2 + gy ** 2); t = cv2.resize(img("al.jpg"), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32); nz = np.random.default_rng(4).normal(0, 1, (d.shape[0] // 3, d.shape[1] // 3)).astype(np.float32); nz = cv2.GaussianBlur(nz, (0, 0), 1.2); nz = cv2.resize(nz / nz.std(), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_CUBIC)
    wood = step(d + nz * 130, 550, 800) * (1 - step(d + nz * 130, 1450, 1800)) * step(sl + nz * .06, .16, .34); rock = step(sl + nz * .08, .62, .95) * step(d, 1500, 2000); return d, t, relief(d, AR, 318, 30, 1.5), cv2.GaussianBlur(cv2.resize(d, (1000, 889), interpolation=cv2.INTER_AREA), (0, 0), 10), wood.astype(np.float32), rock.astype(np.float32)
def AXY(lo, la): x, y = P2(lo, la); return float(x) + 20, float(y) + 640      # km from the south-west corner of the block
def high(x, y): d = DT["alps"]; return float(d[int(np.clip(d.shape[0] - y / AR, 0, d.shape[0] - 1)), int(np.clip(x / AR, 0, d.shape[1] - 1))]) * 5 / 1000
@lru_cache(3)
def rainmap(j): return cv2.GaussianBlur(cv2.resize(DT["rain"][j].astype(np.float32) * .6, (1440, 1280), interpolation=cv2.INTER_CUBIC), (0, 0), 3)
def peaks(im, e, t, rain=0., ra=0., line_=1200., far=260., snow_=1.):
    d, tx, s, _, wd, rk = alps(); X, Y, D, sk = ground(e, d, AR, 2., far, 1300); g = lambda a: cv2.remap(a, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); h, sh, w, ro = g(d), np.clip(g(s), 0, 1), g(wd), g(rk); k = step(h, line_ - 200, line_ + 150) * snow_; k = (k * (1 - .58 * w) * (1 - .55 * ro))[..., None]; li = (.34 + 1.02 * sh)[..., None]; col = g(tx) * np.array((.80, .92, 1.02), np.float32) * 1.15; col = col * (1 - w[..., None] * .75) + np.array((22, 44, 40), np.float32) * w[..., None] * .75; col = col * (1 - ro[..., None] * .8) + np.array((104, 108, 128), np.float32) * ro[..., None] * .8; col = col * li * (1 - k) + np.array((214, 226, 252), np.float32) * 1.08 * li * k
    if ra > 0:
        i = float(np.clip(rain, 0, 18)); j = min(int(i), 17); q = cv2.remap(rainmap(j) * (1 - i + j) + rainmap(j + 1) * (i - j), X * AR * 4, Y * AR * 4, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); c_ = RC(q)[0].reshape(*q.shape, 3); al = (step(q, 8, 50) * .62 * ra)[..., None]; col = col * (1 - al) + c_ * (.20 + .82 * sh[..., None]) * al
    fg = np.array((112, 110, 160), np.float32); q = (1 - np.exp(-(D / 120.) ** 2.0))[..., None]; col = col * (1 - q) + fg * q; yy = np.clip((np.arange(SH) / SS / max(e.hor, 1)), 0, 1)[:, None, None].astype(np.float32); S = np.array((22, 30, 82), np.float32) * (1 - yy) + np.array((186, 156, 184), np.float32) * yy; a = sk[..., None]; im[:] = cv2.resize(np.clip(col * (1 - a) + S * a, 0, 255), (W, H), interpolation=cv2.INTER_AREA); im *= 1 - SHADE
RC = ramp([(0, (30, 90, 160), 1), (20, (40, 150, 220), 1), (45, (80, 226, 232), 1), (70, (250, 226, 120), 1), (95, (255, 130, 90), 1), (130, (240, 60, 130), 1)]); TZ = ramp([(.4, (255, 186, 84), 1), (1.6, (255, 226, 170), 1), (2.6, (150, 220, 255), 1), (3.8, (110, 160, 255), 1)])
FS = np.random.default_rng(31).uniform(0, 1, (260, 4))
def climb(im, e, t, a):
    """the wind, drawn as threads that have to go over the real ground"""
    sm = alps()[3]; L = np.zeros_like(im); u = np.array((np.sin(np.radians(118)), np.cos(np.radians(118)))); v = np.array((-u[1], u[0]))
    for f in FS:
        o = np.array((150., 125.)) + v * (f[0] - .5) * 420 - u * 200; s0 = (f[1] + t * (.055 + .03 * f[2])) % 1 * 460 - 30; q = s0 - np.linspace(46, 0, 15); x, y = o[0] + u[0] * q, o[1] + u[1] * q; c_, r_ = np.clip(x / .36, 0, 999).astype(int), np.clip(889 - y / .36, 0, 888).astype(int); z = sm[r_, c_] / 1000 * 1.05 + .9 + f[3] * .8; p, d = e(x, y, z); co = TZ(z.astype(np.float32))[0]; life = np.sin(np.pi * np.clip((s0 + 30) / 460, 0, 1))
        if d.min() < 4: continue
        p = np.round(np.clip(p, -3000, 5000) * 8).astype(int)
        for j in range(14): cv2.line(L, tuple(p[j].tolist()), tuple(p[j + 1].tolist()), tuple(float(w) for w in co[j] * ((j + 1) / 14) ** 1.5 * life), int(np.clip(200 / d[j], 1, 4)), cv2.LINE_AA, 3)
    im += (L + cv2.GaussianBlur(L, (0, 0), 7) * .9) * a; np.clip(im, 0, 255, im)
IMS = "Snow: NOAA daily snow map, from satellites"; KS = "Real terrain, Copernicus Sentinel-2. Snow and lights drawn in from the station readings: GeoSphere Austria, 25 December, 09:00"; EUM = "Satellite: EUMETSAT, Meteosat Third Generation"
PO = [np.array(q, float) for q in PT["out"]["POL"]]
def outline(im, c, P_, a, col=YELLOW, w=3): [line(im, c(q[:, 0], q[:, 1])[0], col, w, a, 8) for q in P_]
def cross(im, u, A, B):
    if u >= 1: B(im); return
    if u <= 0: A(im); return
    o = np.zeros_like(im); A(o); B(im); im[:] = zoom(o, 1 + .08 * u) * (1 - u) + im * u

def s_open(im, t, f):
    a, o2, o3, z = 0., b0("open2"), b0("open3"), SC["open"]["end"]; up = cue("open1", "nine|900") - .7; e = eyes([(-1, 16.6, 23.2, 1.65, 184, 350), (up, 16.5, 21.0, 1.6, 188, 380), (o2 - .6, 16.9, 17.6, 2.65, 214, 330), (o3 + 1, 17.6, 16.4, 2.9, 226, 330)])(t)
    def A(o): kitz(o, e, t); weather(o, e, t, .9); mark(o, e, TOWN, "0 cm", "Kitzbühel, 772 m", fade(t, .5, up + .4), 150, -230, YELLOW, 170); mark(o, e, HAHN, "85 cm", "on the Hahnenkamm, 1,667 m", fade(t, up + .9), 190, -150, ICE, 170); k = fade(t, o2 - .1); mark(o, e, TOWN, "0 cm", "in the town", k, 160, 150, YELLOW, 90)
    def B(o):
        c = camp([(o3 - 1, 8, 52, 2.9, 0, 0), (o3 + 4, 14, 53, 2.35, -4, 22), (z + 1, 18, 53, 2.0, 2, 30)])(t); w = cue("open3", "then") - .2; d = np.interp(t, [w, z - 1.2], [14.6, 20.6]); europe(o, c, snow(d)); v = np.interp(d, range(14, 25), PT["eur"]); pct(o, v, "of Europe's land under snow", fade(t, o3 + .5)); text(o, (W - 66, 54), f"{int(d + .4)} December", "serif", 64, IVORY, fade(t, o3 + .5), "r", shadow=.95)
    cross(im, float(ease((t - o3 + .5) / 1.2)), A, B); text(im, (66, 52), "Christmas morning, 2026", "semi", 32, IVORY, fade(t, .4, up), shadow=.95); frame_text(im, KS if t < o3 else IMS)
def s_look(im, t, f):
    a, l2, z = SC["look"]["start"], b0("look2"), SC["look"]["end"]; fi = cue("look2", "finland") - .8; mo = cue("look2", "moscow") - .7; c = camp([(a - 1, -4, 53, 2.6, 0, 8), (cue("look1", "germany") - .8, -2, 54.4, 1.35, -4, 30), (cue("look1", "paris") - .8, 11, 51.3, 1.4, 0, 30), (l2 - .6, 2, 50.4, 1.25, 4, 32), (fi + .9, 21, 63.4, 1.35, 0, 22), (mo + 1.2, 29, 57.6, 1.35, 4, 26), (z + 1, 30, 57, 1.35, 5, 26)])(t); u = float(ease((t - a - .2) / 3.0)); europe(im, c, snow(24))
    if u < 1: s = np.zeros_like(im); sky(s, c, 105 - 3 * (1 - u), 1.35); im[:] = im * u + s * (1 - u)
    g = cue("look1", "germany") - .4; p = cue("look1", "paris") - .4; l = cue("look1", "london") - .4; spot(im, c, -4.6, 57.0, "A dusting", "Scottish Highlands", fade(t, cue("look1", "dusting") - .3, g), 150, -90, ICE, 70); spot(im, c, 10.5, 51.4, "Almost nothing", "Germany", fade(t, g, p), 120, -120, IVORY, 80); spot(im, c, 2.55, 49.0, "Drizzle, 10°C", "Paris", fade(t, p, l2 - .1), 160, 40, (150, 210, 255), 76); spot(im, c, -.45, 51.48, "12°C", "London, 9 am", fade(t, l, l2 - .1), -110, -150, YELLOW, 150)
    spot(im, c, 25.8, 66.56, "−3°C", "Rovaniemi, snow showers", fade(t, fi + .4, mo + .3), 130, 130, NAVY, 110); spot(im, c, 37.4, 55.97, "−2°C", "Moscow, snowing", fade(t, mo + .4, z), 90, 110, NAVY, 110); text(im, (W - 66, 54), "Christmas morning", "serif", 64, IVORY, fade(t, a + .7), "r", shadow=.95); frame_text(im, "Snow: NOAA, 24 December. Airport reports, 25 December, 09:00 GMT")
def s_theft(im, t, f):
    a, z = SC["theft"]["start"], SC["theft"]["end"]; n = cue("theft1", "four") - 1.2; g = cue("theft2", "gone") - .1; c = camp([(a - 1, 20, 53, 1.7, 6, 22), (cue("theft1", "poland") - .3, 19.4, 51.8, .72, 0, 30), (g + .8, 19.8, 51.9, .80, -5, 34), (z + 1, 22, 53, 1.5, -8, 30)])(t); d = np.interp(t, [n - .6, g + .3], [16, 20]); europe(im, c, snow(d), bord=.35); outline(im, c, PO, fade(t, cue("theft1", "poland") - .3) * .95); v = np.interp(d, range(14, 25), PT["pol"]); pct(im, v, "of Poland under snow", fade(t, cue("theft1", "poland") - .1), YELLOW if v < 50 else IVORY); text(im, (W - 66, 54), f"{int(d + .3)} December", "serif", 72, IVORY, fade(t, a + .6), "r", shadow=.95)
    if t > g + 1.6: spot(im, c, 24, 55.2, "100% to 5%", "Lithuania", fade(t, g + 1.8), 130, -90, YELLOW, 70)
    frame_text(im, IMS + ", our count")
WS = 0
def surge(k, h): i = float(np.clip(h / 3, 0, 30.99)); j = int(i); q = DT[k]; return (q[j].astype(np.float32) * (1 - i + j) + q[j + 1].astype(np.float32) * (i - j))
TT = ramp([(-12, (60, 90, 230), 1), (-6, (70, 170, 240), 1), (-1, (130, 220, 220), 1), (2, (252, 214, 120), 1), (5, (255, 140, 70), 1), (9, (238, 60, 80), 1)]); GX_, GY_ = np.arange(290) * 20. - 2890, 2340 - np.arange(235) * 20.; SD = np.random.default_rng(9).uniform(0, 1, (900, 3))
def stream(im, c, h, t, a):
    U, V = surge("su", h), surge("sv", h); L = np.zeros_like(im); x = -2300 + SD[:, 0] * 4700; y = -1500 + SD[:, 1] * 3200; ph = (SD[:, 2] + t * .42) % 1; P_ = []; X, Y = x.copy(), y.copy()
    def at_(q, X, Y): return cv2.remap(q, ((X + 2890) / 20).astype(np.float32)[None], ((2340 - Y) / 20).astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    for k in range(12): P_.append((X, Y)); X, Y = X + at_(U, X, Y) * 1.9, Y + at_(V, X, Y) * 1.9
    p = c(np.array([q[0] for q in P_]), np.array([q[1] for q in P_]))[0]; p = np.round(np.clip(p, -3000, 5000) * 8).astype(int)
    for i in range(900):
        k0 = ph[i] * 15 - 4
        for k in range(max(0, int(k0)), min(11, int(k0 + 5))): g = float(np.clip((k - k0) / 4, 0, 1) * np.sin(np.pi * ph[i])); cv2.line(L, tuple(p[k, i].tolist()), tuple(p[k + 1, i].tolist()), (235 * g, 242 * g, 255 * g), 2, cv2.LINE_AA, 3)
    im += (L * .75 + cv2.GaussianBlur(L, (0, 0), 5) * .5) * a; np.clip(im, 0, 255, im)
def s_wind(im, t, f):
    a, z = SC["wind"]["start"], SC["wind"]["end"]; m = cue("wind1", "four") - 1.1; mk_ = cue("wind1", "level|marrakesh|marrakech") - .3
    def A(o):
        c = camp([(a - 1, 8, 53, 1.9, 0, 14), (a + 5, 14, 53, 1.55, 0, 28), (m + 1, 17, 52.6, 1.35, 5, 32)])(t); h = np.interp(t, [a - .5, m], [20, 51]); europe(o, c, snow(14.6 + h / 48), dim=.8); q = plane(c, surge("st", h), (-2900, 2350, 20.), cv2.INTER_LINEAR, -8, cv2.BORDER_REPLICATE); v = TT(q)[0].reshape(H, W, 3); al = (.30 + .30 * step(q, -2, 5))[..., None]; o[:] = o * (1 - al) + v * al * (.55 + .45 * (o.mean(2, keepdims=True) / 200)); stream(o, c, h, t, .9); w = float(np.interp(h, np.arange(32) * 3, PT["waw"])); s = f"{w:+.0f}°C".replace("-", "−"); spot(o, c, 21, 52.2, s, "a mile above Warsaw", fade(t, cue("wind1", "mile") - .5), 130, -150, YELLOW if w > 0 else ICE, 150); text(o, (W - 66, 54), f"{14 + int(h // 24)} December", "serif", 64, IVORY, fade(t, a + .6), "r", shadow=.95); text(o, (W - 66, 130), f"{int(h % 24):02d}:00 GMT", "semi", 30, IVORY, fade(t, a + .6), "r", shadow=.95); title(o, t, a, "The air a mile up", "Warm air arrives", cue("wind1", "mile") - .3, 100)
    def B(o): c = camp([(m - 1, -27, 37, 3.1, 0, 4), (z - 2, -29, 34.5, 2.75, 0, 8), (z + 1, -28, 36, 2.8, 0, 12)])(t); h = np.interp(t, [m, z + 1], [1, 15]); sky(o, c, h, 1.2); air(o, c, h, fade(t, m + .2), only=False); k = fade(t, mk_); q = c(*P2(np.linspace(-62, -8, 40), np.full(40, 31.6)))[0]; line(o, q, GOLD, 2, .75 * k, 6); spot(o, c, -8, 31.63, "Marrakesh", "", k, -40, -70, IVORY, 60); when(o, h, fade(t, m + .5)); title(o, t, m, "Every gold thread reached the Alps on Christmas morning", "Four days earlier", size=100)
    cross(im, float(ease((t - m + .4) / 1.2)), A, B); frame_text(im, "Temperature and wind: ECMWF. Snow: NOAA" if t < m else EUM + ". Air paths: ECMWF winds, our calculation")
INN = AXY(11.4, 47.27); HOC = AXY(12.62, 47.47)
def s_wall(im, t, f):
    a, w2, w3, z = SC["wall"]["start"], b0("wall2"), b0("wall3"), SC["wall"]["end"]; j = cue("wall1", "twist") + .9; dr = cue("wall2", "dropped") - .5
    def A(o): c = camp([(a - 1, -28, 40, 2.8, 0, 12), (a + 2.5, -6, 47, 2.0, 4, 20), (j + 1, 9, 48, .95, 8, 34)])(t); h = np.interp(t, [a - 1, j + .8], [20, 100]); sky(o, c, h, 1.2); air(o, c, h); when(o, h, fade(t, a + .5)); spot(o, c, 11.4, 47.2, "The Alps", "", fade(t, cue("wall1", "alps") - .3), 90, -130, IVORY, 90)
    def B(o): e = eyes([(j - 1, 90, 232, 17, 150, 120), (w2 + 2, 150, 188, 10.5, 162, 250), (dr, 180, 182, 9.8, 167, 270), (w3, 200, 178, 9.3, 171, 285), (z + 1, 214, 172, 8.8, 175, 295)], 1500, 2.0)(t); r = np.interp(t, [dr, w3 + 1.5], [0, 18]); peaks(o, e, t, r, float(ease((t - dr) / 1.5))); climb(o, e, t, fade(t, j, w3 + 1, 1.2)); hz = high(*HOC); mark(o, e, (*HOC, hz), "78 mm", "Hochfilzen, Tyrol, in 39 hours", fade(t, cue("wall3", "eighty|80") - .5), -170, -150, YELLOW, 150); key(o, "rain", W - 460, 958, 380, "", 0, 0) if 0 else None; text(o, (66, 60), "Rain and melted snow since the evening of the 23rd", "semi", 32, IVORY, fade(t, dr + .3, w3 + .3), shadow=.95)
    cross(im, float(ease((t - j + .3) / 1.4)), A, B); k = fade(t, cue("wall3", "london") - .2); text(im, (72, 880), "London, in a normal December: about 55 mm", "semi", 38, IVORY, k, shadow=.95); frame_text(im, EUM + ". Air paths: ECMWF winds, our calculation" if t < j else "Real terrain, heights stretched. Rain and melted snow: GeoSphere Austria" if t > dr else "Real terrain, heights stretched")
HH = np.array(PT["hahn"], float)
def s_line(im, t, f):
    a, l2, z = SC["line"]["start"], b0("line2"), SC["line"]["end"]; m = cue("line1", "melted") - .6; u = cue("line2", "umbrellas") - .7; e = eyes([(a - 1, 16.3, 21.6, 1.25, 186, 450), (m, 16.3, 20.7, 1.2, 189, 470), (l2 - .3, 16.4, 20.2, 1.3, 192, 450), (l2 + 2.6, 16.6, 16.4, 2.5, 213, 330), (u - .5, 16.4, 16.0, 2.5, 214, 330), (u + 2.2, 16.5, 20.2, 1.5, 187, 380), (z + 1, 16.5, 19.9, 1.45, 187, 380)])(t); kitz(im, e, t); weather(im, e, t, 1.0, 1.0)
    y = e(TOWN[0] - 2.5, TOWN[1] - 1.5, 1.0)[0][1]; k = fade(t, cue("line1", "started") - .3, l2 - .2)
    if k > .01: line(im, np.array([(W * .60, y), (W - 60, y)]), IVORY, 2, .6 * k, 6); text(im, (W - 66, y - 62), "snow", "serif", 52, ICE, k, "r", shadow=.95); text(im, (W - 66, y + 10), "rain", "serif", 52, (150, 200, 255), k * fade(t, m), "r", shadow=.95)
    mark(im, e, TOWN, "0 cm", "Kitzbühel", fade(t, cue("line1", "none") - .4, l2 - .2), 130, 170, YELLOW, 110); g0, g1 = cue("line2", "forty|48") - .3, cue("line2", "eighty|85") + .2; i = float(np.interp(t, [g0 + .5, g1], [0, 39])); v = np.interp(i, range(40), HH); k = fade(t, g0, u); mark(im, e, HAHN, f"{v:.0f} cm", "Hahnenkamm", k, 170, -90, ICE, 190)
    if k > .01:
        for q in range(40):
            h = HH[q] * 3.1 * float(ease((i - q + 1.5) / 1.5)); x = 74 + q * 15
            if h > 2: rect(im, x, 960 - h, x + 11, 960, ICE, .88 * k)
        text(im, (74, 640), "Snow depth, hour by hour", "semi", 30, IVORY, k, shadow=.95)
    mark(im, e, TOWN, "Rain, 0 cm", "Kitzbühel, the same morning", fade(t, u + .8), 110, -200, YELLOW, 110); frame_text(im, KS)
def rect(im, x0, y0, x1, y1, col, a): x0, y0, x1, y1 = [int(round(v)) for v in (x0, y0, x1, y1)]; im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - a) + np.array(col, np.float32) * a
def s_dang(im, t, f):
    a, d2, z = SC["dang"]["start"], b0("dang2"), SC["dang"]["end"]; r = cue("dang1", "mountain") - .7
    def A(o):
        e = eyes([(a - 1, 178, 168, 7.6, 184, 290), (r, 166, 188, 8.2, 176, 470), (d2 + 1, 161, 198, 8.2, 174, 490)], 1150, 2.0)(t); peaks(o, e, t, line_=1200); k = fade(t, cue("dang1", "four", 0) - .7)
        big(o, t, (58, 74), "4", 260, (255, 92, 72), k); text(o, (210, 252), "out of 5", "serif", 70, IVORY, k, shadow=.95); text(o, (72, 372), "Avalanche danger, Christmas Eve", "semi", 34, IVORY, k, shadow=.95); [rect(o, 74 + q * 92, 424, 74 + q * 92 + 80, 438, ((140, 206, 90), (252, 226, 90), (255, 160, 60), (240, 66, 60), (120, 30, 60))[q], k * (1 if q < 4 else .35)) for q in range(5)]
        for n, (lo, la, nm, dx, dy) in enumerate(((11.15, 47.21, "Sellraintal", -60, -190), (12.42, 46.93, "Defereggental", 90, -210))): x, y = AXY(lo, la); h = high(x, y); mark(o, e, (x, y, h), nm, "road shut", fade(t, r + .5 + n * .35), dx, dy, (255, 170, 120), 46)
    def B(o): e = eyes([(d2 - 1, 17.4, 17.0, 3.0, 222, 300), (z + 1, 16.0, 17.4, 2.9, 206, 300)])(t); kitz(o, e, t, 1.0, 1000, 0.); k = fade(t, d2 + .6); big(o, t, (62, 70), "The first fine day", 130, IVORY, k)
    cross(im, float(ease((t - d2 + .5) / 1.6)), A, B); frame_text(im, "Avalanche danger and roads: Land Tirol, 24 December. Real terrain, heights stretched; snow drawn above the reported snow line" if t < d2 else "Real terrain, Copernicus Sentinel-2. Snow and sunshine drawn in")
SHR = np.array(PT["share"])
def s_mem(im, t, f):
    a, m2, z = SC["mem"]["start"], b0("mem2"), SC["mem"]["end"]; t0 = m2 - .2; f1 = cue("mem2", "first") - .4; l1 = cue("mem2", "last") - .4; y = float(np.interp(t, [t0 + .4, l1 - 1.0], [0, 28])); c = camp([(a - 1, 8, 53, 1.9, 0, 10), (cue("mem1", "britain") + .3, -1, 54, 1.15, -4, 28), (cue("mem1", "germany") + .8, 12, 52, 1.2, 0, 30), (t0 + 1.2, 14, 54, 2.35, 0, 14), (z + 1, 14, 53.4, 2.25, 0, 16)])(t); q = np.arange(29); q = np.exp(-((q - y) / .62) ** 2 / 2); q /= q.sum(); M = sum(img(f"y{1998 + n}.jpg", 0).astype(np.float32) * q[n] for n in range(29) if q[n] > .004); k = float(ease((t - t0 + .3) / .9))
    if k < 1: europe(im, c, img("sn2010.jpg", 0)); 
    if k > 0:
        o = np.zeros_like(im); europe(o, c, M, (-2900, 2350, 4.0)); im[:] = im * (1 - k) + o * k
    title(im, t, a + .3, "Christmas Day", "2010", t0, 170); q = fade(t, t0 + .3); big(im, t, (58, 60), str(1998 + int(y + .4)), 210, IVORY, q); X = lambda n: 74 + n * 61
    if q > .01:
        im[700:] *= 1 - .55 * q * (np.linspace(0, 1, H - 700, dtype=np.float32)[:, None, None] ** .7)
        for n in range(29):
            h = SHR[n] * 3.6 * float(ease((y - n + 1.3) / 1.2)); on = fade(t, f1) if n < 10 else 0; o2 = fade(t, l1) if n > 18 else 0; w = 1 - .55 * max(fade(t, f1) * (n >= 10) * (1 - fade(t, l1)), fade(t, l1) * (n <= 18)); 
            if h > 1: rect(im, X(n), 966 - h, X(n) + 44, 966, mix((214, 232, 255), GOLD, float(n == 28)), .92 * q * w)
            if n in (0, 12, 28) or n == 17: text(im, (X(n) + 22, 970), str(1998 + n), "semi", 24, IVORY, q, "m", shadow=.95)
        for lo, hi, v, s, tx in ((0, 9, SHR[:10].mean(), f1, "half"), (19, 28, SHR[-10:].mean(), l1, "about a third")): r = fade(t, s); yy = 966 - v * 3.6; line(im, np.array([(X(lo), yy), (X(hi) + 44, yy)]), YELLOW, 5, r, 8); text(im, ((X(lo) + X(hi) + 44) / 2, yy - 82), f"{v:.0f}% on average", "serif", 54, YELLOW, r, "m", shadow=.95)
        text(im, (72, 278), "Share of Europe under snow at Christmas", "semi", 32, IVORY, q, shadow=.95)
    frame_text(im, IMS + ", our count. 2026 is Christmas Eve" if t > t0 else IMS)
@lru_cache(None)
def flake(s):
    n = 4 * s; L = np.zeros((n, n), np.float32); c = n / 2
    for k in range(6):
        a = k * np.pi / 3; d = np.array((np.cos(a), np.sin(a))); P_ = lambda q: tuple(np.round(q).astype(int).tolist()); cv2.line(L, P_((c, c)), P_(c + d * c * .92), 1., max(2, n // 22), cv2.LINE_AA)
        for r, l in ((.42, .30), (.66, .22)):
            for g in (1, -1): b = np.array((np.cos(a + g * 1.0), np.sin(a + g * 1.0))); cv2.line(L, P_(c + d * c * r), P_(c + d * c * r + b * c * l), 1., max(2, n // 26), cv2.LINE_AA)
    return cv2.resize(L, (s, s), interpolation=cv2.INTER_AREA)
def s_next(im, t, f):
    a, z = SC["next"]["start"], SC["next"]["end"]; c = camp([(a - 1, 6, 52, 1.7, 0, 20), (z + 1, 6, 51, 1.25, 4, 32)])(t); europe(im, c, snow(24), dim=.62, bord=.2); im *= .62; s0 = cue("next1", "fifty|51") - .4; L = np.zeros((H, W), np.float32); D_ = np.zeros((H, W), np.float32); lt = {"London": cue("next1", "london") + .2, "Munich": cue("next1", "munich") + .1}
    for n, x0 in (("London", 130), ("Munich", 1050)):
        v = sorted(PT["ens"][n], reverse=True); cnt = 0
        for k in range(51):
            on = v[k] >= .3; r, q = divmod(k, 10); x, y = x0 + q * 74 + (37 if r % 2 else 0), 420 + r * 82; u = fade(t, s0 + k * .025); g = fade(t, lt[n] + k * .03, None or 1e9, .4) if on else 0; s = 64; fl = flake(s); y += int(5 * np.sin(t * 1.1 + k)); D_[y:y + s, x:x + s] = np.maximum(D_[y:y + s, x:x + s], fl * .45 * u); L[y:y + s, x:x + s] = np.maximum(L[y:y + s, x:x + s], fl * g); cnt += on
        k = fade(t, lt[n]); big(im, t, (x0, 190), n, 110, IVORY, fade(t, s0)); text(im, (x0 + 4, 330), f"{cnt} of 51 bring snow", "semi", 40, ICE, k, shadow=.95)
    screen(im, (120, 160, 220), D_); screen(im, IVORY, L); im += cv2.GaussianBlur(L, (0, 0), 12)[..., None] * np.array((90, 130, 190), np.float32) * 1.3; np.clip(im, 0, 255, im); title(im, t, a, "Snow falling on New Year's Eve", "", size=60); frame_text(im, "ECMWF ensemble, run on Christmas Eve night: at least 3 mm of fresh snow on 31 December")
def s_close(im, t, f):
    a, b, z = SC["close"]["start"], b0("end2"), SC["close"]["end"]; q = cue("end1", "climb|prepared") - .9; ed = cue("end2", "jet") - .7
    def A(o): c = camp([(a - 1, 20, 61, 1.6, -6, 22), (q + 1, 28, 57, 1.6, 2, 26)])(t); europe(o, c, snow(24)); spot(o, c, 26.5, 63.6, "Finland", "", fade(t, cue("end1", "finns") - .3), 190, -20, NAVY, 90); spot(o, c, 37.6, 55.8, "Moscow", "", fade(t, cue("end1", "moscow") - .3), 80, -80, NAVY, 90)
    def B(o): e = eyes([(q - 1, 16.4, 16.2, 2.5, 214, 330), (b, 16.7, 18.2, 2.3, 204, 380), (z + 1, 16.6, 23.4, 1.75, 185, 560)])(t); kitz(o, e, t); weather(o, e, t, 1.0)
    cross(im, float(ease((t - q + .3) / 1.4)), A, B); k = fade(t, cue("end2", "which") - .3, ed); big(im, t, (W / 2, 84), "Which white Christmas do you remember?", 104, IVORY, k, "m"); k = fade(t, ed + .1); big(im, t, (W / 2, 190), "Under the Jet", 200, IVORY, k, "m"); frame_text(im, IMS if t < q else KS)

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
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", "60", f"{out}/part_{i:03d}.mp4"], stdin=subprocess.PIPE)
        probe(lo)
        for f in range(lo, hi):
            p.stdin.write(frame(f).tobytes())
            if (f - lo) % 60 == 0: print(f - lo, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
