"""Venice, the ten-minute recut. python episodes/venice-recut/film.py --stills OUT t t | --part i n OUT | --sheet OUT
Real pictures first: radar, satellite, tide gauges, the gates' own register. One flying camera over the ground; every frame depends on time alone."""
import glob, json, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import utj.engine as E
from utj.engine import *
HERE = os.path.dirname(os.path.abspath(__file__))

T = json.load(open(f"{HERE}/timing.json")); PT = json.load(open(f"{HERE}/points.json")); Z = np.load(f"{HERE}/data.npz"); X_ = np.load(f"{HERE}/extra.npz"); D = {}
BEAT = {b["id"]: b for b in T["beats"]}; SC = {s["scene"]: s for s in T["scenes"]}; DUR = T["duration"]; N = int(round(DUR * FPS)); DEXT, SEXT = tuple(Z["dext"]), tuple(Z["sext"])
SCALE = dict(dp=50, du=100, dv=100, sp=50, su=100, sv=100); CORAL, WATER, DEEP, YELLOW = (255, 122, 104), (64, 156, 214), (12, 30, 66), (255, 200, 72)
E.MUTED = MUTED = (224, 228, 244); INKA = [1.0]; _t, _n, _k = E.text, E.note, E.key
def text(im, xy, txt, kind="sans", size=28, colour=IVORY, alpha=1.0, *a, **k): _t(im, xy, txt, kind, size, colour, alpha * INKA[0], *a, **k)
E.text = text
def note(im, at, to, txt, alpha, *a, **k):
    if alpha * INKA[0] > .004: o = INKA[0]; INKA[0] = 1; _n(im, at, to, txt, alpha * o, *a, **k); INKA[0] = o
def key(im, st, x, y, w, lab, ti, alpha, *a): o = INKA[0]; INKA[0] = 1; _k(im, st, x, y, w, lab, ti, alpha * o, *a); INKA[0] = o
def get(k):
    if k not in D: D[k] = Z[k].astype(np.float32) / SCALE[k] + (1000 if k[1] == "p" else 0)
    return D[k]
def at(k, h):
    """dp du dv: hours from 00:00 GMT 18 Dec, 3-hourly. sp su sv: 1966, hourly from 00:00 GMT 3 Nov."""
    a = get(k); q = h / 3 if k[0] == "d" else h; i = int(np.clip(q, 0, len(a) - 2)); q = min(q, len(a) - 1); return a[i] * (1 - (q - i)) + a[i + 1] * (q - i)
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
RAD = ramp([(0, (6, 9, 30), 1), (60, (12, 24, 66), 1), (105, (26, 62, 122), 1), (145, (62, 134, 170), 1), (185, (180, 214, 206), 1), (225, (255, 236, 186), 1), (255, (255, 206, 120), 1)])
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
GT = [np.array(g) for g in PT["gates"]]; GM = [g.mean(0) for g in GT]; VEN = (291900., 5034600.)
def path(keys):
    """[(t, e, n, m per px, turn, pitch)] -> a camera at any time, eased through every key"""
    k = np.array([[q[0], q[1], q[2], np.log(q[3]), q[4], q[5]] for q in keys], float); f = PchipInterpolator(k[:, 0], k[:, 1:], axis=0)
    def at_(t): v = f(np.clip(t, k[0, 0], k[-1, 0])); return Cam(v[0], v[1], np.exp(v[2]), v[3], v[4])
    return at_
LC = (296000., 5025500.)
r_, l_, c_ = SC["radar"], SC["lagoon"], SC["city"]
AIR = path([(0, 300000, 5016000, 40, -8, 44), (9.5, 298500, 5021500, 31, -4, 34), (b0("hook3"), 299500, 5022500, 30, 2, 28), (l_["start"], 298500, 5023500, 28, 6, 32), (cue("lag1", "stand"), 298300, 5024200, 26, 7, 32), (cue("lag1", "stand") + 4.2, 293500, 5033000, 9.5, 12, 46), (b1("lag1") + .2, 293500, 5032500, 10.5, 16, 44), (cue("lag2", "here|here.") - .1, 298500, 5023800, 27, 6, 30), (b1("lag2") - 2.5, 298500, 5024500, 25.5, 2, 32), (c_["start"] + 1.2, 292600, 5034200, 5.2, -12, 50)])
def frame_text(im, src, when=None, a=1.0):
    text(im, (64, 1010), "Under the Jet", "serif", 32, IVORY, .9 * a, shadow=.95); text(im, (246, 1018), src, "sans", 21, MUTED, .95 * a, shadow=.95)
    if when: text(im, (W - 64, 54), when, "semi", 30, IVORY, a, "r", shadow=.95)
def title(im, t, s, kicker, head, hold=None, size=88): a = fade(t, s + .5, hold or 1e9, .7); text(im, (66, 52), kicker, "semi", 27, APRICOT, a, shadow=.95); text(im, (62, 84), head, "serif", size, IVORY, a, spacing=1.0, shadow=.95)
def bg(im, a=(12, 16, 46), b=(34, 34, 84)): yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array(a, np.float32) * (1 - yy) + np.array(b, np.float32) * yy
def big(im, t, xy, txt, size, colour, a, anchor="l"): text(im, xy, txt, "serif", size, colour, a, anchor, shadow=.95)

def lens(im, t, i, xy, r, on, swap, hot):
    """A magnified circle of the real radar over one gap: four days earlier, then this morning."""
    if on <= .004: return
    c = Cam(GM[i][0], GM[i][1], 4.4 if i else 5.2); x0, y0, x1, y1 = int(xy[0] - r), int(xy[1] - r), int(xy[0] + r), int(xy[1] + r); G = c.ground(); G = np.array([[1, 0, xy[0] - W / 2], [0, 1, xy[1] - H / 2], [0, 0, 1.0]]) @ G; out = []
    for nm in ("r17", "r21"):
        L, e, n, _, _ = pic(nm); a, q = L[0]; M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ G @ np.array([[q, 0, e + q / 2], [0, -q, n - q / 2], [0, 0, 1.0]]); out.append(cv2.warpPerspective(a, M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC).astype(np.float32))
    p = np.clip((out[0] * (1 - swap) + out[1] * swap) * 1.12, 0, 255); yy, xx = np.mgrid[y0:y1, x0:x1]; m = np.clip(r - np.hypot(xx - xy[0], yy - xy[1]) + .5, 0, 1)[..., None] * on * INKA[0]; g = im[y0:y1, x0:x1]; g[:] = g * (1 - m) + p * m
    dot(im, xy, r, IVORY, on * .9 * INKA[0], ring=3, glow=5)
    if swap > .05:
        for g_ in (GT[:2] if i == 0 else [GT[i]]): q, _ = c(g_[:, 0], g_[:, 1]); q = q + (np.array(xy) - (W / 2, H / 2)); q = q[np.hypot(*(q - xy).T) < r - 4]; len(q) > 1 and line(im, q, YELLOW, 5, swap * on * max(hot, .55 if i == 0 else 0) * .85 * INKA[0], 12); [dot(im, z, 7, YELLOW, swap * on * INKA[0], glow=8) for z in (q[0], q[-1])] if len(q) > 1 else None
def s_radar(im, t, f):
    c = AIR(t); photo(im, c, "r21", (14, 18, 50)); a = r_["start"]; h1, h2, h3 = cue("hook1", "wasn"), b0("hook2"), b0("hook3")
    text(im, (66, 52), "Radar from space, 21 December 2026, 05:18 GMT", "semi", 27, APRICOT, fade(t, .4)); big(im, t, (62, 84), "Venice, before dawn", 88, IVORY, fade(t, .6, h2 + .2))
    L = [(0, (1560, 300), 196, cue("hook2", "line")), (2, (1130, 520), 150, cue("hook2", "that", 1) + .1), (3, (1500, 790), 168, cue("hook2", "one", 1))]; off = h3 + 5.2; k0 = h1 - 1.1
    for i, xy, r, q in L:
        on = fade(t, k0 + .25 * i, off, .7); p, _ = c(*GM[i]); d = np.array(xy) - p; u = d / np.hypot(*d); line(im, [p, np.array(xy) - u * r], IVORY, 2, on * .7 * INKA[0], upto=on); dot(im, p, 7, YELLOW, on * INKA[0], glow=12); lens(im, t, i, xy, r, on, fade(t, q - .35, d=.9), fade(t, q - .35, q + 1.7, .9))
        text(im, (xy[0], xy[1] + r + 14), "17 December: open" if t < q - .1 else "21 December: shut", "semi", 27, IVORY if t < q - .1 else YELLOW, on * abs(float(np.clip((t - q + .1) / .3, -1, 1))), "m", shadow=.95)
    q = fade(t, cue("hook2", "78|seventy") - .3, h3 - .2); big(im, t, (62, 250), "78", 330, YELLOW, q); text(im, (76, 606), "steel gates, up off the sea bed", "semi", 38, IVORY, q, shadow=.95)
    q1, q2 = fade(t, cue("hook3", "five|5") - .3, h3 + 9.2), fade(t, cue("hook3", "45|forty") - .3); n = 45 * run(t, cue("hook3", "45|forty") - .3, cue("hook3", "45|forty") + 1.1)
    big(im, t, (66, 170), "5", 210, TEAL, q1); text(im, (196, 250), "times a year\nwas the plan", "semi", 34, IVORY, q1, shadow=.95); big(im, t, (56, 400), f"{n:.0f}", 400, YELLOW, q2); text(im, (70, 826), "times in 2026", "semi", 42, IVORY, q2, shadow=.95)
    frame_text(im, "Contains modified Copernicus Sentinel data 2026")

@lru_cache(None)
def stepmap(): return cv2.imread(f"{HERE}/sat/step.png", 0)
def wetat(P_): m = stepmap(); e, n, _ = PT["meta"]["feb"]; return (m[np.clip(((n - P_[:, 1]) / 20).astype(int), 0, m.shape[0] - 1), np.clip(((P_[:, 0] - e) / 20).astype(int), 0, m.shape[1] - 1)] >= 180).astype(float)
def s_lagoon(im, t, f):
    c = AIR(t); photo(im, c, "dec", (60, 84, 130)); s = l_; title(im, t, s["start"], "From space, 5 December 2026", "The Venetian lagoon", cue("lag1", "bridge") - .9)
    p, _ = c(*VEN); a = fade(t, cue("lag1", "venice") - .2, b0("lag2") + .4); note(im, p, p + (190, -150), "Venice", a, IVORY, 60); p, _ = c(287300, 5038300); note(im, p, p + (110, -40), "The bridge", fade(t, cue("lag1", "bridge") - .5, b0("lag2") + .4), IVORY, 36, "4 km to the mainland")
    a = fade(t, cue("lag1", "50|fifty") - .3, cue("lag1", "there") - .1); lay(im, c, [(284000, 5008000), (287500, 5024000), (307000, 5045000)], TEAL, 4, a * INKA[0], 8, upto=a); p, _ = c(284500, 5019500); text(im, p + (-30, -40), "50 km", "serif", 90, IVORY, a, "r", shadow=.95)
    H3 = [cue("lag2", "here|here.", k) for k in range(3)]
    for j, (i, nm) in enumerate(((0, "Lido"), (2, "Malamocco"), (3, "Chioggia"))):
        p, _ = c(*GM[i]); a = fade(t, H3[j] - .15, d=.35); pulse = (t - H3[j]) % 2.4 / 2.4
        if a > 0: dot(im, p, 12 + 70 * pulse, YELLOW, a * (1 - pulse) * .8 * INKA[0], ring=4, glow=8); dot(im, p, 9, YELLOW, a * INKA[0], glow=14); note(im, p, p + (150, 30), nm, a, IVORY, 44)
    q = fade(t, cue("lag2", "twice") - .4)       # the tide, in and out through the three gaps
    if q > 0:
        for i, u in ((0, (-.75, .66)), (2, (-.95, .3)), (3, (-.98, .15))):
            u = np.array(u); n = np.array([-u[1], u[0]]); g = np.random.default_rng(i); ph = g.random(260); la = g.normal(0, 1, 260); sw = -1.5 * np.cos((t - cue("lag2", "twice")) / 7.0 * 2 * np.pi - .5); s_ = ((ph + (1 if i else 1) * np.sin((t - cue("lag2", "twice")) / 7.0 * 2 * np.pi - .5) * .22) % 1) * 2 - 1; P0 = GM[i][None] + (u[None] * s_[:, None] * 6200) + n[None] * (la * (260 + 1500 * np.abs(s_)))[:, None]; P1 = P0 + u * 420 * sw
            a0, _ = c(P0[:, 0], P0[:, 1]); a1, _ = c(P1[:, 0], P1[:, 1]); al = q * (1 - np.abs(s_)) ** .5 * wetat(P0) * wetat(P1)
            for lv in range(1, 5): m = np.round(al * 4) == lv; shape(im, lambda M, m=m: cv2.polylines(M, [P([x, y]) for x, y in zip(a0[m], a1[m])], False, 255, 2, cv2.LINE_AA, 4), (200, 250, 255), lv / 4 * .62 * INKA[0], 3)
    frame_text(im, "Contains modified Copernicus Sentinel data 2026")

# ── the city, every building ────────────────────────────────────────────────────────────────────────
@lru_cache(None)
def houses():
    L, e, n, _, _ = pic("dec"); a = L[0][0]; g = np.random.default_rng(3); O = []
    for h, p in PT["bld"]:
        p = np.array(p[:-1] if p[0] == p[-1] else p, float); m = p.mean(0); x, y = int((m[0] - e) / 10), int((n - m[1]) / 10); col = a[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3).mean(0) if 0 <= y < a.shape[0] and 0 <= x < a.shape[1] else np.array((120, 80, 60.)); col = np.clip(col * .55 + np.array((176, 98, 70)) * .55 + g.normal(0, 9), 0, 255)
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0: p = p[::-1]
        O.append((m, p, h or float(np.clip(g.normal(10.5, 2), 7, 15)), col, g.random()))
    return O
def s_city(im, t, f):
    s = c_; v0 = VEN; T0 = s["start"] - .8; u = run(t, T0, T0 + 3); c = path([(T0, 292600, 5034200, 5.2, -12, 50), (T0 + 4.5, 291980, 5034680, 1.15, -28, 62), (b1("city1"), 291950, 5034640, .98, 6, 61), (b0("city2") + 3, 291800, 5034700, 2.0, 22, 58), (s["end"] + 1, 291500, 5034700, 2.6, 40, 57)])(t)
    photo(im, c, "dec", (46, 40, 88)); g_ = np.clip((3.2 - c.d / F_) / 1.6, 0, 1); im[:] = im * (1 - g_) + np.clip(cv2.GaussianBlur(im, (0, 0), 9), 0, 105) * g_; im *= np.array((.50, .60, .80), np.float32); O = houses(); M = np.array([o[0] for o in O]); q, dd = c(M[:, 0], M[:, 1]); vis = (q[:, 0] > -260) & (q[:, 0] < W + 260) & (q[:, 1] > -160) & (q[:, 1] < H + 420) & (dd < c.d * 6) & (dd > c.d * .25); idx = np.where(vis)[0]; idx = idx[np.argsort(-dd[idx], kind="stable")]; Q = im.astype(np.uint8); k = float(ease((t - T0 - .8) / 2.6)); fogc = np.array((46, 40, 88.))
    for i in idx:
        m, p, h, col, rn = O[i]; h *= k; a0, _ = c(p[:, 0], p[:, 1], 0.); a1, _ = c(p[:, 0], p[:, 1], h); fg = float(np.clip((dd[i] / c.d - 1.4) / 3.4, 0, .85)); B0, B1 = np.round(a0 * 8).astype(np.int32), np.round(a1 * 8).astype(np.int32); n = len(p)
        for j in range(n):
            j2 = (j + 1) % n; x0, y0, x1, y1 = a1[j, 0], a1[j, 1], a1[j2, 0], a1[j2, 1]
            if (a0[j2, 0] - a0[j, 0]) <= 0: continue            # walls that face away
            d = p[j2] - p[j]; sh = .42 + .38 * max(0, (d[1] * .8 - d[0] * -.25) / (np.hypot(*d) + 1e-6)); w_ = (np.array((206, 150, 104)) * sh * (1 - fg) + fogc * fg); cv2.fillConvexPoly(Q, np.array([B0[j], B0[j2], B1[j2], B1[j]]), tuple(float(z) for z in w_), cv2.LINE_AA, 3)
        r_c = col * (.82 + .2 * rn) * (1 - fg) + fogc * fg; cv2.fillPoly(Q, [B1], tuple(float(z) for z in r_c), cv2.LINE_AA, 3)
    im[:] = Q; im += np.array((255, 170, 110), np.float32) * (np.clip(1 - np.arange(H) / 420, 0, 1)[:, None, None] ** 2 * .16)
    title(im, t, s["start"], "Heights on the city's own tide gauge", "How high is too high?")
    lv = np.interp(t, [cue("city1", "80|eighty") - .3, cue("city1", "80|eighty") + 1.6, b0("city2"), cue("city2", "110") + .4, cue("city2", "140") - .3, cue("city2", "140") + 1.2, b1("city2") - 2.6, b1("city2") - .8], [0, 80, 82, 110, 112, 140, 140, 110]); lv = float(lv); gauge(im, 1490, 210, 900, lv, 200, fade(t, s["start"] + 1.6), [(80, "St Mark's Square", cue("city1", "80|eighty") + 1), (110, "12% of the city", cue("city2", "eighth") - .5), (140, "more than half", cue("city2", "more") - .4)], t)
    p, _ = c(291900, 5034560, 4); a = fade(t, cue("city1", "st|saint") - .2, b0("city2") + .3); note(im, p, p + (-330, 60), "St Mark's Square", a, IVORY, 44, "wet from about 80 cm")
    a = fade(t, b1("city2") - 1.6); big(im, t, (62, 590), "110", 330, CORAL, a); text(im, (74, 940), "centimetres: the flood mark", "semi", 34, IVORY, a, shadow=.95)
    frame_text(im, "Buildings: © OpenStreetMap contributors. Contains Copernicus Sentinel data. Heights: City of Venice")
def gauge(im, x, y0, y1, lv, top, a, marks, t, w=78):
    """A glass tide gauge: the water in it is the number being said."""
    if a <= .004: return
    a *= INKA[0]; Y = lambda v: y1 - (y1 - y0) * v / top; r = np.s_[int(y0) - 4:int(y1) + 4, int(x - w / 2):int(x + w / 2)]; im[r] = im[r] * (1 - .55 * a) + np.array((20, 28, 66), np.float32) * .55 * a; yl = Y(lv); hh = int(y1 - yl)
    if hh > 2: g = np.linspace(0, 1, hh, dtype=np.float32)[:, None, None]; col = np.array((120, 214, 240), np.float32) * (1 - g) + np.array((28, 84, 176), np.float32) * g; q = im[int(y1) - hh:int(y1), int(x - w / 2):int(x + w / 2)]; q[:] = q * (1 - .92 * a) + col * .92 * a; xs = np.linspace(x - w / 2, x + w / 2, 20); line(im, np.stack([xs, yl + 3 * np.sin(xs * .12 + t * 3)], 1), (220, 250, 255), 5, a, 10)
    line(im, [(x - w / 2, y0), (x - w / 2, y1), (x + w / 2, y1), (x + w / 2, y0)], IVORY, 3, a * .8)
    for v in range(0, top + 1, 20): line(im, [(x - w / 2, Y(v)), (x - w / 2 + (24 if v % 100 == 0 else 14), Y(v))], IVORY, 2, a * .6)
    text(im, (x - w / 2 - 24, yl - 52), f"{lv:.0f}", "serif", 92, IVORY, a / max(INKA[0], .01), "r", shadow=.95); text(im, (x - w / 2 - 26, yl + 44), "cm", "semi", 28, IVORY, a / max(INKA[0], .01), "r", shadow=.95)
    for v, lab, q in marks: k = fade(t, q, d=.6) * a; line(im, [(x + w / 2, Y(v)), (x + w / 2 + 26, Y(v))], CORAL if v == 110 else YELLOW, 4, k, 6); text(im, (x + w / 2 + 36, Y(v) - 30), str(v), "serif", 50, IVORY, k / max(INKA[0], .01), shadow=.95); text(im, (x + w / 2, Y(v) + 24), "", "semi", 22); lab and text(im, (x + w / 2 + 130, Y(v) - 16), lab, "semi", 27, IVORY, k / max(INKA[0], .01), "l", shadow=.95)

# ── every autumn day at the gauge, as a landscape ───────────────────────────────────────────────────
TC = ramp([(-40, (62, 60, 170), 1), (10, (54, 110, 214), 1), (45, (70, 188, 224), 1), (75, (170, 236, 214), 1), (100, (255, 222, 130), 1), (118, (255, 130, 100), 1)]); WC = ramp([(-20, (40, 62, 130), 1), (0, (46, 74, 146), 1), (14, (60, 98, 170), 1), (26, (255, 196, 104), 1), (42, (255, 122, 92), 1), (56, (255, 84, 120), 1)])
def moonph(d): return ((d + 14 + .5 - 9.03) / 29.5306) % 1          # d days after 15 Oct 2026; new moon 9 Nov 2026, 07:02 GMT = day 25.29
def phase(d): return ((d - 25.29) / 29.5306) % 1
def moon(im, x, y, r, ph, a):
    if a <= .004: return
    R = int(r) + 3; yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32); d = np.hypot(xx, yy); disc = np.clip(r - d + .5, 0, 1); w = np.sqrt(np.maximum(r * r - yy * yy, 0)); c = np.cos(2 * np.pi * ph) * w; lit = np.clip(xx - c + .5, 0, 1) if ph < .5 else np.clip(-c - xx + .5, 0, 1); X, Y = int(round(x)), int(round(y))
    if X - R < 0 or Y - R < 0 or X + R + 1 > W or Y + R + 1 > H: return
    col = np.array((44, 52, 96), np.float32) * (1 - lit[..., None]) + np.array((255, 246, 222), np.float32) * lit[..., None]; m = disc[..., None] * a; q = im[Y - R:Y + R + 1, X - R:X + R + 1]; q[:] = q * (1 - m) + col * m
def s_tides(im, t, f):
    s = SC["tides"]; bg(im, (9, 10, 34), (26, 24, 70)); A, B = Z["day"] / 10., Z["dres"] / 10.; n, m = A.shape; a, e = s["start"], s["end"]; tm, tl = b0("moon2"), cue("moon2", "look") - .3; k1 = [a - 1, a + 6, cue("moon1", "big") + .2, tm, tl + 1, e + 1]
    v = [PchipInterpolator(k1, q)(t) for q in ([-38, -26, -14, -4, 14, 24], [66, 60, 50, 54, 58, 64], [8.2, 7.4, 8.4, 8.0, 7.4, 7.0], [0, 0, 0, 0, .3, .5], [-.6, -.3, 0, 0, .75, 1.0])]
    c = Cam(v[3], v[4], v[2] / F_, v[0], v[1], .5, .62); xs = (np.arange(m) / (m - 1) - .5) * 5.0; Q = im.astype(np.uint8); w = float(ease((t - tl) / 1.6)); grow = lambda i: float(ease((t - a + .8 - (n - 1 - i) * .055) / .9)); zs = lambda y: (y + 45) / 100 * .62; seam = {}
    order = range(n - 1, -1, -1); Yv = lambda i: (.5 - i / (n - 1)) * -6.2
    order = sorted(range(n), key=lambda i: -c(0, Yv(i))[1])
    for i in order:
        g = grow(i); y = Yv(i)
        if g <= 0: continue
        z = zs(A[i]) * g; tp, dd = c(xs, np.full(m, y), z); bt, _ = c(xs, np.full(m, y), np.full(m, -.02)); dep = float(np.clip(1.32 - (dd.mean() / c.d - .62) * .85, .38, 1.12)); col = (TC(A[i].astype(np.float32))[0] * (1 - w) + WC(B[i].astype(np.float32))[0] * w) * dep; hot = w * float(ease((B[i].max() - 24) / 14))
        Tp, Bt, Md = (np.round(q * 8).astype(np.int32) for q in (tp, bt, tp * .5 + bt * .5))
        for j in range(m - 1): cc = col[j]; cv2.fillConvexPoly(Q, np.array([Tp[j], Tp[j + 1], Md[j + 1], Md[j]]), tuple(float(q) * .5 for q in cc), cv2.LINE_8, 3); cv2.fillConvexPoly(Q, np.array([Md[j], Md[j + 1], Bt[j + 1], Bt[j]]), tuple(float(q) * .2 + p_ for q, p_ in zip(cc, (6, 7, 24))), cv2.LINE_8, 3)
        for j in range(m - 1): cv2.line(Q, tuple(int(q) for q in Tp[j]), tuple(int(q) for q in Tp[j + 1]), tuple(float(min(255, q * 1.15)) for q in col[j]), 3 if hot > .4 else 2, cv2.LINE_AA, 3)
        seam[i] = (tp, bt, g)
    im[:] = Q; gl = cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(im - 120, 0, 255), (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 5), (W, H)); im += gl * .75
    title(im, t, a, "The sea just outside Venice, 15 October to 24 December 2026", "Seventy days of tide")
    q = fade(t, cue("moon1", "rhythm") - .4, tl + .6)
    for d in (.2, 11, 25.3, 40.6, 55.0, 70.4):                          # full 26 Oct, new 9 Nov, full 24 Nov, new 9 Dec, full 24 Dec; the first is a new-moon week
        i = int(round(min(d, n - 1)))
        if i in seam and d > 1: p = seam[i][1][-1]; moon(im, p[0] + 60, p[1] - 6, 24, phase(d), q * INKA[0]); text(im, (p[0] + 98, p[1] - 24), "Full" if abs(phase(d) - .5) < .1 else "New", "semi", 27, IVORY, q, shadow=.95)
    for d, lab in ((0, "15 October"), (n - 1, "24 December")):
        if d in seam: p = seam[d][1][0]; text(im, (p[0] - 18, p[1] - 22), lab, "semi", 27, MUTED, fade(t, a + 5, tl), "r", shadow=.95)
    fr = min(seam, key=lambda i: -seam[i][1][0][1] * 1) if seam else None
    if seam:
        fr = max(seam, key=lambda i: seam[i][1][0][1])
        for hh in (0, 6, 12, 18, 24): p = seam[fr][1][min(m - 1, int(hh / 24 * (m - 1)))]; text(im, (p[0], p[1] + 10), {0: "midnight", 12: "noon", 24: "midnight"}.get(hh, f"{hh:02d}:00"), "sans", 25, MUTED, fade(t, a + 5), "m", shadow=.95)
    q = fade(t, tl + 1.2)
    for d, lab, off in ((42, "26 November", (250, -150)), (66, "20 December", (190, -110)), (38, "22 November", (-70, -140))):
        if d in seam: j = int(A[d].argmax()); p = seam[d][0][j]; note(im, p, p + off, lab, q, YELLOW, 38, f"{A[d].max():.0f} cm, {B[d][j]:.0f} of it weather")
    key(im, [(-20, (46, 74, 146), 1), (14, (60, 98, 170), 1), (26, (255, 196, 104), 1), (42, (255, 122, 92), 1), (56, (255, 84, 120), 1)], 1420, 1000, 420, [(0, "0"), (20, "20"), (40, "40 cm")], "Added by the weather", q)
    frame_text(im, "Tide gauge at the Lido gates: ISPRA, IOC/UNESCO. Weather share: Under the Jet")

# ── the storm: real cloud, real wind ────────────────────────────────────────────────────────────────
class CView(View):
    M = np.float32([[1, 0, 0], [0, 1, 0]])
    def fwd(s, lon, lat): x, y, ok = View.fwd(s, lon, lat); return s.M[0, 0] * x + s.M[0, 2], s.M[1, 1] * y + s.M[1, 2], ok
    def shoot(s, im, z, lon=None, lat=None, at=(.5, .5)):
        x, y = (W / 2, H / 2) if lon is None else [float(q) for q in View.fwd(s, lon, lat)[:2]]; tx, ty = W * at[0] - z * x, H * at[1] - z * y; tx, ty = min(0, max(W - z * W, tx)), min(0, max(H - z * H, ty)); s.M = np.float32([[z, 0, tx], [0, z, ty]]); im[:] = cv2.warpAffine(im, s.M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
ID = np.float32([[1, 0, 0], [0, 1, 0]]); _V, _F = {}, {}
def view(k, *a, **q):
    if k not in _V: _V[k] = CView(*a, **q)
    _V[k].M = ID; return _V[k]
def flow(k, v, *a, **q):
    if k not in _F: _F[k] = Flow(v, *a, **q)
    return _F[k]
GEO = sorted(glob.glob(f"{HERE}/sat/geo_*.jpg")); GH = [(int(g[-10:-8]) - 18) * 24 + int(g[-8:-6]) + int(g[-6:-4]) / 60 for g in GEO]; GX = (0, 26, 34, 49.5)
@lru_cache(6)
def geo(i): return cv2.imread(GEO[i])[..., ::-1].astype(np.float32)
@lru_cache(2)
def gmap(k): v = _V[k]; return ((v.lon - GX[0]) / (GX[1] - GX[0]) * 1799).astype(np.float32), ((GX[3] - v.lat) / (GX[3] - GX[2]) * 1072).astype(np.float32)
def sat(k, h): i = int(np.clip(np.searchsorted(GH, h, "right") - 1, 0, len(GH) - 2)); u = float(np.clip((h - GH[i]) / (GH[i + 1] - GH[i]), 0, 1)); mx, my = gmap(k); a = geo(i) * (1 - u) + geo(i + 1) * u; return cv2.remap(a, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
def clock(h): d = 18 + int(h // 24); return f"{ {18: 'Fri', 19: 'Sat', 20: 'Sun', 21: 'Mon', 22: 'Tue'}[d]} {d} Dec, {int(h % 24):02d}:00 GMT"
WIND = [(10, (56, 96, 170), 0), (16, (64, 160, 206), .42), (22, (110, 226, 208), .62), (28, (255, 214, 120), .8), (36, (255, 140, 96), .9), (46, (246, 84, 110), .95)]; WR = ramp(WIND)
def wind(im, v, u, w, ext, f, fl, amount, mask=None, k=1.0):
    z = v.sample(np.hypot(u, w) * 2.237 * k, ext); c, a = WR(z); m = (1 - .72 * v.land) if mask is None else mask; wash(im, c, a * amount * m); buf = fl.step(f, lambda q: fl.field(u, w, ext)); im += ((255 - im) * (buf * amount * np.clip((z - 6) / 16, .15, .95) * (1 - .4 * v.land))[..., None]) * np.array((1, .97, .9), np.float32); return z
def s_storm(im, t, f):
    s = SC["storm"]; v = view("st", 13.6, 41.9, 1.28, demname="adria", borders=.0); w0 = b0("wind1"); h = float(np.interp(t, [s["start"] - .8, w0, s["end"] + .8], [42.5, 55, 60])); u = glide(t, w0 - .4, w0 + 2.2); im[:] = sat("st", h) * 1.12 * (1 - .8 * u) + v.base * .8 * u; im += v.coast[..., None] * (50 + 70 * u)
    z = v.sample(cv2.GaussianBlur(at("dp", h), (0, 0), 1.2), DEXT); wash(im, np.array((240, 244, 255), np.float32), isolines(z, 4, 2, 1.5) * .34 * fade(t, cue("air1", "low") - .4, w0 + 1.5))
    fl = flow("st", v, 4200, 11, .16, .94); q = u
    if q > .003 or Flow.probe: wind(im, v, at("du", h), at("dv", h), DEXT, f, fl, q)
    ta = cue("wind1", "adriatic"); zz = 1.33 + .05 * run(t, s["start"], w0) + .24 * glide(t, ta - 1.8, ta + 3.4) + .22 * glide(t, cue("wind1", "corridor") - .5, s["end"]); q0 = glide(t, w0 - 1.5, ta + 2); v.shoot(im, zz, 13.5 + 1.4 * q0, 42.6 + .9 * q0, (.5, .54))
    title(im, t, s["start"], "From 36,000 km up, the weekend before Christmas" if t < w0 else "Wind over the sea, ECMWF", "The view over Italy" if t < w0 else "The sirocco", cue("air1", "low") - .4 if t < w0 else None) if t < w0 - .3 or t > w0 + .3 else None
    a = at("dp", h); r_w = np.clip(a[14:36, 16:56].min() + 2.5 - a[14:36, 16:56], 0, None) ** 2; jj, ii = np.mgrid[14:36, 16:56]; x, y, _ = v.fwd(DEXT[0] + (ii * r_w).sum() / r_w.sum() / 4, DEXT[3] - (jj * r_w).sum() / r_w.sum() / 4); y = max(float(y), 230); q = fade(t, cue("air1", "low") - .3, w0 - .2); big(im, t, (x, y - 70), "Low", 100, IVORY, q, "m"); text(im, (x, y + 50), f"{a[14:36, 16:56].min():.0f} millibars", "semi", 30, IVORY, q, "m", shadow=.95)
    q = fade(t, cue("air1", "about") - .3, w0 - .2); big(im, t, (W - 80, 640), "1 millibar lower,\n1 centimetre higher", 84, IVORY, q, "r")
    x, y, _ = v.fwd(12.33, 45.44); V = np.array((float(x), float(y))); note(im, V, V + (170, -70), "Venice", fade(t, ta - .4), IVORY, 46)
    L = np.array([(18.7, 40.4), (17.2, 41.7), (15.6, 42.9), (14.2, 44.0), (13.0, 45.1)]); x, y, _ = v.fwd(L[:, 0], L[:, 1]); q = fade(t, cue("wind1", "800|eight") - .4); line(im, np.stack([x, y], 1), IVORY, 5, q * .9 * INKA[0], 10, upto=run(t, cue("wind1", "800|eight") - .4, cue("wind1", "800|eight") + 1.6)); x, y, _ = v.fwd(16.9, 43.05); big(im, t, (float(x) + 34, float(y) - 60), "800 km", 110, IVORY, q)
    q = fade(t, cue("wind1", "mountains") - .3); x, y, _ = v.fwd(13.3, 42.6); text(im, (x, y), "Apennines", "italic", 46, IVORY, q, "m", shadow=.95); x, y, _ = v.fwd(17.6, 44.3); text(im, (x, y), "Dinaric Alps", "italic", 46, IVORY, q, "m", shadow=.95)
    key(im, WIND, 1420, 1000, 420, [(10, "10"), (20, "20"), (30, "30"), (40, "40")], "Wind, mph", fade(t, w0 + 1.5)); frame_text(im, "Contains modified EUMETSAT Meteosat data 2026. Pressure and wind: ECMWF, CC BY 4.0", clock(h))

# ── the Adriatic, solid ─────────────────────────────────────────────────────────────────────────────
KM = 111.2; LC0 = np.cos(np.radians(43.0)); PX = lambda lo: (np.asarray(lo, float) - 16) * KM * LC0; PY = lambda la: (np.asarray(la, float) - 43) * KM
@lru_cache(None)
def adria():
    """Relief of the land as a flat picture, and the wet cells of the sea at 0.025 degrees."""
    lo, la = np.meshgrid(np.arange(9, 22.5, .0125), np.arange(47.6, 38.4, -.0125)); D_, n, ox, oy = dem("adria"); mx = ((lo + 180) / 360 * n - ox).astype(np.float32); my = ((1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n - oy).astype(np.float32); h = cv2.GaussianBlur(cv2.remap(D_, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (0, 0), .7)
    m = np.zeros(h.shape, np.uint8)
    for r in rings("ne_10m_land"):
        x, y = (r[:, 0] - 9) / .0125, (47.6 - r[:, 1]) / .0125
        if x.max() < 0 or x.min() > h.shape[1] or y.max() < 0 or y.min() > h.shape[0]: continue
        cv2.fillPoly(m, [np.round(np.stack([np.clip(x, -20000, 20000), np.clip(y, -20000, 20000)], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    ld = m.astype(np.float32)[..., None] / 255; L = h * ld[..., 0]; gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(L, cv2.CV_32F, 0, 1) / 8; sh = np.clip(.62 - (gx + gy) * .0042, .18, 1.35)[..., None]; hi = np.clip(h / 2300, 0, 1)[..., None]
    c = (np.array((74, 78, 132), np.float32) * (1 - hi) + np.array((196, 182, 206), np.float32) * hi) * sh; sea = np.array((10, 16, 44), np.float32); a = c * ld + sea * (1 - ld); wet = X_["wet"]; H_, W_ = wet.shape; big_ = cv2.resize(wet.astype(np.float32), (W_ * 2, H_ * 2), interpolation=cv2.INTER_LINEAR) > .42
    LO, LA = 12 + (np.arange(W_ * 2) + .5) * .025, 45.9 - (np.arange(H_ * 2) + .5) * .025; land = m[np.clip(((47.6 - LA) / .0125).astype(int), 0, m.shape[0] - 1)][:, np.clip(((LO - 9) / .0125).astype(int), 0, m.shape[1] - 1)] > 120; w2 = big_.astype(np.uint8); w2[np.ix_(LA > 44.45, LO > 14.3)] = 0; w2[np.ix_(LA > 44.75, LO > 13.98)] = 0; w2 = cv2.dilate(w2, np.ones((5, 5))) * (~land); w2[LA < 40.05] = 0; w2[np.ix_(LA > 44.1, LO > 14.62)] = 0; w2[np.ix_(LA > 44.4, LO > 14.3)] = 0; w2[np.ix_(LA > 44.75, LO > 14.02)] = 0; k, lb = cv2.connectedComponents(w2.astype(np.uint8), connectivity=4); w2 = lb == lb[np.argmin(abs(LA - 43)), np.argmin(abs(LO - 15.5))]
    ny, nx = w2.shape; pw = np.pad(w2, 1); vx, vy = np.meshgrid(np.arange(nx + 1.0), np.arange(ny + 1.0)); hz = pw[:-1, 1:-1] != pw[1:, 1:-1]; vt = pw[1:-1, :-1] != pw[1:-1, 1:]        # smooth the stepped shoreline
    for _ in range(8):
        sx, sy, k = np.zeros_like(vx), np.zeros_like(vx), np.zeros_like(vx)
        for q, dst in ((vx, sx), (vy, sy)): dst[:, :-1] += hz * q[:, 1:]; dst[:, 1:] += hz * q[:, :-1]; dst[:-1] += vt * q[1:]; dst[1:] += vt * q[:-1]
        k[:, :-1] += hz; k[:, 1:] += hz; k[:-1] += vt; k[1:] += vt; m_ = k > 0; vx = np.where(m_, .4 * vx + .6 * sx / np.maximum(k, 1), vx); vy = np.where(m_, .4 * vy + .6 * sy / np.maximum(k, 1), vy)
    D["mesh"] = (PX(12 + vx * .025), PY(45.9 - vy * .025)); return np.clip(a, 0, 255).astype(np.uint8), w2, LO, LA
def sea(k, h):
    a = X_["dec"] if k == "dec" else X_["rel"]
    if k not in D: D[k] = X_[k].astype(np.float32) / 10
    a = D[k]; i = int(np.clip(h * 2, 0, len(a) - 2)); u = float(np.clip(h * 2 - i, 0, 1)); f = a[i] * (1 - u) + a[i + 1] * u; w = X_["wet"].astype(np.float32); s = 2.2; f = cv2.GaussianBlur(f * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), .02); return cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
SL = ramp([(-30, (72, 52, 176), 1), (-12, (52, 92, 220), 1), (0, (44, 150, 226), 1), (12, (70, 208, 216), 1), (24, (166, 238, 190), 1), (36, (255, 218, 120), 1), (48, (255, 146, 92), 1), (58, (250, 90, 110), 1)]); EXG = 2.1; SL2 = ramp([(-18, (92, 60, 200), 1), (-9, (52, 104, 232), 1), (0, (50, 180, 222), 1), (9, (150, 234, 190), 1), (18, (255, 214, 116), 1), (30, (255, 130, 96), 1)])
def solid(im, c, eta, SL=SL):
    tex, wet, LO, LA = adria(); bg(im, (16, 16, 50), (44, 38, 92)); A = np.array([[.0125 * KM * LC0, 0, PX(9)], [0, -.0125 * KM, PY(47.6)], [0, 0, 1.0]]); g = cv2.warpPerspective(tex, c.ground() @ A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 56)).astype(np.float32); fg = np.clip((c.fog() - 1.25) / 1.1, 0, 1)[:, None, None]; im[:] = g * (1 - fg) + im * fg
    z = (eta + 16) * EXG; ny, nx = wet.shape; gx, gy = D["mesh"]; zc = cv2.resize(np.pad(z, 1, "edge"), None, fx=1, fy=1); zc = .25 * (zc[:-1, :-1] + zc[1:, :-1] + zc[:-1, 1:] + zc[1:, 1:]); zc = np.maximum(zc, 2); p, dd = c(gx, gy, zc); b, _ = c(gx, gy, 0.)
    col = SL(eta.astype(np.float32))[0]; sy, sx = np.gradient(cv2.GaussianBlur(z, (0, 0), 1.5)); lx = np.clip(1 + (sx * .16 - sy * .16), .72, 1.35)[..., None]; iso = isolines(eta.astype(np.float32), 10, 1.0)[..., None]; col = np.clip(col * lx * (1 - .0 * iso) + 70 * iso, 0, 255); P8, B8 = np.round(p * 8).astype(np.int32), np.round(b * 8).astype(np.int32); Q = im.astype(np.uint8); j, i = np.where(wet); o = np.argsort(-dd[j, i], kind="stable"); r = c.r; nb = ((0, 1), (1, 0), (0, -1), (-1, 0)); ed = {(0, 1): ((0, 1), (1, 1)), (1, 0): ((1, 1), (1, 0)), (0, -1): ((1, 0), (0, 0)), (-1, 0): ((0, 0), (0, 1))}
    for q in o:
        y, x = int(j[q]), int(i[q]); cc = col[y, x]; cv2.fillConvexPoly(Q, np.array([P8[y, x], P8[y, x + 1], P8[y + 1, x + 1], P8[y + 1, x]]), (float(cc[0]), float(cc[1]), float(cc[2])), cv2.LINE_8, 3)
        for d in nb:
            Y, X = y + d[0], x + d[1]
            if 0 <= Y < ny and 0 <= X < nx and wet[Y, X]: continue
            (a0, a1), (b0_, b1_) = ed[d]; u, v = (y + a0, x + a1), (y + b0_, x + b1_)
            if (p[v][0] - p[u][0]) * (1 if True else 0) < 0: cv2.fillConvexPoly(Q, np.array([P8[u], P8[v], B8[v], B8[u]]), (float(cc[0]) * .42 + 6, float(cc[1]) * .42 + 10, float(cc[2]) * .48 + 26), cv2.LINE_8, 3)
    B = Q.astype(np.float32); m = cv2.GaussianBlur((np.abs(B - im).max(2) > 1).astype(np.float32), (0, 0), .8)[..., None]; im[:] = B; im += cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(B - 140, 0, 255), (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6), (W, H)) * .25; return z
def lift(eta, lo, la): _, w, LO, LA = adria(); y, x = np.argmin(abs(LA - la)), np.argmin(abs(LO - lo)); return float(eta[y, x])
def post(im, c, eta, lo, la, name, val, a, up=62, col=IVORY, size=62, sub=None):
    if a <= .004: return
    z = max((lift(eta, lo, la) + 16) * EXG, 2); p0, _ = c(PX(lo), PY(la), z); p1, _ = c(PX(lo), PY(la), z + up); line(im, [p0, p1], IVORY, 3, a * INKA[0], 4); dot(im, p0, 8, IVORY, a * INKA[0], glow=10); text(im, (p1[0], p1[1] - size * (1.05 if val else .1) - 34), name, "semi", 32, IVORY, a, "m", shadow=.95)
    if val: text(im, (p1[0], p1[1] - size * 1.12), val, "serif", size, col, a, "m", shadow=.95)
STN = (("Venice", 12.72, 45.27, "VE19"), ("Ancona", 13.72, 43.72, "AN15"), ("Otranto", 18.62, 40.25, "OT15"))
def gz(k, h): a = Z["res_" + k]; i = h * 6; j = int(np.clip(i, 0, len(a) - 2)); return float(a[j] * (1 - (i - j)) + a[j + 1] * (i - j)) / 10
def ACAM(t, s, e, k): return path_km(k)(t)
def path_km(keys): k = np.array(keys, float); k[:, 3] = np.log(k[:, 3]); fn = PchipInterpolator(k[:, 0], k[:, 1:], axis=0); return lambda t: (lambda v: Cam(v[0], v[1], np.exp(v[2]), v[3], v[4], .5, .585))(fn(np.clip(t, k[0, 0], k[-1, 0])))
def s_tilt(im, t, f):
    s = SC["tilt"]; a, e = s["start"], s["end"]; t2, t3 = b0("tilt2"), b0("tilt3"); c = path_km([(a - 1, 10, 30, .66, -14, 30), (a + 7, 10, 10, .60, -30, 50), (t2, 0, -10, .57, -44, 62), (cue("tilt2", "venice"), -30, 50, .58, -50, 64), (t3 + 2, -120, 130, .50, -46, 62), (e + 1, -170, 170, .42, -36, 60)])(t)
    h = float(np.interp(t, [a, t2, cue("tilt2", "tips") + .6, cue("tilt2", "venice"), e], [2, 14.5, 32, 36.3, 37.2])); eta = sea("dec", h); solid(im, c, eta); title(im, t, a, "The Adriatic, rebuilt from real wind and real tide gauges", "The whole sea, tipped", t3 + 1.2)
    q = fade(t, cue("tilt1", "pinned") - .4, t2 + 1.0)
    for lo, la in ((12.72, 45.27), (12.55, 44.4), (13.72, 43.72), (14.05, 42.95), (16.3, 42.0), (18.62, 40.25)): post(im, c, eta, lo, la, "", "", q, 40)
    for nm, lo, la, k, w, kk in (STN[2] + ("heel|south|lower", 0), STN[1] + ("ancona", 0), STN[0] + ("venice", 0)): v = gz(k, 24 + h); post(im, c, eta, lo, la, nm, f"{v:+.0f} cm".replace("-", "−"), fade(t, cue("tilt2", w) - .3, t3 + (1.2 if nm != "Venice" else 99)), 44 if nm == "Venice" else 70, YELLOW if nm == "Venice" else IVORY, 84 if nm == "Venice" else 66)
    q = fade(t, cue("tilt3", "half", 1) - .3); big(im, t, (W - 80, 110), "50 cm", 200, YELLOW, fade(t, cue("tilt3", "half") - .3), "r"); text(im, (W - 88, 330), "when your front door is only\nabout a metre above the sea", "semi", 38, IVORY, fade(t, cue("tilt3", "metre", 1) - .5), "r", shadow=.95)
    key(im, SL.stops, 1420, 1000, 420, [(-20, "−20"), (0, "0"), (20, "20"), (40, "40 cm")], "Sea height, the moon's tide taken out", fade(t, a + 2)); frame_text(im, "Under the Jet's own model, matched to gauges: ISPRA, IOC/UNESCO. Wind: ECMWF. Heights exaggerated", clock(24 + h))
def s_slosh(im, t, f):
    s = SC["slosh"]; a, e = s["start"], s["end"]; c = path_km([(a - 1, 0, -20, .60, -52, 64), (a + 8, 0, -10, .56, -44, 60), (e + 1, 0, 0, .58, -30, 56)])(t); t0 = cue("slosh1", "drops"); h = float(np.interp(t, [a - 1, t0, e + 1], [1.5, 4.5, 4.5 + 2.35 * (e + 1 - t0)])); eta = sea("rel", h); solid(im, c, eta, SL2)
    title(im, t, a, "Our model again, with the wind switched off", "The slosh"); R = D.setdefault("relv", np.array([lift(sea("rel", q / 2), 12.72, 45.27) for q in range(len(X_["rel"]))])); v = float(np.interp(h * 2, np.arange(len(R)), R)); post(im, c, eta, 12.72, 45.27, "Venice", f"{v:+.0f} cm".replace("-", "−"), fade(t, a + 1), 70, YELLOW, 84)
    x0, x1, y0 = 1130, 1840, 250; q = fade(t, a + 1.2); hh = np.arange(0, 60, .25); X = lambda h_: x0 + (h_ - 0) / 60 * (x1 - x0); Y = lambda v_: y0 - v_ * 1.9; line(im, [(x0, y0), (x1, y0)], IVORY, 2, q * .35 * INKA[0]); line(im, [(X(q_), Y(np.interp(q_ * 2, np.arange(len(R)), R))) for q_ in hh if q_ <= h], TEAL, 5, q * INKA[0], 10); dot(im, (X(min(h, 60)), Y(v)), 9, IVORY, q * INKA[0], glow=12); text(im, (x0, 108), "Sea height at Venice", "semi", 27, IVORY, q, shadow=.95)
    pk = [i / 2 for i in range(12, len(R) - 1) if R[i] > R[i - 1] and R[i] >= R[i + 1] and R[i] > 5][:2]; k = fade(t, cue("slosh2", "22|twenty") - .4)
    if len(pk) > 1: line(im, [(X(pk[0]), y0 + 60), (X(pk[1]), y0 + 60)], YELLOW, 4, k * INKA[0], 6); [line(im, [(X(q_), y0 + 46), (X(q_), y0 + 74)], YELLOW, 4, k * INKA[0]) for q_ in pk]; text(im, ((X(pk[0]) + X(pk[1])) / 2, y0 + 76), "22 hours", "serif", 76, YELLOW, k, "m", shadow=.95)
    key(im, SL2.stops, 1420, 1000, 420, [(-15, "−15"), (0, "0"), (15, "15"), (28, "cm")], "Sea height", fade(t, a + 2)); frame_text(im, "Under the Jet's own model of the Adriatic. Heights exaggerated")

def s_y1966(im, t, f):
    s = SC["y1966"]; v = view("n66", 14.6, 42.7, .98, demname="adria"); h = float(np.interp(t, [s["start"] - .8, cue("big1", "blew") - .5, b1("big1"), cue("big2", "194|hundred") + 1.6, s["end"] + .8], [16, 24, 38, 41, 43])); im[:] = v.base * .9; fl = flow("n66", v, 4200, 21, .17, .945); fx = np.clip(np.minimum(np.minimum(v.lon - SEXT[0], SEXT[1] - v.lon), np.minimum(v.lat - SEXT[2], SEXT[3] - v.lat)) / 1.2, 0, 1); wind(im, v, at("su", h), at("sv", h), SEXT, f, fl, 1., (1 - .7 * v.land) * fx)
    z = v.sample(cv2.GaussianBlur(at("sp", h), (0, 0), .8), SEXT); wash(im, np.array((240, 244, 255), np.float32), isolines(z, 4, 1.7, 2) * .4 * fx); im += v.coast[..., None] * 60; zz = 1.02 + .20 * glide(t, s["start"], s["end"]); v.shoot(im, zz, 14.2, 43.2, (.42, .5)); title(im, t, s["start"], "The storm of 4 November 1966", "When it all lined up"); x, y, _ = v.fwd(12.33, 45.44); V = np.array((float(x), float(y))); note(im, V, V + (170, -70), "Venice", fade(t, s["start"] + 1.4), IVORY, 46)
    a = fade(t, s["start"] + 1.6); lv = float(np.interp(t, [cue("big1", "tide"), cue("big1", "out") + .3, cue("big1", "then"), cue("big1", "arrived"), b0("big2"), cue("big2", "194|hundred") + 1.6], [60, 127, 118, 150, 160, 194])); gauge(im, 1640, 200, 900, lv, 240, a, [(110, "", s["start"] + 2)], t); text(im, (1720, 905), "", "semi", 24)
    q = fade(t, cue("big2", "highest") - .3); text(im, (W - 80, 130), "The highest ever measured", "semi", 38, YELLOW, q, "r", shadow=.95); q = fade(t, cue("big2", "low") - .4); big(im, t, (62, 600), "The peak came at low tide", 74, IVORY, q); q = fade(t, cue("big2", "30|thirty") - .6); big(im, t, (62, 680), "+30 cm", 210, CORAL, q); text(im, (74, 906), "if it had come a few hours earlier", "semi", 32, IVORY, q, shadow=.95)
    key(im, WIND, 1420, 1000, 420, [(10, "10"), (20, "20"), (30, "30"), (40, "40")], "Wind, mph", fade(t, s["start"] + 1)); hh = int(h); frame_text(im, "Weather: ERA5, Copernicus, via Open-Meteo. Tide: Trincardi and others, 2016; levels between the peaks are illustrative", f"{3 + hh // 24} Nov 1966, {hh % 24:02d}:00 GMT")

# ── a year of water: the gauge as a sea ─────────────────────────────────────────────────────────────
def water(im, x, y, t, base=H, c0=(96, 206, 236), c1=(14, 40, 110), a=1.0, glow=1.0):
    """Everything under a curve filled as water, with a lit surface."""
    X = np.arange(W, dtype=np.float32); y = np.interp(X, x, y).astype(np.float32); y = y + 2.2 * np.sin(X * .021 + t * 1.3) + 1.6 * np.sin(X * .047 - t * 1.9); Y = np.arange(H, dtype=np.float32)[:, None]; m = np.clip(Y - y[None] + .5, 0, 1) * (Y < base); sl = cv2.GaussianBlur(np.minimum(np.hypot(1, np.gradient(y)), 5)[None].astype(np.float32), (0, 0), 9); d = np.clip((Y - np.minimum(cv2.GaussianBlur(y[None], (0, 0), 160), Y.max())) / 620, 0, 1)[..., None] ** .8; col = np.array(c0, np.float32) * (1 - d) + np.array(c1, np.float32) * d; k = (m * a * .93)[..., None]; im[:] = im * (1 - k) + col * k
    g = np.exp(-np.abs(Y - y[None]) / sl / 16) * .5 * glow; im += (255 - im) * (g * a)[..., None] * np.array((.5, .85, 1), np.float32); line(im, np.stack([X[::6], y[::6]], 1), (232, 252, 255), 4, a, 0)
def dusk(im, t, warm=.5): yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((22, 24, 66), np.float32) * (1 - yy) + (np.array((186, 98, 104), np.float32) * warm + np.array((60, 62, 120), np.float32) * (1 - warm)) * yy
def s_y2019(im, t, f):
    s = SC["y2019"]; dusk(im, t, .62); L = Z["s19"] / 10.; hr = np.arange(len(L)) / 6.; a2 = b0("acqua2"); t1, t2 = cue("acqua1", "look") - 1.4, cue("acqua1", "189|hundred")
    h1 = float(np.interp(t, [s["start"] - .8, t1, t2 + .3, a2, cue("acqua2", "three|3") + 2.4, s["end"] + .8], [22, 40, 45.6, 47, 160, 176])); sp = float(np.interp(t, [s["start"], t2, a2 + .6, cue("acqua2", "three|3") + 2, s["end"]], [30, 20, 22, 172, 176])); right = np.interp(t, [s["start"], a2, a2 + 2.5, s["end"]], [.72, .74, .86, .90]); X = lambda h: W * right + (np.asarray(h) - h1) / sp * W * right; Y = lambda v: 975 - np.asarray(v) * 3.2
    on = hr <= h1; xs, ys = X(hr[on]), Y(L[on]); hx = float(X(h1)); xs, ys = np.append(xs, [hx, W]), np.append(ys, [np.interp(h1, hr, L) * -3.2 + 975] * 2)
    for v, lab in ((110, "110: the flood mark"), (140, "140: half the city")): line(im, [(0, Y(v)), (W, Y(v))], CORAL if v == 110 else YELLOW, 3, .8 * fade(t, s["start"] + 1) * INKA[0], 5)
    water(im, xs, ys, t); [text(im, (W - 40, Y(v) - 44), lab, "semi", 28, IVORY, fade(t, s["start"] + 1), "r", shadow=.95) for v, lab in ((110, "110: the flood mark"), (140, "140: half the city"))]; dot(im, (hx, float(Y(np.interp(h1, hr, L)))), 11, IVORY, INKA[0], glow=20)
    for hh, lab in ((45.0, "189"), (56.0, "144"), (105.5, "154"), (156.0, "150")):
        i0 = int((hh - 3) * 6); i = i0 + int(np.argmax(L[i0:i0 + 40])); hp = hr[i]; q = float(ease((h1 - hp + .3) / (2.5 if hh > 50 else .8)))
        if q > 0: x, y = float(X(hp)), float(Y(L[i])); big(im, t, (min(x, W - 200), y - (178 if hh < 50 else 118)), lab, 150 if hh < 50 else 92, YELLOW, q * float(np.clip((x - 60) / 120, 0, 1)), "m")
    for d in range(12, 19):
        x = float(X((d - 11) * 24)); a = float(np.clip((x - 20) / 60, 0, 1)) * (x < hx)
        if 0 < x < W: line(im, [(x, 966), (x, 984)], IVORY, 2, a * .6 * INKA[0]); text(im, (x + 10, 958), f"{d} Nov", "sans", 26, IVORY, a, shadow=.95)
    title(im, t, s["start"], "Tide gauge at the Lido, every ten minutes", "The night of 12 November 2019", a2 + .2, 80); title(im, t, a2, "Tide gauge at the Lido, every ten minutes", "Four floods in five days", None, 80); q = fade(t, cue("acqua2", "gates") - .3); text(im, (W - 70, 150), "The gates lay unfinished on the sea bed", "semi", 38, YELLOW, q, "r", shadow=.95); frame_text(im, "Gauge: ISPRA, IOC/UNESCO. Official peaks at the city gauge: ISPRA, City of Venice")

# ── the gates ───────────────────────────────────────────────────────────────────────────────────────
G0 = b0("gate2") - .95; CLIP = {}
def clip(i):
    if "cap" not in CLIP or CLIP["i"] >= i or i - CLIP["i"] > 90:
        CLIP["cap"] = cv2.VideoCapture(f"{HERE}/sat/gates.mp4"); CLIP["i"] = -1
        if not CLIP["cap"].isOpened(): return None
    while CLIP["i"] < i:
        ok, a = CLIP["cap"].read(); CLIP["i"] += 1
        if not ok: break
        CLIP["a"] = a
    return CLIP["a"][..., ::-1].astype(np.float32)
@lru_cache(2)
def clipc(i): return clip(i)
BR = int((10445 / FPS - G0) * FPS + .01)      # the clip frame where the camera breaks the surface
@lru_cache(1)
def breach():
    v = cv2.VideoCapture(f"{HERE}/sat/gates.mp4"); D = {}
    for i in range(BR + 14):
        if not v.grab(): break
        if i >= BR - 14: D[i] = v.retrieve()[1][..., ::-1].astype(np.float32)
    return D
def gateframe(i):
    if not BR - 9 <= i <= BR + 10: return clipc(i)
    D = breach(); w = float(ease((i - BR + 9) / 19)); return D[min(i, BR - 3)] * (1 - w) + D[max(i, BR + 4)] * w
def s_gates(im, t, f):
    s = SC["gates"]; u = float(ease((t - G0 + .1) / 1.0)); m2 = cue("gate1", "mos") - .3
    if u < 1:
        c = path([(s["start"] - 1, 296500, 5033500, 9, 10, 40), (s["start"] + 6, 297600, 5033750, 3.6, 0, 48), (G0 + 1.2, 297850, 5033650, 1.5, -14, 56)])(t); photo(im, c, "dec", (60, 84, 130)); q = fade(t, m2, G0 - .2); big(im, t, (62, 230), "Mosè", 330, IVORY, q); text(im, (76, 566), "Italian for Moses", "semi", 42, YELLOW, fade(t, cue("gate1", "italian") - .3, G0 - .2), shadow=.95)
        for i, g in enumerate(GT[:2]): lay(im, c, g, YELLOW, 6, fade(t, s["start"] + 2.2) * INKA[0], 12, upto=run(t, s["start"] + 2, s["start"] + 4))
        title(im, t, s["start"], "The main gap, at the Lido", "How do they work?", m2 + .1); frame_text(im, "Contains modified Copernicus Sentinel data 2026", a=1 - u)
    if u > 0:
        a = gateframe(int(np.clip((t - G0) * FPS + .01, 0, 959)))
        if a is not None:
            if a.shape[1] != W: a = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
            a = np.clip((a / 255 - .5) * 1.14 + .5, 0, 1); g = a.mean(2, keepdims=True); a = np.clip(g + (a - g) * 1.16, 0, 1) * 255; im[:] = im * (1 - u) + a * u
        text(im, (66, 52), "The gates, drawn in 3D from the published design", "semi", 27, IVORY, u, shadow=.95); e = fade(t, G0 + .8); q = fade(t, cue("gate2", "20|twenty") - .3, b0("gate3") + .4); big(im, t, (62, 86), "20 metres wide", 120, IVORY, q); text(im, (70, 226), "a hollow steel box, full of water", "semi", 38, IVORY, fade(t, cue("gate2", "full") - .3, b0("gate3") + .4), shadow=.95)
        q = fade(t, cue("gate3", "blow") - .3, cue("gate3", "78|seventy") - .2); big(im, t, (62, 86), "Air in, water out", 120, IVORY, q); q = fade(t, cue("gate3", "78|seventy") - .3); big(im, t, (62, 70), "× 78", 230, IVORY, q); text(im, (72, 318), "held up by air", "semi", 42, IVORY, fade(t, cue("gate3", "air", 2) - .4), shadow=.95); frame_text(im, "Illustration: Under the Jet, after the MOSE project's drawings", a=u)

@lru_cache(None)
def blocks():
    """Side colours of everything taller than each level, from the satellite's own map of land, strip, lagoon and sea."""
    m = stepmap().copy(); L = m == 120; k, lb, st, _ = cv2.connectedComponentsWithStats((m <= 120).astype(np.uint8), connectivity=8); small = st[:, 4] < 90; m[small[lb] & (cv2.dilate((m == 240).astype(np.uint8), np.ones((5, 5))) > 0)] = 240; m[small[lb] & (m <= 120)] = 180; k, lb, st, _ = cv2.connectedComponentsWithStats((m == 180).astype(np.uint8), connectivity=4); m[(st[:, 4] < 120)[lb] & (m == 180)] = 60; q = (m == 120) | (m == 60) & (cv2.dilate(L.astype(np.uint8), np.ones((3, 3))) > 0) & L; k, lb, st, _ = cv2.connectedComponentsWithStats(q.astype(np.uint8), connectivity=4); near = np.zeros(k, bool); near[np.unique(lb[cv2.dilate((m == 240).astype(np.uint8), np.ones((7, 7))) > 0])] = True; near &= st[:, 4] > 1500; near[0] = False; m[L] = 60; m[near[lb]] = 120
    e, n, _ = PT["meta"]["feb"]; g = np.zeros(m.shape, np.uint8)
    for q in PT["gates"]: q = np.array(q); q = q.mean(0) + (q - q.mean(0)) * 1.12; cv2.polylines(g, [np.round((q - (e, n)) / (20, -20) * 16).astype(np.int32)], False, 255, 4, cv2.LINE_AA, 4)
    y0, y1, x0, x1 = 500, 2100, 500, 2513; S = lambda k_: cv2.GaussianBlur((k_[y0:y1, x0:x1] * 255).astype(np.uint8), (0, 0), 1.1); M = dict(land=S(m == 60), strip=S(m == 120), sea=S(m == 240), gate=g[y0:y1, x0:x1])
    C = np.zeros(M["sea"].shape + (3,), np.float32)
    for k_, q in (("land", (150, 104, 84)), ("sea", (46, 142, 206)), ("strip", (206, 164, 112)), ("gate", (255, 190, 52))): C = np.where((M[k_] > (127 if k_ != "gate" else 60))[..., None], np.array(q, np.float32), C)
    C = cv2.GaussianBlur(C, (0, 0), 1.5).astype(np.uint8); U = {}
    for q in (("land", "sea", "strip", "gate"), ("sea", "strip", "gate"), ("strip", "gate"), ("gate",)): U[len(q)] = np.dstack([C, np.minimum(sum(M[k_].astype(np.int32) for k_ in q), 255).astype(np.uint8)])
    return M, U, np.array([[20, 0, e + 20 * x0 + 10], [0, -20, n - 20 * y0 - 10], [0, 0, 1.0]])
ZX = 6.5
@lru_cache(None)
def shore():
    M, _, A = blocks(); m = (cv2.GaussianBlur(np.maximum(M["sea"], 0), (0, 0), 2.0) > 127).astype(np.uint8); c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); h, w = m.shape; ok = (c[:, 0] > 2) & (c[:, 0] < w - 3) & (c[:, 1] > 2) & (c[:, 1] < h - 3); k = np.where(~ok)[0]; c = np.roll(c, -k[-1] - 1, 0) if len(k) else c; ok = np.roll(ok, -k[-1] - 1) if len(k) else ok
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])); a, b = max(zip(e[::2], e[1::2]), key=lambda q: q[1] - q[0]); q = c[a:b]; q = np.stack([np.convolve(q[:, i], np.ones(9) / 9, "valid") for i in (0, 1)], 1)[::3]; return q @ A[:2, :2].T + A[:2, 2]
def s_y2022(im, t, f):
    """The sea and the lagoon at their real levels on either side of the gates, over the real picture."""
    s = SC["y2022"]; L = Z["s22"] / 10.; pk = int(np.argmax(L)); te = cue("test1", "173|reached") + .4; h = float(np.interp(t, [s["start"] - .8, te, s["end"] + .8], [pk / 6 - 6.5, pk / 6, pk / 6 + .3])); lv = float(np.interp(h * 6, np.arange(len(L)), L)); lag = 56 + 4 * run(t, s["start"], te); b2 = b0("test2")
    c = path([(s["start"] - 1, 300500, 5031500, 11, -22, 50), (te, 299000, 5033000, 7.6, -44, 58), (b2 + 2.2, 296800, 5034300, 6.6, -70, 58), (s["end"] + 1, 296000, 5034500, 6.0, -88, 58)])(t); photo(im, c, "feb", (58, 66, 120)); M, U, A = blocks(); fogm = (1 - np.clip((c.fog() - 1.5) / 4.5, 0, 1)[:, None] ** 1.1)[..., None].astype(np.float32); hts = [("land", 78.), ("sea", lv), ("strip", 196.), ("gate", 206.)]; step = 3.4; z = lag + step; done = 0; b8 = np.clip(im, 0, 255).astype(np.uint8); lut = np.clip((np.arange(256) / 255 - .5) * 3 + .5, 0, 1).astype(np.float32); fg = fogm[..., 0] * np.ones((1, W), np.float32)
    while done < 4:
        if hts[done][1] < z:
            k, zz = hts[done]; m = cv2.warpPerspective(M[k], c.ground((zz - lag) * ZX) @ A, (W, H), flags=cv2.INTER_LINEAR); m = lut[m] * fg if k != "gate" else m.astype(np.float32) / 255 * fg
            if k == "gate": q = np.full_like(b8, (255, 226, 140))
            else: q = np.zeros_like(b8); photo_at(q, c, "feb", (zz - lag) * ZX); q = np.clip(q * 1.12 + np.array((0, 14, 24)), 0, 255).astype(np.uint8) if k == "sea" else q
            b8 = cv2.blendLinear(b8, q, 1 - m, m); done += 1; continue
        q = cv2.warpPerspective(U[4 - done], c.ground((z - lag) * ZX) @ A, (W, H), flags=cv2.INTER_LINEAR); m = cv2.multiply(cv2.LUT(cv2.extractChannel(q, 3), lut), fg); q = cv2.convertScaleAbs(cv2.cvtColor(q, cv2.COLOR_RGBA2RGB), alpha=.42 + .55 * (z - lag) / 145); b8 = cv2.blendLinear(b8, q, 1 - m, m); z += step
    im[:] = b8
    q = fade(t, cue("test1", "line") - .5, b2 + 1.5); g = shore(); p, dd = c(g[:, 0], g[:, 1], (lv - lag) * ZX); ok = (dd > c.d * .3) & (p[:, 0] > -400) & (p[:, 0] < W + 400) & (p[:, 1] > -400) & (p[:, 1] < H + 400); e_ = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    if q > .004:
        for a_, b_ in zip(e_[::2], e_[1::2]):
            if b_ - a_ > 3: line(im, p[a_:b_], (236, 252, 255), 5, q * INKA[0], 12, upto=run(t, cue("test1", "line") - .5, cue("test1", "line") + 1.4))
    im *= 1 - SHADE; title(im, t, s["start"], "22 November 2022, heights hugely exaggerated", "The day it had to work"); up = lambda v: (v - lag) * ZX
    def tag(x, y, v, num, lab, a, col=IVORY, size=120, dx=0): p, _ = c(x, y, up(v)); p1 = p + (dx, -90); line(im, [p, p1], IVORY, 3, a * INKA[0]); dot(im, p, 7, IVORY, a * INKA[0], glow=8); big(im, t, (p1[0], p1[1] - size - 52), num, size, col, a, "m"); text(im, (p1[0], p1[1] - 40), lab, "semi", 30, IVORY, a, "m", shadow=.95)
    tag(300300, 5030900, lv, f"{lv:.0f} cm", "the sea at the gates", fade(t, s["start"] + 1.4, b2 + 1.2)); tag(297200, 5030300, lv, f"{lv:.0f} cm", "the sea", fade(t, b2 + 2.2)); q = fade(t, te + .3, b2 + .6); text(im, (66, 206), "173 out in open water:\nthe third highest on record", "semi", 36, YELLOW, q, shadow=.95); tag(VEN[0] + 1200, VEN[1] - 900, lag, "About 60 cm", "in Venice, at the same time", fade(t, cue("test2", "60|sixty") - .3), YELLOW, 130)
    d_ = 21 + int(h // 24); frame_text(im, "Contains modified Copernicus Sentinel data. Sea: Lido gauge, ISPRA and IOC/UNESCO. Inside Venice: ISPRA", f"{d_} Nov 2022, {int(h % 24):02d}:{int(h * 60 % 60) // 10 * 10:02d} GMT")

# ── every time the gates went up ────────────────────────────────────────────────────────────────────
CN = [(2020, 13, None), (2021, 20, ("20|twenty", 0)), (2022, 11, ("11|eleven", 0)), (2023, 25, ("25|twenty", 0)), (2024, 28, ("28|twenty", 0)), (2025, 27, ("27|twenty", 0)), (2026, 45, ("45|forty", 0))]
LIFT = sorted(PT["lifts"])
def s_count(im, t, f):
    s = SC["count"]; a, e = s["start"], s["end"]; b2, b3 = b0("cnt2"), b0("cnt3"); bg(im, (10, 12, 40), (40, 36, 88))
    if t < b2 + 1.0:
        INK0 = INKA[0]; k = float(1 - ease((t - b2 + .2) / 1.0)); v = [PchipInterpolator([a - 1, a + 7, cue("cnt1", "45|forty") - 1, b2 + 1], q)(t) for q in ([-26, -14, -7, 0], [79, 78, 80, 81], [13.4, 12.2, 13.2, 12.8])]; c = Cam(.2, 0, v[2] / F_, v[0], v[1], .5, .84); Q = im.astype(np.uint8); G = [c(x, y, 0.)[0] for x, y in ((-5.2, -1.2), (5.6, -1.2), (5.6, 1.4), (-5.2, 1.4))]; cv2.fillPoly(Q, [np.round(np.array(G) * 8).astype(np.int32)], (26, 40, 92), cv2.LINE_AA, 3); lab = []
        cu = [a + 5.0] + [cue("cnt1", w[0], w[1]) - .5 if w else 0 for _, _, w in CN[1:]]
        for j, (yr, n, w) in enumerate(CN):
            x = (j - 3) * 1.45 + .2; hot = yr == 2026
            for i in range(n):
                q = float(np.clip((t - cu[j] - i * (1.5 if hot else .8) / n) / .45, 0, 1))
                if q <= 0: continue
                z0 = i * .079 + (1 - q) ** 2 * 1.6; w_, d_, h_ = .52, .42, .06; col = np.array((255, 196, 66) if hot else (236, 170, 70), float) * (.72 + .28 * i / max(n, 1)) if hot or True else 0; col = col if hot else np.array((86, 152, 232.)) * (.7 + .3 * i / n)
                cn = [(x - w_, -d_), (x + w_, -d_), (x + w_, d_), (x - w_, d_)]; lo = [c(p[0], p[1], z0)[0] for p in cn]; hi = [c(p[0], p[1], z0 + h_)[0] for p in cn]; fx = lambda L_: np.round(np.array(L_) * 8).astype(np.int32)
                sd = (1, 2) if c.r < 0 else (3, 0); cv2.fillConvexPoly(Q, fx([lo[sd[0]], lo[sd[1]], hi[sd[1]], hi[sd[0]]]), tuple(col * .42), cv2.LINE_AA, 3); cv2.fillConvexPoly(Q, fx([lo[0], lo[1], hi[1], hi[0]]), tuple(col * .82), cv2.LINE_AA, 3); cv2.fillConvexPoly(Q, fx(hi), tuple(np.minimum(col * 1.18, 255)), cv2.LINE_AA, 3)
            lab.append((yr, n, x, cu[j], hot))
        im[:] = im * (1 - k) + Q * k; im += cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(im - 150, 0, 255), (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 7), (W, H)) * .5; INKA[0] = INK0 * k
        for yr, n, x, q0, hot in lab: p, _ = c(x, -.42, n * .079 + .1); q = fade(t, q0 + .5); big(im, t, (p[0], p[1] - (190 if hot else 110)), str(n), 170 if hot else 92, YELLOW if hot else IVORY, q, "m"); p, _ = c(x, -.75, 0.); text(im, (p[0], p[1] + 8), str(yr), "semi", 32, IVORY, fade(t, a + 2), "m", shadow=.95)
        p0, _ = c(-5.0, -.44, 5 * .079); p1, _ = c(5.4, -.44, 5 * .079); q = fade(t, a + 1.6); line(im, [p0, p1], TEAL, 4, q * INKA[0], 8); text(im, (p1[0] - 10, p1[1] - 78), "The plan:\n2 to 5 a year", "semi", 28, TEAL, q, "l", shadow=.95); p, _ = c(CN[0][0] * 0 - 4.15, -.42, 13 * .079 + .1); text(im, (p[0], p[1] - 146), "from October", "sans", 24, MUTED, fade(t, a + 6), "m"); title(im, t, a, "Times the gates have been raised", "Built for five"); INKA[0] = INK0
    if t > b2 - .2:
        k = fade(t, b2 + .3, b3 - .1, .8); tv, tl = cue("cnt2", "venice") - .3, cue("cnt2", "220|two") - .4; n1, n2 = 221 * run(t, tl, tl + 2.2), 169 * run(t, tv, tv + 1.8); px = 33.0; x0, yb = 100, 900; title(im, t, b2, "Closures since each barrier opened", "Venice against London", b3 - .1)
        for n, yrs, xx, col, nm, ny, tt in ((n1, 43, x0, (108, 170, 240), "Thames Barrier", 5.14, tl), (n2, 6.2, x0 + 43 * px + 64, YELLOW, "Venice", 27, tv)):
            q = fade(t, tt - .2) * k; line(im, [(xx, yb + 12), (xx + yrs * px, yb + 12)], IVORY, 4, q * INKA[0]); text(im, (xx + yrs * px / 2, yb + 24), f"{'43 years' if yrs > 9 else '6 years'}", "semi", 32, IVORY, q, "m", shadow=.95); per = int(np.ceil((221 if yrs > 9 else 169) / (43 if yrs > 9 else 6))); cols = 43 if yrs > 9 else 6; pts = [(xx + (i % cols + .5) * (yrs * px / cols), yb - 12 - (i // cols) * 25) for i in range(int(n))]
            if pts: shape(im, lambda M: [cv2.circle(M, tuple(P([p])[0]), 9 * 16, 255, -1, cv2.LINE_AA, 4) for p in pts] and None, col, k * INKA[0], 6)
            wv = x0 + ((t - b2) * 420) % 2100 - 120
            for p in pts:
                g_ = float(np.exp(-((p[0] - wv) / 90) ** 2))
                if g_ > .06: dot(im, p, 10, IVORY, .75 * g_ * k * INKA[0], glow=5)
            top = yb - 12 - (int(n) // cols) * 25; text(im, (xx + yrs * px / 2, top - 236 if yrs > 9 else top - 0), "", "sans", 20)
            if yrs > 9: big(im, t, (xx + 10, 420), f"{n:.0f}", 220, col, q); text(im, (xx + 24, 640), nm, "semi", 38, IVORY, q, shadow=.95)
            else: big(im, t, (xx - 40, 420), f"{n:.0f}", 220, col, q, "r"); text(im, (xx - 48, 640), nm, "semi", 38, IVORY, q, "r", shadow=.95)
        if k > .3: frame_text(im, "Thames: Environment Agency, to 17 Nov 2025. Venice: lagoon authority, to 22 Dec 2026. Spread evenly across the years", a=k)
    else: frame_text(im, "Lagoon authority register, to 22 December 2026. Some lifts closed only one or two of the gaps")
    if t > b3 - .6:
        k = fade(t, b3 - .1); import datetime as dt; d0 = dt.date(2023, 9, 1); X = lambda d: 150 + (d - d0).days / 1210 * 1560; Y = lambda v: 880 - (v - 80) * 8.6; title(im, t, b3 - .4, "Each lift, and how high the sea then reached", "A smaller tide will do"); tc = cue("cnt3", "2024|twenty"); q = fade(t, tc - .3); xc = X(dt.date(2024, 10, 1)); line(im, [(150, Y(110)), (1780, Y(110))], CORAL, 3, k * .9 * INKA[0], 5); text(im, (1790, Y(110) - 20), "110", "semi", 30, CORAL, k, shadow=.95)
        line(im, [(xc, 250), (xc, 890)], YELLOW, 3, q * INKA[0], 5, upto=q); text(im, (xc + 16, 250), "October 2024:\nthe trigger drops to 110", "semi", 30, YELLOW, q, shadow=.95); tn = cue("cnt3", "flood") - .6
        for i, (d, _, part, v) in enumerate(LIFT):
            d = dt.date.fromisoformat(d)
            if d < d0: continue
            x, y = X(d), Y(v); q = float(ease((t - b3 - .2 - (x - 150) / 1560 * 3.2) / .5)); lowt = v < 110; w = fade(t, tn) if not lowt else 0; col = mix((255, 206, 96), (96, 226, 220), float(lowt)); r = 10 + (4 * fade(t, tn) if lowt else 0) + 3.2 * np.sin(t * 2.1 - x * .011) * float(ease((t - b3 - 2) / 2))
            if q > 0: line(im, [(x, 888), (x, 888 + (y - 888) * q)], col, 2, .28 * (1 - .7 * w) * INKA[0]); dot(im, (x, 888 + (y - 888) * q), r, col, (1 - .6 * w) * INKA[0], glow=7)
        text(im, (900, 905), "", "sans", 20); q = fade(t, tn + .3); text(im, (1000, 770), "", "sans", 20); big(im, t, (1090, 246), "Lifted, but the sea stayed under 110", 56, TEAL, q)
        for y_ in (2024, 2025, 2026): x = X(dt.date(y_, 1, 1)); line(im, [(x, 886), (x, 902)], IVORY, 2, k * .7 * INKA[0]); text(im, (x + 170, 908), str(y_), "sans", 28, IVORY, k, "m")
        frame_text(im, "Highest sea at the Lido during each lift, cm: lagoon authority register, 163 lifts with full details", a=k)

def s_feb(im, t, f):
    s = SC["feb"]; a, e = s["start"], s["end"]; r2 = cue("feb1", "here|so") ; b2 = b0("feb2"); c = path([(a - 1, 299500, 5020500, 27, -16, 46), (r2 + .4, 298300, 5031500, 13, -8, 42), (cue("feb1", "two") + .4, 297750, 5033750, 3.1, 4, 34), (b1("feb1") - .5, 295300, 5033900, 6.2, 12, 44), (b2 + 4, 299500, 5029500, 14, 20, 50), (e + 1, 304500, 5020500, 26, 30, 54)])(t); photo(im, c, "feb", (86, 122, 160))
    title(im, t, a, "Sunday 1 February 2026, 10:18 GMT", "Caught in daylight", cue("feb1", "city") - .7); q = fade(t, cue("feb1", "two") - .2, b1("feb1") + .3)
    for i, g in enumerate(GT[:2]): m = g.mean(0); p, _ = c(*m); note(im, p, p + ((190, -170) if i == 0 else (240, 150)), ("Gates up", "Gates up")[i], q, YELLOW, 46)
    p, _ = c(*VEN); note(im, p, p + (190, -190), "Venice, dry", fade(t, cue("feb1", "city") - .3, b2 + 2), IVORY, 56); q = fade(t, cue("feb1", "30|thirty") - .3, r2 + 1.2); big(im, t, (W - 80, 90), "30 lifts", 210, YELLOW, q, "r"); text(im, (W - 92, 326), "in 24 days", "semi", 44, IVORY, q, "r", shadow=.95)
    q = fade(t, b2 + .6); L = Z["feb"] / 10.; ok = L > -500; x0, x1, y0 = 80, 1840, 930; X = lambda i: x0 + i / (26 * 144) * (x1 - x0); Y = lambda v: y0 - v * 1.7; up = run(t, b2 + .4, b1("feb2") - 1.5)
    if q > 0:
        g = np.clip((np.arange(H) - 620) / 260, 0, 1)[:, None, None] * .62 * q; im[:] = im * (1 - g) + np.array((8, 22, 54), np.float32) * g; line(im, [(x0, Y(110)), (x1, Y(110))], CORAL, 3, q * INKA[0], 5); text(im, (x0, Y(110) - 44), "110 cm", "semi", 28, CORAL, q, shadow=.95); idx = np.arange(0, len(L), 3); idx = idx[ok[idx]]; cut = np.where(np.diff(idx) > 30)[0] + 1
        for seg in np.split(idx, cut): seg = seg[seg < up * len(L)]; len(seg) > 2 and line(im, np.stack([X(seg), Y(L[seg])], 1), (186, 244, 255), 4, q * INKA[0], 8)
        for d in (1, 8, 15): x = X((d + 5) * 144); text(im, (x, 946), f"{d} Feb", "sans", 26, IVORY, q, "m", shadow=.95)
        text(im, (x0, 620), "The sea at the gates, tide after tide", "semi", 34, IVORY, q, shadow=.95)
    frame_text(im, "Contains modified Copernicus Sentinel data 2026. Gauge: ISPRA, IOC/UNESCO. Count: La Nuova Venezia")

MS = np.array(PT["msl"], float); FL = {int(k): v for k, v in PT["floods"].items()}; MC = ramp([(-12, (70, 86, 214), 1), (0, (60, 146, 226), 1), (12, (96, 214, 206), 1), (22, (240, 226, 140), 1), (30, (255, 160, 90), 1), (40, (244, 82, 104), 1)])
def s_rise(im, t, f):
    s = SC["rise"]; a, e = s["start"], s["end"]; b2 = b0("rise2"); bg(im, (10, 12, 40), (30, 32, 84)); yr = 1872 + np.arange(len(MS)); u = glide(t, b2 - .6, b2 + 2.6); x0, x1 = 120, 1800; z0 = np.interp(u, [0, 1], [1872, 1946]); X = lambda y: x0 + (np.asarray(y, float) - z0) / (2026 - z0) * (x1 - x0); base = np.interp(u, [0, 1], [800, 930]); sc = np.interp(u, [0, 1], [9.6, 4.4]); Y = lambda v: base - np.asarray(v) * sc; up = float(np.interp(t, [a + .6, a + 7.5], [1872, 2026])); on = yr <= up; tr_ = np.convolve(np.pad(MS, 5, "edge"), np.ones(11) / 11, "valid")
    if on.sum() > 2:
        xs, ys = X(yr[on]), Y(MS[on]); XX = np.arange(max(0, int(xs[0])), min(W, int(xs[-1]) + 1)); yy = np.interp(XX, xs, ys); tt = np.interp(XX, xs, tr_[on]); col = MC(tt.astype(np.float32))[0]; YY = np.arange(H, dtype=np.float32)[:, None]; m = np.clip(YY - yy[None] + .5, 0, 1) * (YY < 960); yt = np.interp(XX, xs, Y(tr_[on]))[None]; dd = np.clip((YY - yt + 60) / (1040 - yt), 0, 1); q = (m * (1 - dd) ** 1.1 * .9)[..., None]; r = im[:, XX[0]:XX[-1] + 1]; r[:] = r * (1 - q) + col[None] * q
        for i in range(0, len(xs) - 1): line(im, [(xs[i], ys[i]), (xs[i + 1], ys[i + 1])], tuple(float(z) for z in np.minimum(MC(np.array([tr_[i]], np.float32))[0][0] * 1.1 + 20, 255)), 4, INKA[0])
        line(im, np.stack([xs, Y(tr_[on])], 1), IVORY, 5, .9 * INKA[0], 12); dot(im, (xs[-1], float(Y(tr_[on][-1]))), 11, IVORY, INKA[0], glow=18)
        if t > a + 7.6 and u < 1:      # a light running up the rising line
            g_ = ((t - a - 7.6) / 4.2) % 1; j = g_ * (len(xs) - 1); dot(im, (float(np.interp(j, np.arange(len(xs)), xs)), float(np.interp(j, np.arange(len(xs)), Y(tr_[on])))), 15, (255, 206, 120), float(np.sin(np.pi * g_)) * (1 - u) * INKA[0], glow=22)
    title(im, t, a, "Average height of the sea at Venice, every year since 1872" if t < b2 else "Each light is a tide over 110 cm", "The slow rise underneath" if t < b2 else "A higher step") if abs(t - b2) > .25 else None
    k = 1 - u; line(im, [(x0, Y(0)), (x1, Y(0))], IVORY, 2, .5 * k * INKA[0]); text(im, (x0 + 14, Y(0) + 84), "Line: the 1897 mark", "semi", 27, IVORY, k * fade(t, a + 1), shadow=.95); q = fade(t, a + 7.2) * k; big(im, t, (X(2025) - 20, float(Y(37)) - 200), "+37 cm", 150, CORAL, q, "r")
    q = fade(t, cue("rise1", "ocean") - .3) * k; text(im, (300, 330), "The ocean, rising", "semi", 44, CORAL, q, shadow=.95); q = fade(t, cue("rise1", "sinking") - .8) * k; text(im, (300, 392), "The city, sinking", "semi", 44, TEAL, q, shadow=.95)
    for y in range(1880, 2021, 20):
        if y >= z0: text(im, (X(y), 966), str(y), "sans", 27, IVORY, .9 * fade(t, a + 1), "m", shadow=.95)
    if u > 0:
        t5, t1 = cue("rise2", "nineteen|1950s|whole"), cue("rise2", "2010s|twenty"); pts = {0: [], 1: [], 2: []}
        for y, n in FL.items():
            if y < 1946: continue
            for i in range(n): q = float(np.clip((t - b2 - 1.4 - (y - 1946) / 80 * (t1 - b2 - 1.2) - i * .035) / .5, 0, 1)); q > 0 and pts[1 if 1950 <= y < 1960 else 2 if 2010 <= y < 2020 else 0].append((float(X(y + .5)), float(Y(tr_[min(y - 1872, len(tr_) - 1)])) - 26 - i * 17 - (1 - q) ** 2 * 420, q))
        for g, col in ((0, (150, 196, 246)), (1, TEAL), (2, YELLOW)):
            if pts[g]: shape(im, lambda M: [cv2.circle(M, tuple(P([(p[0], p[1])])[0]), int(7.5 * 16), 255, -1, cv2.LINE_AA, 4) for p in pts[g]] and None, col, INKA[0] * (.62 if g == 0 else 1), 6 if g else 3)
        for y, n, col, tc in ((1955, 13, TEAL, cue("rise2", "13|thirteen") - .3), (2002, 95, YELLOW, cue("rise2", "95|ninety") - .3)): q = fade(t, tc); big(im, t, (float(X(y)), 230 if n == 95 else 470), str(n), 250 if n == 95 else 170, col, q, "m"); text(im, (float(X(y)), 212 if n == 95 else 440), "in the 2010s" if n == 95 else "in the 1950s", "semi", 34, IVORY, q, "m", shadow=.95)
    frame_text(im, "Sea level: ISPRA, Venice Punta della Salute, 1872 to 2025. Tides over 110 cm: City of Venice")

def s_marsh(im, t, f):
    s = SC["marsh"]; a, e = s["start"], s["end"]; b2 = b0("live2"); br = cue("live1", "breathe"); c = path([(a - 1, 302500, 5024000, 22, -10, 40), (br, 299300, 5031500, 6.4, -4, 32), (b2 - 1.0, 299300, 5031300, 6.8, 6, 34), (b2 + 3.0, 300500, 5043500, 5.0, 14, 46), (cue("live2", "study"), 301800, 5043800, 5.4, 26, 46), (e + 1, 301000, 5040000, 11, 34, 48)])(t); photo(im, c, "dec", (60, 84, 130)); title(im, t, a, "5 December 2026: the tide running out through the gates", "How a lagoon breathes", b2 + .1)
    p, _ = c(299500, 5031300); note(im, p, p + (250, 90), "Lagoon water, breathed out", fade(t, br - .3, b2 - .2), IVORY, 46, "on the falling tide"); title(im, t, b2 + .6, "Salt marsh in the northern lagoon", "The other defence"); q = fade(t, cue("live2", "patches|salt") - .3)
    if q > 0:
        M = np.zeros((H, W), np.uint8); L = []
        for m in PT["marsh"]:
            m = np.array(m); p, dd = c(m[:, 0], m[:, 1])
            if p[:, 0].max() < 0 or p[:, 0].min() > W or p[:, 1].max() < 0 or p[:, 1].min() > H or dd.min() < c.d * .2: continue
            L.append(np.round(p * 8).astype(np.int32))
        for l in L: cv2.fillPoly(M, [l], 255, cv2.LINE_AA, 3)
        dr = float(ease((t - cue("live2", "third") + .4) / 2.0)); g = (.34 + .06 * np.sin(t * 1.6)) * (1 - .55 * dr); fogm = 1 - np.clip((c.fog() - 1.5) / 3, 0, 1)[:, None]; k = M.astype(np.float32) / 255 * fogm; wash(im, np.array((128, 246, 150), np.float32), k * g * q); E2 = np.zeros((H, W), np.uint8); cv2.polylines(E2, L, True, 255, 2, cv2.LINE_AA, 3); screen(im, (190, 255, 190), E2.astype(np.float32) / 255 * .6 * q * fogm)
    q = fade(t, cue("live2", "third") - .4); big(im, t, (W - 80, 90), "−32%", 260, CORAL, q, "r"); text(im, (W - 92, 382), "mud reaching the marshes\nwhen the gates are used", "semi", 36, IVORY, q, "r", shadow=.95); frame_text(im, "Contains modified Copernicus Sentinel data. Marsh: © OpenStreetMap contributors. Study: University of Padua, Nature Water, 2026")

RINGS = np.random.default_rng(5).permutation(365)
def s_future(im, t, f):
    """A year as a ring of gates standing in dark water."""
    s = SC["future"]; a, e = s["start"], s["end"]; bg(im, (8, 10, 34), (30, 30, 78)); c = Cam(0, 0, 5.5 / F_, 0, 62 - 6 * run(t, a, e), .5, .55); rot = (t - a) * 3.2; th = np.radians(np.arange(365) / 365 * 360 + rot); u = run(t, cue("fut1", "250|two") - 1.2, cue("fut1", "250|two") + 1.6); w = .5 + .5 * np.cos((np.arange(365) + 20) / 365 * 2 * np.pi); rank = np.argsort(np.argsort(-(w + RINGS / 365 * .75))); up = np.array([float(ease(np.clip(u * 1.35 - rank[i] / 250 * .35, 0, 1))) if rank[i] < 250 else 0. for i in range(365)]); import datetime as dt; D26 = {(dt.date.fromisoformat(q[0]) - dt.date(2026, 1, 1)).days for q in PT["lifts"] if q[0][:4] == "2026"}; n0 = run(t, a + .6, a + 2.6); now = np.array([float(i in D26 and i / 365 < n0 * 1.01) for i in range(365)]); up = np.maximum(up, now * (1 - u))
    R = 1.62; Q = im.astype(np.uint8); r = [c(np.cos(q) * (R + .16), np.sin(q) * (R + .16), 0.)[0] for q in np.linspace(0, 2 * np.pi, 90)]; cv2.fillPoly(Q, [np.round(np.array(r) * 8).astype(np.int32)], (18, 44, 96), cv2.LINE_AA, 3); r = [c(np.cos(q) * (R - .16), np.sin(q) * (R - .16), 0.)[0] for q in np.linspace(0, 2 * np.pi, 90)]; cv2.fillPoly(Q, [np.round(np.array(r) * 8).astype(np.int32)], (14, 26, 66), cv2.LINE_AA, 3); y = np.sin(th)
    for i in np.argsort(-y):
        q = up[i]; h = .02 + .24 * q; d = np.pi / 365 * .74; col = np.array((66, 104, 176.)) * (1 - q) + np.array((255, 196, 66.)) * q; col = col * (.72 + .34 * (1 - y[i]) / 2); pts = [c(np.cos(th[i] + s_) * R, np.sin(th[i] + s_) * R, z)[0] for s_, z in ((-d, 0), (d, 0), (d, h), (-d, h))]; cv2.fillConvexPoly(Q, np.round(np.array(pts) * 8).astype(np.int32), tuple(float(z) for z in np.minimum(col, 255)), cv2.LINE_AA, 3)
    im[:] = Q; im += cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(im - 130, 0, 255), (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 7), (W, H)) * .7; title(im, t, a, "One gate for each day of the year", "The end of the century"); q = fade(t, a + 1.4, cue("fut1", "250|two") - .7); text(im, (W / 2, 560), "Shut on these days this year", "semi", 42, IVORY, q, "m", shadow=.95); q = fade(t, cue("fut1", "250|two") - .3); big(im, t, (W / 2, 470), f"{250 * u:.0f}", 270, YELLOW, q, "m"); text(im, (W / 2, 752), "days a year shut, if emissions stay very high", "semi", 34, IVORY, q, "m", shadow=.95); q = fade(t, cue("fut1", "dam") - .4); text(im, (W - 80, 120), "A gate, or a dam?", "italic", 92, IVORY, q, "r", shadow=.95); frame_text(im, "Study: OGS, Scientific Reports, October 2026. This year: lagoon authority. Which future days are shut is illustrative")

def s_close(im, t, f):
    s = SC["close"]; a, e = s["start"], s["end"]; b2, b3 = b0("end2"), b0("end3"); c = path([(a - 1, 297500, 5030500, 12, -20, 50), (b2, 294500, 5033500, 6.5, 8, 54), (b3 - 1, 293800, 5033700, 5.6, 26, 56), (e, 300500, 5020500, 34, 40, 44)])(t); photo(im, c, "feb", (70, 84, 140)); k = fade(t, a + .4, b3 + .2, 1.2); im *= 1 - .38 * k; title(im, t, a, "Why the sea climbs", "Never just one thing", b2 - .2)
    L = [("The slow rise", 30, CORAL, cue("end1", "top|on", frac=.8)), ("The moon", 46, (232, 226, 206), cue("end1", "moon")), ("The air", 12, (120, 160, 244), cue("end1", "air")), ("The wind", 36, TEAL, cue("end1", "wind")), ("Yesterday's slosh", 14, (184, 148, 250), cue("end1", "slosh"))]; q = fade(t, a + 1, b2 - .1); x, y0, sc = 1500, 900, 4.6; yy = y0
    if q > 0:
        for nm, v, col, tc in L[1:] + L[:1]:
            pass
        rise = L[0][1] * run(t, L[0][3], L[0][3] + 1.2); yy = y0 - rise * sc
        def bar(y1, y2, col, al): shape(im, lambda M: cv2.rectangle(M, (x - 60, int(y2)), (x + 60, int(y1))[:2], 255, -1), col, al * q * INKA[0], 5)
        if rise > .5: bar(y0, yy, CORAL, .95); text(im, (x + 84, (y0 + yy) / 2 - 24), L[0][0], "semi", 36, IVORY, q * fade(t, L[0][3]), shadow=.95)
        for nm, v, col, tc in L[1:]: g = v * run(t, tc - .2, tc + .7); y2 = yy - g * sc; g > .5 and bar(yy - 2, y2, col, .95); text(im, (x + 84, (yy + y2) / 2 - 24), nm, "semi", 36, IVORY, q * fade(t, tc), shadow=.95); yy = y2
        yf = y0 - 110 * sc; line(im, [(x - 110, yf), (x + 60, yf)], CORAL, 5, q * INKA[0], 8); text(im, (x - 128, yf - 26), "110", "serif", 64, IVORY, q, "r", shadow=.95)
    q = fade(t, cue("end2", "when") - .4, b3 - .1); big(im, t, (W / 2, 150), "When would you close them?", 120, IVORY, q, "m"); q1, q2 = fade(t, cue("end2", "110") - .3, b3 - .1), fade(t, cue("end2", "130") - .3, b3 - .1); big(im, t, (560, 380), "110", 380, TEAL, q1, "m"); text(im, (560, 790), "Keep the streets dry", "semi", 42, IVORY, q1, "m", shadow=.95); big(im, t, (1360, 380), "130", 380, YELLOW, q2, "m"); text(im, (1360, 790), "Let the lagoon breathe", "semi", 42, IVORY, q2, "m", shadow=.95); text(im, (W / 2, 560), "or", "italic", 110, IVORY, q2, "m", shadow=.95)
    q = fade(t, cue("end3", "under", frac=.6) - .4); big(im, t, (W / 2, 370), "Under the Jet", 230, IVORY, q, "m"); text(im, (W / 2, 636), "Send this to someone who keeps meaning to go", "italic", 60, IVORY, fade(t, b3 + .6), "m", shadow=.95); frame_text(im, "Contains modified Copernicus Sentinel data 2026. Tides: ISPRA. Bar heights are an example, not one day", a=1 - fade(t, b3)); text(im, (W / 2, 1006), "Copernicus Sentinel and EUMETSAT data 2026. ECMWF, CC BY 4.0. ISPRA, IOC/UNESCO. © OpenStreetMap contributors. Natural Earth", "sans", 21, MUTED, fade(t, b3 + .8), "m", shadow=.95)

FN = dict(radar=s_radar, lagoon=s_lagoon, city=s_city, tides=s_tides, storm=s_storm, tilt=s_tilt, slosh=s_slosh, y1966=s_y1966, y2019=s_y2019, gates=s_gates, y2022=s_y2022, count=s_count, feb=s_feb, rise=s_rise, marsh=s_marsh, future=s_future, close=s_close); XF = 1.4; SAME = {("radar", "lagoon"), ("lagoon", "city")}
GRAIN = np.random.default_rng(1).normal(0, 1.1, (H + 64, W + 64, 1)).astype(np.float32)
def scene(s, t, f): im = np.zeros((H, W, 3), np.float32); FN[s["scene"]](im, t, f); return im
def zoom(I, s): return cv2.warpAffine(I, np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
def probe(f):
    Flow.probe = True
    for k in sorted({*range(max(0, f - 300), f, 10), *(q for q in (int(np.ceil((s["start"] - XF / 2) * FPS)) for s in T["scenes"]) if f - 300 <= q < f and q > 0)}):
        S = [s["scene"] for s in T["scenes"] if s["start"] - 1 <= k / FPS <= s["end"] + 1]
        if {"storm", "y1966"} & set(S): frame(k)
    Flow.probe = False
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
