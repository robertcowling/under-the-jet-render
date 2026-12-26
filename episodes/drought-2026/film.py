"""England's drought, 2026. The engine and the ground come from the Europe film. No channel name in the picture. Every frame depends only on its own time.
python episodes/drought-2026/film.py --stills OUT t t ... | --part i n OUT   (UTJ_H=1440 for the final size)"""
import importlib.util, json, os, sys, time
from functools import lru_cache
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
_s = importlib.util.spec_from_file_location("eu", f"{ROOT}/episodes/eu-2026/film.py"); E = importlib.util.module_from_spec(_s); _s.loader.exec_module(E)
from utj.gl import *; from utj.type import *
G, W, H, FPS, lin, path, text, rise, head, mix, xyz, outline, view = E.G, E.W, E.H, E.FPS, E.lin, E.path, E.text, E.rise, E.head, E.mix, E.xyz, E.outline, E.view
DR = os.environ.get("UTJ_DR", f"{ROOT}/cache/gl/dr"); TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
def cue(b, w, n=0): return [x[0] for x in BT[b]["words"] if x[2].lower().strip(".,?!%") in w.split("|")][n]
def b0(b): return BT[b]["start"]
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]
def credit(im, s): text(im, 72, 1369, s, "s", 24, IVORY, .9, shadow=1.6)
def big(im, t, a, z, x, y, s, size, col=IVORY, an="l"): rise(im, t, a, z, x, y, s, "d", size, col, an)
GOLD, BLUE, AMBER = (255, 205, 110), (120, 205, 255), (255, 150, 70)
Z = np.load(f"{DR}/misc/uk.npz"); PT = json.load(open(f"{DR}/misc/pts.json")); EA = "Environment Agency"; MO = "Met Office"
DAY = lambda s: int((np.datetime64(f"2026-{s}") - np.datetime64("2026-01-01")).astype(int))
def date(d): s = str(np.datetime64("2026-01-01") + int(d + .02)); return f"{int(s[8:10])} {E.MON[int(s[5:7]) - 1]}"
def dated(im, t, a, d, small, z=1e9): k = fade(t, a, z); text(im, 78, 72, small, "s", 32, SAND, k); text(im, 72, 112, date(d), "d", 100, IVORY, k)
# ── ground pictures of one place ──
@lru_cache(4)
def _pic(n): return cv2.imread(f"{DR}/s2/{n}.jpg")[..., ::-1]
E.pic = _pic
wipe = E.wipe
# ── Britain without its clouds, week by week, in the same light as every other map ──
UK = [d for d in PT["uk"] if d <= "2026-11-26"]; UD = np.array([DAY(d[5:]) for d in UK], float); RB, RW, RH_ = (-13.5, 47.6, 7.5, 60.2), 3150, 3130; UB = (-9.0, 49.6, 3.4, 59.2)
@lru_cache(3)
def comp(i):
    a = cv2.imread(f"{DR}/misc/uk_{UK[i]}.jpg")[..., ::-1]; h, w = a.shape[:2]; q = np.float32([[(RB[2] - RB[0]) / RW / (UB[2] - UB[0]) * w, 0, (RB[0] - UB[0]) / (UB[2] - UB[0]) * w], [0, (RB[3] - RB[1]) / RH_ / (UB[3] - UB[1]) * h, (UB[3] - RB[3]) / (UB[3] - UB[1]) * h]]); return cv2.warpAffine(a, q, (RW, RH_), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
@lru_cache(1)
def under():
    """the land around it, and the true sea"""
    a = E.cutout("eu_bm", RB, RW, RH_); m = a.mean(2, keepdims=True); sea = E.water(RB, RW, RH_)[..., None]; far = np.clip(E.tone(m + (a - m) * .82) * np.array((.94, 1.0, .98)) * .92, 0, 255); lo = np.linspace(RB[0], RB[2], RW, dtype=np.float32)[None]; la = np.linspace(RB[3], RB[1], RH_, dtype=np.float32)[:, None]
    k = np.clip(np.minimum((3.0 - lo) / .5, (lo + 8.7) / .4), 0, 1) * np.clip((la - 49.7) / .2, 0, 1) * np.clip((59.0 - la) / .5, 0, 1); fr = ((lo > 1.2) & (la < 51.15)) | ((lo > 1.62) & (la < 51.0)); ir = (la > 51.2) & (la < 55.48) & (lo < -5.95 + .55 * np.clip((54.9 - la) / .5, 0, 1)); k = cv2.GaussianBlur((k * (1 - fr) * (1 - ir)).astype(np.float32), (0, 0), 9)[..., None]; n = np.clip(E.cutout("eu_nt", RB, RW, RH_) - 26, 0, 255); return far.astype(np.float32), sea.astype(np.float32), k, n
def ukpic(d, g=1.0, grey=0.0, lights=0.0):
    i = int(np.clip(np.searchsorted(UD, d, "right") - 1, 0, len(UD) - 2)); u = float(np.clip((d - UD[i]) / (UD[i + 1] - UD[i]), 0, 1)); a = comp(i); a = a if u < .004 else cv2.addWeighted(a, 1 - u, comp(i + 1), u, 0); far, sea, k, n = under(); a = far * (1 - k) + a.astype(np.float32) * 1.06 * k
    if grey: m = a.mean(2, keepdims=True); a = a * (1 - grey) + m * grey * np.array((.90, .96, 1.08), np.float32)
    return np.clip((a * g) * (1 - sea) + E.SEA * 1.12 * sea + n * lights * np.array((1.0, .8, .5), np.float32), 0, 255).astype(np.uint8)
def britain(c, d, g=1.0, grey=0.0, ol=1.0, lights=0.0, step=.5):
    d = round(d / step) * step if step else d; nm = f"uk{d:.3f}{g}{grey}{lights}"
    if G.satname != nm: G.satellite(nm, ukpic(d, g, grey, lights))
    G.earth(c, bb=RB, relief=0, sunk=0, haze=.7, world=1.0, night=.7, steps=2, tint=(1, 1, 1)); outline(c, ol)
# ── real cloud ──
SX = (-34, 42, 16, 66)
for _n in ("july", "xmas"): E.BOX[_n] = SX; E.STEP[_n] = 1 / 6
@lru_cache(None)
def _seq(n):
    import glob; f = sorted(glob.glob(f"{DR}/{n}/h_*.jpg")); bad = set(json.load(open(f"{HERE}/bad.json"))) if os.path.exists(f"{HERE}/bad.json") else set(); f = [x for x in f if n + os.path.basename(x)[2:10] not in bad]; return f, np.array([E.stamp(os.path.basename(x)[2:10]) for x in f])
E.seq = _seq; _clear = E.clear
@lru_cache(None)
def clear(n): return np.clip(np.load(f"{DR}/misc/clear_{n}.npy").astype(np.float32), 262 if n == "xmas" else 270, 293)
E.clear = clear
def sky(n, c, h0, a, t, every=2, **k): h = h0 + max(0, int((t - a) * 60 + 1e-4) // every) / 6; return E.cloud(n, c, h, **k)
# ── the weight of the air ──
SLP = Z["slp"]; SLA, SLO = Z["sla"], Z["slo"]
def mslp(h):
    """daily mean pressure, eased from one day to the next, on a fine grid"""
    x = h / 24 - .5 - DAY("06-20"); i = int(np.clip(np.floor(x), 1, SLP.shape[2] - 3)); u = float(np.clip(x - i, 0, 1)); p = [SLP[..., i + k] for k in (-1, 0, 1, 2)]; f = p[1] + .5 * u * (p[2] - p[0] + u * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + u * (3 * (p[1] - p[2]) + p[3] - p[0]))); return cv2.GaussianBlur(cv2.resize(f, (SLP.shape[1] * 10, SLP.shape[0] * 10), interpolation=cv2.INTER_CUBIC), (0, 0), 7)
def isobars(im_, c, h, gain, lab):
    """every 4 millibars, gold where the air is heavy; returns the labels to write"""
    f = mslp(h); n, m = f.shape; ax = lambda q, e: np.interp((q + .5) / 10 - .5, np.arange(len(e)), e); out_ = []
    for v in range(988, 1044, 4):
        for s in cv2_contours(f, v):
            lo, la = ax(s[:, 0], SLO), ax(s[:, 1], SLA); X = xyz(lo, la, 14); w = float(np.clip((v - 1008) / 24, 0, 1)); col = lin(np.array((130, 190, 255)) * (1 - w) + np.array((255, 196, 96)) * w); hi = 1.5 if v >= 1020 else 1.0; C = np.tile(np.r_[col * gain * hi * 1.9, gain * .9], (len(X) - 1, 1)); wd = np.full(len(X) - 1, .0052 if v >= 1020 else .0038); G.strips(c, X[:-1], X[1:], C, C, wd, wd)
            if lab and len(s) > 60: out_.append((v, lo, la))
    a = f[int((50 - SLA[0]) / 1.5 * 10):, int((-26 - SLO[0]) / 2 * 10):int((8 - SLO[0]) / 2 * 10)]; j = np.unravel_index(a.argmax(), a.shape); return f, out_
def cv2_contours(f, v):
    """marching squares through OpenCV: a mask outline, then each point pulled onto the exact value"""
    m = (f > v).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); gy, gx = np.gradient(f); r = []
    for s in cs:
        s = s[:, 0].astype(np.float32); 
        if len(s) < 40: continue
        for _ in range(3): x, y = s[:, 0].copy(), s[:, 1].copy(); q = lambda z: cv2.remap(z.astype(np.float32), x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]; e = q(f) - v; a, b = q(gx), q(gy); k = np.clip(e / np.maximum(a * a + b * b, 1e-5), -40, 40); s = s - np.clip(np.stack([k * a, k * b], 1), -1.5, 1.5)
        s = np.stack([np.convolve(np.r_[s[-4:, i], s[:, i], s[:4, i]], np.ones(9) / 9, "valid") for i in (0, 1)], 1); on = (s[:, 0] > 3) & (s[:, 0] < f.shape[1] - 4) & (s[:, 1] > 3) & (s[:, 1] < f.shape[0] - 4); p = 0
        for q_ in np.split(np.arange(len(s)), np.where(~on)[0]):
            z = s[q_[on[q_]]]
            if len(z) > 8: r.append(z)
    return r
@lru_cache(None)
def highs():
    """where the air is heaviest near Britain, smoothed through the week"""
    from scipy.ndimage import gaussian_filter1d
    h = np.arange(24 * DAY("07-09"), 24 * DAY("07-18"), 2.0); r = []; p = None
    la = np.interp(np.arange(len(SLA) * 10) / 10, np.arange(len(SLA)), SLA); lo = np.interp(np.arange(len(SLO) * 10) / 10, np.arange(len(SLO)), SLO); LO_, LA_ = np.meshgrid(lo, la); near = np.exp(-(((LO_ + 6) * .55) ** 2 + (LA_ - 58) ** 2) / 2 / 9 ** 2) * 14
    for x in h: f = mslp(x); i = np.unravel_index((f + near).argmax(), f.shape); r.append((lo[i[1]], la[i[0]], f[i]))
    r = np.array(r); return h, np.stack([gaussian_filter1d(r[:, k], 4) for k in range(3)], 1)
# ── the drought areas ──
AR = PT["areas"]; NOW = [n for n in AR if n not in ("Cumbria and Lancashire", "Greater Manchester Merseyside and Cheshire", "North East")]; J29 = ("Thames", "Hertfordshire and North London", "Devon Cornwall and the Isles of Scilly", "Wessex", "East Anglia", "West Midlands", "Solent and South Downs")
@lru_cache(None)
def zone(n): a, b = [], []; [(a.append(np.array(r)), b.append(np.roll(np.array(r), -1, 0))) for r in AR[n]]; a, b = np.concatenate(a), np.concatenate(b); k = np.hypot(*(a - b).T) < .3; return xyz(a[k, 0], a[k, 1], 1), xyz(b[k, 0], b[k, 1], 1)
def filled(c, names, col, al):
    """a wash of colour over each area, and a bright edge"""
    s = 2; L = np.zeros((H // s, W // s), np.float32)
    for n, a in zip(names, al):
        if a < .01: continue
        for r in AR[n]:
            r = np.array(r); xy, ok = c.project(xyz(r[:, 0], r[:, 1], .3), W // s, H // s)
            if ok.sum() < len(ok) * .5: continue
            m = np.zeros(L.shape, np.uint8); cv2.fillPoly(m, [np.round(xy * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); L = np.maximum(L, m / 255. * a)
        A_, B_ = zone(n); C = np.tile(np.r_[lin(col) * 1.6 * a, a * .7], (len(A_), 1)); w = np.full(len(A_), .0030); G.strips(c, A_, B_, C, C, w, w)
    G.image(cv2.resize(cv2.GaussianBlur(L, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * (lin(col) * .34).astype(np.float32))
# ── rain gauges ──
GM, GLA, GLO = Z["m"], Z["la"], Z["lo"]; SE_ = (GLA < 52) & (GLA > 50.6) & (GLO > -1.2)
CR = [(0, (255, 196, 90)), (12, (250, 226, 160)), (50, (110, 225, 235)), (120, (60, 160, 255)), (260, (130, 120, 255)), (480, (225, 150, 255))]
def rc(v): x = [q[0] for q in CR]; return np.stack([np.interp(v, x, [q[1][i] for q in CR]) for i in range(3)], -1)
def cols(c, mm, km=.42, w=.0050, gain=1.0):
    a = xyz(GLO, GLA, .4); b = xyz(GLO, GLA, .8 + mm * km); C = lin(rc(mm)) * gain; f = np.ones((len(mm), 1)); G.strips(c, a, b, np.concatenate([C * .55, f * .6], 1), np.concatenate([C * 1.9, f], 1), np.full(len(mm), w), np.full(len(mm), w)); G.points(c, b, np.concatenate([C * 2.6, f * .95], 1), np.full(len(mm), w * 1.35))
# ═════ under the grass: rain, soil and chalk, drawn ═════
GY, SY, BY = 1100, 2150, 5200; CW = 2560                   # where the grass, the chalk and the bottom are, in the drawing's own pixels
def noise(w, h, cell, seed, asp=1.0): r = np.random.default_rng(seed).random((max(3, int(h / cell) + 2), max(3, int(w / cell / asp) + 2)), np.float32); r[:, -1] = r[:, 0]; return cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC)
@lru_cache(1)
def earthcut():
    """dry ground, wet ground, and how much water each spot can hold; one picture, 2560 by 5200"""
    h = BY; n1 = sum(noise(CW, h, c_, i, 1.4) * a for i, (c_, a) in enumerate(((620, .30), (210, .25), (70, .2), (24, .15), (9, .10)))); fine = noise(CW, h, 3, 9); y = np.arange(h, dtype=np.float32)[:, None]; x = np.arange(CW, dtype=np.float32)[None]
    top = GY + 26 * np.sin(x / CW * 2 * np.pi + .6) + 12 * np.sin(x / CW * 6 * np.pi); bot = SY + 60 * np.sin(x / CW * 2 * np.pi + 2) + 34 * np.sin(x / CW * 8 * np.pi + 1); soil = np.clip((y - top) / 3 + .5, 0, 1); chalk = np.clip((y - bot + (n1 - .5) * 260) / 26 + .5, 0, 1)
    # soil: crumbs and the gaps between them
    rng = np.random.default_rng(4); cr = np.zeros((h // 2, CW // 2), np.float32); N = 5200; px, py = rng.random(N) * CW / 2, GY / 2 + rng.random(N) ** .9 * (SY - GY + 260) / 2; r_ = 5 + rng.gamma(2.0, 4.6, N)
    o = np.argsort(-r_)
    for i in o:
        q = np.array([[px[i] + r_[i] * (1 + .22 * np.sin(3 * a + i)) * np.cos(a) * 1.15, py[i] + r_[i] * (1 + .2 * np.cos(2 * a + i)) * np.sin(a) * .85] for a in np.linspace(0, 6.283, 13)[:-1]]); v = .45 + .55 * rng.random()
        for dx in (0, CW / 2, -CW / 2):
            if -60 < px[i] + dx < CW / 2 + 60: cv2.fillPoly(cr, [np.round((q + (dx, 0)) * 16).astype(np.int32)], float(v), cv2.LINE_AA, 4)
    cr = cv2.resize(cr, (CW, h), interpolation=cv2.INTER_CUBIC); li = cv2.GaussianBlur(cr, (0, 0), 2.2); em = np.clip((li - np.roll(np.roll(li, 5, 0), 4, 1)) * 1.6, -.5, .6); pore = 1 - np.clip(cr * 3, 0, 1); depth = np.clip((y - GY) / (SY - GY), 0, 1)
    sdry = (np.array((90, 66, 47)) * (.58 + .62 * n1[..., None] + .42 * cr[..., None] + em[..., None]) * (1 - .55 * pore[..., None]) + 6) * (1.02 - .22 * depth[..., None]) + fine[..., None] * 10; hold = pore
    # chalk: pale, blocky, cracked, full of tiny holes
    ck = np.zeros((h, CW), np.uint8); rng = np.random.default_rng(12)
    for lv in np.arange(SY - 60, BY + 80, 150):
        p = np.array([[X, lv + rng.normal(0, 16) + 20 * np.sin(X / CW * 6.283 + lv)] for X in np.linspace(0, CW, 34)]); p[-1, 1] = p[0, 1]; cv2.polylines(ck, [np.round(p * 16).astype(np.int32)], False, 255, int(rng.integers(2, 6)), cv2.LINE_AA, 4)
    for _ in range(330):
        X, Y_ = rng.random() * CW, SY - 80 + rng.random() * (BY - SY); p = [(X, Y_)]
        for _k in range(int(rng.integers(4, 12))): p.append((p[-1][0] + rng.normal(0, 17), p[-1][1] + rng.uniform(14, 40)))
        for dx in (0, CW, -CW): cv2.polylines(ck, [np.round((np.array(p) + (dx, 0)) * 16).astype(np.int32)], False, 255, int(rng.integers(1, 5)), cv2.LINE_AA, 4)
    dots_ = np.zeros((h, CW), np.uint8)
    for X, Y_, R_ in zip(rng.random(26000) * CW, SY - 100 + rng.random(26000) * (BY - SY + 100), rng.gamma(1.6, 1.5, 26000) + .8): cv2.circle(dots_, (int(X * 16), int(Y_ * 16)), int(R_ * 16), 255, -1, cv2.LINE_AA, 4)
    ck = ck.astype(np.float32) / 255; dt = dots_.astype(np.float32) / 255; hc = np.clip(ck + dt * .9, 0, 1); lf = cv2.GaussianBlur(hc, (0, 0), 2); ed = np.clip(np.roll(lf, 3, 0) - lf, -.3, .5)
    cdry = np.array((214, 206, 184)) * (.36 + .36 * n1[..., None] + ed[..., None] * .42) * (1 - .52 * hc[..., None]) * (1.0 - .26 * np.clip((y - SY) / (BY - SY), 0, 1))[..., None] + fine[..., None] * 8; hold = hold * (1 - chalk) + hc * chalk
    dry = sdry * (1 - chalk[..., None]) + cdry * chalk[..., None]; a = np.clip(soil, 0, 1); body = n1
    wetl = (dry * np.array((.36, .56, .72)) * (1 - .15 * chalk[..., None]) + np.array((8, 40, 74)) * (.7 + .5 * body[..., None])) * (1 - hold[..., None] * .55) + hold[..., None] * np.array((48, 160, 235)) * (.46 + .5 * body[..., None]); f = lambda q: np.dstack([np.clip(q, 0, 255), a * 255]).astype(np.uint8); return f(dry), f(wetl), top[0].astype(np.float32), (hold * 255).astype(np.uint8), (chalk * 255).astype(np.uint8)
@lru_cache(1)
def blades():
    r = np.random.default_rng(3); n = 1500; return r.random(n) * CW, 40 + r.gamma(3, 22, n), r.normal(0, .34, n), r.random(n) * 6.3, r.random((n, 1))
def cut(t, yc, s, wet, rain=1.0, table=None, flow=0.0, xo=0.0, dusk=1.0):
    """yc: the height in the drawing at mid-screen; s: screen pixels (of 2560) per drawing pixel; wet: how far down the soil is damp, 0 to 1; table: a water level per screen column, in drawing pixels"""
    dry, wt, top, hold, chalk = earthcut(); h, w = H, W; q = 2560 / w / s; X = (np.arange(w, dtype=np.float32) - w / 2) * q + CW / 2 + xo; Y = (np.arange(h, dtype=np.float32) - h / 2) * q + yc; XX, YY = np.meshgrid((X % CW).astype(np.float32), Y.astype(np.float32)); 
    if q > 1.3: k = min(3, int(np.log2(q * 1.05) + .5)); A_, B_, D_ = pyr(k); XX_, YY_ = ((XX + .5) / 2 ** k - .5).astype(np.float32), ((YY + .5) / 2 ** k - .5).astype(np.float32)
    else: A_, B_, D_, XX_, YY_ = dry, wt, chalk, XX, YY
    R = lambda a: cv2.remap(a, XX_, YY_, cv2.INTER_LINEAR if q < .7 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); a, b = R(A_).astype(np.float32), R(B_).astype(np.float32); ch = R(D_).astype(np.float32) / 255; al = a[..., 3:] / 255
    fr = GY + wet * (SY - GY + 60) + 38 * np.sin(XX / CW * 18.85 + t * .22) + 22 * np.sin(XX / CW * 43.98 - t * .17) + 60 * np.sin(XX / CW * 6.283 + 1.3) + 14 * np.sin(XX / CW * 106.8 + 2.1); m = np.clip((fr - YY) / 90 + .5, 0, 1) * (1 - ch) * (wet > .001)
    if table is not None: tb = np.asarray(table, np.float32)[None] if np.ndim(table) else np.full((1, w), table, np.float32); tb = tb + (6 * np.sin(XX / 95 + t * 1.1) + 4 * np.sin(XX / 41 - t * 1.7)) ; m = np.maximum(m, np.clip((YY - tb) / 26 + .5, 0, 1) * ch)
    g = a[..., :3] * (1 - m[..., None]) + b[..., :3] * m[..., None] * (.90 + .13 * np.sin(XX / 61 + 1.7 * np.sin(YY / 97 + t * .6) + t * .9) * np.sin(YY / 53 - 1.4 * np.sin(XX / 131 - t * .5)))[..., None]
    v = np.clip((YY - (GY - 1500)) / 1500, 0, 1)[..., None]; sk = (np.array((44, 62, 92)) * (1 - v) + np.array((132, 150, 164)) * v) * dusk; im = (np.clip(sk * (1 - al) + g * al, 0, 255) / 255) ** 2.2 * 1.25
    if table is not None: e = np.exp(-((YY - tb) / (7 * max(q, .8))) ** 2) * ch; im += e[..., None] * np.array((.25, .75, 1.0), np.float32) * .8
    lay = np.zeros((h, w, 3), np.uint8); P = lambda x, y: ((x - CW / 2 - xo) / q + w / 2, (y - yc) / q + h / 2)
    if P(0, GY)[1] > -40:                                      # grass, moving in the wind
        bx, bh, bl, bp, bc = blades(); reps = range(int(np.floor((X[0]) / CW)), int(np.floor(X[-1] / CW)) + 1); gr = np.zeros((h, w, 3), np.float32) if False else None; msk = np.zeros((h, w, 3), np.uint8)
        for r in reps:
            for x, hh, ln, ph, cc in zip(bx, bh, bl, bp, bc[:, 0]):
                xx = x + r * CW; sx, _ = P(xx, 0)
                if not -60 < sx < w + 60: continue
                yb = np.interp(x, np.arange(CW), top) + 8; sw = ln * hh + 9 * np.sin(t * 1.5 + ph + x / 300); pts = [P(xx + sw * u_ * u_, yb - hh * u_) for u_ in (0, .35, .7, 1)]; cl = (int(48 + 60 * cc), int(98 + 78 * cc), int(34 + 26 * cc)); cv2.polylines(msk, [np.round(np.array(pts) * 16).astype(np.int32)], False, cl, max(1, int(round(4.2 / q))), cv2.LINE_AA, 4)
        k = msk.max(2, keepdims=True).astype(np.float32) / 255; k = np.clip(k * 2.2, 0, 1); im = im * (1 - k) + (msk.astype(np.float32) / 255 / np.maximum(k, .25)) ** 2.2 * k * 1.2
    if rain > .01 and P(0, GY)[1] > 0:                          # rain
        r = np.random.default_rng(7); n = int(1100 * rain); rx, rp, rz = r.random(n), r.random(n), .5 + .5 * r.random(n); L = np.zeros((h, w), np.uint8); yy = GY - 1700 + ((rp + t * 1.25 * rz) % 1) * 1710; xx = X[0] + rx * (X[-1] - X[0]) + (yy - GY) * .07
        for i in range(n): p, z_ = P(xx[i], yy[i]), P(xx[i] + 7 * rz[i], yy[i] + 95 * rz[i]); cv2.line(L, (int(p[0] * 16), int(p[1] * 16)), (int(z_[0] * 16), int(min(z_[1], P(0, GY + 6)[1]) * 16)), int(70 + 90 * rz[i]), max(1, int(round(1.8 / q))), cv2.LINE_AA, 4)
        im += (L[..., None].astype(np.float32) / 255) * np.array((.42, .55, .66), np.float32)
    if flow > .01:                                             # drops finding their way down, and stopping where it is dry
        r = np.random.default_rng(21); n = 420; fx, fp, fz = r.random(n), r.random(n), .6 + .4 * r.random(n); L = np.zeros((h, w), np.uint8); far = fr if False else None; end_ = (SY + 40 + (BY - SY) * .55 * float(flow > 1) if flow > 1 else GY + 60 + wet * (SY - GY - 40)); ph = (fp + t * .10 * fz) % 1; yy = GY + 10 + ph * (end_ - GY); xx = X[0] + fx * (X[-1] - X[0]) + 16 * np.sin(yy / 46 + fp * 40) + 8 * np.sin(yy / 19 + fp * 90); br = np.clip(ph * 12, 0, 1) * np.clip((1 - ph) * 7, 0, 1)
        for i in range(n): p = P(xx[i], yy[i]); cv2.circle(L, (int(p[0] * 16), int(p[1] * 16)), int(max(2.2, 5.0 * fz[i] / q) * 16), int(235 * br[i]), -1, cv2.LINE_AA, 4)
        im += (L[..., None].astype(np.float32) / 255) * np.array((.30, .85, 1.25), np.float32) * min(flow, 1)
    G.begin(); G.image(im.clip(0, 4).astype(np.float32)); return lambda y: 720 + (y - yc) * s
@lru_cache(3)
def pyr(k): d, w_, _, _, c = earthcut(); return tuple(cv2.resize(z, (CW >> k, BY >> k), interpolation=cv2.INTER_AREA) for z in (d, w_, c))
def tag(im, t, a, z, x, y, s, small=None, size=96, col=IVORY): rise(im, t, a, z, x, y, s, "d", size, col); small and rise(im, t, a + .15, z, x + 6, y + size * 1.22, small, "s", 40, IVORY, by=12)
# ═════════════ scenes ═════════════
def hook(t):
    a = 0; z = b0("hook2") - .25; q = cue("hook1", "london") - .35; c = path([(-1, -13, 52.5, 4300, 22, -10, 34, 0, 0), (2.4, -5.5, 53.0, 2500, 30, -4, 34, 0, 0), (q, -2.6, 52.4, 1500, 34, 0, 34, 0, 0), (z + 1, -.9, 51.7, 820, 38, 4, 34, 0, 0)], .9)(t); sky("xmas", c, E.stamp("12210600"), 0, t, 2, relief=3.4); im = G.end(bloom=.7, th=.58, vig=.4)
    big(im, t, .25, 2.55, 72, 90, "It's December.", 210); big(im, t, 2.6, q - .1, 72, 90, "It's been pouring.", 210, BLUE); E.mark(im, c, -.12, 51.5, "Hosepipe ban", "London, the week of Christmas", fade(t, q), 130, -230, GOLD, 120); credit(im, f"Real clouds, 21 December 2026: EUMETSAT Meteosat. Hosepipe ban: {EA}, 24 December"); return im
def still(t):
    a, z = b0("hook2") - .25, S_("lake"); k = cue("hook2", "where") - .3; c = path([(a - 1, -1.4, 52.9, 1650, 14, -4, 34, .20, 0), (z + 1, -1.6, 52.8, 1230, 24, 4, 34, .20, 0)], 1.2)(t); britain(c, 320, .62, .35, lights=.35); o = sorted(NOW, key=lambda n: -max(np.array(r)[:, 0].mean() for r in AR[n])); filled(c, o, (255, 120, 50), [float(ease((t - a - .5 - i * .13) / .7)) for i in range(len(o))]); im = G.end(bloom=.7, th=.55, vig=.4)
    big(im, t, a + .5, k, 72, 110, "11 of 14", 250, GOLD); rise(im, t, a + .7, k, 84, 410, "areas of England, still in drought", "s", 46, IVORY, by=12); big(im, t, k, 999, 72, 110, "So where is", 170); big(im, t, k + .25, 999, 72, 300, "all that rain", 170, BLUE); big(im, t, k + .5, 999, 72, 490, "going?", 170); credit(im, f"Drought status, 24 December 2026: {EA}. Land: NASA GIBS"); return im
def lake(t):
    a, z = S_("lake"), Z_("lake"); q = cue("lake1", "same") - .3; p = cue("lake1", "15|fifteen") - .3; u = (t - a) / (z - a); wipe("wb07", "wb10", .47, .50, .50, .49, .505, .24, u, at=float(ease((t - q) / 2.2)), dim=1.25); im = G.end(bloom=.3, th=.92, vig=.5); big(im, t, a + .3, q + .4, 72, 110, "July", 200); big(im, t, q + 1.4, p, 72, 110, "October", 200); big(im, t, p, 999, 72, 90, "15% full", 260, GOLD); credit(im, f"Wimbleball, Exmoor, 9 July and 17 October 2026. {E.S2}. Level: {EA}"); return im
def green(t):
    a, b, z = S_("green"), b0("green2"), Z_("green"); d = mix(173, 228, float(np.clip((t - b - .3) / (z - b - 2.2), 0, 1))); c = path([(a - 1, -2.0, 53.4, 2050, 6, -6, 34, .06, 0), (b, -1.9, 53.0, 1600, 14, -2, 34, .06, 0), (z + 1, -1.2, 52.3, 1120, 30, 7, 34, .06, 0)], 1.4)(t); britain(c, d, 1.12); im = G.end(bloom=.35, th=.85, vig=.35); dated(im, t, a + .3, d, "Britain, with the clouds taken out"); big(im, t, cue("green2", "spain") - .5, 999, 72, 1070, "Or is it Spain?", 150, GOLD); credit(im, "NASA GIBS, MODIS and VIIRS: the clearest views from each three weeks"); return im
def july(t):
    a, b, z = S_("july"), b0("july2"), Z_("july"); f = cue("july1", "february") - .4; q = cue("july1", "july") - .45; s = (55.8 - GLA) * .11; u0 = ease((t - f - s) / 1.1); u1 = ease((t - q - s) / 1.1); mm = (GM[:, 31:59].sum(1) * u0 * (1 - u1) + GM[:, 181:212].sum(1) * u1); c = path([(a - 1, -1.6, 52.6, 1500, 30, -8, 34, .10, 0), (q, -1.4, 52.5, 1330, 36, 0, 34, .10, 0), (b, -.9, 52.1, 1120, 38, 5, 34, .10, 0), (z + 1, -.2, 51.6, 760, 38, 10, 34, .10, 0)], 1.2)(t); britain(c, 206, .52, .3); cols(c, mm, .75, .0046); im = G.end(bloom=.9, th=.5, vig=.4)
    k = fade(t, a + .3); text(im, 78, 72, f"{len(GLA)} real rain gauges", "s", 32, SAND, k); big(im, t, f, q, 72, 112, "February", 150, BLUE); big(im, t, q + .1, 1e9, 72, 112, "July", 150, GOLD); g = cue("july1", "six|6.5") - .3; big(im, t, g, b - .1, 72, 330, "6.5 mm", 250, IVORY); rise(im, t, cue("july1", "driest") - .3, b - .1, 84, 630, "England's driest July since 1836", "s", 46, IVORY, by=12); k = cue("july2", "less") - .3; big(im, t, k, 999, 72, 330, "0.7 mm", 250, IVORY); rise(im, t, k + .3, 999, 84, 630, "in the south east, all month", "s", 46, IVORY, by=12); credit(im, f"Gauges: {EA}. Totals and record: {MO}"); return im
def high(t):
    a, z = S_("high"), Z_("high"); h0 = E.stamp("07101800"); h = h0 + (t - a) * 5.0; k = cue("high1", "high") - .4; c = path([(a - 1, -7, 53.5, 4300, 14, -8, 34, .06, 0), (b0("high2"), -8, 55.0, 3500, 24, 0, 34, .06, 0), (z + 1, -7, 56.5, 3000, 34, 8, 34, .06, 0)], 1.5)(t); s = sky("july", c, h0, a, t, 2, relief=3.2); g = float(ease((t - k) / 1.6)); f, L = isobars(None, c, h, g * .9, True); im = G.end(bloom=.6, th=.6, vig=.35)
    for v, lo, la in L:                                          # the value sits on its line, at the same longitude each time
        if v % 8 or v < 1004: continue
        for X in (-19.0, 7.0):
            n = (np.abs(lo - X) < .6) & (la > 44) & (la < 64)       # the southern crossing, eased between its points
            if n.any(): n &= la < la[n].min() + 1.2; wt = np.exp(-((lo[n] - X) / .2) ** 2) + 1e-9; (x, y), ok = E.spots(c, xyz(X, float((la[n] * wt).sum() / wt.sum()), 14)); ok and 760 < x < 2480 and 260 < y < 1280 and text(im, x, y - 26, str(v), "b", 42, IVORY, g * .95, "m")
    T_, P_ = highs(); lo, la, p = [float(np.interp(h, T_, P_[:, i])) for i in range(3)]; (x, y), ok = E.spots(c, xyz(lo, la, 14)); m = cue("high1", "h") - .5
    if ok: text(im, x, y - 120, "H", "d", 220, GOLD, fade(t, m), "m"); text(im, x, y + 118, f"{p:.0f} mb", "b", 40, IVORY, fade(t, m + .3), "m")
    dd = h / 24; dated(im, t, a + .3, dd, "Real clouds, and the weight of the air"); big(im, t, k, b0("high2") - .2, 72, 1090, "High pressure", 150, GOLD); big(im, t, cue("high2", "round") - .5, 999, 72, 1090, "Round, not through", 150, BLUE); credit(im, "Clouds: EUMETSAT Meteosat, every ten minutes. Pressure at sea level, daily, a line every 4 millibars: ERA5 via Open-Meteo.com"); return im
@lru_cache(None)
def spray(): r = np.random.default_rng(5); n = 2600; lo, la = r.uniform(-5.4, 1.7, n * 3), r.uniform(50.2, 54.8, n * 3); m = E.water(RB, RW, RH_); k = m[np.clip(((RB[3] - la) / (RB[3] - RB[1]) * RH_).astype(int), 0, RH_ - 1), np.clip(((lo - RB[0]) / (RB[2] - RB[0]) * RW).astype(int), 0, RW - 1)] < .2; lo, la = lo[k][:n], la[k][:n]; return lo, la, r.random(len(lo)), .6 + .4 * r.random(len(lo))
def thirst(t):
    a, b, z = S_("thirst"), b0("thirst2") - .3, Z_("thirst"); c = path([(a - 1, -1.2, 52.4, 1200, 36, -6, 34, .08, 0), (b, -.6, 52.0, 940, 40, 2, 34, .08, 0), (z + 1, -.2, 51.8, 720, 41, 8, 34, .10, -.04)], 1.3)(t); britain(c, 206, .92); lo, la, p, w = spray(); u = (p + t * .16 * w) % 1; g = float(ease((t - cue("thirst1", "pulls") + .5) / 1.2)) * (1 - .75 * float(ease((t - b) / .8))); e = np.sin(np.pi * np.clip(u, 0, 1)) ** .8 * g; X0, X1 = xyz(lo, la, u * 70), xyz(lo, la, u * 70 + 9); C = lin((255, 215, 160)) * 2.6 * e[:, None]; G.strips(c, X0, X1, np.concatenate([C * .1, e[:, None] * .1], 1), np.concatenate([C, e[:, None] * .7], 1), np.full(len(lo), .0030), np.full(len(lo), .0052))
    k = cue("thirst2", "less") - .3; m = cue("thirst2", "150", 0) - .9; v0, v1 = .7 * float(ease((t - k) / .5)), 150 * float(ease((t - m) / 1.8)); n = 60; ang = np.linspace(-.5, .5, 9)
    for lo_, v, col in ((-.95, v0, (110, 205, 255)), (.35, v1, (255, 140, 50))):
        if v > .01: q = np.linspace(0, 1, 24); P = xyz(np.full(24, lo_), np.full(24, 51.35), .5 + q * v * .62); C = np.concatenate([np.tile(lin(col) * 1.5, (23, 1)) * (.30 + .45 * q[1:, None]), np.full((23, 1), .9)], 1); G.strips(c, P[:-1], P[1:], C, C, np.full(23, .085), np.full(23, .085))
    im = G.end(bloom=.75, th=.55, vig=.35); head(im, t, a + .3, b, "Water leaving the ground (drawn)", "Thirst"); rise(im, t, b + .3, 999, 78, 72, "South east England, July", "s", 32, SAND, by=12)
    for lo_, v, s, sm, tt, col in ((-.95, v0, "0.7 mm", "came down", k, BLUE), (.35, v1, f"{v1:.0f} mm", "could go back up", m, AMBER)): (x, y), ok = E.spots(c, xyz(lo_, 51.35, .5 + v * .62)); text(im, x, y - 210, s, "d", 110, col, fade(t, tt + .2), "m"); text(im, x, y - 72, sm, "s", 38, IVORY, fade(t, tt + .4), "m")
    credit(im, f"Rain: {MO}. Thirst, the most the sun and air could take: ERA5 via Open-Meteo.com. Land: NASA GIBS"); return im
def flash(t):
    a, z = S_("flash"), Z_("flash"); q, m = cue("flash1", "six") - .1, cue("flash1", "half") - .2; n = cue("flash1", "flash") - .4; c = path([(a - 1, -1.5, 52.9, 1500, 16, -6, 34, .18, 0), (z + 1, -1.3, 52.6, 1080, 34, 8, 34, .18, 0)], 1.3)(t); britain(c, 206, .62, .55); o = sorted(J29, key=lambda n_: -max(np.array(r)[:, 0].mean() for r in AR[n_])); filled(c, o, (255, 82, 40), [float(ease((t - q - .2 - i * (m + .5 - q) / len(o)) / .5)) for i in range(len(o))]); d = 203 + 6 * float(np.clip((t - q) / (m - q + .4), 0, 1)); im = G.end(bloom=.7, th=.55, vig=.35); dated(im, t, a + .3, d + .01, "Areas officially in drought"); big(im, t, cue("flash1", "not") - .3, q, 72, 330, "None", 230, IVORY); big(im, t, m, n, 72, 330, "Over half", 230, GOLD); big(im, t, n, 999, 72, 330, "Flash drought", 200, GOLD); credit(im, f"Drought status and areas: {EA}. Land: NASA GIBS"); return im
def bewl(t):
    a, z = S_("res"), b0("res2") - .3; q = cue("res1", "november") - .8; k = cue("res1", "pale") - .3; wipe("bw05", "bw11", .50, .53, .70, .50, .55, .36, (t - a) / (z - a + .3), at=float(ease((t - q) / 1.7)), dim=1.3); im = G.end(bloom=.3, th=.92, vig=.5); big(im, t, a + .3, q + .3, 72, 110, "May", 200); big(im, t, q + 1.2, 999, 72, 110, "November", 200); rise(im, t, k + .5, 999, 84, 340, "The pale ring is the lake bed", "s", 46, IVORY, by=12); credit(im, f"Bewl Water, Kent, 27 May and 13 November 2026. {E.S2}"); return im
def drain(t):
    a, z = b0("res2") - .3, Z_("res"); k, m = cue("res2", "87|87%|eighty-seven") - .2, cue("res2", "54|fifty-four") - .4; v = mix(87, 54, float(ease((t - k - .5) / (m - k + .5)))); E.ruler(t, v, 74, 17.5, .40, .95); im = G.end(bloom=.5, th=.7, vig=.45); text(im, 392, 90, f"{v:.0f}", "d", 300, IVORY, fade(t, a + .3), "r"); text(im, 396, 90, "% full", "d", 300, IVORY, fade(t, a + .3)); rise(im, t, a + .5, 999, 84, 440, "All of England's reservoirs, drawn as one", "s", 46, IVORY, by=12); credit(im, f"Reservoir storage, 23 June to 6 October 2026: {EA}"); return im
def fill(t):
    a, z = S_("fill"), Z_("fill"); k, m = cue("fill1", "54|54%|fifty-four") - .2, cue("fill1", "73|73%|seventy-three") + .2; n = cue("fill1", "86|86%|eighty-six") - 1.2; v = mix(54, 72.7, float(ease((t - k) / (m - k + .6)))); f, x = E.ruler(t, v, 72, 21, .40, .95); im = G.end(bloom=.5, th=.7, vig=.45); text(im, 392, 90, f"{v:.0f}", "d", 300, IVORY, fade(t, a + .3), "r"); text(im, 396, 90, "% full", "d", 300, IVORY, fade(t, a + .3)); g = fade(t, n); s = H / 1440; y = f(86) * s; L = im.astype(np.float32); xs = np.arange(W); da = ((xs / s) % 46 < 28)[None, :, None]; b = np.exp(-((np.arange(H)[:, None, None] - y) / (2.6 * s)) ** 2) * da * g; im = np.clip(L * (1 - b) + np.array(GOLD) * b, 0, 255).astype(np.uint8); text(im, 1390, f(86) + 14, "86%, where it should be", "d", 72, GOLD, g, "r"); credit(im, f"Reservoir storage, 6 October to 22 December 2026: {EA}"); return im
def again(t):
    a, z = S_("rain"), b0("rain2") - .25; u = float(np.clip((t - a - .4) / (z - a - 3.0), 0, 1)); d = mix(DAY("09-27"), DAY("12-21"), u); i = int(d); cm = GM[:, 273:max(273, i)].sum(1) + GM[:, min(i, 354)] * (d - i) * (i >= 273); c = path([(a - 1, -1.4, 52.3, 1250, 50, 12, 34, .10, 0), (z + 1, -1.8, 52.8, 1500, 34, -8, 34, .10, 0)], 1.4)(t); britain(c, min(d, 328), 1.0); cols(c, cm, .36, .0040, .9); im = G.end(bloom=.7, th=.6, vig=.35); dated(im, t, a + .3, d, "Rain since the first of October, gauge by gauge"); big(im, t, cue("rain1", "isn't") - .35, 999, 72, 1070, "Isn't it?", 170, GOLD); credit(im, f"Gauges: {EA}. Land: NASA GIBS, clearest views to 25 November"); return im
def three(t):
    a, z = b0("rain2") - .25, S_("soil"); k = cue("rain2", "three") - .3; u = float(ease((t - a - 1.6) / (z - a - 3.0))); s = np.exp(mix(np.log(1.05), np.log(.30), u)); Y = cut(t, mix(1000, 2620, u), s, .06, 1.0, 3900, .5); im = G.end(bloom=.4, th=.8, vig=.4)
    big(im, t, a + .3, k - .1, 72, 100, "Skin deep", 230)
    for i, (y, n) in enumerate(((1500, "1  The soil"), (0, "2  The lakes"), (3300, "3  The chalk"))): big(im, t, k + .3 + i * .42, 999, 72 if i != 1 else 72, Y(1330) if i == 0 else Y(1330) + 170 if i == 1 else Y(3500), n, 118, (IVORY, IVORY, IVORY)[i])
    credit(im, "Drawn, not to scale"); return im
def soil(t):
    a, z = S_("soil"), Z_("soil"); k = cue("soil1", "parts") - .2; e = cue("soil1", "until") - .3; w = mix(.05, .55, float(np.clip((t - a) / (z - a), 0, 1))); cut(t, mix(1330, 1660, float(ease((t - a) / (z - a)))), mix(.92, 1.05, float(ease((t - a) / (z - a)))), w, 1.0, None, 1.0); im = G.end(bloom=.5, th=.75, vig=.4); big(im, t, a + .3, k, 72, 90, "First, the soil", 190); big(im, t, k, e, 72, 330, "100 mm", 300, IVORY); rise(im, t, k + .3, e, 84, 680, "just to be damp again: two months of rain", "s", 46, IVORY, by=12); big(im, t, e + .2, 999, 72, 90, "Nothing gets past", 190); credit(im, "Soil: our estimate from ERA5 rain and evaporation, via Open-Meteo.com. Ground drawn, not to scale"); return im
def chalk(t):
    a, z = S_("chalk"), b0("chalk2") - .3; u = float(ease((t - a - 1.2) / (z - a - 2.5))); k = cue("chalk1", "chalk") - .5; cut(t, mix(1050, 3750, u), mix(.80, 1.45, u), .55, .8, 3650, .8); im = G.end(bloom=.55, th=.7, vig=.4); big(im, t, a + .4, k, 72, 90, "And the third?", 190); big(im, t, k, 999, 72, 90, "Chalk", 300); rise(im, t, cue("chalk1", "holes", 0) - .3, 999, 84, 440, "full of holes, and the holes are full of water", "s", 46, IVORY, by=12); credit(im, "Drawn, not to scale"); return im
CK = np.array(PT["chalk"])
def lights(c, t, col, r=.0085, g=1.0): X = xyz(CK[:, 1], CK[:, 0], 2); tw = .82 + .18 * np.sin(t * 1.4 + np.arange(len(CK)) * 2.4); G.points(c, X, np.concatenate([lin(col) * 2.4 * (tw * g)[:, None] if np.ndim(g) else lin(col) * 2.4 * tw[:, None] * g, np.full((len(CK), 1), .95) * (g if np.ndim(g) == 0 else 1)], 1), np.full(len(CK), r))
def wells(t):
    a, z = b0("chalk2") - .3, Z_("chalk"); c = path([(a - 1, -.9, 52.3, 1150, 24, -6, 34, .14, 0), (z + 1, -.8, 51.4, 640, 42, 8, 34, .14, 0)], 1.3)(t); britain(c, 320, .62, .1, lights=.3); lights(c, t, (70, 200, 255), .0100, float(ease((t - a) / 1.2))); im = G.end(bloom=.9, th=.5, vig=.35); head(im, t, a + .3, 999, "Every light is a real well in the chalk", "Old rain"); credit(im, f"246 chalk wells: {EA}. Land: NASA GIBS"); return im
CH = np.array(PT["chil"], float); CT = 1836 + (np.arange(len(CH)) + .5) / 12; _k = np.isfinite(CH) & (CH > 1); LV = PchipInterpolator(CT[_k], CH[_k])
def breathe(t):
    """the water in the chalk is the real level at Chilgrove, month by month since 1836"""
    a, z = S_("well"), Z_("well"); b, m3, b4 = b0("well2") - .4, b0("well3"), b0("well4") - .2; s = 1.0; g = lambda lv: 2560 + (77.2 - lv) * 40.0 if False else 2500 + (77.2 - lv) * 22.0
    q0 = cue("well1", "1836|thirty-six|eighteen") - .2; w1 = float(ease((t - b + .4) / 1.6)); span = np.exp(mix(np.log(26), np.log(1.30), w1)); e0 = float(np.clip((t - q0) / (b - q0 - .2), 0, 1)); mid = mix(1836.5 + 13, 2026.97 - 13, e0 * e0 * (3 - 2 * e0)); mid = mix(mid, 2026.50, w1); yr = mid + (np.arange(W) / W - .5) * span; lv = LV(np.clip(yr, CT[0], CT[-1])); y = g(lv); yc, sc = 2960, mix(1.12, 1.12, w1); off = np.zeros(W, np.float32)
    now = float(ease((t - b4) / 1.0)); cut(t, yc, sc, .55, 0, y.astype(np.float32), 0); Yp = lambda v: 720 + (g(v) - yc) * sc; Xp = lambda T: ((T - mid) / span + .5) * 2560
    im = G.end(bloom=.55, th=.7, vig=.35); credit(im, f"The water level at Chilgrove, West Sussex, month by month since 1836: {EA}. Rock drawn")
    if t < b + .3:
        k = fade(t, a + .4, b - .2); text(im, 78, 72, "The well at Chilgrove, Sussex", "s", 32, SAND, k); text(im, 72, 112, f"{int(np.clip(mid, 1836, 2026))}", "d", 230, IVORY, k)
        for yy in range(int(mid - span), int(mid + span)):
            if yy % 5 == 0 and 60 < Xp(yy + .5) < 2500: text(im, Xp(yy + .5), 1270, str(yy), "b", 34, IVORY, .85 * (1 - w1) * fade(t, q0 - .6), "m")
    F, N, D_ = 2026 + 1.5 / 12, 2026 + 10.5 / 12, CT[-1]; f = lambda T: float(LV(T)); q = H / 1440
    def dot(T, k, col):
        if k > .01: L = np.zeros(im.shape[:2], np.uint8); cv2.circle(L, (int(Xp(T) * q * 16), int(Yp(f(T)) * q * 16)), int(15 * q * 16), 255, -1, cv2.LINE_AA, 4); m = L[..., None] / 255. * k; im[:] = (im * (1 - m) + np.array(col) * m).astype(np.uint8)
    k1 = fade(t, b + 1.2); dot(F, k1, IVORY); text(im, Xp(F), Yp(f(F)) - 130, "February", "d", 72, IVORY, k1, "m"); n = cue("well2", "november") - .3; k2 = fade(t, n); dot(N, k2, GOLD); text(im, Xp(N) - 40, Yp(f(N)) + 40, "November", "d", 72, GOLD, k2, "m"); r = cue("well2", "40|forty") - .3; k3 = fade(t, r, b4 - .2)
    if k3 > .01:
        X0 = int(Xp(N) * q); y0, y1 = int(Yp(f(F)) * q), int(Yp(f(N)) * q) - int(26 * q); yy = int(mix(y1, y0, float(ease((t - r) / .9)))); L = np.zeros(im.shape[:2], np.uint8); cv2.line(L, (X0, y1), (X0, yy), 255, max(2, int(8 * q)), cv2.LINE_AA); m = L[..., None] / 255. * k3; im[:] = (im * (1 - m) + np.array(GOLD) * m).astype(np.uint8); text(im, Xp(N) - 70, (Yp(f(F)) + Yp(f(N))) / 2 - 150, "40 m", "d", 230, GOLD, k3, "r")
    if t > b4: k4 = fade(t, cue("well4", "turned") - .4); dot(D_, k4, BLUE); text(im, Xp(D_) + 30, Yp(f(D_)) - 250, "+2.5 m", "d", 120, BLUE, k4, "m"); big(im, t, cue("well4", "38|thirty-eight") - .4, 999, 1180, 170, "38 to go", 260, IVORY)
    return im
def falling(t):
    a, z = b0("well3") - .3, b0("well4") - .2; q = cue("well3", "most") - .4; c = path([(a - 1, -1.0, 52.0, 980, 26, -4, 34, .16, 0), (z + 1, -.9, 51.5, 700, 40, 8, 34, .16, 0)], 1.3)(t); britain(c, 325, .60, .1, lights=.2); u = float(ease((t - a - .3) / 1.0)); X = xyz(CK[:, 1], CK[:, 0], 2); dn = CK[:, 2] < 0; C = np.where(dn[:, None], lin((255, 110, 60)), lin((90, 220, 255))) * 2.4 * u; G.points(c, X, np.concatenate([C, np.full((len(X), 1), .95 * u)], 1), np.full(len(X), .0100)); im = G.end(bloom=.9, th=.5, vig=.35); head(im, t, a + .3, 999, "The same wells, through November", "Still falling"); big(im, t, q, 999, 72, 300, "2 in 3", 270, AMBER); credit(im, f"163 of 246 chalk wells were lower at the end of November than at the start: {EA}"); return im
def clock(t):
    """what a normal year pays in, and what the air can take back"""
    a, z = S_("clock"), b0("clock2") - .3; w = cue("clock1", "winter") - .6; q = H / 1440; mth = np.arange(-2, 14); R_ = PchipInterpolator(mth, [PT["normse"][i % 12] for i in mth]); T_ = PchipInterpolator(mth, [PT["et"][i % 12] for i in mth]); off = 8.0; N_ = W; x = np.linspace(0, 11.0, N_); g = (x + off) % 12; rr, th = R_(g), T_(g); up = float(ease((t - a - .2) / 1.6)); Y = lambda v: (1210 - v * 5.6) * q; yr, yt = Y(rr * up), Y(th * up); yy = np.arange(H, dtype=np.float32)[:, None]; im = np.empty((H, W, 3), np.float32); v = yy / H; im[:] = (np.array((13, 26, 58)) * (1 - v) + np.array((30, 48, 84)) * v)[:, None] if False else (np.array((13, 26, 58))[None, None] * (1 - v[..., None]) + np.array((34, 52, 88))[None, None] * v[..., None])
    aa = lambda e: np.clip(e + .5, 0, 1); B_ = aa(yy - yr[None]) * aa(Y(0) - yy); A_ = aa(yy - yt[None]) * aa(Y(0) - yy); gap = aa(yy - yr[None]) * aa(yt[None] - yy); hot = aa(yy - yt[None]) * aa(yr[None] - yy); lum = lambda e, col, k: e[..., None] * np.array(col, np.float32) * k
    gl = float(ease((t - w) / 1.0)); fl = .80 + .20 * np.sin(yy / (34 * q) - t * 5 + np.sin(np.arange(W)[None] / (120 * q)) * 2); im = im * (1 - np.minimum(A_, B_)[..., None] * .5) + lum(np.minimum(A_, B_), (40, 70, 110), .5) ; im = im * (1 - hot[..., None]) + lum(hot, (225, 96, 34), .85); im += lum(gap * fl, (40, 150, 255), .45 + .5 * gl); im += lum(np.exp(-((yy - yr[None]) / (3 * q)) ** 2), BLUE, .9) + lum(np.exp(-((yy - yt[None]) / (3 * q)) ** 2), AMBER, .9); nx = (11 + 25 / 31 - off - 0) / 11.0 * W; sw = np.exp(-((np.arange(W)[None] - nx) / (3 * q)) ** 2) * fade(t, cue("clock1", "now") - .3) * aa(yy - 420 * q) * aa(Y(0) - yy); im += lum(sw, (255, 255, 255), .8)
    G.begin(); G.image(((im / 255).clip(0, 3) ** 2.2).astype(np.float32)); im = G.end(bloom=.55, th=.6, vig=.3)
    for i in range(12):
        X = ((i + .0 + .5 - .5) / 11.0) * 2560
        if 60 < X < 2500: text(im, X, 1240, E.MON[int((i + off) % 12)][:3], "b", 34, IVORY, .9 * fade(t, a + .4), "m")
    head(im, t, a + .3, 999, "South east England, a normal year of rain against this year's thirst", "The window"); X = lambda m_: (m_ - off) / 11.0 * 2560; text(im, X(13.0), 560, "Rain wins", "d", 100, BLUE, fade(t, w), "m"); text(im, X(17.15), 690, "Thirst wins", "d", 100, IVORY, fade(t, a + 1.0), "m"); text(im, nx / q, 380 if False else 350, "Now", "d", 72, IVORY, fade(t, cue("clock1", "now") - .3), "m"); credit(im, f"Rain, 1991 to 2020: {MO}. Thirst, 2026: ERA5 via Open-Meteo.com"); return im
def outlook(t):
    a, z = b0("clock2") - .3, Z_("clock"); c = path([(a - 1, -.6, 52.2, 1050, 24, 8, 34, .14, 0), (z + 1, -.9, 52.0, 860, 34, -2, 34, .14, 0)], 1.3)(t); britain(c, 320, .56, .2, lights=.3); lights(c, t, (255, 150, 70), .0100); im = G.end(bloom=.9, th=.5, vig=.35); head(im, t, a + .3, 999, "The official outlook for the wells", "September 2027"); big(im, t, cue("clock2", "probably") - .3, 999, 72, 300, "Probably still low", 180, AMBER); credit(im, f"Across much of England, below normal is the most likely outcome: {EA}, November 2026"); return im
@lru_cache(1)
def pooltile():
    a = np.zeros((88, 176, 3), np.float32); a[:] = (.045, .075, .13); y, x = np.mgrid[0:88, 0:176]; p = (np.abs(x - 87.5) < 76) & (np.abs(y - 43.5) < 32); a[p] = (.05, .50, .70)
    for i in range(1, 8): a[(np.abs(y - 11.5 - i * 8) < .8) & p] = (.55, .85, .92)
    e = (np.abs(x - 87.5) < 79) & (np.abs(y - 43.5) < 35) & ~p; a[e] = (.70, .78, .80); return a
def pools(t):
    a, z = S_("fix"), b0("fix2") - .3; k = cue("fix1", "almost") - .4; r = cue("fix1", "more", 0) - .5; e = cue("fix1", "every") - .2; q = H / 1440; nx, ny = 47, 23; u = float(ease((t - r + .8) / 3.6)); zm = np.exp(mix(np.log(7.0), np.log(1.0), u)); cell = 2560 / 45.5 * zm; tl = pooltile(); X = ((np.arange(W) / q - 1280) / cell + nx / 2); Y = ((np.arange(H) / q - 930) / (cell * .56) + ny / 2); XX, YY = np.meshgrid(X.astype(np.float32), Y.astype(np.float32)); wob = .012 * np.sin(XX * 9 + t * 2) + .02 * np.sin(YY * 7 - t * 1.6); ux, uy = (XX % 1), (YY % 1); im = cv2.remap(cv2.resize(tl, None, fx=max(.35, min(4, cell * q / 176)), fy=max(.35, min(4, cell * q / 176)), interpolation=cv2.INTER_AREA if cell * q < 176 else cv2.INTER_CUBIC), (ux * 176 * max(.35, min(4, cell * q / 176))).astype(np.float32), ((uy + wob * .4) * 88 * max(.35, min(4, cell * q / 176))).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    i = np.floor(YY) * nx + np.floor(XX); on = (XX >= 0) & (XX < nx) & (YY >= 0) & (YY < ny) & (i < 1048); im = im * np.where(on, 1, .0)[..., None] + np.where(on, 0, 1)[..., None] * np.array((.045, .075, .13)); ca = (.5 + .5 * np.sin(XX * 21 + 2.4 * np.sin(YY * 9 + t)) * np.sin(YY * 17 - t * 1.4)) ** 3; im += (ca * .16)[..., None] * np.array((.4, .9, 1.0)) * (im[..., 2:] > .5); G.begin(); G.image((im * (1.0 - .35 * fade(t, a, r) - .30 * u)).astype(np.float32)); im = G.end(bloom=.4, th=.8, vig=.35)
    big(im, t, a + .3, k, 72, 100, "Stop spilling it", 210); big(im, t, k, r, 72, 100, "Almost a fifth", 240, GOLD); rise(im, t, k + .3, r, 84, 390, "of England's tap water leaks away", "s", 46, IVORY, by=12); big(im, t, r + .9, 999, 72, 100, "1,000 pools", 260, IVORY); big(im, t, e, 999, 1500, 145, "every day", 200, GOLD); credit(im, "2,621 million litres a day in 2025 to 2026: Ofwat. Each pool is an Olympic one"); return im
def build(t):
    a, z = b0("fix2") - .3, Z_("fix"); k = cue("fix2", "nine") - .3; m = cue("fix2", "carry") - .9; E.photo("bw05", .50, .52, .66, .50, .52, .42, (t - a) / (z - a), dim=1.2); im = G.end(bloom=.3, th=.92, vig=.5); big(im, t, a + .3, k, 72, 100, "None since 1992", 210); big(im, t, k, m, 72, 100, "Nine planned", 230, GOLD); big(im, t, m, 999, 72, 100, "Carry winter", 210, BLUE); big(im, t, m + .3, 999, 72, 330, "into summer", 210, GOLD); credit(im, f"New major reservoirs in England: Defra. Bewl Water, 27 May 2026. {E.S2}"); return im
def down(t):
    a, z = S_("close"), b0("end2") - .3; u = float(ease((t - a - .8) / (z - a - .6))); cut(t, mix(780, 4300, u), mix(.95, 1.30, u), mix(.55, .8, u), 1.0, 3500, 1.6); im = G.end(bloom=.55, th=.7, vig=.4, fade=1.0); credit(im, "Drawn, not to scale"); return im
def close(t):
    a, z = b0("end2") - .3, DUR; k = cue("end2", "still") - .5; m = cue("end2", "anybody") - .5; c = path([(a - 1, -1.6, 52.6, 1500, 30, 6, 34, 0, 0), (z + 1, -6, 53.5, 3300, 22, -8, 34, 0, 0)], 1.4)(t); sky("xmas", c, E.stamp("12220600"), a, t, 3, relief=3.4); f = 1 - float(ease((t - z + 1.4) / 1.3)); im = G.end(bloom=.7, th=.58, vig=.4, fade=f); big(im, t, k, m, 72, 100, "Still a hosepipe ban", 190); big(im, t, k + .2, m, 72, 310, "where you live?", 190, GOLD); big(im, t, m, z - 1.6, 72, 100, "What drought?", 190); big(im, t, m + .9, z - 1.6, 72, 310, "It's pouring!", 190, BLUE); credit(im, "Real clouds, 22 December 2026: EUMETSAT Meteosat") if t < z - 1.5 else None; return im
CUT = [(0, hook, 0), (b0("hook2") - .25, still, .5), (S_("lake"), lake, .5), (S_("green"), green, .5), (S_("july"), july, .5), (S_("high"), high, .5), (S_("thirst"), thirst, .5), (S_("flash"), flash, .5), (S_("res"), bewl, .5), (b0("res2") - .3, drain, .4), (S_("rain"), again, .5), (b0("rain2") - .25, three, .4), (S_("soil"), soil, .6), (S_("fill"), fill, .5), (S_("chalk"), chalk, .5), (b0("chalk2") - .3, wells, .5), (S_("well"), breathe, .5), (b0("well3") - .3, falling, .5), (b0("well4") - .2, breathe, .5), (S_("clock"), clock, .5), (b0("clock2") - .3, outlook, .5), (S_("fix"), pools, .5), (b0("fix2") - .3, build, .5), (S_("close"), down, .5), (b0("end2") - .3, close, .7)]
def frame(f):
    t = f / FPS; i = max(k for k, c in enumerate(CUT) if t >= c[0] - (c[2] / 2)); a, fn, d = CUT[i]; im = fn(t)
    if d and t < a + d / 2: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, CUT[i - 1][1](t), 1 - u, 0)
    return im
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        os.makedirs(sys.argv[2], exist_ok=True)
        for t in sys.argv[3:]:
            s = time.time()
            try: cv2.imwrite(f"{sys.argv[2]}/s{float(t):06.1f}.jpg", frame(int(round(float(t) * FPS)))[..., ::-1], [1, 92]); print(t, round(time.time() - s, 2), flush=True)
            except Exception as e: import traceback; print("FAILED", t, traceback.format_exc()[-700:], flush=True)
    if k == "--part":
        import subprocess, imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = int(round(DUR * FPS)); a, z = round(i * N / n), round((i + 1) * N / n); os.makedirs(o, exist_ok=True); fn = f"{o}/part_{i:03d}.mp4"
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-g", "60", fn], stdin=subprocess.PIPE); s = time.time()
        for f in range(a, z):
            p.stdin.write(frame(f).tobytes())
            if (f - a) % 60 == 0: print(f - a, z - a, round(time.time() - s), flush=True)
        p.stdin.close(); assert p.wait() == 0
