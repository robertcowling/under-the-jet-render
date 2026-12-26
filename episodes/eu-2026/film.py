"""Europe, 2026. No channel name in the picture. Every frame depends only on its own time.
python episodes/eu-2026/film.py --stills OUT t t ... | --part i n OUT   (UTJ_H=1440 for the final size, 720 to look)"""
import glob, json, os, subprocess, sys, time
from functools import lru_cache
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, ROOT)
from utj.gl import *; from utj.wind import Air, JET, ramp; from utj.type import *
DATA = os.environ.get("UTJ_DATA", f"{ROOT}/cache/gl/eu"); X_ = f"{DATA}/x"

H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; FPS = 60; TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
G = GL(W, H, float(os.environ.get("UTJ_SS", 1.0))); _end = G.end
def _soft_end(vig=.35, **k): return _end(vig=vig * .45, **k)             # corners stay light enough to read the map
G.end = _soft_end
def cue(b, w, n=0): return [x[0] for x in BT[b]["words"] if x[2].lower().strip(".,?!") in w.split("|")][n]
def b0(b): return BT[b]["start"]
def mix(a, b, u): return a + (b - a) * u
def lin(c): return (np.array(c, float) / 255) ** 2.2
def path(keys, sm=.55):
    ks = [k[0] for k in keys]; T = np.arange(ks[0] - 3, ks[-1] + 3, 1 / 60); A = np.array([k[1:] for k in keys], float); A[:, 2] = np.log(A[:, 2]); V = np.stack([gaussian_filter1d(np.interp(T, ks, A[:, i]), sm * 60, mode="nearest") for i in range(A.shape[1])], 1)
    def f(t): v = [np.interp(t, T, V[:, i]) for i in range(V.shape[1])]; v[2] = np.exp(v[2]); return Cam(*v[:5], fov=v[5] if len(v) > 5 else 32, shift=(v[6], v[7]) if len(v) > 7 else (0, 0))
    return f
def stamp(s): return float((np.datetime64(f"2026-{s[:2]}-{s[2:4]}T{s[4:6]}:{s[6:8]}") - np.datetime64("2026-01-01T00:00")).astype(int)) / 60
def iso(h): return str(np.datetime64("2026-01-01T00:00") + np.timedelta64(int(round(h * 60)), "m"))
MON = "January February March April May June July August September October November December".split()
def day(h): d = np.datetime64("2026-01-01T00:00") + np.timedelta64(int(round(h * 60)), "m"); s = str(d); return f"{int(s[8:10])} {MON[int(s[5:7]) - 1]}"
def spots(c, P_): return c.project(P_, 2560, 1440)
def mark(im, c, lo, la, big, small, a, dx=70, dy=-150, col=IVORY, size=92, an="l", h=.6):
    """a thin line from the place to its number"""
    if a < .01: return
    (x, y), ok = spots(c, xyz(lo, la, h)); 
    if not ok: return
    q = im.shape[0] / 1440; u = float(out(a)); p1 = np.array([x, y]) * q; p2 = p1 + np.array([dx, dy]) * q * u; L = np.zeros(im.shape[:2], np.uint8); cv2.line(L, tuple(np.round(p1 * 16).astype(int)), tuple(np.round(p2 * 16).astype(int)), 255, max(1, int(2.4 * q)), cv2.LINE_AA, 4); cv2.circle(L, tuple(np.round(p1 * 16).astype(int)), int(9 * q * 16), 255, max(1, int(2.6 * q)), cv2.LINE_AA, 4); k = L > 0; w = (L[k].astype(np.float32) / 255 * a)[:, None]; im[k] = im[k] * (1 - w) + np.array(col) * w
    s = 14 if an == "l" else -14; text(im, x + dx * u + s, y + dy * u - size * .95, big, "d", size, col, a, an); text(im, x + dx * u + s + (4 if an == "l" else -4), y + dy * u + size * .25, small, "s", 30, IVORY, a * .95, an)
def head(im, t, a, z, small, big): rise(im, t, a, z, 78, 72, small, "s", 32, SAND, by=12); rise(im, t, a + .12, z, 72, 112, big, "d", 100, IVORY)
def credit(im, txt, a=1.0): text(im, 72, 1369, txt, "s", 24, IVORY, .9 * a, shadow=1.6)
MT = "Clouds: EUMETSAT Meteosat"; S2 = "Contains modified Copernicus Sentinel data 2026"; TH = "Thermometers: NOAA GHCN"; RG = "Rain gauges: NOAA GHCN"; WG = "Air: NOAA GFS"; NL = "City lights: NASA"
_text = text
def text(im, x, y, txt, k="s", s=36, col=IVORY, a=1.0, an="l", track=0, dy=0.0, shadow=1.0, clip=None):
    small = k == "s" and s <= 50
    if small and s == 32: s = 36
    _text(im, x, y - (3 if small and s == 36 else 0), txt, k, s, col, a, an, track, dy, 1.55 if small else 1.15)
def rise(im, t, t0, t1, x, y, txt, k="d", s=120, col=IVORY, an="l", track=0, by=26): text(im, x, y, txt, k, s, col, fade(t, t0, t1, .6, .35), an, track, by * (1 - float(out((t - t0) / .9))))
# ── every real picture, one after another, never blended ──
WIN = {"feb"}; SK = set(json.load(open(f"{HERE}/bad.json"))) if os.path.exists(f"{HERE}/bad.json") else set()
BOX = dict(feb=(-40, 36, 24, 62), adam=(-14, 33, 14, 47), dome=(-34, 34, 42, 68), ecl=(-30, 32, 14, 54)); STEP = dict(feb=1 / 6, adam=1 / 6, dome=1 / 6)
@lru_cache(None)
def seq(n): f = sorted(x for x in glob.glob(f"{DATA}/{n}/h_*.jpg") if n + os.path.basename(x)[2:10] not in SK); return f, np.array([stamp(os.path.basename(x)[2:10]) for x in f])
@lru_cache(None)
def world(n): return np.ascontiguousarray(cv2.imread(f"{DATA}/misc/{n}.jpg")[..., ::-1])
WB = dict(eu=(-44, 28, 48, 74), md=(-14, 32, 32, 54))
SEA = np.array((14, 47, 82))
def tone(a): return 255 * np.clip(a / 255, 0, 1) ** .66                   # dusk, not midnight: dark ground is lifted, snow is not
@lru_cache(None)
def shores():
    """coasts, and the borders nobody disputes, as one list of short lines"""
    def cutup(R_, e):
        A_, B_ = [], []
        for q in R_:
            q = np.array([v[:2] for v in q], np.float32); k = (q[:, 0] > -46) & (q[:, 0] < 62) & (q[:, 1] > 24) & (q[:, 1] < 77)
            if k.sum() < 2: continue
            q = cv2.approxPolyDP(q[:, None], e, False)[:, 0]; k = (q[:, 0] > -46) & (q[:, 0] < 62) & (q[:, 1] > 24) & (q[:, 1] < 77); m = k[1:] & k[:-1]; A_.append(q[:-1][m]); B_.append(q[1:][m])
        a, b = np.concatenate(A_), np.concatenate(B_); return xyz(a[:, 0], a[:, 1], .6), xyz(b[:, 0], b[:, 1], .6)
    J = lambda n: json.load(open(f"{ROOT}/assets/geo/{n}.geojson", encoding="utf8"))["features"]; P_ = lambda g, t: [g["coordinates"]] if g["type"] == t else g["coordinates"]
    return cutup([r for f in J("ne_10m_land") for p in P_(f["geometry"], "Polygon") for r in p], .012), cutup([l for f in J("ne_10m_admin_0_boundary_lines_land") if {k.upper(): v for k, v in f["properties"].items()}["FEATURECLA"].startswith("International") for l in P_(f["geometry"], "LineString")], .008)
def outline(c, gain=1.0):
    """the shape of every country, fine and soft"""
    if gain < .01: return
    for (a, b), col, g, w in zip(shores(), ((150, 210, 245), (235, 225, 205)), (.62, .46), (.0025, .0021)): C = np.tile(np.r_[lin(col) * gain, g], (len(a), 1)); G.strips(c, a, b, C, C, np.full(len(a), w), np.full(len(a), w))
@lru_cache(None)
def rings(): return [np.array([v[:2] for v in r_], np.float64) for f in json.load(open(f"{ROOT}/assets/geo/ne_10m_land.geojson", encoding="utf8"))["features"] for p in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]) for r_ in p]
@lru_cache(8)
def water(B, w, h):
    """1 on the sea, from the true coastline: no specks"""
    m = np.zeros((h, w), np.uint8); q = np.array([w / (B[2] - B[0]), -h / (B[3] - B[1])]); P_ = [np.round((r_ - (B[0], B[3])) * q * 16).astype(np.int64).clip(-2 ** 28, 2 ** 28).astype(np.int32) for r_ in rings() if r_[:, 0].max() > B[0] and r_[:, 0].min() < B[2] and r_[:, 1].max() > B[1] and r_[:, 1].min() < B[3]]; cv2.fillPoly(m, P_, 255, cv2.LINE_AA, 4); return 1 - m.astype(np.float32) / 255
def globe():
    """the rest of the Earth in the same dusk, so a map has no edge"""
    a = cv2.imread(f"{ROOT}/assets/earth/day.jpg")[..., ::-1]; o = np.empty_like(a); wt = water((-180, -90, 180, 90), a.shape[1], a.shape[0])[..., None]
    for y in range(0, len(a), 512): q = a[y:y + 512].astype(np.float32); m = q.mean(2, keepdims=True); k = np.maximum(np.clip((q[..., 2:] - q[..., :1] - 5) / 14, 0, 1), wt[y:y + 512]); o[y:y + 512] = np.clip(tone(m + (q - m) * .82) * np.array((.94, .98, 1.04)) * .75 * (1 - k) + SEA * 1.15 * k, 0, 255)
    G.texture("day", o, wrap=True)
globe()
def cutout(src, B, w, h):
    """a piece of the world map at any size; only the piece is worked on"""
    a = world(src); b = WB[src[:-3]]; q = a.shape[1] / (b[2] - b[0]); r = a.shape[0] / (b[3] - b[1]); m = (B[2] - B[0]) * q / w; x0, y0 = max(0, int((B[0] - b[0]) * q) - 24), max(0, int((b[3] - B[3]) * r) - 24); a = a[y0:int((b[3] - B[1]) * r) + 24, x0:int((B[2] - b[0]) * q) + 24].astype(np.float32); a = cv2.GaussianBlur(a, (0, 0), .45 * m) if m > 1.4 else a; return cv2.warpAffine(a, np.float32([[m, 0, (B[0] - b[0]) * q - x0], [0, (B[3] - B[1]) * r / h, (b[3] - B[3]) * r - y0]]), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
def under(B): b = WB["md"]; return "md" if B[0] >= b[0] and B[2] <= b[2] and B[1] >= b[1] and B[3] <= b[3] else "eu"
@lru_cache(3)
def land(B, w, h, lights=1.0, day_=1.0):
    """land by moonlight, sea blue, the real city lights on top"""
    s = under(B); a = cutout(s + "_bm", B, w, h); g = a.mean(2, keepdims=True); sea = np.maximum(cv2.GaussianBlur(np.clip((a[..., 2:] - a[..., :1] - 5) / 14, 0, 1).astype(np.float32), (0, 0), .8), water(tuple(B), w, h))[..., None]; a = g + (a - g) * .72; a = (tone(a) * np.array((.80, .84, .90)) * (1 - sea) + (a * np.array((.34, .48, .50)) + SEA) * sea) * day_; n = np.clip(cutout(s + "_nt", B, w, h) - 26, 0, 255); n = n.max(2, keepdims=True) * np.array((1.0, .76, .50)); return np.clip(a, 0, 255).astype(np.float32), np.clip(n * lights, 0, 255).astype(np.float32)
@lru_cache(None)
def clear(n): k = np.load(f"{DATA}/x/clear_{n}.npy").astype(np.float32); return np.clip(k, 250 if n in WIN else 270, 293)
def irs(z, n):
    """cloud-top temperature, against the clear ground's, to a white, modelled cloud and its height"""
    h_, w_ = z.shape; k = 305 - .4 * cv2.GaussianBlur(z.astype(np.float32), (0, 0), .8); T0 = cv2.resize(clear(n), (w_, h_), interpolation=cv2.INTER_CUBIC) - 5; c = np.clip((T0 - k) / np.maximum(T0 - 216, 30), 0, 1); t = k - cv2.GaussianBlur(k, (0, 0), 7); m = np.clip(.62 * np.clip(c * 1.35, 0, 1) ** .9 + .22 * np.clip((225 - k) / 35, 0, 1) - t * .022 * np.clip(c * 2, 0, 1), 0, .92); h = np.clip((T0 - 2 - k) / np.maximum(T0 - 200, 40), 0, 1).astype(np.float32); M_ = np.clip(m * 1.12, 0, 1)[..., None]
    s = 2 if w_ < 1400 else 1; W_, H_ = w_ * s, h_ * s; up = lambda x: cv2.resize(x, (W_, H_), interpolation=cv2.INTER_CUBIC); m, M_ = np.clip(up(m), 0, 1), np.clip(up(M_[..., 0]), 0, 1)[..., None]
    return np.clip(m[..., None] * np.array((222, 232, 250), np.float32) + land(BOX[n], W_, H_)[0] * (1 - M_) ** 1.5 + land(BOX[n], W_, H_)[1] * np.clip(1 - M_ * 2.6, 0, 1), 0, 255).astype(np.uint8), cv2.GaussianBlur(cv2.medianBlur(h, 3), (0, 0), 1.6)
def sat(n, h):
    f, T = seq(n); i = int(np.abs(T - h).argmin()); key = f"{n}{i}"
    if G.satname != key: G.satellite(key, *irs(cv2.imread(f[i], 0), n))
    return T[i]
SUNW = xyz(-70, 30)
def cloud(n, c, h, relief=3.4, sun=SUNW, **k): s = sat(n, h); q = dict(bb=BOX[n], sun=sun, sunk=.7, relief=relief, haze=.85, night=1.3, world=1.0, steps=84, tint=(1, 1, 1), lights=1); ol = k.pop("ol", 1.0); q.update(k); G.earth(c, **q); outline(c, ol); return s
def play(n, h0, t0, t, every=1): return h0 + max(0, int((t - t0) * 60 + 1e-4) // every) * STEP[n]
def clock(h, off): m = int(round((h + off) * 60)) % 1440; q = m // 60; return f"{(q - 1) % 12 + 1}:{m % 60:02d} {'pm' if q > 11 else 'am'}"
# ── ground pictures ──
@lru_cache(4)
def pic(n): return cv2.imread(f"{DATA}/s2/{n}.jpg")[..., ::-1]
@lru_cache(3)
def soft(n, s): a = pic(n).astype(np.float32) / 255; return cv2.GaussianBlur(a, (0, 0), s) if s else a
def view(n, x0, y0, w0, x1, y1, w1, u):
    h, w = pic(n).shape[:2]; vw = np.exp(mix(np.log(w0), np.log(w1), u)) * w; q = vw / W; D_ = soft(n, round(.55 * max(w0, w1) * w / W, 2) if max(w0, w1) * w / W > 1.3 else 0); x = mix(x0, x1, u) * w - vw / 2; y = mix(y0, y1, u) * h - vw * 9 / 32; return np.clip(cv2.warpAffine(D_, np.float32([[q, 0, x], [0, q, y]]), (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0, 1) ** 2.2
def photo(n, *k, dim=1.0, tone=(1, 1, 1)): G.begin(); G.image((view(n, *k) * dim * np.array(tone)).astype(np.float32))
def wipe(n0, n1, *k, at=0.0, dim=1.0):
    """the same view on two days: a line crosses, nothing is mixed"""
    a = view(n0, *k) if at < 1 else 0
    if at > 0: b = view(n1, *k); X = np.arange(W)[None, :, None]; e = at * 1.02 * W; m = np.clip(e - X + .5, 0, 1); a = a * (1 - m) + b * m + np.exp(-((X - e) / (H / 500)) ** 2) * .9 * (0 < at < 1)
    G.begin(); G.image((a * dim).astype(np.float32))
RG_ = dict(eu=((-30, 32, 45, 72), 3700, 2400), med=((-12, 33, 32, 50), 4000, 1900), cen=((-6, 36, 40, 58), 4600, 2200))
@lru_cache(4)
def ground_pic(k, lights, g):
    B, w, h = RG_[k]; s = under(B); a = cutout(s + "_bm", B, w, h); m = a.mean(2, keepdims=True); sea = np.maximum(cv2.GaussianBlur(np.clip((a[..., 2:] - a[..., :1] - 5) / 14, 0, 1).astype(np.float32), (0, 0), .8), water(tuple(B), w, h))[..., None]; a = tone(m + (a - m) * .82) * np.array((.94, .98, 1.04)) * (.50 + .55 * g) * (1 - sea) + SEA * (1.15 if g > .2 else .95) * sea; n = np.clip(cutout(s + "_nt", B, w, h) - 26, 0, 255); return np.clip(a + n.max(2, keepdims=True) * np.array((1.0, .74, .42)) * lights, 0, 255).astype(np.uint8)
def lay(name, k, im_, c, ol=1.0, **q_):
    if G.satname != name: G.satellite(name, im_())
    q = dict(bb=RG_[k][0], relief=0, sunk=0, haze=.75, world=1.0, night=.9, steps=2, tint=(1, 1, 1)); q.update(q_); G.earth(c, **q); outline(c, ol)
def base(k, c, g=.55, lights=0.0, **q_): lay(f"g{k}{g}{lights}", k, lambda: ground_pic(k, lights, g), c, **q_)
# ── stations, Celsius ──
_z = np.load(f"{ROOT}/cache/gl/world/misc/daily.npz")["a"]; _J = json.load(open(f"{ROOT}/cache/gl/world/misc/daily.json", encoding="utf8")); _k = [i for i, j in enumerate(_J) if -25 < j[3] < 46 and 33 < j[2] < 72]; DY = np.where(_z[_k] < -9000, np.nan, _z[_k]).astype(np.float32) / 10; NM = [_J[i][1] for i in _k]; LA, LO = np.array([_J[i][2] for i in _k]), np.array([_J[i][3] for i in _k]); del _z
def dn(m, d): return int((np.datetime64(f"2026-{m:02d}-{d:02d}") - np.datetime64("2026-01-01")).astype(int))
NAR, DRE, PIN, NAP, BRE = [NM.index(n) for n in ("SALLA NARUSKA", "DREWITZ BEI BURG", "PINSK", "NAPLES", "BREKKE I SOGN")]
@lru_cache(None)
def picks(v, a, z, box=(-25, 33, 46, 72)):
    """stations with a nearly full record for these days, those that disagree wildly with their neighbours left out"""
    x = DY[:, v, a:z]; k = np.where((np.isfinite(x).mean(1) > .8) & (LO > box[0]) & (LO < box[2]) & (LA > box[1]) & (LA < box[3]))[0]; m = np.nanmean(x[k], 1); P = np.stack([LO[k] * .8, LA[k]], 1); ok = np.ones(len(k), bool)
    for i in range(len(k)):
        d = np.hypot(*(P - P[i]).T); q = (d < 1.0) & (d > 0)
        if q.sum() >= 4: ok[i] = abs(np.median(m[q]) - m[i]) < 12
    k = k[ok]; return k, xyz(LO[k], LA[k], 2)
def daily(v, a, z, d, box=(-25, 33, 46, 72)):
    k, X = picks(v, a, z, box); i = int(d); u = float(ease((d - i - .70) / .30)); p, q = DY[k, v, i], DY[k, v, min(i + 1, DY.shape[2] - 1)]; return k, X, p * (1 - u) + q * u
TR = [(-42, (205, 170, 255)), (-30, (150, 120, 255)), (-12, (70, 130, 255)), (0, (60, 200, 235)), (12, (120, 225, 150)), (22, (250, 215, 100)), (30, (255, 150, 60)), (36, (255, 75, 50)), (41, (255, 45, 95)), (48, (255, 120, 215))]
NR = [(4, (60, 120, 255)), (12, (70, 190, 250)), (17, (150, 220, 200)), (20, (250, 215, 120)), (24, (255, 140, 60)), (28, (255, 60, 60)), (32, (255, 90, 190))]
def tcol(v, R_=TR): x = [q[0] for q in R_]; return np.stack([np.interp(v, x, [q[1][i] for q in R_]) for i in range(3)], -1)
def quiet(c, X):
    """lights that sit behind the heading step back"""
    xy, _ = spots(c, X); d = np.maximum(xy[:, 0] - 1230, xy[:, 1] - 235); return .10 + .90 * ease(d / 130 + .5)
def dots(c, X, v, size, glow=2.5, R_=TR): k = np.isfinite(v); o = np.argsort(v[k]); f = quiet(c, X[k])[:, None]; G.points(c, X[k][o], np.concatenate([lin(tcol(v[k], R_)) * glow * f, np.full((k.sum(), 1), .97) * f], 1)[o], np.asarray(size) * 1.12)
def warm(v, R_=TR): return tuple(tcol(v, R_) * .55 + 115)
# ── wind and wet air ──
@lru_cache(None)
def gfs(n): z = np.load(f"{DATA}/misc/{n}.npz"); return z["f"].astype(np.float32), (np.array(z["t"], "datetime64[h]") - np.datetime64("2026-01-01T00")).astype(float), z["lat"], z["lon"]
def field(n, j, h): f, T, la, lo = gfs(n); i = int(np.clip(np.searchsorted(T, h, "right") - 1, 0, len(T) - 2)); u = float(np.clip((h - T[i]) / (T[i + 1] - T[i]), 0, 1)); return f[i, j] * (1 - u) + f[i + 1, j] * u
@lru_cache(None)
def air(n, lev, h0, per, secs, num, life, trail, reach, box, seed=5, height=10.): f, T, la, lo = gfs(n); s = np.stack([[cv2.GaussianBlur(x, (0, 0), .8) for x in q] for q in f[:, lev:lev + 2]]); return Air(s[:, 0], s[:, 1], la, lo, T, lambda k: h0 + max(k, -200) / 60 * per, int(secs * 60) + 60, n=num, life=life, trail=trail, reach=reach, box=box, seed=seed, height=height)
WET = ramp([(20, 70, 160), (30, 130, 220), (60, 205, 245), (190, 250, 255)])
def wet(n, h, g=.5, lights=.8, k="med", lo_=12, hi_=42):
    """the water in the air, as light over the map"""
    B, w, H_ = RG_[k]; w, H_ = w // 2, H_ // 2; p = field(n, 2, h); la, lo = gfs(n)[2:]; m = np.float32([[(B[2] - B[0]) / w / .5, 0, (B[0] - lo[0]) / .5], [0, (B[3] - B[1]) / H_ / .5, (la[0] - B[3]) / .5]]); q = np.clip((cv2.GaussianBlur(cv2.warpAffine(p, m, (w, H_), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), (0, 0), 5) - lo_) / (hi_ - lo_), 0, 1)
    a = cv2.resize(ground_pic(k, lights, g), (w, H_), interpolation=cv2.INTER_AREA).astype(np.float32); s = [(0, (10, 24, 60)), (.35, (14, 70, 140)), (.6, (18, 130, 190)), (.8, (60, 195, 215)), (1, (190, 245, 235))]; L = np.stack([np.interp(np.linspace(0, 1, 512), [x[0] for x in s], [x[1][i] for x in s]) for i in range(3)], -1).astype(np.float32); C = L[(q * 511).astype(int)]; al = (np.clip(q * 1.5, 0, 1) ** 1.1 * .66)[..., None]; o = a * (1 - al * .75) + C * al
    G.satellite(f"wet{n}{h:.4f}", np.clip(o, 0, 255).astype(np.uint8))
# ── rivers of light ──
RV = np.load(f"{X_}/rivers.npz")
@lru_cache(None)
def rpath(n): p = RV[n]; return xyz(p[:, 0], p[:, 1], 1.5), np.arange(len(p)) / len(p), len(p)
@lru_cache(None)
def rall(): p = RV["all"]; p = p[(p[:, 0] > -12) & (p[:, 0] < 45) & (p[:, 1] > 35)]; return xyz(p[:, 0], p[:, 1], 1.2), xyz(p[:, 2], p[:, 3], 1.2)
def river(c, n, t, gain=1.0, col=(60, 190, 255), width=.0034, to=1.0, flow=1.0):
    """source to sea, with light running down it"""
    if gain < .01 or to <= 0: return
    X, u, N_ = rpath(n); k = np.arange(N_) / 60.; p = (k - t * 1.1) % 3.2; pulse = np.exp(-((3.2 - p) / .55)) + np.exp(-p * 9); e = gain * np.clip((to - u) * 40, 0, 1) * (.42 + 1.5 * flow * pulse) * np.clip(u * 12 + .3, 0, 1); C = np.concatenate([lin(col)[None] * (e * 1.6)[:, None], e[:, None]], 1); w = width * (.55 + .75 * u); G.strips(c, X[:-1], X[1:], C[:-1], C[1:], w[:-1], w[1:])
def rivers(c, gain=.35, col=(40, 120, 230), width=.0011):
    a, b = rall(); C = np.tile(np.r_[lin(col) * gain * 1.5, gain], (len(a), 1)); G.strips(c, a, b, C, C, np.full(len(a), width), np.full(len(a), width))
# ── the land that feeds the river, and how much rain it got ──
BS = np.load(f"{DATA}/misc/basin.npz"); RN = np.load(f"{X_}/rain.npz")
@lru_cache(None)
def mask(which, k):
    B, w, h = RG_[k]; b = BS["box"]; m = BS[which].astype(np.float32); q = np.float32([[(B[2] - B[0]) / w / .02, 0, (B[0] - b[0]) / .02], [0, (B[3] - B[1]) / h / .02, (b[3] - B[3]) / .02]]); m = cv2.GaussianBlur(cv2.warpAffine(m, q, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), (0, 0), 4); return np.clip((m - .5) * 3 + .5, 0, 1), np.exp(-((m - .5) / .22) ** 2)
def basin(which, k="cen", g=.6, edge=(90, 200, 255)):
    m, e = mask(which, k); a = ground_pic(k, .35, g).astype(np.float32); return np.clip(a * (.62 + .62 * m)[..., None] + e[..., None] * np.array(edge) * .75, 0, 255).astype(np.uint8)
@lru_cache(None)
def rainmap(nm, k):
    B, w, h = RG_[k]; la, lo = RN["lat"], RN["lon"]; f = np.nan_to_num(RN[nm], nan=1.0).astype(np.float32); s = 1 if la[0] > la[-1] else -1; f, la = f[::s], la[::s]; q = np.float32([[(B[2] - B[0]) / w / 2.5, 0, (B[0] - lo[0]) / 2.5], [0, (B[3] - B[1]) / h / 2.5, (la[0] - B[3]) / 2.5]]); return cv2.warpAffine(f, q, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
def dry(nm, k, g=.62):
    r = rainmap(nm, k); a = ground_pic(k, .3, g).astype(np.float32); s = [(.45, (255, 120, 40)), (.65, (225, 130, 55)), (.85, (150, 110, 70)), (1.0, (80, 90, 100)), (1.2, (40, 120, 170)), (1.6, (40, 170, 235))]; C = np.stack([np.interp(r, [x[0] for x in s], [x[1][i] for x in s]) for i in range(3)], -1); al = np.clip(np.abs(r - 1) * 1.7, 0, .72)[..., None]; L = a.mean(2, keepdims=True); sea = (a[..., 2:] - a[..., :1] > 12) * 1.0; al = al * (1 - cv2.GaussianBlur(sea.astype(np.float32), (0, 0), 1.5)[..., None]); return np.clip(a * (1 - al) + C * (.24 + L / 185) * al, 0, 255).astype(np.uint8)
@lru_cache(None)
def sst(): z = np.load(f"{ROOT}/cache/gl/world/misc/sst.npz"); a = z["a"]; return a, np.array([(np.datetime64(t) - np.datetime64("2026-01-01")).astype(int) for t in z["t"]], float)
SEAC = [(-3, (40, 90, 220)), (-1, (40, 110, 190)), (0, (24, 60, 100)), (1, (92, 70, 66)), (2, (170, 98, 48)), (3, (188, 78, 44)), (4.5, (196, 66, 84)), (6, (225, 135, 145))]
@lru_cache(None)
def seaclip(i): A, T = sst(); q = A[i][SY0:SY1, SX].astype(np.float32); k = (A[i][SY0:SY1, SX] > -128).astype(np.float32); f = q * k; b, d = cv2.GaussianBlur(f, (0, 0), 1.0), cv2.GaussianBlur(k, (0, 0), 1.0); b2, d2 = cv2.GaussianBlur(f, (0, 0), 5), cv2.GaussianBlur(k, (0, 0), 5); w = np.clip(d * 2.2, 0, 1); return ((b / np.maximum(d, .02)) * w + (b2 / np.maximum(d2, .02)) * (1 - w)) / 10
SLO, SLA = np.arange(-20, 40, .25) + .125, np.arange(60, 28, -.25) - .125; SY0, SY1 = int((90 - SLA[0]) * 4), int((90 - SLA[-1]) * 4) + 1; SX = ((SLO % 360) * 4).astype(int)
def warmsea(d, k="med", g=.42):
    """how much warmer than usual the sea is"""
    B, w, h = RG_[k]; A, T = sst(); i = int(np.clip(np.searchsorted(T, d, "right") - 1, 0, len(T) - 2)); u = float(np.clip((d - T[i]) / (T[i + 1] - T[i]), 0, 1)); f = seaclip(i) * (1 - u) + seaclip(i + 1) * u; w2, h2 = w // 2, h // 2; q = np.float32([[(B[2] - B[0]) / w2 / .25, 0, (B[0] - SLO[0]) / .25], [0, (B[3] - B[1]) / h2 / .25, (SLA[0] - B[3]) / .25]]); v = cv2.warpAffine(f, q, (w2, h2), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    L = np.stack([np.interp(np.linspace(-3, 6, 512), [x[0] for x in SEAC], [x[1][i] for x in SEAC]) for i in range(3)], -1).astype(np.float32); C = L[np.clip((v + 3) / 9 * 511, 0, 511).astype(int)]; a, s = seaground(k, g); return np.clip(a * (1 - s) + C * .80 * s, 0, 255).astype(np.uint8)
@lru_cache(None)
def seaground(k, g): B, w, h = RG_[k]; b = cv2.resize(cutout(under(B) + "_bm", B, w, h), (w // 2, h // 2), interpolation=cv2.INTER_AREA); s = np.clip((b[..., 2:] - b[..., :1] - 5) / 14, 0, 1)[..., 0]; return cv2.resize(ground_pic(k, .5, g), (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.GaussianBlur(s.astype(np.float32), (0, 0), .8)[..., None]
# ── the moon's shadow ──
@lru_cache(None)
def ecl(): z = np.load(f"{ROOT}/cache/gl/e/ecl.npz"); return {k: z[k] for k in z.files}
def shadow(h): z = ecl(); T = z["t"]; x = float(np.clip((h - T[0]) * 30, 0, len(T) - 1.001)); i = int(x); u = x - i; G.texture("ecl", cv2.GaussianBlur(cv2.resize((z["f"][i] * (1 - u) + z["f"][i + 1] * u), None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC), (0, 0), 3).astype(np.float32), mip=False)
def eclipse(c, h, **k):
    if G.satname != "ecl": z = cv2.imread(f"{DATA}/ecl/h_08121730.jpg", 0).astype(np.float32); G.satellite("ecl", cv2.imread(f"{DATA}/ecl/c_08121720.jpg")[..., ::-1], cv2.GaussianBlur(np.clip((z - 45) / 170, 0, 1), (0, 0), 1.8))
    shadow(h); q = dict(bb=BOX["ecl"], sun=sun_at("2026-08-12T17:00"), sunk=.40, relief=3, haze=.7, ecm=1, steps=80, night=1.0, world=.8, expo=1.25); q.update(k); G.earth(c, **q); outline(c, 1.2)
# ── the ruler in the river ──
from PIL import Image, ImageDraw, ImageFont
YT, YB, PS = 330, -380, 12                                  # the staff picture: centimetres from top to bottom, pixels a centimetre
@lru_cache(None)
def staff():
    n = (YT - YB) * PS; w = 34 * PS; im = Image.new("RGB", (w, n), (236, 233, 222)); d = ImageDraw.Draw(im); f = ImageFont.truetype(f"{ROOT}/assets/fonts/Inter-Bold.ttf" if os.path.exists(f"{ROOT}/assets/fonts/Inter-Bold.ttf") else "", 92); y = lambda c: (YT - c) * PS
    for c in range(YB, YT):
        if c < 0: continue
        k = c % 10
        if c % 2 == 0: d.rectangle([0, y(c + 1), w * (.30 if c % 10 else .44), y(c)], fill=(26, 28, 34))
        if c % 10 == 0: s = str(c); b = d.textbbox((0, 0), s, font=f); d.text((w - 26 - b[2], y(c) - 20 - b[3]), s, font=f, fill=(190, 36, 34) if c == 0 else (26, 28, 34))
    a = np.asarray(im).astype(np.float32) / 255; g = np.random.default_rng(3); r = cv2.resize(g.normal(0, 1, (n // 40, w // 40 + 2)).astype(np.float32), (w, n), interpolation=cv2.INTER_CUBIC); r2 = cv2.resize(g.normal(0, 1, (n // 260, 3)).astype(np.float32), (w, n), interpolation=cv2.INTER_CUBIC); a *= (1 + .035 * r + .07 * r2)[..., None]; X = np.linspace(-1, 1, w)[None, :, None]; a *= 1 - .22 * np.abs(X) ** 6; cy = (YT - np.arange(n) / PS)[:, None, None]; m = np.clip((20 - cy) / 60 + .12 * r2[..., None], 0, 1); a = a * (1 - .42 * m) + np.array((.30, .33, .20)) * .42 * m; low = cy < 0; a = np.where(low, a * np.array((.42, .43, .40)), a); return a ** 2.2
@lru_cache(None)
def stone():
    """the embankment: big worn blocks"""
    s = 4; w, n = 760 * s, (YT - YB) * s; g = np.random.default_rng(8); f = np.zeros((n, w), np.float32)
    for q, a in ((160, .5), (60, .35), (22, .25), (8, .2), (3, .14)): f += cv2.resize(g.normal(0, 1, (n // q + 3, w // q + 3)).astype(np.float32), (w, n), interpolation=cv2.INTER_CUBIC) * a
    t = np.ones((n, w), np.float32); e = np.zeros((n, w), np.float32); r = 46 * s
    for j in range(n // r + 1):
        x = -int(g.uniform(0, 90 * s)); y0 = j * r; e[max(0, y0 - 3):y0 + 3] = 1
        while x < w: b = int(g.uniform(70, 130) * s); t[y0:y0 + r, max(0, x):x + b] = g.uniform(.78, 1.18); e[y0:y0 + r, max(0, x - 3):max(0, x + 3)] = 1; x += b
    e = cv2.GaussianBlur(e, (0, 0), 3.5); h = f * .5 - e * 3.2; gy = np.gradient(cv2.GaussianBlur(h, (0, 0), 1.2), axis=0); gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 1.2), axis=1); v = np.clip(.40 * t * (1 + .16 * f) - 1.0 * gy * .5 + .35 * gx, .02, 1.2) * (1 - .55 * np.clip(e * 1.4, 0, 1)); cy = (YT - np.arange(n) / s)[:, None]; m = np.clip((60 - cy + 14 * f) / 80, 0, 1)
    c = v[..., None] * (np.array((.60, .47, .36)) * (1 - m[..., None]) + np.array((.27, .32, .20)) * m[..., None]); bed = np.clip((-300 + 9 * f - cy) / 6, 0, 1)[..., None]; peb = np.clip(.5 + .8 * f, .1, 1.4)[..., None] * np.array((.34, .29, .20)); return (np.clip(c * (1 - bed) + peb * bed, 0, 1.4) ** 1.5 * .8).astype(np.float32)
def ruler(t, lev, yc, pc, xo=0.0, bri=1.0):
    """the staff, the wall and the water. lev: level in cm; yc: centimetres at mid-screen; pc: screen pixels (of 1440) a centimetre; xo: where the staff stands, -1 to 1"""
    s = 2; w, h = W // s, H // s; q = pc * h / 1440; X, Y = np.meshgrid((np.arange(w, dtype=np.float32) - w / 2) / q, yc - (np.arange(h, dtype=np.float32) - h / 2) / q); L_ = lev + .32 * np.sin(X * .085 + t * 1.3) + .22 * np.sin(X * .21 - t * 1.9) + .10 * np.sin(X * .6 + t * 3.1); sub = np.clip((L_ - Y) * q * .8 + .5, 0, 1); dep = np.clip(lev - Y, 0, None); am = np.clip(dep / 25, 0, 1) * sub; dx = am * (.9 * np.sin(Y * .16 + t * 1.5 + X * .02) + .5 * np.sin(Y * .37 - t * 2.1)); dy = am * .5 * np.sin(X * .13 + t * 1.2 + Y * .05); x, y = X + dx, Y + dy
    bg = cv2.remap(stone(), ((x + 380 + 40) * 4).astype(np.float32), ((YT - y) * 4).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); xs = xo * 1280 / pc; sx = x - xs; ST = staff(); mx = (sx + 17) * PS; my = (YT - y) * PS; st = cv2.remap(ST if pc * h / 1440 > 5 else staffs(), (mx if pc * h / 1440 > 5 else mx / 3).astype(np.float32), (my if pc * h / 1440 > 5 else my / 3).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); on = np.clip((17 - np.abs(sx)) * q + .5, 0, 1); sh = np.exp(-np.clip(np.abs(sx - 5) - 15, 0, None) / 6) * .55
    lx = np.exp(-((X - xs + 60) / (900 / pc * 1.6)) ** 2 - ((Y - (yc + 300 / pc)) / (1500 / pc)) ** 2); light = (.20 + 1.0 * lx)[..., None] * np.array((1.12, .92, .70)); im = bg * light * (1 - sh * (1 - on))[..., None] * 1.25; im = im * (1 - on[..., None]) + st * light * 1.05 * on[..., None]
    ab = np.exp(-dep[..., None] * np.array((.020, .0085, .0075))); ca = (.5 + .5 * np.sin(X * .11 + 2.2 * np.sin(Y * .05 + t * .7) + t * .9)) * (.5 + .5 * np.sin(X * .17 - Y * .06 - t * 1.1)); wt = im * ab * np.array((.62, .92, .98)) * (1 + 1.1 * ca ** 3 * np.exp(-dep / 90))[..., None] + (1 - ab) * np.array((.004, .050, .066)) * (1 + .5 * lx[..., None]); im = im * (1 - sub[..., None]) + wt * sub[..., None]
    ed = np.exp(-((Y - L_) * q / 1.3) ** 2) * .55 + np.exp(-np.clip(L_ - Y, 0, None) * q / 9) * sub * .16; im += ed[..., None] * np.array((.75, .95, 1.0)) * (.35 + lx[..., None]); G.begin(); G.image((cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, None) * bri * 1.35).astype(np.float32)); return lambda cm: 720 - (cm - yc) * pc, 1280 + xo * 1280
@lru_cache(None)
def staffs(): return cv2.resize(cv2.GaussianBlur(staff().astype(np.float32), (0, 0), 1.3), None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
# ═════════════ scenes ═════════════
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]
def dated(im, t, a, d, small): text(im, 78, 72, small, "s", 32, SAND, fade(t, a + .4)); text(im, 72, 112, day(24 * int(d + .02) + 1), "d", 100, IVORY, fade(t, a + .4))
H1, H2 = 3.55, 4.72                                             # the dive reaches the city; the gauge
def fall(t):
    """one unbroken fall: Budapest stays the target, and the view closes on it as the height drops"""
    c = path([(-2, 0, 0, 5300, 14, -4, 36, 0, 0), (1.45, 0, 0, 4500, 18, 0, 36, 0, 0), (3.75, 0, 0, 60, 8, 8, 36, 0, 0), (6, 0, 0, 60, 8, 8, 36, 0, 0)], .42)(t); w = (c.dist - 60) / 4600; k = c.key; return Cam(19.045 - 11 * w, 47.495 + 3.0 * w, *k[2:])
def dive(t):
    """the cover's view on the first frame, the real jet of 2 October, then straight down to the Danube at Budapest"""
    A = air("jet_oct2", 0, stamp("10020900"), 5.0, 6, 15000, 230, 90, 330., (-50, 55, 24, 74), 5, 10.); c = fall(t); d = np.log(c.dist); near = float(ease((np.log(3600) - d) / 1.1)); base("cen", c, g=.5, lights=.95, satmix=near, night=1.5, world=1.0, tint=(1, 1, 1), haze=1.1); river(c, "danube", t + 1.2, 1.5 * near * float(ease((d - np.log(120)) / .7)), width=.0058); A.draw(G, c, t * 60, JET, gain=.90 * float(ease((d - np.log(900)) / 1.1)), width=.0022, floor=14, full=78); im = G.end(bloom=.95, th=.45, vig=.35, sat=1.12); credit(im, "Wind: NOAA GFS, 2 October 2026. " + NL); return im
def city(t): photo("budapest_0930", .50, .50, .96, .508, .47, .30, float(out((t - H1 + .2) / 2.2)) * .8, dim=1.05); im = G.end(bloom=.3, th=.9, vig=.6); credit(im, "Budapest, 30 September 2026. " + S2); return im
def dip(t):
    z = b0("hook2") - .2; u = float(ease((t + 1) / (z + 2.5))); ruler(t, -2, mix(17, 7, u), mix(15.5, 12.5, u), .42); im = G.end(bloom=.5, th=.7, vig=.55); text(im, 140, 300, "−2 cm", "d", 400, IVORY, fade(t, cue("hook1", "minus") - .2, 99, .3)); credit(im, "The river gauge at Budapest, drawn to scale. Reading: Hungarian water service"); return im
def hook(t):
    S = [(0, dive, 0), (H1, city, .3), (H2, dip, .3)]; i = max(k for k, s in enumerate(S) if t >= s[0] - s[2] / 2); a, fn, d = S[i]; im = fn(t)
    if d and t < a + d / 2: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, S[i - 1][1](t), 1 - u, 0)
    k = cue("hook1", "budapest"); rise(im, t, .12, k - .35, 1280, 180, "2 October 2026", "d", 230, IVORY, "m"); rise(im, t, k - .1, H2 - .2, 1280, 180, "Budapest", "d", 300, IVORY, "m"); return im
def hook2(t):
    a, z = b0("hook2") - .2, b0("hook3") - .25; photo("budapest_0930", .50, .50, .92, .505, .47, .50, (t - a) / (z - a), dim=1.0); im = G.end(bloom=.3, th=.9, vig=.7); k = cue("hook2", "they've|they") - .2; rise(im, t, a + .2, k, 1280, 520, "Less than nothing", "d", 230, IVORY, "m"); rise(im, t, k + .1, 999, 72, 110, "200 years of readings", "d", 130, IVORY); rise(im, t, cue("hook2", "dropped") - .2, 999, 80, 290, "and never one below the bottom", "s", 46, IVORY, by=12); credit(im, "Budapest, 30 September 2026. " + S2); return im
def h42(t):
    a = b0("hook3") - .25; k = cue("hook3", "minus") - .2; c = path([(a - 1, 22, 62.5, 2300, 26, -10, 32, 0, 0), (a + 6, 28, 66.6, 1200, 38, 4, 32, 0, 0)], .8)(t); base("eu", c, g=.42, lights=.7); q, X, v = daily(2, dn(1, 5), dn(1, 14), dn(1, 9)); dots(c, X, v, .0100); im = G.end(bloom=1.0, th=.5, vig=.5); text(im, 1280, 200, "−42°C", "d", 380, warm(-34), fade(t, k, 99, .3), "m"); rise(im, t, k + .3, 99, 1280, 660, "Finland", "s", 56, IVORY, "m"); credit(im, TH); return im
def h48(t):
    a = cue("hook3", "plus") - .25; c = path([(a - 1, 10.5, 42.5, 2100, 30, -14, 32, 0, 0), (a + 4, 9.2, 40.2, 1050, 44, 6, 32, 0, 0)], .8)(t); base("med", c, g=.12, lights=.2); q, X, v = daily(1, dn(7, 14), dn(7, 24), dn(7, 19)); dots(c, X, v, .0100); im = G.end(bloom=1.0, th=.5, vig=.5); text(im, 1280, 200, "48°C", "d", 380, warm(42), fade(t, a + .1, 99, .3), "m"); rise(im, t, a + .4, 99, 1280, 660, "Sardinia", "s", 56, IVORY, "m"); credit(im, TH); return im
def hecl(t):
    a = cue("hook3", "in", 2) - .2; z = cue("hook3", "and") - .3; h = np.interp(t, [a - .3, z + .3], [17.80, 18.52]); c = path([(a - 1, -9, 42, 2700, 26, 14, 34, 0, 0), (a + 5, -5, 40.6, 2000, 34, 24, 34, 0, 0)], .9)(t); eclipse(c, h); im = G.end(bloom=.8, th=.55, vig=.5); rise(im, t, cue("hook3", "sun") - .1, 99, 1280, 1080, "The sun went out", "d", 190, IVORY, "m"); credit(im, MT + ". Shadow of the moon: calculated"); return im
def hadam(t):
    a = cue("hook3", "and") - .3; h = play("adam", stamp("10180600"), a, t, 3); c = path([(a - 1, .8, 39.0, 1500, 34, -16, 34, 0, 0), (a + 7, -.2, 39.2, 850, 46, 6, 34, 0, 0)], .9)(t); cloud("adam", c, h, relief=3.6); im = G.end(bloom=.7, th=.6, vig=.5); rise(im, t, cue("hook3", "more") - .2, 99, 1280, 130, "A year of rain", "d", 220, IVORY, "m"); rise(im, t, cue("hook3", "two", 1) - .2, 99, 1280, 430, "in two days", "s", 60, IVORY, "m"); credit(im, MT + ". " + NL); return im
def hook4(t):
    a, z = b0("hook4") - .3, Z_("hook"); k = cue("hook4", "so") - .3; w = cue("hook4", "well") - .3; c = path([(a - 1, 14, 47.5, 3700, 18, -8, 34, 0, 0), (k, 15, 47.4, 2900, 28, 0, 34, 0, 0), (z + 1, 20.5, 46.4, 1800, 40, 12, 34, 0, 0)], 1.2)(t); base("eu", c, g=.34, lights=.55); rivers(c, .30 * float(ease((t - a) / 2))); river(c, "danube", t, 1.25, width=.0052, to=float(ease((t - a) / 3.4)) * 1.05); im = G.end(bloom=1.0, th=.45, vig=.5)
    text(im, 1280, 300, "Europe, 2026", "d", 290, IVORY, fade(t, a + .4, k - .2, .5), "m"); text(im, 1280, 640, "Your weather, wrapped", "d", 100, IVORY, fade(t, a + .8, k - .2, .5), "m"); rise(im, t, k + .2, w, 1280, 120, "How do you lose a river?", "d", 170, IVORY, "m"); rise(im, t, cue("hook4", "far") - .3, 999, 1280, 120, "Far too much water", "d", 170, ICE, "m"); credit(im, "Rivers: Natural Earth. " + NL); return im
def cold(t):
    a, z = S_("cold"), Z_("cold"); k = cue("cold1", "finnish") - .5; d = float(np.interp(t, [a, k + .3], [dn(1, 2), dn(1, 9)])); c = path([(a - 1, 14, 55, 4300, 12, -8, 32, 0, 0), (k - .5, 20, 61, 2900, 24, 0, 32, 0, 0), (z + 1, 28.6, 68.4, 1250, 40, 12, 32, .06, 0)], 1.1)(t); base("eu", c, g=.42, lights=.6); q, X, v = daily(2, dn(1, 1), dn(1, 14), d); dots(c, X, v, float(np.interp(c.dist, [1100, 4300], [.0112, .0056]))); im = G.end(bloom=.95, th=.5, vig=.45); dated(im, t, a, d, "Every light is a real thermometer. The night's low"); mark(im, c, LO[NAR], LA[NAR], f"−{abs(float(DY[NAR, 2, int(d + .02)])):.0f}°C", "Naruska, Finland", fade(t, k, 999, .5), 230, 60, warm(-34), 230, "l", 2); credit(im, TH); return im
JB = (-60, 40, 30, 68)
def jet(t):
    a, z = S_("wet"), cue("wet1", "france") - .3; h0 = stamp("02101220"); A = air("jet_feb", 0, h0, 5.0, z - a + 1, 9000, 220, 60, 320., JB, 5, 10.); h = h0 + (t - a) * 5.0; c = path([(a - 1, -14, 49, 4700, 20, -14, 34, 0, 0), (z + 1, -4, 48.6, 3300, 32, 2, 34, 0, 0)], 1.2)(t); s = cloud("feb", c, play("feb", h0, a, t, 2), relief=2.4); A.draw(G, c, (t - a) * 60, JET, gain=.60 * float(ease((t - a) / 1.4)), width=.0019, floor=26, full=78); im = G.end(bloom=.85, th=.52, vig=.45); head(im, t, a + .4, 999, "Real winds, about six miles up", "The jet stream"); credit(im, "Wind: NOAA GFS. " + MT); return im
def france(t):
    a, z = cue("wet1", "france") - .3, b0("wet2") - .25; h = play("feb", stamp("02090600"), a, t, 2); c = path([(a - 1, -4, 47.6, 2300, 32, -8, 34, 0, 0), (z + 1, 1.5, 46.8, 1650, 42, 8, 34, 0, 0)], .9)(t); cloud("feb", c, h); im = G.end(bloom=.65, th=.6, vig=.5); k = cue("wet1", "40") - .15; text(im, 72, 90, "40 days", "d", 300, IVORY, fade(t, k, 999, .3)); rise(im, t, k + .3, 999, 84, 440, "of rain in a row, across France: 14 January to 22 February", "s", 46, IVORY, by=12); credit(im, MT + ". Rain: Météo-France"); return im
@lru_cache(None)
def gauges():
    p = DY[:, 0, :273]; k = np.where((np.isfinite(p[:, :59]).mean(1) > .9) & (LO > 4) & (LO < 31) & (LA > 41) & (LA < 53))[0]; b = BS["box"]; m = BS["all"]; r = ((b[3] - LA[k]) / .02).astype(int); q = ((LO[k] - b[0]) / .02).astype(int); ok = (r >= 0) & (r < m.shape[0]) & (q >= 0) & (q < m.shape[1]); k, r, q = k[ok], r[ok], q[ok]; k = k[m[r, q] > 0]; return k, xyz(LO[k], LA[k], 2), np.nancumsum(p[k], 1)
RC = [(0, (30, 60, 130)), (40, (40, 110, 220)), (100, (60, 190, 250)), (180, (140, 235, 255)), (320, (240, 250, 255))]
def wetland(t):
    a, z = b0("wet2") - .25, Z_("wet"); c = path([(a - 1, 14, 47.8, 1750, 26, -8, 34, 0, 0), (z + 1, 17.5, 47.0, 1450, 36, 6, 34, 0, 0)], 1.0)(t); lay("b_all", "cen", lambda: basin("all", g=.50), c, night=.4); river(c, "danube", t, 1.1, width=.0046); k, X, C = gauges(); d = float(np.interp(t, [a + .2, z - 1.6], [0, 58])); i = int(d); v = C[:, i] * (1 - d + i) + C[:, min(i + 1, 272)] * (d - i); G.points(c, X, np.concatenate([lin(tcol(v, RC)) * 1.9, np.full((len(k), 1), .95)], 1), .0045 + .0105 * np.sqrt(np.clip(v, 0, 400) / 400)); im = G.end(bloom=.95, th=.5, vig=.45); text(im, 78, 72, "Every light is a rain gauge. The bigger it is, the more has fallen", "s", 32, SAND, fade(t, a + .4)); text(im, 72, 112, day(24 * d), "d", 100, IVORY, fade(t, a + .4)); credit(im, RG); return im
def tap(t):
    a, z = S_("tap"), b0("tap2") - .3; h = play("feb", stamp("02121200"), a, t, 2); c = path([(a - 1, 6, 48, 3000, 22, 0, 34, 0, 0), (z + 1, 11, 48, 2500, 28, 4, 34, 0, 0)], .9)(t); cloud("feb", c, h); f = 1 - .50 * float(ease((t - a - .9) / 1.2)); im = G.end(bloom=.5, th=.6, vig=.6, fade=f); rise(im, t, cue("tap1", "somebody") - .2, 999, 1280, 560, "And then it stopped", "d", 200, IVORY, "m"); credit(im, MT); return im
def feeds(t):
    a, z = b0("tap2") - .3, b0("tap3") - .3; k = cue("tap2", "and") - .3; c = path([(a - 1, 12.4, 48.0, 1500, 24, -10, 34, 0, 0), (k, 14.0, 47.8, 1150, 38, 0, 34, 0, 0), (z + 1, 15.6, 47.7, 1050, 44, 8, 34, 0, 0)], 1.2)(t); lay("b_up", "cen", lambda: basin("up", g=.80), c, night=.4); river(c, "danube", t, 1.25, width=.0058); im = G.end(bloom=.9, th=.5, vig=.45); head(im, t, a + .4, k, "Everything inside the line flows to one city", "The land above Budapest")
    for w, n, lo, la, dx, dy in (("black", "The Black Forest", 8.4, 48.1, 60, -250), ("alps", "The Alps", 11.2, 46.95, 40, 210), ("austria", "Austria", 14.6, 47.5, 90, -260)): mark(im, c, lo, la, n, "", fade(t, cue("tap2", w) - .2, k, .4), dx, dy, IVORY, 74)
    mark(im, c, 19.05, 47.5, "Budapest", "", fade(t, cue("tap2", "bridges") - .4, k, .4), 60, -200, ICE, 84); q = cue("tap2", "half") - .3; rise(im, t, k + .2, 999, 80, 100, "March to May", "s", 46, IVORY, by=12); rise(im, t, q, 999, 72, 160, "Half the normal rain", "d", 170, (255, 190, 130)); credit(im, "Rainfall: NOAA CMAP. Land and river: HydroBASINS, Natural Earth"); return im
def dome(t):
    a, z = b0("tap3") - .3, b0("tap4") - .3; h0 = stamp("06241000"); r = 5.0; A = air("jet_jun", 0, h0, r, z - a + 1, 9500, 240, 66, 330., (-34, 44, 32, 70), 5, 10.); c = path([(a - 1, 4, 50, 4300, 16, -6, 34, 0, 0), (z + 1, 7, 50.5, 3300, 28, 6, 34, 0, 0)], 1.2)(t); cloud("dome", c, play("dome", h0, a, t, 2), relief=2.6); A.draw(G, c, (t - a) * 60, JET, gain=.55 * float(ease((t - cue("tap3", "storms")) / 1.6) * .75 + .25) * float(ease((t - a) / 1.5)), width=.0018, floor=14, full=62); im = G.end(bloom=.8, th=.52, vig=.45); k = cue("tap3", "storms") - .3; head(im, t, a + .3, k, "Real clouds, real winds, in the last week of June", "High pressure"); head(im, t, k + .2, 999, "Follow the wind", "The storms go round it"); credit(im, MT + ". Wind: NOAA GFS"); return im
def brekke(t):
    a, z = b0("tap4") - .3, Z_("tap"); d = float(np.interp(t, [a + .3, cue("tap4", "metres") - .2], [59, 272])); p = np.nancumsum(DY[:, 0, 59:273], 1); k = np.where((np.isfinite(DY[:, 0, 59:273]).mean(1) > .9))[0]; i = int(d) - 59; v = p[k, i]; c = path([(a - 1, 4, 55, 3300, 20, -8, 34, 0, 0), (a + 5.5, 5.6, 60.6, 900, 44, 8, 34, .02, 0), (z + 1, 5.6, 60.9, 620, 50, 16, 34, .02, 0)], 1.2)(t); base("eu", c, g=.55, lights=.3); o = np.argsort(v); T_ = [(0, (190, 170, 150)), (150, (150, 165, 205)), (400, (70, 140, 245)), (900, (60, 190, 250)), (1500, (150, 240, 255)), (2300, (250, 252, 255))]; f = quiet(c, xyz(LO[k], LA[k], 2)[o])[:, None]
    s = float(np.interp(c.dist, [620, 3300], [1.7, .8])); G.points(c, xyz(LO[k], LA[k], 2)[o], np.concatenate([lin(tcol(v, T_))[o] * 1.9 * f, np.full((len(k), 1), .95) * f], 1), (.0042 + .0085 * np.sqrt(np.clip(v[o], 0, 2300) / 2300)) * s); im = G.end(bloom=.95, th=.5, vig=.45); text(im, 78, 72, "Every light is a rain gauge. Rain since 1 March", "s", 32, SAND, fade(t, a + .4)); text(im, 72, 112, day(24 * d + 1), "d", 100, IVORY, fade(t, a + .4)); mark(im, c, LO[BRE], LA[BRE], f"{int(np.nansum(DY[BRE, 0, 59:int(d) + 1])):,} mm", "Brekke, Norway", fade(t, cue("tap4", "brekke") - .2, 999, .5), -190, -60, ICE, 210, "r", 2); rise(im, t, cue("tap4", "drained") - .3, 999, 72, 1130, "Deeper than you are tall", "d", 110, IVORY); credit(im, RG); return im
def june(t):
    a, z = S_("heat"), b0("heat2") - .3; k = cue("heat1", "41|germany") - .3; m = cue("heat1", "two") - .1; d = float(np.interp(t, [a, k + .5, m, m + 1.4], [dn(6, 21), dn(6, 27), dn(6, 27), dn(6, 29)])); c = path([(a - 1, 6, 49, 3500, 16, -6, 32, 0, 0), (k + 1, 11.6, 51.4, 1500, 36, 2, 32, .05, 0), (m, 12.4, 51.6, 1300, 40, 8, 32, .05, 0), (m + 2.4, 24.8, 52.0, 1400, 38, 10, 32, .03, 0), (z + 1, 25.5, 52.2, 1200, 42, 16, 32, .03, 0)], 1.0)(t); base("eu", c, g=.10, lights=.2); q, X, v = daily(1, dn(6, 20), dn(7, 1), d); dots(c, X, v, float(np.interp(c.dist, [1200, 3500], [.0108, .0060]))); im = G.end(bloom=.95, th=.5, vig=.45); dated(im, t, a, d, "Every light is a real thermometer. The day's high")
    mark(im, c, LO[DRE], LA[DRE], "41.8°C", "Drewitz. Germany's record", fade(t, k, m + .7, .4), 170, -270, warm(41), 220, "l", 2); mark(im, c, LO[PIN], LA[PIN], "40.4°C", "Pinsk. The first 40 in Belarus", fade(t, cue("heat1", "belarus") - .2, 999, .4), -170, -270, warm(40), 220, "r", 2); credit(im, TH + ". Records: DWD, Belhydromet"); return im
def orani(t):
    a, z = b0("heat2") - .3, b0("naples1") - .3; k = cue("heat2", "and") - .3; d = float(np.interp(t, [a, k, k + 2.8], [dn(6, 29), dn(7, 2), dn(7, 19)])); c = path([(a - 1, 8, 48, 3400, 18, 4, 32, 0, 0), (k, 9, 45, 2700, 26, 0, 32, 0, 0), (z + 1, 9.0, 40.3, 640, 50, 14, 32, .08, 0)], 1.0)(t); base("med" if t > k + .6 else "eu", c, g=.10, lights=.25); q, X, v = daily(1, dn(6, 28), dn(7, 23), d); dots(c, X, v, float(np.interp(c.dist, [640, 3400], [.0135, .0060]))); im = G.end(bloom=.95, th=.5, vig=.45); dated(im, t, a, d, "Every light is a real thermometer. The day's high"); mark(im, c, 9.18, 40.25, "48.4°C", "Orani, Sardinia", fade(t, cue("heat2", "48") - .3, 999, .4), 170, -270, warm(44), 240, "l", 2); credit(im, TH + ". Orani: ARPA Sardinia"); return im
NN = DY[NAP, 2, dn(6, 16):dn(9, 19)]
def naples(t):
    a, z = b0("naples1") - .3, b0("heat3") - .3; n0 = cue("naples1", "from|in", 0) - .1; e = cue("naples1", "row") - .2; j = float(np.interp(t, [n0 + .4, cue("naples1", "95|ninety-five") + .3], [0, 95])); c = path([(a - 1, 13.6, 40.0, 1500, 34, -10, 34, .10, 0), (z + 1, 14.4, 40.7, 900, 46, 12, 34, .14, 0)], 1.1)(t); base("med", c, g=.34, lights=1.05); d = dn(6, 16) + min(j, 94.0); q, X = picks(2, dn(6, 14), dn(9, 20)); n_ = np.arange(dn(6, 6), dn(9, 28)); g_ = np.exp(-((n_ - d) / 5) ** 2 / 2); x_ = DY[q, 2][:, n_]; ok = np.isfinite(x_); v = (np.nan_to_num(x_) * g_).sum(1) / np.maximum((ok * g_).sum(1), 1e-6); dots(c, X, v, .0100, R_=NR); im = G.end(bloom=.9, th=.5, vig=.5); text(im, 78, 72, "The coolest moment of each night", "s", 32, SAND, fade(t, a + .4)); text(im, 72, 112, "Naples", "d", 130, IVORY, fade(t, a + .4))
    qq = im.shape[0] / 1440; ov = im.astype(np.float32); al = np.zeros(im.shape[:2], np.float32); col = np.zeros_like(ov)
    for i in range(95):
        u = float(out((j - i) / 3.0))
        if u <= 0: continue
        x, y = (96 + (i % 19) * 56) * qq, (640 + (i // 19) * 56) * qq; r = 19 * qq * u; R = int(r) + 3; s_ = np.s_[int(y) - R:int(y) + R, int(x) - R:int(x) + R]; ys, xs = np.mgrid[s_[0], s_[1]]; k_ = np.clip(r - np.hypot(xs - x, ys - y) + .5, 0, 1); al[s_] = np.maximum(al[s_], k_); col[s_] = np.where(k_[..., None] > 0, tcol(np.array([NN[i]]), NR)[0], col[s_])
    im[:] = np.clip(ov * (1 - al[..., None]) + col * al[..., None], 0, 255).astype(np.uint8); text(im, 314, 330, f"{int(max(j, 0))}", "d", 200, IVORY, fade(t, n0 + .3), "r"); text(im, 364, 330, "nights", "d", 200, IVORY, fade(t, n0 + .3)); text(im, 80, 950, "in a row that never fell below 20°C", "s", 44, IVORY, fade(t, n0 + .8)); credit(im, TH + ". " + NL); return im
def squeeze(t):
    a, z = b0("heat3") - .3, Z_("heat"); u = (t - a) / (z - a + .3); k = cue("heat3", "rivers") - .2; wipe("vidin_0311", "vidin_0729", .50, .50, .96, .56, .46, .66, u, at=float(ease((t - k) / 2.4)), dim=1.08); im = G.end(bloom=.3, th=.92, vig=.6); rise(im, t, a + .4, k + .3, 72, 100, "The Danube, 11 March", "d", 120, IVORY); rise(im, t, k + 1.6, 999, 72, 100, "The Danube, 29 July", "d", 120, IVORY); credit(im, "Near Vidin, Bulgaria. " + S2); return im
def ice(t):
    a, z = S_("ice"), Z_("ice"); k = cue("ice1", "this", 1) - .4; u = (t - a) / (z - a + .3); photo("aletsch_0927", .46, .385, .76, .505, .735, .52, float(mix(u, ease(u), .5)), dim=.37, tone=(.88, .97, 1.12)); im = G.end(bloom=.3, th=.8, vig=.7); g = np.linspace(0, 1, im.shape[1], dtype=np.float32)[None, :, None]; im = (im * (1 - .62 * (1 - ease(g / .62)) * fade(t, k, 999, .8))).astype(np.uint8); head(im, t, a + .5, k, "The Great Aletsch, Switzerland, seen from space", "Europe's biggest glacier"); q = cue("ice1", "five|5") - .2; m = cue("ice1", "and", -1) - .3; text(im, 72, 90, "−5.5%", "d", 300, ICE, fade(t, q, m, .3)); rise(im, t, q + .3, m, 84, 440, "of all the ice Switzerland had left, in one year", "s", 46, IVORY, by=12); q = cue("ice1", "thirteen|13") - .2; text(im, 72, 90, "13 metres", "d", 300, ICE, fade(t, q, 999, .3)); rise(im, t, q + .3, 999, 84, 440, "thinner, at the foot of the glacier", "s", 46, IVORY, by=12); credit(im, "27 September 2026. " + S2 + ". Ice: GLAMOS"); return im
def ship(t):
    a, z = S_("ship"), Z_("ship"); u = (t - a) / (z - a + .3); photo("vidin_0729", .41, .41, .80, .43, .40, .40, float(ease(u)), dim=1.05); im = G.end(bloom=.3, th=.92, vig=.6); k = cue("ship1", "cruise") - .3; q = cue("ship1", "186|hundred|one") - .3; head(im, t, a + .4, k, "The Danube near Vidin. The pale shapes are sandbanks", "29 July"); rise(im, t, k, q, 72, 110, "Aground", "d", 230, IVORY); text(im, 72, 90, "186 people", "d", 270, IVORY, fade(t, q, 999, .3)); rise(im, t, q + .3, 999, 84, 410, "taken off by boat", "s", 46, IVORY, by=12); credit(im, S2 + ". Rescue: Bulgarian News Agency"); return im
def moon(t):
    a, z = S_("ecl"), Z_("ecl"); k = cue("ecl1", "watch") - .2; n = cue("ecl1", "night") - .3; e = cue("ecl1", "just") - .3; h = float(np.interp(t, [a, k, n, e, z], [17.35, 17.60, 18.50, 18.72, 18.95])); c = path([(a - 1, -14, 45, 4300, 24, 10, 34, 0, 0), (k + 1, -10, 43, 3300, 32, 18, 34, 0, 0), (z + 1, -4, 40.6, 2100, 42, 32, 34, 0, 0)], 1.2)(t); eclipse(c, h); im = G.end(bloom=.85, th=.52, vig=.45); text(im, 2488, 72, clock(h, 2), "d", 66, IVORY, fade(t, a + .5), "r"); text(im, 2486, 160, "Spanish time", "s", 30, SAND, fade(t, a + .5), "r"); head(im, t, a + .4, 999, "The moon's shadow, crossing at over 2,000 miles an hour", "12 August"); credit(im, MT + ". Shadow: calculated for every minute"); return im
def wrecks(t):
    a, z = S_("rel"), b0("rel2") - .3; k = cue("rel1", "and", 1) - .3; m = cue("rel1", "bones") - .5
    if t < k: photo("bala_0817", .47, .52, .90, .50, .52, .62, (t - a) / (k - a), dim=1.0); cr = "The Danube in Romania, 17 August 2026. "
    else: photo("prahovo_0802", .46, .46, .92, .53, .42, .50, (t - k) / (z - k + .3), dim=1.05); cr = "The Danube at Prahovo, 2 August 2026. "
    im = G.end(bloom=.3, th=.92, vig=.65); y = 110
    for w, s in (("german", "A wartime motorbike"), ("bones", "The bones of a mammoth")): rise(im, t, cue("rel1", w) - .3, k - .1, 72, y, s, "d", 130, IVORY); y += 170
    text(im, 72, 90, "1944", "d", 300, IVORY, fade(t, cue("rel1", "sunk|sank") - .2, 999, .3)); rise(im, t, cue("rel1", "sunk|sank") + .1, 999, 84, 440, "A German fleet, sunk here on purpose", "s", 46, IVORY, by=12); credit(im, cr + S2); return im
def stones(t):
    a, z = b0("rel2") - .3, Z_("rel"); photo("pirna_0815", .475, .52, .92, .55, .60, .50, (t - a) / (z - a), dim=1.0); im = G.end(bloom=.3, th=.92, vig=.65); k = cue("rel2", "1707") - .3; h = cue("rel2", "hunger") - .3; head(im, t, a + .4, h, "The River Elbe, at Pirna, in Germany", "Dates in the stone"); rise(im, t, h, k, 72, 110, "Hunger stones", "d", 200, IVORY); text(im, 72, 90, "1707", "d", 330, IVORY, fade(t, k, 999, .3)); credit(im, "15 August 2026. " + S2); return im
def rock(t):
    a, z = S_("nuc"), b0("nuc2") - .3; k = cue("nuc1", "so") - .3; q = cue("nuc1", "they", 1) - .2
    if t < k: photo("cerna_0812", .50, .48, .92, .585, .52, .50, (t - a) / (k - a), dim=1.05); cr = "Cernavodă, Romania, 12 August 2026. "
    else: photo("bala_0817", .46, .50, .62, .30, .44, .52, (t - k) / (z - k + .3), dim=1.05); cr = "The Danube upstream at Bala, 17 August 2026. "
    im = G.end(bloom=.3, th=.92, vig=.65); head(im, t, a + .4, k, "Cernavodă, Romania. It drinks from the Danube", "A nuclear power station"); rise(im, t, cue("nuc1", "blew") - .3, q, 72, 110, "They blew up a rock", "d", 170, IVORY); rise(im, t, q, 999, 72, 110, "They sank four barges", "d", 170, IVORY); credit(im, cr + S2); return im
def off(t):
    a, z = b0("nuc2") - .3, Z_("nuc"); k = cue("nuc2", "and") - .3; f = float(ease((t - cue("nuc2", "off") + .2) / .5)); c = path([(a - 1, 27.0, 44.6, 900, 40, -8, 34, .06, 0), (k, 27.4, 44.8, 1000, 42, 0, 34, .06, 0), (z + 1, 25.4, 45.6, 1350, 38, 10, 34, .06, 0)], 1.1)(t); g = round(1.25 * (1 - .20 * f), 3); base("eu", c, g=.26, lights=g); river(c, "danube", t, .95, width=.0050); im = G.end(bloom=1.0, th=.45, vig=.5); q = cue("nuc2", "it", 1) - .1; text(im, 72, 90, "+8 cm", "d", 270, ICE, fade(t, cue("nuc2", "eight|8") - .2, k, .3)); text(im, 72, 390, "9 days", "d", 270, IVORY, fade(t, cue("nuc2", "nine|9") - .2, k, .3)); mark(im, c, 28.05, 44.32, "Switched off", "Cernavodă", fade(t, cue("nuc2", "off") - .2, cue("nuc2", "a") - .2, .3), -120, -260, IVORY, 150, "r"); r = cue("nuc2", "fifth") - .3; text(im, 72, 90, "A fifth", "d", 270, (255, 210, 150), fade(t, r, 999, .3)); rise(im, t, r + .3, 999, 84, 410, "of Romania's electricity", "s", 46, IVORY, by=12); credit(im, NL + ". The dimming is drawn"); return im
def zero(t):
    a, z = S_("zero"), b0("zero2") - .3; m = cue("zero1", "now") - .3; k = cue("zero1", "zero") - .5; yc = float(np.interp(ease(np.clip((t - m) / 3.6, 0, 1)), [0, 1], [6, -150])); pc = float(np.exp(np.interp(ease(np.clip((t - m) / 3.6, 0, 1)), [0, 1], [np.log(13), np.log(4.0)]))); b = float(ease((t - k) / 3.0)); yc, pc = mix(yc, 10, b), float(np.exp(mix(np.log(pc), np.log(17.), b))); Y, xs = ruler(t, -2, yc, pc, .36); im = G.end(bloom=.5, th=.7, vig=.5); rise(im, t, a + .5, m, 72, 110, "Minus two", "d", 230, IVORY); text(im, 72, 90, "3 metres", "d", 270, ICE, fade(t, cue("zero1", "three|3") - .3, k, .3)); rise(im, t, cue("zero1", "three|3"), k, 84, 400, "of water, still flowing", "s", 46, IVORY, by=12); q = cue("zero1", "1834|1834,") - .3; text(im, 72, 90, "1834", "d", 330, IVORY, fade(t, q, 999, .3)); rise(im, t, q + .3, 999, 84, 470, "The lowest anyone had seen it. So they called it zero", "s", 46, IVORY, by=12); credit(im, "The river gauge at Budapest, drawn to scale"); return im
def dryland(t):
    a, z = b0("zero2") - .3, Z_("zero"); k = cue("zero2", "and", 1) - .3
    if t < k: c = path([(a - 1, 16.5, 47.8, 2300, 24, -8, 34, 0, 0), (k + 1, 18.8, 47.2, 1500, 36, 6, 34, .04, 0)], 1.1)(t); lay("dry", "eu", lambda: dry("mar_sep", "eu"), c, night=.3); river(c, "danube", t, .9, width=.0044); im = G.end(bloom=.7, th=.55, vig=.45); q = cue("zero2", "driest") - .3; head(im, t, a + .4, q, "Rain, March to September. Orange is less than normal", "Part of the answer"); rise(im, t, q, 999, 72, 110, "Hungary's driest", "d", 170, IVORY); rise(im, t, q + .3, 999, 80, 330, "January to September since records began, in 1901", "s", 46, IVORY, by=12); credit(im, "Rainfall: NOAA CMAP. Record: HungaroMet"); return im
    Y, xs = ruler(t, -30, float(np.interp(t, [k - 1, z + 1], [-4, -18])), 11.5, .36); im = G.end(bloom=.5, th=.7, vig=.5); rise(im, t, k + .3, 999, 72, 110, "Out of reach", "d", 210, IVORY); rise(im, t, k + .7, 999, 84, 370, "Ercsi, twenty miles downstream", "s", 46, IVORY, by=12); credit(im, "Illustration of the gauge at Ercsi"); return im
def lost(t):
    a, z = S_("lost"), Z_("lost"); k = cue("lost1", "take") - .3; c = path([(a - 1, 8, 49.0, 3000, 14, -6, 34, 0, 0), (z + 1, 9, 49.0, 2500, 24, 6, 34, 0, 0)], 1.3)(t); base("eu", c, g=.30, lights=.35); rivers(c, .13); on = dict(danube=a, rhine=cue("lost1", "rhine"), seine=cue("lost1", "seine"), loire=cue("lost1", "loire"), vistula=cue("lost1", "vistula")); [on.setdefault(n, k + .15 * i) for i, n in enumerate(("elbe", "oder", "po", "ebro", "rhone", "garonne"))]; dr = float(ease((t - k - 1.2) / 5.0))
    for n, s in on.items(): u = float(ease((t - s + .3) / 1.2)); river(c, n, t, u * (1.35 + 1.5 * dr), tuple(mix(np.array((60, 190, 255.)), np.array((255, 140, 70.)), dr)), .0050 - .0014 * dr, to=u * 1.05, flow=1 - .75 * dr)
    im = G.end(bloom=1.0, th=.45, vig=.45)
    for n, w, lo, la, dx, dy in (("The Rhine", "rhine", 6.8, 51.2, -130, -190), ("The Seine", "seine", 2.3, 48.85, -150, -170), ("The Loire", "loire", .2, 47.4, -150, 140), ("The Vistula", "vistula", 19.6, 52.5, 120, -170)): mark(im, c, lo, la, n, "", fade(t, cue("lost1", w) - .2, k, .3), dx, dy, IVORY, 78, "r" if dx < 0 else "l")
    q = cue("lost1", "69") - .3; text(im, 72, 80, "69 km³", "d", 300, IVORY, fade(t, q, 999, .3)); rise(im, t, q + .3, 999, 84, 440, "of river water missing, June to August", "s", 46, IVORY, by=12); rise(im, t, cue("lost1", "two") - .3, 999, 84, 1130, "Nearly two years of tap water for the EU", "d", 96, IVORY); credit(im, "Twelve rivers: Copernicus Climate Change Service"); return im
def sea(t):
    a, z = S_("sea"), b0("sea2") - .3; k = cue("sea1", "look") - .5; d = float(np.interp(t, [a, k, cue("sea1", "29") + .2, z], [dn(5, 20), dn(5, 25), dn(8, 15), dn(8, 15)])); c = path([(a - 1, 11, 42, 3300, 16, -6, 34, 0, 0), (z + 1, 7.5, 40.2, 2100, 30, 8, 34, 0, 0)], 1.2)(t); lay(f"sea{d:.3f}", "med", lambda: warmsea(d), c); im = G.end(bloom=.75, th=.55, vig=.45); text(im, 78, 72, "How much warmer than usual the sea is. Red is about 3 degrees", "s", 32, SAND, fade(t, k)); text(im, 72, 112, day(24 * d), "d", 100, IVORY, fade(t, k)); q = cue("sea1", "29") - .3; text(im, 72, 960, "29.4°C", "d", 300, (255, 190, 170), fade(t, q, 999, .3)); rise(im, t, q + .3, 999, 84, 1290, "The western Mediterranean's warmest day on record", "s", 40, IVORY, by=12); credit(im, "Sea: NOAA OISST. Record: Copernicus"); return im
def breath(t):
    a, z = b0("sea2") - .3, Z_("sea"); h0 = stamp("10160000"); r = 3.0; A = air("wet_oct", 0, h0, r, z - a + 1, 8000, 200, 46, 900., (-12, 31, 33, 48), 5, 3.); h = h0 + (t - a) * r; c = path([(a - 1, 6, 39.6, 2400, 32, -6, 34, 0, 0), (z + 1, 2.6, 39.4, 1700, 42, 8, 34, 0, 0)], 1.2)(t); wet("wet_oct", h, .42, .7); G.earth(c, bb=RG_["med"][0], relief=0, sunk=0, haze=.8, world=1.0, night=1, steps=2, tint=(1, 1, 1)); outline(c); A.draw(G, c, (t - a) * 60, WET, gain=1.3 * float(ease((t - a) / 1.2)), width=.0023, floor=2, full=16); im = G.end(bloom=.8, th=.52, vig=.45); head(im, t, a + .4, 999, "Water in the air. The brighter, the more there is", "The sea breathes out"); credit(im, WG); return im
def cutoff(t):
    a, z = S_("adam"), b0("adam2") - .3; h0 = stamp("10170000"); r = 60 / (z - a); A = air("jet_oct", 0, h0, r, z - a + 1, 11000, 200, 58, 300., (-30, 18, 26, 56), 5, 10.); c = path([(a - 1, -5, 45.5, 3500, 14, -6, 34, 0, 0), (z + 1, -6.5, 38.6, 2300, 24, 4, 34, 0, 0)], 1.4)(t); base("eu", c, g=.36, lights=.5); A.draw(G, c, (t - a) * 60, JET, gain=1.15 * float(ease((t - a) / 1.0)), width=.0023, floor=4, full=46); im = G.end(bloom=.9, th=.5, vig=.45); n = cue("adam1", "adam") - .3; head(im, t, a + .4, 999, "Real winds, about six miles up", "One loop breaks away"); rise(im, t, n, 999, 72, 1060, "Storm Adam", "d", 210, IVORY); text(im, 2488, 72, day(h0 + (t - a) * r), "d", 66, IVORY, fade(t, a + .4), "r"); credit(im, WG); return im
def oliva(t):
    a, z = b0("adam2") - .3, b0("adam3") - .3; h = play("adam", stamp("10180300"), a, t, 3); c = path([(a - 1, .8, 38.4, 1500, 34, -18, 34, .02, 0), (z + 1, -.1, 39.0, 620, 50, 8, 34, .06, 0)], 1.2)(t); s = cloud("adam", c, h, relief=3.2); im = G.end(bloom=.7, th=.58, vig=.45); text(im, 2488, 72, f"{day(s + 2)}, {clock(s, 2)}", "d", 66, IVORY, fade(t, a + .5), "r"); k = cue("adam2", "pego|pago|just") - .3; q = cue("adam2", "five|5") - .2; text(im, 72, 90, "5 inches", "d", 270, IVORY, fade(t, q, k, .3)); rise(im, t, q + .3, k, 84, 400, "in one hour, at Oliva: 132 mm", "s", 46, IVORY, by=12); q = cue("adam2", "25") - .2; text(im, 72, 90, "25 inches", "d", 270, IVORY, fade(t, q, 999, .3)); rise(im, t, q + .3, 999, 84, 400, "in two days, at Pego: 634 mm", "s", 46, IVORY, by=12); credit(im, MT + ". Rain: AEMET"); return im
def flood(t):
    a, z = b0("adam3") - .3, Z_("adam"); k = a + 1.1; wipe("oliva_1008", "oliva_1021", .62, .50, .74, .68, .54, .56, (t - a) / (z - a + .3), at=float(ease((t - k) / 1.8)), dim=1.12); im = G.end(bloom=.3, th=.92, vig=.65); rise(im, t, a + .2, k + .3, 72, 100, "8 October", "d", 130, IVORY); rise(im, t, k + 1.2, 999, 72, 100, "21 October", "d", 130, IVORY); credit(im, "Oliva and Pego, Spain. The orange is floodwater full of soil. " + S2); return im
def river_back(t):
    a, z = S_("back"), b0("back2") - .3; k = cue("back1", "romania") - .5
    if t < k: c = path([(a - 1, 13, 48.2, 2300, 26, -8, 34, 0, 0), (k + 1, 21, 46.2, 1700, 38, 6, 34, 0, 0)], 1.1)(t); lay("b_all", "cen", lambda: basin("all", g=.50), c, night=.4); river(c, "danube", t, 1.5 * float(ease((t - a) / 2.5) * .8 + .2), width=.0040 + .0036 * float(ease((t - a) / 4.0)), flow=1.3); im = G.end(bloom=1.0, th=.45, vig=.45); q = cue("back1", "november") - .2; head(im, t, q, 999, "The third wettest across the whole basin since 1979", "November"); credit(im, "Rainfall: NOAA CMAP"); return im
    photo("cerna_1120", .52, .44, .80, .59, .52, .52, (t - k) / (z - k + .3), dim=1.15); im = G.end(bloom=.3, th=.92, vig=.6); rise(im, t, k + .5, 999, 72, 110, "Back on", "d", 230, IVORY); credit(im, "Cernavodă, 20 November 2026. " + S2); return im
def up(t):
    a, z = b0("back2") - .3, Z_("back"); k = cue("back2", "christmas") - .4; u = float(ease((t - k + .2) / 2.4)); lev = mix(-2, 197, u); ruler(t, lev, mix(12, 208, u), mix(12, 8.2, u), .40, mix(1.0, .60, u)); im = G.end(bloom=.5, th=.7, vig=.5); rise(im, t, a + .3, k - .35, 72, 110, "Remember this?", "d", 190, IVORY); text(im, 590, 90, f"{int(round(min(lev, 197)))}".replace("-", "−"), "d", 330, IVORY, fade(t, k, 999, .3), "r"); text(im, 670, 90, "cm", "d", 330, IVORY, fade(t, k, 999, .3)); rise(im, t, k + 2.0, 999, 84, 470, "Christmas Day", "s", 50, IVORY, by=12); credit(im, "The river gauge at Budapest, drawn to scale. Reading: hydroinfo.hu"); return im
def lap(t):
    a, z = S_("long"), b0("long1") - .3; k = cue("lap1", "in", 1) - .1; w = float(ease((t - k + .3) / .6)); c = path([(a - 1, 27, 65.8, 1500, 38, -6, 32, .08, 0), (z + 1, 28.4, 66.8, 1000, 44, 14, 32, .08, 0)], 1.1)(t); base("eu", c, g=.46, lights=.5); q, X = picks(2, dn(1, 5), dn(1, 14)); dots(c, X, DY[q, 2, dn(1, 9)] if t < k else DY[q, 1, dn(7, 11)], .0110 * abs(2 * w - 1)); im = G.end(bloom=.95, th=.5, vig=.45); s = fade(t, a + .4); text(im, 78, 72, "The same thermometer, in Finnish Lapland", "s", 32, SAND, s); text(im, 72, 112, "9 January" if t < k else "11 July", "d", 100, IVORY, s * abs(2 * w - 1))
    if t < k: mark(im, c, LO[NAR], LA[NAR], "−42°C", "The night's low", s * (1 - 2 * w) if w < .5 else 0, 170, -260, warm(-34), 240, "l", 2)
    else: mark(im, c, LO[NAR], LA[NAR], "27°C", "The day's high", fade(t, k, 999, .5), 170, -260, warm(27), 240, "l", 2)
    rise(im, t, cue("lap1", "seventy|70") - .3, 999, 72, 1080, "A 70 degree swing", "d", 150, IVORY); credit(im, TH); return im
def both(t):
    a, z = b0("long1") - .3, cue("long1", "and", 0) - .3; u = (t - a) / (z - a + .3); k = cue("long1", "both") - .5; wipe("bala_0817", "bala_0506", .50, .50, .95, .54, .50, .74, u, at=float(ease((t - k) / 2.0)), dim=1.05); im = G.end(bloom=.3, th=.92, vig=.6); rise(im, t, a + .3, k, 72, 110, "Too little", "d", 210, IVORY); rise(im, t, k + 1.2, 999, 72, 110, "Too much", "d", 210, ICE); credit(im, "The Danube in Romania, 17 August and 6 May 2026. " + S2); return im
def hotter(t):
    a, z = cue("long1", "and", 0) - .3, Z_("long"); d = float(np.interp(t, [a, z], [dn(7, 14), dn(8, 15)])); c = path([(a - 1, 3, 47, 3300, 14, -6, 32, .10, 0), (z + 1, 4.5, 47.4, 2700, 24, 6, 32, .10, 0)], 1.2)(t); base("eu", c, g=.10, lights=.25); q, X = picks(1, dn(6, 15), dn(8, 25)); i = int(d); u = d - i; v = np.nan_to_num(DY[q, 1, i - 5:i + 2], nan=0.0); k = ease((v - 29.0) / 1.6); w = np.array([max(0.0, 1 - max(0.0, u + 5 - n) / 4.5) for n in range(6)] + [float(ease(u))], np.float32); h = (k * w).max(1); f = quiet(c, X)[:, None]; G.points(c, X, np.concatenate([(lin((120, 150, 200)) * (1 - h[:, None]) + lin((255, 110, 50)) * 2.2 * h[:, None]) * f, np.full((len(q), 1), .95) * f], 1), .0048 + .0050 * h); im = G.end(bloom=1.0, th=.48, vig=.45); dated(im, t, a, d, "A place lights up when it reaches 30°C, then slowly fades"); n, m = cue("long1", "nine|9") - .3, cue("long1", "39") - .3; text(im, 72, 560, "9%", "d", 260, SAND, fade(t, n, 999, .3)); text(im, 84, 850, "of western Europe, on a 1970s summer's day", "s", 40, SAND, fade(t, n + .3)); text(im, 72, 930, "39%", "d", 330, (255, 175, 120), fade(t, m, 999, .3)); text(im, 84, 1290, "this summer", "s", 40, IVORY, fade(t, m + .3)); credit(im, TH + ". Share of land: Copernicus"); return im
def end(t):
    a, z = S_("close"), b0("end2") - .3; k = cue("end1", "they") - .3; m = cue("end1", "minus") - .4; u = float(ease((t - a) / (z - a))); ruler(t, -2, mix(20, 3, u), mix(8.5, 24, u), .40); im = G.end(bloom=.5, th=.7, vig=.55); rise(im, t, k, m - .1, 72, 110, "Zero", "d", 330, IVORY); rise(im, t, m, 999, 72, 110, "−2", "d", 330, IVORY); credit(im, "The river gauge at Budapest, drawn to scale"); return im
def close(t):
    a, z = b0("end2") - .3, DUR; c = path([(a - 1, 14, 48.5, 2300, 34, -6, 36, 0, 0), (z + 1, 12, 50, 4700, 14, 6, 36, 0, 0)], 1.3)(t); base("eu", c, g=.30, lights=.75); rivers(c, .42); [river(c, n, t + i * .7, 1.8, width=.0052) for i, n in enumerate(("danube", "rhine", "seine", "loire", "vistula", "elbe", "oder", "po", "ebro", "rhone", "garonne"))]; e = cue("end2", "happy") - .3; f = 1 - float(ease((t - z + 1.4) / 1.3)); im = G.end(bloom=1.0, th=.45, vig=.4, fade=f); rise(im, t, a + .5, e, 1280, 500, "Which river do you live near?", "d", 170, IVORY, "m"); text(im, 1280, 500, "Happy New Year", "d", 230, IVORY, fade(t, e + .1) * f, "m"); credit(im, "Rivers: Natural Earth. " + NL, f); return im
CUT = [(0, hook, 0), (b0("hook2") - .2, hook2, 0), (b0("hook3") - .25, h42, 0), (cue("hook3", "plus") - .25, h48, 0), (cue("hook3", "in", 2) - .2, hecl, 0), (cue("hook3", "and") - .3, hadam, 0), (b0("hook4") - .3, hook4, .4), (S_("cold"), cold, .5), (S_("wet"), jet, .5), (cue("wet1", "france") - .3, france, .4), (b0("wet2") - .25, wetland, .5), (S_("tap"), tap, .5), (b0("tap2") - .3, feeds, .5), (b0("tap3") - .3, dome, .5), (b0("tap4") - .3, brekke, .5), (S_("heat"), june, .5), (b0("heat2") - .3, orani, .5), (b0("naples1") - .3, naples, .5), (b0("heat3") - .3, squeeze, .5), (S_("ice"), ice, .6), (S_("ship"), ship, .5), (S_("ecl"), moon, .5), (S_("rel"), wrecks, .6), (b0("rel2") - .3, stones, .5), (S_("nuc"), rock, .5), (b0("nuc2") - .3, off, .5), (S_("zero"), zero, .5), (b0("zero2") - .3, dryland, .5), (S_("lost"), lost, .6), (S_("sea"), sea, .5), (b0("sea2") - .3, breath, .5), (S_("adam"), cutoff, .5), (b0("adam2") - .3, oliva, .4), (b0("adam3") - .3, flood, .5), (S_("back"), river_back, .6), (b0("back2") - .3, up, .5), (S_("long"), lap, .6), (b0("long1") - .3, both, .5), (cue("long1", "and", 0) - .3, hotter, .5), (S_("close"), end, .6), (b0("end2") - .3, close, .6)]
def frame(f):
    t = f / FPS; i = max(k for k, c in enumerate(CUT) if t >= c[0] - (c[2] / 2)); a, fn, d = CUT[i]; im = fn(t)
    if d and t < a + d / 2: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, CUT[i - 1][1](t), 1 - u, 0)
    return im
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        os.makedirs(sys.argv[2], exist_ok=True)
        for t in sys.argv[3:]: s = time.time(); cv2.imwrite(f"{sys.argv[2]}/s{float(t):06.1f}.jpg", frame(int(round(float(t) * FPS)))[..., ::-1], [1, 92]); print(t, round(time.time() - s, 2), flush=True)
    if k == "--part":
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = int(round(DUR * FPS)); a, z = round(i * N / n), round((i + 1) * N / n); os.makedirs(o, exist_ok=True); fn = f"{o}/part_{i:03d}.mp4"
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-g", "60", fn], stdin=subprocess.PIPE); s = time.time()
        for f in range(a, z):
            p.stdin.write(frame(f).tobytes())
            if (f - a) % 60 == 0: print(f - a, z - a, round(time.time() - s), flush=True)
        p.stdin.close(); assert p.wait() == 0
