"""The polar vortex, January 2027. Silk winds seen from above the Pole; one colour rule all through: blue blows west to east, coral blows backwards.
python film.py --stills OUT beat*share ... | --part i n OUT | --clip a b FILE   (UTJ_H=720 to look, UTJ_TIMING for another timing file)"""
from kit import *
import kit, datetime as dt
from scipy.interpolate import PchipInterpolator as Pc
Z = np.load(os.environ.get("UTJ_VORTEX", f"{ROOT}/cache/vortex/v.npz"))
D = {k: Z[k] for k in Z.files}
ICE_, COR, WARM, PALE = (120, 206, 255), (255, 116, 92), (255, 176, 84), (226, 240, 255)
def tm(n): return np.array([(dt.datetime.strptime(str(x), "%Y%m%d%H") - dt.datetime(2026, 12, 1)).total_seconds() / 86400 for x in n])
HT, ST = tm(D["hn"]), tm(D["sn"])                                  # days since 1 December
def dy(s): return (dt.datetime.fromisoformat(s) - dt.datetime(2026, 12, 1)).total_seconds() / 86400
def at(a, T, h): i = int(np.clip(np.searchsorted(T, h, "right") - 1, 0, len(T) - 2)); u = float(np.clip((h - T[i]) / (T[i + 1] - T[i]), 0, 1)); return a[i].astype(np.float32) * (1 - u) + a[i + 1].astype(np.float32) * u
MT = np.array([(dt.date.fromisoformat(x) - dt.date(2026, 12, 1)).days + .5 for x in D["md"]], float); MPH = 2.23694
def speed(h): return float(np.interp(h, MT, D["mv"][:, 0])) * MPH      # NASA daily averages
def date(h): d = dt.datetime(2026, 12, 1) + dt.timedelta(days=h); return f"{d.day} {d:%B}"
# ── the ground: the whole Earth in one dusk ──
def ground_():
    a = cv2.imread(f"{ROOT}/assets/earth/day.jpg")[..., ::-1]; o = np.empty_like(a); wt = 1 - fill(rings_(), (-180, -90, 180, 90), a.shape[1], a.shape[0])[..., None]; sea = np.array((14, 44, 80))
    for y in range(0, len(a), 512): q = a[y:y + 512].astype(np.float32); m = q.mean(2, keepdims=True); k = wt[y:y + 512]; o[y:y + 512] = np.clip(tone(m + (q - m) * .82) * np.array((.94, .98, 1.04)) * .74 * (1 - k) + sea * k, 0, 255)
    G.texture("day", o, wrap=True); return o, wt
DAY, WT = ground_()
@lru_cache(None)
def shore_():
    A_, B_ = [], []
    for q in rings_():
        if np.ptp(q, 0).max() > .8 and q[:, 1].max() > 15: q = cv2.approxPolyDP(q.astype(np.float32)[:, None], .03, False)[:, 0]; A_.append(q[:-1]); B_.append(q[1:])
    a, b = np.concatenate(A_), np.concatenate(B_); return xyz(a[:, 0], a[:, 1], .6), xyz(b[:, 0], b[:, 1], .6), (a[:, 0] > -9) & (a[:, 0] < 2.2) & (a[:, 1] > 49.8) & (a[:, 1] < 61)
def coast(c, g=1.0, w=.0024, uk=0.0):
    a, b, k = shore_(); n = len(a); G.strips(c, a, b, *(np.tile(np.r_[lin((160, 214, 245)), .62 * g], (n, 1)),) * 2, np.full(n, w), np.full(n, w))
    if uk > .01: a, b = a[k], b[k]; n = len(a); [G.strips(c, a, b, *(np.tile(np.r_[lin(IVORY), q * uk], (n, 1)),) * 2, np.full(n, z), np.full(n, z)) for q, z in ((1.0, .0042), (.22, .015))]
def globe(c, night=1.5, expo=1.0, haze=.9): G.earth(c, relief=0, sunk=0, haze=haze, satmix=0, night=night, world=1.0, steps=2, expo=expo)
# ── silk that can cross the Pole: threads carried on the sphere itself ──
BLUE = ramp([(20, 60, 190), (30, 130, 240), (84, 208, 250), (190, 244, 255), (255, 253, 244)]); BACK = ramp([(150, 30, 60), (236, 66, 70), (255, 128, 90), (255, 206, 150), (255, 244, 220)])
class Polar:
    """u, v (time, lat from 90 north, lon) at 1 degree. Every frame can be asked for on its own."""
    def __init__(s, u, v, T, clock, frames, n=7000, life=150, trail=46, reach=620., seed=3, south=28, height=30., speedy=70.):
        s.t, s.h, s.life = trail, height, life; F = frames + trail + 1; r = np.random.default_rng(seed); off = r.integers(0, life, n); P = np.zeros((F, n, 3), np.float32); V = np.zeros((F, n), np.float32); B = np.zeros((F, n), np.float32); top = u.shape[1] - 1.01
        def look(a, p): la = np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1))); lo = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360; R_ = (5, -1) if len(p) > 30000 else (1, -1); return cv2.remap(a, lo.astype(np.float32).reshape(R_), np.clip(90 - la, 0, top).astype(np.float32).reshape(R_), cv2.INTER_LINEAR).ravel()
        def vel(a, b, p): x, y = look(a, p), look(b, p); e = np.stack([-p[:, 1], p[:, 0], 0 * x], 1); e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-4); q = np.cross(p, e); return e * x[:, None] + q * y[:, None], x, np.hypot(x, y)
        def spawn(m, a, b): la = np.arcsin(r.uniform(np.sin(np.radians(south)), 1, m * 5)); lo = r.uniform(-np.pi, np.pi, m * 5); p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1).astype(np.float32); w = np.hypot(look(a, p), look(b, p)); k = r.uniform(0, 1, len(p)) < np.clip((w / speedy) ** 2, .05, 1); return np.concatenate([p[k], p[~k]])[:m]
        K = reach / 6371000.; p = None
        for k in range(F):
            h = clock(k - trail - 1); a, b = (np.concatenate([x, x[:, :1]], 1) for x in (at(u, T, h), at(v, T, h))); p = spawn(n, a, b) if p is None else p; age = (k + off) % life; z = np.where(age == 0)[0]
            if len(z): p[z] = spawn(len(z), a, b)
            d, x, w = vel(a, b, p); P[k] = p; V[k] = w; B[k] = np.clip(-x / np.maximum(w, 1) * 1.6, 0, 1); q = p + d * (K * .5); q /= np.linalg.norm(q, axis=1, keepdims=True); d = vel(a, b, q)[0]; p = p + d * K; p /= np.linalg.norm(p, axis=1, keepdims=True); p = p.astype(np.float32)
        s.P, s.V, s.B = P * (1 + height * KM), V, B; s.age = (np.arange(F)[:, None] + off) % life
    def draw(s, c, k, gain=1.0, width=.0024, floor=8., full=85.):
        k = min(int(max(k, 0)) + s.t + 1, len(s.P) - 1); i = np.arange(k - s.t, k + 1); X = s.P[i]; ag = s.age[i]; ok = ag[1:] > ag[:-1]; f = (np.arange(s.t + 1) / s.t)[:, None]; q = np.clip((s.V[i] - floor) / (full - floor), 0, 1); b = s.B[i][..., None]; A = np.minimum(1, np.minimum(ag, s.life - 1 - ag) / (s.life * .16)); a = f ** 1.7 * A * (q ** 1.15 + .02) * gain; col = BLUE(q) * (1 - b) + BACK(np.clip(q * 1.5 + .12, 0, 1)) * b; C = np.concatenate([col, a[..., None]], -1).astype(np.float32); w = width * (.35 + .65 * f) * (.55 + .9 * q); m = ok & (a[1:] > .004); G.strips(c, X[:-1][m], X[1:][m], C[:-1][m], C[1:][m], w[:-1][m], w[1:][m])
CACHE = {}
def silk(key, make):
    if key not in CACHE: CACHE.clear() if len(CACHE) > 1 else None; CACHE[key] = make()
    return CACHE[key]
# ── colour bands of light, laid over the globe on the screen ──
UB = [-30, -10, 0, 20, 40, 60, 80]; UC = [(240, 70, 66), (214, 70, 72), (120, 44, 66), (14, 34, 66), (16, 62, 128), (22, 100, 186), (36, 146, 226), (110, 208, 250)]
TB = [-80, -70, -60, -50, -40, -30]; TC = [(70, 40, 170), (44, 90, 214), (30, 140, 200), (40, 130, 130), (210, 150, 60), (255, 120, 50), (255, 80, 70)]
def bands(c, f, B, C, a, res=1.0, lat0=90, cell=1.0, dlat=1.0):
    """f (lat from 90 north, lon): flat steps of colour, clean edges, fading out towards the tropics"""
    if a < .01: return
    k = 720; lo, la, v = sky(c, k * 16 // 9, k); f = np.concatenate([f, f[:, :2]], 1).astype(np.float32); f = cv2.GaussianBlur(f, (0, 0), .7); x = cv2.remap(f, ((lo % 360) / cell).astype(np.float32), ((lat0 - la) / dlat).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); o, e = steps(x, B, C); m = np.clip((la - 24) / 14, 0, 1) * v; G.image(((o / 255) ** 2.2 + .05 * e[..., None]) * (m * a)[..., None])
def pole_at(h): """where the middle of the vortex is"""; z = cv2.GaussianBlur(at(D["hz"], HT, h), (0, 0), 1.2); i, j = np.unravel_index(z[:46].argmin(), z[:46].shape); return j * 2., 90. - i
@lru_cache(None)
def middles():
    P = np.array([xyz(*pole_at(h)) for h in HT]); P = gaussian_filter1d(P, 2.2, axis=0); return P / np.linalg.norm(P, axis=1, keepdims=True)
def middle(h): p = np.array([np.interp(h, HT, middles()[:, i]) for i in range(3)]); return np.degrees(np.arctan2(p[1], p[0])), np.degrees(np.arcsin(p[2] / np.linalg.norm(p)))
def clockcurve(K, a, z, sm=16): X = np.arange(a - 4, z + 4, 1 / 30); return X, gaussian_filter1d(np.interp(X, *zip(*K)), sm)
FAR = dict(lens=14, d=33000)
def top(keys): return path([(t, lo, la, d, p, hd, FAR["lens"], sx, sy) for t, lo, la, d, p, hd, sx, sy in keys], 1.0)
NASA = "Wind 19 miles up: NOAA GFS analysis. Average at 60°N: NASA"
def key(im, a, x=72, y=1290):
    if a < .01: return
    for i, (c, n) in enumerate((((90, 200, 250), "west to east"), (COR, "backwards"))): stroke(im, [(x + i * 420, y + 24), (x + 70 + i * 420, y + 24)], c, 12, a); text(im, x + 90 + i * 420, y - 4, n, "s", 44, IVORY, a)
def gauge(im, h, a, x=72, y=300, size=250):
    """the average wind round the ring, with its day"""
    if a < .01: return
    v = speed(h); n = f"{'−' if round(v) < 0 else ''}{abs(round(v))}"; w = width("−000", "d", int(size * Q)) / Q; text(im, x + w, y, n, "d", size, COR if v < 0 else IVORY, a, "r"); text(im, x + w + 30, y + size * .62, "mph", "b", 64, IVORY, a); text(im, x + 6, y + size * 1.2, "average wind around the Arctic", "s", 46, IVORY, a)
def dated(im, x, y, d, k, s, col, a=1.0):
    """a running date: the month stands still while the day counts"""
    n, m = d.split(" "); w = width("28", k, int(s * Q)) / Q; text(im, x + w, y, n, k, s, col, a, "r"); text(im, x + w + s * .24, y, m, k, s, col, a)
# ═════════════ scenes ═════════════
def hook(t):
    a, q, z = 0, b0("hook2"), Z_("hook"); d1 = cue("hook1", "six", .5) - .2; w = cue("hook1", "warmest", .72) - .5
    X, K = clockcurve([(-.5, dy("2026-10-29")), (4.2, dy("2026-11-11T12:00")), (d1 - .5, dy("2026-11-13")), (w + 1.2, dy("2026-12-25")), (q + 1, dy("2026-12-25")), (z, dy("2026-12-27T18:00"))], a, z, 12); h = float(np.interp(t, X, K)); g = float(ease((t - w + .9) / 1.8) * (1 - ease((t - q + .5) / 1.8)))
    c = top([(-3, 0, 76, 33000, 0, 0, .34, .0), (d1, 0, 76, 29500, 0, 0, .34, .0), (w + .6, -3, 55.5, 9600, 8, 4, .36, .0), (q - .5, -2, 55, 8800, 8, 4, .36, .0), (q + 2.0, 0, 77, 32000, 0, 0, .34, .0), (z + 1, 0, 77, 31000, 0, 0, .34, 0)])(t)
    globe(c, night=1.6 + g); bands(c, at(D["hu"], HT, h), UB, UC, .42 * (1 - g)); coast(c, 1, uk=.35 + .65 * g); s = silk("hook", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(k / 60, X, K)), int(z * 60) + 80, n=8500)); s.draw(c, t * 60, 1.0 * (1 - .92 * g))
    if g > .02: j = silk("hookj", lambda: Polar(D["su"], D["sv"], ST, lambda k: dy("2026-12-24T18:00"), int((q + 1.5 - w) * 60) + 120, n=6500, south=32, height=9, reach=230., trail=80, life=190, speedy=60)); j.draw(c, (t - w + 1) * 60, .75 * g, .0030, 14, 78)
    im = finish(bloom=.9, th=.5, vig=.25); f = fade(t, -1, d1 + .2, .5, .5); text(im, 84, 400, "The vortex", "d", 262, IVORY, f, shadow=1.8); text(im, 84, 680, "broke.", "d", 262, COR, f, shadow=1.8); dated(im, 92, 1010, date(h), "b", 78, IVORY, f)
    rise(im, t, w, q - .1, 84, 380, "12.8°C", "d", 340, WARM); rise(im, t, w + .2, q - .1, 92, 790, "Britain’s warmest", "s", 80); rise(im, t, w + .2, q - .1, 92, 886, "Christmas night on record", "s", 80); f = fade(t, cue("hook2", "breaks", .6) - .6); text(im, 84, 400, "Again in", "d", 262, IVORY, f, shadow=1.8); text(im, 84, 680, "January?", "d", 262, GOLD, f, shadow=1.8); text(im, 92, 1010, f"{NB} of 31 forecasts say yes", "b", 78, IVORY, fade(t, cue("hook2", "twelve|12", .7) - .4)); credit(im, NASA if g < .5 else "Wind six miles up, 24 December: NOAA GFS analysis. Temperature: Met Office, reported 25 December"); return im
def what(t):
    a, z = S_("what"), Z_("what"); X, K = clockcurve([(a, dy("2026-12-15")), (z, dy("2026-12-19"))], a, z); h = float(np.interp(t, X, K)); c = top([(a - 1, 0, 77, 31000, 0, 0, .34, 0), (z + 1, 14, 79, 25500, 6, -14, .36, 0)])(t); m = b0("what2") - .3; f = float(ease((t - m - .5) / 1.6))
    globe(c); bands(c, at(D["hu"], HT, h), UB, UC, .42 * (1 - f)); bands(c, at(D["ht"], HT, h), TB, TC, .62 * f, cell=2.0); coast(c, 1, uk=.5); silk("what", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(a + k / 60, X, K)), int((z - a) * 60) + 80, n=8500, seed=7)).draw(c, (t - a) * 60, 1.0 - .35 * f)
    im = finish(bloom=.9, th=.5, vig=.25); rise(im, t, a + .2, m, 72, 70, "The polar vortex", "d", 190); rise(im, t, cue("what1", "nineteen|19", .3) - .3, m, 78, 420, "19 miles up", "d", 150, ICE_); rise(im, t, cue("what1", "jet", .55) - .8, m, 84, 610, "A passenger jet: 7", "s", 72); rise(im, t, m + .1, 1e3, 72, 70, "Strong: the cold", "d", 170); rise(im, t, m + .1, 1e3, 72, 270, "stays in", "d", 170, ICE_); g = fade(t, m + .8)
    for i, (cc, n) in enumerate(zip((TC[0], TC[2], TC[4], TC[6]), ("below −80°C", "−60 to −70", "−40 to −50", "above −30"))): k = np.zeros((H, W), np.uint8); cv2.rectangle(k, (int(80 * Q), int((960 + i * 78) * Q)), (int(150 * Q), int((1016 + i * 78) * Q)), 255, -1); blend(im, k, tuple(255 * (np.array(cc) / 255) ** .72), g); text(im, 176, 956 + i * 78, n, "b", 50, IVORY, g)
    credit(im, "Wind and temperature 19 miles up, 15 to 19 December: NOAA GFS analysis"); return im
def brk(t):
    a, z = S_("break"), Z_("break"); s1, s2, bk = cue("break1", "two", .36), cue("break1", "eleventh|11th|11", .55), cue("break1", "backwards", .97); m = b0("break2") - .3
    X, K = clockcurve([(a, dy("2026-10-24")), (s1 - .4, dy("2026-10-26")), (s2, dy("2026-11-08")), (bk - .6, dy("2026-11-11T12:00")), (m, dy("2026-11-11T18:00")), (z, dy("2026-11-13"))], a, z, 14); h = float(np.interp(t, X, K)); c = top([(a - 1, 0, 78, 30500, 0, 0, .34, 0), (bk, 0, 76, 28500, 0, 0, .34, 0), (z + 1, 4, 74, 26000, 5, -3, .34, 0)])(t); f = float(ease((t - m) / 1.4))
    globe(c); bands(c, at(D["hu"], HT, h), UB, UC, .46 * (1 - f)); bands(c, at(D["ht"], HT, h), TB, TC, .66 * f, cell=2.0); coast(c, 1, uk=.5); silk("break", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(a + k / 60, X, K)), int((z - a) * 60) + 80, n=9000, seed=11)).draw(c, (t - a) * 60, 1.05 - .4 * f)
    im = finish(bloom=.9, th=.5, vig=.25); e = fade(t, a + .3); dated(im, 72, 70, date(h), "d", 170, IVORY, e * (1 - f)); gauge(im, h, e * (1 - f), y=330); lo, la = middle(h); x, y, _ = P_(c, lo, la); r = e * (1 - f)
    glows(im, [([(x + 46 * np.cos(q), y + 46 * np.sin(q)) for q in np.linspace(0, 2 * np.pi, 60)], GOLD, 8, r)]); text(im, x + 72, y - 40, "centre of the vortex", "b", 50, GOLD, r, shadow=2); x, y, _ = P_(c, 0, 90); ring(im, x, y, 9, IVORY, r); text(im, x - 24, y - 70, "North Pole", "s", 42, IVORY, r * (np.hypot(*(np.array(P_(c, lo, la)[:2]) - (x, y))) > 170), "r", shadow=2); key(im, r)
    rise(im, t, m + .1, 1e3, 72, 70, "Sudden stratospheric", "d", 128); rise(im, t, m + .1, 1e3, 72, 220, "warming", "d", 128, WARM); w = cue("break2", "earliest", .6) - .3; rise(im, t, w, 1e3, 72, 560, "This one: 10 November", "d", 110, GOLD); rise(im, t, w + .5, 1e3, 78, 730, "Earliest before it: 28 November", "s", 66); rise(im, t, w + .7, 1e3, 78, 816, "1968, and again last year", "s", 66); credit(im, NASA + ". List: NOAA" if t > m else NASA); return im
def line(im, h, x0, x1, y0, y1, a, hot):
    """the season so far against every winter since 1979: a soft band, and one bright thread"""
    k = (MT >= dy("2026-10-15")) & (MT <= dy("2026-12-27")); T, V = MT[k], D["mv"][k] * MPH; X = lambda v: x0 + (x1 - x0) * (v - T[0]) / (T[-1] - T[0]); Y = lambda v: y1 - (y1 - y0) * (np.asarray(v) + 12) / 142; m = np.zeros((H, W), np.uint8); lo, hi = (gaussian_filter1d(V[:, i], 1.6) for i in (1, 3)); cv2.fillPoly(m, [np.round(np.concatenate([np.stack([X(T), Y(hi)], 1), np.stack([X(T), Y(lo)], 1)[::-1]]) * Q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); blend(im, m, (70, 130, 190), .42 * a)
    stroke(im, [(x0, Y(0)), (x1, Y(0))], COR, 4, .85 * a); text(im, x1, Y(0) + 8, "below here, backwards", "b", 46, COR, a, "r"); u = np.linspace(T[0], min(h, T[-1]), 400); v = Pc(T, V[:, 0])(u); P = np.stack([X(u), Y(v)], 1); glows(im, [(P, (110, 210, 255), 13, a)]); n = v < 0; glows(im, [(P[n], COR, 13, a)]) if n.sum() > 1 else None; ring(im, *P[-1], 17, COR if v[-1] < 0 else IVORY, a)
    for d in ("2026-11-01", "2026-12-01"): text(im, X(dy(d)), y1 + 62, date(dy(d)), "s", 46, IVORY, a, "m")
    text(im, X(dy("2026-10-17")), Y(26), "usual range", "b", 46, (170, 210, 245), a); return P[-1]
def back(t):
    a, z, m = S_("back"), Z_("back"), b0("back2") - .3; pk = cue("back1", "eighteenth|18th|18", .5); X, K = clockcurve([(a, dy("2026-11-11")), (a + 1.2, dy("2026-11-11T12:00")), (pk + 1.2, dy("2026-12-18T12:00")), (m, dy("2026-12-18T18:00")), (z, dy("2026-12-25T06:00"))], a, z, 14); h = float(np.interp(t, X, K)); f = float(ease((t - m + .2) / 1.8))
    c = top([(a - 1, 0, 77, 33000, 0, 0, .42, .06), (m - .3, 0, 78, 30500, 0, 0, .42, .06), (m + 2.0, -14, 54, 13500, 6, 4, .22, 0), (z + 1, -8, 54, 11000, 8, 4, .30, 0)])(t); globe(c, night=1.6 + .8 * f); bands(c, at(D["hu"], HT, h), UB, UC, .42 * (1 - f)); coast(c, 1, uk=.5 + .5 * f); silk("back", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(a + k / 60, X, K)), int((m + 2.5 - a) * 60) + 80, n=8500, seed=5)).draw(c, (t - a) * 60, 1.0 * (1 - f)) if f < .99 else None
    if f > .01: silk("backj", lambda: Polar(D["su"], D["sv"], ST, lambda k: float(np.interp(k / 60, [0, z - m], [dy("2026-12-22"), dy("2026-12-25T06:00")])), int((z - m) * 60) + 140, n=9000, south=30, height=9, reach=240., trail=80, life=190, speedy=60)).draw(c, (t - m) * 60, .85 * f, .0028, 12, 80)
    im = finish(bloom=.9, th=.5, vig=.25); e = fade(t, a + .2, m + .2); dated(im, 72, 60, date(h), "d", 130, IVORY, e)
    if e > .01: p = line(im, min(h, MT[-1]), 90, 1240, 330, 1190, e, h); g = fade(t, pk + .6, m + .2); text(im, 1210, 236, f"{speed(dy('2026-12-18T12:00')):.0f} mph", "d", 150, ICE_, g, "r")
    w = cue("back2", "christmas", .62) - .3; rise(im, t, m + .5, w, 72, 70, "Strong vortex,", "d", 170); rise(im, t, m + .7, w, 72, 270, "strong Atlantic wind", "d", 170, ICE_); rise(im, t, w, 1e3, 72, 90, "12.8°C", "d", 330, WARM); rise(im, t, w + .2, 1e3, 82, 490, "Abergwyngregyn, Gwynedd", "b", 66); rise(im, t, w + .2, 1e3, 82, 580, "the lowest it got on Christmas night", "s", 60); pin(im, c, -4.01, 53.23, "", fade(t, w), s=54, col=WARM, r=16); credit(im, NASA if t < m else "Wind six miles up, 22 to 25 December: NOAA GFS analysis. Temperature: Met Office, reported 25 December"); return im
# ── thirty-eight Februaries ──
AB = [-4, -2.5, -1.2, -.3, .3, 1.2, 2.5, 4]; AC = [(60, 40, 190), (34, 84, 226), (36, 142, 240), (120, 196, 240), (196, 204, 206), (250, 214, 130), (255, 168, 66), (250, 110, 48), (214, 46, 60)]
EV = [dt.date.fromisoformat(str(x)) for x in D["ev"]]; CET = D["cet"]; COLD = CET < 0
@lru_cache(None)
def tiles():
    """Europe, 27 W to 37 E, 36 to 70 N, one small map for each collapse"""
    w, h = 432, 366; B = (-27, 36, 37, 70); X, Y = np.meshgrid(np.linspace(B[0], B[2], w, np.float32), np.linspace(B[3], B[1], h, np.float32)); land_ = fill(rings_(), B, w * 2, h * 2); land_ = cv2.resize(land_, (w, h), interpolation=cv2.INTER_AREA); e = cv2.morphologyEx((cv2.resize(land_, (w, h)) * 255).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).astype(np.float32)[..., None] / 255; O, N = [], []
    for a in D["a"]: v = cv2.remap(cv2.GaussianBlur(a, (0, 0), .7), ((X + 60) / 1.5).astype(np.float32), ((Y - 30) / 1.5).astype(np.float32), cv2.INTER_CUBIC); o, s = steps(v, AB, AC); l = land_[..., None]; o = o * (.40 + .60 * l); O.append(o * (1 - .55 * e) + 255 * .55 * e)
    g = 40 * (1 - land_[..., None]) * np.array((.3, .7, 1.2)) + land_[..., None] * np.array((60, 78, 96)); N = g * (1 - .4 * e) + 255 * .4 * e; return [x.astype(np.float32) for x in O], N.astype(np.float32)
def paste(im, a, x, y, w, h, al=1.0, edge=None, ew=0):
    X, Y, W_, H_ = x * Q, y * Q, w * Q, h * Q; x0, y0, x1, y1 = int(np.floor(X)), int(np.floor(Y)), int(np.ceil(X + W_)), int(np.ceil(Y + H_)); x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0 or al < .01: return
    k = a.shape[1] / W_; b = cv2.GaussianBlur(a, (0, 0), max(k * .42, .3)) if k > 1.25 else a; M_ = np.float32([[k, 0, (x0 - X + .5) * k - .5], [0, a.shape[0] / H_, (y0 - Y + .5) * a.shape[0] / H_ - .5]]); o = cv2.warpAffine(b, M_, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); r = im[y0:y1, x0:x1].astype(np.float32); xs, ys = np.arange(x0, x1), np.arange(y0, y1); m = (np.clip(np.minimum(xs + 1 - X, X + W_ - xs), 0, 1)[None] * np.clip(np.minimum(ys + 1 - Y, Y + H_ - ys), 0, 1)[:, None])[..., None] * al
    if edge is not None and ew > .2: q = np.minimum(np.minimum(xs + .5 - X, X + W_ - xs - .5)[None], np.minimum(ys + .5 - Y, Y + H_ - ys - .5)[:, None]); g = np.clip(ew * Q - q, 0, 1)[..., None]; o = o * (1 - g) + np.array(edge, np.float32) * g
    im[y0:y1, x0:x1] = np.clip(r * (1 - m) + o * m, 0, 255).astype(np.uint8)
def night(t, a, z, lon=0): c = top([(a - 1, lon, 78, 21000, 0, 0, 0, 0), (z + 1, lon + 10, 78, 19500, 0, -10, 0, 0)])(t); globe(c, night=.25, expo=.26); coast(c, .16); return finish(bloom=.5, th=.6, vig=.3)
def cetband(im, t, a, a1):
    """every year of central England's temperature is too much to read; its length is the point"""
def so(t):
    a, z, q = S_("so"), Z_("so"), cue("so1", "took", .28) - .45
    def ask():
        h = dy("2026-11-11T12:00") + .12 * (t - a); c = top([(a - 1, 0, 74, 29000, 0, 0, .40, -.06), (q + 2, 0, 70, 24500, 2, 4, .40, -.06)])(t); globe(c); bands(c, at(D["hu"], HT, h), UB, UC, .42); coast(c, 1, uk=1.0); silk("so", lambda: Polar(D["hu"], D["hv"], HT, lambda k: dy("2026-11-11T12:00") + .002 * k, int((q + 1.2 - a) * 60) + 80, n=8500, seed=6)).draw(c, (t - a) * 60, 1.0); im = finish(bloom=.9, th=.5, vig=.25); text(im, 72, 110, "Does it bring", "d", 220, IVORY, fade(t, a + .2)); text(im, 72, 350, "the cold?", "d", 250, ICE_, fade(t, a + .2)); credit(im, "Wind 19 miles up, 11 November: NOAA GFS analysis"); return im
    def wall():
        m2, m3 = b0("so2") - .2, b0("so3") - .2; im = night(t, a, z); O, N = tiles(); order = np.argsort(np.argsort(CET)); nc = int(COLD.sum()); bl, og = cue("so2", "blue", .7) - .3, cue("so2", "orange", .88) - .3; ST_ = max(.05, (m2 + .6 - (q + .4)) / 38)
        text(im, 72, 34, "38 collapses since 1958", "d", 104, IVORY, fade(t, q + .2, m3)); text(im, 2488, 62, "November to February", "s", 58, IVORY, fade(t, q + .4, m2 + .4), "r"); text(im, 2488, 62, "2 to 6 weeks later", "b", 58, IVORY, fade(t, m2 + .6, m3), "r")
        for n in range(38):
            c0, r0 = n % 8, n // 8; x, y, w = 72 + c0 * 304, 190 + r0 * 236, 288; h = 214; k = order[n]
            if k < nc: c1, r1 = k % 6, k // 6; x1, y1 = 72 + c1 * 246, 420 + r1 * 218
            else: k -= nc; c1, r1 = k % 4, k // 4; x1, y1 = 1570 + c1 * 232, 420 + r1 * 218
            d = float(ease((t - m3 + .1 - .012 * order[n]) / 1.3)); w1 = 232 if order[n] < nc else 218; X, Y, W_ = mix(x, x1, d), mix(y, y1, d), mix(w, w1, d); H_ = W_ * h / w; e = fade(t, q + .4 + n * ST_, 1e9, .45); f = float(ease((t - (bl if COLD[n] else og)) / .4)); on = float(ease((t - bl) / .4)) * (1 - float(ease((t - og) / .4))); dim = 1 - .55 * on * (not COLD[n])
            paste(im, O[n] * dim, X, Y, W_, H_, e, (120, 200, 255) if COLD[n] else (255, 190, 100), 7 * f); text(im, X + 14, Y + H_ - 56, f"{EV[n]:%b} {EV[n].year}", "b", 38, IVORY, e, shadow=2.4)
        if t > m3 - .5: f = fade(t, m3 + .5); text(im, 72, 40, f"{nc}", "d", 300, ICE_, f); w = width(f"{nc}", "d", int(300 * Q)) / Q; text(im, 72 + w + 40, 90, "colder", "d", 120, ICE_, f); text(im, 72 + w + 44, 236, "than normal in England", "s", 54, IVORY, f); text(im, 1570, 40, f"{38 - nc}", "d", 300, WARM, f); w = width(f"{38 - nc}", "d", int(300 * Q)) / Q; text(im, 1570 + w + 40, 90, "milder", "d", 120, WARM, f)
        v = fade(t, cue("so3", "ordinary", .5) - .3); text(im, 1540, 1318, "Any stretch of winter: 44% colder", "s", 54, IVORY, v); text(im, 640, 1318, "After a collapse: 63%", "b", 54, ICE_, v); credit(im, "Weeks 3 to 6 after each collapse, against normal. Dates: NOAA. Maps: ERA5. Colder or milder: Met Office HadCET" if t < m3 else "Dates: NOAA. ERA5, HadCET"); return im
    return melt(t, [(0, ask), (q, wall)])
# ── two winters ──
PB = (-60, 30, 60, 90); PLA = 30 + 1.5 * np.arange(41); PLO = -60 + 1.5 * np.arange(81)
I18, I24 = (next(i for i, e in enumerate(EV) if e.year == y and e.month == m) for y, m in ((2018, 2), (2024, 1)))
@lru_cache(4)
def tex(i, al):
    w, h = 3840, 1920; o = cv2.resize(DAY[:DAY.shape[0] // 3, DAY.shape[1] // 3:DAY.shape[1] * 2 // 3], (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32); X, Y = np.meshgrid(np.linspace(-60, 60, w, np.float32), np.linspace(90, 30, h, np.float32)); v = cv2.remap(cv2.GaussianBlur(D["a"][i], (0, 0), .7), ((X + 60) / 1.5).astype(np.float32), ((Y - 30) / 1.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); s, e = steps(v, AB, AC); wt = cv2.resize(1 - fill(rings_(), PB, w, h), (w, h))[..., None]; m = al * (.92 - .50 * wt); o = o * (1 - m) + s * m * (.9 - .15 * wt); return np.clip(o, 0, 255).astype(np.uint8)
@lru_cache(4)
def isos(i): p = cv2.GaussianBlur(D["p"][i], (0, 0), .8); g = contourpy.contour_generator(PLO, PLA, p); return p, [(v, [l for l in g.lines(v) if len(l) > 14]) for v in range(984, 1045, 3)]
@lru_cache(None)
def geo(i):
    """the average wind that goes with the average pressure"""
    p = cv2.GaussianBlur(D["p"][i], (0, 0), 1.0) * 100; f = 2 * 7.292e-5 * np.sin(np.radians(PLA))[:, None]; m = 1.5 * 111195; u = -np.gradient(p, axis=0) / m / 1.2 / f; v = np.gradient(p, axis=1) / m / np.cos(np.radians(np.minimum(PLA, 85)))[:, None] / 1.2 / f; U, V = (np.zeros((2, 61, 360), np.float32) for _ in range(2)); la = 90 - np.arange(61)
    for o, s in ((U, u), (V, v)): x, y = np.meshgrid(np.arange(-60, 60), la); o[:, :, np.arange(-60, 60) % 360] = cv2.remap(s.astype(np.float32), ((x + 60) / 1.5).astype(np.float32), ((y - 30) / 1.5).astype(np.float32), cv2.INTER_LINEAR)
    return U, V
def panel(c, i, k, x=None, press=0.0, wind=.8, al=.86, seed=0):
    G.texture("sat", tex(i, al)) if CUR.get("tex") != (i, al) else None; CUR["tex"] = (i, al); G.fb.scissor = None if x is None else (int(round(x[0] * Q)), 0, int(round(x[1] * Q)) - int(round(x[0] * Q)), H); G.earth(c, bb=PB, relief=0, sunk=0, haze=.5, satmix=1, night=.35, world=1.0, steps=2); coast(c, 1.0, uk=.8)
    if press > .01:
        for v, R in isos(i)[1]:
            for l in R: A, B = xyz(l[:-1, 0], l[:-1, 1], 4), xyz(l[1:, 0], l[1:, 1], 4); G.strips(c, A, B, *(np.tile(np.r_[lin(IVORY), .85 * press], (len(A), 1)),) * 2, np.full(len(A), .0034), np.full(len(A), .0034))
    U, V = geo(i); silk(f"geo{i}", lambda: Polar(U, V, np.array([0., 1.]), lambda k: 0., 1500, n=3600, south=34, height=5, reach=2100., trail=70, life=200, speedy=11, seed=4)).draw(c, k, wind, .0030, 1.0, 13)
CUR = {}
def HL(im, c, i, a, big=190):
    p = isos(i)[0]
    if i == I18: S = (("H", (-60, 20, 62, 90), np.argmax), ("L", (-40, 10, 40, 58), np.argmin))
    else: S = (("L", (-40, 40, 58, 80), np.argmin), ("H", (-40, 20, 34, 52), np.argmax))
    for n, (w, e, s, q), fn in S: m = (PLO[None] >= w) & (PLO[None] <= e) & (PLA[:, None] >= s) & (PLA[:, None] <= q); j, k = np.unravel_index(fn(np.where(m, p, -9e3 if fn is np.argmax else 9e3)), p.shape); x, y, _ = P_(c, PLO[k], PLA[j]); y = min(y, 1200); text(im, x, y - big * .7, n, "d", big, GOLD if n == "H" else (150, 210, 255), a, "m", shadow=2.4); text(im, x, y + big * .42, f"{p[j, k]:.0f}", "b", 52, IVORY, a, "m", shadow=2.4)
def keyT(im, a, x=270, y=1290):
    if a < .01: return
    for i, c in enumerate(AC): m = np.zeros((H, W), np.uint8); cv2.rectangle(m, (int((x + i * 90) * Q), int(y * Q)), (int((x + i * 90 + 84) * Q), int((y + 40) * Q)), 255, -1); blend(im, m, c, a)
    text(im, x - 24, y - 10, "colder", "b", 48, IVORY, a, "r"); text(im, x + 836, y - 10, "milder", "b", 48, IVORY, a)
def two(t):
    a, z, m2, m3 = S_("two"), Z_("two"), b0("two2") - .3, b0("two3") - .3; f = float(ease((t - m3 + .2) / 1.2)); s = "Colours: against normal, weeks 3 to 6 after the collapse. ERA5"
    def single(i, k0, big, l1, l2, col):
        c = path([(k0 - 1, 0, 57, 21000, 0, 0, 14, .24, 0), (k0 + 14, 4, 57, 18500, 0, -2, 14, .24, 0)], 1)(t); panel(c, i, (t - k0 + 1) * 60); im = finish(bloom=.6, th=.75, vig=.2); scrim(im, left=1150, a=.62); rise(im, t, k0 + .1, 1e3, 72, 80, big, "d", 210); return im, c
    def one():
        im, c = single(I18, a, "2018", "", "", 0); w = cue("two1", "beast", .55) - .4; rise(im, t, a + .5, w, 80, 350, "The vortex split on 12 February", "s", 62); rise(im, t, w, 1e3, 72, 340, "The Beast", "d", 170, ICE_); rise(im, t, w, 1e3, 72, 530, "from the East", "d", 170, ICE_); g = cue("two1", "minus", .85) - .3; rise(im, t, g, 1e3, 72, 800, "−14.2°C", "d", 200, IVORY); rise(im, t, g + .1, 1e3, 82, 1050, "Faversham, Kent", "s", 62); keyT(im, fade(t, a + .4)); credit(im, s + ", Met Office"); return im
    def second(): im, c = single(I24, m2, "2024", "", "", 0); rise(im, t, m2 + .5, 1e3, 80, 350, "It broke on 16 January", "s", 62); w = cue("two2", "warmest", .7) - .4; rise(im, t, w, 1e3, 72, 480, "Warmest February", "d", 150, WARM); rise(im, t, w, 1e3, 72, 650, "on record", "d", 150, WARM); rise(im, t, w + .2, 1e3, 82, 850, "England and Wales", "s", 62); keyT(im, 1); credit(im, s + ", Met Office"); return im
    def both():
        X = [(0, 1275), (1285, 2560)]; kit.G.fb.scissor = None; G.begin(); C = []
        for x, i in zip(X, (I18, I24)): c = path([(m3 - 1, -6, 61, 33500, 0, 0, 14, ((x[0] + x[1]) / 2 - 1280) / 720, -.12), (z + 1, -4, 61, 32000, 0, 0, 14, ((x[0] + x[1]) / 2 - 1280) / 720, -.12)], 1)(t); C.append(c); panel(c, i, (t - m3 + 1) * 60, x, 1.0, .75, .62)
        im = finish(bloom=.6, th=.75, vig=.12); scrim(im, top=260, a=.45); e1, e2 = fade(t, cue("two3", "high", .2) - .4), fade(t, cue("two3", "other", .72) - .4)
        for x, i, n, w, e, col in ((X[0], I18, "2018", "east wind", e1, ICE_), (X[1], I24, "2024", "Atlantic wind", e2, WARM)): text(im, x[0] + 72, 44, n, "d", 150, IVORY, 1); text(im, x[0] + 78, 226, w, "b", 54, col, e); HL(im, C[X.index(x)], i, e)
        keyT(im, 1); credit(im, "Lines join equal pressure. " + s); return im
    return melt(t, [(0, one), (m2, second), (m3, both)])
# ── thirty-one Januaries ──
TN = 288
@lru_cache(None)
def disc():
    y, x = np.mgrid[0:TN, 0:TN].astype(np.float32); x = (x + .5) / TN * 2 - 1; y = (y + .5) / TN * 2 - 1; r = np.hypot(x, y); la = 90 - 2 * np.degrees(np.arctan(r * np.tan(np.radians(23)))); lo = np.degrees(np.arctan2(x, y)) % 360; m = np.clip((.985 - r) * TN / 2, 0, 1)
    wx = ((lo + 180) % 360) / 360 * WT.shape[1]; wy = (90 - la) / 180 * WT.shape[0]; l = 1 - cv2.remap(cv2.GaussianBlur(WT[..., 0].astype(np.float32), (0, 0), 5), wx.astype(np.float32), wy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); e = cv2.morphologyEx(l, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); return (lo / 2).astype(np.float32), (90 - la).astype(np.float32), m[..., None], np.clip(l, 0, 1)[..., None], np.clip(e * 1.1, 0, 1)[..., None]
E60 = D["e60"]; BROKE = E60.min(1) < 0; FIRST = np.where(BROKE, (E60 < 0).argmax(1), 99); NB = int(BROKE.sum()); D0 = dt.date(int(str(D["run"])[:4]), int(str(D["run"])[4:6]), int(str(D["run"])[6:]))
UT = [(255, 96, 78), (238, 84, 80), (160, 62, 84), (24, 52, 92), (22, 84, 164), (30, 128, 220), (70, 184, 246), (170, 234, 255)]
def fut(i, d): j = int(np.clip(np.floor(d), 0, 34)); u = d - j; return D["eu"][i, j].astype(np.float32) * (1 - u) + D["eu"][i, j + 1].astype(np.float32) * u
def jan(t):
    a, z, m2, m3 = S_("jan"), Z_("jan"), b0("jan2") - .3, b0("jan3") - .3; f = float(ease((t - m3 + .1) / .8)); lx, ly, dm, l, e = disc()
    def wall():
        im = night(t, a, z, 40); d = float(np.interp(t, *clockcurve([(a, 0), (a + 2.2, 0), (m2 + .4, 12), (m2 + 6.2 if m2 + 6.2 < m3 - .6 else m3 - .6, 35), (z, 35)], a, z, 10))); day = D0 + dt.timedelta(days=int(d + 1e-6)); dated(im, 72, 26, f"{day.day} {day:%B}", "d", 132, IVORY, fade(t, a + .2)); text(im, 2488, 34, "31 forecasts of the vortex", "s", 62, IVORY, fade(t, a + .2), "r"); n = int((FIRST <= d).sum())
        for i in range(31):
            x, y = 72 + (i % 8) * 305, 208 + (i // 8) * 290; v = cv2.remap(np.concatenate([u := fut(i, d), u[:, :1]], 1), lx, ly, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); o, g = steps(v, UB, UT); o = o * (.86 + .14 * l) + (255 - o) * .30 * e; k = fade(t, a + .3 + i * .05, 1e9, .3); w = 272; X, Y = x, y
            b = float(np.clip((d - FIRST[i]) / .8, 0, 1)); b0_ = im[int(Y * Q):int(Y * Q) + int(np.ceil(w * Q)), int(X * Q):int(X * Q) + int(np.ceil(w * Q))]; q = cv2.resize(np.concatenate([o, dm * 255], 2), b0_.shape[1::-1], interpolation=cv2.INTER_AREA); M_ = q[..., 3:] / 255 * k * (1 - .45 * (1 - b) * float(ease((d - 30) / 4))); b0_[:] = np.clip(b0_ * (1 - M_) + q[..., :3] * M_, 0, 255).astype(np.uint8)
            if b > .01: glows_ring(im, X + w / 2, Y + w / 2, w / 2, GOLD, b)
        g = fade(t, m2); text(im, 72 + 7 * 305 + 136, 208 + 3 * 290 + 6, f"{n}", "d", 210, GOLD, g, "m"); text(im, 72 + 7 * 305 + 136, 208 + 3 * 290 + 222, "broken", "b", 52, GOLD, g, "m"); r = cue("jan2", "nineteenth|19th|19", .95) - .6; credit(im, f"NOAA GEFS, 31 runs of {D0.day} December. Broken: average wind at 60°N, 19 miles up, turns backwards"); return im
    def one():
        T = np.arange(len(D["fu"]), dtype=float); X, K = clockcurve([(m3 - 1, 13), (m3 + .8, 14), (z - .6, 34.5), (z + 1, 34.8)], m3, z, 14); d = float(np.interp(t, X, K)); c = top([(m3 - 1, 0, 77, 31500, 0, 0, .36, 0), (z + 1, 10, 79, 28500, 4, -8, .36, 0)])(t); globe(c); bands(c, at(D["fu"], T, d), UB, UC, .42); coast(c, 1, uk=.7)
        silk("fut", lambda: Polar(D["fu"], D["fv"], T, lambda k: float(np.interp(m3 + k / 60, X, K)), int((z - m3) * 60) + 80, n=8500, seed=8)).draw(c, (t - m3) * 60, 1.0); im = finish(bloom=.9, th=.5, vig=.25); q = D0 + dt.timedelta(days=int(d)); w = cue("jan3", "higher", .3) - .5; n = cue("jan3", "strong", .5) - .4
        dated(im, 72, 60, f"{q.day} {q:%B}", "d", 150, IVORY); text(im, 80, 250, "one of the 12 that break", "s", 60, IVORY); rise(im, t, m3 + .4, w, 72, 470, f"{NB} of 31", "d", 230, GOLD); rise(im, t, m3 + .5, w, 82, 750, "forecasts from NOAA break it", "s", 62)
        rise(im, t, w, 1e3, 72, 470, "60–75%", "d", 230, GOLD); rise(im, t, w + .1, 1e3, 82, 750, "in Severe Weather Europe’s count", "s", 62); rise(im, t, n, 1e3, 72, 930, "+ a strong El Niño", "d", 120, WARM); credit(im, f"NOAA GEFS, run of {D0.day} December. 60–75%: Severe Weather Europe, 23 December, mid to late January, three systems. El Niño: NOAA CPC"); return im
    return melt(t, [(0, wall), (m3, one)])
def glows_ring(im, x, y, r, col, a): m = np.zeros((H, W), np.uint8); cv2.circle(m, (int(x * Q * 16), int(y * Q * 16)), int(r * Q * 16), 255, max(2, int(9 * Q)), cv2.LINE_AA, 4); blend(im, m, col, a)
# ── the wait ──
def pres(h):
    p = cv2.GaussianBlur(np.concatenate([(q := at(D["sp"], ST, h)), q[:, :1]], 1), (0, 0), 1.2); return p
def when(t):
    a, z, m = S_("when"), Z_("when"), b0("when2") - .3; f = float(ease((t - m + .2) / 1.6)); c = top([(a - 1, 0, 76, 31000, 0, 0, .0, -.22), (m - .4, 0, 74, 27000, 0, 0, .0, -.22), (m + 2, -6, 57, 13500, 4, 3, .22, 0), (z + 1, -4, 56, 12000, 4, 3, .22, 0)])(t); X, K = clockcurve([(a, dy("2026-12-25")), (m + 2, dy("2026-12-27T18:00")), (z + 1, dy("2026-12-27T18:00"))], a, z); hs = float(np.interp(t, [m, z], [dy("2026-12-29"), dy("2027-01-01")])); globe(c, night=1.5 + .6 * f, expo=mix(.75, 1, f)); coast(c, 1, uk=.5 + .5 * f)
    if f < .99: silk("when", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(a + k / 60, X, K)), int((m + 2 - a) * 60) + 80, n=7500, seed=9)).draw(c, (t - a) * 60, .75 * (1 - f))
    if f > .01:
        p = pres(hs); g = contourpy.contour_generator(np.arange(361) - 0., 90. - np.arange(p.shape[0]), p)
        for v in range(960, 1048, 4):
            for l in g.lines(v):
                if len(l) > 16: l = l[(l[:, 1] > 25) & (l[:, 1] < 86)]; A, B = xyz(l[:-1, 0], l[:-1, 1], 5), xyz(l[1:, 0], l[1:, 1], 5); k = np.linalg.norm(A - B, axis=1) < .06; A, B = A[k], B[k]; G.strips(c, A, B, *(np.tile(np.r_[lin(IVORY), .75 * f], (len(A), 1)),) * 2, np.full(len(A), .0030), np.full(len(A), .0030))
        silk("whenj", lambda: near(m, z)).draw(c, (t - m) * 60, .8 * f, .0030, 1.5, 24)
    im = finish(bloom=.85, th=.5, vig=.25); e = fade(t, a + .2, m + .1); text(im, 1280, 54, "If it breaks on 20 January", "d", 140, IVORY, e, "m"); x = lambda d: 190 + 2180 * (dt.date.fromisoformat(d) - dt.date(2027, 1, 1)).days / 73; y = 470
    if e > .01:
        stroke(im, [(x("2027-01-01"), y), (x("2027-03-15"), y)], IVORY, 6, .75 * e); [(stroke(im, [(x(d), y - 18), (x(d), y + 18)], IVORY, 6, e), text(im, x(d) + (0 if k else 0), y + 34, n, "b", 60, IVORY, e, "l" if not k else "m")) for k, (d, n) in enumerate((("2027-01-01", "1 January"), ("2027-02-01", "1 February"), ("2027-03-01", "1 March")))]; b = fade(t, cue("when1", "twentieth|20th|20", .3) - .3, m + .1); ring(im, x("2027-01-20"), y, 24, COR, b); text(im, x("2027-01-20"), y - 130, "breaks", "b", 64, COR, b, "m"); w = cue("when1", "two|2", .4) - .3; u = float(ease((t - w) / 1.4)); p0, p1 = x("2027-02-03"), x("2027-03-03"); glows(im, [([(p0, y), (mix(p0, p1, max(u, .02)), y)], ICE_, 40, float(u > 0) * e)]); text(im, (p0 + p1) / 2, y - 150, "could reach the ground", "b", 64, ICE_, fade(t, w + .4, m + .1), "m")
    g = fade(t, m + .4); d = dt.datetime(2026, 12, 1) + dt.timedelta(days=hs); text(im, 72, 70, "No vortex needed", "d", 170, IVORY, g); text(im, 80, 280, f"{d:%A} {d.day} {d:%B}: a north-westerly" if 0 else f"{d:%A} {d.day} {d:%B}, forecast", "s", 62, IVORY, g); w = cue("when2", "office", .6) - .5; rise(im, t, w, 1e3, 72, 860, "“A chance that colder…", "d", 104, ICE_); rise(im, t, w, 1e3, 72, 984, "conditions may develop”", "d", 104, ICE_); rise(im, t, w + .2, 1e3, 80, 1130, "Met Office outlook, 11 to 25 January", "s", 58); credit(im, "Dates: two to six weeks is the Met Office’s usual range" if t < m else "Pressure: NOAA GFS, run of 28 December. Outlook issued 27 December"); return im
def near(m, z):
    """wind that goes with the pressure lines, forecast days"""
    H_ = np.arange(dy("2026-12-28T18:00"), dy("2027-01-02"), .25); U, V = [], []
    for h in H_: p = pres(h)[:, :360] * 100; la = 90. - np.arange(p.shape[0]); f = 2 * 7.292e-5 * np.sin(np.radians(np.maximum(la, 20)))[:, None]; U.append(np.gradient(p, axis=0) / 111195 / 1.2 / f * .7); V.append((np.roll(p, -1, 1) - np.roll(p, 1, 1)) / 2 / 111195 / np.cos(np.radians(np.minimum(la, 84)))[:, None] / 1.2 / f * .7)
    return Polar(np.clip(np.array(U, np.float32), -45, 45), np.clip(np.array(V, np.float32), -45, 45), H_, lambda k: float(np.interp(m + k / 60, [m, z], [dy("2026-12-29"), dy("2027-01-01")])), int((z - m) * 60) + 80, n=7000, south=36, height=5, reach=900., trail=60, life=180, speedy=22, seed=6)
def watch(t):
    a, z = S_("watch"), Z_("watch"); X = [(0, 1275), (1285, 2560)]; w1, w2 = cue("watch1", "first", .15) - .3, cue("watch1", "second", .6) - .4; kk = lambda x: ((x[0] + x[1]) / 2 - 1280) / 720; G.begin(); G.fb.scissor = None
    X_, K = clockcurve([(a, dy("2026-11-07")), (z, dy("2026-11-13"))], a, z); h = float(np.interp(t, X_, K)); x = X[0]; c = top([(a - 1, 0, 76, 33000, 0, 0, kk(x), -.06), (z + 1, 0, 76, 31000, 0, 0, kk(x), -.06)])(t); S = (0, 0, int(1275 * Q), H); G.fb.scissor = S; globe(c, expo=mix(.3, 1, float(ease((t - w1) / .6)))); G.fb.scissor = S; bands(c, at(D["hu"], HT, h), UB, UC, .46 * float(ease((t - w1) / .6))); coast(c, 1, uk=.5); silk("watch", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(a + k / 60, X_, K)), int((z - a) * 60) + 80, n=8000, seed=12)).draw(c, (t - a) * 60, float(ease((t - w1) / .6)))
    x = X[1]; e = float(ease((t - w2) / .6)); c2 = path([(a - 1, -6, 61, 33500, 0, 0, 14, kk(x), -.28), (z + 1, -4, 61, 32000, 0, 0, 14, kk(x), -.28)], 1)(t); panel(c2, I18, (t - a + 1) * 60, x, e, .75 * e, .62); im = finish(bloom=.75, th=.6, vig=.12); im[:, int(1285 * Q):] = (im[:, int(1285 * Q):] * mix(.28, 1, e)).astype(np.uint8); scrim(im, top=420, a=.6); text(im, 72, 50, "1. Backwards", "d", 150, IVORY, fade(t, w1)); text(im, 80, 236, "for weeks, not days", "b", 64, COR, fade(t, cue("watch1", "weeks", .45) - .4)); text(im, 1357, 50, "2. High to the north", "d", 128, IVORY, fade(t, w2)); text(im, 1365, 236, "it opens the door", "b", 54, ICE_, fade(t, cue("watch1", "opens", .9) - .4)); HL(im, c2, I18, fade(t, w2 + .3)); credit(im, "Left: November 2026, NOAA GFS. Right: after the February 2018 collapse, ERA5"); return im
def end(t):
    a, z = S_("end"), Z_("end"); X, K = clockcurve([(a, dy("2026-12-20")), (z, dy("2026-12-28"))], a, z); h = float(np.interp(t, X, K)); c = top([(a - 1, 0, 70, 24000, 4, 0, .34, 0), (z + 1, 0, 78, 34000, 0, -8, .34, 0)])(t); globe(c); bands(c, at(D["hu"], HT, h), UB, UC, .42); coast(c, 1, uk=.8); silk("end", lambda: Polar(D["hu"], D["hv"], HT, lambda k: float(np.interp(a + k / 60, X, K)), int((z - a) * 60) + 80, n=8500, seed=2)).draw(c, (t - a) * 60, 1.0); im = finish(bloom=.9, th=.5, vig=.25); m = cue("end1", "dice", .7) - .4; q = b0("end2") - .5; scrim(im, top=520, a=.6 * float(ease((q + .6 - t) / 1.0))); o = float(ease((q - t) / .6)); base = im.copy() if o < 1 else None; rise(im, t, a + .3, m, 72, 60, "Broken once", "d", 200); rise(im, t, a + .5, m, 80, 290, "and Britain hardly noticed", "s", 74); f = fade(t, m); text(im, 72, 60, "Loaded dice,", "d", 200, IVORY, f); text(im, 72, 270, "not a promise", "d", 200, GOLD, f); im = im if o >= 1 else (base * (1 - o) + im * o).astype(np.uint8); credit(im, NASA + ". City lights: NASA"); u = float(ease((t - z + 1.6) / 1.4)); return (im * (1 - u)).astype(np.uint8) if u > 0 else im
SCN = {"hook": hook, "what": what, "break": brk, "back": back, "so": so, "two": two, "jan": jan, "when": when, "watch": watch, "end": end}
def frame(t):
    for x, y in zip(TM["scenes"], TM["scenes"][1:]):
        u = (t - y["start"]) / .5 + .5
        if 0 < u < 1: u = float(ease(u)); return np.clip(SCN[x["scene"]](t).astype(np.float32) * (1 - u) + SCN[y["scene"]](t).astype(np.float32) * u + .5, 0, 255).astype(np.uint8)
    return SCN[[s["scene"] for s in TM["scenes"] if s["start"] <= t + 1e-6][-1]](t)
kit.frame = frame
if __name__ == "__main__":
    A = sys.argv
    if A[1] == "--stills":
        os.makedirs(A[2], exist_ok=True)
        for q in A[3:]: t = float(q) if q[0].isdigit() else mix(b0(q.split("*")[0]), b1(q.split("*")[0]), float(q.split("*")[1])); s = time.time(); BOX.clear(); im = frame(t); [print("  ", q, w, flush=True) for w in clash()]; cv2.imwrite(f"{A[2]}/{q.replace('*', '_')}.jpg", im[..., ::-1], [1, 92]); print(q, round(t, 2), round(time.time() - s, 1), "s", flush=True)
    elif A[1] == "--clip": write(A[4], int(float(A[2]) * FPS), int(float(A[3]) * FPS))
    elif A[1] == "--part": i, n = int(A[2]), int(A[3]); N = int(round(DUR * FPS)); os.makedirs(A[4], exist_ok=True); write(f"{A[4]}/part_{i:03d}.mp4", N * i // n, N * (i + 1) // n)
