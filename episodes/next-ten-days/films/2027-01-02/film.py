"""Storm Eric reviewed, then the next five days, from the 1 January 2027 noon run: which scene comes when. Shared scenes are in ../../show.py; the satellite, the measured map and the contest are here.
python film.py --stills OUT t t | --sheet OUT | --part i n OUT | --clip a b FILE | --motion a b   (UTJ_H=720 to look, 1440 for the film)"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.environ["N10_FILM"] = HERE; sys.path.insert(0, os.path.join(HERE, "..", "..")); from show import *
T = J["town"]; PL = J["places"]; RED, AMB = (255, 96, 84), (255, 184, 84); HB, FB, SB = (-6., 50., 2., 53.75), (-6., 50., 2., 53.6), (-6., 50.1, 2., 55.6); NS = J["sat"]
KIND["hours"] = dict(e=[.75, 2, 3, 4, 5], c=[None, (44, 104, 196), (78, 152, 236), (140, 196, 250), (206, 230, 255), (255, 255, 255)], r=(0, 7), n=["1", "2", "3", "4", "5"], u="hours")
KIND["cm"] = dict(e=[1, 2, 5, 10], c=[None, (52, 108, 200), (104, 166, 240), (184, 216, 252), (255, 255, 255)], r=(0, 16), n=["1", "2", "5", "10"], u="cm of snow")
KIND["few"] = dict(e=[.5, 1, 2, 3], c=[None, (52, 108, 200), (104, 166, 240), (184, 216, 252), (255, 255, 255)], r=(0, 8), n=["½", "1", "2", "3"], u="cm of snow")
for _k in ("hours", "cm", "few"): KIND[_k]["lut"] = stepped(KIND[_k]["e"], KIND[_k]["c"], *KIND[_k]["r"])
CITY.update({"Little Rissington": (51.87, -1.69), "Sennybridge": (52.07, -3.62), "Biggin Hill": (51.33, .03), "Fairford": (51.68, -1.79), "Jersey": (49.21, -2.2), "Birdlip Hill": (51.83, -2.1), "Cheltenham": (51.9, -2.07), "Shrewsbury": (52.71, -2.74), "Pennines": (53.75, -2.0), "Peak District": (53.35, -1.85), "Isles of Scilly": (49.92, -6.3)})
LEFT.update({"Bristol", "Swansea", "Brecon", "Sennybridge", "Isles of Scilly", "Birdlip Hill"}); LEFT.discard("Manchester"); NOTE = "Measured on 1 January 2027: public weather station and airport reports"
up = lambda n, k=4: cv2.GaussianBlur(cv2.resize(Z[n].astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), (0, 0), k * .45)
def grow(b, n, k=4): dx, dy = (b[2] - b[0]) / (n[1] - 1) / 2 * (1 - 1 / k), (b[3] - b[1]) / (n[0] - 1) / 2 * (1 - 1 / k); return (b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy)      # the box of the finer copy
@lru_cache(None)
def fine(n):
    a = Z[n].copy()
    if n[:3] == "fri": a[(np.linspace(FB[3], FB[1], len(a))[:, None] < 51.15) & (np.linspace(FB[0], FB[2], a.shape[1])[None] > 1.45)] = 0      # the corner of France, cut by the edge of the box
    return np.clip(up(n), 0, None), grow(SB if n.startswith("sun") else FB, a.shape)
def fine_cm(n): return (Z["map_" + n].astype(np.float32) * .07, FLD)                                                       # 7 mm of snow for each mm of water
# ── the real day from space: whole pictures, ten minutes apart, never blended ──
@lru_cache(3)
def photo(n): return cv2.imdecode(Z[n], 1)[..., ::-1]
def space(t, a, cam, hold=4, first=0, stop=None, coastal=.55):
    """hold: film frames each picture stays"""
    i = int(np.clip(first + int(round((t - a) * 60)) // hold, 0, (stop or NS) - 1)); im = photo(f"sat_{i:03d}"); d = im.astype(np.float32); lum = d.mean(); 
    keep = G.T["gnd"], G.T["mask"], G.gb; G.T["gnd"], G.T["mask"] = SKY.get("gnd"), SKY.get("mask")
    for k in ("gnd", "mask"): G.T[k] is None and G.T.pop(k)
    G.ground(im.copy(), np.zeros((8, 8), np.uint8), (-24., 44., 14., 62.)); SKY.update(gnd=G.T["gnd"], mask=G.T["mask"]); v = cam(t); G.map(v, land=1.0, sea=SEA, dim=.92); coast(v, coastal, 0); o = end(bloom=.15, th=.95, sat=1.10)
    G.T["gnd"], G.T["mask"], G.gb = keep; return o, v, -12 + i / 6.                                                       # hours from midnight on New Year's Day
SKY = {}
def clockface(im, h, a=1.0, x=2488, an="r"): h = h % 24; text(im, x, 1290, f"{int(h + 1e-6):02d}:{int(round((h % 1) * 60)) % 60:02d} GMT", "b", 60, IVORY, a, an, shadow=4)
def still(t, a, z, n, label, zoom=(1.0, 1.07), at=(.5, .5), dark=.0):
    """a library picture with a slow, steady move, and said to be one"""
    p = photo(n); h, w = p.shape[:2]; s = max(W / w, H / h) * (zoom[0] + (zoom[1] - zoom[0]) * (t - a) / (z - a)); x, y = at[0] * w, at[1] * h; x = np.clip(x, W / s / 2, w - W / s / 2); y = np.clip(y, H / s / 2, h - H / s / 2); q = cv2.warpAffine(small(n), np.float32([[s * w / SMW(n), 0, W / 2 - x * s], [0, s * w / SMW(n), H / 2 - y * s]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); q = (q.astype(np.float32) * (1 - dark) * np.float32([.95, .98, 1.0])).clip(0, 255).astype(np.uint8).copy(); scrim(q, top=330, bottom=230, a=.6); text(q, 72, 1374, label, "s", 30, IVORY, .95); return q
def SMW(n): return small(n).shape[1]
@lru_cache(4)
def small(n): p = photo(n); w = min(int(W * 1.16), p.shape[1]); return cv2.resize(p, (w, int(p.shape[0] * w / p.shape[1])), interpolation=cv2.INTER_AREA)
# ── the contest ──
WHO = dict(arome=("France", 2, 0), gfs=("America", 9, 14), ecmwf=("Europe", 10, 19), icon=("Germany", 11, 10)); KEYN = dict(arome="meteofrance_arome_france", gfs="gfs_global", ecmwf="ecmwf_ifs", icon="icon_eu")
def marks(v, m, t, a, lit=1.0, s=1.0):
    """every place checked: white, snow fell and it said so; red, snow fell and it didn't; amber, it said snow and none fell"""
    P = np.array([(p["lo"], p["la"]) for p in PL]); k = np.arange(len(PL)); e = np.clip((t - a - k * .012) / .5, 0, 1) * lit; C, R = [], []
    for p in PL: f = p[KEYN[m]] >= 1 if m else None; c = ((255, 255, 255), 17) if p["snow"] and f in (True, None) else (RED, 17) if p["snow"] else (AMB, 13) if f else ((150, 176, 214), 5); C.append(c[0]); R.append(c[1])
    L = np.array([lin(c) for c in C]); R = np.array(R) * s; big = R > 8 * s
    G.dots(v, P, np.concatenate([np.tile([.01, .03, .09], (len(P), 1)), e[:, None] * .95], 1), R + 5 * s); G.dots(v, P, np.concatenate([L * 1.15, e[:, None]], 1), R)
def legend(im, a, y=1168, x=80, m=True):
    for i, (c, s) in enumerate((((255, 255, 255), "snow fell, and it said so"), (RED, "snow fell, and it missed it"), (AMB, "it said snow, and none fell")) if m else (((255, 255, 255), "snow fell here"), ((150, 176, 214), "none did"))): dot(im, x + 14, y + i * 62 + 30, 13, c, a); text(im, x + 48, y + i * 62, s, "s", 42, IVORY, a)
def judge(t, m, a, z, cam, words, towns=(), n2=None, flip=1e9):
    """one model's Friday: its map, the places checked against it, and its score. n2: another map that takes over from `flip` on"""
    v = cam(t); A, b = fine("fri_" + m); F = [(A, b, KIND["cm"]["lut"], .92)]
    if n2: u = E(t, flip, flip + .5); B, _ = fine(n2); F = [(A * (1 - u) + B * u, b, KIND["cm"]["lut"], .92)]
    G.map(v, fields=F, land=LAND, sea=SEA, on=1, dim=.86); coast(v, 1, .45); marks(v, m, t, a + .3, lit=1 - E(t, flip, flip + .4) if n2 else 1); im = end(bloom=.3, th=.9); scrim(im, top=330, bottom=260, left=900, a=.55); n, hit, fa = WHO[m]; head(im, t, a, 1e9, n, "Friday's snow, forecast at least a day ahead" if t < flip else "And what it said the day before that")
    k = fade(t, a + .5) * (1 - E(t, flip, flip + .4)); text(im, 72, 330, f"{hit}", "d", 250, IVORY, k); text(im, 84, 620, "of 13 places with snow", "s", 50, IVORY, k); text(im, 72, 700, f"{fa}", "d", 170, AMB if fa else IVORY, k); text(im, 84, 900, "false alarms", "s", 50, IVORY, k)
    for c, s, txt, col, sh in towns: la, lo = CITY[c]; tag(im, v, lo, la, txt, c, fade(t, s), col, 96, "r" if c in LEFT else "l", 44, shift=sh)
    legend(im, k, 1010, m=True); key(im, "cm", fade(t, a + .3), y=1240); credit(im, "Each model's own forecast, by way of Open-Meteo. Snow counted the same way for all four"); return im
def quad(t, a, on, cam=(-2.3, 51.85, 400)):
    """all four at once"""
    G.clear((.004, .012, .035)); w, h = 1276, 716; X = [(0, 0), (1284, 0), (0, 724), (1284, 724)]; v = View(cam[0], cam[1], cam[2] - 3 * (t - a)); L = list(WHO); e = [mix(.15, 1, E(t, on[m], on[m] + .6)) for m in L]
    for m, (x, y), q in zip(L, X, e): G.tile(x, y, w, h); A, b = fine("fri_" + m); G.map(v, fields=[(A, b, KIND["cm"]["lut"], .92)], land=LAND, sea=SEA, on=1, lit=q); G.coast(v, "all", CA, CB, (.9 * q, .96 * q, q, .85), 2.0); marks(v, None, t, a - 2, q, .8)
    G.tile(); im = end(bloom=.3, th=.9)
    for m, (x, y), q in zip(L, X, e): text(im, x + 48, y + 26, WHO[m][0], "d", 92, IVORY, q, shadow=4)
    return im
def duel(t, a, e1, e2, win=True):
    """Sunday, Europe against Germany, in the same colours"""
    G.clear((.004, .012, .035)); X = halves(2); v = View(-2.35, 53.25, 470 - 4 * (t - a)); on = (e1, e2); e = [mix(.22, 1, E(t, s, s + .7)) for s in on]; D = [fine_cm("snowamt"), fine("sun_icon")]
    for (x, w), (A, b), q in zip(X, D, e): G.tile(x, 0, w, 1440); G.map(v, fields=[(cv2.GaussianBlur(A, (0, 0), .7), b, KIND["few"]["lut"], .92)], land=LAND, sea=SEA, on=1, lit=q); G.coast(v, "all", CA, CB, (.9 * q, .96 * q, q, .85), 2.4)
    G.tile(); im = end(bloom=.3, th=.9); scrim(im, top=360, bottom=520, a=.72); la, lo = CITY["Manchester"]
    for (x, w), q, s, (n, sub, val, c) in zip(X, e, on, (("Europe", "ECMWF, main model", "3 cm", SNOW), ("Germany", "ICON, Friday's winner" if win else "ICON, main model", "none", WARM))):
        p = v.px(lo, la, 1440, w); dot(im, x + p[0], p[1], 14, c, q); text(im, x + p[0] + 28, p[1] - 30, "Manchester", "b", 46, IVORY, q, shadow=5); text(im, x + 68, 46, n, "d", 124, IVORY, q); text(im, x + 76, 204, sub, "s", 50, SAND, q); rise(im, t, s + .2, 1e9, x + 68, 900, val, "d", 270, c)
    text(im, 84, 1262, "Snow in Manchester on Sunday, if it all settles", "s", 50, IVORY, fade(t, a + .3)); credit(im, "ECMWF open data, 1 January, 12:00 GMT; ICON by way of Open-Meteo"); return im
# ═════ the film ═════
LRD = np.array([0 if x is None else x for x in J["depth"]["Little Rissington"]], float)
def hook(t):
    k = b0("hook2") - .25; q = cue("hook2", "disagree", .7) - .5
    if br(t) < k:
        cam = path([(-1, -5.2, 52.6, 1230), (3, -4.6, 52.4, 1120), (k + 1, -2.6, 51.9, 760)]); im, v, h = space(t, 0, cam, first=12); scrim(im, top=420, bottom=240, a=.66); text(im, 72, 58, "Storm Eric", "d", 150, IVORY, fade(t, .15)); clockface(im, h, fade(t, .2)); text(im, 2488, 1232, "Thursday" if h < 0 else "New Year's Day", "s", 48, IVORY, fade(t, .2), "r", shadow=4)
        d = float(np.interp(h, np.arange(23), LRD)); la, lo = CITY["Little Rissington"]; n = fade(t, 2.2); tag(im, v, lo, la, f"{d:.0f} cm", "Little Rissington", n, IVORY, 120, "l", 46); credit(im, "Real pictures, one every ten minutes: EUMETSAT Meteosat-12. Depth measured at the weather station"); return im
    if br(t) < q: g, b = cue("hook2", "good", .45) - .4, cue("hook2", "missed", .6) - .5; return quad(t, k, dict(ecmwf=k + .2, gfs=k + .2, icon=min(g, k + 99), arome=b))
    return duel(t, q, q + .2, cue("hook2", "sunday", .98) - .9, win=False)
def fell(t):
    a, k, k2, k3, z = S_("fell"), b0("fell2") - .3, b0("fell3") - .3, cue("fell3", "six", .2) - .4, Z_("fell"); A = Z["hours"]
    def hrs(cam, a, title, sub, towns, zz=1e9, ks=True):
        v = cam(t); G.map(v, fields=[(A, HB, KIND["hours"]["lut"], .90)], land=LAND, sea=SEA, on=1, dim=.9); coast(v, 1, .5); marks(v, None, t, a + .2, s=.85); im = end(bloom=.35, th=.9); scrim(im, top=330, bottom=230, a=.5); head(im, t, a, zz, title, sub)
        for c, s, txt, col, sh in towns: la, lo = CITY[c]; tag(im, v, lo, la, txt, c, fade(t, s), col, 104, "r" if c in LEFT else "l", 46, shift=sh)
        ks and key(im, "hours", fade(t, a + .2)); credit(im, NOTE + ". Sleet counts half"); return im
    if br(t) < k: s = cue("fell1", "fifteen|15", .85) - .4; return hrs(path([(a - 1, -2.0, 52.0, 640), (s, -2.3, 51.95, 480), (k + 1, -2.7, 51.95, 400)]), a, "Where it snowed", "Hours of falling snow, Friday 1 January", [("Little Rissington", cue("fell1", "cotswolds", .6) - .3, "17 cm", IVORY, (0, 0)), ("Sennybridge", s, "15 cm", IVORY, (0, 0))])
    if br(t) < k2: L = [("Birmingham", cue("fell2", "birmingham", .02) - .2, "sleet", WARM, (0, 0)), ("London", cue("fell2", "london", .25) - .2, "rain", (150, 200, 255), (0, -24)), ("Biggin Hill", cue("fell2", "hills", .55) - .2, "snow", SNOW, (0, 30))]; return hrs(path([(k - 1, -1.2, 51.95, 400), (k2 + 1, -.5, 51.75, 300)]), k, "Just out of reach", "Friday, as reported hour by hour", L)
    n = "pic_canal" if br(t) < cue("fell3", "falling", .4) - .5 else "pic_pond"; a3 = k2 if n == "pic_canal" else cue("fell3", "falling", .4) - .5; z3 = a3 + 14; im = still(t, a3, z3, n, "Library picture: Lower Slaughter in the Cotswolds, an earlier winter. Temperatures measured at Little Rissington, four miles away", (1.02, 1.12) if n == "pic_canal" else (1.12, 1.02), (.5, .45))
    h = float(np.interp(t, [cue("fell3", "six", .25), cue("fell3", "falling", .4), cue("fell3", "nine", .9)], [6, 6.3, 9])); te = float(np.interp(h, np.arange(23), [x if x is not None else 0 for x in J["temp"]])); f = fade(t, k2 + .5); text(im, 72, 56, f"{abs(te):.1f}°", "d", 300, WARM if te > .25 else SNOW, f, shadow=4); text(im, 88, 400, "above freezing" if te > .05 else "exactly freezing", "s", 56, IVORY, f, shadow=4); clockface(im, h, f); return im
LINE = np.array([(-3.94, 51.62), (-4.05, 51.72), (-3.99, 51.88), (-3.8, 51.99), (-3.64, 52.1), (-3.38, 52.24), (-3.05, 52.34), (-2.85, 52.44), (-2.8, 52.54), (-2.75, 52.71)])
def hit(t):
    a, k, z = S_("hit"), b0("hit2") - .3, Z_("hit"); c = cue("hit1", "stuck", .2) + 1.4; s, r = cue("hit1", "trains", .45) - .4, cue("hit1", "cheltenham", .75) - .3
    if br(t) < c: return still(t, a, c + .5, "pic_car", "Library picture: a snowy English road, an earlier winter", (1.02, 1.08), (.45, .62)) 
    if br(t) < k:
        v = path([(c - 1, -2.5, 52.0, 300), (k + 1, -2.9, 52.1, 270)])(t); G.map(v, fields=[(Z["hours"], HB, KIND["hours"]["lut"], .62)], land=LAND, sea=SEA, on=1, dim=.8); coast(v, 1, .5); e = E(t, s, s + 2.2); n = max(int(e * 200), 2); q = np.linspace(0, 1, 201)[:n + 1] * (len(LINE) - 1); P = np.stack([np.interp(q, np.arange(len(LINE)), LINE[:, i]) for i in (0, 1)], 1)
        if t > s: C = lambda o: np.tile(np.append(lin(RED) * 1.1, o), (len(P) - 1, 1)); G.lines(v, P[:-1], P[1:], C(.10), w=26, glow=True); G.lines(v, P[:-1], P[1:], C(1), w=7)
        im = end(bloom=.5, th=.8); scrim(im, top=330, bottom=200, a=.5); head(im, t, c - .2, 1e9, "What it did", "Friday 1 January")
        for n_, s_, w_, sh in (("Birdlip Hill", c, "road shut", (-10, 60)), ("Cheltenham", r, "racing called off", (0, -34)), ("Swansea", s, "no trains", (0, 0)), ("Shrewsbury", s + 1.6, "no trains", (0, 0))): la, lo = CITY[n_]; tag(im, v, lo, la, w_, n_, fade(t, s_), IVORY, 84, "r" if n_ in LEFT else "l", 46, shift=sh)
        credit(im, "From National Highways, Transport for Wales and news reports on the day"); return im
    im, v, h = space(t, k, path([(k - 1, -3.6, 50.2, 900), (z + 1, -1.6, 49.7, 820)]), hold=4, first=NS - int((z - k + .6) * 15)); scrim(im, top=330, bottom=230, a=.6); head(im, t, k, 1e9, "The windy side", "Strongest gusts measured on Friday"); clockface(im, h, fade(t, k + .2))
    for n_, s_, w_ in (("Isles of Scilly", cue("hit2", "scilly", .4) - .9, "68 mph"), ("Jersey", cue("hit2", "jersey", .55) - .9, "71 mph")): la, lo = CITY[n_]; tag(im, v, lo + (.9 if n_ != "Jersey" else 0), la, w_, n_, fade(t, s_), WARM, 116, "l", 48, shift=(0, 0))
    f = cue("hit2", "france", .65) - .3; rise(im, t, f, 1e9, 84, 940, "400,000 homes", "d", 150, IVORY); rise(im, t, f + .15, 1e9, 92, 1130, "without power in France", "s", 54, by=12); credit(im, "Real pictures, one every ten minutes: EUMETSAT Meteosat-12"); return im
def race(t):
    a, z = S_("race"), Z_("race"); B = [b0(f"race{i}") - .3 for i in range(2, 6)] + [z]; C = lambda i, x=-2.55, y=51.95: path([(B[i] - 1, x, y, 410), (B[i + 1] + 1, x + .1, y - .05, 365)])
    if br(t) < B[0]:
        v = path([(a - 1, -2.3, 52.0, 560), (B[0] + 1, -2.5, 51.95, 440)])(t); s = cue("race1", "thirteen|13", .95) - 1.3; G.map(v, land=LAND, sea=SEA, dim=.62); coast(v, 1, .5); P = np.array([(p["lo"], p["la"]) for p in PL]); o = np.argsort(P[:, 0]); e = np.zeros(len(P)); a1 = cue("race1", "eighty-three|83|eighty", .6) - 1.2; e[o] = np.clip((t - a1 - np.arange(len(P)) * .018) / .4, 0, 1); sn = np.array([p["snow"] for p in PL]); u = E(t, s, s + .7); L = np.array([mix(lin((170, 196, 232)), lin((255, 255, 255)) * 1.3, u) if x else lin((170, 196, 232)) * (1 - .55 * u) for x in sn]); R = np.where(sn, 9 + 9 * u, 9 - 3 * u); pop = 1 + .8 * np.exp(-np.clip(t - a1, 0, 9) * 2)
        for r_, al in ((3.6, .05), (2.4, .10)): G.dots(v, P[sn], np.concatenate([L[sn], np.full((sn.sum(), 1), al * u)], 1), R[sn] * r_)
        G.dots(v, P, np.concatenate([L, e[:, None]], 1), R); im = end(bloom=.6, th=.8); scrim(im, top=330, bottom=200, a=.5); head(im, t, a, 1e9, "Who saw it coming?", "Four forecasts, 83 places"); rise(im, t, s, 1e9, 72, 860, "13", "d", 300, IVORY); rise(im, t, s + .15, 1e9, 88, 1210, "places had snow", "s", 54, by=12); credit(im, NOTE); return im
    i = next(i for i in range(4) if br(t) < B[i + 1] or i == 3); m = ("arome", "gfs", "ecmwf", "icon")[i]
    if m == "arome": return judge(t, m, B[0], B[1], C(0), 0)
    if m == "gfs": f = cue("race3", "odd", .5) - .3; return judge(t, m, B[1], B[2], C(1), 0, [("Birmingham", cue("race3", "ten|10", .25) - .3, "10 cm" if t < f + .2 else "1 cm", AMB, (0, 0)), ("Little Rissington", cue("race3", "cotswolds", .7) - .5, "16 cm", IVORY, (0, 0))], "fri2_gfs", f)
    if m == "ecmwf": return judge(t, m, B[2], B[3], C(2), 0, [("London", cue("race4", "london", .55) - .5, "3 cm", AMB, (0, -20))])
    return judge(t, m, B[3], B[4], C(3), 0, [("Little Rissington", cue("race5", "cotswolds", .8) - 1.0, "11 cm", IVORY, (0, 0))])
def us(t):
    a, z = S_("us"), Z_("us"); s, c, h = cue("us1", "swindon", .15) - .4, cue("us1", "scilly", .5) - .8, cue("us1", "few", .7) - .6; v = path([(a - 1, -3.0, 51.6, 560), (z + 1, -2.9, 51.5, 500)])(t); G.map(v, fields=[(Z["hours"], HB, KIND["hours"]["lut"], .72)], land=LAND, sea=SEA, on=1, dim=.72); coast(v, 1, .45); im = end(bloom=.3, th=.9); scrim(im, top=330, bottom=200, left=1700, a=.72); head(im, t, a, 1e9, "How did we do?", "Our film of 31 December, against what happened")
    for i, (x, big, l, c_) in enumerate(((s, "Swindon", "Snow all morning, just north of the town", SNOW), (c, "71 mph in Scilly", "It was 68", SNOW), (h, "A few centimetres on the hills", "It was 17", RED))): rise(im, t, x, 1e9, 76, 372 + i * 290, big, "d", 128, c_); rise(im, t, x + .7, 1e9, 84, 372 + 168 + i * 290, l, "s", 58, IVORY, by=12)
    credit(im, NOTE); return im
def sun(t):
    a, k, k3, z = S_("sun"), b0("sun2") - .3, b0("sun3") - .3, Z_("sun"); SA = cue("sun1", "early", .7) - .6
    if br(t) < k: return flow(t, path([(a - 1, -5, 56, 1900), (SA, -4.5, 55.5, 1600), (k + 1, -3.2, 54, 1050)]), [(a - .5, "2027-01-02T02"), (SA, "2027-01-02T21"), (k + .5, "2027-01-03T08")], "sun1", wind=1.0)
    if br(t) < k3: return duel(t, k, k + .3, cue("sun2", "germany's|germanys|germany", .62) - .4)
    p = cue("sun3", "likeliest", .28) - .5; q = cue("sun3", "manchester", .62) - .9
    if br(t) < p + 0: return duel(t, k, k + .3, cue("sun2", "germany's|germanys|germany", .62) - .4)
    if br(t) < q: im = still(t, p, q + .6, "pic_road", "Library picture: a road near Bakewell in the Peak District, an earlier winter", (1.02, 1.10), (.5, .55)); head(im, t, p, 1e9, "Sunday: the high ground", "The likeliest place for snow to settle"); return im
    L = {"Manchester": q + .3, "Birmingham": cue("sun3", "midlands", .78) - .3, "Norwich": cue("sun3", "anglia", .85) - .3, "London": cue("sun3", "london", .93) - .3}; r = max(L.values()) + .5; L.update({"Newcastle": r, "Brecon": r + .1, "Leeds": r + .2, "Plymouth": r + .3}); pc = lambda c: f"{T['snowsun'][c] / 51 * 100:.0f}%"; return bands(t, "snowsun", "chance", path([(q - 1, -2.9, 53.6, 900), (z + 1, -2.6, 53.3, 800)]), q, L, pc, title="Sunday's snow", sub="Chance of some snow, in 51 European forecasts", size=100, shift=dict(Manchester=(0, 26), Newcastle=(0, 0), Leeds=(0, -10)), note="Some snow: at least 1 mm of water falling as snow on Sunday. It may not settle. " + MADE)
def week(t):
    a, k, z = S_("week"), b0("week2") - .3, Z_("week")
    if br(t) < k: L = {n: cue("week1", n.lower(), q) - .3 for n, q in (("Manchester", .4), ("Glasgow", .55), ("Birmingham", .7), ("London", .78))}; r = max(L.values()) + .7; L.update({c: r + .12 * i for i, c in enumerate(("Inverness", "Edinburgh", "Newcastle", "Belfast", "Norwich", "Cardiff", "Plymouth"))}); return bands(t, "monmin", "temp", path([(a - 1, -7.4, 55.3, 1440), (k + 1, -7.0, 54.9, 1310)]), a, L, title="Sunday night's frost", sub="Middle of the 51, coldest by 9 am on Monday", size=92)
    K = [(k - .5, "2027-01-04T10"), (cue("week2", "nine|9", .4), "2027-01-05T12"), (z + .5, "2027-01-06T12")]; im = flow(t, path([(k - 1, -9, 56, 2500), (z + 1, -6, 54.5, 1900)]), K, "week2", [("L", (-40, 54, 0, 70), "2027-01-05T12", k + .5, 1e9)], wind=1.15); s = cue("week2", "london", .15) - .3; n = cue("week2", "nine|9", .4) - .3; f = fade(t, s, cue("week2", "wednesday", .65)); text(im, 84, 900, "London", "s", 60, SAND, f, shadow=4); text(im, 76, 950, "2°" if t < n else "2° to 9°", "d", 230, WARM, f, shadow=4); return im
def end_(t):
    a = S_("end"); k = b0("end2") - .1; q, p, r, f = cue("end1", "germany", .05) - .3, cue("end1", "snow", .2) - .3, cue("end1", "frost", .4) - .4, cue("end1", "rain", .5) - .4; l, l2 = cue("end2", "manchester", .1) - .3, cue("end2", "lunchtime", .55) - .9
    im = flow(t, path([(a - 1, -5, 54, 1500), (k, -4, 54, 1500), (DUR + 1, -3, 54.4, 2300)]), [(a - .5, "2027-01-02T18"), (k, "2027-01-03T12"), (IDENT, "2027-01-04T10"), (DUR + .5, "2027-01-04T22")], "end1", title="Your next five days", until=k, clock=False)
    if t < k + 1: [rise(im, t, s, k, 72, 720 + i * 124, x, "d", 86, c) for i, (s, x, c) in enumerate(((q, "Friday: Germany wins", IVORY), (p, "Sunday: snow for the hills", SNOW), (r, "Sunday night: a hard frost", (206, 214, 255)), (f, "Tuesday: rain, and nine degrees", WARM)))]
    rise(im, t, l, IDENT + .1, 72, 58, "Manchester: three centimetres, or none", "d", 112); rise(im, t, l2, IDENT + .1, 72, 196, "Sunday lunchtime: we'll know", "d", 112, SAND); return ident(t, im)
_c = lambda *a: cue(*a)
CUT = [(0, hook, 0), (b0("hook2") - .25, hook, .4), (_c("hook2", "disagree", .7) - .5, hook, .4), (S_("fell"), fell, .5), (b0("fell2") - .3, fell, .5), (b0("fell3") - .3, fell, .5), (_c("fell3", "falling", .4) - .5, fell, .6), (S_("hit"), hit, .5), (_c("hit1", "stuck", .2) + 1.4, hit, .5), (b0("hit2") - .3, hit, .5), (S_("race"), race, .5)] + [(b0(f"race{i}") - .3, race, .5) for i in range(2, 6)] + [(S_("us"), us, .5), (S_("sun"), sun, .5), (b0("sun2") - .3, sun, .5), (_c("sun3", "likeliest", .28) - .5, sun, .5), (_c("sun3", "manchester", .62) - .9, sun, .5), (S_("week"), week, .5), (b0("week2") - .3, week, .5), (S_("end"), end_, .5)]
assert all(x[0] < y[0] for x, y in zip(CUT, CUT[1:])), [round(c[0], 1) for c in CUT]
if __name__ == "__main__": run(CUT)
