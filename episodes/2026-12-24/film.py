"""Christmas Eve 2026. python episodes/2026-12-24/film.py --stills OUT t t t | --part i n OUT | --sheet OUT
Every scene is a function of time only, so any runner can draw any frame."""
import json, os, subprocess, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from utj.engine import *
HERE = os.path.dirname(os.path.abspath(__file__))

T = json.load(open(f"{HERE}/timing.json")); PT = json.load(open(f"{HERE}/points.json")); Z = np.load(f"{HERE}/data.npz"); D = {}
BEAT = {b["id"]: b for b in T["beats"]}; SC = {s["scene"]: s for s in T["scenes"]}; DUR = T["duration"]; N = int(round(DUR * FPS)); EXT = tuple(Z["ext"]); STEP = Z["steps"].astype(float)
JEXT = (-180, 179.5, 0, 90)
def get(k):
    if k not in D: D[k] = Z[k].astype(np.float32) / float(Z[k + "_s"])
    return D[k]
def at(k, h):
    a = get(k); i = int(np.clip(np.searchsorted(STEP, h, "right") - 1, 0, len(a) - 2)); q = (h - STEP[i]) / (STEP[i + 1] - STEP[i]); return a[i] * (1 - q) + a[i + 1] * q
def b0(i): return BEAT[i]["start"]
def b1(i): return BEAT[i]["end"]
def cue(i, word, k=0):
    """When a word is spoken."""
    q = [w[0] for w in BEAT[i]["words"] if "".join(c for c in w[2].lower() if c.isalnum() or c == ".").strip(".") == word]
    if not q: raise KeyError(f"{i}: {word}: {[w[2] for w in BEAT[i]['words']]}")
    return q[k]
def clock(h):
    d = 24 + int(h // 24); return f"{ {24: 'Thu', 25: 'Fri', 26: 'Sat', 27: 'Sun'}.get(d, '')} {d} Dec, {int(h % 24) // 3 * 3:02d}:00 GMT"
_V, _F = {}, {}
def view(k, *a, **q):
    if k not in _V: _V[k] = View(*a, **q)
    return _V[k]
def flow(k, *a, **q):
    if k not in _F: _F[k] = Flow(*a, **q)
    return _F[k]

JET = [(80, (56, 96, 150), 0), (105, (70, 150, 178), .34), (130, (104, 208, 204), .6), (155, (214, 224, 176), .78), (175, (250, 205, 140), .88), (200, (248, 158, 104), .94), (225, (244, 118, 96), .97)]
TW = [(-6, (54, 84, 160), .62), (0, (66, 122, 184), .56), (4, (84, 166, 190), .46), (7, (120, 190, 180), .34), (9, (226, 206, 150), .5), (11, (250, 186, 116), .72), (13, (247, 146, 96), .82), (15, (238, 112, 92), .86)]
TMIN = [(-4, (62, 92, 176), .85), (2, (84, 150, 200), .82), (6, (120, 196, 190), .8), (9, (238, 214, 150), .84), (11, (250, 178, 108), .9), (12.4, (240, 118, 92), .95), (14, (226, 82, 92), .97)]
RAIN = [(1, (60, 100, 150), 0), (5, (66, 130, 180), .5), (15, (84, 178, 200), .72), (30, (150, 214, 190), .84), (50, (250, 206, 130), .92), (70, (246, 142, 98), .95)]
GUST = [(20, (60, 90, 140), .0), (30, (74, 140, 180), .5), (40, (130, 206, 196), .7), (50, (250, 200, 130), .85), (60, (244, 128, 98), .93)]
SNOW = [(2, (120, 150, 210), 0), (10, (140, 172, 226), .45), (30, (176, 204, 244), .7), (60, (226, 238, 255), .88), (100, (255, 255, 255), .97)]
SRC = "Data: ECMWF forecast, run of 00:00 GMT Thu 24 Dec 2026"

def frame_text(im, t, src=SRC, when=None, a=1.0):
    text(im, (64, 1010), "Under the Jet", "serif", 32, IVORY, .9 * a); text(im, (246, 1018), src, "sans", 21, MUTED, .95 * a)
    if when: text(im, (W - 64, 54), when, "semi", 28, IVORY, a, "r")
def title(im, t, s, kicker, head, hold=None):
    a = fade(t, s + .5, hold or 1e9, .9); text(im, (64, 52), kicker, "semi", 25, APRICOT, a); text(im, (62, 84), head, "serif", 72, IVORY, a, spacing=1.0)
def jetlayer(im, v, h, f, fl, ext=None, amount=1.0, u="u300", w="v300"):
    ext = ext or EXT; U, V_ = at(u, h), at(w, h); sp = np.hypot(U, V_) * 2.23694; z = v.sample(sp, ext); c, a = JETR(z); m = amount * (v.disc if v.disc is not None else 1)
    screen(im, c, cv2.GaussianBlur(np.clip((z - 120) / 80, 0, 1), (0, 0), 26) * .3 * m); wash(im, c, a * m * .92)
    buf = fl.step(f, lambda k: fl.field(U, V_, ext)); im += ((255 - im) * (buf * m * np.clip((z - 40) / 90, .1, .85))[..., None]) * np.array((1, .96, .88), np.float32); return z
JETR, TWR, TMR, RR, GR, SR = (ramp(x) for x in (JET, TW, TMIN, RAIN, GUST, SNOW))
def isobars(im, v, h, alpha=.5, step=4):
    z = v.sample(cv2.GaussianBlur(at("msl", h), (0, 0), 1.0), EXT, down=2); wash(im, np.array((232, 236, 250), np.float32), isolines(z, step, 1.7, 1.5) * alpha); return z
def extreme(h, lo, box):
    a = at("msl", h); w, e, s, n = box; y0, y1, x0, x1 = int((EXT[3] - n) * 4), int((EXT[3] - s) * 4), int((w - EXT[0]) * 4), int((e - EXT[0]) * 4); q = a[y0:y1, x0:x1]; k = q.argmin() if lo else q.argmax(); i, j = np.unravel_index(k, q.shape); return w + j / 4, n - i / 4, float(q[i, j])
def pin(im, v, lon, lat, name, val, a, colour=IVORY, dx=16, dy=-20, size=40, anchor="l"):
    x, y, _ = v.fwd(lon, lat); dot(im, (x, y), 6, colour, a, glow=0); text(im, (x + dx, y + dy - size * .45), val, "serif", size + 8, colour, a, anchor); text(im, (x + dx, y + dy + size * .98), name, "semi", 25, IVORY, a, anchor)

# ── scenes ──────────────────────────────────────────────────────────────────────────────────────────
def globe(im, t, f):
    s = SC["globe"]; v = view("globe", -12, 38, 7.5, "ortho", cy=.82, demname="world", coast="ne_50m_land"); im[:] = v.base; h = 14 + (t - s["start"]) * .35
    jetlayer(im, v, h, f, flow("globe", v, 2600, 1, .075), JEXT, 1.0, "ju", "jv")
    q = 1 - fade(t, b0("hook2") - .2, d=.8); text(im, (W / 2, 326), "The warmest Christmas night", "serif", 128, IVORY, q, "m", shadow=.8); text(im, (W / 2, 462), "ever measured in Britain?", "italic", 104, GOLD, q, "m", shadow=.8)
    e = 1 - fade(t, b0("hook3") - .3, d=.7)
    for lon, lat, n, val, c, w, dx, an in ((-3.0, 53.2, "North Wales", "12°", APRICOT, "wales", -16, "r"), (-9.1, 38.7, "Lisbon", "9°", TEAL, "lisbon", -16, "r"), (-3.7, 40.4, "Madrid", "1°", BLUE, "madrid", 16, "l"), (23.7, 38.0, "Athens", "7°", TEAL, "athens", 16, "l")): pin(im, v, lon, lat, n, val, fade(t, cue("hook2", w) - .1, d=.5) * e, c, dx, size=54, anchor=an)
    pin(im, v, 13.5, 47.4, "Austrian Alps", "90 cm of snow", fade(t, cue("hook2", "austrian") - .1, d=.5) * e, IVORY, size=46)
    text(im, (64, 60), "Lowest temperature tonight", "semi", 27, MUTED, fade(t, b0("hook2"), d=.6) * e)
    a = fade(t, b0("hook3"), d=.7); text(im, (W / 2, 350), "One jet stream.", "serif", 104, IVORY, a, "m", shadow=.8); text(im, (W / 2, 462), "Two completely different Christmases.", "italic", 78, GOLD, fade(t, cue("hook3", "two") - .1, d=.6), "m", shadow=.8)
    frame_text(im, t, when="Made Thursday 24 December 2026")

def jet(im, t, f):
    s = SC["jet"]; v = view("jet", -20, 53, 3.9); im[:] = v.base; h = 12 + ease((t - s["start"]) / 49) * 18; jetlayer(im, v, h, f, flow("jet", v, 3200, 2, .1))
    title(im, t, s["start"], "The jet stream, about 9 km up", "A river of wind")
    U = np.hypot(at("u300", h), at("v300", h)) * 2.23694; q = U[80:160, 180:345]; i, j = np.unravel_index(q.argmax(), q.shape); x, y, _ = v.fwd(EXT[0] + (180 + j) / 4, EXT[3] - (80 + i) / 4)
    a = fade(t, cue("jet1", "touching") - .2, b0("jet2") - .2); note(im, (x, y), (x + 150, y - 110), f"{int(round(q.max() / 5) * 5)} mph", a, IVORY, 46, "strongest wind on this map")
    a = fade(t, cue("jet2", "cold"), b0("jet3") + 11.5); x, y, _ = v.fwd(-38, 64.5); text(im, (x, y), "Cold air", "italic", 74, (170, 206, 250), a, "m")
    a = fade(t, cue("jet2", "warm"), b0("jet3") + 11.5); x, y, _ = v.fwd(-21, 41.5); text(im, (x, y), "Warm air", "italic", 74, APRICOT, a, "m")
    a = fade(t, cue("jet3", "england"), d=.8); x, y, _ = v.fwd(-1.6, 52.6); note(im, (x, y), (x + 110, y + 120), "England and Wales", a, GOLD, 32, "on the warm side until Boxing Day")
    key(im, JET, 1420, 1000, 420, [(100, "100"), (150, "150"), (200, "200")], "Wind speed, mph (300 hPa)", fade(t, s["start"] + 1.5)); frame_text(im, t, when=clock(h))

def arc(cx, cy, r, a, b, k=50): q = np.radians(np.linspace(a, b, k)); return np.stack([cx + r * np.cos(q), cy + r * np.sin(q)], 1)
def arrow(im, pts, colour, w, a, upto=1.0, glow=0):
    pts = np.asarray(pts, float); n = max(2, int(len(pts) * min(upto, 1))); p = pts[:n]; line(im, p, colour, w, a, glow); d = p[-1] - p[max(0, n - 4)]; d /= np.hypot(*d) + 1e-6; q = np.array([-d[1], d[0]]); L = 10 + w * 3
    shape(im, lambda m: cv2.fillPoly(m, [P([p[-1] + d * L, p[-1] + q * L * .55, p[-1] - q * L * .55])], 255, cv2.LINE_AA, 4), colour, a * (upto > .05))
def pressure(im, t, f):
    s = SC["pressure"]; v = view("press", -22, 53, 3.9); im[:] = v.base; h = 15 + ease((t - b0("press2")) / 18) * 6; U, V_ = at("u850", h), at("v850", h); fl = flow("press", v, 3400, 3, .17)
    z = v.sample(at("msl", h), EXT); lo = np.clip((1008 - z) / 50, 0, 1); hi = np.clip((z - 1016) / 28, 0, 1); wash(im, np.array((66, 128, 196), np.float32), lo * .46); wash(im, np.array((232, 152, 104), np.float32), hi * .34)
    wash(im, np.array((255, 248, 236), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .5); isobars(im, v, h, .62); title(im, t, s["start"], "Pressure at sea level", "The gears that move our air")
    for low, box, word, c, nm in ((True, (-45, 0, 52, 72), "low", (176, 212, 255), "Low"), (False, (-12, 4, 38, 47), "high", APRICOT, "High")):
        lon, lat, p = extreme(h, low, box); x, y, _ = v.fwd(lon, lat); a = fade(t, cue("press1", word) - .2)
        text(im, (x, y - 52), nm, "serif", 74, c, a, "m"); text(im, (x, y + 28), f"{p:.0f} hPa", "semi", 27, IVORY, a, "m")
        g = fade(t, cue("press2", "clockwise", 0 if low else 1) - .3, d=1.6); k = g * (1 - .45 * fade(t, cue("press2", "pulling")))
        if g > 0: arrow(im, arc(x, y + 6, 125, 200, -70) if low else arc(x, y + 6, 150, 160, 430), c, 5, k * .95, g, 6)
    a = fade(t, cue("press2", "pulling") - .2, d=1.6); lon = np.linspace(-30, -5.5, 40); lat = 38 + 14.5 * ((lon + 30) / 24.5) ** 1.15; x, y, _ = v.fwd(lon, lat); arrow(im, np.stack([x, y], 1), GOLD, 10, a * .95, a, 14); x, y, _ = v.fwd(-19, 46.5); text(im, (x - 20, y - 30), "The conveyor", "italic", 54, GOLD, a, "r")
    frame_text(im, t, when=clock(h))

def path(im, v, p, upto, colour, a, w=4, halo=8):
    p = np.asarray(p)[::-1]; m = p[:, 0] <= upto; q = p[m]
    if len(q) < 2: return None
    x, y, _ = v.fwd(q[:, 1], q[:, 2]); pts = np.stack([x, y], 1)
    if m.sum() < len(p): n = p[m.sum()]; k = (upto - q[-1, 0]) / (n[0] - q[-1, 0]); xn, yn, _ = v.fwd(n[1], n[2]); pts = np.vstack([pts, pts[-1] + (np.array([xn, yn]) - pts[-1]) * k])
    line(im, pts, colour, w, a, halo); dot(im, pts[-1], 11, IVORY, a, glow=9); return pts
DAY = {-5: "Sat 19 Dec", -4: "Sun 20 Dec", -3: "Mon 21 Dec", -2: "Tue 22 Dec", -1: "Wed 23 Dec", 0: "Thu 24 Dec", 1: "Christmas Day"}
def traj(im, t, f):
    s = SC["traj"]; v = view("traj", -19, 45, 3.1); im[:] = v.base; TR = PT["traj"]; title(im, t, s["start"], "Following the air backwards, hour by hour", "Where our air came from")
    t0, tw, tc, te = cue("traj1", "run") - .2, cue("traj2", "azores"), cue("traj2", "then"), cue("traj2", "two", 0) if False else b1("traj2") - 1.0
    h = float(np.interp(t, [t0, tw - 2, tw, tc, te], [-114, -60, -18, -16, 30])); fl = flow("traj", v, 1800, 4, .13); U, V_ = at("u850", max(0, h)), at("v850", max(0, h)); wash(im, np.array((190, 206, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .26)
    q = fade(t, t0); x, y, _ = v.fwd(-3.2, 55.95); note(im, (x, y), (x + 120, y + 30), "Edinburgh", fade(t, cue("traj1", "edinburgh") - .2), IVORY, 34, "06:00, Christmas morning")
    r = fade(t, b0("traj3") - .2, d=.6)
    for i, (n, c, w) in enumerate((("London", TEAL, "london's"), ("Belfast", ROSE, "belfast's"))):
        q0 = b0("traj3") + i * .9 - .3; k = ease((t - q0) / 4)
        if k > 0: path(im, v, TR[n], -114 + 144 * k, c, .9, 3, 6)
        x, y, _ = v.fwd(TR[n][0][1], TR[n][0][2]); dx = 1 if n == "London" else -1; note(im, (x, y), (x + dx * 110, y + (60 if dx > 0 else -30)), n, fade(t, q0 + 3), c, 32)
    pts = path(im, v, TR["Edinburgh"], h, GOLD, q, 5, 10) if q > 0 else None
    if pts is not None: text(im, (pts[-1][0] - 24, pts[-1][1] - 58), DAY[int(np.floor(h / 24))], "semi", 30, IVORY, q * (1 - r), "r")
    x, y, _ = v.fwd(-25.6, 37.8); a = fade(t, tw - .3); note(im, (x, y), (x - 130, y + 70), "The Azores", a, IVORY, 36, "sea surface near 18°C" if False else None)
    a = fade(t, cue("traj2", "thousand") - .3, b0("traj3") - .1); x, y, _ = v.fwd(-15, 47.5); text(im, (x + 90, y + 10), "about 2,000 km in 48 hours", "italic", 44, GOLD, a)
    frame_text(im, t, "Air parcels traced through ECMWF winds, arriving 06:00 GMT 25 Dec at about 750 m"); 

def wbpt(im, t, f):
    s = SC["wbpt"]; v = view("wb", -10, 53, 3.0); im[:] = v.base; h = 12 + ease((t - s["start"] - 2) / 36) * 22; z = v.sample(at("tw", h), EXT); c, a = TWR(z); wash(im, c, a * .9 * fade(t, s["start"] + .6, d=1.5)); im += v.coast[..., None] * 60; isobars(im, v, h, .26)
    fl = flow("wb", v, 2200, 5, .15); U, V_ = at("u850", h), at("v850", h); wash(im, np.array((255, 250, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .3); title(im, t, s["start"], "Wet-bulb potential temperature, 850 hPa", "A fingerprint for air")
    def edge(lat, lon0, lon1, rising):          # cold front: first crossing into the warm air from the west; warm front: last crossing out of it
        r = cv2.GaussianBlur(at("tw", h), (0, 0), 2)[int((EXT[3] - lat) * 4)]; j0, j1 = int((lon0 - EXT[0]) * 4), int((lon1 - EXT[0]) * 4); q = r[j0:j1] > 8.5; d = np.diff(q.astype(int)); k = np.where(d == (1 if rising else -1))[0]
        return EXT[0] + (j0 + (k[0] if rising else k[-1]) + .5) / 4 if len(k) else (lon0 + lon1) / 2
    a = fade(t, cue("mass2", "subtropical") - .3); x, y, _ = v.fwd(-20, 46.5); text(im, (x, y), "Subtropical air", "italic", 60, IVORY, a * (1 - fade(t, cue("mass2", "sector") - .5)), "m")
    for w, k, la, l0, l1, to, nm in (("warm", 0, 56, -8, 24, (150, -90), "Warm front"), ("cold", 0, 56, -40, -3, (-150, -80), "Cold front")):
        lo = edge(la, l0, l1, w == "cold"); x, y, _ = v.fwd(lo, la); note(im, (x, y), (x + to[0], y + to[1]), nm, fade(t, cue("mass2", w, k) - .2), (255, 190, 170) if w == "warm" else (176, 212, 255), 38, "warmer air arriving" if w == "warm" else "colder air behind")
    x, y, _ = v.fwd(-4, 51.6); text(im, (x, y - 44), "The warm sector", "serif", 84, IVORY, fade(t, cue("mass2", "sector") - .3), "m", shadow=.8)
    key(im, TW, 1420, 1000, 420, [(-4, "−4°"), (0, "0°"), (4, "4°"), (8, "8°"), (12, "12°")], "Polar air to subtropical air", fade(t, s["start"] + 1.5)); frame_text(im, t, when=clock(h))

CITY = [("Hawarden", -3.0, 53.25, 1, "l"), ("London", -.1, 51.5, 1, "l"), ("Exeter", -3.4, 50.75, 1, "l"), ("Belfast", -5.93, 54.6, -1, "r"), ("Edinburgh", -3.2, 55.95, 1, "l"), ("Cardiff", -3.2, 51.5, -1, "r"), ("Newcastle", -1.6, 55.0, 1, "l")]
def val(k, lon, lat): return float(get(k)[int(round((EXT[3] - lat) * 4)), int(round((lon - EXT[0]) * 4))])
def ukmap(cx=.36): return view(f"uk{cx}", -3.6, 54.9, 1.12, cx=cx, demname="uk")
def isles(v):
    """Britain and Ireland only, so no value is implied for the near Continent."""
    if "isles" not in v._maps:
        m = np.zeros((H, W), np.uint8); q = [r for r in rings("ne_10m_land") if r[:, 0].min() > -11 and r[:, 0].max() < 2 and r[:, 1].min() > 49.8 and r[:, 1].max() < 61.2]; cv2.fillPoly(m, [P(np.stack(v.fwd(r[:, 0], r[:, 1])[:2], 1)) for r in q], 255, cv2.LINE_AA, 4); v._maps["isles"] = m.astype(np.float32) / 255
    return v._maps["isles"]
CALM = (1 - .45 * ease((np.arange(W, dtype=np.float32) - 960) / 260))[None, :, None].astype(np.float32)      # quiet the map behind the words on the right
def panel(im, x, y, w, h, a): shape(im, lambda m: cv2.rectangle(m, (x, y), (x + w, y + h), 255, -1), (16, 24, 52), a * .72); shape(im, lambda m: cv2.rectangle(m, (x, y), (x + w, y + h), 255, 1), (90, 110, 160), a * .6)
def night(im, t, f):
    s = SC["night"]; v = ukmap(.34); im[:] = v.base; z = v.sample(get("tmin"), EXT); c, a = TMR(z); g = fade(t, s["start"] + .5, d=1.6); wash(im, c, a * g * (.1 + .86 * isles(v))); im += (v.coast * (cv2.GaussianBlur(isles(v), (0, 0), 3) > .02))[..., None] * 70 * g; im *= CALM; k3 = fade(t, b0("night3") - .4, d=.8)
    fl = flow("nt", v, 1500, 6, .16); U, V_ = at("u10", 27), at("v10", 27); wash(im, np.array((255, 250, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .34)
    for i, (n, lo, la, d, an) in enumerate(CITY): q = val("tmin", lo, la); x, y, _ = v.fwd(lo, la); aa = fade(t, s["start"] + 2.2 + i * .25, d=.5); dot(im, (x, y), 5, IVORY, aa); text(im, (x + 14 * d, y - 42), f"{q:.0f}°", "serif", 46, IVORY, aa, an, shadow=.9); text(im, (x + 14 * d, y + 12), n, "semi", 23, IVORY, aa, an, shadow=.9)
    title(im, t, s["start"], "Lowest temperature, 21:00 tonight to 09:00", "Christmas night"); X = 1130
    a = fade(t, cue("night1", "twelve" if any(w[2].lower() == "twelve" for w in BEAT["night1"]["words"]) else "12") - .3, b0("night2") - .1)
    text(im, (X, 250), "12.4°C", "serif", 190, APRICOT, a); text(im, (X + 6, 462), "UK record for the highest\nChristmas Day minimum", "semi", 38, IVORY, a); text(im, (X + 6, 566), "Set in 2023", "sans", 31, MUTED, a)
    a = fade(t, cue("night1", "normal") - .2, b0("night2") - .1); line(im, [(X + 6, 650), (X + 560, 650)], MUTED, 1, a * .6); text(im, (X, 676), "7°C", "serif", 96, TEAL, a); text(im, (X + 170, 700), "A normal late December\nafternoon in London", "sans", 31, IVORY, a)
    e = 1 - k3
    for i, (w, p, hd, sb, c) in enumerate(((cue("night2", "70") if any("70" in q[2] for q in BEAT["night2"]["words"]) else b0("night2") + 4, .7, "Warmest Christmas night", "Record: 12.4°C, 2023", APRICOT), (cue("night2", "daytime"), .3, "Warmest Christmas Day", "Record: 15.6°C, Killerton, Devon, 1920", TEAL))):
        a = fade(t, w - (3 if i == 0 else .2)) * e; y = 300 + i * 230; text(im, (X, y), hd, "serif", 52, IVORY, a); text(im, (X, y + 60), sb, "sans", 28, MUTED, a); shape(im, lambda m: cv2.rectangle(m, (X, y + 112), (X + 560, y + 126), 255, -1), (60, 74, 116), a); L = int(560 * p * ease((t - w + .3) / 1.4)); shape(im, lambda m: cv2.rectangle(m, (X, y + 112), (X + max(L, 1), y + 126), 255, -1), c, a, 5); text(im, (X + 580, y + 84), f"{int(p * 100)}%", "serif", 60, c, a)
    text(im, (X, 740), "Chance of a new record: Met Office, 22 December 2026", "sans", 25, MUTED, fade(t, b0("night2") + .6) * e)
    if k3 > 0:
        for j, (hd, x0, a) in enumerate((("A normal winter night", 1010, k3), ("Tonight", 1430, fade(t, cue("night3", "tonight") - .3)))):
            y0, w, hh = 210, 390, 600; panel(im, x0, y0, w, hh, a); text(im, (x0 + 26, y0 + 22), hd, "serif", 42, IVORY, a); gy = y0 + hh - 110; ph = (t * .35) % 1
            shape(im, lambda m: cv2.rectangle(m, (x0 + 1, gy), (x0 + w - 1, y0 + hh - 1), 255, -1), (46, 58, 94), a)
            if j == 0:
                for q in range(26): r = np.random.default_rng(q); dot(im, (x0 + r.uniform(20, w - 20), y0 + r.uniform(90, 260)), r.uniform(1, 2.4), IVORY, a * .7)
                for q in range(5):
                    for u in (0, .5): p = (ph + u + q * .13) % 1; y = gy - 14 - p * 330; arrow(im, [(x0 + 50 + q * 72, y + 46), (x0 + 50 + q * 72, y + 20), (x0 + 50 + q * 72, y + 10), (x0 + 50 + q * 72, y)], ROSE, 3, a * .85 * np.sin(np.pi * p))
                k = fade(t, cue("night3", "pools") - .2, d=2) * a
                for q in range(4): shape(im, lambda m: cv2.rectangle(m, (x0 + 1, gy - 14 * (q + 1)), (x0 + w - 1, gy - 14 * q), 255, -1), BLUE, k * (.62 - q * .14))
                text(im, (x0 + 26, gy + 18), "Heat escapes to a clear sky.\nCold air settles.", "sans", 27, IVORY, a)
            else:
                k = fade(t, cue("night3", "blanket") - .3, d=1.2) * a
                def cl(m): [cv2.ellipse(m, tuple(P([(x0 + 30 + q * 42, y0 + 170 + 10 * np.sin(q * 1.7))])[0]), (int(52 * 16), int((30 + 9 * np.sin(q * 2.3)) * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, 4) for q in range(9)]; m[:, :x0 + 1] = 0; m[:, x0 + w:] = 0
                shape(im, cl, (150, 162, 200), k * .85)
                for q in range(4):
                    p = (ph + q * .25) % 1; x = x0 + 60 + q * 88; tri = 1 - abs(p * 2 - 1); y = gy - 20 - tri * 250; d = -1 if p < .5 else 1; arrow(im, [(x, y - 40 * d), (x, y - 20 * d), (x, y - 8 * d), (x, y)], APRICOT, 3, k * .9 * min(1, 6 * min(p, 1 - p) + .1))
                k = fade(t, cue("night3", "wind") - .3, d=1.2) * a
                for q in range(4): xx = np.linspace(x0 + 22, x0 + w - 36, 60); pp = (t * .5 + q * .27) % 1; yy = gy - 50 - q * 34 + 11 * np.sin(xx / 34 + q - t * 2.4); n0 = int(pp * 44); arrow(im, np.stack([xx, yy], 1)[n0:n0 + 16], TEAL, 3, k * np.sin(np.pi * pp))
                text(im, (x0 + 26, gy + 18), "Cloud sends heat back.\nWind stirs the air.", "sans", 27, IVORY, a)
        text(im, (1010, 840), "It takes both, all night long.", "italic", 52, GOLD, fade(t, b0("night4") - .2))
    key(im, TMIN, 64, 940, 380, [(0, "0°"), (4, "4°"), (8, "8°"), (12, "12°")], "", fade(t, s["start"] + 1.5)); frame_text(im, t)

def history(im, t, f):
    s = SC["history"]; yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((13, 20, 46), np.float32) * (1 - yy) + np.array((24, 32, 64), np.float32) * yy; title(im, t, s["start"], "Average temperature each Christmas Day, London", "Every Christmas since 1940")
    R = [(int(r[0][:4]), r[3]) for r in PT["hist"]["xmas"]]; X = lambda y: 150 + (y - 1940) / 86 * 1590; Y = lambda q: 880 - (q + 6) / 20 * 660
    for q in (-5, 0, 5, 10): a = fade(t, s["start"] + .6); line(im, [(150, Y(q)), (1760, Y(q))], (120, 136, 180), 1, .35 * a); text(im, (132, Y(q) - 16), f"{q}°".replace("-", "−"), "sans", 25, MUTED, a, "r")
    for y in range(1940, 2030, 20): text(im, (X(y), 900), str(y), "sans", 25, MUTED, fade(t, s["start"] + .6), "m")
    c = ramp([(-5, (92, 134, 224), 1), (1, (112, 170, 226), 1), (5, (160, 206, 200), 1), (8, (250, 212, 146), 1), (12, (246, 146, 100), 1)]); q0 = b0("hist1") + .2
    for y, q in R: a = fade(t, q0 + (y - 1940) / 86 * 7, d=.5); col = c(np.array([q]))[0][0]; line(im, [(X(y), Y(5)), (X(y), Y(q))], col, 2, a * .45); dot(im, (X(y), Y(q)), 7, col, a)
    med = float(np.mean(np.median([np.array(m[8:16], float) for m in PT["ens"]["t"]], 0))); a = fade(t, cue("hist1", "top") - .3); dot(im, (X(2026), Y(med)), 12, GOLD, a, glow=14); note(im, (X(2026), Y(med)), (X(2026) - 110, Y(med) - 20), f"2026 forecast: {med:.1f}°", a, GOLD, 38, f"middle of 51 forecasts. 2023 was {dict(R)[2023]:.1f}°")
    y = np.array([r[0] for r in R]); z = np.array([r[1] for r in R]); k = fade(t, cue("hist2", "range") - .3, d=1)
    for lo, hi in ((1941, 1970), (1996, 2025)):
        m = z[(y >= lo) & (y <= hi)].mean(); line(im, [(X(lo), Y(m)), (X(hi), Y(m))], IVORY, 5, k, 8); text(im, (X(1955 if lo < 1950 else 2019), Y(-2.4)), f"{lo} to {hi}\naverage: {m:.1f}°", "semi", 30, IVORY, k, "m", shadow=.95)
    frame_text(im, t, "Past years: ERA5 reanalysis, Copernicus. Forecast: ECMWF ensemble. Both via Open-Meteo")

def section():
    if "sec" not in D:
        Q, n, ox, oy = dem("uk"); a, b = np.array((-5.0, 52.83)), np.array((-2.55, 53.32)); k = np.linspace(0, 1, 900); lo, la = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k; hs = []
        for d in np.linspace(-.04, .04, 9): mx = ((lo + 180) / 360 * n - ox).astype(np.float32); my = ((1 - np.arcsinh(np.tan(np.radians(la + d))) / np.pi) / 2 * n - oy).astype(np.float32); hs.append(cv2.remap(Q, mx[None], my[None], cv2.INTER_LINEAR)[0])
        h = np.max(hs, 0); h = np.maximum(cv2.GaussianBlur(h[None], (0, 0), 3)[0], 0); D["sec"] = h
    return D["sec"]
def foehn(im, t, f):
    s = SC["foehn"]; k = fade(t, b0("foehn2") - .6, d=1.2)
    if k < 1:
        v = view("nw", -3.55, 53.05, .165, demname="uk"); im[:] = v.base; fl = flow("nw", v, 1500, 8, .17); U, V_ = at("u850", 36), at("v850", 36); wash(im, np.array((255, 236, 210), np.float32), fl.step(f, lambda q: fl.field(U, V_, EXT)) * .4)
        title(im, t, s["start"], "Christmas Day, north Wales", "The warm side of the mountain"); x, y, _ = v.fwd(-3.02, 53.18); note(im, (x, y), (x + 110, y - 90), "Hawarden", fade(t, cue("foehn1", "wales") - 2.4), GOLD, 42, "15.2°C on Christmas Day 2015"); x, y, _ = v.fwd(-4.076, 53.068); note(im, (x, y), (x - 110, y - 120), "Snowdon", fade(t, cue("foehn1", "wales") - .5), IVORY, 34, "1,085 m")
        x, y, _ = v.fwd(-4.75, 53.0); text(im, (x, y + 110), "Irish Sea", "italic", 40, (150, 176, 226), fade(t, s["start"] + 1), "m"); frame_text(im, t, when="Fri 25 Dec, 12:00 GMT")
    if k <= 0: return
    B = im.copy(); h = section(); yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((15, 23, 54), np.float32) * (1 - yy) + np.array((52, 60, 100), np.float32) * yy; X = np.linspace(0, W, len(h)); G = 850; sc = .36; Yg = G - h * sc
    a2, a3 = fade(t, cue("foehn2", "climb") - .3), fade(t, b0("foehn3") + 1)
    top = int(np.argmax(h)); xt = X[top]; prof = cv2.GaussianBlur(np.maximum.accumulate(h[:top + 1])[None], (0, 0), 40)[0]; lee = cv2.GaussianBlur(np.maximum.accumulate(h[top:][::-1])[::-1][None].copy(), (0, 0), 40)[0]; env = cv2.GaussianBlur(np.concatenate([prof, lee[1:]])[None], (0, 0), 45)[0]
    cld = fade(t, cue("foehn2", "cloud") - .8, d=2)
    def cl(m):
        for q in range(26): r = np.random.default_rng(q + 50); x = xt - 560 + q * 23 + 6 * np.sin(t * .4 + q); base = G - np.interp(x, X, env) * sc; cv2.ellipse(m, tuple(P([(x, base - 96 - r.uniform(0, 78))])[0]), (int(r.uniform(44, 84) * 16), int(r.uniform(24, 42) * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, 4)
        m[:] = cv2.GaussianBlur(m, (0, 0), 9)
    shape(im, cl, (178, 188, 218), cld * .8)
    for q in range(150):                                   # rain on the windward side
        r = np.random.default_rng(q + 300); x = xt - 500 + r.uniform(0, 500); b = G - np.interp(x, X, env) * sc - 80; g = G - np.interp(x, X, h) * sc; p = (t * 1.5 + r.uniform()) % 1; y = b + (g - b) * p
        if q % 3 == 0 or cld > .3: line(im, [(x + 5, y - 16), (x, y)], (150, 196, 240), 2, cld * .55 * (1 if q % 2 else .6))
    pl = np.vstack([np.stack([X, Yg], 1), [[W, H], [0, H]]]); shape(im, lambda m: cv2.fillPoly(m, [P(pl)], 255, cv2.LINE_AA, 4), (30, 39, 70)); line(im, np.stack([X, Yg], 1), (150, 166, 206), 3, .9)
    tc = lambda x: np.interp(x, [0, xt - 520, xt, X[-1] * .93, W], [0, .12, .45, 1.0, 1.0]); col = lambda q: tuple(np.array((112, 190, 214)) * (1 - q) + np.array((250, 150, 96)) * q)
    for lane in range(5):
        yy_ = G - (env * sc + 34 + lane * 44); 
        for u in range(5):
            p = ((t * .045 + u / 5 + lane * .07) % 1); x0 = p * (W + 340) - 170; xs = np.linspace(x0 - 150, x0, 24); q = col(tc(np.clip(x0, 0, W)))
            line(im, np.stack([xs, np.interp(xs, X, yy_)], 1), q, 4, .82 * a2, 3)
    title(im, t, b0("foehn2") - .8, "A slice through Snowdonia, west to east", "The foehn effect"); text(im, (150, G + 60), "Irish Sea", "italic", 38, (150, 176, 226), a2, "m"); text(im, (xt, G + 60), "Snowdonia", "italic", 38, IVORY, a2, "m"); text(im, (W - 190, G + 60), "Hawarden", "italic", 38, GOLD, fade(t, b0("foehn3") + .5), "m")
    for x, y, hd, sb, w, c in ((150, 290, "Rising", "cools about 0.5° every 100 m\nonce cloud forms", cue("foehn2", "heat") - .3, (150, 206, 226)), (xt + 330, 290, "Sinking", "warms about 1° every 100 m\nbecause it is dry", cue("foehn3", "dry") - .3, APRICOT)): a = fade(t, w); text(im, (x, y), hd, "serif", 56, c, a); text(im, (x, y + 68), sb, "sans", 30, IVORY, a)
    text(im, (W - 80, 300), "Warmer than\nit started", "italic", 48, GOLD, fade(t, cue("foehn3", "warmer") - .2), "r"); frame_text(im, t, "Terrain is real, height exaggerated. Rates are typical values")
    if k < 1: im[:] = B * (1 - k) + im * k

def rain(im, t, f):
    s = SC["rain"]; v = ukmap(.5); im[:] = v.base; q = fade(t, b0("rain2") - .3, d=1); c, a = RR(v.sample(get("rain72"), EXT)); wash(im, c, a * .92 * (1 - q) * fade(t, s["start"] + .5, d=1.4)); c, a = GR(v.sample(get("gust"), EXT)); wash(im, c, a * .9 * q); im += v.coast[..., None] * 80
    fl = flow("rn", v, 2000, 9, .2); U, V_ = at("u10", 36), at("v10", 36); wash(im, np.array((255, 250, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * (.16 + .36 * q)); e = 1 - q
    title(im, t, s["start"], "Total rain to midnight on Boxing Day", "The wet side of the hills", b0("rain2") - .2); title(im, t, b0("rain2") - .3, "Strongest gusts, Christmas Day and Boxing Day", "And the windy side")
    x, y, _ = v.fwd(-5.4, 57.1); note(im, (x, y), (x - 190, y - 60), "Western Highlands", fade(t, cue("rain1", "highlands") - .2) * e, IVORY, 38, "more than 60 mm"); x, y, _ = v.fwd(-3.15, 54.5); note(im, (x, y), (x - 330, y + 40), "Lake District", fade(t, cue("rain1", "lake") - .2) * e, IVORY, 34); x, y, _ = v.fwd(-3.95, 53.05); note(im, (x, y), (x - 250, y + 60), "Snowdonia", fade(t, cue("rain1", "snowdonia") - .2) * e, IVORY, 34); x, y, _ = v.fwd(.4, 52.5); note(im, (x, y), (x + 210, y - 40), "Eastern England", fade(t, cue("rain1", "eastern") - .2) * e, GOLD, 38, "about 5 mm")
    x, y, _ = v.fwd(-7.3, 58.3); note(im, (x, y), (x - 170, y + 50), "50 to 60 mph", fade(t, cue("rain2", "gusts") - .2), IVORY, 40, "northern and western coasts"); x, y, _ = v.fwd(-2.2, 54.4); note(im, (x, y), (x + 330, y - 50), "The Pennines", fade(t, cue("rain2", "pennines") - 1.2), IVORY, 34)
    a = fade(t, s["start"] + 1.5); key(im, RAIN, 1420, 1000, 420, [(5, "5"), (30, "30"), (50, "50"), (70, "70")], "Rain, mm", a * e); key(im, GUST, 1420, 1000, 420, [(30, "30"), (40, "40"), (50, "50"), (60, "60")], "Gust, mph", q); frame_text(im, t)

WAVES = [("Isle of Lewis", -6.9, 58.4, 4.6, 5.0, -1), ("Pembrokeshire", -5.4, 51.7, 2.9, 3.0, -1), ("Bude", -4.7, 50.83, 2.9, 2.6, -1), ("Brighton", -.1, 50.7, 1.7, 1.9, 1), ("Tynemouth", -1.3, 55.02, .7, .7, 1)]
def coast(im, t, f):
    s = SC["coast"]; v = ukmap(.36); im[:] = v.base; fl = flow("cs", v, 2600, 10, .17); U, V_ = at("u10", 48), at("v10", 48); wash(im, np.array((170, 210, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .4 * (1 - .8 * v.land)); im *= CALM; e = 1 - fade(t, b0("rain4") - .4)
    title(im, t, s["start"], "Largest waves, Christmas Day and Boxing Day", "Before you swim", b0("rain4") - .3)
    for i, (n, lo, la, w1, w2, d) in enumerate(WAVES): a = fade(t, cue("rain3", "waves") - 1 + i * .25) * e; x, y, _ = v.fwd(lo, la); note(im, (x, y), (x + d * 90, y + (60 if i == 0 else -80 if i == 1 else -20)), f"{max(w1, w2):.0f} m" if max(w1, w2) >= 1.5 else "under 1 m", a, GOLD if max(w1, w2) > 2.5 else IVORY, 42, n)
    X = 1180; a = fade(t, cue("rain3", "moon") - .5) * e
    if a > 0: dot(im, (X + 110, 360), 78, (250, 240, 214), a, glow=30); [dot(im, (X + 110 + x, 360 + y), r, (222, 210, 186), a * .5) for x, y, r in ((-24, -18, 20), (22, 10, 26), (-14, 34, 14), (34, -34, 11))]; text(im, (X + 230, 306), "Full moon today,\nunusually close", "serif", 48, IVORY, a, spacing=1.05)
    a = fade(t, cue("rain3", "tides") - .3) * e; text(im, (X + 30, 500), "Large tides + big waves", "serif", 66, GOLD, a); text(im, (X + 32, 588), "A bad combination on an exposed beach", "sans", 32, IVORY, a)
    a = fade(t, b0("rain4") - .1)
    if a > 0:
        panel(im, X - 60, 200, 760, 620, a); text(im, (X - 20, 226), "A snapshot, not live", "serif", 60, IVORY, a); text(im, (X - 18, 302), "Correct when made: 12:03 GMT, Thu 24 December 2026", "semi", 25, APRICOT, a)
        for i, (n, l, w, c) in enumerate((("0", "Met Office weather warnings", "weather", TEAL), ("1", "flood warning, coastal:\nSouth Hayling and South Eastoke", "coastal", ROSE), ("10", "flood alerts: 9 in England, 1 in Wales", "alerts", GOLD))): q = fade(t, cue("rain4", w) - .3); text(im, (X + 60, 372 + i * 112), n, "serif", 88, c, q, "m"); text(im, (X + 136, 396 + i * 112 - (14 if "\n" in l else 0)), l, "sans", 31, IVORY, q)
        text(im, (X - 18, 728), "Things will have moved on. Check now:\nmetoffice.gov.uk and gov.uk/check-flooding", "semi", 28, IVORY, fade(t, cue("rain4", "snapshot") - .2)); x, y, _ = v.fwd(-.97, 50.78); note(im, (x, y), (x - 110, y - 90), "Hayling Island", fade(t, cue("rain4", "island") - .6), ROSE, 34)
    frame_text(im, t, "Waves: Open-Meteo marine model. Warnings: Met Office, Environment Agency, NRW, SEPA")

PEAK = [("Dachstein", 13.6, 47.47, 90, "r"), ("Obertauern", 13.56, 47.25, 86, "l"), ("Arlberg", 10.2, 47.13, 29, "r")]
def alps(im, t, f):
    s = SC["alps"]; k1, k2 = fade(t, b0("alps2") - .8, d=1.4), fade(t, b0("alps5") - .8, d=1.4)
    def wide(im):
        v = view("eu", 3, 54, 2.7); im[:] = v.base; h = 20 + ease((t - s["start"]) / 14) * 14; jetlayer(im, v, h, f, flow("eu", v, 2800, 11, .1)); title(im, t, s["start"], "The same jet stream, downstream", "Meanwhile, in the Alps"); x, y, _ = v.fwd(13, 47.4); note(im, (x, y), (x + 120, y + 90), "The Alps", fade(t, cue("alps1", "mountains") - .5), IVORY, 44); frame_text(im, t, when=clock(h))
    def close(im):
        v = view("al", 12.4, 47.35, .30, demname="alps", borders=.7); im[:] = v.base; g = fade(t, cue("alps3", "piles") - .4, d=2.5); z = v.sample(get("snow48"), EXT); c, a = SR(z); wash(im, c, a * g * .86)
        fl = flow("al", v, 1900, 12, .19); U, V_ = at("u850", 33), at("v850", 33); wash(im, np.array((255, 226, 190), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .5); title(im, t, b0("alps2") - .6, "Snow by the end of Christmas Day", "Nordstau: the Alps as a wall")
        a = fade(t, cue("alps2", "damp") - .3, b0("alps3") + 1); arrow(im, np.stack([np.linspace(560, 860, 30), np.linspace(250, 480, 30)], 1), GOLD, 9, a, a, 12); text(im, (540, 196), "Damp north-westerly", "italic", 44, GOLD, a, "m")
        for n, lo, la, cm, an in PEAK: x, y, _ = v.fwd(lo, la); d = 1 if an == "l" else -1; note(im, (x, y), (x + (90 if n != "Dachstein" else 170) * (1 if n == "Dachstein" else d), y + dict(Dachstein=-190, Obertauern=190, Arlberg=-70)[n]), f"{round(cm / 10) * 10} cm", fade(t, cue("alps3", "ninety" if any(w[2].lower() == "ninety" for w in BEAT["alps3"]["words"]) else "90") + (0 if n == "Dachstein" else 1.6)), IVORY, 46, n)
        x, y, _ = v.fwd(13.04, 47.8); note(im, (x, y), (x - 100, y - 90), "Salzburg", fade(t, cue("alps3", "lower")), TEAL, 36, "rain, about 80 mm"); x, y, _ = v.fwd(11.4, 47.27); dot(im, (x, y), 5, IVORY, g); text(im, (x + 12, y - 12), "Innsbruck", "semi", 25, IVORY, g)
        a = fade(t, b0("alps4") - .2); text(im, (64, 800), "Fast snow + strong wind + a weak old layer", "serif", 56, IVORY, a); text(im, (66, 872), "How avalanches are made. Read the local bulletin every morning: avalanche.report, lawinen.at", "sans", 29, GOLD, a); key(im, SNOW, 1420, 1000, 420, [(10, "10"), (30, "30"), (60, "60"), (100, "100")], "Fresh snow, cm (1 cm per mm of water)", g); frame_text(im, t)
    def far(im):
        v = view("at", -33, 49, 5.0); im[:] = v.base; q = b0("alps5"); title(im, t, q - .6, "The air above Salzburg, traced back", "All the way from the Great Lakes"); h = float(np.interp(t, [q + 1, b1("alps5") - .8], [-105, 36])); fl = flow("at", v, 2000, 13, .1); U, V_ = at("u850", 6), at("v850", 6); wash(im, np.array((190, 206, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .25)
        p = path(im, v, PT["traj"]["Salzburg"], h, GOLD, fade(t, q + .6), 5, 10); x, y, _ = v.fwd(-82, 43.5); note(im, (x, y), (x + 60, y - 120), "Great Lakes", fade(t, cue("alps5", "great") - .4), IVORY, 38, "Saturday 19 December"); x, y, _ = v.fwd(13, 47.9); note(im, (x, y), (x - 40, y - 130), "Salzburg", fade(t, b1("alps5") - 2), IVORY, 36, "Christmas Day, midday")
        if p is not None: text(im, (p[-1][0], p[-1][1] - 74), DAY[int(np.floor(h / 24))], "semi", 30, IVORY, fade(t, q + .8, b1("alps5") - 1.6), "m")
        frame_text(im, t, "Air parcel traced through ECMWF winds")
    L = [(1 - k1, wide), (min(k1, 1 - k2), close), (k2, far)]; on = [(k, g) for k, g in L if k > 0]
    on[0][1](im)
    if len(on) > 1: B = im.copy(); on[1][1](im); k = k1 if k2 <= 0 else k2; im[:] = B * (1 - k) + im * k

def front(im, t, f):
    s = SC["front"]; v = view("fr", -3, 54, 1.9); im[:] = v.base; t0, t1 = b0("flip1") + 4, cue("flip2", "midnight"); h = float(np.interp(t, [s["start"], t0, cue("flip2", "breakfast" if any(w[2].lower() == "breakfast" for w in BEAT["flip2"]["words"]) else "eleven") + .5, t1 + .3, SC["front"]["end"]], [44, 50, 55, 72, 72])); z = v.sample(at("tw", h), EXT); c, a = TWR(z); wash(im, c, a * .9); im += v.coast[..., None] * 70; isobars(im, v, h, .34)
    fl = flow("fr", v, 2400, 14, .2); U, V_ = at("u850", h), at("v850", h); wash(im, np.array((255, 250, 240), np.float32), fl.step(f, lambda k: fl.field(U, V_, EXT)) * .34); title(im, t, s["start"], "Boxing Day: the cold front sweeps south", "The end of the warm spell")
    x, y, _ = v.fwd(-.1, 51.5); q = float(at("t850", h)[114, 340]); a = fade(t, b0("flip2") - .2); note(im, (x, y), (x + 150, y - 60), f"{q:.0f}°".replace("-", "−"), a, IVORY, 84, None); text(im, (x + 166, y + 46), "a mile above London", "semi", 28, IVORY, a)
    a = fade(t, cue("flip2", "gone" if any(w[2].lower().startswith("gone") for w in BEAT["flip2"]["words"]) else "thirteen") - .8); text(im, (x + 166, y + 92), "13 degrees colder in 18 hours", "italic", 42, GOLD, a)
    key(im, TW, 1420, 1000, 420, [(-4, "−4°"), (0, "0°"), (4, "4°"), (8, "8°"), (12, "12°")], "Polar air to subtropical air", fade(t, s["start"] + 1)); frame_text(im, t, when=clock(h))

def plume(im, t, f):
    s = SC["plume"]; yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = np.array((13, 20, 46), np.float32) * (1 - yy) + np.array((24, 32, 64), np.float32) * yy; title(im, t, s["start"], "London temperature, 51 forecasts", "Two weeks, fifty-one futures")
    M = np.array([[np.nan if x is None else x for x in m] for m in PT["ens"]["t"]], float); n = M.shape[1]; M = np.stack([np.convolve(np.pad(m, 1, "edge"), (.25, .5, .25), "valid") for m in M]); X = lambda i: 150 + i / (n - 1) * 1620; Y = lambda q: 880 - (q + 7) / 23 * 660; g = fade(t, s["start"] + .5)
    for q in (-5, 0, 5, 10, 15): line(im, [(150, Y(q)), (1770, Y(q))], (120, 136, 180), 1, .35 * g); text(im, (132, Y(q) - 16), f"{q}°".replace("-", "−"), "sans", 25, MUTED, g, "r")
    for d in range(0, 14): text(im, (X(d * 8 + 4), 900), ("24 Dec", "25", "26", "27", "28", "29", "30", "31", "1 Jan", "2", "3", "4", "5", "6")[d], "sans", 25, IVORY if d in (1, 7, 8) else MUTED, g, "m")
    r = float(np.interp(t, [b0("plume1") + 3, b1("plume1") - .5], [0, 1])); med = np.nanmedian(M, 0); xs = X(np.arange(n)); k = max(2, int(n * r))
    if r > 0:
        for j, m in enumerate(M): line(im, np.stack([xs[:k], Y(m[:k])], 1), (126, 176, 226) if j % 2 else (150, 206, 214), 2, .34)
        line(im, np.stack([xs[:k], Y(med[:k])], 1), GOLD, 5, .95, 8)
    def band(d0, d1, a, c): shape(im, lambda m: cv2.rectangle(m, (int(X(d0 * 8)), int(Y(16))), (int(X(d1 * 8)), int(Y(-7))), 255, -1), c, a * .13)
    a = fade(t, cue("plume2", "christmas") - .3, b0("plume3") - .2); band(1, 2, a, GOLD); text(im, (X(12), Y(16) - 50), "Everyone agrees", "italic", 42, GOLD, a, "m"); a = fade(t, cue("plume2", "colder") - 1.6, b0("plume3") - .2); note(im, (X(60), Y(med[60])), (X(60) - 50, Y(13.3)), "about 10° colder", a, IVORY, 38, "New Year's Eve", "r")
    a = fade(t, cue("plume3", "burst") - .5); band(8, 11, a, ROSE); text(im, (X(76), Y(16) - 50), "The lines burst apart", "italic", 42, ROSE, a, "m")
    a = fade(t, cue("plume3", "north") - .3); note(im, (X(76), Y(10.5)), (X(76) + 230, Y(13.2)), "Low to our north", a, APRICOT, 34, "mild and windy"); a = fade(t, cue("plume3", "slides") - .3); note(im, (X(76), Y(.5)), (X(76) + 230, Y(-2.6)), "Low to our south", a, BLUE, 34, "we stay cold")
    text(im, (170, Y(-4.6)), "Gold: the middle forecast", "sans", 27, GOLD, fade(t, b1("plume1"))); frame_text(im, t, "ECMWF ensemble, 51 members, via Open-Meteo, downloaded 24 Dec 2026")

def jetend(im, t, f):
    s = SC["jetend"]; v = view("globe", -12, 38, 7.5, "ortho", cy=.82, demname="world", coast="ne_50m_land"); im[:] = v.base; h = 24 + (t - s["start"]) * .3; jetlayer(im, v, h, f, flow("globe2", v, 2600, 15, .075), JEXT, 1.0, "ju", "jv"); e = 1 - fade(t, b0("end2") - .3)
    for lo, la, n, w, c in ((-26, 37.5, "The Azores", "azores", GOLD), (-20, 76, "The Arctic", "arctic", (176, 212, 255))): x, y, _ = v.fwd(lo, la); text(im, (x, y), n, "italic", 56, c, fade(t, cue("end1", w) - .3) * e, "m")
    x, y, _ = v.fwd(-2, 53); a = fade(t, cue("end1", "us") - .3) * e; dot(im, (x, y), 9, IVORY, a, glow=16); text(im, (x + 26, y - 30), "Us", "serif", 64, IVORY, a)
    q = 1 - fade(t, b0("end3") + 3.6); text(im, (W / 2, 330), "How warm is it where you are?", "serif", 96, IVORY, fade(t, b0("end2")) * q, "m", shadow=.8); text(im, (W / 2, 446), "Leave your town and your temperature below", "italic", 50, GOLD, fade(t, cue("end2", "town") - .3) * q, "m", shadow=.8)
    a = fade(t, cue("end3", "happy") - .2, d=1.2); text(im, (W / 2, 250), "Under the Jet", "serif", 150, IVORY, a, "m", shadow=.8); text(im, (W / 2, 420), "Happy Christmas", "italic", 60, GOLD, a, "m", shadow=.8)
    text(im, (W / 2, 960), "Forecast data: ECMWF (CC BY 4.0). Terrain: Mapzen/AWS Terrain Tiles. Outlines: Natural Earth. Voice: AI generated.", "sans", 22, MUTED, a, "m"); 
    if a < .5: frame_text(im, t, a=1 - a)

FN = dict(globe=globe, jet=jet, pressure=pressure, traj=traj, wbpt=wbpt, night=night, history=history, foehn=foehn, rain=rain, coast=coast, alps=alps, front=front, plume=plume, jetend=jetend)
XF = .9
GRAIN = np.random.default_rng(1).normal(0, 1.1, (H + 64, W + 64, 1)).astype(np.float32)
def scene(s, t, f):
    im = np.zeros((H, W, 3), np.float32); FN[s["scene"]](im, t, f); z = 1 + .022 * (t - s["start"]) / max(s["end"] - s["start"], 1); return im, z
def probe(f):
    """Before a part that starts at frame f: read the winds of the ten seconds before it."""
    Flow.probe = True
    for k in sorted({*range(max(0, f - 300), f, 10), *(q for q in (int(np.ceil((s["start"] - XF / 2) * FPS)) for s in T["scenes"]) if f - 300 <= q < f and q > 0)}): frame(k)
    Flow.probe = False
def frame(f):
    t = f / FPS; S = T["scenes"]; i = max(k for k, s in enumerate(S) if s["start"] - XF / 2 <= t or k == 0); im, _ = scene(S[i], t, f)
    if i and t < S[i]["start"] + XF / 2: k = float(ease((t - S[i]["start"] + XF / 2) / XF)); im = scene(S[i - 1], t, f)[0] * (1 - k) + im * k
    if t > DUR - 1.4: im = im * float(ease((DUR - t) / 1.4))
    g = np.random.default_rng(f).integers(0, 64, 2); return np.clip(im + GRAIN[g[0]:g[0] + H, g[1]:g[1] + W], 0, 255).astype(np.uint8)

if __name__ == "__main__":
    a = sys.argv; out = a[2] if a[1] != "--part" else a[4]; os.makedirs(out, exist_ok=True)
    if a[1] in ("--stills", "--sheet"):
        ts = [float(x) for x in a[3:]] if a[1] == "--stills" else [b["end"] - .5 for b in T["beats"]]
        for t in ts: cv2.imwrite(f"{out}/s{t:06.1f}.jpg", frame(int(t * FPS))[..., ::-1], [1, 92]); print(t, flush=True)
    else:
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); lo, hi = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", "60", f"{out}/part_{i:03d}.mp4"], stdin=subprocess.PIPE)
        probe(lo)
        for f in range(lo, hi):
            p.stdin.write(frame(f).tobytes())
            if (f - lo) % 60 == 0: print(f - lo, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
