"""The world, 2026. Every frame depends only on its own time.
python episodes/world-2026/film.py --stills OUT t t ... | --part i n OUT   (UTJ_H=1440 for the final size, 720 to look)"""
import glob, json, os, subprocess, sys, time
from functools import lru_cache
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, ROOT)
from utj.gl import *; from utj.wind import Air, JET, ramp; from utj.type import *
DATA = os.environ.get("UTJ_DATA", f"{ROOT}/cache/gl/world"); X_ = f"{DATA}/x"

H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; FPS = 60; TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
import moderngl as M
import utj.gl as _g                                 # my own copy of the Earth shader: colour is read with a gradient that does not jump where the map joins itself
_g.EARTH = _g.EARTH.replace("vec3 C=pow(texture(sat,u).rgb,vec3(2.2));", "vec2 ux=dFdx(u),uy=dFdy(u); if(abs(ux.x)>.5)ux=vec2(0.); if(abs(uy.x)>.5)uy=vec2(0.); vec3 C=pow(textureGrad(sat,u,ux,uy).rgb,vec3(2.2));"); assert "textureGrad(sat" in _g.EARTH
_g.EARTH = _g.EARTH.replace("uniform float wipe,ecm,lights;", "uniform float wipe,ecm,lights,near3; uniform sampler2D sat3; uniform vec4 bb3;").replace("  float mu=dot(up,sun);", "  if(near3>0.){ vec2 v=vec2((l.x-bb3.x)/(bb3.z-bb3.x),(bb3.w-l.y)/(bb3.w-bb3.y)); if(v.x>0.&&v.x<1.&&v.y>0.&&v.y<1.) W=mix(W,pow(texture(sat3,v).rgb,vec3(2.2)),ins(v)*near3); }\n  float mu=dot(up,sun);"); assert "near3)" in _g.EARTH   # a second, wider map round the first
_g.EARTH = _g.EARTH.replace("o=vec4(stars(d)+vec3(.16,.42,1.)*exp", "o=vec4(stars(d)+vec3(.006,.010,.022)+vec3(.16,.42,1.)*exp"); assert "vec3(.006,.010,.022)+vec3(.16" in _g.EARTH   # the same night sky above raised water as everywhere else
G = GL(W, H, float(os.environ.get("UTJ_SS", 1.0)))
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

_text = text
def text(im, x, y, txt, k="s", s=36, col=IVORY, a=1.0, an="l", track=0, dy=0.0, shadow=1.0, clip=None):
    small = k == "s" and s <= 50
    if small and s == 32: s = 36
    _text(im, x, y - (3 if small and s == 36 else 0), txt, k, s, col, a, an, track, dy, 1.55 if small else 1.15)
def rise(im, t, t0, t1, x, y, txt, k="d", s=120, col=IVORY, an="l", track=0, by=26): text(im, x, y, txt, k, s, col, fade(t, t0, t1, .6, .35), an, track, by * (1 - float(out((t - t0) / .9))))
def page(): G.begin(); yy = np.linspace(0, 1, H)[:, None, None]; return ((1 - yy) * np.array((.010, .012, .024)) + yy * np.array((.020, .010, .014)) + np.zeros((H, W, 3))).astype(np.float32)
def disc(L, x, y, r, col, g):
    q = H / 1440; x, y, r = x * q, y * q, r * q; R = int(r) + 3; s = np.s_[max(0, int(y) - R):max(0, int(y) + R), max(0, int(x) - R):max(0, int(x) + R)]
    if L[s].size: ys, xs = np.mgrid[s[0], s[1]]; k = np.clip(r - np.hypot(xs - x, ys - y) + .5, 0, 1)[..., None]; L[s] = L[s] * (1 - k * min(g, 1)) + k * lin(col) * g
def line(L, P, col, w, g=1.0, dash=False):
    q = H / 1440; m = np.zeros((H, W), np.uint8); cv2.polylines(m, [np.round(np.array(P) * q * 16).astype(np.int32)], False, 255, max(1, int(round(w * q))), cv2.LINE_AA, 4); L += (m.astype(np.float32) / 255)[..., None] * np.array(col) * g
def credit(im, txt, a=1.0): text(im, 72, 1369, txt, "s", 24, IVORY, .9 * a, shadow=1.6)
CS = "Contains modified Copernicus Sentinel data 2026"; NA = "Satellite pictures: NASA Worldview"; HI = "Clouds: Himawari-9, Japan Meteorological Agency, via NOAA"; IO = "Clouds: EUMETSAT Meteosat"; G9 = "Clouds: NOAA GOES-19"; GM = "Clouds: every weather satellite together, NOAA"; WG = "Wind: NOAA GFS"; SS = "Sea temperature: NOAA OISST"; TH = "Thermometers: NOAA GHCN"; GA = "Rain gauges: NOAA CPC"
GOLD, BLUE_, HOT = (255, 214, 140), (150, 205, 255), (255, 170, 110)
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]
# ── every real picture, one after another, never blended ──
BAD = set(json.load(open(f"{HERE}/bad.json"))) if os.path.exists(f"{HERE}/bad.json") else set()   # torn pictures: "name:MMDDHHMMSS"
BOX = dict(twin=(130, -24, 182, 26), aug=(104, 0, 180, 46), kaani=(62, -16, 98, 16), tris=(-35, -52, 5, -24), pir=(-95, -20, -65, 8), ata2=(-95, -42, -60, -14), sinh=(140, 10, 152, 21), gm1=(-200, -90, 200, 90), gm2=(-200, -90, 200, 90))
def wrap(a): n = a.shape[1] // 18; return np.concatenate([a[:, -n:], a, a[:, :n]], 1)          # the whole Earth, carried on 20 degrees past its own edge so no seam shows
STEP = dict(twin=1 / 6, aug=.88, kaani=.25, tris=.25, pir=1 / 6, ata2=1 / 12, sinh=1 / 24, gm1=1.0, gm2=1.0, gm3=1.0)
@lru_cache(None)
def seq(n, kind="h"): f = sorted(x for x in glob.glob(f"{DATA}/dl/*/{n}/{kind}_*.webp") if f"{n}:{os.path.basename(x)[2:12]}" not in BAD); return f, np.array([stamp(os.path.basename(x)[2:10]) + int(os.path.basename(x)[10:12]) / 3600 for x in f])
@lru_cache(None)
def world(n): return cv2.imread(f"{DATA}/dl/gibs/gibs/g_{n}.jpg")[..., ::-1]
WB = dict(npa=(100, -2, 180, 50), wide=(-180, -90, 180, 90), bor=(95, -11, 120, 8), ind=(62, -14, 98, 36), ata=(-76, -32, -64, -18), per=(-95, -22, -65, 8), tcu=(-30, -50, 10, -20), ant=(-90, -75, -30, -50), mic=(135, -20, 180, 24), afr=(15, -36, 55, 16), eur=(-12, 35, 32, 60), kor=(120, 28, 146, 46))
def cutout(src, B, w, h):
    a = world(src); b = WB[src[:-3]]; q = a.shape[1] / (b[2] - b[0]); r = a.shape[0] / (b[3] - b[1]); m = (B[2] - B[0]) * q / w; a = cv2.GaussianBlur(a, (0, 0), max(.45 * m, .01)) if m > 1.4 else a; return np.clip(cv2.warpAffine(a, np.float32([[m, 0, (B[0] - b[0]) * q], [0, (B[3] - B[1]) * r / h, (b[3] - B[3]) * r]]), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0, 255).astype(np.float32)
def under(B): k = [n for n, b in WB.items() if B[0] >= b[0] and B[2] <= b[2] and B[1] >= b[1] and B[3] <= b[3]]; return min(k, key=lambda n: WB[n][2] - WB[n][0]) if k else "wide"
@lru_cache(2)
def land(B, w, h, day_=1.0, dry=0.0):
    """land by moonlight, sea blue, the real city lights on top"""
    s = under(B); o = tone(cutout(s + "_bm", B, w, h), B, day_).astype(np.uint8); n = np.clip(cutout(s + "_nt", B, w, h).max(2).astype(np.float32) - 40, 0, 255) * .8; o = o, np.stack([n, n * .76, n * .50], -1).astype(np.uint8)
    return tuple(np.roll(x, w // 2, 1) for x in o) if B[0] == -180 else o
# ── the look of the Earth: land by day, a blue sea, a fine line where they meet ──
SEA_ = np.array((16, 68, 112), np.float32)
@lru_cache(8)
def dry(B, w, h):
    """how much of each pixel is land, from Natural Earth's outlines, so dark water is never taken for forest"""
    z = np.load(f"{DATA}/misc/coast.npz"); e = np.cumsum(z["len"])[:-1]; m = np.zeros((h, w), np.uint8)
    for q, wet in zip(np.split(z["ring"], e), z["water"]):
        if q[:, 0].max() < B[0] or q[:, 0].min() > B[2] or q[:, 1].max() < B[1] or q[:, 1].min() > B[3]: continue
        P = np.stack([(q[:, 0] - B[0]) / (B[2] - B[0]) * w, (B[3] - q[:, 1]) / (B[3] - B[1]) * h], 1) - .5; cv2.fillPoly(m, [np.round(P * 16).astype(np.int32)], 0 if wet else 255, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), .6)[..., None]
DAY_ = cv2.imread(f"{HERE}/../../assets/earth/day.jpg")[..., ::-1]
@lru_cache(None)
def shelf():
    """shallow water, one source for the whole Earth so no map's edge shows in the sea"""
    k = dry((-180, -90, 180, 90), 4096, 2048)[..., 0]; m = cv2.resize(DAY_, (4096, 2048), interpolation=cv2.INTER_AREA).astype(np.float32).mean(2); u = 1 - np.clip(k * 1.6, 0, 1); B_ = lambda v, r: cv2.GaussianBlur(v, (0, 0), r); n, f = B_(u, 3), B_(u, 14); g = np.clip(n / .12, 0, 1); q = g * B_(m * u, 3) / (n + 1e-3) + (1 - g) * B_(m * u, 14) / (f + 1e-3); return np.clip(q - 14, 0, 70)
def tone(a, B, g=1.0):
    """the same lifted colour for every map, so one box never shows against the next"""
    a = a.astype(np.float32); d = dry(tuple(B), a.shape[1], a.shape[0]); m = a.mean(2, keepdims=True); l = 255 * (np.clip(m + (a - m) * .94, 0, 255) / 255) ** np.float32(.66) * np.array((.92, .92, .90), np.float32); h_, w_ = a.shape[:2]; q = 4096 / 360; e = cv2.warpAffine(shelf(), np.float32([[(B[2] - B[0]) / w_ * q, 0, (B[0] + 180 + (B[2] - B[0]) / w_ / 2) * q - .5], [0, (B[3] - B[1]) / h_ * q, (90 - B[3] + (B[3] - B[1]) / h_ / 2) * q - .5]]), (w_, h_), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)[..., None]; w = SEA_ + np.maximum(e, 0) * np.array((.30, .75, .70), np.float32); return np.clip((l * d + w * (1 - d)) * np.float32(g), 0, 255)
G.texture("day", tone(DAY_, (-180, -90, 180, 90)).astype(np.uint8), wrap=True)
@lru_cache(None)
def shores(n): z = np.load(f"{DATA}/misc/coast.npz")[n].astype(np.float64); return xyz(z[:, 0], z[:, 1], .5), xyz(z[:, 2], z[:, 3], .5)
def coast(c, a=.5, borders=0.0, turn=False, fine=None, w=.0021):
    """real coastlines (Natural Earth), soft and fine; country borders only where nobody disputes them"""
    e = c.eye / np.linalg.norm(c.eye); far = 1 / np.linalg.norm(c.eye); fine = c.dist < 2600 if fine is None else fine
    for n, g, q in (("c10" if fine else "c50", a, w), ("b50", borders, w * .8)):
        if g <= .01: continue
        A, B = shores(n)
        if turn: A, B = A * np.array((-1, -1, 1)), B * np.array((-1, -1, 1))
        d = A - c.eye; z = d @ c.f; k = (A @ e > far) & (z > 0); x = np.abs(d @ c.r) < z * c.t * 2.3; y = np.abs(d @ c.u) < z * c.t * 1.5; k &= x & y; A, B = A[k], B[k]
        if len(A): C = np.tile(np.array((.80, .95, 1.0, g), np.float32), (len(A), 1)); u = np.full(len(A), q, np.float32); G.strips(c, A, B, C, C, u, u)
PAC_ = [(134, -24, "Australia"), (284, -9, "Peru"), (256, 24.5, "Mexico"), (262, 40, "United States"), (114, .5, "Borneo"), (142, -6, "New Guinea"), (306, -9, "Brazil"), (204.4, 21.6, "Hawaii"), (188.2, -13.9, "Samoa"), (178, -18, "Fiji"), (210.6, -18.4, "Tahiti"), (187.5, -4.2, "Kiribati"), (269, 1.0, "Galápagos")]
IND_ = [(80.7, 7.6, "Sri Lanka"), (77.8, 14.5, "India"), (101.8, -.6, "Sumatra")]
def names(im, c, L, a=1.0, turn=False, s=52):
    """quiet names for the places: they fade before the edge of the picture, the rim of the Earth and the headline"""
    sm = lambda v, lo, hi: float(np.clip((v - lo) / (hi - lo), 0, 1)) ** 2 * (3 - 2 * float(np.clip((v - lo) / (hi - lo), 0, 1)))
    for lo, la, n in L:
        P = (px if turn else xyz)(lo, la, 0); (x, y), ok = spots(c, P); v = c.eye - P; f = float(v @ P / np.linalg.norm(v)); hw = 15 * len(n)
        g = a * sm(f, .16, .34) * sm(x - hw, 20, 140) * sm(2540 - x - hw, 0, 140) * sm(y, 150, 260) * sm(1370 - y, 0, 110) * max(sm(x - hw, 1240, 1400), sm(y, 420, 520))
        if ok and g > .01: text(im, x, y - s * .6, n, "s", s, (240, 246, 248), g, "m", shadow=1.8)

@lru_cache(None)
def clear(n): return np.clip(np.load(f"{DATA}/x/clear_{n}.npy").astype(np.float32), 250 if n[:2] == "gm" else 268, 291)
@lru_cache(None)
def poles(h): la = 90 - (np.arange(h) + .5) / h * 180; return np.clip((66 - np.abs(la)) / 9, 0, 1).astype(np.float32)[:, None]
CUBIC = """vec4 K(sampler2D t,vec2 u){ vec2 sz=vec2(textureSize(t,0)),x=u*sz-.5,f=fract(x),b=(floor(x)+.5)/sz,d=1./sz; vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2,m=w2/w,A=b-d,B=b+m*d,C=b+2.*d;
 return (textureLod(t,vec2(B.x,A.y),0.)*w.x*w0.y+textureLod(t,vec2(A.x,B.y),0.)*w0.x*w.y+textureLod(t,B,0.)*w.x*w.y+textureLod(t,vec2(C.x,B.y),0.)*w3.x*w.y+textureLod(t,vec2(B.x,C.y),0.)*w.x*w3.y)/(w.x*w0.y+w0.x*w.y+w.x*w.y+w3.x*w.y+w.x*w3.y); }"""
PAINT = "#version 330\nin vec2 q; out vec4 o; uniform sampler2D cm,l0,l1; " + CUBIC + """void main(){ vec2 u=q*.5+.5; vec2 m=clamp(K(cm,u).rg,0.,1.); o=vec4(clamp(m.r*vec3(222.,232.,250.)/255.+texture(l0,u).rgb*pow(1.-m.g,1.5)+texture(l1,u).rgb*clamp(1.-m.g*2.6,0.,1.),0.,1.),1.); }"""
SEAF = "#version 330\nin vec2 q; out vec4 o; uniform sampler2D f,kd,lt; uniform float lo,hi,dim; " + CUBIC + """void main(){ vec2 u=q*.5+.5; u.x=u.x*200./180.-1./18.; vec2 w=vec2(fract(u.x),u.y); float g=K(f,w).r; vec4 a=texture(kd,w); o=vec4(mix(a.rgb,texture(lt,vec2(clamp((g-lo)/(hi-lo),0.,1.)*1023./1024.+.5/1024.,.5)).rgb*dim,a.a),1.); }"""
G.p1, G.p2 = (G.c.program(vertex_shader=VS, fragment_shader=x) for x in (PAINT, SEAF)); G.va[G.p1], G.va[G.p2] = (G.c.simple_vertex_array(x, G.q, "p") for x in (G.p1, G.p2)); G.kept = {}
def keep(name, a, near=False):
    """a texture that stays on the chip"""
    if name not in G.kept:
        while len(G.kept) > 7: G.kept.pop(next(iter(G.kept))).release()
        G.kept[name] = G.c.texture((a.shape[1], a.shape[0]), a.shape[2], a.tobytes(), alignment=1); G.kept[name].repeat_y = False
    return G.kept[name]
def paint(prog, w, h, **u):
    """draw the colour of the Earth into the texture the globe is wrapped in"""
    o = G.T.get("sat")
    if o is None or o.size != (w, h) or o.components != 4: o and o.release(); o = G.T["sat"] = G.c.texture((w, h), 4); o.repeat_x = o.repeat_y = False; G.fsat = G.c.framebuffer([o])
    elif getattr(G, "fsat", None) is None: G.fsat = G.c.framebuffer([o])
    G.fsat.use(); G.c.viewport = (0, 0, w, h); G.c.disable(M.BLEND); G.set(prog, **u); G.va[prog].render(M.TRIANGLE_STRIP); o.filter = (M.LINEAR_MIPMAP_LINEAR, M.LINEAR); o.build_mipmaps(); o.anisotropy = 8.0
def height(h): G.texture("hgt", h.astype(np.float16) if h is not None else np.zeros((2, 2), np.float16))
@lru_cache(2)
def base_(n, w, h): return np.full((h, w), 288., np.float32) if n in WMS_ else cv2.resize(clear(n), (w, h), interpolation=cv2.INTER_CUBIC) - 5
def irs(z, n):
    """cloud-top temperature, against the clear ground's, to a white, modelled cloud and its height"""
    h_, w_ = z.shape; g = n[:2] == "gm"; T0 = base_(n, w_, h_)
    k = cv2.GaussianBlur(z.astype(np.float32), (0, 0), .8); k = 310 - k * (130 / 255) if n not in WMS_ else 310 - np.clip((k - WMS_[n][0]) / WMS_[n][1], 0, 1) * 115
    c = np.clip((T0 - k) / np.maximum(T0 - 216, 30), 0, 1); b = cv2.resize(cv2.GaussianBlur(cv2.resize(k, (w_ // 4, h_ // 4), interpolation=cv2.INTER_AREA), (0, 0), 1.75), (w_, h_), interpolation=cv2.INTER_LINEAR); m = np.clip(.62 * cv2.pow(np.minimum(c * 1.35, 1), .9) + np.clip((225 - k) * (.22 / 35), 0, .22) - (k - b) * .022 * np.minimum(c * 2, 1), 0, .92); h = np.clip((T0 - 2 - k) / np.maximum(T0 - 200, 40), 0, 1)
    if g: m, h = m * poles(h_), h * poles(h_)
    h = cv2.GaussianBlur(cv2.medianBlur(h, 3), (0, 0), 1.6); m = np.stack([m, np.clip(m * 1.12, 0, 1)], -1)
    if g: m, h = (wrap(np.roll(x, w_ // 2, 1)) for x in (m, h))
    H_, W_ = m.shape[:2]; k = 1 if g else 2; key = "L" + ("gm" if g else n)
    if key + "0" not in G.kept or key + "1" not in G.kept: G.kept.pop(key + "0", None); G.kept.pop(key + "1", None); L = land((-180, -90, 180, 90) if g else BOX[n], w_ * k, h_ * k); L = [wrap(x) if g else x for x in L]; [keep(key + str(q), np.ascontiguousarray(L[q])) for q in (0, 1)]; land.cache_clear()
    G.texture("cm", m.astype(np.float16), mip=False).use(0); G.kept[key + "0"].use(1); G.kept[key + "1"].use(2); paint(G.p1, W_ * k, H_ * k, cm=0, l0=1, l1=2); height(h)
WMS_ = dict(kaani=(60., 205.), tris=(60., 180.))
def sat(n, h):
    f, T = seq(n); i = int(np.abs(T - h).argmin()); key = f"{n}{i}"
    if G.satname != key: irs(cv2.imread(f[i], 0), n); G.satname = key
    return T[i]
def cloud(n, c, h, relief=3.4, sun=None, **k): s = sat(n, h); q = dict(bb=BOX[n], sun=xyz(c.lon - 45, c.lat + 14) if sun is None else sun, sunk=.7, relief=relief, haze=.85, night=0, world=.0 if n[:2] == "gm" else .82, steps=84, tint=(1, 1, 1), lights=0); q.update(k); G.earth(c, **q); return s
def play(n, h0, t0, t, every=1): return h0 + max(0, int((t - t0) * 60 + 1e-4) // every) * STEP[n]
class Cam(Cam):
    def __init__(s, lon, lat, *a, **k): super().__init__(lon, lat, *a, **k); s.lon, s.lat, s.dist = lon, lat, a[0]
@lru_cache(None)
def bright(n): v = np.array([np.percentile(cv2.imread(x, 0)[::6, ::6], 98) for x in seq(n, "v")[0]]) / 255; return gaussian_filter1d(v ** 2, 9, mode="nearest")
VB = dict(sinv=(145.5, 5.5, 156.5, 15.5), sinw=(140.5, 10, 151.5, 20))
def daylight(n, c, h, relief=2.2):
    """the storm in sunlight, a real picture every two and a half minutes"""
    f, T = seq(n, "v"); i = int(np.abs(T - h).argmin()); key = f"vis{n}{i}"; B = VB[n]
    if G.satname != key:
        z = cv2.imread(f[i], 0); a = (z.astype(np.float32) / 255) ** 2; g = np.clip(cv2.GaussianBlur(a, (0, 0), .6) / bright(n)[i], 0, 1.2); e = cv2.GaussianBlur(cv2.erode((z > 2).astype(np.float32), np.ones((25, 25))), (0, 0), 9); w_, h_ = z.shape[1], z.shape[0]; L = land(B, w_, h_)[0]
        d = g - cv2.GaussianBlur(g, (0, 0), 22); g2 = np.clip(g + d * 1.1, 0, 1.25); m = (np.clip((g - .16) / .42, 0, 1) * e)[..., None]; hg = cv2.GaussianBlur(np.clip(g, 0, 1) * e, (0, 0), 5); G.satellite(key, np.clip(L * (1 - m) + (g2 ** .95)[..., None] * 232 * np.array((.98, 1.0, 1.05)) * m, 0, 255).astype(np.uint8), hg)
    G.earth(c, bb=B, sun=xyz(c.lon + (60 if i < len(f) / 2 else -60), c.lat + 10), sunk=.28, relief=relief, haze=.7, night=0, world=.82, steps=110, tint=(1, 1, 1)); return T[i]
# ── ground pictures ──
@lru_cache(2)
def pic(n): return cv2.imread(f"{DATA}/x/{n}.jpg" if ":" not in n else hazes()[int(n[5:])])[..., ::-1]
PHOTO = """#version 330
in vec2 q; out vec4 o; uniform sampler2D t,msk; uniform vec4 v; uniform float dim,scrim,lod,wav,tm; uniform vec2 drift; uniform vec3 tone;
float hs(vec2 p){p=fract(p*vec2(.1031,.1030)); p+=dot(p,p.yx+33.33); return fract((p.x+p.y)*p.x);}
float ns(vec2 p){vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(hs(i),hs(i+vec2(1,0)),f.x),mix(hs(i+vec2(0,1)),hs(i+vec2(1,1)),f.x),f.y)-.5;}
vec3 T(vec2 u){return textureLod(t,u,lod).rgb;}
void main(){ vec2 p=vec2(q.x*.5+.5,.5-q.y*.5), sz=vec2(textureSize(t,0))/exp2(floor(lod+.001)); vec2 u=v.xy+p*v.zw; float gl=1.; if(wav>0.){ vec2 S=vec2(textureSize(t,0)); u-=texture(msk,u).g*drift*tm/S; float k=texture(msk,u).r; vec2 z=u*S; vec2 r=vec2(z.x*.80+z.y*.60,-z.x*.60+z.y*.80); float a=ns(vec2(r.x/9.,r.y/26.)+vec2(tm*1.5,tm*.2)),b=ns(vec2(r.x/23.,r.y/60.)+vec2(tm*.9,-tm*.15)),e=ns(vec2(r.x/4.5,r.y/11.)+vec2(tm*2.4,tm*.4)); u+=k*wav*vec2(a+b,b-e)*1.5/S; gl=1.+k*wav*(.16*a+.13*b+.12*e); }
 vec2 x=u*sz-.5, f=fract(x), b=(floor(x)+.5)/sz, d=1./sz; vec3 c;
 if(lod>.8) c=textureLod(t,u,lod).rgb; else { vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2,m=w2/w; vec2 A=b-d,B=b+m*d,C=b+2.*d; c=(T(vec2(B.x,A.y))*w.x*w0.y+T(vec2(A.x,B.y))*w0.x*w.y+T(B)*w.x*w.y+T(vec2(C.x,B.y))*w3.x*w.y+T(vec2(B.x,C.y))*w.x*w3.y)/(w.x*w0.y+w0.x*w.y+w.x*w.y+w3.x*w.y+w.x*w3.y); }
 float a=min((1.-clamp(p.x/.75,0.,1.))*(1.-clamp(p.y/.55,0.,1.))*1.35,.9); a=pow(a,.8)+.55*clamp((p.y-.86)/.14,0.,1.); o=vec4(pow(clamp(c,0.,1.),vec3(2.2))*dim*tone*gl*(1.-scrim*a),0.); }"""
G.pf = G.c.program(vertex_shader=VS, fragment_shader=PHOTO); G.va[G.pf] = G.c.simple_vertex_array(G.pf, G.q, "p"); G.picname = None
def inside(n, *m):
    """keep both ends of a move on the photograph: outside it there is nothing to show"""
    h, w = pic(n).shape[:2]; k = w / h * 9 / 16; o = []
    for x, y, v in (m[:3], m[3:6]): v = min(v, .998, .998 / k); o += [float(np.clip(x, v / 2 + .001, .999 - v / 2)), float(np.clip(y, v * k / 2 + .001, .999 - v * k / 2)), v]
    return o
def photo(n, x0, y0, w0, x1, y1, w1, u, dim=1.0, tone=(1, 1, 1), scrim=.55, live=None):
    """a slow, sub-pixel move over one photograph, on the graphics chip: centre and width, as parts of the picture. The top left is shaded a little, for the words"""
    x0, y0, w0, x1, y1, w1 = inside(n, x0, y0, w0, x1, y1, w1)
    if G.picname != n: a = pic(n); G.texture("pic", a, mip=True); G.picname = n
    h, w = pic(n).shape[:2]; vw = float(np.exp(mix(np.log(w0), np.log(w1), u))); vh = vw * w / h * 9 / 16; x = mix(x0, x1, u) - vw / 2; y = mix(y0, y1, u) - vh / 2; G.begin(); G.T["pic"].use(0)
    if live: G.texture("msk%s" % n, living(n)) if "msk%s" % n not in G.T else None; G.T["msk%s" % n].use(1)
    G.set(G.pf, t=0, msk=1, wav=float(live[1] if live else 0), tm=float(live[0] if live else 0), drift=live[2] if live else (0, 0), v=(x, y, vw, vh), dim=float(dim), scrim=float(scrim), tone=tone, lod=float(max(0, np.log2(vw * w / G.W)))); G.va[G.pf].render(M.TRIANGLE_STRIP)
def where_(n, x0, y0, w0, x1, y1, w1, u):
    x0, y0, w0, x1, y1, w1 = inside(n, x0, y0, w0, x1, y1, w1); h, w = pic(n).shape[:2]; v = np.exp(mix(np.log(w0), np.log(w1), u)); return lambda x, y: ((x - mix(x0, x1, u)) / v * 2560 + 1280, (y - mix(y0, y1, u)) * h / w / v * 2560 + 720)
def shot(n, a, z, t, *m, **k): photo(n, *m, float(np.clip((t - a) / (z - a), 0, 1.0)), **k); return G.end(bloom=.22, th=.97, vig=.16, sat=1.08, con=.18)
@lru_cache(None)
def gpic(k, g, lights):
    B = WB[k]; w = min(world(k + "_bm").shape[1], 4400); h = int(w * world(k + "_bm").shape[0] / world(k + "_bm").shape[1]); a = tone(cutout(k + "_bm", B, w, h), B); n = np.clip(cutout(k + "_nt", B, w, h) - 26, 0, 255); return np.clip(a * g + n.max(2, keepdims=True) * np.array((1.0, .74, .42)) * lights, 0, 255).astype(np.uint8)
def base(k, c, g=.55, lights=0.0, **q_):
    n = f"g{k}{g}{lights}"
    if G.satname != n: G.satellite(n, gpic(k, g, lights))
    q = dict(bb=WB[k], relief=0, sunk=0, haze=.6, world=float(g) ** 2.2, night=0, steps=2, tint=(1, 1, 1)); q.update(q_); G.earth(c, **q)
# ── the whole ocean. Longitudes are turned by 180 degrees here, so the join falls on Greenwich and never in the Pacific ──
tw = lambda lo: (np.asarray(lo, float) % 360) - 180
def px(lo, la, h=0.0): return xyz(tw(lo), la, h)
@lru_cache(None)
def sst(): return np.load(f"{DATA}/x/sst.npy", mmap_mode="r"), np.array([(np.datetime64(t) - np.datetime64("2026-01-01")).astype(int) for t in np.load(f"{DATA}/x/sst_t.npy")], float) * 24.
@lru_cache(None)
def shore():
    """1 at sea, with a soft coast, and the land"""
    a = sst()[0][0]; k = (a > -128).astype(np.float32); w, h = 2880, 1440; k = np.clip(cv2.resize(k, (w, h), interpolation=cv2.INTER_CUBIC) * 1.7 - .55, 0, 1)[..., None]; d = np.roll(tone(cutout("wide_bm", WB["wide"], w, h), WB["wide"], .92), w // 2, 1); n = np.roll(np.clip(cutout("wide_nt", WB["wide"], w, h) - 30, 0, 255), w // 2, 1).max(2, keepdims=True) * np.array((.8, .56, .32)); return k, (d + n).astype(np.float32)
def fill(a):
    """spread the sea's values a little way under the coast, so there is no dark rim"""
    k = (a > -128).astype(np.float32); f = np.where(k > 0, a, 0).astype(np.float32) / 10; return cv2.GaussianBlur(f, (0, 0), 1.3) / np.maximum(cv2.GaussianBlur(k, (0, 0), 1.3), .04)
@lru_cache(8)
def _ss(i): return fill(sst()[0][i])
def anom(h): A, T = sst(); i = int(np.clip(np.searchsorted(T, h, "right") - 1, 0, len(T) - 2)); u = float(np.clip((h - T[i]) / (T[i + 1] - T[i]), 0, 1)); return _ss(i) * (1 - u) + _ss(i + 1) * u
def lut(st, lo, hi): x = np.linspace(lo, hi, 1024); return np.stack([np.interp(x, [q[0] for q in st], [q[1][i] for q in st]) for i in range(3)], -1).astype(np.float32), lo, hi
AN = lut([(-3, (36, 96, 214)), (-1.5, (30, 92, 190)), (-.5, (20, 74, 142)), (.4, (24, 70, 132)), (1.2, (112, 66, 112)), (2.0, (196, 62, 62)), (3.0, (222, 82, 40)), (4.2, (238, 126, 46)), (5.6, (246, 172, 76)), (7, (252, 206, 130))], -4, 7)
AB = lut([(8, (10, 24, 66)), (18, (12, 56, 116)), (23, (16, 104, 150)), (26, (40, 150, 160)), (27.6, (190, 150, 90)), (28.8, (255, 140, 56)), (30.2, (255, 206, 120)), (32, (255, 240, 200))], 6, 32)
HT = lut([(-.20, (36, 70, 190)), (-.08, (24, 70, 150)), (0, (20, 82, 140)), (.05, (28, 134, 160)), (.10, (90, 205, 190)), (.17, (236, 176, 84)), (.32, (240, 110, 50)), (.5, (240, 80, 60))], -.3, .5)
def sea(key, f, L, c, hgt=None, relief=0, dim=1.0, **k_):
    """a whole-Earth field of the sea as colour, and as height if asked"""
    if G.satname != key:
        t, lo, hi = L
        if "shore" not in G.kept: k, d = shore(); G.kept["shore"] = G.c.texture((2880, 1440), 4, np.ascontiguousarray(np.concatenate([np.clip(d, 0, 255), k * 255], -1).astype(np.uint8)).tobytes(), alignment=1); G.kept["shore"].repeat_x = True; G.kept["shore"].repeat_y = False
        o = G.texture("fld", f.astype(np.float32)[..., None], mip=False, wrap=True); lt = keep("lut%g%g" % (lo, hi), np.clip(t, 0, 255).astype(np.uint8)[None]); lt.repeat_x = False; o.use(0); G.kept["shore"].use(1); lt.use(2); paint(G.p2, 3200, 1440, f=0, kd=1, lt=2, lo=float(lo), hi=float(hi), dim=float(dim)); height(None if hgt is None else wrap(hgt)); G.satname = key
    q = dict(bb=(-200, -90, 200, 90), relief=relief, sunk=.55 if relief else 0, sun=xyz(c.lon - 50, 24), haze=.85, world=0, night=0, steps=160 if relief else 2, tint=(.7, .82, 1.15)); q.update(k_); G.earth(c, **q)
@lru_cache(None)
def sla(): z = np.load(f"{DATA}/misc/sla.npz"); a = np.nan_to_num(z["a"].astype(np.float32)); return np.stack([cv2.GaussianBlur(gaussian_filter1d(x, 3, axis=1), (0, 0), 1.4) for x in gaussian_filter1d(a, 1.0, axis=0)]), np.array([(np.datetime64(t) - np.datetime64("2026-01-01")).astype(int) for t in z["t"]], float) * 24., z["lat"], z["lon"]
def level(h):
    """sea height against normal on the whole-Earth grid, metres"""
    A, T, la, lo = sla(); i = int(np.clip(np.searchsorted(T, h, "right") - 1, 0, len(T) - 2)); u = float(np.clip((h - T[i]) / (T[i + 1] - T[i]), 0, 1)); a = A[i] * (1 - u) + A[i + 1] * u; a = a - np.median(a); fy = np.clip((25 - np.abs(la)) / 7, 0, 1); a = a * (fy * fy * (3 - 2 * fy))[:, None]; M_ = np.float32([[.25 / .5, 0, (.125 - lo[0]) / .5], [0, -.25 / .5, (89.875 - la[0]) / .5]]); return cv2.warpAffine(a.astype(np.float32), M_, (1440, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
@lru_cache(None)
def seamask(): return cv2.resize((sst()[0][0] > -128).astype(np.float32), (1440, 720))
def equator(c, a, b, g=1.0, h=6., col=(2.4, 1.9, 1.0), turn=True, w=.0016):
    L = np.linspace(a, b, 160); P = (px if turn else xyz)(L, L * 0, h); C = np.tile(np.array((*col, .9 * g)), (159, 1)); G.strips(c, P[:-1], P[1:], C, C, np.full(159, w), np.full(159, w))
# ── wind ──
@lru_cache(None)
def gfs(n, turn):
    z = np.load(f"{DATA}/x/{n}_ax.npz"); return np.load(f"{DATA}/x/{n}{'_turn' if turn else ''}.npy", mmap_mode="r"), (np.array(z["t"], "datetime64[h]") - np.datetime64("2026-01-01T00")).astype(float), z["lat"], z["lon"]
@lru_cache(3)
def air(n, h0, per, secs, num, life, trail, reach, box, turn=True, seed=5, height=10., m=0):
    """paths worked out once and kept on disk, so every worker reads the same ones"""
    import hashlib; key = hashlib.md5(repr((n, round(h0, 2), round(per, 4), round(secs, 2), num, life, trail, reach, box, turn, seed, m, height)).encode()).hexdigest()[:12]; d = f"{DATA}/air/{key}"
    if not os.path.exists(d + "/ok"):
        os.makedirs(d, exist_ok=True); f, T, la, lo = gfs(n, turn); i, j = np.searchsorted(T, [h0 - 30, h0 + secs * per + 30]); i = max(i - 1, 0); s = np.stack([[cv2.GaussianBlur(x.astype(np.float32), (0, 0), .8) for x in q] for q in f[i:j + 1, m:m + 2]]); A = Air(s[:, 0], s[:, 1], la, lo, T[i:j + 1], lambda k: h0 + max(k, -200) / 60 * per, int(secs * 60) + 60, n=num, life=life, trail=trail, reach=reach, box=box, seed=seed, height=height)
        A.X = xyz(A.P[..., 0], A.P[..., 1], height).astype(np.float32)
        for k in ("P", "V", "A", "age", "X"): np.save(f"{d}/{k}{os.getpid()}.npy", getattr(A, k)); os.replace(f"{d}/{k}{os.getpid()}.npy", f"{d}/{k}.npy")
        open(d + "/ok", "w").close()
    A = Air.__new__(Air); A.trail, A.life, A.h = trail, life, height
    for k in ("P", "V", "A", "age", "X"): setattr(A, k, np.load(f"{d}/{k}.npy", mmap_mode="r"))
    A.F = len(A.P); return A
EAST, WEST = ramp([(40, 90, 200), (70, 170, 255), (190, 235, 255)]), ramp([(190, 90, 30), (255, 176, 70), (255, 240, 200)])
def flow(A, c, k, gain=1.0, width=.0022, floor=1.5, full=13., cols=(EAST, WEST), band=None):
    """the air, blue where it blows towards the west as it should, gold where it goes the wrong way"""
    k = int(k) + A.trail + 1; T = A.trail; i = slice(k - T, k + 1, 2); X, v, g_, B = (np.asarray(x[i]) for x in (A.X, A.V, A.age, A.A)); e = np.asarray(A.P[k - 8]); P = np.asarray(A.P[k]); n = len(X); f = (np.arange(n, dtype=np.float32) / (n - 1))[:, None]; q = np.clip((v - floor) / (full - floor), 0, 1); dx = P[:, 0] - e[:, 0]; w_ = np.clip(dx / (np.hypot(dx, P[:, 1] - e[:, 1]) + 1e-6) * 1.6 + .2, 0, 1)
    if band is not None: w_ = w_ * np.clip((band - np.abs(P[:, 1])) / 2.5, 0, 1)
    a = (f ** 1.7 * B * (q ** 1.2 + .02) * gain * (1 + .9 * w_[None])).astype(np.float32); y, x = np.nonzero((g_[1:] > g_[:-1]) & (a[1:] > .004)); Lq = np.linspace(0, 1, 256); c0, c1 = cols[0](Lq).astype(np.float32), cols[1](Lq).astype(np.float32); w = (width * (.35 + .65 * f) * (.55 + .9 * q)).astype(np.float32)
    def end_(yy): z = (q[yy, x] * 255).astype(np.uint8); u = w_[x][:, None]; return X[yy, x], np.concatenate([c0[z] * (1 - u) + c1[z] * u, a[yy, x][:, None]], 1), w[yy, x]
    (Xa, Ca, wa), (Xb, Cb, wb) = end_(y), end_(y + 1); G.strips(c, Xa, Xb, Ca, Cb, wa, wb)
# ── stations ──
_z = np.load(f"{DATA}/misc/daily.npz")["a"]; DY = np.where(_z < -9000, np.nan, _z).astype(np.float32) / 10; ST = json.load(open(f"{DATA}/misc/daily.json")); LA = np.array([s[2] for s in ST]); LO = np.array([s[3] for s in ST]); CC = np.array([s[0][:2] for s in ST])
def dn(m, d): return int((np.datetime64(f"2026-{m:02d}-{d:02d}") - np.datetime64("2026-01-01")).astype(int))
TC = [(5, (80, 130, 255)), (15, (80, 200, 235)), (22, (130, 225, 160)), (28, (250, 215, 100)), (34, (255, 140, 55)), (39, (255, 60, 60)), (43, (255, 80, 170))]
def tcol(v, R_=TC): x = [q[0] for q in R_]; return np.stack([np.interp(v, x, [q[1][i] for q in R_]) for i in range(3)], -1)
def quiet(c, X): xy, _ = spots(c, X); d = np.maximum(xy[:, 0] - 1230, xy[:, 1] - 235); return .10 + .90 * ease(d / 130 + .5)
def dots(c, X, v, size, glow=1.8, R_=TC): k = np.isfinite(v); o = np.argsort(v[k]); f = quiet(c, X[k])[:, None]; G.points(c, X[k][o], np.concatenate([lin(tcol(v[k], R_)) * glow * f, np.full((k.sum(), 1), .95) * f], 1)[o], size)
def corners(c, X):
    """nothing glows behind the words: top left, and the date top right"""
    xy, _ = spots(c, X); d = np.maximum(1950 - xy[:, 0], xy[:, 1] - 175); return (quiet(c, X) * (.06 + .94 * ease(d / 110 + .5)))[:, None]
def big(im, t, a, z, x, y, txt, sub="", s=230, col=IVORY, an="l", gap=None):
    rise(im, t, a, z, x, y, txt, "d", s, col, an)
    if sub: rise(im, t, a + .3, z, x + (8 if an == "l" else 0), y + (gap or s * 1.22), sub, "s", 42, IVORY, an, by=12)
def date(im, t, a, h, txt=None): text(im, 2488, 72, txt or day(h), "d", 66, IVORY, fade(t, a), "r")
E9 = 999
# ═════════════ scenes ═════════════
# ── the opening: the cover's view, then one fall to the desert ──
HZ = "14 October, a picture every ten minutes: Himawari-9, Japan Meteorological Agency, via NOAA"; SM = ". Ships set moving, faster than life"
W3 = (-88, -32, -64, -18); WW = (-68.5, -23.6, -67.3, -22.6); H_SNOW = cue("hook1", "snowed")
@lru_cache(None)
def terrain():
    z = np.load(f"{DATA}/misc/dem_ata.npz"); d = z["dem"].astype(np.float32); n = 256 * 2 ** int(z["z"]); w, h = 2400, 2000; lo = WW[0] + (np.arange(w) + .5) / w * (WW[2] - WW[0]); la = WW[3] - (np.arange(h) + .5) / h * (WW[3] - WW[1]); X, Y = np.meshgrid((lo + 180) / 360 * n - int(z["ox"]) - .5, (1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n - int(z["oy"]) - .5); return cv2.GaussianBlur(cv2.remap(d, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), (0, 0), .9) - 2250
@lru_cache(None)
def around():
    """the wider desert, its colour brought to that of the close picture"""
    b = W3; a = world("ata_bm").astype(np.float32); a = np.concatenate([np.zeros_like(a), a], 1); h, w = a.shape[:2]; x0, x1 = [int((l - b[0]) / (b[2] - b[0]) * w) for l in (WW[0], WW[2])]; y0, y1 = [int((b[3] - l) / (b[3] - b[1]) * h) for l in (WW[3], WW[1])]; d = cv2.resize(pic("wide_dry"), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32); g = d.mean((0, 1)) / a[y0:y1, x0:x1].mean((0, 1)); f = anom(stamp("12150000")).astype(np.float32); lo = b[0] + (np.arange(w) + .5) / w * (b[2] - b[0]); la = b[3] - (np.arange(h) + .5) / h * (b[3] - b[1]); q = f.shape[1] / 360; X, Y = np.meshgrid(((lo % 360) * q - .5).astype(np.float32), ((90 - la) * q - .5).astype(np.float32)); v = cv2.remap(f, X, Y, cv2.INTER_CUBIC); L_, l0, l1 = AN; hot = L_[np.clip((v - l0) / (l1 - l0) * 1023, 0, 1023).astype(int)] * .8
    k = (a.max(2) < 34).astype(np.uint8); n_, Lb, st, _ = cv2.connectedComponentsWithStats(k); k = (Lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8); k[:, int(w * .78):] = 0; sea_ = cv2.GaussianBlur(cv2.dilate(k, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]; a = a * (g * (1 - sea_)) + hot * sea_; return np.clip(a, 0, 255).astype(np.uint8)
def snowland(c, wipe=-.9, relief=1.5):
    """the real pictures of 5 and 20 August laid over the real mountains"""
    if "sat3" not in G.T: G.texture("sat3", around())
    if G.satname != "snowland": G.satellite("snowland", pic("wide_snow"), terrain() / 12000.); G.texture("sat2", pic("wide_dry"))
    G.T["sat3"].use(6); G.set(G.pe, sat3=6, bb3=W3, near3=1.0)
    G.earth(c, bb=WW, relief=relief, sunk=.75, expo=.9, sun=xyz(c.lon - 14, 24), haze=.55, world=.5, steps=220 if c.dist < 200 else 90, tint=(1, .9, .85), wipe=wipe); G.set(G.pe, near3=0.0)
def done(cr): im = G.end(bloom=.22, th=.97, vig=.14, sat=1.08, con=.18); credit(im, cr); return im
def fall(t):
    """the desert stays the target, and the view closes on it as the height drops"""
    c = path([(-3, 0, 0, 10400, 4, -14, 36, .42, .0), (.30, 0, 0, 9600, 4, -12, 36, .40, .0), (2.05, 0, 0, 86, 34, 14, 36, 0, 0), (3.4, 0, 0, 58, 42, 34, 36, 0, 0), (6.5, 0, 0, 38, 48, 54, 36, 0, 0)], .30)(t); w = float(np.clip((c.dist - 60) / 9500, 0, 1.1)); k = c.key; w = w ** 1.55; return mix(-67.86, -124, w), mix(-23.10, 6, w), k[2:], c.shift
def h_snow(t):
    lo, la, k, sh = fall(t); D_ = np.log(k[0]); near = float(ease((np.log(1750) - D_) / .7)); im = None
    if near < 1:
        c = Cam(tw(lo), la, *k, shift=sh); A = air("trades", stamp("11080000"), 5., 6.0, 15000, 230, 90, 1750., (-100, 130, -62, 62), True, 5, 10.); sea("th12150000", anom(stamp("12150000")), AN, c, dim=.8, haze=1.1); flow(A, c, 200 + t * 60, gain=1.1 * float(ease((D_ - np.log(900)) / 1.1)), width=.0026, band=9.); coast(c, .42 * (1 - near), 0, True); im = G.end(bloom=.95, th=.45, vig=.14, sat=1.15)
    if near > 0:
        c = Cam(lo, la, *k, shift=sh); snowland(c, wipe=float(mix(1.12, -.12, ease((t - H_SNOW + .05) / 1.15))) if t > H_SNOW - .1 else 9.); b = G.end(bloom=.22, th=.97, vig=.14, sat=1.08, con=.18); im = b if im is None else cv2.addWeighted(b, near, im, 1 - near, 0)
    u = float(ease((t - 1.5) / .8)) * .55
    if u > 0: q = np.clip(1 - np.linspace(0, 1, H // 8)[:, None] / .42, 0, 1) * np.clip(1 - np.linspace(0, 1, W // 8)[None] / .62, 0, 1); q = cv2.resize((1 - u * q ** .6).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); im = (im * q[..., None]).astype(np.uint8)
    rise(im, t, -.6, 1.35, 72, 80, "2026", "d", 350, GOLD); big(im, t, H_SNOW + .15, E9, 72, 90, "Snow", "Atacama Desert, Chile, 20 August", 270); credit(im, WG + ". " + SS if near < .5 else CS + ". Heights: NASA SRTM"); return im
@lru_cache(None)
def ships():
    """every ship lying off Panama, lifted from the picture, and the water without them"""
    a = pic("panama").astype(np.float32); h, w = a.shape[:2]; bg = cv2.resize(cv2.medianBlur(cv2.resize(pic("panama"), (w // 2, h // 2), interpolation=cv2.INTER_AREA), 31), (w, h)).astype(np.float32); d = np.abs(a - bg).max(2); br = cv2.GaussianBlur(a.min(2), (0, 0), 4); r, g, b = [cv2.GaussianBlur(a[..., i], (0, 0), 6) for i in range(3)]
    bad = cv2.dilate(cv2.morphologyEx((br > 115).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) | ((g > b * 1.12) & (g > r)).astype(np.uint8), np.ones((41, 41), np.uint8)); m = cv2.morphologyEx(((d > 34) & (bad == 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, L, st, _ = cv2.connectedComponentsWithStats(m); out_, plate = [], pic("panama").copy(); rng = np.random.default_rng(3)
    for i in range(1, n):
        if not 40 <= st[i, 4] <= 1800: continue
        P = np.argwhere(L == i)[:, ::-1].astype(np.float32); (x, y), (p, q), _a = cv2.minAreaRect(P); l, s_ = max(p, q), min(p, q)
        if l < 14 or l / max(s_, 1) < 2 or x < 1000 or not 60 < y < h - 60 or x > w - 60: continue
        R = 40; x0, y0 = int(x) - R, int(y) - R; k = (L[y0:y0 + 2 * R, x0:x0 + 2 * R] == i).astype(np.uint8); al = np.clip(cv2.GaussianBlur(cv2.dilate(k, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .9) * 1.25, 0, 1); src = a[y0:y0 + 2 * R, x0:x0 + 2 * R].copy(); v, e = np.linalg.eigh(np.cov((P - P.mean(0)).T)); ax = float(np.degrees(np.arctan2(e[1, 1], e[0, 1])))
        z = np.s_[y0:y0 + 2 * R, x0:x0 + 2 * R]; hole = cv2.dilate(k, np.ones((9, 9), np.uint8)); f = cv2.inpaint(plate[z], hole, 4, cv2.INPAINT_TELEA).astype(np.float32); f += (hole[..., None] * cv2.GaussianBlur(rng.normal(0, 5, (2 * R, 2 * R)).astype(np.float32), (0, 0), .8)[..., None]); plate[z] = np.clip(f, 0, 255); out_.append((x - x0, y - y0, x, y, l, ax, src, al, float(rng.uniform(0, 6.3))))
    return plate, out_
SAIL = np.array([(2226, 1106), (2170, 1130), (2085, 1118), (2000, 1050), (1900, 950), (1790, 850), (1670, 760), (1540, 690), (1400, 610)], float)
@lru_cache(None)
def lane(): u = np.linspace(0, len(SAIL) - 1, 900); return np.stack([gaussian_filter1d(np.interp(u, range(len(SAIL)), SAIL[:, i]), 55, mode="nearest") for i in (0, 1)], 1)
def fleet(s):
    """the same picture s seconds on: the anchored ships swing, the moving ones move, and one leaves the queue"""
    plate, S = ships(); im = plate.astype(np.float32); Q = lane(); D_ = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]; j = int(np.argmin([np.hypot(q[2] - SAIL[0, 0], q[3] - SAIL[0, 1]) for q in S])); go = 78 * s * float(ease(s / 1.6)) + 6
    def at(d): x, y = [np.interp(d, D_, Q[:, i]) for i in (0, 1)]; x1, y1 = [np.interp(d + 9, D_, Q[:, i]) for i in (0, 1)]; return x, y, np.degrees(np.arctan2(y1 - y, x1 - x))
    def wake(x, y, an, l, g):
        c, n = np.cos(np.radians(an)), np.sin(np.radians(an)); R = 150; x0, y0 = int(x) - R, int(y) - R
        if x0 < 0 or y0 < 0 or x0 + 2 * R > im.shape[1] or y0 + 2 * R > im.shape[0]: return
        yy, xx = np.mgrid[:2 * R, :2 * R].astype(np.float32); dx, dy = xx + x0 - x, yy + y0 - y; b = -(dx * c + dy * n) - l * .42; q = -dx * n + dy * c; k = np.clip(b / 6, 0, 1); a_ = k * (np.exp(-(q / (2.2 + b * .035).clip(1)) ** 2) * np.exp(-b.clip(0) / 48) * .55 + (np.exp(-((np.abs(q) - 2 - b * .20) / 2.2) ** 2)) * np.exp(-b.clip(0) / 38) * .20) * g; z = np.s_[y0:y0 + 2 * R, x0:x0 + 2 * R]; im[z] += (np.array((205, 222, 226), np.float32) - im[z]) * a_[..., None]
    for i, (cx, cy, x, y, l, ax, src, al, ph) in enumerate(S):
        if i == j: x, y, an = at(go); turn = an - (ax + 180 if abs((an - ax + 180) % 360 - 180) > 90 else ax); wake(x, y, an, l, float(ease(s / 1.8)))
        else: turn = 1.6 * np.sin(s * .8 + ph); x += .8 * np.sin(s * .6 + ph * 2); y += .8 * np.cos(s * .5 + ph)
        R = 40; x0, y0 = int(np.floor(x)) - R, int(np.floor(y)) - R; M_ = cv2.getRotationMatrix2D((cx, cy), -turn, 1.0); M_[:, 2] += (x - x0 - cx, y - y0 - cy); A_ = cv2.warpAffine(al, M_, (2 * R, 2 * R), flags=cv2.INTER_CUBIC).clip(0, 1)[..., None]; B_ = cv2.warpAffine(src, M_, (2 * R, 2 * R), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); z = np.s_[y0:y0 + 2 * R, x0:x0 + 2 * R]; im[z] = im[z] * (1 - A_) + B_ * A_
    G.texture("pic", np.clip(im, 0, 255).astype(np.uint8), mip=True); G.picname = "panama"; return at(go)[:2]
@lru_cache(None)
def living(n):
    """where the water is, and where the cloud is, both soft at the edge"""
    a = cv2.resize(pic(n), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32); r, g, b = [cv2.GaussianBlur(a[..., i], (0, 0), 1.5) for i in range(3)]; lum = np.minimum(np.minimum(r, g), b); cl = ((lum > 120) & (np.maximum(np.maximum(r, g), b) - lum < 60)).astype(np.uint8); cl = cv2.morphologyEx(cl, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); gr = ((g > b * 1.10) & (g > r * .95) & (g < 150)).astype(np.uint8); gr = cv2.morphologyEx(gr, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); solid = cv2.dilate(gr | cl, np.ones((9, 9), np.uint8)) | (lum > 105).astype(np.uint8)
    wa = cv2.GaussianBlur(1 - solid.astype(np.float32), (0, 0), 3); land_ = cv2.GaussianBlur(cv2.dilate(gr, np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 8); c = cv2.GaussianBlur(cv2.dilate(cl, np.ones((45, 45), np.uint8)).astype(np.float32), (0, 0), 16) * (1 - land_); return np.clip(np.stack([wa, c], -1) * 255, 0, 255).astype(np.uint8)
def h_ship(t):
    a, z = b0("hook2") - .2, b0("hook3") - .25; s = t - a; k = cue("hook2", "five|5|$5") - .1; x, y = fleet(s); u = float(out(np.clip(s / 2.6, 0, 1))); v = float(ease(s / (z - a))); X, Y = (x + 40) / 3400, (y - 10) / 2374; w = float(np.exp(mix(np.log(.95), np.log(.36), u))) * (1 - .22 * v); im = shot("panama", 0, 1, 0, *[mix(.55, X - .03, u), mix(.48, Y, u), w] * 2, live=(s, 1.0, (9., 5.)), dim=1.45); big(im, t, k, E9, 72, 90, "$5.3 million", "to jump the queue for the Panama Canal", 210, GOLD); credit(im, CS + SM); return im
@lru_cache(None)
def hazes(): return sorted(glob.glob(f"{DATA}/dl/haze/haze/c_*.webp"))
def hazed(t, a, i0, every=5): return min(i0 + max(0, int((t - a) * 60 + 1e-4) // every), len(hazes()) - 1)
def h_smoke(t):
    """one real day, a picture every ten minutes from dawn"""
    a, z = b0("hook3") - .25, cue("hook3", "december") - .5; m = (.55, .50, .96, .40, .47, .66); im = shot(f"haze:{hazed(t, a, 1, 6)}", a, z + .1, t, *m, tone=(1.10, 1.0, .90), dim=1.06, scrim=.45); k = cue("hook3", "schools") - .5; q = float(np.clip((t - a) / (z + .1 - a), 0, 1)); x, y = where_(f"haze:{hazed(t, a, 1, 6)}", *m, q)((101.69 - 98) / 22, (8 - 3.14) / 14); f = fade(t, k - .7)
    r_ = im.shape[0] / 1440; cv2.circle(im, (int(x * r_ * 16), int(y * r_ * 16)), int(13 * r_ * 16), tuple(int(v * f + 60 * (1 - f)) for v in GOLD), max(1, int(4 * r_)), cv2.LINE_AA, 4) if f > .02 else None; text(im, x + 30, y - 30, "Kuala Lumpur", "d", 64, IVORY, f, shadow=1.6); big(im, t, k, E9, 72, 90, "Schools shut", "", 200); credit(im, HZ); return im
def eqline(im, c, lon, a, turn=False, name="The Equator"):
    (x, y), ok = spots(c, (px if turn else xyz)(lon, .0, 8)); text(im, x, y + 14, name, "s", 34, GOLD, a if ok else 0, "m")
def h_kaani(t):
    a, z = cue("hook3", "december") - .5, b0("hook4") - .25; h = play("kaani", stamp("12080000"), a, t, 3); k = cue("hook3", "hit") - .3; c = path([(a - 1, 80, .5, 2900, 18, 0, 34, 0, 0), (k, 78, 1.2, 2300, 24, 0, 34, 0, 0), (z + 1, 75.5, 2.2, 1800, 30, -4, 34, 0, 0)], .9)(t); cloud("kaani", c, h); equator(c, 60, 100, 1, 34, turn=False); coast(c, 0.45, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, IND_, fade(t, a + .2), False); eqline(im, c, 86.5, fade(t, a + .3)); big(im, t, a + .5, k - .1, 72, 90, "90 miles", "from the Equator. No cyclone has ever come closer", 210); big(im, t, k, E9, 72, 90, "1878", "the last time a cyclone hit the Maldives", 240, GOLD); credit(im, IO); return im
def h_four(t):
    """the four again, a second or so each, every one of them moving"""
    a = b0("hook4") - .25; C = [a, cue("hook4", "canal") - .3, cue("hook4", "school") - .3, cue("hook4", "island") - .3]; i = max(k for k, x in enumerate(C) if t >= x); e = (C + [cue("hook4", "thousands") - .6])[i + 1]; u = (t - C[i]) / (e - C[i]); v = float(out(np.clip(u, 0, 1)))
    if i == 0: snowland(Cam(mix(-67.92, -67.80, v), -23.08, mix(56, 34, v), mix(38, 48, v), mix(14, 44, v), 36)); return done(CS + ". Heights: NASA SRTM")
    if i == 1: G.picname = None; x, y = fleet(3.2 + t - C[i]); im = shot("panama", 0, 1, v, x / 3400 + .02, y / 2374 + .02, .46, x / 3400, y / 2374, .26, scrim=.2, live=(t - C[i], 1.0, (9., 5.)), dim=1.45)
    if i == 2: im = shot(f"haze:{hazed(t, C[i], 34)}", 0, 1, v, .52, .58, .74, .50, .60, .54, scrim=.2, tone=(1.10, 1.0, .90), dim=1.06)
    if i == 3: im = shot("laamu", 0, 1, v, .62, .52, .95, .74, .52, .50, scrim=.2, live=(t - C[i], 1.0, (26., 10.)), dim=1.4)
    credit(im, HZ if i == 2 else CS + (SM if i == 1 else "")); return im
def h_empty(t):
    a, z = cue("hook4", "thousands") - .6, Z_("hook"); k = cue("hook4", "empty") - .4; h = play("gm1", stamp("04030000"), a, t, 3); c = path([(a - 1, tw(262), 6, 13500, 0, 0, 32, 0, 0), (k, tw(212), 4, 11000, 4, 0, 32, 0, 0), (z + 1, tw(188), 0, 5600, 14, 0, 32, 0, 0)], 1.2)(t); cloud("gm1", c, h, relief=2.4); coast(c, 0.5, 0, True); im = G.end(bloom=.65, th=.6, vig=.18); e = cue("hook4", "pull") - .1; text(im, 1280, 470, "The world, 2026", "d", 270, IVORY, fade(t, e, z + .2, .5), "m"); text(im, 1280, 800, "Your weather, wrapped", "d", 100, IVORY, fade(t, e + .35, z + .2, .5), "m"); credit(im, GM); return im
def jan(): z = np.load(f"{DATA}/misc/sstjan.npz")["a"].astype(np.float32); k = np.isfinite(z).astype(np.float32); f = np.nan_to_num(z); return cv2.GaussianBlur(f, (0, 0), 1.3) / np.maximum(cv2.GaussianBlur(k, (0, 0), 1.3), .04)
@lru_cache(None)
def warmsea(): f = jan(); s = np.clip((cv2.GaussianBlur(f, (0, 0), 9) - 24.0) / 6.2, 0, 1) ** 1.5; lon = (np.arange(1440) + .5) / 4; e = np.clip(np.minimum(lon - 118, 285 - lon) / 14, 0, 1); la = 90 - (np.arange(720) + .5) / 4; e = e[None] * np.clip((24 - np.abs(la)) / 14, 0, 1)[:, None]; return f, (s * e * (3 - 2 * e) * e * (cv2.GaussianBlur(seamask(), (0, 0), 5))).astype(np.float32)
def trade(t):
    a, z = S_("trade"), Z_("trade"); k2, k3 = b0("trade2") - .3, b0("trade3") - .3; f, hg = warmsea(); w = float(ease((t - k2) / 2.4)); r = float(ease((t - k3) / 3.0)); c = path([(a - 1, tw(252), 9, 9800, 6, 0, 33, 0, 0), (k2, tw(222), 5, 7600, 16, 0, 33, 0, 0), (k3, tw(182), 3, 7000, 30, -8, 33, 0, -.05), (z + 1, tw(196), -7, 6200, 54, -16, 34, 0, -.12)], 1.6)(t)
    g = anom(stamp("01150000")); sea(("jan" if w > .999 else f"jan{w:.3f}") + ("up" if r > 0 else ""), f if w > .999 else f * w + 17.0 * (1 - w), AB, c, hg if r > 0 else None, relief=46 * r, dim=.80); A = air("trades", stamp("01080000"), 5., z - a + 1, 9000, 170, 44, 1750., (-62, 104, -22, 26), True, 5, 10. if r <= 0 else 60.); flow(A, c, (t - a) * 60, gain=.95 * float(ease((t - a + .3) / 1.0)) * (1 - .55 * r), cols=(EAST, EAST), width=.0021)
    coast(c, 0.5, 0, True); im = G.end(bloom=.75, th=.55, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); head(im, t, a + .4, k2 - .1, "Every thread is real wind, January 2026", "The trade winds"); q = cue("trade2", "half") - .4; head(im, t, k2 + .4, q - .1, "The colour is the sea's temperature", "The wind moves the heat"); mark(im, c, tw(150), -1, "+½ metre", "higher than the sea off Peru", fade(t, q, k3 - .1, .5), 190, -300, IVORY, 190, "l", 1); head(im, t, k3 + .5, E9, "Warmer water drawn higher. Not to scale, by a long way", "An ocean on a tilt"); credit(im, SS + ". " + WG); return im
def twin(t):
    a, z = S_("twin"), b0("twin3") - .3; k = b0("twin2") - .3; h = play("twin", stamp("04060000"), a, t, 2); c = path([(a - 1, 153, 1, 4100, 8, 0, 34, 0, 0), (cue("twin1", "sinlaku") + .5, 152, 1.5, 4000, 12, 0, 34, 0, 0), (k + 2, 153, 0.5, 3500, 18, 0, 34, 0, 0), (z + 1, 157, 0, 3300, 24, -6, 34, 0, 0)], 1.2)(t); w = float(ease((t - k - .2) / 1.6)); s = cloud("twin", c, h, relief=3.2, gain=1 - .55 * w); equator(c, 126, 180, 1, 34, turn=False)
    if w > 0: A = air("apr", stamp("04060000") + (k - a) * 5, 5., z - k + 1.5, 9000, 130, 40, 1150., (130, 178, -13, 14), False, 7, 44.); flow(A, c, (t - k) * 60, gain=1.25 * w, width=.0026, floor=2, full=17, band=7.)
    coast(c, 0.5, 0, False); im = G.end(bloom=.7, th=.58, vig=.16); names(im, c, [(142.5, -5.6, "New Guinea"), (134, -20, "Australia"), (122.5, 13, "Philippines")], fade(t, a + .2), False); date(im, t, a + .5, s); eqline(im, c, 166, fade(t, a + .6)); st = (t - a) * 5; f_ = lambda n, T_, L_: float(np.interp(s, [stamp(x) for x in T_], L_)); TT = ("04050000", "04070000", "04090000", "04110000", "04130000")
    mark(im, c, f_("m", TT, MAI[0]), f_("m", TT, MAI[1]), "Maila", "turning clockwise", fade(t, cue("twin1", "myla|maila|mila") - .3, k, .4), 170, 210, IVORY, 120, "l", 14); mark(im, c, f_("s", TT, SIN[0]), f_("s", TT, SIN[1]), "Sinlaku", "turning anticlockwise", fade(t, cue("twin1", "north") - 1.0, k, .4), -330, -90, IVORY, 120, "r", 14); head(im, t, k + .5, E9, "Gold is air going the wrong way", "A wind from the west"); credit(im, HI + ". " + WG); return im
MAI = ((156.5, 156, 155, 154, 152.5), (-8.5, -8.8, -9.5, -10, -10)); SIN = ((157, 156, 154, 151.5, 149), (6, 6, 7.5, 9.9, 11.5))
def twin3(t):
    a, z = b0("twin3") - .3, Z_("twin"); k = cue("twin3", "sinlaku|sin") - .5; e = cue("twin3", "straight") - .8
    if t < k: h = play("twin", stamp("04080600"), a, t, 1); c = path([(a - 1, 155.0, -8.0, 2100, 24, -8, 34, 0, 0), (k + 1, 154.0, -8.8, 1600, 32, 0, 34, 0, 0)], .9)(t); s = cloud("twin", c, h, relief=3.2); coast(c, 0.5, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, [(144, -6.4, "Papua New Guinea"), (160, -9.2, "Solomon Islands")], fade(t, a + .2), False); date(im, t, a, s); big(im, t, a + .4, E9, 72, 90, "Maila", "heading for Papua New Guinea", 190); credit(im, HI); return im
    if t < e: h = stamp("04112330") + max(0, int((t - k) * 60)) // 2 / 24; c = path([(k - 1, 151.2, 9.7, 760, 26, -14, 34, 0, 0), (e + 1, 151.0, 10.0, 330, 40, 10, 34, 0, 0)], .9)(t); s = daylight("sinv", c, h); coast(c, 0.5, 0, False); im = G.end(bloom=.55, th=.8, vig=.16); names(im, c, [(144, -6.4, "Papua New Guinea"), (160, -9.2, "Solomon Islands")], fade(t, a + .2), False); date(im, t, k, s); big(im, t, cue("twin3", "185|hundred|one") - .2, E9, 72, 90, "185 mph", "Super Typhoon Sinlaku, 12 April", 260); credit(im, HI + ". A real picture every two and a half minutes"); return im
    h = stamp("04140500") + max(0, int((t - e) * 60)) // 2 / 24; c = path([(e - 1, 146.2, 15.0, 800, 12, 10, 34, 0, 0), (z + 1, 145.8, 15.0, 560, 26, -6, 34, 0, 0)], .9)(t); s = cloud("sinh", c, h, relief=2.6); coast(c, 0.5, 0, False); im = G.end(bloom=.65, th=.62, vig=.16); names(im, c, [(144, -6.4, "Papua New Guinea"), (160, -9.2, "Solomon Islands")], fade(t, a + .2), False); date(im, t, e, s); mark(im, c, 145.75, 15.19, "Saipan", "and Tinian", fade(t, cue("twin3", "saipan|saïpan|cypan") - .4), 220, -230, IVORY, 130, "l", 16); credit(im, HI); return im
def wave(t):
    a, z = S_("wave"), b0("wave3") - .3; k = b0("wave2") - .3; pe = cue("wave2", "middle") - .3; en = cue("wave2", "six|6") - .3; hh = np.interp(t, [a, k, cue("wave2", "march") - .2, pe + 1.0, en + .6, z + 2], [stamp("02100000"), stamp("03010000"), stamp("03120000"), stamp("05120000"), stamp("05160000"), stamp("05260000")]); f = level(hh); m = seamask(); hg = np.clip(f / .30, 0, 1.0) * cv2.GaussianBlur(m, (0, 0), 1.2); c = path([(a - 1, tw(160), 6, 7400, 26, 6, 34, 0, -.02), (k + 1, tw(170), 0, 7000, 34, 10, 34, 0, -.04), (pe + .5, tw(236), -2, 7400, 32, 8, 34, 0, -.04), (z + 1, tw(268), -6, 6000, 32, 12, 34, 0, -.04)], 1.6)(t)
    sea(f"sla{hh:.2f}", f, HT, c, hg.astype(np.float32), relief=17); flow(air("trades", stamp("02100000"), 60., z - a + 1, 5000, 170, 40, 1750., (-62, 104, -26, 26), True, 4, 40.), c, (t - a) * 60, gain=.50, cols=(EAST, EAST)); coast(c, 0.55, 0, True); im = G.end(bloom=.7, th=.58, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); date(im, t, a + .5, hh); head(im, t, a + .5, k + 2.2, "Sea height, measured from space. Drawn hugely taller", "The water lets go"); s = cue("wave2", "few|inches") - .3; head(im, t, k + 2.6, pe - .1, "Gold is higher than normal", "A wave the width of a country"); mark(im, c, tw(277), -4, "+6 inches", "off Peru by the middle of May", fade(t, en, E9, .5), -230, -330, GOLD, 190, "r", 90); credit(im, "Sea height: Sentinel-6 and other satellites, NOAA. Peru: NASA"); return im
def loop_(t):
    a, z = b0("wave3") - .3, Z_("wave"); hh = float(np.interp(t, [a, z], [stamp("05010000"), stamp("08250000")])); c = path([(a - 1, tw(216), 6, 8800, 10, 0, 33, 0, 0), (z + 1, tw(208), 2, 7400, 20, -6, 33, 0, 0)], 1.5)(t); sea(f"an{hh:.1f}", anom(hh), AN, c); per = (stamp("08250000") - stamp("05010000")) / (z - a); A = air("trades", stamp("05010000"), per, z - a + 1, 8000, 170, 44, 1750., (-62, 104, -20, 22), True, 8, 10.); flow(A, c, (t - a) * 60, gain=.95); coast(c, 0.45, 0, True); im = G.end(bloom=.75, th=.56, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); date(im, t, a + .4, hh); head(im, t, a + .5, cue("wave3", "once") - .3, "Hotter sea, weaker wind. Weaker wind, hotter sea", "It pulls itself along"); head(im, t, cue("wave3", "once") - .1, E9, "Blue threads blow the right way. Gold, the wrong way", "It feeds itself"); credit(im, SS + ", against normal. " + WG); return im
def kouga(t):
    a, z = S_("south"), b0("south2") - .3; k = cue("south1", "rained") - .1; n = "kouga_low" if t < k else "kouga_full"; im = shot(n, a - .3, z + .3, t, .48, .46, .90, .62, .58, .56, dim=1.5); e = cue("south1", "kouga|cougar|kuga|koga") - .4; big(im, t, e, k, 72, 90, "32% full", "Kouga Dam, South Africa", 220); big(im, t, k + .15, E9, 72, 90, "110%", "a day later", 280, GOLD); text(im, 2488, 72, "23 April" if t < k else "23 May", "d", 60, IVORY, fade(t, a + .4), "r"); credit(im, CS); return im
TA = lut([(-45, (50, 50, 150)), (-30, (56, 96, 210)), (-18, (60, 140, 230)), (-9, (90, 190, 240)), (-3, (160, 226, 240)), (0, (246, 236, 214)), (2.5, (255, 206, 120)), (8, (255, 140, 60)), (15, (255, 70, 60))], -45, 18)
def anta(t):
    a, z = b0("south2") - .3, b0("south3") - .3; h0 = stamp("06040000"); per = 38. / (z - a); h = h0 + (t - a) * per; B = WB["ant"]; f, T, la, lo = gfs("ant", False); i = int(np.clip(np.searchsorted(T, h, "right") - 1, 0, len(T) - 2)); u = (h - T[i]) / (T[i + 1] - T[i]); q = (f[i, 2].astype(np.float32) * (1 - u) + f[i + 1, 2].astype(np.float32) * u) - 273.15; w, H_ = 2600, 1092; g = cv2.warpAffine(q, np.float32([[(B[2] - B[0]) / w / .5, 0, (B[0] + 180) / .5], [0, (B[3] - B[1]) / H_ / .5, (90 - B[3]) / .5]]), (w, H_), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP); L, l0, l1 = TA; o = L[np.clip((g - l0) / (l1 - l0) * 1023, 0, 1023).astype(int)]; b = icey(w, H_); G.satellite(f"ant{h:.2f}", np.clip(b * .50 + o * .52, 0, 255).astype(np.uint8)); c = path([(a - 1, -62, -61, 2050, 22, 2, 34, 0, 0), (z + 1, -58.5, -62.6, 1500, 38, -8, 34, 0, 0)], 1.1)(t); G.earth(c, bb=B, relief=0, sunk=0, haze=.8, world=.24, night=0, steps=2, tint=(.8, .9, 1.1)); A = air("ant", h0, per, z - a + 1, 5000, 130, 40, 620., (-92, -30, -74, -48), False, 4, 6.); A.draw(G, c, (t - a) * 60, ramp([(170, 190, 230), (255, 240, 220), (255, 214, 150)]), gain=.6, width=.0019, floor=4, full=26)
    coast(c, 0.4, 0, False); im = G.end(bloom=.65, th=.62, vig=.16); names(im, c, [(-66, -66.5, "Antarctica"), (-69, -52.5, "Chile")], fade(t, a + .2), False); head(im, t, a + .4, cue("south2", "went") - .1, "The dark of the Antarctic winter", "June"); mark(im, c, -57.0, -63.4, "15.4°C", "Esperanza. Two degrees above the old June record", fade(t, cue("south2", "went") + .2, E9, .4), -210, -330, IVORY, 230, "r", 1); credit(im, "Air temperature and wind: NOAA GFS. Record: Argentina's weather service"); return im
@lru_cache(None)
def icey(w, h): a = cutout("ant_bm", WB["ant"], w, h); m = a.mean(2, keepdims=True); s = np.clip((60 - m) / 40, 0, 1); return np.clip(a * (1 - s) + s * np.array((26, 40, 62)), 0, 255).astype(np.float32)
def germ(t):
    a, z = b0("south3") - .3, b0("south4") - .3; k = cue("south3", "then|again") - .2; d = float(np.interp(t, [a, a + 1.6, k, k + .7], [dn(6, 24), dn(6, 27), dn(6, 27), dn(6, 28)])); c = path([(a - 1, 9.0, 48.2, 2500, 14, 0, 34, 0, 0), (z + 1, 12.6, 51.2, 1500, 26, 6, 34, 0, 0)], 1.0)(t); base("eur", c, g=.84); m = (LO > -11) & (LO < 31) & (LA > 36) & (LA < 59); i = int(d); u = float(ease((d - i - .5) / .5)); v = mix(DY[m, 1, i], DY[m, 1, i + 1], u); v = np.where(np.isfinite(v), v, DY[m, 1, i]); dots(c, xyz(LO[m], LA[m], 2), v, .0085); coast(c, 0.5, 0.55, False); im = G.end(bloom=.95, th=.5, vig=.16); names(im, c, [(2.4, 46.9, "France"), (19.6, 52.2, "Poland"), (12.4, 43.2, "Italy"), (15.2, 47.4, "Austria")], fade(t, a + .2), False); q = cue("south3", "broke") - .1; big(im, t, q, k - .05, 72, 90, "41.5°C", "Germany's hottest day on record", 250, HOT); big(im, t, k, E9, 72, 90, "41.7°C", "until the next one", 250, (255, 120, 90)); credit(im, TH + ". Records: German weather service, provisional"); return im
def tris(t):
    a, z = b0("south4") - .3, b0("south5") - .3; k = cue("south4", "man") - .3
    if t < k: h = play("tris", stamp("07061830"), a, t, 4); c = path([(a - 1, -16, -38, 3000, 22, 6, 34, 0, 0), (k + 1, -13, -37.6, 1700, 32, -6, 34, 0, 0)], 1.1)(t); cloud("tris", c, h, relief=3.4); coast(c, 0.6, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); mark(im, c, -12.28, -37.1, "Tristan da Cunha", "1,700 miles from the nearest mainland", fade(t, cue("south4", "tristan") - .2, cue("south4", "124|hundred|one") - .2, .4), -230, -250, IVORY, 120, "r", 14); big(im, t, cue("south4", "124|hundred|one") - .1, E9, 72, 90, "124 mph", "", 260); credit(im, IO); return im
    im = shot("tristan", k, z + .4, t, .5, .55, .92, .40, .32, .46, dim=1.3); q = cue("south4", "actual") - .1; head(im, t, k + .4, q - .1, "Everyone on the island lives on one green shelf", "The settlement"); big(im, t, q, E9, 72, 90, "An actual boat", "through the living room window", 190, GOLD); credit(im, CS); return im
def tidy(t):
    a, z = b0("south5") - .3, Z_("south"); hh = float(np.interp(t, [a, z], [stamp("06100000"), stamp("08100000")])); c = path([(a - 1, tw(120), 6, 12000, 0, 0, 32, 0, 0), (z + 1, tw(238), 0, 9000, 6, 0, 32, 0, 0)], 1.6)(t); sea(f"an{hh:.1f}", anom(hh), AN, c); coast(c, 0.45, 0, True); im = G.end(bloom=.75, th=.56, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); head(im, t, cue("south5", "but") - .1, E9, "The sea against normal. Red and gold are hotter", "Follow the warm water"); credit(im, SS); return im
# ── one light for every tonne of anchovies ──
@lru_cache(None)
def shoal():
    r = np.random.default_rng(4); N = 462302; S = 260; la = r.uniform(-16.6, -4.6, S); cl = np.interp(la, [-18, -16.4, -15.2, -14, -12, -10, -8, -6, -5, -4], [-71.5, -73.2, -75.4, -76.4, -77.3, -78.4, -79.2, -81.0, -81.4, -81.2]); off = r.gamma(2.0, .55, S) + .28; w = r.pareto(1.3, S) + .4; g = r.choice(S, N, p=w / w.sum()); R_ = .10 + .34 * np.sqrt(w[g] / w.max()); th = r.uniform(0, 2 * np.pi, N); q = np.clip(np.hypot(r.normal(0, .55, N), r.normal(0, .55, N)), 0, 2.4); return (cl - off).astype(np.float32), la.astype(np.float32), g, (R_ * q).astype(np.float32), th.astype(np.float32), r.uniform(.5, 1.0, N).astype(np.float32), r.permutation(N), r.uniform(0, 6.28, S).astype(np.float32), r.uniform(.6, 1.4, S).astype(np.float32)
def fishes(c, t, n, size=.0016, gain=1.0):
    t = np.float32(t)
    X0, Y0, g, R_, th, b, od, ph, sp = shoal(); s = od < n; g, R_, th, b = g[s], R_[s], th[s], b[s]; w = th + t * (1.1 / (.35 + 2.2 * R_)) * sp[g]; u, v = R_ * np.cos(w) * 1.25, R_ * np.sin(w) * (.62 + .10 * np.sin(t * .4 + ph[g])); co, si = np.cos(ph[g]), np.sin(ph[g]); lo = X0[g] + .10 * np.sin(t * .25 * sp[g] + ph[g]) + u * co - v * si; la = Y0[g] + .10 * np.cos(t * .2 * sp[g] + ph[g]) + u * si + v * co; k = b * (.55 + .45 * np.sin(w * 2 + th)); C = np.empty((len(g), 4), np.float32); C[:, :3] = np.array((.55, 1.0, 1.35)) * (gain * k)[:, None]; C[:, 3] = .55 * k; D = np.float32(np.pi / 180); u, v = lo * D, la * D; R = np.float32(1 + 2 * KM); cv = np.cos(v) * R; G.points(c, np.stack([cv * np.cos(u), cv * np.sin(u), np.sin(v) * R], -1), C, size)
def peru(t):
    a, z = S_("peru"), b0("peru3") - .3; k = cue("peru1", "warm") - .6; c = path([(a - 1, -81.5, -8.0, 2400, 24, 8, 34, .08, 0), (b0("peru2"), -80.0, -9.2, 1500, 38, 20, 34, .06, 0), (z + 1, -79.6, -9.6, 1350, 42, 26, 34, .04, 0)], 1.6)(t); w = float(ease((t - k) / 2.5)); base("per", c, g=.92); j = cue("peru2", "this") - .2; d = cue("peru2", "six|600|629|629,") - .1; n = 462302 if t < d else int(np.exp(np.interp(t, [d, d + 1.7], [np.log(462302), np.log(629)]))); r = float(ease((t - d - .8) / 1.4))
    fishes(c, t, n, size=.0015 + .0038 * r, gain=1.0 + 1.4 * r); coast(c, 0.55, 0.35, False); im = G.end(bloom=.75, th=.5, vig=.16, sat=1.12); names(im, c, [(-75.4, -10.2, "Peru"), (-78.6, -1.6, "Ecuador")], fade(t, a + .2), False); head(im, t, a + .4, k - .1, "The Humboldt Current", "The richest sea on Earth"); head(im, t, k + .2, b0("peru2") - .2, "No cold water, no food", "A lid of warm water"); e = cue("peru2", "462|four|462,000") - .2; big(im, t, e, d - .05, 72, 90, "462,302", "tonnes of anchovies, June 2025. One light for every tonne", 230, BLUE_); big(im, t, d + .1, E9, 72, 90, f"{n:,}", "tonnes, June 2026", 300, HOT); credit(im, "Landings: Peru's statistics institute, INEI. Fish drawn from the numbers"); return im
def boy(t):
    a, z = b0("peru3") - .3, Z_("peru"); hh = float(np.interp(t, [a, z], [stamp("06010000"), stamp("12200000")])); k = cue("peru3", "boy") - .3; c = path([(a - 1, tw(262), -4, 6200, 12, 6, 33, 0, 0), (z + 1, tw(222), 0, 10500, 0, 0, 33, 0, 0)], 1.4)(t); sea(f"an{hh:.1f}", anom(hh), AN, c); coast(c, 0.45, 0, True); im = G.end(bloom=.8, th=.55, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); date(im, t, a + .4, hh); big(im, t, k, E9, 1280, 480, "El Niño", "the boy", 330, IVORY, "m", 400); credit(im, SS + ", against normal"); return im
def storm(t):
    a, z = S_("ata"), b0("ata2") - .3; h = play("ata2", stamp("08091800"), a, t, 1); c = path([(a - 1, -76, -29, 3300, 18, 8, 34, 0, 0), (z + 1, -71.5, -25.5, 2000, 32, 14, 34, 0, 0)], 1.2)(t); s = cloud("ata2", c, h, relief=3.2); coast(c, 0.5, 0.4, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, [(-70.0, -26.5, "Chile"), (-65, -31, "Argentina"), (-65, -17.5, "Bolivia"), (-74.6, -12.5, "Peru")], fade(t, a + .2), False); date(im, t, a + .4, s); head(im, t, a + .5, E9, "Atacama Desert, Chile", "The driest place outside the poles"); credit(im, G9); return im
def snow(t):
    a, z = b0("ata2") - .3, b0("ata3") - .3; k = cue("ata2", "reached") - .25; e = cue("ata2", "where") - .5
    if t < k: im = shot("ata_snow", a, k, t, .62, .42, .62, .60, .48, .50); big(im, t, cue("ata2", "snow") - .15, E9, 72, 90, "Snow", "", 260); credit(im, CS); return im
    if t < e: im = shot("chile", k, e, t, .52, .60, .98, .46, .52, .76, scrim=.3); head(im, t, k + .2, E9, "14 August, from space", "From the Andes to the coast"); u = (t - k) / (e - k); X = where_("chile", .52, .60, .98, .46, .52, .76, u); [text(im, *X(q, .66), w, "d", 84, IVORY, fade(t, k + .3 + d), "m", shadow=1.6) for q, w, d in ((.17, "Cloud", 0), (.72, "Snow", .35))]; credit(im, NA); return im
    im = shot("chile", e, z + .3, t, .40, .52, .46, .40, .56, .34, scrim=.6); big(im, t, cue("ata2", "ten|10") - .2, E9, 72, 90, "Ten years of rain", "Taltal: nearly 40 mm in three days", 190, BLUE_); credit(im, NA); return im
def bloom(t):
    a, z = b0("ata3") - .3, Z_("ata"); s, o = cue("ata3", "september") - .55, cue("ata3", "october") - .55; e = b0("ata4") - .25
    if t < e: n = "bloom_08" if t < s else "bloom_09" if t < o else "bloom_10"; im = shot(n, a, e + .5, t, .50, .55, .98, .44, .60, .62, scrim=.5); text(im, 72, 72, "The same hills, near Copiapó", "s", 36, IVORY, fade(t, a + .3)); text(im, 72, 116, {"8": "20 August", "9": "14 September", "0": "24 October"}[n[-1]], "d", 130, IVORY, fade(t, a + .3)); credit(im, CS + ". Colours strengthened"); return im
    im = shot("bloom_10", e, z + .4, t, .455, .60, .36, .44, .61, .25, scrim=.5); big(im, t, cue("ata4", "flowers") - .3, cue("ata4", "scientists") - .3, 72, 90, "Flowers", "more than 200 kinds, seeds asleep for decades", 250, (255, 170, 200)); big(im, t, cue("ata4", "scientists") - .1, E9, 72, 90, "The biggest bloom", "since satellites started watching, scientists think", 190, (255, 170, 200)); credit(im, CS + ". Colours strengthened"); return im
def rainmap(t):
    a, z = S_("dry"), b0("dry2") - .3; Z = np.load(f"{DATA}/x/cmap.npz"); f = np.nanmean(Z["a"][7:10].astype(np.float32), 0); la, lo = Z["lat"], Z["lon"]; hh = stamp("09150000"); c = path([(a - 1, tw(236), 2, 9600, 4, 0, 33, 0, 0), (cue("dry1", "gone") - .3, tw(214), 2, 8600, 8, 0, 33, 0, 0), (z + 1, tw(136), 2, 6600, 14, 0, 33, 0, 0)], 1.5)(t); sea("dimsea", anom(hh), AN, c, dim=.80); m = np.abs(la) < 32; LO2, LA2 = np.meshgrid(lo, la[m]); r = np.random.default_rng(3); q = np.clip(np.abs(f[m]) / 7, 0, 1); cnt = (q * 34).astype(int); P = np.repeat(np.stack([LO2, LA2, np.sign(f[m])], -1).reshape(-1, 3), cnt.ravel(), 0); jx, jy, ph = r.uniform(-1.5, 1.5, len(P)), r.uniform(-1.5, 1.5, len(P)), r.uniform(0, 1, len(P)); wet = P[:, 2] > 0; u = (t * .55 + ph) % 1; al = np.sin(np.pi * u) * float(ease((t - a - .2) / 1.4)); hgt = np.where(wet, 330 * (1 - u), 12.); C = np.where(wet[:, None], np.array((.35, 1.1, 1.9)), np.array((1.5, .62, .18))); w2 = np.where(wet, 1, float(ease((t - cue("dry1", "somebody") + 1.2) / 1.2))); G.points(c, px(P[:, 0] + jx, P[:, 1] + jy, hgt), np.concatenate([C * (al * w2)[:, None] * 1.3, (.6 * al * w2)[:, None]], 1), np.where(wet, .0030, .0046)); coast(c, 0.5, 0, True); im = G.end(bloom=.8, th=.5, vig=.16); names(im, c, PAC_, fade(t, a + .2), True)
    k = cue("dry1", "somebody") - .5; head(im, t, a + .5, k - .1, "August to October. Blue: more rain than normal", "The rain moved east"); head(im, t, k + .1, E9, "Amber: rain that never came", "And left this behind"); credit(im, "Rain: NOAA CMAP, satellites and gauges. " + SS); return im
@lru_cache(None)
def fires(): z = np.load(f"{DATA}/x/fire.npz"); return xyz(z["p"][:, 0], z["p"][:, 1], 2), z["d"].astype(float), np.random.default_rng(2).uniform(0, 1, len(z["d"]))
def burn(t):
    a, z = b0("dry2") - .3, b0("dry3") - .3; X, D_, ph = fires(); d = float(np.interp(t, [a, z], [dn(7, 20), dn(10, 16)])); age = d - D_; on = (age >= -.6); new = np.clip(1 - np.abs(age) / 2.6, 0, 1); old = np.clip(age / 3, 0, 1) * .16; k = on & ((new > 0) | (old > 0)); c = path([(a - 1, 110.5, -1.0, 2700, 16, -4, 34, 0, 0), (z + 1, 113.2, -1.9, 1250, 38, 10, 34, 0, 0)], 1.4)(t); base("bor", c, g=.80); fl = .75 + .25 * np.sin(t * 9 + ph * 40); b = (new * fl)[k][:, None]; o = old[k][:, None]; G.points(c, X[k], np.concatenate([np.array((3.4, 1.25, .30)) * b + np.array((1.2, .22, .05)) * o, .9 * b + .4 * o], 1), .0024 + .0044 * new[k]); coast(c, 0.6, 0, False); im = G.end(bloom=1.0, th=.5, vig=.16); names(im, c, [(114.2, 1.5, "Borneo"), (102.6, -1.2, "Sumatra"), (110.2, -7.2, "Java")], fade(t, a + .2), False)
    date(im, t, a + .3, d * 24 + 1); q = cue("dry2", "under") - .3; head(im, t, a + .5, q - .1, "Every light is a fire seen by satellite", "Borneo"); head(im, t, q + .2, E9, "Peat: old forest, metres deep, drained to farm", "The ground is burning"); credit(im, "Fires: NASA VIIRS"); return im
def peat(t):
    a, z = b0("dry3") - .3, b0("dry4") - .3; im = shot("palangka", a, z + .4, t, .5, .5, .95, .47, .52, .62, dim=1.3); k = cue("dry3", "14|fourteen") - .3; head(im, t, a + .5, k - .1, "Palangka Raya, Borneo, under the smoke", "It goes underground"); big(im, t, k, E9, 72, 90, "14 cigarettes a day", "what the air here was equal to, for a month", 180, HOT); credit(im, CS + ". Air: University of Leeds"); return im
def smoke(t):
    a, z = b0("dry4") - .3, Z_("dry"); u = (t - a) / (z - a); im = shot("smoke", a, z + .4, t, .55, .5, .92, .42, .47, .74); w = np.exp(mix(np.log(.92), np.log(.74), u)); X = lambda lo, la: ((((lo - 98) / 22) - mix(.55, .42, u)) / w * 2560 + 1280, ((8 - la) / 14 * (2100 / 3300) - mix(.5, .47, u) * 2100 / 3300) / w * 2560 + 720)
    for n, lo, la, k in (("Singapore", 103.82, 1.35, cue("dry4", "singapore") - .2), ("Kuala Lumpur", 101.69, 3.14, cue("dry4", "kuala") - .2)): x, y = X(lo, la); al = fade(t, k); disc_(im, x, y, 11, al); text(im, x + 26, y - 40, n, "d", 72, IVORY, al)
    text(im, 72, 72, "14 October. That is not cloud", "s", 36, IVORY, fade(t, a + .3)); credit(im, NA); return im
def disc_(im, x, y, r, a, col=IVORY): q = im.shape[0] / 1440; cv2.circle(im, (int(x * q), int(y * q)), int(r * q), tuple(int(v * a + 40 * (1 - a)) for v in col), max(1, int(3 * q)), cv2.LINE_AA) if a > .02 else None
RC = lambda q: lin(np.stack([np.interp(q, [0, .25, .5, .75, 1], [x[i] for x in ((40, 60, 110), (40, 120, 220), (60, 200, 245), (170, 245, 235), (255, 255, 235))]) for i in range(3)], -1))
def india(t):
    a, z = S_("ind"), cue("ind1", "south") - .4; Z = np.load(f"{DATA}/x/india.npz"); d = float(np.interp(t, [a, z - 1.0], [0, 121])); i = min(int(d), 120); v = mix(Z["cum"][i], Z["cum"][i + 1], d - i); q = np.clip(v / 1700, 0, 1) ** .7; c = path([(a - 1, 80, 17, 3900, 10, 0, 34, 0, 0), (z + 1, 80, 20, 3300, 18, 0, 34, -.1, 0)], 1.2)(t); base("ind", c, g=.88); X = xyz(Z["lon"], Z["lat"], 2); G.points(c, X, np.concatenate([RC(q) * (.5 + 1.1 * q[:, None]), np.full((len(q), 1), .92)], 1) * corners(c, X), .0036 + .0072 * q); coast(c, 0.6, 0, False); im = G.end(bloom=.9, th=.5, vig=.16); names(im, c, [(80.7, 7.6, "Sri Lanka"), (77.0, 14.6, "India")], fade(t, a + .2), False); date(im, t, a + .3, (dn(6, 1) + d) * 24 + 1); big(im, t, cue("ind1", "short|shorts|up") - .3, E9, 72, 90, "13% short", "India's weakest monsoon since 2015", 210, HOT); credit(im, GA + ". Season total: India Meteorological Department"); return im
def korea(t):
    a, z = cue("ind1", "south") - .4, b0("ind2") - .3; c = path([(a - 1, 129.5, 34.5, 2300, 16, 0, 34, 0, 0), (z + 1, 128.6, 35.8, 1350, 30, 8, 34, .1, 0)], 1.0)(t); base("kor", c, g=1.0); m = (LO > 119) & (LO < 146) & (LA > 28) & (LA < 46); d = float(np.interp(t, [a, a + 2.4], [dn(7, 27), dn(8, 2)])); i = int(d); u = float(ease((d - i - .4) / .6)); v = mix(DY[m, 1, i], DY[m, 1, min(i + 1, 364)], u); dots(c, xyz(LO[m], LA[m], 2), v, .0095); coast(c, 0.6, 0, False); im = G.end(bloom=.95, th=.5, vig=.16); names(im, c, [(127.8, 36.7, "South Korea"), (133.2, 34.9, "Japan")], fade(t, a + .2), False); date(im, t, a + .2, d * 24 + 1); mark(im, c, 129.04, 35.34, "42.5°C", "Yangsan, South Korea", fade(t, cue("ind1", "42|forty-two|42.5|forty") - .4), 200, -300, HOT, 230, "l", 2); credit(im, TH + ". Record: Korea Meteorological Administration"); return im
def aug(t):
    a, z = b0("ind2") - .3, Z_("ind"); h = play("aug", stamp("08010000") + 6, a, t, 1); c = path([(a - 1, 140, 22, 5600, 8, 0, 34, 0, 0), (z + 1, 143, 20, 4700, 18, 0, 34, 0, 0)], 1.4)(t); s = cloud("aug", c, h, relief=3.2); coast(c, 0.55, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, [(138.4, 36.6, "Japan"), (121.8, 16.3, "Philippines"), (114.5, 27, "China")], fade(t, a + .2), False); date(im, t, a + .3, s); big(im, t, cue("ind2", "12|twelve") - .2, E9, 72, 90, "12 storms", "in one August. The most since 1961", 230); credit(im, HI + ". Count: Hong Kong Observatory"); return im
def nepal(t):
    a, z = S_("nepal"), Z_("nepal"); k = cue("nepal1", "rock") - .3; n = "nepal_a" if t < k else "nepal_b"; im = shot(n, a - .2, z + .4, t, .5, .5, .96, .5, .55, .66, dim=1.25, scrim=.6); q = cue("nepal1", "swept") - .3; rise(im, t, a + .6, q - .2, 72, 72, "Trishuli valley, Nepal", "s", 36, IVORY, by=12); rise(im, t, a + .7, q - .2, 72, 116, "Before" if t < k else "After", "d", 110, IVORY); rise(im, t, q, E9, 72, 100, "Trishuli valley", "d", 170, IVORY); rise(im, t, q + .4, E9, 80, 310, "Nepal, 26 August 2026", "s", 42, IVORY, by=12); credit(im, CS); return im
def pan(t):
    a, z = S_("pan"), b0("pan2") - .3; im = shot("gatun", a, z + .3, t, .63, .30, .62, .60, .52, .46, dim=1.3); q = cue("pan1", "wasn't") - .4; head(im, t, a + .5, q - .1, "Gatun Lake. Every ship crosses on this rainwater", "The Panama Canal"); head(im, t, q, E9, "Drought, and a war sending ships this way", "Not enough rain"); credit(im, CS); return im
def pan2(t):
    a, z = b0("pan2") - .3, Z_("pan"); im = shot("panama", a, z + .5, t, .50, .46, .70, .45, .42, .24, dim=1.45); k = cue("pan2", "first|1st") - .2; big(im, t, cue("pan2", "slot") - .1, k, 72, 90, "$135,000", "the usual price of a place in the queue", 210); big(im, t, cue("pan2", "5|5.3|five|$5.3", -1) - .3, E9, 72, 90, "$5.3 million", "paid by one ship, 1 September", 250, GOLD); text(im, 2488, 72, "Ships waiting, 21 August", "s", 36, IVORY, fade(t, a + .4), "r"); credit(im, CS + ". Price: Bloomberg"); return im
def tongue(t):
    a, z = S_("glob"), b0("glob1b") - .3; Q = [("january", "01150000"), ("april", "04150000"), ("july", "07150000"), ("now", "12180000")]; ks = [cue("glob1", w) - .25 for w, _ in Q]; hh = float(np.interp(t, [a, ks[0]] + [x for i in range(1, 4) for x in (ks[i] - .15, ks[i] + .75)] + [z], [stamp("01010000"), stamp("01150000")] + [stamp(x) for i in range(1, 4) for x in (Q[i - 1][1], Q[i][1])] + [stamp("12200000")])); f = anom(hh); k = np.clip(cv2.GaussianBlur(f, (0, 0), 3) / 5.0, 0, 1) * cv2.GaussianBlur(seamask(), (0, 0), 1.5); la = 90 - (np.arange(720) + .5) / 4; k = k * np.clip((17 - np.abs(la)) / 6, 0, 1)[:, None]; c = path([(a - 1, tw(212), 7, 9200, 12, 0, 33, 0, -.02), (ks[3], tw(222), 0, 6800, 42, -6, 34, 0, -.08), (z + 1, tw(232), -4, 6000, 48, -12, 34, 0, -.10)], 1.6)(t); sea(f"tg{hh:.1f}", f, AN, c, k.astype(np.float32), relief=26); coast(c, 0.5, 0, True); im = G.end(bloom=.8, th=.55, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); q = cue("glob1", "never") - .3; text(im, 72, 72, "The sea against normal. Hotter is drawn higher", "s", 36, SAND, fade(t, a + .3, q, .5)); text(im, 72, 116, MON[int((hh / 24) / 30.45)], "d", 130, IVORY, fade(t, ks[0], q - .4)); big(im, t, q, E9, 72, 90, "The strongest El Niño", "since modern records began in 1950", 170, HOT); credit(im, SS + ". Record: World Meteorological Organization"); return im
def turned(t):
    a, z = b0("glob1b") - .3, b0("glob2") - .3; k = cue("glob1b", "november") - .5; c = path([(a - 1, tw(214), 0, 6600, 8, 0, 33, 0, 0), (z + 1, tw(206), 0, 4700, 22, -4, 33, 0, 0)], 1.5)(t); u = float(ease((t - k) / 1.3)); hh = mix(stamp("01150000"), stamp("11150000"), u); sea(f"an{hh:.1f}" if 0 < u < 1 else f"anx{u:.0f}", anom(hh), AN, c, dim=.92); bx = (-32, 74, -8.5, 8.5)
    if u < 1: flow(air("trades", stamp("01090000"), 5., k - a + 2.6, 6500, 150, 46, 1500., bx, True, 3, 10.), c, (t - a) * 60, gain=1.25 * (1 - u), width=.0027)
    if u > 0: flow(air("trades", stamp("11080000"), 5., z - k + 1.5, 6500, 150, 46, 1500., bx, True, 6, 10.), c, (t - k) * 60, gain=1.25 * u, width=.0027)
    coast(c, 0.55, 0, True); im = G.end(bloom=.85, th=.5, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); q = cue("glob1b", "turned") - .4; text(im, 72, 72, "Real wind on the Equator, mid-Pacific", "s", 36, SAND, fade(t, a + .3)); text(im, 72, 116, "January" if t < k + .5 else "November", "d", 130, IVORY, fade(t, a + .3, q) * (1 - np.exp(-((t - k - .5) / .22) ** 2))); big(im, t, q, E9, 72, 112, "It turned round", "gold threads blow from the west", 190, GOLD); credit(im, WG + ". " + SS); return im
@lru_cache(None)
def threads():
    """every year since 1940, one thread of light each, a point for every day"""
    A = np.load(f"{DATA}/x/t2.npz")["v"]; s = 2; L = np.zeros((H, W, 3), np.float32); Y = lambda v: 1290 - (v - 10.9) / (17.3 - 10.9) * 1010; X = lambda d: 150 + d / 365 * 2260
    for i in range(len(A) - 1):
        v = A[i]; ok = np.isfinite(v); q = i / (len(A) - 2); col = lin((int(np.interp(q, [0, .5, .8, 1], [60, 90, 190, 255])), int(np.interp(q, [0, .5, .8, 1], [110, 150, 140, 130])), int(np.interp(q, [0, .5, .8, 1], [235, 235, 170, 90])))); line(L, np.stack([X(np.arange(366)[ok]), Y(gaussian_filter1d(v[ok], 1.2))], 1), col, 1.6, .55)
    v = A[-1]; ok = np.isfinite(v); return L, X(np.arange(366)[ok]), Y(gaussian_filter1d(v[ok], 1.2))
def heat(t):
    a, z = b0("glob2") - .3, b0("glob3") - .3; L, x, y = threads(); k = cue("glob2", "november") - .2; e = cue("glob2", "no") - .2; n = float(np.interp(t, [a + .3, k, k + 1.2], [2, 304, len(x) - 1])); i = int(n); P = np.stack([x[:i + 1], y[:i + 1]], 1); P = np.concatenate([P, [[mix(x[i], x[min(i + 1, len(x) - 1)], n - i), mix(y[i], y[min(i + 1, len(y) - 1)], n - i)]]]); M_ = page() + L * float(ease((t - a) / 1.0)); g = np.zeros_like(M_); line(g, P, (1.9, 1.15, .45), 6, 1.0); M_ = M_ + g; disc(M_, *P[-1], 12, (255, 240, 210), 3.0); u = np.clip((t - a + .5) / (z + .5 - a), 0, 1); zz = 1.075 - .075 * float(u); ax, ay = 1500., 1010.; M_ = cv2.warpAffine(M_.astype(np.float32), np.float32([[zz, 0, ax * (1 - zz)], [0, zz, ay * (1 - zz)]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); M_ = np.maximum(M_, 0); G.begin(); G.image(M_.astype(np.float32)); im = G.end(bloom=.9, th=.45, vig=.3)
    text(im, 78, 72, "The whole planet's temperature, every day. One thread is one year, from 1940", "s", 36, SAND, fade(t, a + .3, k)); text(im, 72, 112, "2026", "d", 130, GOLD, fade(t, a + .4, k)); big(im, t, k + .1, E9, 72, 90, "+2.05°C", "November, against the late 1800s", 240, HOT)
    for m in range(0, 12, 1): xm = ax + (150 + (m + .5) / 12 * 2260 - ax) * zz; text(im, xm, ay + (1306 - ay) * zz, MON[m][:3], "s", 28, SAND, .8 * fade(t, a + .3) * float(np.clip((xm - 60) / 70, 0, 1)), "m")
    credit(im, "Air temperature: Copernicus Climate Change Service, ERA5"); return im
def under_(t):
    a, z = b0("glob3") - .3, Z_("glob"); hh = stamp("12180000"); c = path([(a - 1, tw(232), 2, 9800, 4, 0, 33, 0, 0), (cue("glob3", "underneath") - .3, tw(300), 8, 11800, 0, 0, 33, 0, 0), (z + 1, 192, 6, 11800, 0, 0, 33, 0, 0)], 2.0)(t); sea("anend", anom(hh), AN, c); coast(c, 0.4, 0, True); im = G.end(bloom=.75, th=.56, vig=.16); names(im, c, [(306, -9, "Brazil"), (18, 10, "Africa"), (284, -9, "Peru")], fade(t, a + .2), True); k = cue("glob3", "underneath") - .2; head(im, t, k + .3, E9, "18 December. Red is warmer than normal, all round the world", "Underneath, there's us"); credit(im, SS + ", against 1991 to 2020" if 0 else SS + ", against normal"); return im
def piura(t):
    a, z = S_("rain"), cue("rain1", "and") - .3; h = play("pir", stamp("12100000"), a, t, 3); c = path([(a - 1, -80.5, -4, 2300, 18, 0, 34, 0, 0), (z + 1, -80.2, -5.0, 1250, 32, 8, 34, 0, 0)], 1.1)(t); s = cloud("pir", c, h, relief=3.6); coast(c, 0.55, 0.4, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, [(-78.6, -1.4, "Ecuador"), (-75.2, -9.2, "Peru"), (-73.6, 4.2, "Colombia")], fade(t, a + .2), False); date(im, t, a + .3, s); mark(im, c, -80.63, -5.19, "150 mm", "in a day, in the desert city of Piura", fade(t, cue("rain1", "150|hundred|one") - .3), -210, -290, BLUE_, 220, "r", 14); credit(im, G9 + ". Rain: Senamhi, Peru"); return im
def africa(t):
    a, z = cue("rain1", "and") - .3, Z_("rain"); Z = np.load(f"{DATA}/x/africa.npz"); n = len(Z["cum"]) - 1; d = float(np.interp(t, [a, z - .8], [0, n - .01])); i = int(d); v = mix(Z["cum"][i], Z["cum"][i + 1], d - i); e = max(i - 6, 0); now = np.clip((v - Z["cum"][e]) / 90, 0, 1); q = np.clip(v / 620, 0, 1) ** .75; c = path([(a - 1, 41, 3, 4300, 10, 0, 34, 0, 0), (z + 1, 40, 1.0, 3300, 20, 0, 34, -.08, 0)], 1.2)(t); base("afr", c, g=.86); m = Z["lon"] > 28; X = xyz(Z["lon"][m], Z["lat"][m], 2); G.points(c, X, np.concatenate([RC(q[m]) * (.45 + .9 * q[m][:, None] + 1.4 * now[m][:, None]), np.full((m.sum(), 1), .92)], 1) * corners(c, X), .0036 + .0062 * q[m] + .004 * now[m]); coast(c, 0.55, 0.4, False); im = G.end(bloom=.9, th=.5, vig=.16); names(im, c, [(45.6, 4.0, "Somalia"), (37.9, .7, "Kenya"), (34.8, -6.3, "Tanzania"), (39.6, 8.6, "Ethiopia"), (46.8, -19.3, "Madagascar")], fade(t, a + .2), False); date(im, t, a + .3, (dn(10, 1) + min(d, n - .1)) * 24 + 1); head(im, t, a + .4, E9, "Rain since 1 October, after months of drought", "East Africa"); credit(im, GA + ". Floods: UN and World Meteorological Organization"); return im
def kaa1(t):
    a, z = S_("kaa"), b0("kaa2") - .3; h = play("gm2", stamp("12050000"), a, t, 3); c = path([(a - 1, tw(120), 6, 11500, 0, 0, 33, 0, 0), (z + 1, tw(84), 1, 6200, 6, 0, 33, 0, 0)], 1.4)(t); s = cloud("gm2", c, h, relief=2.4); coast(c, 0.5, 0, True); im = G.end(bloom=.65, th=.6, vig=.18); names(im, c, IND_ + [(134, -24, "Australia"), (46.8, -19.3, "Madagascar")], fade(t, a + .2), True); date(im, t, a + .3, s); credit(im, GM); return im
KAA = (("12060000", "12080000", "12090000", "12100000", "12110000", "12120000"), (84.5, 82.5, 80.5, 77.5, 73.4, 69.5), (3.6, 2.6, 1.6, 1.6, 2.0, 3.6)); BER = (("12060000", "12080000", "12090000", "12100000", "12110000", "12120000"), (83, 81.5, 80, 78.5, 77, 75.5), (-5.2, -4.8, -4.5, -4.7, -5.2, -6))
at = lambda Q, h: tuple(float(np.interp(h, [stamp(x) for x in Q[0]], Q[k])) for k in (1, 2))
def kaa2(t):
    a, z = b0("kaa2") - .3, b0("kaa3") - .3; h = play("kaani", stamp("12071200"), a, t, 3); c = path([(a - 1, 82, -1, 3600, 10, 0, 34, 0, 0), (z + 1, 80.5, -1.2, 2300, 20, 4, 34, 0, 0)], 1.2)(t); s = cloud("kaani", c, h); equator(c, 60, 100, 1, 34, turn=False); coast(c, 0.45, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, IND_, fade(t, a + .2), False); date(im, t, a + .3, s); eqline(im, c, 91, fade(t, a + .3)); e = cue("kaa2", "point") - .5; mark(im, c, *at(BER, s), "Bertrand", "", fade(t, cue("kaa2", "bertrand") - .3, e, .4), 220, 230, IVORY, 130, "l", 14); mark(im, c, *at(KAA, s), "Kaani", "", fade(t, cue("kaa2", "above") - .8, e, .4), -210, -240, IVORY, 130, "r", 14); big(im, t, cue("kaa2", "350|three") - .3, E9, 72, 90, "350 miles", "between two cyclones, turning opposite ways", 220); credit(im, IO); return im
def spin(t):
    a, z = b0("kaa3") - .3, b0("kaa4") - .3; k = cue("kaa3", "came|came,|within") - .6; h0 = stamp("12071200") + max(0, int((k - .3 - (b0("kaa2") - .3)) * 60) // 3) * 0 + 0; h = stamp("12080000") + max(0, int((t - a) * 60)) // 5 * .25; c = path([(a - 1, 80, -1, 3500, 14, 0, 34, 0, 0), (k, 79.5, -.5, 2700, 22, 0, 34, 0, 0), (z + 1, 77, 1.2, 1700, 30, -6, 34, 0, 0)], 1.4)(t); s = cloud("kaani", c, h, gain=.62); equator(c, 58, 102, 1, 34, turn=False); per = 60 / 4 * .25; A = air("dec", stamp("12080600"), per, z - a + 1.5, 9000, 130, 42, 900., (62, 98, -14, 14), False, 9, 44.); A.draw(G, c, (t - a) * 60, ramp([(90, 170, 255), (190, 235, 255), (255, 250, 235)]), gain=.85, width=.0022, floor=4, full=26); coast(c, 0.45, 0, False); im = G.end(bloom=.75, th=.55, vig=.16); names(im, c, IND_, fade(t, a + .2), False); date(im, t, a + .3, s); eqline(im, c, 90, fade(t, a + .3)); q = cue("kaa3", "scientists") - .3; head(im, t, a + .5, k - .1, "Real wind. On the line itself, nothing makes it curl", "No spin on the Equator"); big(im, t, k + .1, q - .1, 72, 90, "90 miles", "Kaani, 1.3 degrees north. The closest on record", 230, GOLD); head(im, t, q + .1, E9, "A very warm ocean, and El Niño, are the first suspects", "Nobody's quite sure how"); credit(im, IO + ". " + WG); return im
def mald(t):
    a, z = b0("kaa4") - .3, b0("kaa5") - .3; k = cue("kaa4", "lowest") - .5; e = cue("kaa4", "they|moved") - .4
    if t < k: h = play("kaani", stamp("12091200"), a, t, 3); c = path([(a - 1, 77.5, 2, 2200, 24, -10, 34, 0, 0), (k + 1, 75, 2.4, 1700, 32, -14, 34, 0, 0)], .9)(t); s = cloud("kaani", c, h); coast(c, 0.45, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, IND_, fade(t, a + .2), False); date(im, t, a + .3, s); mark(im, c, 73.4, 1.95, "The Maldives", "", fade(t, cue("kaa4", "maldives") - .4), -170, -230, IVORY, 110, "r", 14); credit(im, IO); return im
    if t < e: im = shot("male", k, e + .3, t, .5, .5, .95, .42, .55, .58, scrim=.4, dim=1.4); head(im, t, k + .3, E9, "The Maldives. Most of it is less than a metre above the sea", "The lowest country on Earth"); credit(im, CS); return im
    im = shot("laamu", e, z + .4, t, .62, .45, .85, .76, .55, .45, scrim=.5, dim=1.4); head(im, t, e + .3, E9, "The first cyclone here since 1878", "They waited"); credit(im, CS); return im
def dawn(t):
    a, z = b0("kaa5") - .3, Z_("kaa"); k = cue("kaa5", "sun") - .8
    if t < k: h = play("kaani", stamp("12100500"), a, t, 4); c = path([(a - 1, 76, 3, 1900, 28, -8, 34, 0, 0), (k + 1, 73.4, 2.4, 1150, 38, 0, 34, 0, 0)], 1.1)(t); s = cloud("kaani", c, h); coast(c, 0.45, 0, False); im = G.end(bloom=.7, th=.58, vig=.18); date(im, t, a + .3, s); q = cue("kaa5", "crossed|crossed,") - .4; mark(im, c, 73.4, 1.9, "Laamu Atoll", "in the dark", fade(t, q), 200, -240, IVORY, 110, "l", 14); credit(im, IO); return im
    im = shot("laamu", k, z + .4, t, .74, .60, .40, .60, .48, .82, scrim=.5, dim=float(mix(.70, 1.4, ease((t - k) / 3.0)))); big(im, t, cue("kaa5", "still") - .5, E9, 72, 90, "Still there", "the Maldives, the lowest country on Earth", 220, GOLD); credit(im, CS + ". Picture from June"); return im
def pairs(t):
    a, z = S_("close"), b0("end2") - .3; k = cue("end1", "ended") - .5
    if t < k: h = play("twin", stamp("04080000"), a, t, 1); c = path([(a - 1, 153, 0, 4300, 10, 0, 34, 0, 0), (k + 1, 153, 0, 3700, 14, 0, 34, 0, 0)], 1.)(t); cloud("twin", c, h, relief=3.2); equator(c, 126, 180, 1, 34, turn=False); coast(c, 0.5, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, IND_ + [(142.5, -5.6, "New Guinea")], fade(t, a + .2), False); big(im, t, a + .3, E9, 72, 90, "April", "", 240); credit(im, HI); return im
    h = play("kaani", stamp("12080000"), k, t, 1); c = path([(k - 1, 80.5, 0, 3500, 10, 0, 34, 0, 0), (z + 1, 79.5, 0, 2900, 14, 0, 34, 0, 0)], 1.)(t); cloud("kaani", c, h); equator(c, 60, 100, 1, 34, turn=False); coast(c, 0.5, 0, False); im = G.end(bloom=.65, th=.6, vig=.16); names(im, c, IND_ + [(142.5, -5.6, "New Guinea")], fade(t, a + .2), False); big(im, t, k + .15, E9, 72, 90, "December", "", 240); credit(im, IO); return im
def montage(t):
    a, z = b0("end2") - .3, cue("end2", "most") - .5; f, s, n = cue("end2", "flowers") - .5, cue("end2", "smoke") - .35, cue("end2", "empty") - .5
    if t < f: im = shot("atb_snow", a, f, t, .55, .5, .8, .5, .5, .66, scrim=.2)
    elif t < s: im = shot("bloom_10", f, s, t, .45, .60, .30, .45, .61, .24, scrim=.2)
    elif t < n: im = shot("smoke", s, n, t, .62, .5, .7, .52, .5, .6, scrim=.2)
    else: c = path([(n - 1, -80.0, -9.2, 1500, 38, 20, 34, .04, 0), (z + 1, -80.2, -9.6, 1350, 40, 24, 34, .04, 0)], .8)(t); base("per", c, g=.92); fishes(c, t, 629, .0053, 2.4); coast(c, 0.55, 0.35, False); im = G.end(bloom=.75, th=.5, vig=.16)
    credit(im, NA if s <= t < n else CS if t < n else "Fish drawn from Peru's June landings, one light a tonne"); return im
def breeze(t):
    a, z = cue("end2", "most") - .5, b0("end4") - .3; k = b0("end3") - .3; w = float(ease((t - k - .3) / 4.0)); c = path([(a - 1, tw(206), 0, 5200, 18, 0, 33, 0, 0), (k, tw(210), 2, 6600, 14, 0, 33, 0, 0), (z + 1, tw(218), 6, 9000, 6, 0, 33, 0, 0)], 1.8)(t); hh = mix(stamp("12180000"), stamp("01150000"), w); sea(f"an{hh:.1f}" if 0 < w < 1 else f"any{w:.0f}", anom(hh), AN, c, dim=.92); bx = (-52, 96, -20, 22)
    if w < 1: flow(air("trades", stamp("11080000"), 4., k - a + 6, 7000, 170, 46, 1600., bx, True, 6, 10.), c, (t - a) * 60, gain=.95 * (1 - w))
    if w > 0: flow(air("trades", stamp("01080000"), 4., z - k + 2, 9000, 170, 46, 1700., bx, True, 5, 10.), c, (t - k) * 60, gain=1.0 * w)
    coast(c, 0.55, 0, True); im = G.end(bloom=.8, th=.53, vig=.16); names(im, c, PAC_, fade(t, a + .2), True); q = cue("end3", "notice") - .8; big(im, t, cue("end2", "breeze") - .3, k - .1, 72, 90, "Just a breeze", "on an empty ocean", 190); head(im, t, k + .4, q - .1, "January's real wind, as it will blow again", "It'll come back"); credit(im, WG + ". " + SS); return im
def close(t):
    a, z = b0("end4") - .3, DUR; h = play("gm2", stamp("12030000"), a, t, 3); c = path([(a - 1, tw(80), 4, 8200, 8, 0, 34, 0, 0), (z + 1, -190, 16, 15500, 0, 0, 34, 0, 0)], 2.0)(t); cloud("gm2", c, h, relief=2.4); q = cue("end4", "where") - .3; f = 1 - float(ease((t - z + 1.8) / 1.6)); coast(c, 0.5, 0, True); im = G.end(bloom=.7, th=.55, vig=.18, fade=f)
    text(im, 1280, 500, "Where were you?", "d", 230, IVORY, fade(t, q) * f, "m"); text(im, 1280, 800, "And what did the sky do?", "s", 50, IVORY, fade(t, cue("end4", "what") - .2) * f, "m"); credit(im, GM, f); return im
CUT = [(0, h_snow, 0), (b0("hook2") - .2, h_ship, 0), (b0("hook3") - .25, h_smoke, 0), (cue("hook3", "december") - .5, h_kaani, 0), (b0("hook4") - .25, h_four, 0), (cue("hook4", "thousands") - .6, h_empty, .4), (S_("trade"), trade, .6), (S_("twin"), twin, .6), (b0("twin3") - .3, twin3, 0), (S_("wave"), wave, .6), (b0("wave3") - .3, loop_, .6), (S_("south"), kouga, .5), (b0("south2") - .3, anta, .5), (b0("south3") - .3, germ, .5), (b0("south4") - .3, tris, .5), (b0("south5") - .3, tidy, .6), (S_("peru"), peru, .6), (b0("peru3") - .3, boy, .6), (S_("ata"), storm, .5), (b0("ata2") - .3, snow, .4), (b0("ata3") - .3, bloom, .5), (S_("dry"), rainmap, .6), (b0("dry2") - .3, burn, .5), (b0("dry3") - .3, peat, .5), (b0("dry4") - .3, smoke, .5), (S_("ind"), india, .5), (cue("ind1", "south") - .4, korea, .4), (b0("ind2") - .3, aug, .5), (S_("nepal"), nepal, .7), (S_("pan"), pan, .7), (b0("pan2") - .3, pan2, .4), (S_("glob"), tongue, .6), (b0("glob1b") - .3, turned, .6), (b0("glob2") - .3, heat, .6), (b0("glob3") - .3, under_, .6), (S_("rain"), piura, .5), (cue("rain1", "and") - .3, africa, .4), (S_("kaa"), kaa1, .6), (b0("kaa2") - .3, kaa2, 0), (b0("kaa3") - .3, spin, 0), (b0("kaa4") - .3, mald, 0), (b0("kaa5") - .3, dawn, .5), (S_("close"), pairs, .6), (b0("end2") - .3, montage, .4), (cue("end2", "most") - .5, breeze, .6), (b0("end4") - .3, close, .7)]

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
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-g", "60", fn], stdin=subprocess.PIPE); s = time.time()
        for f in range(a, z):
            p.stdin.write(frame(f).tobytes())
            if (f - a) % 60 == 0: print(f - a, z - a, round(time.time() - s), flush=True)
        p.stdin.close(); assert p.wait() == 0
