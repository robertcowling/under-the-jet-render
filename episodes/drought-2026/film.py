"""England's drought, 2026, in the channel's look: the night Earth of utj/planet.py with the drought laid on it as light.
One rule of colour all the way through: warm is dry, blue is water. Every frame depends only on its own time.
python episodes/drought-2026/film.py --stills OUT t t ... | --sheet OUT | --part i n OUT   (UTJ_H=1440 for the final size, UTJ_SS for smoothing)"""
import json, os, sys, time
from collections import OrderedDict
from functools import lru_cache
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, ROOT)
import utj.planet as PL
from utj.planet import Cam, Air, JET, xyz, lin
from utj.type import text, rise, fade, ease, width, IVORY, SAND, GOLD, ICE, ROSE
H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; FPS = 60; Q = H / 1440
DR = os.environ.get("UTJ_DR", f"{ROOT}/cache/gl/dr"); LK = f"{DR}/look"
TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {}
for s_ in TM["scenes"]: SC.setdefault(s_["scene"], s_)
def cue(b, w, n=0):
    g = [x[0] for x in BT[b]["words"] if x[2].lower().strip(".,?!%") in w.split("|")]
    if len(g) <= n: raise KeyError(f"{b}: {w} not in {[x[2] for x in BT[b]['words']]}")
    return g[n]
b0 = lambda b: BT[b]["start"]; b1 = lambda b: BT[b]["end"]
WATER, DEEP, DRY, HOT = (120, 215, 255), (60, 160, 235), (255, 150, 70), (255, 80, 90)
EA, MO = "Environment Agency", "Met Office"

# ── the shared Earth, with two things of this film's own: a real daylight picture on the land, and England filled with water ──
RIPPLE = """ if(rk>0.){ vec2 m=vec2(l.x*cos(l.y*PI/180.),l.y)*111.; vec2 wv=vec2(rn(m*.012+rt*.02),rn(m*.012+9.-rt*.02))*26.; vec2 p1=m+wv,d1=normalize(vec2(.55,.83)),d2=normalize(vec2(-.25,.97)); float a=rn(vec2(dot(p1,vec2(d1.y,-d1.x))*.028,dot(p1,d1)*.135-rt*.34)),b2=rn(vec2(dot(p1,vec2(d2.y,-d2.x))*.036+7.,dot(p1,d2)*.190-rt*.42)); float w3=a*.6+b2*.4; float patchy=smoothstep(.25,.80,rn(m*.010+3.+rt*.015)); W+=vec3(.004,.017,.060)*smoothstep(.48,.92,w3)*(.35+.65*patchy)*sea*bg*rk; }"""
PL.FRAG = PL.FRAG.replace("uniform vec4 calm;", "uniform vec4 calm; uniform sampler2D pa,pb; uniform vec4 pbb; uniform float pk,pe,vk,vlev,vt,vm,vml,feng,rt,rk;", 1).replace("mix(1.,isl,fland)", "mix(1.,isl,fland)*mix(1.,me,feng)", 1).replace("void main(){", "float rh(vec2 p){ vec3 v=fract(vec3(p.xyx)*.1031); v+=dot(v,v.yzx+33.33); return fract((v.x+v.y)*v.z); } float rn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*f*(f*(f*6.-15.)+10.); return mix(mix(rh(i),rh(i+vec2(1,0)),f.x),mix(rh(i+vec2(0,1)),rh(i+vec2(1,1)),f.x),f.y); }\nvoid main(){", 1).replace(" float data=0.;", RIPPLE + " float data=0.;", 1).replace("float data=0.;", """float data=0.; float me=0.; if(reg>0.&&u.x>0.&&u.x<1.&&u.y>0.&&u.y<1.) me=float(texelFetch(cel,ivec2(u*vec2(textureSize(cel,0))),0).r>0u)*isl;
 if(pk>0.){ vec2 z=vec2((l.x-pbb.x)/(pbb.z-pbb.x),(pbb.w-l.y)/(pbb.w-pbb.y)); if(z.x>0.&&z.x<1.&&z.y>0.&&z.y<1.){ vec4 A=texture(pa,z),B=texture(pb,z); float x=l.x-pe; vec3 c=pow(mix(B.rgb,A.rgb,smoothstep(-.012,.012,x)),vec3(2.2)); float k=A.a*isl*pk; W=mix(W,c*1.05,k)+vec3(1.,.82,.5)*(exp(-x*x*5e3)*.55+exp(-x*x*90.)*.05)*k; data=k; } }
 if(vk>0.){ float y=l.y-(vlev+.016*sin(l.x*9.+vt*1.7)+.010*sin(l.x*19.-vt*1.2)); float wet=smoothstep(.007,-.007,y); vec3 dp=mix(vec3(.010,.075,.40),vec3(.055,.52,.72),smoothstep(-3.2,0.,y))*(.95+.05*sin(l.y*16.+sin(l.x*3.+vt*.3)*1.4+vt*.5)); W=mix(W,mix(vec3(.0095,.019,.050),dp,wet)+vec3(.8,1.,1.)*exp(-y*y*8000.)*1.1,vk*me); float q0=texture(celd,u).r*255./8./(length(vg*vec2(textureSize(cel,0)))+1e-6); W+=vec3(.30,.80,1.1)*(exp(-q0*q0/5.)*1.0+exp(-q0/13.)*.10)*smoothstep(.48,.30,texture(celd,u).r)*vk; float ym=l.y-vml; W+=vec3(1.,.66,.20)*exp(-ym*ym*22000.)*smoothstep(.35,.45,fract(l.x*5.))*1.6*vm*me*vk; data=max(data,vk*me); }""", 1)
CLK, RK = [0.0], float(os.environ.get("RK", 1.0))
class Film(PL.Planet):
    def __init__(s):
        super().__init__(W, H, float(os.environ.get("UTJ_SS", 1.5))); s.kept = OrderedDict(); s.on = None; g = lambda n: cv2.imread(f"{LK}/{n}.png", 0); s.region(g("land"), g("land_d"), (-11.0, 49.7, 2.2, 61.0))
        for n in ("pa", "pb"): s.texture(n, np.zeros((2, 2, 4), np.uint8))
        s.pics = (None, None)
    def use(s, n):
        """which map of areas is on the ground: cat, area, eng, chalk"""
        if s.on == n: return
        for k in ("cel", "celd"): s.T.pop(k, None)
        if n in s.kept: s.T["cel"], s.T["celd"] = s.kept[n]; s.kept.move_to_end(n)
        elif n == "july29":      # that day Hampshire and the Isle of Wight went into drought, Sussex not until 10 August: the county line splits that one area
            i, d = [cv2.imread(f"{LK}/{q}.png", 0)[::2, ::2] for q in ("area", "area_d")]; h, w = i.shape; la = 61 - (np.arange(h) + .5)[:, None] / h * 11.3; lo = -11 + (np.arange(w) + .5)[None] / w * 13.2; i = np.where((i == NAMES.index("Solent and South Downs") + 1) & (lo > -.93 + .63 * (la - 50.83)), 15, i); s.areas(i.astype(np.uint16), d // 2); s.kept[n] = (s.T["cel"], s.T["celd"])
        elif n == "both":
            i, d, e = [cv2.imread(f"{LK}/{q}.png", 0)[::2, ::2] for q in ("chalk", "chalk_d", "eng")]; s.areas(np.where(i > 0, 1, (e > 0) * 2).astype(np.uint16), d // 2); s.kept[n] = (s.T["cel"], s.T["celd"])
        else:
            i, d = cv2.imread(f"{LK}/{n}.png", 0)[::2, ::2], cv2.imread(f"{LK}/{n}_d.png", 0)[::2, ::2] // 2; s.areas(i.astype(np.uint16), d); s.kept[n] = (s.T["cel"], s.T["celd"])
            if len(s.kept) > 3: _, o = s.kept.popitem(last=False); [x.release() for x in o]
        s.on = n
    def ground(s, c, area="eng", pic=None, pk=1.0, water=None, vk=1.0, t=0.0, mark=None, vm=0.0, feng=0.0, **k):
        s.far = c.dist; s.use(area); u = dict(pk=0.0, vk=0.0, vm=0.0, feng=feng, vt=t, rt=CLK[0], rk=RK)
        if pic is not None:
            a, b, e = pic
            if s.pics != (a, b): s.texture("pa", comp(a)); s.texture("pb", comp(b)); s.pics = (a, b)
            u.update(pk=pk, pe=e, pbb=UB)
        if water is not None: u.update(vk=vk, vlev=level(water), vml=level(mark) if mark else 0.0, vm=vm)
        for n, i in (("pa", 12), ("pb", 13)): s.T[n].use(i); s.pq[n].value = i
        s.set(s.pq, **u); s.draw(c, **{**dict(coast=.85, lights=.75, calm=(-1.45, .05, .90, .42)), **k})
G = Film(); D = np.load(f"{LK}/data.npz"); Z = np.load(f"{DR}/misc/uk.npz"); PT = json.load(open(f"{DR}/misc/pts.json"))
level = lambda p: float(np.interp(p / 100, np.linspace(0, 1, 201), D["lev"]))
def path(keys):
    """one camera through (time, lon, lat, distance, shift x, shift y)"""
    k = np.array(keys, float); k[:, 3] = np.log(k[:, 3]); f = PchipInterpolator(k[:, 0], k[:, 1:]); a, z = k[0, 0], k[-1, 0]; return lambda t: (lambda v: Cam(v[0], v[1], float(np.exp(v[2])), 0, 0, 34, shift=(float(v[3]), float(v[4]))))(f(np.clip(t, a, z)))
def end(b=.6, **k):
    """soft glow from space, very little close in"""
    q = float(np.clip((5200 - G.far) / 2900, 0, 1)); v = {**dict(bloom=b, th=.55, vig=.15, sat=1.1), **k}; v["bloom"] = mix(b, min(b, .38), q); v["th"] = mix(v["th"], .95, q); v["vig"] = mix(v["vig"], .08, q); return G.end(**v)

# ── words on the picture ──
def words(im, t, a, z, top, title, sub="", y=150, x=110, size=112, col=IVORY, topcol=GOLD):
    z -= .32; k = fade(t, a, z)
    if k < .004: return
    text(im, x + 4, y, top, "b", 38, topcol, k); y += 66
    for i, l in enumerate(title.split("\n")): rise(im, t, a + .08 * i, z, x, y, l, "d", size, col); y += int(size * 1.08)
    y += int(size * .28)
    for i, l in enumerate(sub.split("\n") if sub else []): rise(im, t, a + .3 + .08 * i, z, x + 4, y, l, "s", 40, SAND, by=12); y += 56
def big(im, t, a, z, x, y, s, size, col=IVORY, an="l"): rise(im, t, a, z, x, y, s, "d", size, col, an)
def small(im, t, a, z, x, y, s, size=44, col=IVORY, an="l"): rise(im, t, a, z, x, y, s, "s", size, col, an, by=12)
def credit(im, s, a=1.0): text(im, 110, 1346, "Weather Wrapped", "d", 32, IVORY, .95 * a); text(im, 110 + width("Weather Wrapped", "d", 32) + 26, 1355, s, "s", 24, SAND, .88 * a)
def tag(im, c, lo, la, dx, dy, s, sm, k, col=GOLD, size=92, an="l"):
    """a place, a fine line, and its words"""
    if k < .01: return
    (x, y), ok = G.px(c, lo, la); q = im.shape[0] / 1440
    if not ok: return
    X, Y = x + dx, y + dy; w = width(s, "d", size) / 2; X = min(X, 2430 - 2 * w); yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]].astype(np.float32) / q; im[:] = (im * (1 - .80 * k * np.exp(-((xx - X - (18 + w) * (1 if an == "l" else -1)) / (w * 1.25)) ** 4 - ((yy - Y) / 150) ** 4))[..., None]).astype(np.uint8); L = np.zeros(im.shape[:2], np.uint8); P = lambda a, b: (int(a * q * 16), int(b * q * 16)); cv2.line(L, P(x, y), P(X, Y), 255, max(1, int(3 * q)), cv2.LINE_AA, 4); cv2.circle(L, P(x, y), int(9 * q * 16), 255, -1, cv2.LINE_AA, 4); m = L[..., None] / 255. * k; im[:] = (im * (1 - m) + np.array(IVORY) * m).astype(np.uint8)
    o = 18 if an == "l" else -18; text(im, X + o, Y - size * .62, s, "d", size, col, k, an); sm and text(im, X + o, Y + size * .62, sm, "s", 38, IVORY, k, an)
def key(im, t, a, stops, label, y=1215, x=114, w=560):
    k = fade(t, a); s = w / len(stops); q = im.shape[0] / 1440
    if k < .01: return
    text(im, x, y - 42, label, "s", 28, SAND, k)
    for i, (n, c) in enumerate(stops): r = np.s_[int(y * q):int((y + 16) * q), int((x + i * s) * q):int((x + (i + 1) * s - 3) * q)]; im[r] = (im[r] * (1 - k) + np.array(c) * k).astype(np.uint8); text(im, x + i * s, y + 28, n, "b", 25, SAND, k)
MON = "January February March April May June July August September October November December".split()
DAY = lambda s: int((np.datetime64(f"2026-{s}") - np.datetime64("2026-01-01")).astype(int))
def date(d): s = str(np.datetime64("2026-01-01") + int(d + .02)); return f"{int(s[8:10])} {MON[int(s[5:7]) - 1]}"
def day(im, t, a, z, d, top, y=150): k = fade(t, a, z); text(im, 114, y - 4, top, "b", 38, GOLD, k); text(im, 110, y + 62, date(d), "d", 130, IVORY, k)

# ── real weather, hour by hour: ECMWF, July and December 2026 ──
BOX = (-100., 20., 30., 90.); LA5, LO5 = 90 - np.arange(141) * .5, -100 + np.arange(261) * .5
@lru_cache(2)
def wx(n):
    z = np.load(f"{LK}/{n}.npz"); t = z["t"].astype("datetime64[h]"); return dict(t0=t[0], h=(t - t[0]).astype(float), msl=z["msl"].astype(np.float32) / 10, u=z["u250"][:, ::2, ::2].astype(np.float32) / 10, v=z["v250"][:, ::2, ::2].astype(np.float32) / 10, tp=z["tp"].astype(np.float32) / 100)
@lru_cache(60)
def msl(n, i): return cv2.GaussianBlur(wx(n)["msl"][i], (0, 0), 3)
def pressure(n, h): X = wx(n); i = int(np.clip(h // 3, 0, len(X["h"]) - 2)); u = float(np.clip(h / 3 - i, 0, 1)); return msl(n, i) * (1 - u) + msl(n, i + 1) * u
@lru_cache(8)
def drift(n, i):
    """how the rain moves from one three hours to the next, so it is carried along and not faded"""
    X = wx(n)["tp"]; g = lambda a: np.clip(np.sqrt(np.maximum(cv2.GaussianBlur(a, (0, 0), 1.6), 0) / 8) * 255, 0, 255).astype(np.uint8); o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); a, b = g(X[i]), g(X[i + 1]); return cv2.GaussianBlur(o.calc(a, b, None), (0, 0), 5), cv2.GaussianBlur(o.calc(b, a, None), (0, 0), 5)
YY, XX = np.mgrid[0:281, 0:521].astype(np.float32)
def rainfield(n, h):
    X = wx(n)["tp"]; x = np.clip(h / 3 - .5, 0, len(X) - 1.001); i = int(x); u = float(x - i); f, b = drift(n, i); m = lambda a, d, k: cv2.remap(cv2.GaussianBlur(np.maximum(a, 0), (0, 0), 1.0), XX - d[..., 0] * k, YY - d[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return m(X[i], f, u) * (1 - u) + m(X[i + 1], b, 1 - u) * u
WET = [(.3, (18, 52, 120)), (.7, (20, 92, 168)), (1.5, (36, 150, 196)), (3, (96, 206, 218)), (6, (190, 240, 238)), (12, (255, 255, 250))]
RAINT = PL.lut(WET, 0, 14, 1.0, .85)
def isob(n, h, al): return (pressure(n, h), BOX, 4.0, al, 1.5, (.80, .88, 1.0))
@lru_cache(3)
def silk(n, h0, rate, sec, cnt=9000, reach=330., box=(-85, 25, 28, 78)):
    X = wx(n); return Air(X["u"], X["v"], LA5, LO5, X["h"], lambda k: h0 + max(k, 0) / 60 * rate, int(sec * 60) + 2, n=cnt, reach=reach, box=box, height=10.)
hours = lambda n, s: float((np.datetime64(s) - wx(n)["t0"]) / np.timedelta64(1, "h"))
@lru_cache(None)
def highs():
    """where the air is heaviest near Britain, hour by hour, smoothed"""
    h = np.arange(0, wx("july")["h"][-1], 2.0); la, lo = 90 - np.arange(281) * .25, -100 + np.arange(521) * .25; m = (la[:, None] > 44) & (la[:, None] < 66) & (lo[None] > -26) & (lo[None] < 12); r = []
    for x in h: f = np.where(m, pressure("july", x), 0); i = np.unravel_index(f.argmax(), f.shape); r.append((lo[i[1]], la[i[0]], f[i]))
    return h, np.stack([gaussian_filter1d(np.array(r)[:, k], 5) for k in range(3)], 1)

# ── the land from space, clouds taken out: one real picture at a time, swept in, never faded ──
UB = (-9.0, 49.6, 3.4, 59.2); UK = [d for d in PT["uk"] if d <= "2026-11-26"]; UD = np.array([DAY(d[5:]) for d in UK], float)
@lru_cache(4)
def comp(i):
    a = cv2.imread(f"{DR}/misc/uk_{UK[i]}.jpg")[..., ::-1]; h, w = a.shape[:2]; lo = np.linspace(UB[0], UB[2], w, dtype=np.float32)[None]; la = np.linspace(UB[3], UB[1], h, dtype=np.float32)[:, None]; ir = (la > 51.2) & (la < 55.48) & (lo < -5.95 + .55 * np.clip((54.9 - la) / .5, 0, 1)); k = np.clip((lo + 8.7) / .3, 0, 1) * np.clip((59.1 - la) / .3, 0, 1) * (1 - ir); f = a.astype(np.float32); m = f.mean(2, keepdims=True); f = np.clip(m + (f - m) * .92, 0, 255); return np.dstack([f, cv2.GaussianBlur((k * 255).astype(np.float32), (0, 0), 2)]).astype(np.uint8)
def land(d, every=1.0, hold=.12):
    """the picture before and after day d, and how far the new one has swept from east to west"""
    i = int(np.clip(np.searchsorted(UD, d, "right") - 1, 0, len(UD) - 2)); u = np.clip((d - UD[i]) / (UD[i + 1] - UD[i]), 0, 1); return i + 1, i, 2.2 - float(ease((u - hold) / (1 - 2 * hold))) * 8.6

# ── gauges, wells, lakes ──
GM, GLA, GLO = Z["m"], Z["la"], Z["lo"]; CK = np.array(PT["chalk"]); GP = lambda c, k=1.0: 1350 / c.dist * k
def drops(c, mm, gain=1.0, size=1.0):
    """each gauge a light: ember when dry, bigger and bluer with every millimetre"""
    q = np.stack([np.interp(mm, (0, 4, 12, 45, 110, 260, 480), [x[i] for x in ((255, 120, 50), (255, 160, 80), (250, 220, 170), (120, 225, 235), (50, 165, 255), (80, 130, 255), (170, 200, 255))]) for i in range(3)], -1); o = np.argsort(mm); r = size * (.0048 + .0008 * np.sqrt(np.maximum(mm, 0))) * GP(c); G.lights_at(c, GLO[o], GLA[o], (lin(q) * 1.7 * gain)[o], r[o], .92)
def wells(c, t, col, g=1.0, r=.0078): tw = .80 + .20 * np.sin(t * 1.4 + np.arange(len(CK)) * 2.4); col = np.broadcast_to(lin(col), (len(CK), 3)); G.lights_at(c, CK[:, 1], CK[:, 0], col * 2.3 * tw[:, None], r * GP(c) ** .5, .95 * g)
LAKE = np.array([(55.18, -2.50), (54.52, -2.80), (54.53, -3.07), (53.38, -1.73), (52.65, -.66), (52.30, -.32), (52.32, -.87), (53.06, -1.63), (52.81, -1.90), (52.33, -1.33), (51.82, .87), (51.65, .50), (51.07, .39), (51.05, -.10), (51.21, .13), (51.75, -1.35), (51.48, -.54), (51.63, -.02), (51.34, -2.61), (51.07, -3.35), (51.06, -3.47), (50.70, -4.23), (50.51, -4.58), (50.19, -5.20), (50.50, -4.04), (54.00, -2.42), (54.19, -1.90), (54.08, -1.91), (54.66, -2.32), (54.86, -1.97)])
table = lambda rgb, a, n: np.concatenate([np.zeros((1, 4), np.float32), np.concatenate([np.broadcast_to(np.asarray(rgb, np.float32), (n, 3)), np.broadcast_to(np.asarray(a, np.float32).reshape(-1, 1), (n, 1))], 1)])
NAMES = list(D["names"]); NOW = [n for n in NAMES if n not in ("Cumbria and Lancashire", "Greater Manchester Merseyside and Cheshire", "North East")]; J29 = ("Thames", "Hertfordshire and North London", "Devon Cornwall and the Isles of Scilly", "Wessex", "East Anglia", "West Midlands", "Solent and South Downs")
EAST = {n: max(np.array(r)[:, 0].mean() for r in PT["areas"][n]) for n in NAMES}
ENG = lambda lo=-1.9, la=52.75, d=1420, sx=.78, sy=0.0: (lo, la, d, sx, sy)
JETG = dict(gain=.62, width=.0024, floor=16., full=66.)

# ═════════════ scenes ═════════════
def hook(t):
    q = cue("hook1", "london") - .3; z = b0("hook2") - .2; h0 = hours("dec", "2026-12-20T12"); h = h0 + t * 5; c = path([(-1, -30, 44, 9800, .66, -.10), (1.6, -20, 48, 6800, .62, -.05), (q, -5, 52.4, 2500, .52, 0), (z + 1, -2.2, 52.0, 1500, .42, 0)])(t); G.ground(c, field=(rainfield("dec", h), BOX, RAINT, .95), lights=1.0, hush=.75, calm=(-1.45, .1, .75, .6)); silk("dec", h0, 5, z + 1.2).draw(G, c, t * 60, JET, **JETG); im = end(.85, sat=1.05)
    words(im, t, .15, q - .15, "England, December 2026", "It's been\nraining\nfor weeks", y=430, size=176); tag(im, c, -.12, 51.5, -130, 330, "Hosepipe ban", "all of London, 24 December", fade(t, q), size=112); words(im, t, q + .15, 1e9, "And yet", "Nine water\ncompanies\nstill have\nbans", y=400, size=128); credit(im, f"Jet stream and rain, 20 and 21 December: ECMWF. Hosepipe bans: {EA}, 24 December"); return im
def still(t):
    a = b0("hook2") - .2; k = cue("hook2", "where") - .3; c = path([(a - 1, *ENG(d=1650)), (S["lake"] + 1, *ENG(d=1380))])(t); o = sorted(NOW, key=lambda n: -EAST[n]); al = np.zeros(14); 
    for i, n in enumerate(o): al[NAMES.index(n)] = ease((t - a - .3 - i * .12) / .7) * .92
    al *= .90 + .10 * np.sin(t * 1.6 + np.arange(14)); hue = np.linspace(0, 1, 14)[:, None]; C = lin((255, 128, 52)) * (1 - hue) + lin((255, 92, 74)) * hue; G.ground(c, "area", cells=table(C, al, 14), seam=1.2, seamc=(1.0, .86, .62), lights=.8, hush=.55); im = end(.65)
    words(im, t, a + .3, k, "Still officially in drought", "11 of 14", "areas of England", y=430, size=230, col=GOLD); words(im, t, k, 1e9, "So here's the question", "Where is\nall that rain\ngoing?", y=400, size=170); credit(im, f"Drought status, 24 December 2026: {EA}"); return im
@lru_cache(4)
def photo_(n): return cv2.imread(f"{DR}/s2/{n}.jpg")[..., ::-1]
def photo(n, cx, cy, zm):
    """a Sentinel-2 picture in the film's own light: a little cooler, darker at the edges"""
    a = photo_(n); h, w = a.shape[:2]; s = w * zm / W; M = np.float32([[s, 0, cx * w - s * W / 2], [0, s, cy * h - s * H / 2]]); f = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255; m = f.mean(2, keepdims=True); f = m + (f - m) * .78; return np.clip(f * np.array((1.0, .96, 1.06), np.float32) * 1.35, 0, 1)
@lru_cache(1)
def edge(): y, x = np.mgrid[0:H, 0:W].astype(np.float32); r = np.hypot((x / W - .56) * 1.25, (y / H - .5) * 1.05); v = np.clip(1.12 - (r / .72) ** 2.6, 0, 1); return (v * np.clip(.30 + (x / W) * 2.0, 0, 1))[..., None]
def lake(t):
    a, z = S["lake"], S["green"]; q = cue("lake1", "same") - .3; p = cue("lake1", "18") - .4; br = cue("lake1", "bridge") - .4; u = (t - a) / (z - a); cx, cy, zm = .47 + .02 * u, .50, mix(.50, .24, ease(u) * .7 + .3 * u); A_ = photo("wb07", cx, cy, zm); e = float(ease((t - q) / 2.2)); f = A_
    if e > 0: x = np.arange(W, dtype=np.float32)[None, :, None] / W; k = np.clip((e * 1.1 - .05 - x) * 160 + .5, 0, 1); f = A_ * (1 - k) + photo("wb10", cx, cy, zm) * k + np.array((1, .82, .5), np.float32) * np.exp(-((e * 1.1 - .05 - x) * 190) ** 2) * (.9 if e < 1 else 0)
    v = edge(); im = (np.clip(f * v + np.array((.022, .035, .08), np.float32) * (1 - v), 0, 1) * 255).astype(np.uint8); words(im, t, a + .2, q + .2, "Wimbleball, on Exmoor", "July", y=430, size=230); words(im, t, q + .9, p, "The same place", "October", y=430, size=230); words(im, t, p, br, "On 4 October", "18% full", "This picture is from the 17th.", y=430, size=230, col=GOLD); words(im, t, br, 1e9, "18% full", "A bridge from\nthe bottom\nof the lake", y=430, size=140); credit(im, f"9 July and 17 October 2026: contains modified Copernicus Sentinel data 2026. Level: {EA}"); return im
def mix(a, b, u): return a + (b - a) * float(u)
def green(t):
    a, b, z = S["green"], b0("green2"), S["july"]; f = cue("green2", "first") - .5; d = mix(DAY("06-23"), DAY("08-16"), np.clip((t - f) / (cue("green2", "spain") - .3 - f), 0, 1)); c = path([(a - 1, -3.2, 54.3, 2150, .55, 0), (b, -2.6, 53.6, 1800, .58, 0), (z + 1, -1.7, 52.7, 1380, .62, 0)])(t); sp = cue("green2", "spain") - .5; G.ground(c, pic=land(d), pk=float(ease((t - a + .3) / .9)), lights=.35, hush=.9); im = end(.35, th=.8); day(im, t, a + .3, 1e9, d, "Britain from space, with the clouds taken out", y=430); big(im, t, sp, 1e9, 110, 680, "Or is it Spain?", 128, GOLD); credit(im, "NASA GIBS, MODIS and VIIRS: the clearest views from each three weeks"); return im
def july(t):
    a, z = S["july"], S["high"]; f = cue("july1", "february") - .4; q = cue("july1", "july") - .45; s = (55.8 - GLA) * .10; v0 = ease((t - cue("july1", "bigger") + .2 - s) / 1.5); u0 = 1.0; u1 = ease((t - q - s) / 1.1); mm = (12 * (1 - v0) + GM[:, 31:59].sum(1) * v0) * (1 - u1) + GM[:, 181:212].sum(1) * u1; g = cue("july1", "six") - .35; r = cue("july1", "driest") - .3
    c = path([(a - 1, *ENG(d=1550)), (z + 1, *ENG(d=1330))])(t); G.ground(c, lights=.14, coast=.95); drops(c, mm); im = end(.75); words(im, t, a + .5, f, "821 of them, all across England", "Each light\nis a real\nrain gauge", "Bigger and bluer: more rain.", y=400, size=150); words(im, t, f, q, "All the rain of one month", "February", "Bigger and bluer: more rain.", y=430, size=190, col=WATER); words(im, t, q + .1, g, "The same gauges", "July", "Small and orange: almost none.", y=430, size=230, col=GOLD); words(im, t, g, r, "All of July, all of England", "6.5 mm", y=430, size=230, col=GOLD); words(im, t, r, 1e9, "6.5 mm", "The driest July\nsince records\nbegan, in 1836", "In the south east: 0.7 mm.\nThinner than a bank card.", y=400, size=132); credit(im, f"Gauges: {EA}. Totals and record: {MO}"); return im
def high(t):
    a, z = S["high"], S["thirst"]; h0 = hours("july", "2026-07-10T18"); rate = 5.0; h = h0 + max(t - a, 0) * rate; k = cue("high1", "high") - .4; m = cue("high1", "h") - .5; b = b0("high2"); r = cue("high2", "round") - .5; s = cue("high2", "sunniest") - .4
    c = path([(a - 1, -14, 50, 7600, .52, -.04), (k + 1.5, -9, 53.5, 5000, .46, 0), (b, -8, 54.5, 4300, .42, 0), (z + 1, -6.5, 55, 3700, .42, 0)])(t); g = float(ease((t - k) / 1.4)); G.ground(c, field=(rainfield("july", h), BOX, RAINT, .95), iso=isob("july", h, .62 * g), lights=.9, hush=.75); silk("july", h0, rate, z - a + 1.6).draw(G, c, max(t - a, 0) * 60, JET, **{**JETG, "gain": .50}); im = end(.7, sat=1.05)
    T_, P_ = highs(); lo, la, p = [float(np.interp(h, T_, P_[:, i])) for i in range(3)]; (x, y), ok = G.px(c, lo, la); kk = fade(t, m)
    if ok: text(im, x, y - 125, "H", "d", 210, GOLD, kk, "m"); text(im, x, y + 105, f"{p:.0f}", "b", 44, IVORY, kk, "m")
    dd = date(DAY("07-10") + h / 24); words(im, t, a + .2, k, dd, "What was\nkeeping the\nrain away?", y=430, size=132); words(im, t, k, b - .2, dd, "High\npressure", "H marks the middle of it.\nInside, the clouds melt away.", y=430, size=170, col=GOLD); words(im, t, b - .1, r, dd, "The rain\nwas out there", "Blue is the rain, coming in\noff the Atlantic.", y=430, size=132); words(im, t, r, s, dd, "Round,\nnot through", y=430, size=170, col=WATER); words(im, t, s, 1e9, dd, "England's\nsunniest July\non record", y=430, size=132, col=GOLD); credit(im, f"Pressure at sea level every 4 hPa, rain and jet stream: ECMWF. Sunshine: {MO}"); return im
@lru_cache(None)
def motes(): r = np.random.default_rng(5); e = cv2.imread(f"{LK}/eng.png", 0); y, x = np.where(e[::4, ::4] > 0); i = r.integers(0, len(y), 1700); hh, ww = e[::4, ::4].shape; return -11 + (x[i] + r.random(1700)) / ww * 13.2, 61 - (y[i] + r.random(1700)) / hh * 11.3, r.random(1700), .6 + .4 * r.random(1700)
def disc(cx, cy, r, col, k):
    """a round light whose area is the amount"""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32) / Q; d = np.hypot(x - cx, y - cy); e = np.clip((r - d) / 1.6 + .5, 0, 1); return (e * (.32 + .68 * np.clip(d / max(r, 1), 0, 1) ** 2.4) + np.exp(-np.maximum(d - r, 0) / (16 + r * .10)) * .20 * (1 - e))[..., None] * lin(col).astype(np.float32) * k
def thirst(t):
    a, b, z = S["thirst"], b0("thirst2") - .2, S["flash"]; p0 = cue("thirst1", "pulls") - .5; k = cue("thirst2", "less") - .3; m = cue("thirst2", "150") - 1.0; pd = cue("thirst2", "paid") - .5; c = path([(a - 1, *ENG(d=1400)), (b, -1.2, 52.4, 1250, .58, 0), (z + 1, -.4, 51.7, 900, .50, .02)])(t); i = int(np.searchsorted(UD, DAY("08-04"))); n = float(ease((t - b) / .9)); G.ground(c, pic=(i, i, -20.), pk=1 - .86 * n, lights=.3, hush=.9); lo, la, p, w = motes(); u = (p + t * .20 * w) % 1; g = float(ease((t - p0) / 1.0)) * (1 - n); e = np.sin(np.pi * u) ** .9 * g
    if g > .01: G.lights_at(c, lo + .05 * np.sin(u * 5 + p * 40), la + u * .34, lin((255, 226, 180)) * 2.2, .0032 + .0022 * (1 - u), e)
    x0, x1, y0 = 1010, 1770, 730; v1 = float(ease((t - m) / 1.8)); R1 = 385; R0 = R1 * (0.7 / 150) ** .5
    if t > k: G.image(disc(x0, y0, R0, (90, 210, 255), 1.7 * float(ease((t - k) / .5))))
    if v1 > 0: G.image(disc(x1, y0, R1 * v1 ** .5, (255, 136, 48), .95))
    im = end(.6, th=.7); words(im, t, a + .2, b, "The other half of a drought", "Thirst", "Sun and warm wind, pulling water\nback out of the ground.", y=430, size=210, col=GOLD); words(im, t, b + .1, pd, "South east England, July", "What fell,\nwhat could\ngo back up", y=430, size=120); words(im, t, pd, 1e9, "South east England, July", "Paid one,\nbilled 150", "Each circle is to scale.", y=430, size=132, col=GOLD)
    kk = fade(t, k + .1); text(im, x0, y0 + 60, "0.7 mm", "d", 92, WATER, kk, "m"); text(im, x0, y0 + 172, "fell", "s", 40, IVORY, kk, "m"); kk = fade(t, m + .4); text(im, x1, y0 - 95, "150 mm", "d", 150, IVORY, kk, "m"); text(im, x1, y0 + 78, "the sky could take", "b", 46, IVORY, kk, "m"); credit(im, f"Rain: {MO}. Thirst, the most the sun and air could take: ERA5 via Open-Meteo.com. Land: NASA GIBS"); return im
def flash(t):
    a, z = S["flash"], S["res"]; q, m, n = cue("flash1", "six") - .1, cue("flash1", "half") - .3, cue("flash1", "flash") - .4; c = path([(a - 1, *ENG(d=1560)), (z + 1, *ENG(d=1350))])(t); o = sorted(J29, key=lambda x: -EAST[x]); al = np.zeros(14); on = q + .45 * (m - q)      # all seven were declared on the one day, 29 July
    for i, x in enumerate(o): al[NAMES.index(x)] = ease((t - on - i * .09) / .5) * .92
    d = DAY("07-23") + 6 * float(np.clip((t - q) / (on - .1 - q), 0, 1)); G.ground(c, "july29", cells=table(lin((255, 96, 58)), np.append(al, 0) * (.88 + .12 * np.sin(t * 2.2)), 15), seam=1.2, seamc=(1.0, .86, .62), lights=.8, hush=.55); im = end(.65); day(im, t, a + .2, 1e9, d + .01, "Areas officially in drought"); e = cue("flash1", "not") - .3; words(im, t, e, q, "", "None", y=560, size=230); words(im, t, m, n, "", "Over half", "of England", y=560, size=180, col=GOLD); words(im, t, n, 1e9, "", "A flash\ndrought", y=560, size=190, col=GOLD); credit(im, f"Drought status and areas: {EA}"); return im
def vessel(t, a, z, v, top, sub, mark=0.0, tail=""):
    c = path([(a - 1, *ENG(d=1420)), (z + 1, *ENG(d=1330))])(t); G.ground(c, water=v, t=t, mark=86, vm=mark, lights=.35, coast=.55, night=1.0); im = end(.6); k = fade(t, a + .1); text(im, 114, 426, top, "b", 38, GOLD, k); s = f"{v:.0f}"; text(im, 110 + 300, 492, s, "d", 270, IVORY, k, "r"); text(im, 110 + 316, 492, "% full", "d", 150, IVORY, k, dy=108); [small(im, t, a + .4 + .1 * i, 1e9, 114, 830 + 56 * i, l, 40, SAND) for i, l in enumerate(sub.split("\n"))]; return im, c
def drain(t):
    a, z = S["res"], S["year"]; k, m = cue("res2", "87") - .1, cue("res2", "54") - .3; v = mix(87.0, 54, ease((t - k - .3) / (m - k + .4))); im, c = vessel(t, a, z, v, "All of England's reservoirs", "drawn as one: England itself,\nfilled to the same share."); credit(im, f"Reservoir storage, 23 June to 6 October 2026: {EA}"); return im
PCT = [(0, (255, 62, 110)), (45, (255, 92, 74)), (60, (255, 146, 66)), (75, (255, 200, 112)), (90, (246, 232, 200)), (110, (150, 226, 226)), (135, (58, 172, 214)), (165, (34, 108, 220)), (200, (70, 70, 220))]
def share(a, b): p = D["mm"][:, a:b].sum(1) / D["nm"][:, a:b].sum(1) * 100; k = np.searchsorted([s[0] for s in PCT], p, "right") - 1; return lin(np.array([s[1] for s in PCT]))[k]
def year(t):
    a, z = S["year"], S["rain"]; j, s = cue("year1", "january", 1) - .4, cue("year1", "but") - .1; n = cue("year1", "more") - .3; wr = cue("year1", "wrong") - 1.4; c = path([(a - 1, *ENG(d=1520)), (z + 1, *ENG(d=1300))])(t); e0, e1 = float(ease((t - j) / .8)), float(ease((t - s - .3) / 1.0)); C = share(0, 11) * (1 - e0) + share(0, 2) * e0; C = C * (1 - e1) + share(3, 9) * e1; N_ = len(C); G.ground(c, "cat", cells=table(C, .90 * float(ease((t - a) / .9)), N_), seam=1.0, seamc=(.02, .04, .09), lights=.45, hush=.95); im = end(.5)
    words(im, t, a + .2, n, "January to November", "Add up all\nthe rain", y=430, size=150); words(im, t, n, wr, "January to November", "92%", "of England's normal rain", y=430, size=300); words(im, t, wr, j, "January to November: 92%", "It just came\nat the wrong\ntime", y=430, size=140); words(im, t, j, s + .2, "January and February", "159%", "of normal", y=430, size=300, col=WATER); words(im, t, s + .4, 1e9, "April to September", "62%", "of normal", y=430, size=300, col=GOLD); key(im, t, a + .6, [(str(v) if v else "", q) for v, q in PCT], "Rain on each river's own land, % of normal"); credit(im, f"Gauges and river areas: {EA}. Averages 1991 to 2020 and totals: {MO}"); return im
# ── all the rain since 1 October, between the gauges as well as at them ──
GB = (-7.0, 49.7, 2.4, 56.2); SUMC = [(0, (28, 40, 92)), (25, (34, 74, 150)), (50, (36, 112, 190)), (100, (40, 156, 204)), (150, (86, 200, 206)), (200, (160, 224, 190)), (250, (240, 232, 168)), (300, (255, 196, 104)), (400, (255, 132, 84)), (500, (240, 74, 120)), (650, (190, 70, 190))]
@lru_cache(None)
def spread():
    from scipy.spatial import cKDTree
    gx, gy = np.meshgrid(np.arange(GB[0], GB[2], .04), np.arange(GB[3], GB[1], -.04)); C = np.cos(np.radians(53)); d, i = cKDTree(np.c_[GLO * C, GLA]).query(np.c_[gx.ravel() * C, gy.ravel()], k=10); w = 1 / (d + .05) ** 2; w /= w.sum(1, keepdims=True); e = cv2.imread(f"{LK}/eng.png", 0); r = np.clip(((61 - gy) / 11.3 * e.shape[0]).astype(int), 0, e.shape[0] - 1); q = np.clip(((gx + 11) / 13.2 * e.shape[1]).astype(int), 0, e.shape[1] - 1); return i, w, gx.shape, (e[r, q] > 0) * np.cos(np.radians(gy))
SUM = np.cumsum(np.nan_to_num(GM[:, 273:355]), 1).astype(np.float32); SUM = np.concatenate([np.zeros((len(SUM), 1), np.float32), SUM], 1)
def total(d): x = float(np.clip(d, 0, 81.999)); k = int(x); g = SUM[:, k] * (1 - x + k) + SUM[:, k + 1] * (x - k); i, w, sh, e = spread(); f = cv2.GaussianBlur((g[i] * w).sum(1).reshape(sh).astype(np.float32), (0, 0), 1.3); return f, float((f * e).sum() / e.sum())
SUMT = PL.lut(SUMC, 0, 800, 1.0, .93)
def again(t):
    a, z = S["rain"], b0("rain2") - .2; g0 = cue("rain1", "october") - .5; g1 = cue("rain1", "meter|metre") - .2; d = 82 * float(np.clip((t - g0) / (g1 - g0), 0, 1)); f, m = total(d); sp = cue("rain1", "space") - .2; is_ = b1("rain1") - 1.0; k_ = float(ease((t - sp) / .9)); c = path([(a - 1, *ENG(d=1340)), (z + 1, *ENG(d=1460))])(t); G.ground(c, "eng", pic=land(UD[-1] - .01), pk=k_, field=(f, GB, SUMT, float(ease((t - a + .2) / .8)) * (1 - k_)), feng=1.0, lights=.35, hush=.9); im = end(.45); k = fade(t, a + .2, sp - .1); text(im, 114, 326, "All the rain since 1 October, added up", "b", 38, GOLD, k); text(im, 110, 392, date(min(273 + d, 354)), "d", 150, IVORY, k); s_ = f"{m:.0f}"; text(im, 110, 620, s_, "d", 230, WATER, k); text(im, 110 + width(s_, "d", 230) + 24, 620, "mm", "d", 110, WATER, k, dy=112); text(im, 114, 900, "England average so far", "s", 40, SAND, k); kk = fade(t, cue("rain1", "northwest") - .4, sp - .1); kk > 0 and tag(im, c, -3.15, 54.48, -560, -330, "Over 500 mm", "in the Lake District", kk, col=ROSE, size=80, an="r")
    if t < sp + .2: key(im, t, a + .5, [(str(v), q) for v, q in SUMC], "Total rain, mm", w=700)
    words(im, t, sp, is_, "From space, late November", "Green again", y=430, size=170); words(im, t, is_, 1e9, "From space, late November", "Isn't it?", y=430, size=190, col=GOLD); credit(im, f"Gauges: {EA}, to 21 December; filled in between them by us. Land: NASA GIBS, clearest views to 26 November"); return im
CHALK = np.array([0, .0, .0])
def three(t):
    a, z = b0("rain2") - .2, S["soil"]; k = cue("rain2", "three") - .3; o = cue("rain2", "order") - .8; c = path([(a - 1, *ENG(d=1440)), (z + 1, *ENG(d=1330))])(t); s = [float(ease((t - k - i * .45) / .6)) for i in range(3)]; dim = 1 - float(ease((t - k + .2) / .6)); i = int(len(UD) - 2); G.ground(c, "both", pic=(i + 1, i, -20.), pk=.80 * dim, cells=table(np.stack([lin((70, 214, 255)) * s[2] + lin((206, 116, 58)) * (1 - s[2]), lin((206, 116, 58))]), np.array([max(.80 * s[0], .9 * s[2]), .80 * s[0]]), 2), seam=0.0, lights=.4, hush=.9, coast=.9)
    if s[1] > 0: tw = .85 + .15 * np.sin(t * 2 + np.arange(len(LAKE))); G.lights_at(c, LAKE[:, 1], LAKE[:, 0], lin((225, 240, 255)) * 2.6 * tw[:, None], .0135 * s[1], .97)
    im = end(.65); words(im, t, a + .2, k - .1, "From space", "Green, but\nonly skin\ndeep", y=430, size=170)
    for j, (n, col, m) in enumerate((("The soil", DRY, "all over"), ("The lakes", (130, 175, 255), "the bright dots"), ("The chalk", WATER, "the blue band"))): y = 400 + j * 240; kk = fade(t, k + j * .45); text(im, 110, y, str(j + 1), "d", 150, col, kk); text(im, 235, y + 6, n, "d", 130, IVORY, kk); text(im, 240, y + 158, m, "s", 38, SAND, kk)
    credit(im, "Chalk: contains British Geological Survey materials, UKRI 2026. Lakes: some of England's main reservoirs"); return im
SOIL = [(0, (30, 120, 200)), (10, (70, 190, 215)), (25, (190, 226, 205)), (45, (255, 214, 130)), (70, (255, 158, 70)), (100, (244, 96, 60)), (130, (214, 50, 84))]
def soft(stops, lo, hi, al=.92): q = np.linspace(lo, hi, 1024); v = [s[0] for s in stops]; return (lo, hi), np.concatenate([lin(np.stack([np.interp(q, v, [s[1][i] for s in stops]) for i in range(3)], -1)), np.full((1024, 1), al)], 1).astype(np.float32)
SOILT = soft(SOIL, 0, 150); SMD = D["smd"].astype(np.float32)
def dryness(d): x = np.clip(d / 2, 0, SMD.shape[2] - 1.001); i = int(x); return SMD[..., i] * (1 - x + i) + SMD[..., i + 1] * (x - i)
def soil(t):
    a, z = S["soil"], S["fill"]; p = cue("soil1", "parts") - .3; w = cue("soil1", "two|2") - .3; e = cue("soil1", "until") - .3; b = b0("soil2") - .2; T_ = [a, p - .4, p + .5, e, b, b1("soil2") - .6]; D_ = [DAY("08-05"), DAY("08-05"), DAY("10-01"), DAY("10-04"), DAY("11-08"), DAY("12-18")]; d = float(PchipInterpolator(T_, np.array(D_, float))(np.clip(t, T_[0], T_[-1]))); c = path([(a - 1, *ENG(d=1450)), (z + 1, *ENG(d=1300))])(t); G.ground(c, "eng", field=(dryness(d), (-8., 49.5, 2.5, 59.), SOILT, float(ease((t - a + .3) / .8))), feng=1.0, lights=.6, hush=.9); im = end(.5)
    words(im, t, a + .2, p, "1  The soil", "A dry\nsponge", y=330, size=190, col=GOLD); words(im, t, p, e, "1  The soil", "100 mm", "just to be damp again.\nTwo months of rain.", y=330, size=220, col=GOLD); words(im, t, e, b, "1  The soil", "Until it's full,\nnothing gets\npast", y=330, size=130); words(im, t, b, 1e9, "1  The soil", "Nearly full\nin the west", "The east is catching up.", y=330, size=150, col=WATER); k = fade(t, a + .3); text(im, 114, 1060, date(d), "d", 64, IVORY, k); key(im, t, a + .5, [(str(v) if v else "full", q) for v, q in SOIL], "Water missing from the soil, mm"); credit(im, "Our estimate from ERA5 rain and evaporation, via Open-Meteo.com, to 18 December 2026"); return im
def fill(t):
    a, z = S["fill"], S["chalk"]; k, m = cue("fill1", "54") - .2, cue("fill1", "73") + .2; n = cue("fill1", "86") - 1.2; v = mix(54, 72.7, ease((t - k) / (m - k + .6))); g = fade(t, n); im, c = vessel(t, a, z, v, "2  The reservoirs", "All of England's, drawn as one.", g); (x, y), _ = G.px(c, 1.2, level(86)); text(im, 2470, y - 100, "86%", "d", 96, GOLD, g, "r"); text(im, 2470, y + 14, "normal at Christmas", "s", 38, IVORY, g, "r"); credit(im, f"Reservoir storage, 6 October to 22 December 2026: {EA}"); return im
def chalk(t):
    a, z = S["chalk"], S["well"]; k = cue("chalk1", "chalk") - .5; h = cue("chalk1", "holes") - .4; g = float(ease((t - a - .8) / 2.4)); c = path([(a - 1, *ENG(d=1450)), (k, -1.0, 52.1, 1150, .52, 0), (z + 1, -.7, 51.3, 640, .42, .02)])(t); G.ground(c, "chalk", cells=table(lin((70, 214, 255)), .90 * g * (.94 + .06 * np.sin(t * 1.3)), 1), seam=0.0, lights=.5, hush=.8); gl = float(ease((t - h) / 1.2)); gl and wells(c, t, (200, 236, 255), gl * .8, .0036); im = end(.7); words(im, t, a + .2, k, "The third one", "You've probably\nwalked over it", y=430, size=132); words(im, t, k, h, "3  Under the green hills", "Chalk", y=430, size=270, col=WATER); words(im, t, h, 1e9, "3  The chalk", "Full of holes,\nand the holes\nfull of water", "Each light is a real well.", y=430, size=132, col=WATER); credit(im, f"Chalk at the surface: contains British Geological Survey materials, UKRI 2026. Wells: {EA}"); return im

# ── the well: its level since 1836 as a ribbon of silk over the Earth ──
CH = np.array(PT["chil"], float); CH[-1] = 38.30; CT = 1836 + (np.arange(len(CH)) + .5) / 12; CT[-1] = 2026 + 352.5 / 365; _k = np.isfinite(CH) & (CH > 1); LV = PchipInterpolator(CT[_k], CH[_k]); LVS = lambda x: LV(np.clip(x, CT[0], CT[-1]))
RIB = [(34, (255, 62, 110)), (42, (255, 120, 64)), (52, (255, 206, 130)), (62, (130, 226, 226)), (76, (60, 160, 255))]
ribc = lambda v: lin(np.stack([np.interp(v, [r[0] for r in RIB], [r[1][i] for r in RIB]) for i in range(3)], -1)).astype(np.float32)
YL = lambda v: 1075 - (np.asarray(v) - 34) * 14.8
YR = np.array([2026 + (m + .5) / 12 for m in range(12)])
@lru_cache(None)
def usual():
    """what the well does in each month of the year, 1836 to 2025: the low 5%, the normal middle, the high 5%"""
    n = 190 * 12; q = np.where(_k[:n], CH[:n], np.nan).reshape(190, 12); return np.nanpercentile(q, [5, 28, 72, 95], axis=0)
def season(y, j): m = (np.asarray(y) % 1) * 12 - .5; v = usual()[j]; i = np.floor(m).astype(int); u = m - i; u = u * u * (3 - 2 * u); return v[i % 12] * (1 - u) + v[(i + 1) % 12] * u
def ribbon(t, mid, span, g=1.0, speed=0.0, band=0.0):
    """threads that spread and cross like the jet stream's, all riding on the real level. speed: picture widths a second, for the blur"""
    w, h = int(W), int(H); xs = np.linspace(0, 1, 641); yr = mid + (xs - .5) * span; ok = (yr <= CT[-1]) & (yr >= CT[0]); L = np.zeros((h, w), np.float32); yy = YL(LVS(yr)); n = 34
    if ok.sum() < 3: return None
    for j in range(n):
        p = j / (n - 1); o = (p - .5) * (62 + 34 * np.sin(xs * 7 + t * .35 + 1.3)) + 13 * np.sin(xs * 11 - t * .5 + j * .9); q = np.stack([xs * w, (yy + o) * Q], 1)[ok]; M = np.zeros((h, w), np.uint8); cv2.polylines(M, [np.round(q * 16).astype(np.int32)], False, 255, max(1, int(round((1.5 if j % 5 else 3) * Q))), cv2.LINE_AA, 4); L += M.astype(np.float32) / 255 * (.34 if j % 5 else .55)
    M = np.zeros((h, w), np.uint8); cv2.polylines(M, [np.round(np.stack([xs * w, yy * Q], 1)[ok] * 16).astype(np.int32)], False, 255, max(2, int(round(6 * Q))), cv2.LINE_AA, 4); C = ribc(np.interp(np.arange(h) / Q, YL(np.array([76, 34]))[[0, 1]], [76, 34]))[:, None]; M = M.astype(np.float32) / 255; b = int(min(speed * .012, .030) * w)
    if b > 2: L, M = [cv2.blur(cv2.blur(cv2.blur(x, (b, 1)), (b, 1)), (b, 1)) * (1 + .5 * min(speed, 1)) for x in (L, M)]
    I = (L[..., None] * C * 1.5 + M[..., None] * (C * 1.6 + .5)) * g * float(np.interp(np.log(span), [np.log(1.42), np.log(24)], [1, .55]))
    if band > 0:
        Y = np.arange(h, dtype=np.float32)[:, None] / Q; xw = np.interp(np.arange(w), xs * w, yr); lo5, lo, hi, hi95 = [YL(season(xw, j))[None].astype(np.float32) for j in range(4)]; e = lambda v: np.clip(v / 2 + .5, 0, 1); dash = ((np.arange(w) / Q) % 34 < 21)[None]; I += (e(Y - hi) * e(lo - Y))[..., None] * lin((120, 150, 190)).astype(np.float32) * .26 * band; I += ((np.exp(-((Y - hi95) / 2.0) ** 2) * dash)[..., None] * lin(WATER) + (np.exp(-((Y - lo5) / 2.0) ** 2) * dash)[..., None] * lin(DRY)).astype(np.float32) * .85 * band
    G.image(I.astype(np.float32)); return lambda y: ((y - mid) / span + .5) * 2560
def limb(t, a, z): c = path([(a - 1, -14, 40, 7600, .10, -1.72), (z + 1, -4, 41, 7600, .10, -1.72)])(t); G.ground(c, lights=1.0, night=1.3, coast=.2); return c
F_, N_, E_ = 2026 + 1.5 / 12, 2026 + 10.5 / 12, CT[-1]
def where(t):
    """the year in the middle of the picture, and how many years across: slow at the start, a blurred run, slow again, then this year"""
    a, b = S["well"], b0("well2") - .3; r = cue("well1", "so") + 1.7; e = b - 1.9; y = float(PchipInterpolator([a, r - .1, r + .5, e - .5, e, b], [1838.6, 1839.2, 1846, 2014, 2022.6, 2023.4])(np.clip(t, a, b))); v = float(PchipInterpolator([a, r, (r + e) / 2, e, b], [np.log(6.5), np.log(6.5), np.log(24), np.log(6.5), np.log(6.0)])(np.clip(t, a, b))); w = float(ease((t - b) / 1.5)); return mix(y, 2026.44, w), float(np.exp(mix(v, np.log(1.42), w))), w
def breathe(t):
    a, z = S["well"], S["clock"]; b, b4 = b0("well2") - .3, b0("well4") - .2; mid, span, w1 = where(t); m2, _, _ = where(t + .02); m1, _, _ = where(t - .02); sp = abs(m2 - m1) / .04 / span * (1 - w1); limb(t, a, z); bd = float(ease((t - b - 1.2) / .8)); X = ribbon(t, mid, span, float(ease((t - a) / .9)), sp, bd) or (lambda y: ((y - mid) / span + .5) * 2560); im = end(.7, th=.6); f = lambda y: float(LVS(y))
    ln = cue("well1", "height") - .4; ln_ = fade(t, a + .2, b - .1); text(im, 114, 96, "The well at Chilgrove, Sussex", "b", 38, GOLD, ln_); text(im, 110, 152, f"{int(np.clip(mid, 1836, 2026))}", "d", 190, IVORY, ln_); k0 = fade(t, ln, b - .1); text(im, 2450, 104, "Height of the water under the ground", "s", 42, IVORY, k0, "r"); text(im, 2450, 162, "Up is more water, down is less", "s", 38, SAND, k0, "r")
    def dot(y, k, col):
        if k > .01: M = np.zeros(im.shape[:2], np.uint8); cv2.circle(M, (int(X(y) * Q * 16), int(YL(f(y)) * Q * 16)), int(16 * Q * 16), 255, -1, cv2.LINE_AA, 4); m = M[..., None] / 255. * k; im[:] = (im * (1 - m) + np.array(col) * m).astype(np.uint8)
    def lines(P, k, col=IVORY, wd=5):
        M = np.zeros(im.shape[:2], np.uint8); [cv2.line(M, (int(p[0] * Q * 16), int(p[1] * Q * 16)), (int(q[0] * Q * 16), int(q[1] * Q * 16)), 255, max(2, int(wd * Q)), cv2.LINE_AA, 4) for p, q in P]; m = M[..., None] / 255. * k; im[:] = (im * (1 - m) + np.array(col) * m).astype(np.uint8)
    def oneyear(y0, y1, k):
        """a bracket under one rise and one fall"""
        if k > .01: x0, x1, y = X(y0), X(y1), 1165; lines([((x0, y - 26), (x0, y)), ((x0, y), (x1, y)), ((x1, y - 26), (x1, y))], k); text(im, (x0 + x1) / 2, y + 18, "One year", "d", 84, IVORY, k, "m")
    r = cue("well1", "so") + 1.7; lo1, hi1, lo2 = LOWS; oneyear(lo1, lo2, fade(t, cue("well1", "winter") - .2, r - .1)); kw, ks = fade(t, cue("well1", "winter") - .1, r - .1), fade(t, cue("well1", "summer") - .1, r - .1); text(im, X(hi1) - 14, 748, "Up in winter", "b", 36, WATER, kw, "r"); text(im, X(hi1) + 14, 748, "down in summer", "b", 36, DRY, ks); lo3, _, lo4 = LOWS2; oneyear(lo3, lo4, fade(t, b - 1.9, b + .05))
    k1 = fade(t, b + 1.2); n = cue("well2", "november") - .3; k2 = fade(t, n); q = cue("well2", "40") - .3; k3 = fade(t, q, b4 - .2); dot(F_, k1, IVORY); text(im, X(F_) + 46, YL(f(F_)) - 120, "February", "d", 80, IVORY, k1); text(im, X(F_) + 110, YL(f(F_)) - 8, "4th highest February in 191 years", "s", 36, SAND, fade(t, b + 1.8, q)); dot(N_, k2, GOLD); text(im, X(N_) - 20, YL(f(N_)) + 66, "November", "d", 80, GOLD, k2, "m"); kb = fade(t, b + 1.6)
    text(im, 60, YL(float(season(2025.80, 3))) - 56, "Exceptionally high", "b", 32, WATER, kb); text(im, X(2026.10), (YL(float(season(2026.12, 1))) + YL(float(season(2026.12, 2)))) / 2 - 10, "Normal range", "b", 32, (206, 220, 242), kb, "m"); text(im, 114, 96, "The well at Chilgrove, Sussex", "b", 38, GOLD, kb); text(im, 110, 152, "This year", "d", 130, IVORY, kb)
    if k3 > .01: x = X(N_); y0, y1 = YL(f(F_)), YL(f(N_)) - 60; lines([((x, y1), (x, mix(y1, y0, ease((t - q) / .9))))], k3, GOLD, 6); text(im, X(N_) - 60, 470, "40 metres", "d", 170, GOLD, k3, "r"); text(im, X(N_) - 66, 662, "a twelve storey building", "s", 44, IVORY, k3, "r")
    if t > b4: k4 = fade(t, cue("well4", "turned") - .4); g = cue("well4", "four") - .5; k5 = fade(t, g); j = cue("well4", "37") - .4; dot(E_, k4, WATER); text(im, X(E_) + 20, YL(f(E_)) - 260, "+3.8 m", "d", 130, WATER, k5, "m"); text(im, X(E_) + 20, YL(f(E_)) - 108, "19 December", "s", 38, IVORY, k5, "m"); big(im, t, j, 1e9, 1180, 330, "37 to go", 220, IVORY)
    credit(im, f"Water level month by month since 1836, then to 19 December 2026: {EA}. Bands: every year from 1836 to 2025"); return im
LOWS, LOWS2 = (1836 + 23.5 / 12, 1838 + 2.5 / 12, 1836 + 35.5 / 12), (2024 + 8.5 / 12, 2025 + 2.5 / 12, 2025 + 8.5 / 12)      # December 1837 to December 1838; September 2024 to September 2025: twelve months each, one rise and one fall
def falling(t):
    a, z = b0("well3") - .2, b0("well4") - .2; q = cue("well3", "most") - .4; s = cue("well3", "sponge") - .8; c = path([(a - 1, -.9, 52.0, 1050, .50, 0), (z + 1, -.8, 51.6, 860, .46, 0)])(t); G.ground(c, "chalk", cells=table(lin((40, 120, 170)), .42, 1), seam=0.0, lights=.3, hush=.7); dn = CK[:, 2] < 0; u = float(ease((t - a - .2) / 1.0)); wells(c, t, np.where(dn[:, None], np.array((255, 104, 56)), np.array((110, 225, 255))), u, .0100); im = end(.8, th=.5); words(im, t, a + .2, q, "The same wells, in November", "While it\nrained", y=430, size=190); words(im, t, q, s, "The same wells, in November", "2 in 3 were\nstill falling", "Orange is falling, blue is rising.", y=430, size=150, col=GOLD); words(im, t, s, 1e9, "The same wells, in November", "The rain\nhadn't got\nhere yet", "Orange is falling, blue is rising.", y=430, size=150, col=GOLD); credit(im, f"163 of 246 chalk wells were lower at the end of November than at the start: {EA}"); return im
BALC = [(-120, (240, 54, 96)), (-80, (255, 92, 66)), (-45, (255, 146, 66)), (-15, (255, 212, 140)), (0, (236, 236, 214)), (15, (150, 224, 224)), (45, (54, 168, 214)), (90, (32, 104, 220)), (180, (70, 70, 220))]
BALT = soft(BALC, -125, 185); BAL = D["bal"].astype(np.float32)
def window(t):
    """what a normal month of rain pays in, less what the sun and air take back"""
    a, z = S["clock"], S["need"]; s, w = cue("clock1", "spring") - .4, cue("clock1", "winter") - .7; n = cue("clock1", "now") - .3; e = cue("clock1", "march") - .4; y = cue("clock1", "miss") - .2; T_ = [a, s, s + 1.4, w - .8, w + .3, n, e, y, y + 1.6]; M_ = [11, 11, 14, 18, 23, 23.2, 26.2, 26.3, 29]; x = float(PchipInterpolator(T_, np.array(M_, float))(np.clip(t, T_[0], T_[-1]))); i = int(x); u = ease(x - i); f = BAL[i % 12] * (1 - u) + BAL[(i + 1) % 12] * u; c = path([(a - 1, *ENG(d=1450)), (z + 1, *ENG(d=1330))])(t); G.ground(c, "eng", field=(f, (-7., 49.65, 2.35, 56.2), BALT, float(ease((t - a + .3) / .8))), feng=1.0, lights=.5, hush=.9); im = end(.5); k = fade(t, a + .2); text(im, 114, 330, "A normal year of rain, this year's thirst", "b", 38, GOLD, k); text(im, 110, 392, MON[int(x + .5) % 12], "d", 170, IVORY, k); words(im, t, s + 1.0, w, "", "Thirst wins", "The trees are drinking again.", y=560, size=120, col=GOLD); words(im, t, w, y, "", "Rain wins", "This is when the chalk fills.", y=560, size=120, col=WATER); words(im, t, y, 1e9, "", "Miss it, and\nyou wait a year", y=560, size=110, col=GOLD); key(im, t, a + .5, [(f"{v:+d}".replace("-", "−") if v else "0", q) for v, q in BALC[:-1]], "Rain left over in the month, mm", w=620); credit(im, f"Rain, 1991 to 2020: {MO}. Thirst, 2026: ERA5 via Open-Meteo.com"); return im
MISS = [(0, (246, 232, 200)), (40, (255, 214, 140)), (80, (255, 178, 92)), (120, (255, 130, 64)), (160, (255, 84, 74)), (200, (240, 50, 104))]
def missing(t):
    a, z = S["need"], cue("need1", "make") - .5; m = cue("need1", "missed|150mm") - .6; d = np.maximum((D["nm"] - D["mm"])[:, 2:11].sum(1), 0); k = np.clip(np.searchsorted([s[0] for s in MISS], d, "right") - 1, 0, 5); u = ease((t - a - .3 - (.9 * (1 - np.arange(len(d)) / len(d)))) / 1.0); c = path([(a - 1, *ENG(d=1450)), (z + 1, *ENG(d=1330))])(t); G.ground(c, "cat", cells=table(lin(np.array([s[1] for s in MISS]))[k], .90 * u, len(d)), seam=1.0, seamc=(.05, .03, .04), lights=.45, hush=.95); im = end(.5); words(im, t, a + .2, m, "England, since March", "What would it\ntake to win it\nall back?", y=400, size=132); words(im, t, m, 1e9, "Missing since March", "150 mm", "two months of ordinary rain", y=400, size=220, col=GOLD); key(im, t, a + .6, [(str(v), q) for v, q in MISS], "Rain missing, March to November, mm"); credit(im, f"Gauges and river areas: {EA}. England total, 153 mm, and averages: {MO}"); return im
def record(t):
    """every January to March since 1836, one light each"""
    a, z = cue("need1", "make") - .5, b0("need2") - .2; J = D["jfm"][:-1]; J = D["jfm"]; q = cue("need1", "360mm|360") - .4; p = cue("need1", "people") - .3; n = cue("need1", "no") - .3; z = b0("need3") - .2; limb(t, a, z); X = lambda y: 470 + (y - 1836) / 190 * 1960; Y = lambda v: 1120 - v * 2.2; L = np.zeros((H, W, 3), np.float32); s = ease((t - p - (J[:, 0] - 1836) / 190 * 2.0) / .5); top = J[:, 1].argmax(); hi = float(ease((t - n) / .8)); B = np.zeros((H, W, 3), np.uint8)
    for i in np.argsort(J[:, 1]):
        if s[i] < .01: continue
        col = np.array(WATER) * (1 - J[i, 1] / 700) if i != top else np.array(IVORY); r = 10.5 + (9 * hi if i == top else 0); cv2.circle(B, (int(X(J[i, 0]) * Q * 16), int((Y(J[i, 1]) + 26 * (1 - s[i])) * Q * 16)), int(r * Q * 16), tuple(int(v * s[i]) for v in col), -1, cv2.LINE_AA, 4)
    f = (B.astype(np.float32) / 255) ** 2.2; k = fade(t, q); y = np.arange(H, dtype=np.float32)[:, None] / Q; x = np.arange(W, dtype=np.float32)[None] / Q; ln = np.exp(-((y - Y(360)) / 2.6) ** 2) * ((x % 44) < 28) * (x > 1130) * (x < 2470) * k; G.image(f * 1.9 + ln[..., None] * lin(GOLD).astype(np.float32) * 1.4); im = end(.7, th=.5)
    text(im, 2470, Y(360) - 150, "360 mm needed", "d", 104, GOLD, k, "r"); words(im, t, a + .1, p, "January to March", "150 missing,\nplus a normal\nwinter", y=120, size=104); words(im, t, p, n, "Every January to March", "since 1836", y=120, size=120); words(im, t, n, 1e9, "Every January to March since 1836", "Never been done", y=120, size=128); kk = fade(t, n + .3); text(im, X(J[top, 0]) - 30, Y(J[top, 1]) - 38, f"{int(J[top, 0])}: {J[top, 1]:.0f} mm", "b", 40, IVORY, kk, "r"); kk = fade(t, p + .4); [text(im, X(v), 1150, str(v), "b", 32, SAND, kk, "m") for v in (1840, 1900, 1960, 2020)]; text(im, 440, Y(207) - 22, "normal", "s", 34, SAND, kk, "r"); text(im, 440, Y(207) + 14, "207 mm", "b", 34, SAND, kk, "r"); credit(im, f"January to March rain in England since 1836: {MO}. The 360 is our own sum"); return im
NEED = [(1.0, (52, 120, 196)), (1.25, (96, 196, 214)), (1.5, (236, 226, 180)), (1.75, (255, 180, 92)), (2.0, (255, 118, 70)), (2.25, (244, 58, 104))]
def needed(t):
    """how much rain each river area needs by the end of March, against what a normal winter brings it"""
    a, z = b0("need3") - .2, b0("need2") - .2; nm = D["nm"][:, :3].sum(1); nd = np.maximum((D["nm"] - D["mm"])[:, 2:11].sum(1), 0) + nm; r = nd / nm; k = np.clip(np.searchsorted([s[0] for s in NEED], r + 1e-6, "right") - 1, 0, 5); u = ease((t - a - .1 - .9 * np.argsort(np.argsort(r)) / len(r)) / .8); c = path([(a - 1, *ENG(d=1450)), (z + 1, *ENG(d=1340))])(t); G.ground(c, "cat", cells=table(lin(np.array([s[1] for s in NEED]))[k], .92 * u, len(r)), seam=1.0, seamc=(.04, .04, .06), lights=.4, hush=.95); im = end(.45); q, e = cue("need3", "cumbria") - .3, cue("need3", "essex") - .3; words(im, t, a + .2, 1e9, "January to March, to win it all back", "How much rain\nwould it take?", y=520, size=124)
    CN = list(D["cn"]); g = lambda *n: np.mean([[nd[CN.index(x)], r[CN.index(x)]] for x in n], 0); A_, B_ = g("Derwent North West", "South West Lakes", "Kent and Leven"), g("Essex Combined", "Lee Upper", "Roding Beam and Ingrebourne"); tag(im, c, -3.1, 54.5, -560, -300, "A normal winter", f"Cumbria, about {round(A_[0], -1):.0f} mm", fade(t, q), col=WATER, size=76, an="r"); tag(im, c, .35, 51.8, -120, 330, f"{B_[1]:.1f} winters", f"around Essex: about {round(B_[0], -1):.0f} mm", fade(t, e), col=ROSE, size=76)
    key(im, t, a + .5, [("normal" if v == 1 else f"{v:g}x", q_) for v, q_ in NEED], "Rain needed by the end of March, times a normal winter", w=640); credit(im, f"Our estimate, to make up all the rain missed since March. Gauges and river areas: {EA}. Averages: {MO}"); return im
def keep(t):
    a, z = b0("need2") - .2, b0("clock2") - .3; h0 = hours("dec", "2026-12-21T18"); h = h0 + max(t - a, 0) * 5; k = cue("need2", "keep|need") - .3; w = cue("need2", "week") - .3; c = path([(a - 1, -16, 50, 6200, .50, -.04), (z + 1, -8, 52.5, 3600, .46, 0)])(t); G.ground(c, field=(rainfield("dec", h), BOX, RAINT, .95), lights=1.0, hush=.75, calm=(-1.45, .1, .75, .6)); silk("dec", h0, 5, z - a + 1.6).draw(G, c, max(t - a, 0) * 60, JET, **JETG); im = end(.8, sat=1.05); words(im, t, a + .2, w, "It can end sooner than that", "But the rain\nhas to keep\ncoming", y=430, size=150); words(im, t, w, 1e9, "It can end sooner than that", "Week after\nweek, until\nthe spring", y=430, size=150, col=WATER); credit(im, "Jet stream and rain, 21 to 23 December 2026: ECMWF"); return im
def outlook(t):
    a, z = b0("clock2") - .3, S["close"]; k = cue("clock2", "probably") - .4; c = path([(a - 1, -.9, 52.4, 1200, .54, 0), (z + 1, -.9, 52.1, 1050, .52, 0)])(t); G.ground(c, "chalk", cells=table(lin((206, 104, 52)), .50, 1), seam=0.0, lights=.4, hush=.7); wells(c, t, (255, 150, 70), 1.0, .0095); im = end(.8, th=.5); words(im, t, a + .2, k, "The official outlook", "September\n2027", y=430, size=180); words(im, t, k, 1e9, "The official outlook, September 2027", "The wells:\nprobably\nstill low", y=430, size=160, col=GOLD); credit(im, f"Across much of England, below normal is the likeliest outcome: {EA}, November 2026"); return im
@lru_cache(None)
def fallers(): r = np.random.default_rng(11); n = 1500; return r.uniform(-4.6, 2.0, n), r.uniform(50.0, 53.6, n), r.random(n), .7 + .3 * r.random(n)
def down(t):
    """rain landing as light on the dark ground, and the chalk under it slowly brightening"""
    a, z = S["close"], b0("end2") - .3; u = float(np.clip((t - a) / (z - a), 0, 1)); c = path([(a - 1, -1.2, 52.0, 1250, .30, 0), (z + 1, -.75, 51.0, 330, .22, .02)])(t); g = float(ease((u - .25) / .7)); G.ground(c, "chalk", cells=table(lin((60, 200, 255)), .18 + .72 * g, 1), seam=0.0, lights=.7 * (1 - .6 * u), hush=.8); lo, la, p, w = fallers(); v = (p + t * .42 * w) % 1; G.lights_at(c, lo, la, lin((170, 225, 255)) * 2.6, np.maximum(.011 * (1 - v) ** 1.6, .0012), np.minimum(v * 9, 1) * (1 - v) ** .7 * .8); g > .3 and wells(c, t, (240, 252, 255), (g - .3) / .7 * .8, .0036); im = end(.75, th=.5); words(im, t, cue("end1", "down") - .3, 1e9, "Where the rain is going", "Down, a little\nbit at a time", y=430, size=132); credit(im, f"Chalk: contains British Geological Survey materials, UKRI 2026. Wells: {EA}"); return im
def close(t):
    """out again to the whole Earth; from the last word on, nothing below the top third"""
    a, z = b0("end2") - .3, DUR; h0 = hours("dec", "2026-12-20T00"); h = h0 + max(t - a, 0) * 3.0; k = cue("end2", "remember") - .3; m = cue("end2", "what") - .5; e = b1("end2"); c = path([(a - 1, -2.5, 53, 1500, .40, -.05), (k, -6, 52.5, 3000, .36, -.06), (e, -16, 48, 7600, .20, -.20), (z, -24, 45, 9800, .10, -.26)])(t); G.ground(c, field=(rainfield("dec", h), BOX, RAINT, .95), lights=1.0, hush=.75, calm=(-1.45, .1, .75, .6)); silk("dec", h0, 3.0, z - a + 1, 11000).draw(G, c, max(t - a, 0) * 60, JET, **JETG); im = end(.85, sat=1.05, fade=1 - float(ease((t - z + 1.1) / 1.0))); words(im, t, a + .2, m - .1, "Tell us your town", "Still a\nhosepipe ban\nwhere you live?", y=430, size=140); words(im, t, m, z - 1.4, "What else happened to Britain in 2026?", "That's this one", y=90, size=132); t < e and credit(im, "Jet stream and rain, December 2026: ECMWF", fade(t, a, e - .4)); return im

# ── four short film clips, and the ident ──
CL = os.environ.get("UTJ_CLIPS", f"{LK}/clip"); BY = json.load(open(f"{HERE}/clips.json", encoding="utf8"))
class Clip:
    """read frame by frame; each of its pictures is held for a whole number of ours"""
    def __init__(s, n): s.c = cv2.VideoCapture(f"{CL}/{n}.mp4"); s.n = int(s.c.get(7)); s.fps = round(s.c.get(5)); s.at = -1; s.im = None; assert s.n > 10, n
    def __call__(s, t):
        k = int(np.clip(int(max(t, 0) * s.fps + 1e-4), 0, s.n - 3))
        if k < s.at or k > s.at + 40: s.c.set(1, k); s.at = k - 1
        while s.at < k: _, s.im = s.c.read(); s.at += 1
        return s.im[..., ::-1]
@lru_cache(2)
def reel(n): return Clip(n)
def roll(n, scene, top, title, sub="", at=0.0, size=150, col=IVORY):
    """a clip across the whole screen under the film's own words"""
    def f(t):
        c = next(c for c in CUT if c[1] is f); a = c[0]; v = reel(n)(at + t - a + .5); h, w = v.shape[:2]; u = np.clip((t - a) / 6, 0, 1); z = max(W / w, H / h) * (1.02 + .035 * u); M = np.float32([[z, 0, (W - w * z) / 2], [0, z, (H - h * z) / 2]]); im = cv2.warpAffine(v, M, (W, H), flags=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA).astype(np.float32); x = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]; y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im *= (.90 - .50 * np.clip(1 - x / .55, 0, 1) ** 1.2) * (1 - .45 * np.clip((y - .82) / .18, 0, 1)); im = (im * np.array((.97, .97, 1.04), np.float32)).clip(0, 255).astype(np.uint8)
        words(im, t, a + .15, 1e9, top, title, sub, y=430, size=size, col=col); credit(im, f"Film: {BY[n]['by']}, Pexels"); return im
    return f
os.path.exists(f"{LK}/ident_globe.png") and os.environ.setdefault("N10_BASE", LK)
import importlib.util; _s = importlib.util.spec_from_file_location("ww_ident", f"{HERE}/ident.py"); ID = importlib.util.module_from_spec(_s); _s.loader.exec_module(ID)
def last(t):
    """the ident over the turning Earth, then room at the right for the next film"""
    im = close(t); a = ID.start(TM)
    if t > a: im = ID.over(im, t - a, DUR - t, text, rise, fade, ease); k = fade(t, a + 1.6, DUR - 1.2); text(im, 2130, 250, "Watch next", "b", 38, GOLD, k, "m"); text(im, 2130, 304, "Britain's strange 2026", "d", 64, IVORY, k, "m")
    return im
S = {k: v["start"] for k, v in SC.items()}
CUT = [(0, hook, 0), (b0("hook2") - .2, still, .5), (S["lake"], lake, .5), (S["green"], green, .5), (S["july"], july, .5), (S["high"], high, .6), (S["thirst"], thirst, .5), (S["flash"], flash, .5), (S["res"], drain, .5), (S["year"], year, .5), (S["rain"], again, .5), (b0("rain2") - .2, three, .4), (S["soil"], soil, .5), (S["fill"], fill, .5), (S["chalk"], chalk, .5), (S["well"], breathe, .6), (b0("well3") - .2, falling, .5), (b0("well4") - .2, breathe, .5), (S["clock"], window, .5), (S["need"], missing, .5), (cue("need1", "make") - .5, record, .5), (b0("need3") - .2, needed, .5), (b0("need2") - .2, keep, .6), (b0("clock2") - .3, outlook, .5), (S["close"], down, .6), (b0("end2") - .3, last, .7)]
ROLLS = (("grass", cue("thirst1", "hot") - .25, b0("thirst2") - .55, roll("grass", "thirst", "The other half of a drought", "Thirst", "Sun and warm wind, pulling water\nback out of the ground.", size=210, col=GOLD)), ("avon", S["fill"], cue("fill1", "good") + .7, roll("avon", "fill", "2  Next in line", "The rivers and\nthe reservoirs", "The River Avon at Tewkesbury", size=132)), ("chalk", cue("chalk1", "under") - .3, cue("chalk1", "it", 1) - .3, roll("chalk", "chalk", "3  Under the green hills", "Chalk", "The Sussex coast, cut open by the sea", size=270)), ("rain", S["close"], cue("end1", "down") - .35, roll("rain", "close", "The next time it rains", "Think where\nit's going", size=150)))
EDGE = [int(round(v * FPS)) for _, a_, z_, _ in ROLLS for v in (a_ - .35, z_ + .35)]      # the clips are cut into pieces of their own: they are drawn at home, not on the runners
for n_, a_, z_, f_ in ROLLS:
    if os.path.exists(f"{CL}/{n_}.mp4"): i_ = max(k for k, c in enumerate(CUT) if a_ >= c[0] - .01); o_ = CUT[i_]; CUT[i_:i_ + 1] = ([] if a_ - o_[0] < .02 else [o_]) + [(a_, f_, .5), (z_, o_[1], .5)]
def frame(f):
    t = f / FPS; CLK[0] = t; i = max(k for k, c in enumerate(CUT) if t >= c[0] - c[2] / 2); a, fn, d = CUT[i]; im = fn(t)
    if d and t < a + d / 2: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, CUT[i - 1][1](t), 1 - u, 0)
    return im
def pieces(N, n): E = sorted({round(i * N / (n - 8)) for i in range(n - 7)} | set(EDGE)); assert len(E) == n + 1; return E
def stills(o, T):
    os.makedirs(o, exist_ok=True)
    for t in T:
        s = time.time()
        try: cv2.imwrite(f"{o}/s{float(t):06.1f}.jpg", frame(int(round(float(t) * FPS)))[..., ::-1], [1, 92]); print(t, round(time.time() - s, 2), flush=True)
        except Exception: import traceback; print("FAILED", t, traceback.format_exc()[-900:], flush=True)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills": stills(sys.argv[2], sys.argv[3:])
    if k == "--sheet": stills(sys.argv[2], [round((a + z) / 2, 1) for a, z in zip([c[0] for c in CUT], [c[0] for c in CUT[1:]] + [DUR - 6])] + [round(b["end"] - .3, 1) for b in TM["beats"]])
    if k == "--part":
        import subprocess, imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = int(round(DUR * FPS)); E = pieces(N, n); a, z = E[i], E[i + 1]; os.makedirs(o, exist_ok=True); fn = f"{o}/part_{i:03d}.mp4"
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-g", "60", fn], stdin=subprocess.PIPE); s = time.time()
        for f in range(a, z):
            p.stdin.write(frame(f).tobytes())
            if (f - a) % 60 == 0: print(f - a, z - a, round(time.time() - s), flush=True)
        p.stdin.close(); assert p.wait() == 0
