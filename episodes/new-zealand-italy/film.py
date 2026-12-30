"""New Zealand and Italy: the night Earth of utj/planet.py with New Zealand mirrored in the equator and slid 159.45 degrees west, so one camera draws either (kit from episodes/california-chile/film.py).
One function of time for each scene, cued by time. A clip in cache/new-zealand-italy/clip/r plays as film; without it its still frame drifts slowly.
python film.py --stills OUT t t t | --part I N OUT | --time"""
import json, os, sys, time
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path[:0] = [ROOT, HERE]
from scipy.interpolate import PchipInterpolator
import utj.planet as PL
from utj.planet import Cam, xyz, lin
from utj.type import text, rise, fade, ease, width, IVORY, SAND, GOLD, ICE, ROSE
from utj.planet import Air
import ident
H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; FPS = 60; Q = H / 1440; C = os.environ.get("UTJ_CC", f"{ROOT}/cache/new-zealand-italy"); SH = 159.45; BOX = (3., 34., 20.5, 49.); GLOBE = (-180., -90., 179.5, 90.); mix = lambda a, b, u: a + (b - a) * u
IT, NZ = (255, 186, 92), (122, 214, 255)                                                                   # Italy is gold, New Zealand is ice blue, all the way through

# ── time ──
def guess():
    S = json.load(open(f"{HERE}/script.json", encoding="utf8")); t = 0.0; o = []; last = None
    for b, sc, x in S["beats"]:
        t += 0 if last is None else S["gap"] if sc == last else S["scene_gap"]; last = sc; w = []; a = t
        for q in x.split(): d = .10 + .052 * len(q) + (.28 if q[-1] in ",;" else .42 if q[-1] in ".?!" else 0); w.append([round(t, 2), round(t + d, 2), q]); t += d
        o.append(dict(id=b, scene=sc, start=a, end=t, words=w))
    return dict(beats=o, duration=t + S["tail"], guess=True)
TM = json.load(open(f"{HERE}/timing.json", encoding="utf8")) if os.path.exists(f"{HERE}/timing.json") and not os.environ.get("UTJ_GUESS") else guess(); DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}
NUM = {"five": "5", "fourteen": "14", "sixty-two": "362", "sixty-three": "363", "fifty-six": "56", "sixteen": "16", "twenty-one": "21", "three": "3", "país": "pais"}      # the transcript writes numbers as figures
def cue(b, w, n=0):
    v = w.split("|"); v += [NUM[x] for x in v if x in NUM]; g = [x[0] for x in BT[b]["words"] if x[2].lower().strip(".,?!%") in v]
    if len(g) <= n: raise KeyError(f"{b}: {w} not in {[x[2] for x in BT[b]['words']]}")
    return g[n]
b0 = lambda b: BT[b]["start"]; b1 = lambda b: BT[b]["end"]

# ── the Earth ──
F = PL.FRAG
def swap(a, b, n=1):
    global F; assert F.count(a) >= 1, a; F = F.replace(a, b, n)
swap("uniform vec4 calm;", "uniform vec4 calm; uniform sampler2D pa,sam,wl; uniform float wlk; uniform vec4 pbb,sbb; uniform float pk,mir,ghost,fsea,regk; uniform vec3 cc;")
swap("vec2 w=vec2((l.x+180.)/360.,(90.-l.y)/180.);", "vec2 w=mir>0.?vec2(fract((l.x+159.45+180.)/360.),(90.+l.y)/180.):vec2((l.x+180.)/360.,(90.-l.y)/180.);")
swap("mix(1.,isl,fland)", "mix(1.,isl,fland)*mix(1.,1.-isl,fsea)")
swap("float data=0.;", """float data=0.; float gm=0.,wd_=99.,wo=0.,wf=1.;
 if(wlk>0.){ vec2 tx=vec2(textureSize(wl,0)); vec4 z=textureGrad(wl,w,gx,gy); wd_=z.g*255./8./max(length(gy*tx),1e-4); float ri=reg*regk*ins(u,.16); wo=wlk*(1.-ri); wf=1.-smoothstep(.5,.95,z.g); W=mix(W,W*1.5+mix(vec3(.0030,.0125,.0430),vec3(.024,.036,.050),z.r),wlk*mix(1.,1.-ri,z.r)); }
 if(pk>0.){ vec2 z=vec2((l.x-pbb.x)/(pbb.z-pbb.x),(pbb.w-l.y)/(pbb.w-pbb.y)); if(z.x>0.&&z.x<1.&&z.y>0.&&z.y<1.){ vec3 c=pow(texture(pa,z).rgb,vec3(2.2)); float k=isl*pk*ins(z,.13); W=mix(W,c*1.25+vec3(.002,.004,.010),k); data=k*.8; } }
 if(ghost>0.){ vec2 z=vec2((l.x-sbb.x)/(sbb.z-sbb.x),(sbb.w-l.y)/(sbb.w-sbb.y)); if(z.x>0.&&z.x<1.&&z.y>0.&&z.y<1.){ float m=texture(sam,z).r*ghost; gm=m; W*=1.-.72*m; N*=1.-m; } }""")
swap("W=mix(W,(vec3(.020,.036,.074)", "W=mix(W,(vec3(.020,.036,.074)"); swap("*sh*lift,isl*reg);", "*sh*lift,isl*reg*regk*ins(u,.16));"); swap("W+=vec3(.22,.55,1.05)*(exp(-ce", "W+=cc*(exp(-ce"); swap("if(coast>0.) W+=", "W+=vec3(.30,.50,.78)*(exp(-wd_*wd_/2.6)*.62+exp(-wd_/9.)*.05)*wf*wo*(1.-gm); if(coast>0.) W+=")
PL.FRAG = F
PGV = PL.COMMON + """
in vec2 g; uniform float th,sl,lift,hov,hover; out vec2 l; out float vis,lit; void main(){ l=g; float a=radians(g.y),b=a*cos(th),h=hov+(hover-(a+.7156)*lift)*sin(th)+.0006; float lo=radians(g.x-159.45*sl); vec3 P=(1.+h)*vec3(cos(b)*cos(lo),cos(b)*sin(lo),sin(b)); vec3 d=P-eye; float z=dot(d,cf),D=length(d); vec3 q=d/D; float bb=dot(q,eye),di=bb*bb-(dot(eye,eye)-.9992),hit=di>0.?-bb-sqrt(di):1e9; vis=smoothstep(.03,-.01,D-hit-.006); lit=1.-.45*abs(sin(th))*step(g.y,99.); vec2 X=vec2(dot(d,cr),dot(d,cu))/max(z,1e-5)/tf+shift; gl_Position=vec4(X.x/asp,X.y,0,1); }"""
PGF = """#version 330
in vec2 l; in float vis,lit; out vec4 o; uniform sampler2D day,night,pg; uniform vec4 sbb; uniform float a,rest,glow,edge; uniform vec3 gc;
void main(){ vec2 z=vec2((l.x-sbb.x)/(sbb.z-sbb.x),(sbb.w-l.y)/(sbb.w-sbb.y)); vec4 m=texture(pg,z); if(m.r<.02&&m.b<.02) discard; vec2 w=vec2((l.x+180.)/360.,(90.-l.y)/180.); vec3 D=pow(texture(day,w).rgb,vec3(2.2)),N=pow(texture(night,w).rgb,vec3(2.2)); vec3 c=(mix(vec3(dot(D,vec3(.3,.6,.1))),D,.9)*vec3(.62,.70,.95)*.62+vec3(.010,.018,.034)+N*vec3(2.0,1.45,.9)*1.2)*lit; float tp=length(vec2(dFdx(z.x),dFdy(z.y))*vec2(textureSize(pg,0)))+1e-5; float e=m.g*255./8./tp,ec=m.a*255./8./tp;
 float k=m.r*mix(rest,1.,m.b); c=mix(c,c*1.35+gc*.05,m.b*glow); vec3 r=vec3(.35,.70,1.1)*exp(-e*e/3.)*step(m.g,.92)*edge*mix(rest,1.,m.b*glow)+gc*(exp(-ec*ec/4.)*1.3+exp(-ec/9.)*.22)*step(m.a,.92)*glow; o=vec4((c*k+r*max(m.r,m.b))*vis*a,k*vis*a); }"""
def T_(name):
    a = cv2.imread(f"{C}/gr/{name}.jpg")[..., ::-1]; return cv2.convertScaleAbs(a, alpha=1.0)
class Film(PL.Planet):
    def __init__(s):
        super().__init__(W, H, float(os.environ.get("UTJ_SS", 1.5))); s.sets = {}; z = np.load(f"{C}/gr/page.npz"); s.sb = (165., -48.5, 180., -33.5); s.texture("pg", np.dstack([z["sa"], z["sad"], z["cl"], z["cld"]])); s.texture("sam", z["sa"]); s.texture("wl", cv2.imread(f"{C}/gr/world.png")[..., ::-1], wrap=True)
        for w in ("it", "nz"):
            for n in ("rgn", "rgh", "land", "landd"): s.T.pop(n, None)
            g = lambda n: cv2.imread(f"{C}/gr/{w}_{n}.png", 0); s.region(g("land"), g("land_d"), BOX, night=f"{C}/gr/{w}_night.jpg", height=f"{C}/gr/{w}_hgt.png", gb=BOX); s.sets[w] = {n: s.T[n] for n in ("rgn", "rgh", "land", "landd")}
        s.texture("pa", np.zeros((2, 2, 3), np.uint8)); s.gp = {}; s.pp_ = s.c.program(vertex_shader=PGV, fragment_shader=PGF); la, lo = np.linspace(s.sb[3], s.sb[1], 260), np.linspace(s.sb[0], s.sb[2], 200); g = np.stack(np.meshgrid(lo, la), -1).reshape(-1, 2).astype("f4"); i = np.arange(259)[:, None] * 200 + np.arange(199)[None]; t = np.stack([i, i + 1, i + 200, i + 1, i + 201, i + 200], -1).reshape(-1).astype("i4"); s.pv = s.c.vertex_array(s.pp_, [(s.c.buffer(g.tobytes()), "2f", "g")], s.c.buffer(t.tobytes()))
    def ground(s, c, w="it", month=None, pk=.9, ghost=0.0, fsea=0.0, cc=(.22, .55, 1.05), regk=None, wlk=None, **k):
        """w: which coast is under the camera. month: NASA's real picture of the ground that month"""
        s.far = c.dist; s.T.update(s.sets[w]); u = dict(mir=float(w == "nz"), ghost=ghost, sbb=s.sb, pbb=BOX, pk=0.0, fsea=fsea, cc=cc, regk=float(np.clip((8200 - c.dist) / 3500, 0, 1)) if regk is None else regk, wlk=float(np.clip((c.dist - 3000) / 1800, 0, 1)) if wlk is None else wlk)
        if month is not None:
            if (w, month) not in s.gp:
                if len(s.gp) > 5: s.gp.pop(next(iter(s.gp))).release()
                s.gp[w, month] = s.pics(w, month)
            s.T["pa"] = s.gp[w, month]
            u["pk"] = pk
        for n, i in (("pa", 12), ("sam", 13), ("wl", 14)): s.T[n].use(i); s.pq[n].value = i
        s.set(s.pq, **u); s.draw(c, **{**dict(coast=.8, lights=.85, lift=1.0), **k})
    def pics(s, w, m): t = s.T.get("pa"); s.T.pop("pa", None); return s.texture("pa", T_(f"{w}_m{m:02d}"))
    def page(s, c, th, sl, a=1.0, rest=1.0, glow=0.0, edge=1.0, lift=.42, col=NZ, hov=0.0, hover=.4):
        import moderngl as M
        s.fb.use(); s.c.viewport = (0, 0, s.W, s.H); p = s.pp_; s.cam(p, c)
        for n, i in (("day", 0), ("night", 1), ("pg", 2)): s.T[n].use(i); p[n].value = i
        s.set(p, th=float(th), sl=float(sl), lift=lift, hov=float(hov), hover=hover, sbb=s.sb, a=a, rest=rest, glow=glow, edge=edge, gc=tuple(lin(col))); s.c.enable(M.BLEND); s.c.blend_func = M.ONE, M.ONE_MINUS_SRC_ALPHA; s.pv.render(M.TRIANGLES); s.c.disable(M.BLEND)
G = Film(); D = np.load(f"{C}/fields.npz")
def end(b=.6, **k): q = float(np.clip((5200 - G.far) / 2900, 0, 1)); v = {**dict(th=.6, vig=.15, sat=1.08), **k}; v["th"] = mix(v["th"], .95, q); return G.end(bloom=mix(b, min(b, .36), q), **v)
def path(keys):
    """one camera through (time, lon, lat, distance, shift x, shift y)"""
    k = np.array(keys, float); k[:, 3] = np.log(k[:, 3]); f = PchipInterpolator(k[:, 0], k[:, 1:]); a, z = k[0, 0], k[-1, 0]; return lambda t: (lambda v: Cam(v[0], v[1], float(np.exp(v[2])), 0, 0, 34, shift=(float(v[3]), float(v[4]))))(f(np.clip(t, a, z)))
def two(draw, u=1.0):
    """Italy on the left, New Zealand mirrored on the right, west to the left in both. draw(coast, x) paints one of them, x moves its picture half a page"""
    a = draw("it", -640 / 720); b = draw("nz", 640 / 720); m = W // 2; e = int(62 * Q); im = np.empty_like(a); im[:, :m] = a[:, :m]; im[:, m:] = b[:, m:]; x = np.arange(m - e, m + e, dtype=np.float32) / Q; g = np.clip(np.abs(x - 1280) / 60, 0, 1)[None, :, None]; k = np.clip((x - 1280) / 5 + .5, 0, 1)[None, :, None]
    r = np.s_[:, m - e:m + e]; im[r] = ((a[r] * (1 - k) + b[r] * k) * (.12 + .88 * g ** .6)).astype(np.uint8); return im

def lutc(stops, lo, hi, a=.9):
    """a smooth colour table: (value, colour) stops"""
    q = np.linspace(lo, hi, 1024); v = [s[0] for s in stops]; c = lin([s[1] for s in stops]); return (lo, hi), np.concatenate([np.stack([np.interp(q, v, c[:, i]) for i in range(3)], -1), np.full((1024, 1), a)], 1).astype(np.float32)
def lutf(stops, lo, hi, a=.9, f=.5): r, t = lutc(stops, lo, hi, a); q = np.linspace(lo, hi, 1024); t[:, 3] *= np.clip((q - stops[0][0]) / f, 0, 1); return r, t

# ── words, places, photographs ──
def words(im, t, a, z, top, title, sub="", y=150, x=110, size=112, col=IVORY, topcol=GOLD):
    z -= .32; k = fade(t, a, z)
    if k < .004: return
    if top: text(im, x + 4, y, top, "b", 32, topcol, k); y += 62
    for i, l in enumerate(title.split("\n")): rise(im, t, a + .08 * i, z, x, y, l, "d", size, col); y += int(size * 1.08)
    y += int(size * .28)
    for i, l in enumerate(sub.split("\n") if sub else []): rise(im, t, a + .3 + .08 * i, z, x + 4, y, l, "s", 40, SAND, by=12); y += 56
def big(im, t, a, z, x, y, s, size, col=IVORY, an="l"): rise(im, t, a, z, x, y, s, "d", size, col, an)
def shade(im, top=0.0, bottom=0.0, h=260):
    """darken an edge of the page a little, so words on it can be read"""
    n = int(h * Q); g = np.linspace(1, 0, n, dtype=np.float32)[:, None, None] ** 1.3
    if top: im[:n] = (im[:n] * (1 - top * g)).astype(np.uint8)
    if bottom: im[-n:] = (im[-n:] * (1 - bottom * g[::-1])).astype(np.uint8)
def credit(im, s, a=1.0): shade(im, 0, .62, 170); text(im, 110, 1346, "Weather Wrapped", "d", 32, IVORY, .95 * a); text(im, 110 + width("Weather Wrapped", "d", 32) + 26, 1355, s, "s", 24, SAND, .88 * a)
def line(im, P, k=1.0, col=IVORY, w=2.6, dot=None):
    if k < .01: return
    L = np.zeros(im.shape[:2], np.uint8); f = lambda p: (int(p[0] * Q * 16), int(p[1] * Q * 16)); [cv2.line(L, f(a), f(b), 255, max(1, int(round(w * Q))), cv2.LINE_AA, 4) for a, b in zip(P[:-1], P[1:])]
    if dot: cv2.circle(L, f(P[0]), int(dot * Q * 16), 255, -1, cv2.LINE_AA, 4)
    ys, xs = np.where(L); 
    if len(ys): s = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; m = L[s][..., None] / 255. * k; im[s] = (im[s] * (1 - m) + np.array(col) * m).astype(np.uint8)
def at(c, lo, la, w): p, ok = G.px(c, lo - (SH if w == "nz" else 0), -la if w == "nz" else la); return (float(p[0]), float(p[1]))
def tag(im, c, lo, la, w, dx, dy, s, sm, k, col=IVORY, size=66, an="l", to=None):
    """a place, a fine line, and its words"""
    if k < .01: return
    x, y = at(c, lo, la, w); X, Y = to or (x + dx, y + dy); line(im, [(x, y), (X, Y)], k, IVORY, 2.6, 8); o = 16 if an == "l" else -16; text(im, X + o, Y - size * .62, s, "d", size, col, k, an); sm and text(im, X + o, Y + size * .62, sm, "s", 32, IVORY, k, an)
PX = "Pexels"
CR = {k: dict(file=f, place=p, by=b, **o) for k, f, p, b, o in [
 ("stromboli", "p11019946.jpg", "Stromboli", "Walkers, Pexels", {}), ("glacier", "p11575025.jpg", "Franz Josef glacier", "Francesco Ungaro, Pexels", {}), ("ancona", "p20628904.jpg", "Ancona", "Alina Chernii, Pexels", {}), ("latina", "p41941886.jpg", "Latina", "Davide Crepaldi, Pexels", {}),
 ("arch", "arch.jpg", "Christchurch", "Francis Vallance, CC BY 2.0", {}), ("archred", "archred.jpg", "Christchurch", "John Morton, CC BY 2.0", {}), ("storm", "storm.jpg", "Hokitika", "Mike Dickison, CC BY 4.0", {}), ("flock", "flock.jpg", "Canterbury", "Experience Mid Canterbury, CC BY 4.0", {}), ("kiwi", "kiwi.jpg", "New Zealand", "Pseudopanax, Wikimedia Commons", {}), ("orchard", "orchard.jpg", "New Zealand", "Pseudopanax, Wikimedia Commons", {}),
 ("tuscany", "v36730014.jpg", "Tuscany", "Oskar Gross, Pexels", {}), ("naples", "v36803851.jpg", "Naples", "Simone Bergamasco, Pexels", {}), ("sheep", "v39033973.jpg", "New Zealand", "Kiwi and Camera, Pexels", {}), ("dogs", "v6239676.jpg", "New Zealand", "Wayne Speedy, Pexels", {}), ("cassino", "v32845989.jpg", "Monte Cassino", "Alberto Escalona, Pexels", {}), ("volterra", "v33925509.jpg", "Volterra", "Samuel Burai, Pexels", {}), ("glenorchy", "v30333848.jpg", "Glenorchy", "Sebastian Wright, Pexels", {}), ("milan", "v12256583.jpg", "Milan", "Kmeel.com Videos, Pexels", {}), ("dolomites", "v34960655.jpg", "The Dolomites", "Oskar Gross, Pexels", {}), ("genoa", "v35561940.jpg", "Genoa", "Earth Photart, Pexels", {}), ("milk", "v6769791.jpg", "", "Kelly, Pexels", {}), ("molise", "p36394586.jpg", "Molise", "Ka Lacasse, Pexels", {}), ("marlborough", "p41052908.jpg", "Marlborough", "William Croucher, Pexels", {}), ("milford", "v35834317.jpg", "Milford Sound", "Eclipse Chasers, Pexels", {}), ("taupo", "v36663256.jpg", "Lake Taupō", "Cameron W, Pexels", {})]}
def has(n): return os.path.exists(f"{C}/clip/r/{CR[n]['file'][:-4]}.mp4")
SLOW = dict(cassino=2)
class Clip:
    """a film clip read frame by frame; every picture is held for a whole number of ours, so it runs evenly"""
    def __init__(s, n): s.c = cv2.VideoCapture(f"{C}/clip/r/{CR[n]['file'][:-4]}.mp4"); s.n = int(s.c.get(7)); s.hold = max(1, int(60 / s.c.get(5) + .02)) * SLOW.get(n, 1); s.len = (s.n - 3) * s.hold / 60; s.at = -1; s.im = None
    def __call__(s, t):
        k = int(np.clip(int(max(t, 0) * 60 + 1e-6) // s.hold, 0, s.n - 3))
        if k == s.at: return s.im
        if not 0 < k - s.at < 12: s.c.set(1, k); s.at = k - 1
        while s.at < k:
            ok, a = s.c.read(); s.at += 1
            if ok: s.im = a[..., ::-1]
        return s.im
@lru_cache(8)
def reel(n, i=0): return Clip(n)
def roll(n, t, x=.8):
    """the clip at t seconds; one that is too short melts back into its beginning, it never freezes"""
    a = reel(n); p = a.len - x
    if t < p: return a(t)
    k = int(t // p); u = t - k * p; new = reel(n, k % 2)(u)
    if u >= x: return new
    old = reel(n, (k + 1) % 2)(p + u); e = float(ease(u / x)); return cv2.addWeighted(old, 1 - e, new, e, 0)
def moving(n, w, h, t, sec=10., dirn=1):
    """picture n cut to w x h at t seconds: its film if we have it, or else its photograph drifting slowly"""
    W_, H_ = int(w * Q), int(h * Q)
    if has(n): a = roll(n, t); ih, iw = a.shape[:2]; q = w / h; cw, ch = (ih * q, ih) if iw / ih > q else (iw, iw / q); m = np.float32([[cw / W_, 0, (iw - cw) / 2], [0, ch / H_, (ih - ch) / 2]]); return cv2.warpAffine(a, m, (W_, H_), flags=(cv2.INTER_AREA if cw / W_ > 1.6 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    p = pic(n, w, h); u = float(np.clip(t / sec, 0, 1.6)); s = (1.02 + .085 * u if dirn > 0 else 1.155 - .085 * u) / 1.16; return cv2.warpAffine(p, np.float32([[s, 0, W_ / 2 - s * p.shape[1] / 2], [0, s, H_ / 2 - s * p.shape[0] / 2]]), (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
@lru_cache(5)
def pic(n, w, h):
    """a photograph cut to shape, a little larger than it will be shown, so it can drift"""
    q = CR[n]; a = cv2.imread(f"{C}/pic/{q['file']}")[..., ::-1]; fx, fy = q.get("focus", (.5, .5)); r = w / h; ih, iw = a.shape[:2]; cw, ch = (int(ih * r), ih) if iw / ih > r else (iw, int(iw / r)); x, y = int((iw - cw) * fx), int((ih - ch) * fy); return cv2.resize(a[y:y + ch, x:x + cw], (int(w * 1.16 * Q), int(h * 1.16 * Q)), interpolation=cv2.INTER_AREA)
def full(t, a, n, place=None, sub="", dim=.94, sec=10., dirn=1):
    """one picture across the whole screen, with its place in the corner"""
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im = (moving(n, 2560, 1440, t - a, sec, dirn) * (dim - .52 * np.clip((yy - .66) / .34, 0, 1))).astype(np.uint8); e = fade(t, a + .25); place != "" and text(im, 110, 1180, place or CR[n]["place"], "d", 96, IVORY, e); sub and text(im, 114, 1300, sub, "s", 36, SAND, e); text(im, 2450, 1346, CR[n]["by"], "s", 23, IVORY, .8 * e, "r"); return im
def pair(t, a, l, r, ka=0.0, kb=0.0):
    """two pictures side by side, Italy on the left as always"""
    e = W // 2; im = np.zeros((H, W, 3), np.uint8); im[:, :e] = moving(l, 1280, 1440, t - a); im[:, e:] = moving(r, 1280, 1440, t - a, 10., -1)
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im = (im * (.92 - .55 * np.clip((yy - .55) / .45, 0, 1))).astype(np.uint8); im[:, e - int(3 * Q):e + int(3 * Q)] = (10, 14, 26)
    for n, x, k, col in ((l, 80, ka or a, IT), (r, 1360, kb or a, NZ)): text(im, x, 1180, CR[n]["place"], "d", 92, col, fade(t, k + .25)); text(im, x + 1120, 1384, CR[n]["by"], "s", 21, IVORY, .8 * fade(t, k + .25), "r")
    return im

@lru_cache(12)
def halo(w, h, m): y, x = np.ogrid[-m:h + m, -m:w + m]; d = np.hypot(np.maximum(np.maximum(-x, x - w), 0), np.maximum(np.maximum(-y, y - h), 0)).astype(np.float32); return (np.exp(-d / Q / 34) * (d > 0) * np.clip((m - d) / (m * .3), 0, 1))[..., None].astype(np.float32)
def photo(im, t, a, z, n, x, y, w, h, spot=None, dirn=1, cap=True, size=52, side="b", fast=0):
    """a photograph laid on the map, moving slowly, tied to its place by a line"""
    k = fade(t, a, z, .25, .2) if fast else fade(t, a, z, .7, .45)
    if k < .01: return
    w_, h_ = int(w * Q), int(h * Q); b = moving(n, w, h, t - a, 12., dirn).astype(np.float32); X, Y = int(x * Q), int(y * Q); m_ = int(210 * Q); y0, y1, x0, x1 = max(Y - m_, 0), min(Y + h_ + m_, im.shape[0]), max(X - m_, 0), min(X + w_ + m_, im.shape[1]); sh = halo(w_, h_, m_)[y0 - Y + m_:y1 - Y + m_, x0 - X + m_:x1 - X + m_]; R_ = im[y0:y1, x0:x1]; R_[:] = (R_ * (1 - (.62 * k) * sh)).astype(np.uint8)
    if spot: tx = float(np.clip(spot[0], x + 40, x + w - 40)); e = y + h if spot[1] > y + h else y; line(im, [spot, (tx, e)] if spot[1] > y + h or spot[1] < y else [spot, (x if spot[0] < x else x + w, float(np.clip(spot[1], y + 40, y + h - 40)))], k, IVORY, 2.6, 9)
    g = np.linspace(0, 1, h_)[:, None, None].astype(np.float32); b *= 1 - .62 * np.clip((g - .74) / .26, 0, 1) if cap else 1; r = im[Y:Y + h_, X:X + w_]; b = b[:r.shape[0], :r.shape[1]]; r[:] = (r * (1 - k) + b * k).astype(np.uint8); bw = max(int(2 * Q), 1); ed = np.array((236, 228, 212), np.float32)
    for s_ in (np.s_[:bw], np.s_[-bw:], np.s_[:, :bw], np.s_[:, -bw:]): r[s_] = (r[s_] * (1 - .8 * k) + ed * .8 * k).astype(np.uint8)
    if cap: text(im, x + 30, y + h - 34 - size * 1.25, cap if isinstance(cap, str) else CR[n]["place"], "d", size, IVORY, k); text(im, x + w - 26, y + h - 48, CR[n]["by"], "s", 21, IVORY, .8 * k, "r")
def key(im, t, a, z, stops, label, y=1210, x=114, w=560, f="{:g}", an=None):
    k = fade(t, a, z); n = len(stops); s = w / n
    if k < .01: return
    text(im, x, y - 44, label, "s", 28, SAND, k)
    for i, (v, c) in enumerate(stops): r = np.s_[int(y * Q):int((y + 16) * Q), int((x + i * s) * Q):int((x + (i + 1) * s - 3) * Q)]; im[r] = (im[r] * (1 - k) + np.array(c) * k).astype(np.uint8); text(im, x + i * s, y + 26, f.format(v), "b", 25, SAND, k)


# ── the two shapes ──
Z = np.load(f"{C}/gr/shapes.npz"); GOLDC, ICEC = (1.05, .58, .20), (.22, .62, 1.05); CC = lambda w: GOLDC if w == "it" else ICEC; TOWN = {"Milan": (9.19, 45.464), "Ancona": (13.519, 43.616), "Naples": (14.268, 40.852), "Grosseto": (11.11, 42.76), "Volterra": (10.86, 43.40), "Etna": (14.995, 37.75), "Stromboli": (15.21, 38.79), "Cassino": (13.83, 41.49), "Queenstown": (168.663, -45.031), "Christchurch": (172.636, -43.532), "Auckland": (174.763, -36.848), "Wellington": (174.777, -41.289), "Hokitika": (170.967, -42.717), "Franz Josef": (170.18, -43.46), "Rakiura": (168.0, -46.95), "Nelson": (173.284, -41.271), "Taupō": (175.9, -38.8)}
def rings(w):
    a = Z[w]; a = np.c_[a[:, 0] - SH, -a[:, 1]] if w == "nz" else a; i = 0
    for n in Z[w + "_n"]: yield a[i:i + n]; i += n
ISL = dict(all=None, north=(1,), south=(0,), stewart=(2,), mainland=(0,))
def shape_(im, c, w, k=1.0, fill=.0, wid=4.0, glow=.5, only=None, real=False):
    """a country drawn as light: its coast, a soft glow, and a thin wash inside"""
    if k < .01: return
    R = [];
    for i_, r in enumerate(rings(w)):
        if only and i_ not in ISL[only]: continue
        if real: r = np.c_[r[:, 0] + SH, -r[:, 1]]
        q, ok = c.project(xyz(r[:, 0], r[:, 1]), 2560, 1440); q = np.asarray(q); R.append(np.round(q * Q * 16).astype(np.int32))
    m = np.zeros(im.shape[:2], np.uint8); cv2.polylines(m, R, True, 255, max(1, int(wid * Q)), cv2.LINE_AA, 4); a = m.astype(np.float32) / 255
    g = cv2.GaussianBlur(cv2.resize(a, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 5 * Q); a = np.minimum(a + glow * cv2.resize(g, (W, H)) * 1.6, 1)
    if fill: f = np.zeros_like(m); [cv2.fillPoly(f, [r], 255, cv2.LINE_AA, 4) for r in R]; a = np.maximum(a, f.astype(np.float32) / 255 * fill)
    a = (a * k)[..., None]; im[:] = (im * (1 - a) + np.array(IT if w == "it" else NZ, np.float32) * a).astype(np.uint8)
def arrow(im, P, k, cols, w=26):
    """a broad smooth arrow that changes colour along its way"""
    if k < .01: return
    P = np.array(P, float); u = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; s = np.linspace(0, u[-1], 220); X = np.stack([PchipInterpolator(u, P[:, i])(s) for i in (0, 1)], 1); m = np.zeros(im.shape[:2], np.float32); col = np.zeros_like(im, np.float32); cs = np.array(cols, float); d = X[-1] - X[-8]; d /= np.hypot(*d); e = np.array((-d[1], d[0])); f = lambda p: tuple(int(v * Q * 16) for v in p); L = np.zeros(im.shape[:2], np.uint8)
    for i in range(219): c = tuple(np.array([np.interp(i / 219, np.linspace(0, 1, len(cs)), cs[:, j]) for j in range(3)])); ww = max(1, int(w * (.35 + .65 * min(i / 90, 1)) * Q)); cv2.line(col, f(X[i]), f(X[i + 1]), c, ww + 4, cv2.LINE_8, 4); cv2.line(L, f(X[i]), f(X[i + 1]), 255, ww, cv2.LINE_AA, 4)
    T = np.array([X[-1] + d * w * 2.6, X[-1] + e * w * 1.55, X[-1] - e * w * 1.55]); T = np.round(T * Q * 16).astype(np.int32); cv2.fillPoly(col, [T], tuple(cs[-1]), cv2.LINE_8, 4); cv2.polylines(col, [T], True, tuple(cs[-1]), 5, cv2.LINE_8, 4); cv2.fillPoly(L, [T], 255, cv2.LINE_AA, 4)
    sh = cv2.GaussianBlur(L, (0, 0), 14 * Q).astype(np.float32)[..., None] / 255 * .55 * k; a = L.astype(np.float32)[..., None] / 255 * k * .95; im[:] = (im * (1 - sh) * (1 - a) + col * a).astype(np.uint8)
def spot(c, lo, la, w, col, r=.012): G.points(c, xyz(lo - (SH if w == "nz" else 0), -la if w == "nz" else la)[None] * 1.0004, np.array([[*(lin(col) * 2.2), 1.0]]), r)
def names(im, t, a, y=60, mirrored=True): k = fade(t, a); shade(im, .72, 0, 300); text(im, 70, y, "Italy", "d", 88, IT, k); text(im, 2490, y, "New Zealand", "d", 88, NZ, k, "r"); mirrored and text(im, 2486, y + 112, "mirrored", "s", 40, IVORY, k, "r")
def halves(cams, field=None, after=None, bloom=.4, iso=None, **k):
    def one(w, x): c = cams(w, x); G.ground(c, w, cc=CC(w), field=field and field(w), iso=iso and iso(w), **{**dict(month=7, pk=.8, coast=.9, lights=.5, bg=.55, wlk=0.0), **k}); im = end(bloom); after and after(im, c, w); return im
    return two(one)
SRC = "New Zealand, mirrored in the equator and moved 159 degrees west. Ground and city lights: NASA"

# ── movement ──
def path_(P, n=60): P = np.asarray(P, float); u = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, u[-1], n); return np.stack([PchipInterpolator(u, P[:, i])(q) for i in (0, 1)], 1)
def strokes(im, items, col, shadow=.6):
    """items: (points n x 2 on the 2560 page, strength, width, head size), all in one colour with a soft dark edge"""
    items = [(np.asarray(p, np.float32) * Q, a, w * Q, h * Q) for p, a, w, h in items if a > .01 and len(p) > 1]
    if not items: return
    A = np.concatenate([p for p, *_ in items]); m = int(60 * Q); x0, y0 = np.maximum(np.floor(A.min(0)).astype(int) - m, 0); x1, y1 = np.minimum(np.ceil(A.max(0)).astype(int) + m, (im.shape[1], im.shape[0]))
    if x1 <= x0 or y1 <= y0: return
    L = np.zeros((y1 - y0, x1 - x0), np.uint8); f = lambda p: np.round((p - (x0, y0)) * 16).astype(np.int32)
    for p, a, w, h in items:
        d = p[-1] - p[max(-6, -len(p))]; d = d / (np.linalg.norm(d) + 1e-6); n = np.array((-d[1], d[0])); v = int(255 * min(a, 1)); q = p.copy(); q[-1] = p[-1] - d * h * .6; cv2.polylines(L, [f(q)], False, v, max(1, int(round(w))), cv2.LINE_AA, 4); h and cv2.fillConvexPoly(L, f(np.array([p[-1], p[-1] - d * h + n * h * .56, p[-1] - d * h - n * h * .56])), v, cv2.LINE_AA, 4)
    k = L[..., None].astype(np.float32) / 255; s = np.clip(cv2.GaussianBlur(L, (0, 0), 9 * Q).astype(np.float32) / 255 * 1.7, 0, 1)[..., None] * shadow; r = im[y0:y1, x0:x1]; r[:] = np.clip((r * (1 - s)) * (1 - k) + np.array(col, np.float32) * k, 0, 255).astype(np.uint8)
def flow(im, P, t, k, col, n=3, speed=.35, size=.30, w=7, head=34, shadow=.6, off=0.0):
    """n arrows running along the path P, one after another"""
    if k < .01: return
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; o = []
    for i in range(n):
        u = (t * speed + i / n + off) % 1; a, b = u * (1 + size) - size, u * (1 + size); q = np.linspace(max(a, 0), min(b, 1), 14) * s[-1]; o.append((np.stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], 1), k * float(ease(u / .16) * ease((1 - u) / .16)), w, head))
    strokes(im, o, col, shadow)
COOL, HOT = (150, 205, 240), (255, 138, 66); WAY = [COOL, COOL, (240, 226, 200), HOT]
def grow(im, P, u, k=1.0, cols=WAY, w=30):
    """the broad arrow, drawn as far as u along its way"""
    if u < .06 or k < .01: return
    X = path_(P, 80); n = max(int(np.ceil(u * 79)), 4); e = u * 79; i = min(int(e), 78); tip = X[i] + (X[i + 1] - X[i]) * (e - i); q = np.linspace(0, u, 8); cs = np.array(cols, float); g = np.linspace(0, 1, len(cs)); arrow(im, np.r_[X[:i + 1:max(1, i // 9)][:-1], [tip]] if i > 9 else np.r_[X[:1], [tip]], k, [[np.interp(v, g, cs[:, j]) for j in range(3)] for v in q], w)
def upright(lon, lat, dist, sx=0.0, sy=0.0, draw=None, **k):
    """New Zealand the right way up. The mirrored picture turned over is the real one, so both share one ground. Gives the picture and where a place is on it"""
    c = Cam(lon - SH, -lat, dist, 0, 0, 34, shift=(sx, -sy)); G.ground(c, "nz", **{**dict(month=7, pk=.8, coast=0, lights=.4, bg=.55, wlk=0.0), **k}); im = end(.4); draw and draw(im, c); im = cv2.flip(im, 0); return im, lambda lo, la: (lambda p: (p[0], 1440 - p[1]))(at(c, lo, la, "nz")), c
def label(im, p, X, Y, s, sm, k, col, size=80, an="l"):
    if k < .01: return
    line(im, [p, (X, Y)], k, IVORY, 2.6, 9); o = 18 if an == "l" else -18; text(im, X + o, Y - size * .62, s, "d", size, col, k, an); sm and text(im, X + o, Y + size * .62, sm, "s", 34, IVORY, k, an)
def erase(im, c, k):
    """take New Zealand off the picture: its place is filled from the sea round it"""
    if k < .01: return
    m = np.zeros((H // 2, W // 2), np.uint8)
    for r in list(rings("nz")): q, _ = c.project(xyz(r[:, 0] + SH, -r[:, 1]), 2560, 1440); cv2.fillPoly(m, [np.round(np.asarray(q) * Q * 8).astype(np.int32)], 255, cv2.LINE_AA, 4)
    e = int(18 * Q) | 1; m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))).astype(np.float32) / 255; g = cv2.GaussianBlur(m, (0, 0), 5 * Q); f = 1 - (cv2.dilate(m, np.ones((5, 5))) > .02).astype(np.float32); a = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA).astype(np.float32); s = 40 * Q; b = cv2.GaussianBlur(a * f[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(f, (0, 0), s), 1e-3)[..., None]; g = cv2.resize(np.clip(g * 1.3, 0, 1), (W, H))[..., None] * k; im[:] = (im * (1 - g) + cv2.resize(b, (W, H)) * g).astype(np.uint8)
def boldnum(im, t, a, x, y, v, sub, col=IVORY, size=170, an="l", z=1e9): rise(im, t, a, z, x, y, v, "d", size, col, an); text(im, x + (4 if an == "l" else 0), y + size * 1.2, sub, "s", 38, IVORY, fade(t, a + .2, z - .3), an)
SEASIDE = dict(month=7, pk=.75, coast=0, lights=.5, bg=.5, wlk=0.0)

# ── the flip ──
LIFT, HOVER = .5, .40
F0, F1, S0, S1 = cue("hook1", "flip") - .55, cue("hook1", "slide") + .35, cue("hook1", "slide") - .1, cue("hook1", "lands") + .1; U0 = cue("hook1", "upside") - .1
def poise(t):
    """where the country is: its turn, its slide, and how far it floats above the ground"""
    u = float(np.clip((t - F0) / (F1 - F0), 0, 1)); k = .3; w = min(u, 1 - u); w = (w * w / (2 * k) if w < k else w - k / 2) / (1 - k); q = float(np.clip((t - S0) / (S1 - S0), 0, 1)); q = q * q * (3 - 2 * q); return np.pi * (w if u < .5 else 1 - w), q, .10 * float(ease((t - U0) / (F0 + .3 - U0)) * (1 - np.clip((t - S1 + .9) / .9, 0, 1) ** 3))
def page_px(c, lon, lat, th, sl, hov=0.0): b = np.radians(lat) * np.cos(th); h = hov + (HOVER - np.radians(lat + 41) * LIFT) * np.sin(th) + .0006; o = np.radians(lon - SH * sl); p, _ = c.project(((1 + h) * np.array((np.cos(b) * np.cos(o), np.cos(b) * np.sin(o), np.sin(b))))[None], 2560, 1440); return p[0]
FLIPCAM = path([(0, 172.5, -40.5, 3300, .30, .0), (U0, 171, -37, 4600, .30, .0), (F0 + .1, 166, -24, 10500, .26, .0), ((F0 + F1) / 2, 160, 2, 17500, .22, -.12), (F1 + .2, 142, 16, 15500, .20, -.06), ((S0 + S1) / 2 + .3, 88, 27, 13200, .18, -.04), (S1 - .8, 30, 37, 7600, .16, .0), (S1 + .5, 12.6, 41.4, 3300, .12, .0), (b0("hook2") - .3, 11.9, 41.1, 2700, .10, 0)])
def flip(t):
    """New Zealand lifts off the planet, falls over the equator, slides west and locks on to Italy"""
    c = FLIPCAM(t); th, sl, hv = poise(t); ld = float(ease((t - S1 + .25) / .8)); hit = float(np.exp(-max(t - S1, 0) * 2.1)) * float(ease((t - S1 + .06) / .24)); lift = float(ease((t - U0) / .8)); far = float(np.clip((8200 - c.dist) / 3500, 0, 1)); near = float(np.clip((5200 - c.dist) / 1900, 0, 1)) * float(t > S0)
    G.ground(c, ghost=.92 * lift, coast=.5 * (1 - near), cc=GOLDC if t > S0 else ICEC, lights=1.15 - .5 * near, regk=far if t > S0 else 0.0, month=7, pk=.6 * near, bg=None if near == 0 else .5 * near + 1 - near, wlk=(1 - near) * float(np.clip((c.dist - 3000) / 1800, 0, 1)))
    ek = fade(t, U0 + .3, S0 + 3.2, .6, .9)
    if ek > .01:          # the equator, the hinge of the flip
        lo = np.arange(20., 220., .5); on = (np.arange(len(lo)) // 3) % 2 == 0; a_, b_ = xyz(lo[on], lo[on] * 0, 12.), xyz(lo[on] + .5, lo[on] * 0, 12.); n = len(a_); q = np.tile(np.r_[lin(IVORY) * 1.5, .95 * ek], (n, 1)); G.strips(c, a_, b_, q, q, np.full(n, .0042), np.full(n, .0042))
    if lift > 0 and (0 < sl < 1 or 0 < th < np.pi):
        for j in (4, 3, 2, 1): h_, s_, v_ = poise(t - j * .08); G.page(c, h_, s_, hov=v_, hover=HOVER, a=(.17 - .03 * j) * (1 - ld), rest=.5, glow=.8, edge=1.1, lift=LIFT)
    G.page(c, th, sl, a=1 - .7 * ld, rest=1 - .9 * ld, hov=hv, hover=HOVER, glow=.35 + 1.0 * lift + 1.4 * hit, edge=1 + .7 * lift, lift=LIFT)
    im = end(.6 + .3 * hit); k = ld; shape_(im, c, "nz", k, .30, 4.5); shape_(im, c, "it", max(k, fade(t, S0 + 1.4)), .16, 4.0)
    if hit > .01: im = cv2.addWeighted(im, 1, np.full_like(im, (150, 205, 255)), .10 * hit ** 2.2, 0)
    k = fade(t, .2, S1 - 1.6); q = page_px(c, 170.2 if t < F0 else 172, -43, th, sl, hv); ly = q[1] - (60 if th < 1.5 else -40); text(im, q[0] - 130, ly, "New Zealand", "d", 84, NZ, k * float(np.clip((1270 - ly) / 70, 0, 1)), "r")
    k = fade(t, S0 + 1.8, S1 - .9); x, y = at(c, 12.0, 42.5, "it"); text(im, x - 100, y - 120, "Italy", "d", 84, IT, k, "r"); x, y = at(c, float(np.clip(c_lon(t) + 14, 24, 214)), 0, "it"); text(im, x, y + 26, "Equator", "s", 40, IVORY, ek, "m")
    words(im, t, F0 - .1, S0 + 1.9, "", "Flip it,\nslide it", y=920, size=160); words(im, t, S1 + .1, 1e9, "", "It lands\non Italy", y=920, size=160); credit(im, SRC); return (im * float(ease(t / .5 + .15))).astype(np.uint8) if t < .5 else im
_k = np.array([0, U0, F0 + .1, (F0 + F1) / 2, F1 + .2, (S0 + S1) / 2 + .3, S1 - .8, S1 + .5]); c_lon = PchipInterpolator(_k, [172.5, 171, 166, 158, 140, 88, 30, 12.6], extrapolate=False); _c = c_lon; c_lon = lambda t: float(_c(np.clip(t, _k[0], _k[-1])))
def landed(t):
    """three pairs of cities, each lit as it is named, then the two winters"""
    a, z = b0("hook2") - .3, b0("hook3") - .25; c = path([(a, 11.9, 41.1, 2700, .10, 0), (a + 3.4, 11.4, 41.3, 2350, .30, 0), (z, 11.6, 41.2, 2250, .30, 0)])(t); G.ground(c, **{**SEASIDE, "pk": .6}); im = end(.36); shape_(im, c, "it", 1, .16, 4.5); shape_(im, c, "nz", 1, .30, 4.5); w = cue("hook2", "winters") - .5
    for (p, q, X, Y, an), u, v in zip((("Milan", "Queenstown", 930, 250, "r"), ("Ancona", "Christchurch", 2020, 420, "l"), ("Etna", "Auckland", 2110, 1200, "l")), (("milan", "queenstown"), ("ancona", "christchurch"), ("etna", "auckland")), range(3)):
        for n, cc, col, dy, g in ((p, "it", IT, -44, u[0]), (q, "nz", NZ, 48, u[1])): k = fade(t, cue("hook2", g) - .25, w); x, y = at(c, *TOWN[n], cc); k > .01 and line(im, [(x, y), (X, Y + dy)], k, col, 2.6, 9); text(im, X + (18 if an == "l" else -18), Y + dy - 40, n, "d", 66, col, k, an)
    s = at(c, *TOWN["Queenstown"], "nz"); g = cue("hook2", "christchurch") + 1.2; photo(im, t, cue("hook2", "queenstown") + .1, w - .1, "glenorchy", 90, 500, 560, 400, None, 1, True, 34); photo(im, t, cue("hook2", "milan") + .2, w - .1, "milan", 90, 930, 560, 380, None, -1, True, 34)
    for n, cc, v, col, sm, X, Y, an, d in (("Naples", "it", "9.2°", IT, "Naples in January", 800, 900, "r", 0), ("Wellington", "nz", "9.8°", NZ, "Wellington in July", 800, 480, "r", .5)): k = fade(t, w + .2 + d); x, y = at(c, *TOWN[n], cc); k > .01 and line(im, [(x, y), (X + 24, Y + 110)], k, col, 2.6, 9); rise(im, t, w + .2 + d, 1e9, X, Y, v, "d", 210, col, an); text(im, X - 6, Y + 250, sm, "s", 40, IVORY, k, an)
    words(im, t, w, 1e9, "", "Nearly the\nsame winter", y=110, size=120); credit(im, SRC if t < w else "Average of the coldest month, 1991 to 2020: World Meteorological Organization"); return im
def summers(t):
    a, m = b0("hook3") - .25, cue("hook3", "find") - .5
    if t < m: im = pair(t, a, "naples", "milford"); shade(im, .6, 0, 460); rise(im, t, a + .3, 1e9, 1280, 110, "The summers don’t match", "d", 150, IVORY, "m"); return im
    c = path([(m, 12.4, 41.0, 2900, -.30, 0), (b0("map1"), 12.4, 41.4, 2500, -.30, 0)])(t); G.ground(c, **SEASIDE); im = end(.4); shape_(im, c, "it", 1, .16, 4.5); shape_(im, c, "nz", 1, .30, 4.5); words(im, t, cue("hook3", "share") - .3, 1e9, "", "They share\na winter", y=420, x=1560, size=140); words(im, t, cue("hook3", "not", 1) - .1, 1e9, "", "but not\na summer", y=760, x=1560, size=140, col=GOLD); credit(im, SRC); return im

# ── boot, fish, canoe, anchor ──
def boot1(t):
    a, m = b0("map1") - .5, cue("map1", "but") + .1
    if t < m: c = path([(a, 12.4, 41.6, 2700, 0, 0), (m, 12.4, 41.6, 2450, 0, 0)])(t); G.ground(c, **SEASIDE); im = end(.36); g = fade(t, cue("map1", "boot") - 1.0); shape_(im, c, "it", 1, .10 + .22 * g, 5); tag(im, c, 17.4, 40.6, "it", 330, -120, "The boot", "Italy", g, IT, 110); credit(im, "Ground and city lights: NASA"); return im
    f, k_, s_ = cue("map1", "fish") - .5, cue("map1", "canoe") - .5, cue("map1", "anchor") - .4
    def draw(im, c): shape_(im, c, "nz", 1, 0, 3.5); [shape_(im, c, "nz", fade(t, q), .42, 6, only=n) for q, n in ((f, "north"), (k_, "south"), (s_, "stewart"))]
    d = float(np.interp(t, [m, b0("map2")], [2650, 2450])); im, P, c = upright(173.0, -41.2, d, .0, 0.0, draw); label(im, P(176.0, -38.6), 1900, 330, "The fish", "Te Ika-a-Māui, the North Island", fade(t, f), NZ, 100); label(im, P(170.9, -43.6), 860, 720, "The canoe", "Te Waka-a-Māui, the South Island", fade(t, k_), NZ, 100, "r"); label(im, P(167.9, -46.97), 800, 1080, "The anchor stone", "Rakiura, Stewart Island", fade(t, s_), NZ, 88, "r"); text(im, 110, 110, "New Zealand, the right way up", "s", 44, IVORY, fade(t, m + .3)); credit(im, "Ground and city lights: NASA"); return im
def boot2(t):
    a, z = b0("map2") - .3, b0("map3") - .3; c = path([(a, 11.6, 41.1, 2620, -.06, 0), (z, 11.6, 41.3, 2420, -.06, 0)])(t); G.ground(c, **{**SEASIDE, "pk": .4, "lights": .2, "bg": .45}); im = end(.3); T = [cue("map2", w) - .4 for w in ("boot", "fish", "canoe", "anchor")]; shape_(im, c, "it", 1, .10, 5); shape_(im, c, "nz", 1, .10, 4); [shape_(im, c, "nz", fade(t, q), .36, 5.5, only=n) for q, n in zip(T[1:], ("north", "south", "stewart"))]
    for (lo, la, w, X, Y, s, sm), q in zip(((17.6, 40.5, "it", 2010, 640, "The boot", "Italy"), (175.9, -38.6, "nz", 1900, 960, "The fish", "the North Island"), (171.0, -43.4, "nz", 760, 690, "The canoe", "the South Island"), (168.0, -46.95, "nz", 780, 240, "The anchor stone", "in the middle of Switzerland")), T): label(im, at(c, lo, la, w), X, Y, s, sm, fade(t, q), IT if w == "it" else NZ, 88, "l" if X > 1200 else "r")
    credit(im, SRC); return im
def missing(t):
    """Blenheim and Molise; then the world map that forgets New Zealand"""
    a, m, z = b0("map3") - .3, cue("map3", "new") - .2, b0("sea1") - .5
    if t < m: c = path([(a, 11.8, 41.9, 1500, 0, .10), (m, 12.6, 41.8, 1150, 0, .10)])(t); G.ground(c, **{**SEASIDE, "pk": .85, "lights": .3}); im = end(.36); shape_(im, c, "it", .7, 0, 3.5); shape_(im, c, "nz", 1, .18, 4.5); p, q = at(c, 173.95, -41.51, "nz"), at(c, 14.66, 41.56, "it"); photo(im, t, a + .5, m, "marlborough", 90, 330, 800, 600, p, 1, False); photo(im, t, cue("map3", "campobasso") - .3, m, "molise", 1670, 330, 800, 600, q, -1, False); text(im, 110, 960, "Blenheim, Marlborough", "d", 66, NZ, fade(t, a + .7)); text(im, 1690, 960, "Molise", "d", 66, IT, fade(t, cue("map3", "campobasso"))); text(im, 1692, 1050, "Campobasso is its capital", "s", 38, IVORY, fade(t, cue("map3", "capital"))); credit(im, SRC); return im
    g = cue("map3", "left") - .4; b = cue("map3", "film") - .5; c = path([(m, 160, -20, 11800, .56, 0), (z + .5, 168, -26, 10400, .56, 0)])(t); gone = fade(t, g, b, .8, .9); G.ground(c, ghost=.96 * gone, coast=.45 * (1 - gone), lights=1.1, regk=0.0); G.page(c, 0, 0, a=1 - gone, rest=1, glow=.5 + 1.2 * fade(t, b), edge=1); im = end(.7); erase(im, c, gone); x, y = at(c, 177.5, -40.5, "it"); text(im, x + 60, y - 60, "New Zealand", "d", 76, NZ, 1 - gone); text(im, x + 60, y - 40, "nothing to see here", "s", 40, SAND, gone * fade(t, g + .8)); words(im, t, g, 1e9, "", "Left off\nthe map", y=520, size=160); credit(im, "City lights: NASA"); return im

# ── the sea ──
SEAS = [(10, (24, 58, 140)), (13, (24, 104, 178)), (16, (40, 160, 196)), (19, (130, 214, 210)), (22, (255, 232, 184)), (25, (255, 170, 88)), (28, (255, 96, 70))]; SEAT = lutc(SEAS, 5, 30, .94)
@lru_cache(26)
def seam(w, m):
    """one month of sea on the shared frame, carried a little way over the land so the coast is clean"""
    a = D["sst"][m].astype(np.float32); x0, x1, y0, y1 = -12, 36, 30, 53; la = np.arange(y1, y0, -.2); lo = np.arange(x0, x1, .2); i = ((90 - (la if w == "it" else -la)) * 5).astype(int); j = ((lo + (0 if w == "it" else SH) + 180) % 360 * 5).astype(int); f = a[np.ix_(i, j)].copy()
    for _ in range(60):
        m_ = f < -5
        if not m_.any(): break
        g = np.where(m_, 0, f); n = cv2.blur((~m_).astype(np.float32), (3, 3)); f = np.where(m_ & (n > 0), cv2.blur(g, (3, 3)) / np.maximum(n, 1e-6), f)
    return cv2.GaussianBlur(f, (0, 0), .8), (x0, y0 + .2, x1 - .2, y1)
def seat(w, d):
    """the sea d months into the shared year, which runs from each country's own midwinter"""
    x = d + (0 if w == "it" else 6); i = int(np.floor(x)); u = float(ease(x - i)); a, b = seam(w, i % 12); e, _ = seam(w, (i + 1) % 12); return a * (1 - u) + e * u, b
MON = "January February March April May June July August September October November December".split()
SEAC = lambda t, a, z: lambda w, x: Cam(12.4, 42.0, float(np.interp(t, [a, z], [2000, 1850])), 0, 0, 34, shift=(x + .02, .0))
def winters(t):
    a, z = b0("sea1") - .5, b0("sea2") - .25; N = dict(it=[("Naples", "9.2°", "9", 430, 850), ("Florence", "6.6°", "florence", 330, 330)], nz=[("Wellington", "9.8°", "wellington", 1430, 850), ("Christchurch", "6.0°", "christchurch", 2010, 330)]); TOWN["Florence"] = (11.20, 43.81); q = dict(Wellington=cue("sea1", "averages") + .2, Naples=cue("sea1", "naples") - .1, Christchurch=cue("sea1", "christchurch"), Florence=cue("sea1", "florence"))
    def after(im, c, w):
        for n, v, _, X, Y in N[w]: k = fade(t, q[n]); x, y = at(c, *TOWN[n], w); e = X + width(v, "d", 170) + 10; k > .01 and line(im, [(x, y), (e if x > e else X - 14, Y + 110)], k, IVORY, 2.6, 9); rise(im, t, q[n], 1e9, X, Y, v, "d", 170, IVORY); text(im, X + 6, Y + 205, n, "s", 42, CCT[w], k)
    im = halves(SEAC(t, a, z), after=after, lights=.4); names(im, t, a + .2); text(im, 1424, 1240, "The average of each town's coldest month", "s", 36, IVORY, fade(t, a + .8)); credit(im, "1991 to 2020: World Meteorological Organization"); return im
CCT = dict(it=IT, nz=NZ)
def sea(t):
    """the summers part company; then the sea through half a year, and why"""
    a, z = b0("sea2") - .25, b0("sea3") - .3; s = cue("sea2", "difference") - .3; d = 7 * float(np.clip((t - s - 1.0) / (cue("sea2", "august") - s - 1.0), 0, 1)); f = cue("sea2", "about") - .3; on = fade(t, s, 1e9, 1.0)
    def after(im, c, w):
        n, v, sm, X, Y, q = ("Naples", "26°", "Naples in August", 430, 850, cue("sea2", "26|twenty-six") - .5) if w == "it" else ("Wellington", "18°", "Wellington in February", 1430, 850, cue("sea2", "18|eighteen") - .4); k = fade(t, q, s); x, y = at(c, *TOWN[n], w); k > .01 and line(im, [(x, y), (X + width(v, "d", 200) + 14, Y + 120)], k, IVORY, 2.6, 9); rise(im, t, q, s, X, Y, v, "d", 200, IVORY); text(im, X + 6, Y + 240, sm, "s", 40, IVORY, k)
        if w == "it": k = fade(t, f); x, y = at(c, 13.8, 40.6, w); k > .01 and line(im, [(x, y), (X + 280, Y + 120)], k, IVORY, 2.6, 9); rise(im, t, f, 1e9, X, Y, "26°", "d", 200, IVORY); text(im, X + 6, Y + 240, "the sea off Naples", "s", 40, IVORY, k)
    im = halves(SEAC(t, a, z), field=lambda w: (*seat(w, d), SEAT, .95 * max(on, .001)), fsea=1.0, after=after, lights=.3); names(im, t, -9); shade(im, 0, .75 * on, 420); key(im, t, s, 1e9, SEAS, "Average sea temperature, °C", x=1424, w=560, y=1230); i = int(d + .5) % 12
    if on > .01: text(im, 70, 176, MON[i], "s", 44, IVORY, on); text(im, 2486, 226, MON[(i + 6) % 12], "s", 44, IVORY, on, "r")
    credit(im, "Sea by month: NOAA Coral Reef Watch" if t > s else "Average of the warmest month, 1991 to 2020: World Meteorological Organization"); return im
def cutaway(t):
    """the two seas from the side: warmth lying on top, and warmth stirred down"""
    a, z = b0("sea3") - .3, cue("sea3", "as") - .3; dr = cue("sea3", "dropped") - .3; calm = float(ease((t - dr) / 1.1)); mixd = float(ease((t - cue("sea3", "stirring") + .8) / 3.0)); back = float(ease((t - cue("sea3", "warmed") + .7) / 1.8)); h, w = 360, 640; y, x = np.mgrid[0:h, 0:w].astype(np.float32); y /= h; x /= w; top = .30; o = np.zeros((h, w), np.float32)
    L = np.clip((y - top) / (1 - top), 0, 1); e = (1 - calm); wob = .055 * e * (np.sin(x * 31 - t * 1.5) * np.sin(y * 13 + t * .8) + .6 * np.sin(x * 53 + t * 1.1 + y * 9)) * np.clip(L * 5, 0, 1); TI = 13.5 + 12.5 / (1 + np.exp((L + .012 * np.sin(x * 22 - t * .5) - .20) / .045)); D1 = .17 + .45 * mixd - .42 * back; T0 = 20.5 - 4.0 * mixd + 7.0 * back; TN = 12.2 + (T0 - 12.2) / (1 + np.exp((L + wob - D1) / .07)); T = np.where(x < .5, TI, TN); rg, tb = lutc(SEAS, 5, 30, 1.0); c = tb[np.clip((T - 5) / 25 * 1023, 0, 1023).astype(int), :3] * (1 - .38 * L)[..., None]; c = cv2.resize(c.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC); im = (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    X = np.arange(0, 2561, 8.); yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; sky = np.broadcast_to(np.array((6, 11, 30)) * (1 - yy) + np.array((60, 84, 130)) * yy * 1.6, (H, W, 3)).clip(0, 255); amp = np.where(X < 1280, 3, 5 + 15 * e); ys = 1440 * top + amp * (np.sin(X / 58 - t * 2.2) + .5 * np.sin(X / 31 - t * 3.1)); P = np.r_[np.c_[X, ys], [[2560, 0], [0, 0]]]; m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(P * Q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = m[..., None] / 255.; im = (im * (1 - m) + sky * m).astype(np.uint8); strokes(im, [(np.c_[X, ys], .8, 4, 0)], (236, 246, 255), 0)
    im[:, W // 2 - int(3 * Q):W // 2 + int(3 * Q)] = (8, 12, 28); k = fade(t, a + .3); [flow(im, [(X0, 318), (X0 + 330, 318)], t, k * e, IVORY, 2, .55, .4, 11, 44, off=X0 / 990) for X0 in (1500, 1840, 2130)]
    for i, (X0, Y0, r) in enumerate(((1520, 660, 105), (1920, 700, 125), (2310, 660, 105))): v = np.linspace(0, 2 * np.pi, 40); flow(im, np.c_[X0 + r * 1.3 * np.sin(v), Y0 - r * np.cos(v)], t, k * e * mixd, IVORY, 1, .30, .6, 9, 38, off=i * .3)
    names(im, t, -9, mirrored=False); text(im, 74, 172, "sheltered, and hardly stirred", "s", 42, IVORY, k); text(im, 2486, 172, "open ocean and wind" if t < dr else "the wind drops", "s", 42, IVORY, fade(t, a + .3, dr - .25) if t < dr else fade(t, dr), "r"); text(im, 640, 505, "warm water stays on top", "b", 40, (60, 24, 10), k, "m", shadow=0); text(im, 640, 1080, "cold underneath", "b", 40, IVORY, k, "m"); text(im, 1920, 880, "the warmth is shared out", "b", 40, IVORY, mixd * (1 - back), "m"); text(im, 1920, 505, "the top warms up fast", "b", 40, (60, 24, 10), back, "m", shadow=0); text(im, 1920, 1080, "cold underneath", "b", 40, IVORY, k, "m"); credit(im, "A sketch of two seas in summer. The colours are temperature: orange is warm, blue is cold"); return im
def drink(t):
    a, z = cue("sea3", "as") - .3, b0("rain1") - .5; g = cue("sea3", "sixteen|16") - .5; j = cue("sea3", "drink") - .4
    def after(im, c, w):
        if w == "nz": k = fade(t, g); x, y = at(c, 174.77, -41.6, w); k > .01 and line(im, [(x, y), (1420 + width("16½°", "d", 200) + 14, 970)], k, IVORY, 2.6, 9); rise(im, t, g, 1e9, 1420, 850, "16½°", "d", 200, IVORY); text(im, 1426, 1090, "the sea off Wellington, at its warmest", "s", 38, IVORY, k)
        else: k = fade(t, a + .2); x, y = at(c, 13.8, 40.6, w); line(im, [(x, y), (710, 970)], k, IVORY, 2.6, 9); text(im, 430, 850, "26°", "d", 200, IVORY, k); text(im, 436, 1090, "the sea off Naples", "s", 38, IVORY, k); rise(im, t, j, 1e9, 70, 330, "“That’s a drink.”", "d", 84, IT)
    im = halves(lambda w, x: Cam(12.4, 42.0, 1850 - 6 * (t - a), 0, 0, 34, shift=(x + .02, .0)), field=lambda w: (*seat(w, 7), SEAT, .95), fsea=1.0, after=after, lights=.3); names(im, t, -9); shade(im, 0, .75, 420); key(im, t, a, 1e9, SEAS, "Average sea temperature, °C", x=1424, w=560, y=1230); credit(im, "Sea by month: NOAA Coral Reef Watch"); return im

# ── the rain ──
RAINS = [(300, (30, 66, 130)), (600, (24, 108, 172)), (1000, (40, 166, 194)), (1500, (136, 222, 216)), (2500, (255, 236, 186)), (4000, (255, 178, 92)), (6000, (255, 104, 74))]; RL = PL.lut(RAINS, 0, 7000, 1.0, .88)
@lru_cache(2)
def rainf(w): return cv2.GaussianBlur(D[f"rain_{w}"], (0, 0), 1.0)
@lru_cache(2)
def press(w):
    a = D["msl"][1 if w == "it" else 0].astype(np.float32); a = a / 100 if a.mean() > 5000 else a; a = a if w == "it" else np.roll(a[::-1], -int(round(SH * 2)), 1); return cv2.GaussianBlur(a, (0, 0), 1.6)
def westerlies(t):
    """summer: air sinking over Italy, wind running into New Zealand's mountains"""
    a, z = b0("rain1") - .5, b0("rain2") - .3; s, r, n = cue("rain1", "sinking") - .3, cue("rain1", "rome") - .3, cue("rain1", "westerlies") - .5
    def after(im, c, w):
        if w == "it":
            k = fade(t, s)
            for i, (lo, la) in enumerate(((7.0, 42.2), (11.0, 40.2), (11.6, 44.0), (14.6, 42.6), (15.2, 39.6))): x, y = at(c, lo, la, w); flow(im, [(x, y - 190), (x, y)], t, k * .95, (236, 248, 255), 1, .38, .7, 16, 60, off=i * .23)
            text(im, 74, 186, "summer air sinks and dries", "b", 40, IVORY, k); k = fade(t, r); x, y = at(c, 12.3, 41.85, w); k > .01 and line(im, [(x, y), (640, 1010)], k, IVORY, 2.6, 9); rise(im, t, r + .4, 1e9, 640, 1010, "12 mm", "d", 170, IVORY, "m"); text(im, 640, 1216, "Rome, in the whole of July", "s", 40, IVORY, k, "m")
        else:
            k = fade(t, n)
            for i, (p, q, e) in enumerate((((160.5, -45.6), (164.0, -45.3), (167.6, -44.8)), ((161.5, -43.4), (165.6, -43.2), (169.3, -42.9)), ((163.0, -41.2), (167.5, -41.4), (171.0, -41.8)))): flow(im, path_([at(c, *u, w) for u in (p, q, e)]), t, k, COOL, 3, .36, .3, 15, 58, off=i * .2)
            text(im, 2486, 226, "westerly winds, all year", "b", 40, IVORY, k, "r"); k = fade(t, cue("rain1", "wall") - .5); x, y = at(c, 170.6, -43.3, w); text(im, x + 60, y - 120, "The wall", "d", 80, IVORY, k)
    im = halves(lambda w, x: Cam(11.0 if w == "it" else 9.0, 42.2, float(np.interp(t, [a, z], [2050, 1900])), 0, 0, 34, shift=(x, 0)), iso=lambda w: (press(w), GLOBE, 1 if w == "it" else 2, .42, 1.1, (.72, .84, 1.0)), after=after, lights=.35); names(im, t, a + .2); credit(im, "Thin lines join equal pressure: ERA5 average. Arrows are a sketch"); return im
def wet(t):
    """Hokitika, where it lands, and the year's rain on one scale"""
    a, m, g, r, z = b0("rain2") - .3, cue("rain2", "lands") - .3, cue("rain2", "grosseto|grossetto", 1) - .2, cue("rain2", "560mm|rain") - 1.6, cue("rain2", "it's") - .3
    if t < m: return full(t, a, "storm", "Hokitika", "A storm coming in off the Tasman Sea")
    if t < g: c = path([(m, 11.2, 42.9, 1250, .0, 0), (g, 11.2, 42.8, 950, .0, 0)])(t); G.ground(c, **{**SEASIDE, "pk": .85, "lights": .35}); im = end(.36); shape_(im, c, "it", .7, 0, 3.5); shape_(im, c, "nz", 1, .20, 4.5); label(im, at(c, *TOWN["Hokitika"], "nz"), 1830, 300, "Hokitika", "New Zealand’s wet west coast", fade(t, m + .1), NZ, 96); label(im, at(c, *TOWN["Grosseto"], "it"), 900, 1030, "Grosseto", "Tuscany, about 20 miles away", fade(t, cue("rain2", "grosseto|grossetto") - .5), IT, 96, "r"); credit(im, SRC); return im
    if t < r: return full(t, g, "tuscany", "Tuscany", "In summer")
    if t < z:
        def after(im, c, w): lo, la, s, v, X, Y, q = (*TOWN["Grosseto"], "Grosseto", "560 mm", 740, 990, r + .6) if w == "it" else (*TOWN["Hokitika"], "Hokitika", "2,730 mm", 1690, 900, cue("rain2", "nearly") - .3); k = fade(t, q); x, y = at(c, lo, la, w); k > .01 and line(im, [(x, y), (X, Y)], k, IVORY, 2.6, 9); rise(im, t, q, 1e9, X, Y + 10, v, "d", 130, IVORY, "m"); text(im, X, Y + 166, s + ", in an average year", "s", 38, IVORY, k, "m")
        im = halves(lambda w, x: Cam(11.6, 42.6, 1560 - 12 * (t - r), 0, 0, 34, shift=(x + .02, .04)), field=lambda w: (rainf(w), BOX, RL, .92 * max(fade(t, r + .1, 1e9, 1.0), .001)), onland=1.0, after=after, lights=.12, pk=.3); names(im, t, -9); key(im, t, r + .3, 1e9, RAINS, "Rain in an average year, mm", x=1424, w=620, y=1230, f="{:,}"); credit(im, "Map: CHPclim. Totals, 1991 to 2020: WMO"); return im
    im = pair(t, z, "tuscany", "dogs", cue("rain2", "tuscany", 1) - .5, z); return im
def genoa(t):
    """a warm sea, damp air, and a storm that cannot move on"""
    a, m, z = b0("rain3") - .3, cue("rain3", "loads") - .6, b0("wind1") - .5
    if t < m: return full(t, a, "genoa", "Genoa", "The sea stays warm into autumn")
    s, r = cue("rain3", "stuck") - .5, cue("rain3", "one") - .3; c = path([(m, 9.6, 43.5, 830, .06, 0), (r, 9.2, 43.75, 780, .08, .02), (z + .5, 9.0, 43.9, 700, .10, .02)])(t); f, b = seat("it", 9); G.ground(c, "it", cc=GOLDC, field=(f, b, SEAT, .9), fsea=1.0, **{**SEASIDE, "coast": .8, "pk": .85, "lights": .3}); im = end(.36); k = fade(t, m + .2)
    for i, P in enumerate((((7.5, 42.0), (8.1, 43.2), (8.55, 44.15)), ((8.4, 42.0), (8.6, 43.2), (8.75, 44.2)), ((10.0, 42.6), (9.5, 43.5), (8.95, 44.25)))): flow(im, path_([at(c, *p, "it") for p in P]), t, k, IVORY, 3, .34, .28, 14, 54, off=i * .17)
    q = fade(t, s, 1e9, 1.2); x, y = at(c, 8.67, 44.56, "it")
    if q > .01:          # the storm: a soft pale mass that turns over but stays where it is, with rain under it
        R = 190 * (900 / c.dist) ; yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4 / Q; d = np.zeros_like(xx)
        for i in range(9): v = i * 2.4 + t * .10; rr = R * (.55 if i else 0) * (.7 + .3 * np.sin(i * 1.7 + t * .5)); d = np.maximum(d, np.exp(-((xx - x - rr * np.cos(v)) ** 2 + (yy - y + 30 - rr * .62 * np.sin(v)) ** 2) / (2 * (R * .40) ** 2)))
        d = cv2.resize(cv2.GaussianBlur(d, (0, 0), 3), (W, H), interpolation=cv2.INTER_CUBIC)[..., None].clip(0, 1) ** 1.3 * q; im = (im * (1 - .82 * d) + np.array((206, 220, 238)) * .82 * d).astype(np.uint8); g_ = np.random.default_rng(4); it = []
        for i in range(46): u = (t * 1.5 + g_.random()) % 1; X0, Y0 = x + g_.uniform(-1, 1) * R * .8, y + 10 + g_.uniform(-.35, .5) * R; it.append((np.array([(X0, Y0 + 90 * u), (X0 - 6, Y0 + 90 * u + 34)]), q * np.sin(np.pi * u) * .85, 5, 0))
        strokes(im, it, (24, 92, 190), 0)
    label(im, at(c, 8.93, 44.41, "it"), 1790, 800, "Genoa", "", fade(t, m + .3), IT, 84); label(im, (x, y), 1720, 330, "Rossiglione", "in the mountains behind Genoa", fade(t, cue("rain3", "town") - .4), IVORY, 74)
    words(im, t, m + .1, r - .1, "", "Warm sea,\ndamp air", "The storm stalls against the mountains\nand it all comes down in one place.", y=330, size=130); u = float(ease((t - cue("rain3", "740|seven") + 1.0) / 2.6)); k = fade(t, r); text(im, 110, 330, f"{int(round(740 * u))} mm", "d", 230, IVORY, k); text(im, 118, 620, "in twelve hours", "s", 50, IVORY, fade(t, cue("rain3", "12|twelve") - .4)); text(im, 118, 700, "4 October 2021", "s", 42, SAND, k); credit(im, "Rain: Copernicus. Sea in October: NOAA Coral Reef Watch. Storm and arrows are a sketch"); return im

# ── the same wind twice ──
NW = [(167.6, -41.4), (169.9, -42.35), (171.35, -43.1), (172.3, -43.5)]; GB = [(9.75, 41.75), (10.9, 42.45), (12.3, 43.15), (13.35, 43.62)]
def norwest(t):
    """the wind climbs, rains itself out and comes down warm: New Zealand the right way up"""
    a, z = b0("wind1") - .5, b0("wind2") - .2; w0, r0, d0 = cue("wind1", "wet") - .5, cue("wind1", "dropped") - .3, cue("wind1", "tumbles") - .3; u = .52 * float(ease((t - w0) / 2.4)) + .48 * float(ease((t - d0) / 2.8)); d = float(np.interp(t, [a, d0, z], [1500, 1350, 1250]))
    im, P, c = upright(171.2, -42.9, d, .06, -.02, lambda im, c: shape_(im, c, "nz", 1, 0, 3.0), lift=1.25); q = np.array([P(*p) for p in NW]); k = fade(t, r0, 1e9, .8)
    if k > .01:
        X = path_(q, 80)[40:57]; g_ = np.random.default_rng(7); it = []
        for i in range(44): v = (t * 1.3 + g_.random()) % 1; p = X[g_.integers(0, len(X))] + g_.uniform(-1, 1, 2) * (90, 70); it.append((np.array([p + (0, 60 * v), p + (-6, 60 * v + 30)]), k * np.sin(np.pi * v) * .9, 5, 0))
    grow(im, q, u)
    if k > .01: strokes(im, it, (150, 214, 255), .4)
    e = P(*TOWN["Christchurch"]); label(im, e, e[0] + 190, e[1] + 150, "Christchurch", "", fade(t, cue("wind1", "christchurch") - .3), NZ, 84); x, y = P(169.0, -41.2); text(im, x - 60, y - 60, "wet wind off the sea", "b", 40, COOL, fade(t, w0 + .6, cue("wind1", "call") - .4), "r"); x, y = P(168.9, -43.35); text(im, x - 30, y, "rain on the mountains", "b", 40, (190, 226, 255), fade(t, r0 + .2, cue("wind1", "call") - .4), "r"); text(im, e[0] + 90, e[1] - 60, "warm and dry", "b", 40, (255, 176, 110), fade(t, cue("wind1", "warm") - .3, cue("wind1", "call") - .4))
    n = cue("wind1", "call") - .2; words(im, t, n, 1e9, "", "The nor’wester", y=120, size=130); photo(im, t, n + .9, 1e9, "archred", 90, 420, 760, 520, None, 1, True, 48); g = cue("wind1", "42|forty-two") - .4; rise(im, t, g, 1e9, 1870, 430, "42.4 °C", "d", 170, (255, 176, 110)); text(im, 1876, 640, "Rangiora, 7 February 1973", "s", 40, IVORY, fade(t, g + .2)); credit(im, "New Zealand the right way up. Arrow is a sketch. Ground: NASA"); return im
@lru_cache(1)
def flipped(n0): return turned_(n0 - 1e-3)
def turned(t):
    n0 = cue("wind2", "northwest") + .4; im = turned_(t); k = float(ease((t - n0) / .6)); return im if t < n0 or k >= 1 else cv2.addWeighted(flipped(n0), 1 - k, im, k, 0)
def turned_(t):
    """the map turns over, arrow and all, and settles on Italy; then the two winds side by side"""
    a, h, z = b0("wind2") - .2, cue("wind2", "call") - .5, b0("ice1") - .5; e0, e1 = a + .15, cue("wind2", "northwest") + .3; n0 = e1 + .1; ph = cue("wind2", "and", 1) - .1
    if t < n0:
        im, P, c = upright(171.2, -42.9, 1250, .06, -.02, lambda im, c: shape_(im, c, "nz", 1, 0, 3.0), lift=1.25); q = np.array([P(*p) for p in NW]); grow(im, q, 1); th = np.pi * float(ease((t - e0) / (e1 - e0))); X = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]); asp = 16 / 9; f = 3.2; D_ = []
        for x, y in X: y_, z_ = y * np.cos(th), y * np.sin(th); s = f / (f + z_ + .55 * np.sin(th)); D_.append(((x * asp * s / asp + 1) * W / 2, (y_ * s + 1) * H / 2))
        S_ = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        if abs(np.cos(th)) < .02: im = np.zeros_like(im)
        else: im = cv2.warpPerspective(im, cv2.getPerspectiveTransform(S_, np.float32(D_)), (W, H), flags=cv2.INTER_LINEAR, borderValue=(5, 9, 24))
        im = (im * (1 - .35 * np.sin(th))).astype(np.uint8); words(im, t, a, e1 - .1, "", "Flip that over", y=120, size=130); return im
    if t < h:
        u = float(ease((t - n0 - .5) / 1.5)); d = float(np.interp(t, [n0 + .5, h], [1250, 1130])); c = Cam(171.2 - SH, 42.9, d, 0, 0, 34, shift=(.06, .02)); K = {**SEASIDE, "lift": 1.25}
        G.ground(c, "it", **{**K, "pk": .85, "lights": .35, "bg": .55}); im = end(.4)
        if u < 1: G.ground(c, "nz", **{**K, "pk": .8, "lights": .4, "bg": .55}); im = cv2.addWeighted(im, u, end(.4), 1 - u, 0)
        shape_(im, c, "nz", 1 - .25 * u, .10 * u, 3.0 + u); shape_(im, c, "it", u, 0, 3.5); q = np.array([at(c, *p, "nz") for p in NW]); grow(im, q, 1); k = fade(t, cue("wind2", "christchurch") - .3); x, y = at(c, *TOWN["Christchurch"], "nz"); label(im, (x, y), x + 200, y + 190, "Christchurch", "", k, NZ, 80); x, y = at(c, *TOWN["Ancona"], "it"); label(im, (x, y), x + 200, y - 110, "Ancona", "17 miles away", fade(t, cue("wind2", "17|seventeen") - .5), IT, 80)
        text(im, 110, 130, "A north-west wind", "d", 90, NZ, fade(t, n0 + .4)); text(im, 110, 250, "becomes a south-west wind", "d", 90, IT, fade(t, cue("wind2", "becomes") - .1)); photo(im, t, ph, 1e9, "ancona", 90, 480, 760, 560, None, 1, True, 54); credit(im, SRC); return im
    def after(im, c, w):
        grow(im, [at(c, *p, w) for p in (GB if w == "it" else NW)], float(ease((t - h - (.2 if w == "it" else 1.2)) / 1.8)) if w == "it" else 1.0); n = "Ancona" if w == "it" else "Christchurch"; X = 1220 if w == "it" else 2490; x, y = at(c, *TOWN[n], w); text(im, X, y - 260, n, "d", 72, CCT[w], 1, "r"); line(im, [(x, y), (X - 130, y - 160)], 1, IVORY, 2.6, 9); x = 400 if w == "it" else 1420; k = fade(t, cue("wind2", "garbino") - .4 if w == "it" else cue("wind2", "same") - .4); text(im, x, 1080, "The garbino" if w == "it" else "The nor’wester", "d", 76, IVORY, k); text(im, x + 4, 1180, "over the Apennines" if w == "it" else "over the Southern Alps", "s", 38, SAND, k)
    im = halves(lambda w, x: Cam(11.7, 42.7, 1250 - 4 * (t - h), 0, 0, 34, shift=(x + .06, .06)), after=after, lights=.35, lift=1.25); names(im, t, -9); credit(im, "Orange is warm, dry air. Arrows are a sketch"); return im

# ── the ice ──
def alps(t):
    a, k_, e, m, z = b0("ice1") - .5, cue("ice1", "captain") - .4, cue("ice1", "italy's") - .4, cue("ice1", "mont") - .5, b0("ice2") - .3
    if t < e:
        c = path([(a, 11.3, 43.2, 2100, .10, 0), (k_, 11.3, 43.6, 1900, .10, 0), (e, 11.0, 43.9, 1650, .10, 0)])(t); G.ground(c, **{**SEASIDE, "pk": .85, "lights": .3, "lift": 1.3}); im = end(.36); shape_(im, c, "it", .8, .06, 4); shape_(im, c, "nz", 1, .16, 4); k = fade(t, a + .5); label(im, at(c, 9.8, 46.3, "it"), 900, 250, "The Alps", "Italy", k, IT, 92, "r"); label(im, at(c, 169.6, -43.95, "nz"), 900, 640, "The Southern Alps", "New Zealand", fade(t, cue("ice1", "alps") - .1), NZ, 92, "r"); text(im, 900, 780, "Kā Tiritiri o te Moana", "d", 70, IVORY, fade(t, cue("ice1", "maori") - .1), "r"); credit(im, SRC); return im
    if t < m: return full(t, e, "dolomites", "The Dolomites", "The Alps, in Italy")
    c = path([(m, 7.3, 45.8, 700, .22, 0), (z, 7.0, 45.83, 480, .22, 0)])(t); G.ground(c, "it", **{**SEASIDE, "pk": .95, "lights": .15, "lift": 1.3}); im = end(.3); r = next(rings("it")); s = r[(r[:, 0] < 8.2) & (r[:, 1] > 44.6) & (r[:, 1] < 46.4)]; o = np.argsort(s[:, 1]); s = s[o]; s = s[np.r_[True, np.diff(s[:, 1]) > .015]]; g = fade(t, cue("ice1", "france") - .6); w = fade(t, cue("ice1", "never") - .3)
    if len(s) > 4: P = path_([at(c, *p, "it") for p in s], 260); n = np.gradient(P, axis=0); n = np.c_[-n[:, 1], n[:, 0]] / np.maximum(np.hypot(*n.T), 1e-6)[:, None]; x0, y0 = at(c, 6.865, 45.833, "it"); b = np.exp(-np.hypot(*(P - (x0, y0)).T) ** 2 / (2 * 130 ** 2)); P = P + n * (b * w * 34 * np.sin(t * 2.4))[:, None]; strokes(im, [(P[i:i + 5], g, 6, 0) for i in range(0, 255, 8)], (255, 236, 200))
    x, y = at(c, 6.865, 45.833, "it"); label(im, (x, y), 820, 330, "Mont Blanc", "about 4,800 metres", fade(t, m + .3), IVORY, 100, "r"); x, y = at(c, 5.95, 45.35, "it"); text(im, x, y, "France", "d", 90, (190, 210, 240), g, "m"); x, y = at(c, 7.95, 45.5, "it"); text(im, x, y, "Italy", "d", 90, IT, g, "m"); text(im, 802, 470, "Dashed line: the border, more or less", "s", 36, SAND, w, "r"); credit(im, "Ground: NASA. The wobble is ours"); return im
def tears(t):
    a, m, y0 = b0("ice2") - .3, cue("ice2", "austria") - .4, cue("ice2", "mirror") - .6
    if t < m: im = full(t, a, "glacier", "", "", .94, 18.); k = fade(t, a + .4, cue("ice2", "it's") - .3); text(im, 110, 1180, "Snow in, ice out", "d", 96, IVORY, k); text(im, 114, 1300, "New Zealand’s West Coast", "s", 36, SAND, k); n = cue("ice2", "it's") - .1; text(im, 110, 1130, "Kā Roimata o Hine Hukatere", "d", 104, IVORY, fade(t, n)); text(im, 114, 1270, "The tears of Hine Hukatere", "s", 46, NZ, fade(t, cue("ice2", "tears") - .3)); text(im, 2450, 110, "Also named Franz Josef glacier", "s", 40, IVORY, fade(t, cue("ice2", "named") - .2), "r"); return im
    v, w = cue("ice2", "venice") - .5, cue("ice2", "tuscany") - .9; c = path([(m, 12.6, 45.0, 1500, .0, .0), (v + 1.0, 12.0, 45.0, 1250, .0, .0), (y0 + 1.2, 11.2, 43.2, 1200, .0, .16), (b0("fire1"), 11.2, 43.2, 1080, .0, .16)])(t); G.ground(c, **{**SEASIDE, "pk": .85, "lights": .5}); g = fade(t, v, y0 + .6); im = end(.36); u = fade(t, y0); shape_(im, c, "it", .7, 0, 3.5); shape_(im, c, "nz", u, .22, 4.5); label(im, at(c, 12.335, 45.438, "it"), 1800, 420, "Venice", "ruled by Franz Josef until 1866", g, IT, 96)
    p, q = at(c, *TOWN["Franz Josef"], "nz"), at(c, *TOWN["Volterra"], "it"); photo(im, t, y0 + .5, 1e9, "glacier", 90, 520, 820, 620, p, 1, True, 58); photo(im, t, w, 1e9, "volterra", 1650, 520, 820, 620, q, -1, True, 58); shade(im, .7 * u, 0, 420); words(im, t, y0 + .3, 1e9, "", "A glacier in Tuscany", y=90, size=130); credit(im, SRC); return im

# ── fire ──
@lru_cache(1)
def plates():
    o = []
    for f in json.load(open(f"{C}/plates.json"))["features"]:
        g = f["geometry"]; o += [np.array(x, float) for x in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"])]
    return o
def fire1(t):
    a, h, n, z = b0("fire1") - .5, cue("fire1", "milford") - .3, cue("fire1", "both", 2) - .4, b0("fire2") - .3; nap = cue("fire1", "italy's") - .4
    if t < h:
        c = path([(a, 24, 26, 13400, .46, 0), (a + 2.4, 40, 20, 14200, .46, 0), (h - .6, 156, -22, 13800, .46, 0), (h + 1, 162, -24, 13400, .46, 0)])(t); G.ground(c, coast=.35, lights=.9, regk=0.0); k = fade(t, a + .4, 1e9, 1.2); q = (*(lin((255, 160, 60)) * 1.15), .9 * k)
        P0, P1 = [], []
        for r in plates(): X = xyz(r[:, 0], r[:, 1], 14.); P0.append(X[:-1]); P1.append(X[1:])
        P0, P1 = np.concatenate(P0), np.concatenate(P1); n_ = len(P0); q = np.tile(np.array(q), (n_, 1)); G.strips(c, P0, P1, q, q, np.full(n_, .0038), np.full(n_, .0038)); im = end(.7); shape_(im, c, "it", 1, .45, 3); shape_(im, c, "nz", 1, .45, 3, real=True)
        for s, lo, la, col in (("Italy", 12.5, 42.5, IT), ("New Zealand", 172, -42, NZ)): x, y = at(c, lo, la, "it"); vis = float(xyz(lo, la) @ (np.asarray(c.eye) / np.linalg.norm(c.eye))); text(im, x - 60, y - 50, s, "d", 76, col, float(ease((vis - .45) / .2)) * k, "r")
        words(im, t, a + .5, 1e9, "", "Where the\nplates meet", "The orange lines are the edges of\nthe great plates of the crust.", y=460, size=130); credit(im, "Plate edges: Bird, 2003, by Hugo Ahlenius and Peter Bird. City lights: NASA"); return im
    if t < n: c = path([(h, 9.6, 44.4, 1200, 0, 0), (n, 9.2, 44.5, 900, 0, 0)])(t); G.ground(c, **{**SEASIDE, "pk": .85, "lights": .35}); im = end(.36); shape_(im, c, "it", .7, 0, 3.5); shape_(im, c, "nz", 1, .20, 4.5); label(im, at(c, 167.92, -44.65, "nz"), 820, 380, "Milford Sound", "New Zealand", fade(t, h + .1), NZ, 92, "r"); label(im, at(c, 8.47, 44.675, "it"), 1700, 860, "Acqui Terme", "hot springs, and Roman baths", fade(t, cue("fire1", "within") + .3), IT, 92); credit(im, SRC); return im
    if t < nap: im = full(t, n, "taupo", "", "", .94, 9.); k = fade(t, cue("fire1", "lake") - .3); text(im, 110, 1180, "Lake Taupō", "d", 96, IVORY, k); text(im, 114, 1300, "The lake fills the hole", "s", 36, SAND, fade(t, cue("fire1", "fills") - .2)); text(im, 110, 110, "A giant asleep under a pretty view", "d", 84, IVORY, fade(t, n + .5)); return im
    c = path([(nap, 14.1, 40.95, 620, .0, 0), (z + .4, 14.1, 40.9, 460, .0, 0)])(t); G.ground(c, "it", **{**SEASIDE, "pk": .7, "lights": 1.0, "coast": .8, "cc": GOLDC}); im = end(.5); x, y = at(c, 14.14, 40.827, "it"); r = 6.5 / 111.2 * abs(at(c, 14.14, 41.827, "it")[1] - y); v = np.linspace(0, 2 * np.pi, 121); strokes(im, [(np.c_[x + r * np.cos(v[i:i + 4]), y + r * np.sin(v[i:i + 4])], fade(t, nap + .3), 6, 0) for i in range(0, 120, 6)], (255, 150, 90)); label(im, (x - r * .7, y + r * .7), 900, 1010, "Campi Flegrei", "a wide, low crater, with a town in it", fade(t, nap + .3), (255, 176, 110), 88, "r"); label(im, at(c, *TOWN["Naples"], "it"), 1650, 480, "Naples", "", fade(t, nap + .3), IT, 92); credit(im, "Ground and city lights: NASA. The ring is a sketch"); return im
def branch(t):
    """from Stromboli to Wellington, as a light crossing the globe; then the wind"""
    a, m, w, z = b0("fire2") - .3, cue("fire2", "1890s|in", 0) - .1, cue("fire2", "it", 1) - .1, b0("table1") - .5; m = max(m, a + 4.4)
    if t < m: return full(t, a, "stromboli", "Stromboli", "A small island with a volcano on it", .94, 8.)
    if t < w:
        i0 = cue("fire2", "moving") - .7; u = float(ease((t - i0) / 4.2)); c = path([(m, 48, 14, 14600, .10, .02), (i0, 60, 10, 14600, .10, .02), (i0 + 4.2, 112, -10, 14600, .06, .04), (w, 122, -14, 13600, .06, .04)])(t); G.ground(c, coast=0, lights=1.25, regk=0.0); p, q = xyz(*TOWN["Stromboli"]), xyz(*TOWN["Wellington"]); om = np.arccos(p @ q); s = np.linspace(0, max(u, .004), 200)[:, None]; A_ = (np.sin((1 - s) * om) * p + np.sin(s * om) * q) / np.sin(om) * (1 + .10 * np.sin(np.pi * s)); col = lin((255, 196, 110)); q_ = np.c_[np.tile(col * 1.7, (200, 1)), np.linspace(.35, 1, 200)]; G.strips(c, A_[:-1], A_[1:], q_[:-1], q_[1:], np.full(199, .006), np.full(199, .006)); G.points(c, np.array([p, A_[-1]]) * 1.001, np.array([[*(lin(IT) * 2.4), 1], [*(lin(NZ if u > .99 else (255, 226, 170)) * 2.4), 1]]), .024); im = end(.7)
        ey = np.asarray(c.eye) / np.linalg.norm(c.eye); x, y = at(c, *TOWN["Stromboli"], "it"); text(im, x - 34, y - 60, "Stromboli", "d", 70, IT, float(ease((p @ ey - .44) / .1)) * fade(t, m + .2), "r"); k = fade(t, cue("fire2", "settled") - .1); x, y = at(c, *TOWN["Wellington"], "it"); label(im, (x, y), x - 170, y + 60, "Island Bay", "Wellington’s Little Italy", k, NZ, 80, "r"); words(im, t, m + .1, 1e9, "", "A branch in\nNew Zealand", y=960, size=130); credit(im, "City lights: NASA. The line joins the places; it isn’t the ship’s route"); return im
    d = float(np.interp(t, [w, z], [900, 700])); im, P, c = upright(174.6, -41.25, d, .34, 0, lambda im, c: shape_(im, c, "nz", 1, 0, 3.0), lights=.9); k = fade(t, cue("fire2", "wind") - .9)
    for i, dy in enumerate((-.75, -.35, 0, .35, .75)): Pn = path_([P(172.6 + .2 * i, -40.7 + dy * .9 - .1), P(174.1, -41.1 + dy * .55), P(174.75, -41.35 + dy * .5), P(176.6, -42.1 + dy * .9)]); flow(im, Pn, t, k, IVORY, 3, .55, .26, 14, 54, off=i * .21)
    label(im, P(174.77, -41.34), 2010, 330, "Island Bay", "Wellington", fade(t, w + .3), NZ, 92); g = cue("fire2", "gusts") - .3; boldnum(im, t, g, 110, 380, "60 km/h", "Gusts pass this nearly every other day", IVORY, 200); words(im, t, w + .1, g - .1, "", "A little like\nhome", y=420, size=140); credit(im, "Wind: Te Ara. Ground: NASA. Arrows are a sketch"); return im

# ── the table ──
def sheep(t):
    a = b0("table1") - .5; im = full(t, a, "sheep", "", "", .94, 14.); yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; im[:] = (im * (.45 + .55 * np.clip(yy / .45, 0, 1))).astype(np.uint8); n, i = cue("table1", "sees") - .4, cue("table1", "italy") - .3; text(im, 110, 110, "New Zealand sees", "s", 44, NZ, fade(t, n)); rise(im, t, cue("table1", "roast") - .2, 1e9, 106, 168, "a roast and a jumper", "d", 104); text(im, 2450, 110, "Italy sees", "s", 44, IT, fade(t, i), "r"); rise(im, t, cue("table1", "cheese") - .25, 1e9, 2454, 168, "cheese", "d", 104, IVORY, "r"); p = cue("table1", "comes") - .5; rise(im, t, p, 1e9, 110, 1040, "pecora", "d", 130, IT); text(im, 114, 1200, "a sheep", "s", 40, IVORY, fade(t, p + .2)); rise(im, t, p + .8, 1e9, 640, 1040, "pecorino", "d", 130, IT); text(im, 644, 1200, "sheep’s cheese", "s", 40, IVORY, fade(t, p + 1.0)); credit(im, "A hillside in New Zealand"); return im
def link(c, p, q, u, col, h=.10, n=160, wid=.0058):
    """a light running over the globe from one place to another"""
    p, q = xyz(*p), xyz(*q); om = np.arccos(p @ q); s = np.linspace(0, max(u, .004), n)[:, None]; A_ = (np.sin((1 - s) * om) * p + np.sin(s * om) * q) / np.sin(om) * (1 + h * np.sin(np.pi * s)); C_ = np.c_[np.tile(lin(col) * 1.7, (n, 1)), np.linspace(.35, 1, n)]; G.strips(c, A_[:-1], A_[1:], C_[:-1], C_[1:], np.full(n - 1, wid), np.full(n - 1, wid)); G.points(c, A_[-1:], np.array([[*(lin(col) * 2.2), 1.0]]), .015)
ASIA = [("Tokyo", 139.7, 35.7), ("Seoul", 127.0, 37.6), ("Shanghai", 121.5, 31.2), ("Manila", 121.0, 14.6), ("Bangkok", 100.5, 13.8), ("Jakarta", 106.8, -6.2)]
def wool(t):
    a, m, z = b0("table2") - .3, cue("table2", "so", 1) - .2, b0("table3") - .3; k_ = cue("table2", "new") - .3
    if t < m: im = full(t, a, "flock", "", "", .94, 9.); text(im, 110, 1200, "Canterbury, New Zealand", "d", 84, IVORY, fade(t, a + .3)); return im
    c = path([(m, 118, -10, 14800, -.10, .02), (k_ - .4, 84, 2, 14800, -.10, .02), (k_ + 1.2, 138, 0, 14200, .44, .02), (z + .5, 142, 0, 13900, .44, .02)])(t); G.ground(c, coast=.3, lights=1.1, regk=0.0); w = fade(t, m, k_ + .4); w > .5 and link(c, (170.3, -44.6), (8.05, 45.57), float(ease((t - m - .2) / 3.4)), NZ); q = cue("table2", "mozzarella") - .4; [link(c, (175.3, -37.8), (lo, la), float(ease((t - q - .18 * i) / 2.2)), (255, 236, 200), .14, 90, .0046) for i, (_, lo, la) in enumerate(ASIA) if t > q + .18 * i]; im = end(.7); ey = np.asarray(c.eye) / np.linalg.norm(c.eye); vis = lambda lo, la: float(ease((xyz(lo, la) @ ey - .40) / .1))
    x, y = at(c, 170.3, -44.6, "it"); text(im, x - 40, y + 20, "Otago", "d", 72, NZ, w * vis(170.3, -44.6), "r"); x, y = at(c, 8.05, 45.57, "it"); text(im, x + 40, y - 90, "Biella, Italy", "d", 72, IT, w * vis(8, 45.6) * fade(t, m + 2.2)); x, y = at(c, 175.3, -37.8, "it"); text(im, x + 30, y - 10, "New Zealand", "d", 66, NZ, fade(t, k_ + .8)); [(lambda p: text(im, p[0] - 26, p[1] - 44, n, "s", 34, IVORY, fade(t, q + 1.6 + .18 * i), "r"))(at(c, lo, la, "it")) for i, (n, lo, la) in enumerate(ASIA)]; words(im, t, m + .2, k_ - .1, "", "From hillside\nto suit", y=960, size=130); words(im, t, k_ + .3, 1e9, "", "Mozzarella,\nheading\nnorth", y=440, size=130); credit(im, "City lights: NASA. Lines join places; they aren’t routes"); return im
def milk(t):
    a, m, y = b0("table3") - .3, cue("table3", "new") - .3, cue("table3", "italy", 1) - .3
    if t < m or t > y: im = full(t, a, "milk", "", "", .94, 14.); g = t < m; text(im, 110, 110, "In Italy" if g else "Italy", "s", 44, IT, fade(t, (a + .4) if g else y)); text(im, 106, 168, "A milky coffee after breakfast?" if g else "What is all the milk for?", "d", 104, IVORY, fade(t, (a + .6) if g else y + .5)); return im
    c = path([(m, 156, -33, 7800, .0, .06), (y + .4, 155, -33, 7200, .0, .06)])(t); G.ground(c, coast=.5, lights=1.1, regk=0.0, cc=ICEC); im = end(.6); shape_(im, c, "nz", 1, .4, 3.5, real=True); text(im, 1280, 90, "Who invented the flat white?", "d", 110, IVORY, fade(t, m + .2), "m"); x, y_ = at(c, 176, -39, "it"); rise(im, t, cue("table3", "invented") - .3, 1e9, min(x, 2060), y_ + 170, "“Us.”", "d", 130, NZ, "m"); text(im, min(x, 2060), y_ + 330, "New Zealand", "s", 40, IVORY, fade(t, m + .3), "m"); x, y_ = at(c, 134, -25, "it"); rise(im, t, cue("table3", "australia") + .2, 1e9, x, y_ - 60, "“No, us.”", "d", 130, (255, 206, 120), "m"); text(im, x, y_ + 105, "Australia", "s", 40, IVORY, fade(t, cue("table3", "australia") - .2), "m"); credit(im, "City lights: NASA"); return im
# ── fruit ──
def wine(t):
    a, m, d, z = b0("fruit1") - .5, cue("fruit1", "marlborough") - .3, cue("fruit1", "lies") - .5, b0("fruit2") - .3
    if t < m: return full(t, a, "tuscany", "Tuscany", "Wine country for two thousand years", .94, 8., -1)
    if t < d: im = full(t, m, "marlborough", "Marlborough", "The top of New Zealand’s South Island", .94, 8.); rise(im, t, cue("fruit1", "1973") - .4, 1e9, 110, 110, "1973", "d", 220); text(im, 118, 370, "the first big modern vineyard", "s", 44, IVORY, fade(t, cue("fruit1", "1973"))); return im
    f = fade(t, d + .2, 1e9, .9); im, P, c = upright(171.8, -42.4, float(np.interp(t, [d, z], [1500, 1320])), .22, 0, lambda im, c: shape_(im, c, "nz", 1, 0, 3.0), field=(rainf("nz"), BOX, RL, .9 * max(f, .001)), onland=1.0, lights=.12, pk=.3); label(im, P(173.8, -41.55), 1890, 700, "Marlborough", "dry and bright, behind the mountains", fade(t, d + .3), NZ, 92); x, y = P(169.6, -43.0); text(im, x - 80, y - 90, "the wet side", "b", 40, IVORY, fade(t, cue("fruit1", "shelter") - .2), "r"); key(im, t, d + .3, 1e9, RAINS, "Rain in an average year, mm", x=114, w=620, y=1210, f="{:,}"); g = cue("fruit1", "most") - .6; words(im, t, g, 1e9, "", "Most of the\ncountry’s wine", y=330, size=130); credit(im, "Rain: CHPclim. New Zealand the right way up"); return im
def kiwi(t):
    a, m, y = b0("fruit2") - .3, cue("fruit2", "new", 1) - .5, cue("fruit2", "because") - .3
    if t < m: im = full(t, a, "orchard", "", "", .94, 9.); text(im, 110, 1130, "Chinese gooseberry", "d", 110, IVORY, fade(t, cue("fruit2", "china") - .5, cue("fruit2", "renamed") - .3)); rise(im, t, cue("fruit2", "renamed") - .1, 1e9, 110, 1130, "Kiwifruit", "d", 130, NZ); text(im, 114, 1290, "An orchard in New Zealand", "s", 36, SAND, fade(t, a + .4)); return im
    if t < y: return full(t, m, "latina", "Latina", "South of Rome, on the coast")
    im = full(t, y, "orchard", "", "", .55, 9.); n, i = fade(t, y + .1), fade(t, cue("fruit2", "autumn") - .5); photo(im, t, y + .1, 1e9, "latina", 110, 480, 1100, 720, None, -1, "Spring in Italy", 56); photo(im, t, cue("fruit2", "autumn") - .5, 1e9, "kiwi", 1350, 480, 1100, 720, None, 1, "Autumn in New Zealand", 56); words(im, t, y + .1, 1e9, "", "One fruit, two autumns", y=170, size=140); return im
# ── the game ──
def game(t):
    a, f = b0("game1") - .5, cue("game1", "so") - .4; X = lambda w: (-.30 if w == "it" else .22); cam = lambda w, x: Cam(11.6, 41.4, 2850 - 7 * (t - a), 0, 0, 34, shift=(x + X(w), 0))
    def after(im, c, w): shape_(im, c, w, .75, .18)
    im = halves(cam, after=after, lights=.25, coast=.0, bg=.4, pk=.45); names(im, t, a + .2)
    for y, h, p, q, col, k0, k1 in ((380, "Rugby World Cup, 1987", 6, 70, 0, cue("game1", "rugby") - .3, cue("game1", "won") - .1), (850, "Football World Cup, 2010", 1, 1, 0, cue("game1", "world", 1) - .2, cue("game1", "draw") - .5)):
        text(im, 1280, y, h, "s", 44, IVORY, fade(t, k0), "m"); u = float(ease((t - k1) / 1.6)); k = fade(t, k1); text(im, 1120, y + 60, str(int(round(p * u)) if p > 1 else p), "d", 260, IT, k, "r"); text(im, 1440, y + 60, str(int(round(q * u)) if q > 1 else q), "d", 260, NZ, k); text(im, 1280, y + 170, "to" if p == 6 else "all", "d", 70, IVORY, k, "m")
    k = fade(t, cue("game1", "bottom") - .3); text(im, 74, 1240, "Bottom of the group", "d", 60, IT, k); k = fade(t, cue("game1", "nobody") - .8); text(im, 2486, 1240, "Unbeaten, and out", "d", 60, NZ, k, "r"); credit(im, "World Cup matches, Italy against New Zealand"); return im
# ── what the map cannot line up ──
def lamps(t):
    a, z = b0("time1") - .5, b0("time2") - .3; r, p = cue("time1", "rome") - .3, cue("time1", "people") - 1.2; q = cue("time1", "canoes") - .3
    im = halves(lambda w, x: Cam(11.8, 41.6, 2500 - 9 * (t - a), 0, 0, 34, shift=(x + (.0 if w == "it" else -.02), 0)), lights=1.5, pk=.18, coast=.7, bg=.35, bloom=.75); im[:, :W // 2] = (im[:, :W // 2] * (1 - .62 * fade(t, r) * np.clip((np.linspace(0, 1440, H, dtype=np.float32) - 900) / 130, 0, 1))[:, None, None]).astype(np.uint8); names(im, t, a + .2); text(im, 74, 1010, "Rome, already about", "s", 40, IVORY, fade(t, r, p)); rise(im, t, r + .1, p, 70, 1060, "2,000 years old", "d", 104, IT); text(im, 1364, 1010, "The first canoes arrive", "s", 40, IVORY, fade(t, q, p)); rise(im, t, cue("time1", "dante") - .4, p, 1360, 1060, "the time of Dante", "d", 92, NZ); rise(im, t, p + .1, 1e9, 70, 1060, "59 million people", "d", 104, IT); rise(im, t, p + .8, 1e9, 1360, 1060, "5 million people", "d", 104, NZ); credit(im, "City lights: NASA. People: ISTAT and Stats NZ"); return im
def quiet(t):
    a, m = b0("time2") - .3, cue("time2", "winter") - .8
    if t < m: c = path([(a, 13.2, 41.9, 1300, .0, 0), (m + .4, 13.7, 41.4, 820, .0, 0)])(t); G.ground(c, **{**SEASIDE, "pk": .7, "lights": .35}); im = end(.3); shape_(im, c, "it", .5, 0, 3); shape_(im, c, "nz", .8, .10, 3.5); k = fade(t, cue("time2", "nelson") - .3); label(im, at(c, *TOWN["Nelson"], "nz"), 1760, 420, "Nelson", "New Zealand", k, NZ, 88); label(im, at(c, *TOWN["Cassino"], "it"), 820, 930, "Cassino", "Italy", fade(t, cue("time2", "miles") - .3), IT, 88, "r"); credit(im, SRC); return im
    im = full(t, m, "cassino", "", "", .74, 20.); text(im, 110, 110, "The winter of 1944", "d", 84, IVORY, fade(t, m + .5)); text(im, 110, 1180, "Monte Cassino today", "d", 88, IVORY, fade(t, m + 1.0)); return im
# ── the end ──
def choose(t):
    a, s, q, z = b0("end1") - .5, cue("end1", "and") - .3, cue("end1", "which") - .4, b0("end2") - .3; s = cue("end1", "then") - .5
    if t > q: c = path([(q, 12.4, 42.6, 3600, 0, 0), (z + .5, 12.4, 42.6, 3900, 0, 0)])(t); G.ground(c, month=7, pk=.4, coast=0, lights=.8, regk=.6, wlk=.35, bg=.5); im = end(.5); shape_(im, c, "it", 1, .30, 3.5); shape_(im, c, "nz", 1, .30, 3.5); shade(im, .7, 0, 420); rise(im, t, q + .1, 1e9, 1280, 70, "Which would you choose?", "d", 130, IVORY, "m"); credit(im, SRC); return im
    on = fade(t, s, 1e9, 1.2); im = halves(lambda w, x: Cam(12.4, 42.0, 2150 - 14 * (t - a), 0, 0, 34, shift=(x + .02, 0)), field=lambda w: (*seat(w, 7), SEAT, .95 * max(on, .001)), fsea=1.0, lights=.35); names(im, t, a + .2)
    for i, (w, l) in enumerate((("shape", "The same shape"), ("mountains", "the same mountains"), ("winter", "the same winter"))): rise(im, t, cue("end1", w) - .4, s - .1, 1360, 860 + 104 * i, l, "d", 76, IVORY)
    rise(im, t, cue("end1", "warm") - .3, 1e9, 70, 1090, "A warm bath", "d", 104, IVORY); rise(im, t, cue("end1", "whole") - .4, 1e9, 1360, 1090, "The whole ocean", "d", 104, IVORY); credit(im, "Sea at its warmest: NOAA Coral Reef Watch. Ground: NASA"); return im
@lru_cache(1)
def chile():
    m = cv2.imread(f"{C}/gr/chile.png", 0); q, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); return [np.c_[-93 + x[:, 0, 0] / 24., 14 - x[:, 0, 1] / 24.] for x in q if len(x) > 14]
def outro(t):
    """Chile turns over on to California, then our name"""
    a, z = b0("end2") - .3, DUR; f, s, l = cue("end2", "flip") - .4, cue("end2", "chile") + .3, cue("end2", "california") - .1; u = float(ease((t - f) / (l - f - .5))); v = float(ease((t - s) / (l - s))); th = np.pi * u; c = path([(a, 12, 42, 5200, 0, 0), (a + 1.7, -82, -20, 11500, .18, 0), (f + .5, -90, 4, 15800, .18, 0), (l, -112, 30, 11800, .22, 0), (z, -113, 32, 11000, .22, 0)])(t); G.ground(c, coast=.45, lights=1.1, regk=0.0); im = end(.7); ey = np.asarray(c.eye) / np.linalg.norm(c.eye); k = fade(t, a + .7)
    if k > .01:
        L = np.zeros((H, W), np.uint8); R_ = []
        for r in chile(): b = np.radians(r[:, 1]) * np.cos(th); o = np.radians(r[:, 0] - 47.6 * v); h = (.30 - np.radians(r[:, 1] + 35) * .45) * np.sin(th) + .002; P = (1 + h)[:, None] * np.stack([np.cos(b) * np.cos(o), np.cos(b) * np.sin(o), np.sin(b)], 1); p, _ = c.project(P, 2560, 1440); R_.append(np.round(np.asarray(p) * Q * 16).astype(np.int32))
        cv2.fillPoly(L, R_, 95, cv2.LINE_AA, 4); cv2.polylines(L, R_, True, 255, max(1, int(4 * Q)), cv2.LINE_AA, 4); g = np.maximum(L.astype(np.float32) / 255, cv2.GaussianBlur(L, (0, 0), 12 * Q).astype(np.float32) / 255 * .8)[..., None] * k; im = (im * (1 - g) + np.array((255, 120, 104)) * g).astype(np.uint8); q = np.mean(np.concatenate(R_), 0) / 16 / Q; text(im, q[0] - 150, q[1] - 40, "Chile", "d", 84, (255, 160, 146), k, "r"); x, y = at(c, -120, 37, "it"); text(im, x + 150, y - 60, "California", "d", 84, IT, fade(t, l - .2))
    credit(im, "Ground and city lights: NASA"); i = ident.start(TM); return ident.over(im, t - i, DUR - t, text, rise, fade, ease) if t > i else im

CUT = [(0, flip, 0), (b0("hook2") - .3, landed, .5), (b0("hook3") - .25, summers, .5), (b0("map1") - .5, boot1, .6), (b0("map2") - .3, boot2, .6), (b0("map3") - .3, missing, .6), (b0("sea1") - .5, winters, .6), (b0("sea2") - .25, sea, .5), (b0("sea3") - .3, cutaway, .6), (cue("sea3", "as") - .3, drink, .6), (b0("rain1") - .5, westerlies, .6), (b0("rain2") - .3, wet, .6), (b0("rain3") - .3, genoa, .6), (b0("wind1") - .5, norwest, .6), (b0("wind2") - .2, turned, .3), (b0("ice1") - .5, alps, .6), (b0("ice2") - .3, tears, .6), (b0("fire1") - .5, fire1, .6), (b0("fire2") - .3, branch, .6), (b0("table1") - .5, sheep, .6), (b0("table2") - .3, wool, .6), (b0("table3") - .3, milk, .6), (b0("fruit1") - .5, wine, .6), (b0("fruit2") - .3, kiwi, .6), (b0("game1") - .5, game, .6), (b0("time1") - .5, lamps, .7), (b0("time2") - .3, quiet, .7), (b0("end1") - .5, choose, .7), (b0("end2") - .3, outro, .6)]
INNER = [cue("hook3", "find") - .5, cue("map1", "but") + .1, cue("map3", "new") - .2, cue("rain2", "lands") - .3, cue("rain2", "grosseto|grossetto", 1) - .2, cue("rain2", "560mm|rain") - 1.6, cue("rain2", "it's") - .3, cue("rain3", "loads") - .6, cue("wind2", "call") - .5, cue("ice1", "italy's") - .4, cue("ice1", "mont") - .5, cue("ice2", "austria") - .4, cue("fire1", "milford") - .3, cue("fire1", "both", 2) - .4, cue("fire1", "italy's") - .4, max(cue("fire2", "1890s|in", 0) - .1, b0("fire2") + 4.1), cue("fire2", "it", 1) - .1, cue("table2", "so", 1) - .2, cue("table3", "new") - .3, cue("table3", "italy", 1) - .3, cue("fruit1", "marlborough") - .3, cue("fruit1", "lies") - .5, cue("fruit2", "new", 1) - .5, cue("fruit2", "because") - .3, cue("time2", "winter") - .8, cue("end1", "which") - .4]      # changes of picture inside a scene: a quick dissolve, never a hard cut
def soft(fn, t, d=.25):
    x = next((x for x in INNER if abs(t - x) < d), None)
    if x is None: return fn(t)
    a = fn(min(t, x - 1 / FPS)).copy(); b = fn(max(t, x + 1e-4)); return cv2.addWeighted(b, float(ease((t - x + d) / (2 * d))), a, 1 - float(ease((t - x + d) / (2 * d))), 0)
def frame(f):
    t = f / FPS; i = max(k for k, c in enumerate(CUT) if t >= c[0] - c[2] / 2); a, fn, d = CUT[i]; im = soft(fn, t)
    if d and t < a + d / 2: u = float(ease((t - a + d / 2) / d)); im = cv2.addWeighted(im, u, CUT[i - 1][1](t), 1 - u, 0)
    return im
def part(i, n, o):
    import subprocess, imageio_ffmpeg
    N = int(round(DUR * FPS)); st = int(os.environ.get("UTJ_STEP", 1)); a, z = i * N // n, (i + 1) * N // n; os.makedirs(o, exist_ok=True); fn = f"{o}/part_{i:03d}.mp4"; a, z = -(-a // st) * st, z
    if os.path.exists(fn): return print(i, "already drawn")
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS / st), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17" if st == 1 else "23", "-threads", "2", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-g", "60" if st == 1 else "900", "-f", "mp4", fn + ".tmp"], stdin=subprocess.PIPE); s = time.time()
    for f in range(a, z, st): p.stdin.write(frame(f).tobytes())
    p.stdin.close(); assert p.wait() == 0; os.replace(fn + ".tmp", fn); print(i, n, (z - a) // st, "frames", round(time.time() - s), "s", flush=True)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--part": part(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    if k == "--stills":
        o = sys.argv[2]; os.makedirs(o, exist_ok=True)
        for t in map(float, sys.argv[3:]):
            s = time.time()
            try: cv2.imwrite(f"{o}/s{t:06.1f}.jpg", frame(int(round(t * FPS)))[..., ::-1], [1, 92]); print(t, round(time.time() - s, 2), flush=True)
            except Exception: import traceback; print("FAILED", t, traceback.format_exc()[-600:], flush=True)
    if k == "--time":
        for i, (c, z) in enumerate(zip(CUT, [c[0] for c in CUT[1:]] + [DUR])):
            for u in (.25, .8): f = int((c[0] + (z - c[0]) * u) * FPS); frame(f); s = time.time(); [frame(f + j) for j in (1, 2, 3)]; print(f"{c[1].__name__:10} {f / FPS:6.1f} {(time.time() - s) / 3:.2f}", flush=True)
