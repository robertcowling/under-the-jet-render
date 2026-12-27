"""Flat weather maps, north up, drawn straight from model grids on the graphics card. No globe, nothing raised.

Flat(w, h)          the context (it is a GL, so image, end and text work as before)
View(lon, lat, km, tilt=0, turn=0)   where we look: centre, height of the picture in km at the centre, and an optional gentle lean of the flat sheet
f.map(v, ...)       ground, then up to three shaded fields, then lines of equal value. Everything smooth at any size
f.lines / f.dots    glowing vectors in longitude and latitude
f.tile(x, y, w, h)  draw the next map in part of the picture (1440-high units); f.tile() for all of it
Projection: Lambert conformal, 40N and 60N, 5E up the middle."""
import numpy as np, moderngl as M, cv2
from .gl import GL, VS
R = 6371.0; D = np.pi / 180; P1, P2, P0, L0 = 40 * D, 60 * D, 52 * D, 5.0
_n = np.log(np.cos(P1) / np.cos(P2)) / np.log(np.tan(np.pi / 4 + P2 / 2) / np.tan(np.pi / 4 + P1 / 2)); _F = np.cos(P1) * np.tan(np.pi / 4 + P1 / 2) ** _n / _n; _r0 = R * _F / np.tan(np.pi / 4 + P0 / 2) ** _n
def plane(lo, la):
    """longitude, latitude -> km on the sheet"""
    lo, la = np.asarray(lo, float), np.clip(np.asarray(la, float), -60, 89.5); r = R * _F / np.tan(np.pi / 4 + la * D / 2) ** _n; th = _n * (lo - L0) * D; return np.stack([r * np.sin(th), _r0 - r * np.cos(th)], -1)
class View:
    def __init__(s, lon, lat, km, tilt=0.0, turn=0.0, shift=(0, 0), fov=26):
        c = plane(lon, lat); t = np.tan(fov * D / 2); d = km / 2 / t; a, b = tilt * D, turn * D; s.km = km; s.tilt = tilt
        rt = np.array([np.cos(b), np.sin(b), 0]); fw = np.array([-np.sin(b), np.cos(b), 0]); up = np.array([0, 0, 1.0]); f = fw * np.sin(a) - up * np.cos(a); u = fw * np.cos(a) + up * np.sin(a); e = np.array([c[0], c[1], 0]) - f * d
        # sheet (x, y, 1) -> clip (X, Y, W), Y in half heights, X in half heights too
        K = np.array([rt / t, u / t, f]); s.m = np.stack([K[:, 0], K[:, 1], -K @ e], 1); s.m[0] += shift[0] * s.m[2]; s.m[1] += shift[1] * s.m[2]; s.i = np.linalg.inv(s.m)
    def px(s, lo, la, h=1440, w=2560):
        """longitude, latitude -> pixels"""
        p = plane(lo, la); q = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ s.m.T; return np.stack([w / 2 + q[..., 0] / q[..., 2] * h / 2, h / 2 - q[..., 1] / q[..., 2] * h / 2], -1)
def path(keys, k=None):
    """a camera eased through (time, lon, lat, km, tilt, turn, shiftx, shifty)"""
    from scipy.interpolate import PchipInterpolator
    K = np.array(keys, float); T = K[:, 0]; V = K[:, 1:].copy(); V[:, 2] = np.log(V[:, 2]); f = PchipInterpolator(T, V, axis=0)
    def at(t): v = f(np.clip(t, T[0], T[-1])); return View(v[0], v[1], float(np.exp(v[2])), v[3], v[4], (v[5], v[6]))
    return at
LL = f"const float n={_n:.9f},F={R * _F:.6f},r0={_r0:.6f},L0={L0:.3f},PI=3.14159265;" + "\nvec2 ll(vec2 p){float y=r0-p.y; float r=sqrt(p.x*p.x+y*y); return vec2(L0+atan(p.x,y)/n*180./PI,(2.*atan(pow(F/r,1./n))-PI*.5)*180./PI);}"
MAP = "#version 330\nin vec2 q; out vec4 o; uniform float asp; uniform mat3 inv; uniform sampler2D gnd,mask; uniform vec4 gb; uniform sampler2D f0,f1,f2,l0,l1,l2,iso,iso2; uniform vec4 b0,b1,b2,bi,bi2; uniform vec2 r0_,r1_,r2_; uniform vec3 a_,on_; uniform vec4 is_,is2_; uniform vec3 ic,ic2,ihi; uniform float land,edge,lit,dimk,ihv; uniform vec3 seac,landc;\n" + LL + """
vec4 cub(sampler2D t, vec2 u){ vec2 s=vec2(textureSize(t,0)); vec2 x=u*s-.5; vec2 f=fract(x); x-=f; vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f); vec2 w12=w1+w2,o12=w2/w12; vec2 a=(x-.5)/s,b=(x+.5+o12)/s,c=(x+2.5)/s;
 return textureLod(t,vec2(a.x,a.y),0.)*w0.x*w0.y+textureLod(t,vec2(b.x,a.y),0.)*w12.x*w0.y+textureLod(t,vec2(c.x,a.y),0.)*w3.x*w0.y+textureLod(t,vec2(a.x,b.y),0.)*w0.x*w12.y+textureLod(t,vec2(b.x,b.y),0.)*w12.x*w12.y+textureLod(t,vec2(c.x,b.y),0.)*w3.x*w12.y+textureLod(t,vec2(a.x,c.y),0.)*w0.x*w3.y+textureLod(t,vec2(b.x,c.y),0.)*w12.x*w3.y+textureLod(t,vec2(c.x,c.y),0.)*w3.x*w3.y;}
vec2 uv(vec4 b, vec2 l, ivec2 s){ vec2 u=vec2((l.x-b.x)/(b.z-b.x),(b.w-l.y)/(b.w-b.y)); return (u*vec2(s-1)+.5)/vec2(s);}
float ins(vec2 u){ vec2 a=min(u,1.-u); return smoothstep(.0,.03,a.x)*smoothstep(.0,.04,a.y);}
void shade(inout vec3 C, sampler2D f, sampler2D l, vec4 b, vec2 r, float al, vec2 p){ if(al<=0.) return; vec2 u=uv(b,p,textureSize(f,0)); float v=cub(f,u).r; vec4 c=texture(l,vec2((clamp((v-r.x)/(r.y-r.x),0.,1.)*255.+.5)/256.,.5)); float k=c.a*al*ins(u); C=mix(C,pow(c.rgb,vec3(2.2))*1.15,k);}
float ln(float v, float st, float wd){ float g=v/st; vec2 d=vec2(dFdx(g),dFdy(g)); float w=max(length(d),1e-6); float e=abs(fract(g+.5)-.5)/w; return smoothstep(wd+.75,wd-.55,e)*smoothstep(.55,.18,w);}
void main(){ vec3 s=inv*vec3(q.x*asp,q.y,1.); vec2 p=s.xy/s.z; vec2 l=ll(p); vec2 g=vec2((l.x-gb.x)/(gb.z-gb.x),(gb.w-l.y)/(gb.w-gb.y));
 vec3 G=pow(texture(gnd,g).rgb,vec3(2.2)); float m=texture(mask,g).r; float lu=dot(G,vec3(.3,.6,.1)); vec3 Ld=mix(landc*(.55+lu*3.2),G*1.25,land); vec3 C=mix(Ld,seac,smoothstep(.35,.65,m)); float cs=smoothstep(.5,.0,m)*0.; C+=cs;
 float dry=1.-smoothstep(.35,.65,m); shade(C,f0,l0,b0,r0_,a_.x*mix(1.,dry,on_.x),l); shade(C,f1,l1,b1,r1_,a_.y*mix(1.,dry,on_.y),l); shade(C,f2,l2,b2,r2_,a_.z*mix(1.,dry,on_.z),l); C*=dimk;
 if(is_.y>0.){ vec2 u=uv(bi,l,textureSize(iso,0)); float v=cub(iso,u).r; float k=ln(v,is_.x,is_.z)*is_.y*ins(u); C=mix(C,mix(ic,ihi,smoothstep(ihv-.5,ihv+.5,v)),k); }
 if(is2_.y>0.){ vec2 u=uv(bi2,l,textureSize(iso2,0)); float v=cub(iso2,u).r-is2_.w; vec2 d=vec2(dFdx(v),dFdy(v)); float e=abs(v)/max(length(d),1e-6); C=mix(C,ic2,smoothstep(is2_.z+.75,is2_.z-.55,e)*is2_.y*ins(u)); }
 o=vec4(C*lit,1.); }"""
LV = """#version 330
in vec2 a,b; in vec4 ca,cb; in vec2 k; in vec2 wd; uniform mat3 m; uniform float asp; out vec4 c; out float v; void main(){ vec3 A=m*vec3(a,1.),B=m*vec3(b,1.); vec2 p=A.xy/A.z,r=B.xy/B.z; vec2 t=r-p; float L=length(t); t=L>1e-7?t/L:vec2(1,0); float w=mix(wd.x,wd.y,k.x); vec2 X=mix(p,r,k.x)+vec2(-t.y,t.x)*k.y*w+t*(k.x*2.-1.)*w*.18; c=mix(ca,cb,k.x); if(A.z<=0.||B.z<=0.) c.a=0.; v=k.y; gl_Position=vec4(X.x/asp,X.y,0,1);}"""
LS = "#version 330\nin vec4 c; in float v; out vec4 o; void main(){ float d=abs(v)/max(fwidth(v),1e-6), R=1./max(fwidth(v),1e-6); float e=clamp(R-d+.0,0.,1.); o=vec4(c.rgb,c.a*e);}"
LG = "#version 330\nin vec4 c; in float v; out vec4 o; void main(){float e=exp(-v*v*4.5)-.011; o=vec4(c.rgb*c.a*max(e,0.),0.);}"
DV = """#version 330
in vec2 k; in vec2 a; in vec4 col; in float r; uniform mat3 m; uniform float asp; out vec4 c; out vec2 v; void main(){ vec3 A=m*vec3(a,1.); vec2 X=A.xy/A.z+k*r; c=col; v=k; gl_Position=vec4(X.x/asp,X.y,0,1);}"""
DF = "#version 330\nin vec4 c; in vec2 v; out vec4 o; void main(){ float r=length(v),w=fwidth(r); o=vec4(c.rgb,c.a*smoothstep(1.,1.-1.5*w,r));}"
def lut(stops):
    """[(value, (r, g, b, a 0..1)), ...] -> range, 256 colours"""
    x = [s[0] for s in stops]; q = np.linspace(x[0], x[-1], 256); return (x[0], x[-1]), np.stack([np.interp(q, x, [s[1][i] * (255 if i == 3 else 1) for s in stops]) for i in range(4)], 1).round().astype(np.uint8)[None]
def steps(edges, cols, soft=0):
    """hard bands, the way a rain chart looks; edges n, colours n (the last colour runs on)"""
    lo, hi = 0.0, edges[-1] * 1.25; q = np.linspace(lo, hi, 256); k = np.searchsorted(edges, q, "right") - 1; c = np.array([(0, 0, 0, 0)] + [tuple(c[:3]) + ((c[3] if len(c) > 3 else 1) * 255,) for c in cols], float)[k + 1]
    if k.min() < 0: c[k < 0, :3] = cols[0][:3]
    return (lo, hi), c.round().astype(np.uint8)[None]
class Flat(GL):
    def __init__(s, w, h, ss=1.0):
        super().__init__(w, h, ss); c = s.c; s.pm = c.program(vertex_shader=VS, fragment_shader=MAP); s.vm = c.simple_vertex_array(s.pm, s.q, "p"); s.ls, s.lg, s.dp = c.program(vertex_shader=LV, fragment_shader=LS), c.program(vertex_shader=LV, fragment_shader=LG), c.program(vertex_shader=DV, fragment_shader=DF); s.vp = (0, 0, s.W, s.H); s.luts = {}; s.fix = None
        for n in ("f0", "f1", "f2", "iso", "iso2"): s.texture("m_" + n, np.zeros((2, 2), np.float32), mip=False)
        for n in ("l0", "l1", "l2"): s.texture("m_" + n, np.zeros((1, 256, 4), np.uint8), mip=False)
    def world(s): super().world()
    def ground(s, rgb, sea, box): s.gb = box; s.texture("gnd", rgb); s.texture("mask", sea)
    def tile(s, x=None, y=0, w=0, h=0):
        """the frame lands on whole pixels, the map inside it does not: a moving tile glides"""
        q = s.H / 1440; s.vp = (0, 0, s.W, s.H); s.fix = None
        if x is None: return
        X, Y, W_, H_ = x * q, s.H - (y + h) * q, w * q, h * q; a, b, c, d = int(np.floor(X)), int(np.floor(Y)), int(np.ceil(X + W_)), int(np.ceil(Y + H_)); s.vp = (a, b, max(c - a, 1), max(d - b, 1)); f = W_ / H_; g = s.vp[2] / s.vp[3]
        s.fix = np.array([[f * s.vp[2] / W_ / g, 0, f * ((2 * a + s.vp[2] - 2 * X) / W_ - 1)], [0, s.vp[3] / H_, (2 * b + s.vp[3] - 2 * Y) / H_ - 1], [0, 0, 1.0]])
    def _m(s, v): return v.m if s.fix is None else np.linalg.inv(s.fix) @ v.m
    def _i(s, v): return v.i if s.fix is None else v.i @ s.fix
    def clear(s, col=(.004, .010, .030)): s.fb.use(); s.fb.clear(*col, 1); s.c.disable(M.BLEND)
    def map(s, v, fields=(), iso=None, line=None, land=.0, sea=(.012, .042, .115), landc=(.070, .105, .135), dim=1.0, lit=1.0, on=0.0):
        """fields: up to 3 of (array north first, box W S E N, lut, opacity). iso: (array, box, step, opacity, width px, colour, colour above, value). line: (array, box, value, opacity, width px, colour). on: 1 keeps the fields to the land (one number, or one for each field)"""
        c = s.c; s.fb.use(); c.viewport = s.vp; c.disable(M.BLEND); p = s.pm; k = s.H / 1440; tx = []; A = [0, 0, 0]; U = dict(asp=s.vp[2] / s.vp[3], land=land, gb=s.gb, seac=sea, landc=landc, dimk=dim, lit=lit)
        for i, (a, b, (rg, l), al) in enumerate(fields): s.texture(f"m_f{i}", np.asarray(a, np.float32), mip=False); s.texture(f"m_l{i}", l, mip=False); A[i] = al; U[f"b{i}"] = b; U[f"r{i}_"] = rg
        U["a_"] = A; U["on_"] = on if np.ndim(on) else (on, on, on); U["is_"] = (1, 0, 1, 0); U["is2_"] = (1, 0, 1, 0)
        if iso: s.texture("m_iso", np.asarray(iso[0], np.float32), mip=False); U.update(bi=iso[1], is_=(iso[2], iso[3], iso[4] * k * .5, 0), ic=iso[5], ihi=iso[6] if len(iso) > 6 else iso[5], ihv=iso[7] if len(iso) > 7 else 1e6)
        if line: s.texture("m_iso2", np.asarray(line[0], np.float32), mip=False); U.update(bi2=line[1], is2_=(1, line[3], line[4] * k * .5, line[2]), ic2=line[5])
        for i, n in enumerate(("gnd", "mask", "m_f0", "m_f1", "m_f2", "m_l0", "m_l1", "m_l2", "m_iso", "m_iso2")): s.T[n].use(i); q = n.replace("m_", ""); q in p and p[q].__setattr__("value", i)
        s.set(p, **U); "inv" in p and p["inv"].write(s._i(v).T.astype("f4").tobytes()); s.vm.render(M.TRIANGLE_STRIP)
    def _in(s, p, v): s.set(p, asp=s.vp[2] / s.vp[3]); p["m"].write(s._m(v).T.astype("f4").tobytes()); s.fb.use(); s.c.viewport = s.vp; s.c.enable(M.BLEND)
    def lines(s, v, a, b, ca, cb=None, w=2.0, wb=None, glow=False, plane_=False):
        """segments a to b (lon, lat), colours linear rgba, widths in px of a 1440 picture"""
        n = len(a)
        if not n: return
        A, B = (a, b) if plane_ else (plane(a[:, 0], a[:, 1]), plane(b[:, 0], b[:, 1])); u = 2 * s.H / 1440 / s.vp[3] * (2.2 if glow else .5); cb = ca if cb is None else cb; f = lambda x: np.broadcast_to(np.asarray(x, float).reshape(-1, 1), (n, 1)) * u; d = np.concatenate([A, B, np.broadcast_to(ca, (n, 4)), np.broadcast_to(cb, (n, 4)), f(w), f(w if wb is None else wb)], 1).astype("f4")
        p = s.lg if glow else s.ls; X = s.c.buffer(d.tobytes()); k = s.c.buffer(np.array([0, -1, 1, -1, 0, 1, 1, 1], "f4").tobytes()); z = s.c.vertex_array(p, [(k, "2f", "k"), (X, "2f 2f 4f 4f 2f/i", "a", "b", "ca", "cb", "wd")]); s._in(p, v); s.c.blend_func = (M.ONE, M.ONE) if glow else (M.SRC_ALPHA, M.ONE_MINUS_SRC_ALPHA); z.render(M.TRIANGLE_STRIP, instances=n); s.c.disable(M.BLEND); z.release(); X.release(); k.release()
    def coast(s, v, key, a, b, col, w):
        """many fixed lines in one colour: sent to the card once, drawn as often as you like (tiles)"""
        if not hasattr(s, "fixed"):
            s.fixed = {}; s.fv = s.c.program(vertex_shader=LV.replace("in vec4 ca,cb; in vec2 k; in vec2 wd;", "uniform vec4 col; in vec2 k; uniform float wd_;").replace("mix(wd.x,wd.y,k.x)", "wd_").replace("c=mix(ca,cb,k.x)", "c=col"), fragment_shader=LS); s.fk = s.c.buffer(np.array([0, -1, 1, -1, 0, 1, 1, 1], "f4").tobytes())
        if key not in s.fixed: d = np.concatenate([plane(a[:, 0], a[:, 1]), plane(b[:, 0], b[:, 1])], 1).astype("f4"); X = s.c.buffer(d.tobytes()); s.fixed[key] = (s.c.vertex_array(s.fv, [(s.fk, "2f", "k"), (X, "2f 2f/i", "a", "b")]), len(d))
        z, n = s.fixed[key]; s._in(s.fv, v); s.set(s.fv, col=col, wd_=w * s.H / 1440 / s.vp[3]); s.c.blend_func = M.SRC_ALPHA, M.ONE_MINUS_SRC_ALPHA; z.render(M.TRIANGLE_STRIP, instances=n); s.c.disable(M.BLEND)
    def dots(s, v, P, col, r):
        n = len(P)
        if not n: return
        d = np.concatenate([plane(P[:, 0], P[:, 1]), np.broadcast_to(col, (n, 4)), np.broadcast_to(np.asarray(r, float).reshape(-1, 1), (n, 1)) * 2 * s.H / 1440 / s.vp[3]], 1).astype("f4"); X = s.c.buffer(d.tobytes()); k = s.c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()); z = s.c.vertex_array(s.dp, [(k, "2f", "k"), (X, "2f 4f 1f/i", "a", "col", "r")]); s._in(s.dp, v); s.c.blend_func = M.SRC_ALPHA, M.ONE_MINUS_SRC_ALPHA; z.render(M.TRIANGLE_STRIP, instances=n); s.c.disable(M.BLEND); z.release(); X.release(); k.release()
