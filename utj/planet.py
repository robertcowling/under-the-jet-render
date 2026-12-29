"""THE LOOK: one night Earth, the banner's, from space right down to one river, with the weather laid on it as light.

p = Planet(w, h); p.region("uk", areas)          the globe; then the sharp ground, coast and area maps of one part of it
p.draw(cam, field=, iso=, cells=, ...)           ground, one shaded field, areas filled like stained glass, lines of equal pressure
p.points / Air.draw / p.end                      gauges and wind as light, then bloom and film tone (from gl.py)
RAIN, rain(mm), glass(values)                    one scale of colour for every rain picture: deep blue, teal, ice, cream, orange, hot pink (the jet stream's own colours)
cells: ids come from a raster of whole numbers (0 = none), colours from a small table, so areas can fill up over time by changing the table only.
Camera: gl.Cam, pitch 0. Wide shots show the whole curved edge; close shots look straight down, so nothing bulges. Data may change between frames, the ground never does."""
import cv2, numpy as np, moderngl as M
from .gl import GL, VS, COMMON, Cam, xyz, A, KM
from .wind import Air, JET, ramp
RAIN = [(1, (22, 58, 122)), (5, (20, 104, 168)), (10, (36, 164, 188)), (15, (132, 220, 214)), (20, (255, 236, 186)), (25, (255, 178, 92)), (30, (255, 104, 74)), (40, (255, 52, 122)), (60, (206, 70, 232))]
DAY = [(v, c[1]) for v, c in zip((1, 3, 6, 10, 15, 20, 25, 30, 40), RAIN)]              # one day over an area
def lin(c, con=.25):
    """a colour as it should look on the page -> the light that end() turns into it, so a map always matches its key"""
    y = np.linspace(0, .93, 400); x = y ** 2.2; k = np.linspace(0, 4, 4000); t = k * 1.06; t = (t * (2.51 * t + .03)) / (t * (2.43 * t + .59) + .14); t = t + (t * t * (3 - 2 * t) - t) * con; return np.interp(np.interp(np.clip(np.asarray(c, float) / 255, 0, .93), y, x), t, k).astype(np.float32)
def rain(v, scale=1.0, stops=RAIN):
    """mm -> (linear rgb, alpha 0..1), in clear steps. scale 2 makes every step worth twice the rain (longer totals)"""
    v = np.asarray(v, np.float32); k = np.searchsorted([s[0] * scale for s in stops], v, "right") - 1; c = lin([s[1] for s in stops])[np.maximum(k, 0)]; return np.concatenate([c, (k >= 0)[..., None].astype(np.float32)], -1)
def glass(v, scale=1.0, alpha=.86, stops=RAIN): q = rain(v, scale, stops); q[..., 3] = np.where(q[..., 3] > 0, alpha, .0); return q
def lut(stops, lo=0.0, hi=None, scale=1.0, alpha=.9, soft=.0):
    """a stepped colour table for a field: range and 1024 colours"""
    hi = hi or stops[-1][0] * scale * 1.2; q = np.linspace(lo, hi, 1024); c = rain(q, scale, stops); c[:, 3] *= alpha; return (lo, hi), c
FRAG = COMMON + """
in vec2 q; out vec4 o; uniform sampler2D day,night,rgn,rgh,land,landd,fld,ftab,iso,celd,ctab; uniform usampler2D cel; uniform vec4 bb,gb,fb_,ib; uniform vec2 frng; uniform float nightk,worldk,haze,reg,lift,coast,fa,cella,seam,lightk,ia,iw,ist,hush,fland,bg; uniform vec3 wtint,ic,seamc; uniform vec4 calm;
vec4 cub(sampler2D t, vec2 u){ vec2 s=vec2(textureSize(t,0)); vec2 x=u*s-.5; vec2 f=fract(x); x-=f; vec2 w0=f*f*f*(-1./6.)+f*f*.5-f*.5+1./6.,w1=f*f*f*.5-f*f+2./3.,w3=f*f*f/6.,w2=1.-w0-w1-w3; vec2 g0=w0+w1,g1=w2+w3; vec2 a=(x-.5+w1/g0+0.)/s,b=(x+1.5+w3/g1)/s; a=(x-.5+w1/g0)/s; return textureLod(t,a,0.)*g0.x*g0.y+textureLod(t,vec2(b.x,a.y),0.)*g1.x*g0.y+textureLod(t,vec2(a.x,b.y),0.)*g0.x*g1.y+textureLod(t,b,0.)*g1.x*g1.y; }
vec2 uv(vec4 b,vec2 l,ivec2 s){ vec2 u=vec2((l.x-b.x)/(b.z-b.x),(b.w-l.y)/(b.w-b.y)); return (u*vec2(s-1)+.5)/vec2(s); }
float ins(vec2 u,float k){ vec2 a=min(u,1.-u); return smoothstep(0.,k,min(a.x,a.y)); }
vec3 stars(vec3 d){vec3 g=floor(d*420.); float h=fract(sin(dot(g,vec3(12.9898,78.233,37.719)))*43758.5453); vec3 c=fract(d*420.)-.5; return vec3(smoothstep(.9975,1.,h)*smoothstep(.28,.0,length(c)))*.55;}
void main(){ vec2 s=vec2(q.x*asp,q.y)-shift; vec3 d=normalize(cf+tf*(s.x*cr+s.y*cu)); float b=dot(d,eye),c0=dot(eye,eye),D0=b*b-(c0-1.); float near=sqrt(max(c0-b*b,0.));
 vec3 S=stars(d)+vec3(.0032,.0052,.0135); if(b<0.){ float g=max(near-1.,0.); S+=(vec3(.16,.42,1.)*exp(-g*170.)*.85+vec3(.5,.75,1.)*exp(-g*900.)*.5)*haze; }
 bool hit=D0>0.&&b<0.; vec3 P=hit?eye+d*(-b-sqrt(max(D0,0.))):normalize(eye+d*(-b)); vec3 up=normalize(P); vec2 l=ll(P); vec2 w=vec2((l.x+180.)/360.,(90.-l.y)/180.);
 vec2 gx=dFdx(w),gy=dFdy(w); if(abs(gx.x)>.5)gx.x=0.; if(abs(gy.x)>.5)gy.x=0.; float kmpx=length(vec2(gy.x*360.*cos(l.y*PI/180.),gy.y*180.))*111.2;
 vec3 D=pow(textureGrad(day,w,gx,gy).rgb,vec3(2.2)),N=pow(textureGrad(night,w,gx,gy).rgb,vec3(2.2)); float gl=dot(D,vec3(.3,.6,.1)); vec3 W=mix(vec3(gl),D,.85)*wtint*worldk; float isl=0.,ce=1e3,cd=1.; vec2 u=vec2((l.x-bb.x)/(bb.z-bb.x),(bb.w-l.y)/(bb.w-bb.y)),v=vec2((l.x-gb.x)/(gb.z-gb.x),(gb.w-l.y)/(gb.w-gb.y));
 vec2 ug=vec2(gx.x*360./(bb.z-bb.x),gx.y*180./(bb.w-bb.y)),vg=vec2(gy.x*360./(bb.z-bb.x),gy.y*180./(bb.w-bb.y)); float e=1e3,cov=0.; vec4 K=vec4(0.);
 if(reg>0.){ float r=ins(v,.05)*reg; if(r>0.){ vec2 t=1./vec2(textureSize(rgn,0)); vec3 n2=pow(textureLod(rgn,v,0.).rgb,vec3(2.2)); N=mix(N,n2,r); }
  float iu=step(0.,u.x)*step(u.x,1.)*step(0.,u.y)*step(u.y,1.); if(iu>0.){ isl=textureGrad(land,u,ug,vg).r; vec2 T=vec2(textureSize(land,0)); float tpp=max(length(vg*T),1e-4); cd=texture(landd,u).r; ce=cd*255./8./tpp; vec2 h=1./vec2(textureSize(rgh,0)); float k=1.6; float hx=textureLod(rgh,v+vec2(h.x*k,0),0.).r-textureLod(rgh,v-vec2(h.x*k,0),0.).r,hy=textureLod(rgh,v+vec2(0,h.y*k),0.).r-textureLod(rgh,v-vec2(0,h.y*k),0.).r; float sh=clamp(1.-(hx+hy)*9.,.45,1.9); float z=textureLod(rgh,v,0.).r; W=mix(W,(vec3(.020,.036,.074)+vec3(.018,.026,.042)*z*2.)*sh*lift,isl*reg);
   if(cella>0.){ uint id=texelFetch(cel,ivec2(u*vec2(textureSize(cel,0))),0).r; K=texelFetch(ctab,ivec2(int(id),0),0); e=texture(celd,u).r*255./8./(length(vg*vec2(textureSize(cel,0)))+1e-6); cov=id>0u?isl:0.; float rim=exp(-e/16.); K.rgb*=(.95+.18*rim)*mix(1.,sh,.35); } } }
 float sea=smoothstep(1.25,1.9,D.b/(max(D.r,D.g)+.0008))*(1.-isl); W=mix(W,vec3(.0030,.0110,.0600),sea*bg*.88);
 W=mix(W,W*1.45+vec3(.0050,.0135,.0340)*(1.-isl)+vec3(.012,.019,.034)*isl,bg);
 float data=0.; if(fa>0.){ vec2 f=uv(fb_,l,textureSize(fld,0)); float x=cub(fld,f).r; vec4 c=texture(ftab,vec2(clamp((x-frng.x)/(frng.y-frng.x),0.,1.),.5)); float k=c.a*fa*ins(f,.03)*mix(1.,isl,fland); W=mix(W,c.rgb,k); data=k; }
 float ck=K.a*cella*cov; W=mix(W,K.rgb,ck); data=max(data,ck); W+=N*nightk*vec3(1.5,1.1,.7)*mix(lightk,lightk*(1.-hush),data);
 if(cella>0.&&seam>0.){ float px=1.-smoothstep(seam-.5,seam+.7,e); W=mix(W,seamc,px*cov*cella*(.10+.90*step(.01,K.a))); }
 if(coast>0.) W+=vec3(.22,.55,1.05)*(exp(-ce*ce/3.2)*.80+exp(-ce/9.)*.08*(1.-isl))*coast*reg*(1.-smoothstep(.45,.95,cd));
 if(ia>0.){ vec2 f=uv(ib,l,textureSize(iso,0)); float x=cub(iso,f).r/ist; vec2 g=vec2(dFdx(x),dFdy(x)); float wd=max(length(g),1e-6),y=abs(fract(x+.5)-.5)/wd; float n=1.-smoothstep(iw-.6,iw+.7,y); W=mix(W,ic,n*ia*smoothstep(.5,.2,wd)*ins(f,.05)); }
 float ca=clamp(dot(up,-d),0.,1.),f=pow(1.-ca,3.2); W=W*(1.-.55*f*haze)+vec3(.10,.27,.62)*f*haze*.75;
 if(calm.w>0.){ vec2 z=(vec2(q.x*asp,q.y)-calm.xy)/calm.z; W=mix(W,vec3(.0032,.0052,.0135),calm.w*exp(-dot(z,z))); }
 float aa=clamp(D0/max(fwidth(D0),1e-7)+.5,0.,1.); o=vec4(mix(S,W,b<0.?aa:0.),1.); }"""
class Planet(GL):
    def __init__(s, w, h, ss=1.0):
        super().__init__(w, h, ss); c = s.c; s.pq = c.program(vertex_shader=VS, fragment_shader=FRAG); s.vq = c.simple_vertex_array(s.pq, s.q, "p"); s.U = {}; s.bb = s.gb = (0, 0, 1, 1); s.has = False
        for n in ("rgn",): s.texture(n, np.zeros((2, 2, 3), np.uint8))
        for n in ("rgh", "land", "landd", "fld", "iso", "celd"): s.texture(n, np.zeros((2, 2), np.float32), mip=False)
        s.table("ftab", np.zeros((2, 4))); s.table("ctab", np.zeros((2, 4))); s.ids(np.zeros((2, 2), np.uint16))
    def table(s, n, a): s.texture(n, np.asarray(a, np.float32)[None], mip=False)
    def ids(s, a):
        if "cel" in s.T: s.T["cel"].release()
        t = s.T["cel"] = s.c.texture((a.shape[1], a.shape[0]), 1, np.ascontiguousarray(a, np.uint16).tobytes(), dtype="u2", alignment=1); t.filter = (M.NEAREST, M.NEAREST)
    def region(s, land, land_d, bb, night=f"{A}/earth/uk_night.jpg", height=f"{A}/earth/uk_hgt.png", gb=(-13, 48.5, 5, 61.5)):
        """sharp ground of one part of the world: land 0/1, distance to the coast (areas.py), its box; city lights and heights with theirs"""
        s.bb, s.gb, s.has = bb, gb, True; s.texture("rgn", cv2.imread(night)[..., ::-1]); s.texture("rgh", cv2.imread(height, -1).astype(np.float32) / 65535); s.texture("land", (land > 0).astype(np.uint8) * 255); s.texture("landd", land_d, mip=False)
    def areas(s, ids, dist): s.ids(ids); s.texture("celd", dist, mip=False)
    def draw(s, cam, field=None, iso=None, cells=None, cella=1.0, seam=1.1, seamc=(.80, .92, 1.0), night=1.15, world=.18, tint=(.55, .75, 1.25), haze=1.0, lift=1.0, coast=1.0, lights=1.0, hush=.86, calm=(0, 0, 1, 0), onland=0.0, bg=None):
        """bg: how far the ground is lifted out of the dark, 0 to 1; left alone it is 0 from space and 1 close in. field: (array north first, box W S E N, (range, table), opacity). iso: (hPa, box, step, opacity, half width px, colour). cells: table n x 4 for the ids set by areas()"""
        U = dict(bb=s.bb, gb=s.gb, reg=float(s.has), nightk=night, worldk=world, wtint=tint, haze=haze, lift=lift, coast=coast, lightk=lights, hush=hush, seam=seam * s.H / 1440, seamc=seamc, calm=calm, fa=0.0, ia=0.0, cella=0.0, fland=onland, bg=float(np.clip((5200 - cam.dist) / 2900, 0, 1)) if bg is None else bg, ist=1.0, iw=1.0)
        if field: s.texture("fld", np.asarray(field[0], np.float32), mip=False); s.table("ftab", field[2][1]); U.update(fb_=field[1], frng=field[2][0], fa=field[3])
        if iso: s.texture("iso", np.asarray(iso[0], np.float32), mip=False); U.update(ib=iso[1], ist=iso[2], ia=iso[3], iw=iso[4] * s.H / 1440, ic=iso[5])
        if cells is not None: s.table("ctab", cells); U["cella"] = cella
        s.begin(); p = s.pq; s.cam(p, cam)
        for i, n in enumerate(("day", "night", "rgn", "rgh", "land", "landd", "fld", "ftab", "iso", "celd", "ctab", "cel")):
            s.T[n].use(i)
            if n in p: p[n].value = i
        s.set(p, **U); s.vq.render(M.TRIANGLE_STRIP)
    def lights_at(s, cam, lo, la, col, r, a=1.0): P = xyz(lo, la, 1.0); s.points(cam, P, np.concatenate([np.broadcast_to(col, (len(P), 3)) if np.ndim(col) == 1 else col, np.broadcast_to(np.asarray(a, float).reshape(-1, 1), (len(P), 1))], 1), r)
    def px(s, cam, lo, la):
        """where a place is on the 2560 x 1440 page"""
        q, ok = cam.project(xyz(np.atleast_1d(lo), np.atleast_1d(la)), 2560, 1440); return (q[0], bool(ok[0])) if np.ndim(lo) == 0 else (q, ok)
