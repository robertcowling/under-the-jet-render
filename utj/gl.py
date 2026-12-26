"""The Earth, lit and in perspective, on any OpenGL 3.3 (a laptop, or Mesa on a runner).

GL(w, h)      the context, a float picture, bloom and film tone
Cam           where we look: longitude, latitude, distance km, pitch, heading, field of view
gl.earth      ground, sea, air and one REAL satellite frame, its clouds raised to their infrared height
gl.strips     glowing lines on or above the Earth (jet stream, wind)
gl.points     round lights on the Earth (stations, gauges)
Frames are never blended or morphed: one satellite picture is shown at a time.
"""
import os, sys, functools
import cv2, numpy as np, moderngl as M
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets"); KM = 1 / 6371.0
def xyz(lo, la, h=0.0):
    lo, la = np.radians(np.asarray(lo, float)), np.radians(np.asarray(la, float)); r = 1 + np.asarray(h, float) * KM; return np.stack([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la) * np.ones_like(lo)], -1)
class Cam:
    def __init__(s, lon, lat, dist, pitch=0, heading=0, fov=32, shift=(0, 0)):
        s.key = (lon, lat, dist, pitch, heading, fov); T = xyz(lon, lat); up = T; e = np.array([-np.sin(np.radians(lon)), np.cos(np.radians(lon)), 0]); n = np.cross(up, e); p, y = np.radians(pitch), np.radians(heading); f = n * np.cos(y) + e * np.sin(y)
        s.eye = T + dist * KM * (np.cos(p) * up - np.sin(p) * f); s.f = T - s.eye; s.f /= np.linalg.norm(s.f); s.u = f * np.cos(p) + up * np.sin(p); s.r = np.cross(s.f, s.u); s.t = np.tan(np.radians(fov) / 2); s.dist = dist; s.shift = shift
    def project(s, P, w, h):
        """points on or above the Earth -> pixels, and whether they are in front of the horizon"""
        d = P - s.eye; z = d @ s.f; x = (d @ s.r) / np.maximum(z, 1e-9) / s.t; y = (d @ s.u) / np.maximum(z, 1e-9) / s.t; L = np.linalg.norm(d, axis=-1); q = d / L[..., None]; b = q @ s.eye; disc = b * b - (s.eye @ s.eye - .9994); hit = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), 1e9)
        return np.stack([w / 2 + (x + s.shift[0]) * h / 2, h / 2 - (y + s.shift[1]) * h / 2], -1), (z > 0) & (L < hit + .004)
VS = "#version 330\nin vec2 p; out vec2 q; void main(){q=p; gl_Position=vec4(p,0,1);}"
COMMON = """#version 330
const float PI=3.14159265; uniform vec3 eye,cr,cu,cf; uniform float tf,asp; uniform vec2 shift;
vec2 ll(vec3 p){return vec2(atan(p.y,p.x),asin(clamp(p.z/length(p),-1.,1.)))*180./PI;}
"""
EARTH = COMMON + """
in vec2 q; out vec4 o; uniform sampler2D sat,hgt,day,night; uniform vec4 bb; uniform float topk,relief,satmix,nightmix,worldk,haze,sunk,expo,satgain; uniform vec3 sun; uniform int steps; uniform vec3 wtint; uniform sampler2D sat2,ecl; uniform float wipe,ecm,lights;
vec3 shade(vec3 c,float L){L=clamp(L,0.,1.); return c*vec3(pow(L,.80),pow(L,1.08),pow(L,1.55));}
vec2 uv(vec2 l){return vec2((l.x-bb.x)/(bb.z-bb.x),(bb.w-l.y)/(bb.w-bb.y));}
float ins(vec2 u){vec2 a=min(u,1.-u); return smoothstep(0.,.045,a.x)*smoothstep(0.,.07,a.y);}
float H(vec3 p){vec2 u=uv(ll(p)); return textureLod(hgt,u,0.).r*ins(u)*satmix;}
vec3 stars(vec3 d){vec3 g=floor(d*420.); float h=fract(sin(dot(g,vec3(12.9898,78.233,37.719)))*43758.5453); vec3 c=fract(d*420.)-.5; return vec3(smoothstep(.9975,1.,h)*smoothstep(.28,.0,length(c)))*.55;}
void main(){
  vec2 s=vec2(q.x*asp,q.y)-vec2(shift.x,shift.y); vec3 d=normalize(cf+tf*(s.x*cr+s.y*cu)); float b=dot(d,eye),c0=dot(eye,eye);
  float top=1.+topk*relief; float D1=b*b-(c0-top*top), D0=b*b-(c0-1.); vec3 col=vec3(0.);
  float near=sqrt(max(c0-b*b,0.)); // closest approach
  if(D1<0.||-b-sqrt(D1)<0.&&c0>top*top){ float g=near-1.; vec3 S=stars(d)+vec3(.006,.010,.022); if(b<0.){ float a=exp(-max(g,0.)*170.); S+=vec3(.16,.42,1.)*a*.85*haze; S+=vec3(.5,.75,1.)*exp(-max(g,0.)*900.)*.5*haze;} o=vec4(S,1.); return; }
  float t0=max(-b-sqrt(max(D1,0.)),0.), t1=D0>0.?-b-sqrt(D0):-b+sqrt(max(D1,0.)); bool ground=D0>0.; vec3 P=eye+d*t1; bool cloud=false;
  if(relief>0.&&satmix>0.){ int ns=clamp(int((t1-t0)*6378./2.2),steps,360); float dt=(t1-t0)/float(ns), t=t0; float pa=0.; 
    for(int i=0;i<=ns;i++){ vec3 p=eye+d*t; float al=(length(p)-1.)/topk/relief, h=H(p); if(h>al&&h>.012){ float lo=max(t-dt,t0),hi=t; for(int k=0;k<6;k++){float m=.5*(lo+hi); vec3 z=eye+d*m; if(H(z)>(length(z)-1.)/topk/relief) hi=m; else lo=m;} P=eye+d*hi; cloud=true; t1=hi; break;} t+=dt; } }
  if(!cloud&&!ground){ float g=near-1.; o=vec4(stars(d)+vec3(.16,.42,1.)*exp(-max(g,0.)*170.)*.85*haze,1.); return; }
  vec3 up=normalize(P); vec2 l=ll(P), u=uv(l); vec2 w=vec2((l.x+180.)/360.,(90.-l.y)/180.); float m=(u.x>0.&&u.x<1.&&u.y>0.&&u.y<1.)?ins(u)*satmix:0.;
  vec2 gx=dFdx(w),gy=dFdy(w); if(abs(gx.x)>.5)gx.x=0.; if(abs(gy.x)>.5)gy.x=0.;
  vec3 D=pow(textureGrad(day,w,gx,gy).rgb,vec3(2.2)); vec3 N=pow(textureGrad(night,w,gx,gy).rgb,vec3(2.2)); float gl=dot(D,vec3(.3,.6,.1)); vec3 W=mix(vec3(gl),D,.85)*wtint*worldk+N*nightmix*vec3(1.5,1.1,.7);
  float mu=dot(up,sun);
  if(m>0.){ vec2 px=1./vec2(textureSize(hgt,0)); vec3 C=pow(texture(sat,u).rgb,vec3(2.2)); if(wipe>-1.){ vec3 C2=pow(texture(sat2,u).rgb,vec3(2.2)); float e2=u.x+(u.y-.5)*.12-wipe; C=mix(C2,C,smoothstep(-.0008,.0008,e2))+vec3(1.,.82,.5)*(exp(-e2*e2*2.2e6)*.9+exp(-e2*e2*4e4)*.10);} C*=satgain; { float wm=C.r-C.b; if(lights>0.&&wm>.015){float hq=textureLod(hgt,u,0.).r; C=mix(C,vec3(dot(C,vec3(.2,.5,.3))*.55),clamp((hq-.05)*12.,0.,1.)*smoothstep(.015,.04,wm)*lights);} }
    float cl=cos(l.y*PI/180.); float e=1.6; float hx=textureLod(hgt,u+vec2(e*px.x,0),0.).r-textureLod(hgt,u-vec2(e*px.x,0),0.).r, hy=textureLod(hgt,u+vec2(0,e*px.y),0.).r-textureLod(hgt,u-vec2(0,e*px.y),0.).r;
    float sx=2.*e*px.x*(bb.z-bb.x)*PI/180.*cl, sy=2.*e*px.y*(bb.w-bb.y)*PI/180.; vec3 E=normalize(vec3(-up.y,up.x,0.)),No=cross(up,E); vec3 n=normalize(up-(hx/sx*E-hy/sy*No)*topk*relief*.55);
    float hh=textureLod(hgt,u,0.).r, ao=clamp(1.+(hh-textureLod(hgt,u,4.5).r)*1.5,.45,1.35); float sh=1.+sunk*(dot(n,sun)-mu)*1.25; C*=clamp(sh,.32,1.9)*mix(1.,ao,min(sunk*1.2,1.));
    // shadow the clouds throw on what is under them
    if(sunk>0.){ vec3 ss=normalize(sun-up*mu); float k=0.; for(int i=1;i<=5;i++){ vec3 z=P+ss*float(i)*topk*relief*.55; float hq=textureLod(hgt,uv(ll(z)),1.).r; k=max(k,hq-hh-float(i)*.10);} C*=1.-clamp(k*1.7,0.,.6)*sunk; }
    W=mix(W,C,m); }
  if(ecm>0.){ float L=texture(ecl,vec2((l.x+90.)/140.,(82.-l.y)/64.)).r; W=mix(W,shade(W,L),ecm)+N*(1.-smoothstep(.0,.16,L))*ecm*vec3(1.4,1.,.62)*1.3*(cloud?.25:1.); }
  float ca=clamp(dot(up,-d),0.,1.); float f=pow(1.-ca,3.2); W=W*(1.-.55*f*haze)+vec3(.10,.27,.62)*f*haze*.75; float dep=1.-exp(-max(t1-t0,0.)*haze*.55); W=mix(W,vec3(.07,.15,.33),clamp(dep*.35,0.,.6));
  o=vec4(W*expo,1.);
}"""
LINE_V = COMMON + """
in vec3 a,b; in vec4 ca,cb; in vec2 k; in vec2 wd; out vec4 c; out float v; void main(){
 vec3 P=mix(a,b,k.x); vec3 da=a-eye,db=b-eye; float za=dot(da,cf),zb=dot(db,cf); vec2 A=vec2(dot(da,cr),dot(da,cu))/max(za,1e-5)/tf+shift,B=vec2(dot(db,cr),dot(db,cu))/max(zb,1e-5)/tf+shift;
 vec2 t=B-A; float L=length(t); t=L>1e-6?t/L:vec2(1,0); vec2 n=vec2(-t.y,t.x); float w=mix(wd.x,wd.y,k.x); vec2 X=mix(A,B,k.x)+n*k.y*w; vec3 d=P-eye; float D=length(d); vec3 q=d/D; float bb=dot(q,eye),di=bb*bb-(dot(eye,eye)-.9992); float hit=di>0.?-bb-sqrt(di):1e9; float vis=(za>0.&&zb>0.)?smoothstep(.02,-.01,D-hit-.006):0.;
 c=mix(ca,cb,k.x); c.a*=vis; v=k.y; gl_Position=vec4(X.x/asp,X.y,0,1);}"""
LINE_F = "#version 330\nin vec4 c; in float v; out vec4 o; void main(){float e=exp(-v*v*4.5)-.011; o=vec4(c.rgb*c.a*max(e,0.),0.);}"
PT_F = "#version 330\nin vec4 c; in vec2 v; in float s; out vec4 o; void main(){float r=length(v); float d=smoothstep(1.,1.-s,r*2.6), g=exp(-r*r*5.)*(1.-r)*.32; vec3 x=c.rgb; o=vec4(x*(d*c.a+max(g,0.)*c.a),d*c.a);}"
PT_V = COMMON + """
in vec2 k; in vec3 a; in vec4 col; in float r; out vec4 c; out vec2 v; out float s; void main(){ vec3 da=a-eye; float z=dot(da,cf); vec2 A=vec2(dot(da,cr),dot(da,cu))/max(z,1e-5)/tf+shift; float D=length(da); vec3 q=da/D; float bb=dot(q,eye),di=bb*bb-(dot(eye,eye)-.9992),hit=di>0.?-bb-sqrt(di):1e9; c=col; c.a*=(z>0.&&D<hit+.004)?1.:0.; v=k; s=clamp(.0028/max(r,.0005)*2.6*.5,.05,1.); vec2 X=A+k*r*2.6; gl_Position=vec4(X.x/asp,X.y,0,1);}"""
DOWN = "#version 330\nin vec2 q; out vec4 o; uniform sampler2D t; uniform vec2 px; uniform float th; void main(){vec2 u=q*.5+.5; vec3 c=vec3(0); for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++) c+=textureLod(t,u+vec2(i,j)*px,0.).rgb*(2.-abs(i))*(2.-abs(j)); c/=16.; if(th>0.){float l=max(c.r,max(c.g,c.b)); c*=smoothstep(th,th*2.2,l);} o=vec4(min(c,vec3(12.)),1);}"
UP = "#version 330\nin vec2 q; out vec4 o; uniform sampler2D t; uniform vec2 px; void main(){vec2 u=q*.5+.5; vec3 c=vec3(0); for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++) c+=textureLod(t,u+vec2(i,j)*px,0.).rgb*(2.-abs(i))*(2.-abs(j)); o=vec4(c/16.,1);}"
POST = """#version 330
in vec2 q; out vec4 o; uniform sampler2D t,b; uniform float bloom,vig,sat,con,fade; void main(){vec2 u=q*.5+.5; vec3 c=textureLod(t,u,0.).rgb+textureLod(b,u,0.).rgb*bloom; c*=1.-vig*smoothstep(.35,1.45,length(q*vec2(1.,.8))); 
 c=max(c*1.06,0.); c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14); float l=dot(c,vec3(.3,.6,.1)); c=mix(vec3(l),c,sat); c=mix(c,c*c*(3.-2.*c),con); c=pow(clamp(c,0.,1.),vec3(1./2.2)); o=vec4(c*fade,1);}"""
AA = """#version 330
/* smooths stair-stepped edges (the FXAA method: find the edge, walk to both ends, shift the pixel by where it sits), then a grain finer than one shade so dark skies do not band */
in vec2 q; out vec4 o; uniform sampler2D t; uniform vec2 px; float L(vec2 u){return dot(textureLod(t,u,0.).rgb,vec3(.299,.587,.114));}
void main(){ vec2 u=q*.5+.5; vec3 C=textureLod(t,u,0.).rgb; float m=dot(C,vec3(.299,.587,.114)),n=L(u+vec2(0,px.y)),s=L(u-vec2(0,px.y)),e=L(u+vec2(px.x,0)),w=L(u-vec2(px.x,0)); float hi=max(m,max(max(n,s),max(e,w))),lo=min(m,min(min(n,s),min(e,w))),R=hi-lo; vec3 c=C;
 if(R>max(.035,hi*.11)){ float ne=L(u+px),sw=L(u-px),nw=L(u+vec2(-px.x,px.y)),se=L(u+vec2(px.x,-px.y)); float eh=abs(nw+sw-2.*w)+2.*abs(n+s-2.*m)+abs(ne+se-2.*e),ev=abs(nw+ne-2.*n)+2.*abs(w+e-2.*m)+abs(sw+se-2.*s); bool H=eh>=ev; float st=H?px.y:px.x,a=H?s:w,b=H?n:e; float ga=abs(a-m),gb=abs(b-m); float av; if(ga>=gb){st=-st; av=.5*(a+m);} else av=.5*(b+m); float gs=.25*max(ga,gb);
  vec2 v=u; if(H)v.y+=st*.5; else v.x+=st*.5; vec2 of=H?vec2(px.x,0):vec2(0,px.y); vec2 A=v,B=v; float la=0.,lb=0.; bool da=false,db=false; for(int i=0;i<12;i++){ float k=i<5?1.:i<8?2.:i<10?4.:8.; if(!da){A-=of*k; la=L(A)-av; da=abs(la)>=gs;} if(!db){B+=of*k; lb=L(B)-av; db=abs(lb)>=gs;} if(da&&db)break; }
  float d1=H?u.x-A.x:u.y-A.y,d2=H?B.x-u.x:B.y-u.y; bool near=d1<d2; float dm=min(d1,d2),po=.5-dm/(d1+d2); bool ok=((near?la:lb)<0.)!=(m<av); float f=ok?po:0.; float sub=clamp(abs((2.*(n+s+e+w)+ne+nw+se+sw)/12.-m)/R,0.,1.); sub=sub*sub*(3.-2.*sub); f=max(f,sub*sub*.55); if(H)u.y+=f*st; else u.x+=f*st; c=textureLod(t,u,0.).rgb; }
 vec2 g=gl_FragCoord.xy; float r1=fract(52.9829189*fract(dot(g,vec2(.06711056,.00583715)))); o=vec4(c+(r1-.5)*1.3/255.,1.); }"""
IMG = "#version 330\nin vec2 q; out vec4 o; uniform sampler2D t; void main(){o=vec4(textureLod(t,vec2(q.x,-q.y)*.5+.5,0.).rgb,0.);}"
WALL = """#version 330
in vec2 q; out vec4 o; uniform sampler2D atlas,hero,data; uniform vec2 at,ho; uniform float zoom,asp,colour,dim,pull; 
void main(){ vec2 X=at+vec2(q.x*asp,-q.y)*zoom; /* one row is 1 high, a tile is .69 wide */ float cw=.7105; vec2 g=vec2(X.x/cw,X.y); vec2 c=floor(g),f=fract(g); if(c.x<0.||c.y<0.||c.x>30.||c.y>11.){o=vec4(.0022,.0035,.0075,1.);return;}
 vec4 D=texelFetch(data,ivec2(c),0); vec4 E=texelFetch(data,ivec2(int(c.x),int(c.y)+12),0); float px=zoom/720.; vec2 m=vec2(.028/cw,.028); vec2 a=min(f,1.-f); float ed=smoothstep(m.x-px,m.x+px,a.x)*smoothstep(m.y-px,m.y+px,a.y); vec2 u=(f-m)/(1.-2.*m); 
 vec3 b=vec3(.0022,.0035,.0075); if(E.a<.5){o=vec4(b+vec3(.004,.006,.012)*ed,1.);return;}
 vec3 T; if(c==ho) T=texture(hero,u).rgb; else { vec2 s=1./vec2(31.,12.); vec2 z=(c+clamp(u,.004,.996))*s; T=textureGrad(atlas,z,dFdx(X)/vec2(cw*31.,12.),dFdy(X)/vec2(cw*31.,12.)).rgb; } T=pow(T,vec3(2.2)); float l=dot(T,vec3(.25,.6,.15)); 
 vec3 K=D.rgb*(.10+1.25*l); T=mix(T*.85,K,E.r); T*=1.+E.g*1.5; T=mix(T,vec3(l)*vec3(.05,.06,.09),E.b); o=vec4(mix(b,T,ed),1.); }"""
class GL:
    def __init__(s, w, h, ss=1.0):
        kw = dict(backend="egl") if sys.platform.startswith("linux") else {}; s.c = M.create_standalone_context(**kw); s.w, s.h = w, h; s.W, s.H = int(w * ss) // 2 * 2, int(h * ss) // 2 * 2; c = s.c
        s.q = c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()); s.tex = c.texture((s.W, s.H), 4, dtype="f2"); s.fb = c.framebuffer([s.tex]); s.tex.filter = (M.LINEAR, M.LINEAR); s.tex.repeat_x = s.tex.repeat_y = False
        P = lambda f, v=VS: c.program(vertex_shader=v, fragment_shader=f); s.pe, s.pd, s.pu, s.pp = P(EARTH), P(DOWN), P(UP), P(POST); s.pl, s.pt = P(LINE_F, LINE_V), P(PT_F, PT_V); s.pi, s.pw = P(IMG), P(WALL); s.pa = P(AA); s.va = {k: c.simple_vertex_array(k, s.q, "p") for k in (s.pe, s.pd, s.pu, s.pp, s.pi, s.pw, s.pa)}
        s.out = c.texture((w, h), 4, dtype="f2"); s.out.filter = (M.LINEAR, M.LINEAR); s.out.repeat_x = s.out.repeat_y = False; s.fo = c.framebuffer([s.out]); s.o2 = c.texture((w, h), 3); s.f2 = c.framebuffer([s.o2]); s.bl = []; x, y = s.W, s.H
        for _ in range(6): x, y = max(x // 2, 2), max(y // 2, 2); t = c.texture((x, y), 4, dtype="f2"); t.filter = (M.LINEAR, M.LINEAR); t.repeat_x = t.repeat_y = False; s.bl.append((t, c.framebuffer([t])))
        s.T = {}; s.world()
    def set(s, p, **k):
        for n, v in k.items():
            if n in p: p[n].value = tuple(float(x) for x in v) if np.ndim(v) else v
    def texture(s, name, a, mip=True, wrap=False):
        a = np.ascontiguousarray(a); ch = 1 if a.ndim == 2 else a.shape[2]; dt = "f1" if a.dtype == np.uint8 else "f2" if a.dtype == np.float16 else "f4"; o = s.T.get(name)
        if o and (o.size != (a.shape[1], a.shape[0]) or o.components != ch or o.dtype != dt): o.release(); o = None
        if not o: o = s.T[name] = s.c.texture((a.shape[1], a.shape[0]), ch, dtype=dt, alignment=1); o.repeat_x, o.repeat_y = wrap, False
        o.write(a.tobytes(), alignment=1); o.filter = (M.LINEAR_MIPMAP_LINEAR if mip else M.LINEAR, M.LINEAR)
        if mip: o.build_mipmaps(); o.anisotropy = 8.0
        return o
    def world(s):
        for n in ("day", "night"): s.texture(n, cv2.imread(f"{A}/earth/{n}.jpg")[..., ::-1], wrap=True)
        s.texture("sat", np.zeros((2, 2, 3), np.uint8)); s.texture("hgt", np.zeros((2, 2), np.float32)); s.satname = None; s.texture("sat2", np.zeros((2, 2, 3), np.uint8)); s.texture("ecl", np.ones((2, 2), np.float32), mip=False)
    def satellite(s, name, colour, height=None):
        if s.satname == name: return
        s.satname = name; s.texture("sat", colour); s.texture("hgt", height.astype(np.float16) if height is not None else np.zeros((2, 2), np.float16))
    def cam(s, p, c): s.set(p, eye=c.eye, cr=c.r, cu=c.u, cf=c.f, tf=float(c.t), asp=s.W / s.H, shift=c.shift)
    def begin(s): s.fb.use(); s.c.viewport = (0, 0, s.W, s.H); s.fb.clear(0, 0, 0, 1); s.c.disable(M.BLEND)
    def earth(s, c, bb=(-32, 42, 20, 66), relief=3.0, satmix=1.0, night=0.0, world=.35, haze=1.0, sunk=.6, sun=(1, 0, 0), expo=1.0, gain=1.0, steps=72, tint=(1, 1, 1), top=12.0, wipe=-9.0, ecm=0.0, lights=0.0):
        s.begin(); p = s.pe; s.cam(p, c); [s.T[n].use(i) for i, n in enumerate(("sat", "hgt", "day", "night", "sat2", "ecl"))]; s.set(p, sat=0, hgt=1, day=2, night=3, sat2=4, ecl=5, wipe=wipe, ecm=ecm, lights=lights, bb=bb, topk=top * KM, relief=relief, satmix=satmix, nightmix=night, worldk=world, haze=haze, sunk=sunk, sun=np.asarray(sun) / np.linalg.norm(sun), expo=expo, satgain=gain, steps=steps, wtint=tint); s.va[p].render(M.TRIANGLE_STRIP)
    def strips(s, c, a, b, ca, cb, wa, wb):
        """n glowing segments; a, b xyz, colours rgba (light, linear), widths as a share of half the picture height"""
        n = len(a)
        if not n: return
        d = np.concatenate([a, b, ca, cb, np.asarray(wa).reshape(-1, 1), np.asarray(wb).reshape(-1, 1)], 1).astype("f4"); B = s.c.buffer(d.tobytes()); k = s.c.buffer(np.array([0, -1, 1, -1, 0, 1, 1, 1], "f4").tobytes())
        v = s.c.vertex_array(s.pl, [(k, "2f", "k"), (B, "3f 3f 4f 4f 2f/i", "a", "b", "ca", "cb", "wd")]); s.fb.use(); s.cam(s.pl, c); s.c.enable(M.BLEND); s.c.blend_func = M.ONE, M.ONE; v.render(M.TRIANGLE_STRIP, instances=n); s.c.disable(M.BLEND); v.release(); B.release(); k.release()
    def points(s, c, P, col, r):
        n = len(P)
        if not n: return
        d = np.concatenate([P, col, np.broadcast_to(np.asarray(r, float).reshape(-1, 1), (n, 1))], 1).astype("f4"); B = s.c.buffer(d.tobytes()); k = s.c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()); v = s.c.vertex_array(s.pt, [(k, "2f", "k"), (B, "3f 4f 1f/i", "a", "col", "r")]); s.fb.use(); s.cam(s.pt, c); s.c.enable(M.BLEND); s.c.blend_func = M.ONE, M.ONE_MINUS_SRC_ALPHA; v.render(M.TRIANGLE_STRIP, instances=n); s.c.disable(M.BLEND); v.release(); B.release(); k.release()
    def image(s, a, over=False):
        """a drawing in light (linear, any size), added to the picture"""
        s.texture("img", a.astype(np.float32), mip=False).use(0); s.fb.use(); s.c.viewport = (0, 0, s.W, s.H); s.c.enable(M.BLEND); s.c.blend_func = M.ONE, M.ONE; s.set(s.pi, t=0); s.va[s.pi].render(M.TRIANGLE_STRIP); s.c.disable(M.BLEND)
    def wall(s, at, zoom, hero, data):
        s.begin(); t = s.texture("data", data.astype(np.float32), mip=False); t.filter = (M.NEAREST, M.NEAREST); [s.T[n].use(i) for i, n in enumerate(("atlas", "hero", "data"))]; s.set(s.pw, atlas=0, hero=1, data=2, at=at, ho=hero, zoom=zoom, asp=s.W / s.H); s.va[s.pw].render(M.TRIANGLE_STRIP)
    def end(s, bloom=.5, th=.75, vig=.35, sat=1.12, con=.25, fade=1.0):
        c = s.c; src = s.tex; c.disable(M.BLEND)
        for i, (t, f) in enumerate(s.bl): f.use(); c.viewport = (0, 0, *t.size); src.use(0); s.set(s.pd, t=0, px=(1 / src.size[0], 1 / src.size[1]), th=th if i == 0 else 0.0); s.va[s.pd].render(M.TRIANGLE_STRIP); src = t
        c.enable(M.BLEND); c.blend_func = M.ONE, M.ONE
        for i in range(len(s.bl) - 1, 0, -1): t, _ = s.bl[i]; u, f = s.bl[i - 1]; f.use(); c.viewport = (0, 0, *u.size); t.use(0); s.set(s.pu, t=0, px=(1 / t.size[0], 1 / t.size[1])); s.va[s.pu].render(M.TRIANGLE_STRIP)
        c.disable(M.BLEND); s.fo.use(); c.viewport = (0, 0, s.w, s.h); s.tex.use(0); s.bl[0][0].use(1); s.set(s.pp, t=0, b=1, bloom=bloom / 3, vig=vig, sat=sat, con=con, fade=fade); s.va[s.pp].render(M.TRIANGLE_STRIP)
        s.f2.use(); s.out.use(0); s.set(s.pa, t=0, px=(1 / s.w, 1 / s.h)); s.va[s.pa].render(M.TRIANGLE_STRIP)
        return np.frombuffer(s.f2.read(components=3, alignment=1), np.uint8).reshape(s.h, s.w, 3)[::-1].copy()
def sun_at(iso):
    """direction to the sun at a time, on the turning Earth"""
    t = (np.datetime64(iso) - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "s") / 86400; g = np.radians((357.529 + .98560028 * t) % 360); L = np.radians((280.459 + .98564736 * t + 1.915 * np.sin(g) + .02 * np.sin(2 * g)) % 360); e = np.radians(23.439); ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L)); dec = np.arcsin(np.sin(e) * np.sin(L)); gm = np.radians((280.46061837 + 360.98564736629 * t) % 360); return np.array([np.cos(dec) * np.cos(ra - gm), np.cos(dec) * np.sin(ra - gm), np.sin(dec)])
def cloudtop(ir, floor=.38, blur=1.6):
    """infrared grey (cold is white) -> height 0..1, without needles"""
    z = ir.astype(np.float32) / 255; z = cv2.medianBlur(z, 3); z = np.clip((z - floor) / (1 - floor), 0, 1); return cv2.GaussianBlur(z, (0, 0), blur)
