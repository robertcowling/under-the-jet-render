"""Drawing parts from the West Coast film (film2.py), so both films look like one family."""
import json, os, subprocess, sys, time
from functools import lru_cache
import cv2, numpy as np, contourpy
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, ROOT)
from utj.gl import *; from utj.wind import Air, ramp; from utj.type import *
H = int(os.environ.get("UTJ_H", 1440)); W = H * 16 // 9; FPS = 60; Q = H / 1440
TM = json.load(open(os.environ.get("UTJ_TIMING", f"{HERE}/timing.json"), encoding="utf8"))
DUR = TM["duration"]; BT = {b["id"]: b for b in TM["beats"]}; SC = {s["scene"]: s for s in TM["scenes"]}
G = GL(W, H, float(os.environ.get("UTJ_SS", 1.0))); _end = G.end
def finish(bloom=.9, th=.48, vig=.18, sat=1.12, **k): G.fb.scissor = None; G.fb.use(); return _end(bloom=bloom, th=th, vig=vig, sat=sat, **k)
def cue(b, w, at=.5, n=0):
    """when a word is said; if the line has changed, that share of the way through it"""
    B = BT[b]; k = [x[0] for x in B["words"] if x[2].lower().strip(".,?!'’") in w.split("|")]; return k[n] if len(k) > n else B["start"] + at * (B["end"] - B["start"])
def b0(b): return BT[b]["start"]
def b1(b): return BT[b]["end"]
def mix(a, b, u): return a + (b - a) * u
def lin(c): return (np.array(c, float) / 255) ** 2.2
S_ = lambda n: SC[n]["start"]; Z_ = lambda n: SC[n]["end"]
AQUA, CORAL, SNOW = (120, 232, 232), (255, 128, 104), (236, 244, 255)
def path(keys, sm=.9):
    """longitude, latitude, distance km, tilt, turn, lens, and where on the screen the target sits"""
    keys = [tuple(k) + (0, 0) * (len(k) < 8) for k in keys]; ks = [k[0] for k in keys]; T = np.arange(ks[0] - 4, ks[-1] + 4, 1 / 60); A = np.array([k[1:] for k in keys], float); A[:, 2] = np.log(A[:, 2]); V = np.stack([gaussian_filter1d(np.interp(T, ks, A[:, i]), sm * 60, mode="nearest") for i in range(A.shape[1])], 1)
    def f(t): v = [np.interp(t, T, V[:, i]) for i in range(V.shape[1])]; v[2] = np.exp(v[2]); return Cam(*v[:5], fov=v[5], shift=(v[6], v[7]))
    return f
# ── words on the picture ──
_text = text
BOX = []
def clash():
    """words printed over other words in the last picture"""
    L = [(b, c) for i, b in enumerate(BOX) for c in BOX[i + 1:] if min(b[2], c[2]) - max(b[0], c[0]) > 6 and min(b[3], c[3]) - max(b[1], c[1]) > 6]; off = [b for b in BOX if b[0] < 24 or b[2] > 2536 or b[3] > 1424]; return [f"CLASH {b[4]!r} / {c[4]!r}" for b, c in L] + [f"EDGE {b[4]!r}" for b in off]
def text(im, x, y, txt, k="s", s=48, col=IVORY, a=1.0, an="l", track=0, dy=0.0, shadow=1.45):
    if a > .25 and txt: w = width(txt, k, max(int(round(s * Q)), 6), track * Q) / Q; x0 = x - (w if an == "r" else w / 2 if an == "m" else 0); BOX.append((x0, y + dy + s * .28, x0 + w, y + dy + s * 1.0, txt))
    _text(im, x, y, txt, k, s, col, a, an, track, dy, shadow)
def rise(im, t, t0, t1, x, y, txt, k="d", s=120, col=IVORY, an="l", by=24): text(im, x, y, txt, k, s, col, fade(t, t0, t1, .5, .3), an, 0, by * (1 - float(out((t - t0) / .8))))
def credit(im, txt, a=1.0): text(im, 72, 1372, txt, "s", 26, IVORY, .85 * a, shadow=1.6)
def head(im, t, a, z, big, small=None, x=72, s=132):
    rise(im, t, a, z, x, 62, big, "d", s)
    if small: rise(im, t, a + .15, z, x + 6, 62 + s * 1.28, small, "s", 46, IVORY, by=12)
def blend(im, m, col, a=1.0):
    y = np.where(m.any(1))[0]
    if not len(y) or a < .004: return
    x = np.where(m.any(0))[0]; s = np.s_[y[0]:y[-1] + 1, x[0]:x[-1] + 1]; w = (m[s].astype(np.float32) * (a / 255))[..., None]; im[s] = (im[s] * (1 - w) + np.array(col, np.float32) * w + .5).astype(np.uint8)
def P_(c, lo, la, h=0.0): (x, y), ok = c.project(xyz(lo, la, h), 2560, 1440); return x, y, bool(ok)
def ring(im, x, y, r, col, a):
    if a < .01: return
    for k, cc, w in ((r + 7, (4, 16, 34), .65), (r, (255, 255, 255), 1), (r * .62, col, 1)): m = np.zeros((H, W), np.uint8); cv2.circle(m, (int(x * Q * 16), int(y * Q * 16)), int(k * Q * 16), 255, -1, cv2.LINE_AA, 4); blend(im, m, cc, a * w)
def pin(im, c, lo, la, name, a=1.0, side="r", s=54, col=IVORY, r=11):
    if a < .01: return
    x, y, ok = P_(c, lo, la)
    if ok and -50 < x < 2610 and -50 < y < 1490: ring(im, x, y, r, col, a); text(im, x + (32 if side == "r" else -32), y - s * .66, name, "b", s, col, a, "l" if side == "r" else "r", shadow=2)
def mark(im, c, lo, la, big, small, a, dx=70, dy=-150, col=IVORY, size=92, an="l", ssize=46):
    """a thin line from the place to its number"""
    if a < .01: return
    x, y, ok = P_(c, lo, la); u = float(out(a)); L = np.zeros((H, W), np.uint8); cv2.line(L, (int(x * Q * 16), int(y * Q * 16)), (int((x + dx * u) * Q * 16), int((y + dy * u) * Q * 16)), 255, max(1, int(3 * Q)), cv2.LINE_AA, 4); blend(im, L, col, .9 * a); ring(im, x, y, 11, col, a); g = 16 if an == "l" else -16; X, Y = x + dx * u + g, y + dy * u; text(im, X, Y - size * .72, big, "d", size, col, a, an, shadow=2)
    if small: text(im, X, Y + size * .58, small, "b", ssize, IVORY, a, an, shadow=2)
def tone(a): return 255 * np.clip(a / 255, 0, 1) ** .66
def feats(n): return json.load(open(f"{ROOT}/assets/geo/{n}.geojson", encoding="utf8"))["features"]
@lru_cache(None)
def rings_(): return [np.array([v[:2] for v in r_], np.float64) for f in feats("ne_10m_land") for p in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]) for r_ in p]
def fill(R, B, w, h):
    m = np.zeros((h, w), np.uint8); q = np.array([w / (B[2] - B[0]), -h / (B[3] - B[1])]); P = [np.round((np.asarray(r, float) - (B[0], B[3])) * q * 16).clip(-2 ** 28, 2 ** 28).astype(np.int32) for r in R]; cv2.fillPoly(m, P, 255, cv2.LINE_AA, 4); return m.astype(np.float32) / 255
def fill(R, B, w, h):
    m = np.zeros((h, w), np.uint8); q = np.array([w / (B[2] - B[0]), -h / (B[3] - B[1])]); P = [np.round((np.asarray(r, float) - (B[0], B[3])) * q * 16).clip(-2 ** 28, 2 ** 28).astype(np.int32) for r in R]; cv2.fillPoly(m, P, 255, cv2.LINE_AA, 4); return m.astype(np.float32) / 255
def sky(c, w, h):
    j, i = np.mgrid[0:h, 0:w]; x = ((i + .5) / w * 2 - 1) * W / H - c.shift[0]; y = 1 - (j + .5) / h * 2 - c.shift[1]; d = c.f + c.t * (x[..., None] * c.r + y[..., None] * c.u); d /= np.linalg.norm(d, axis=-1, keepdims=True); b = d @ c.eye; q = b * b - (c.eye @ c.eye - 1); hit = (q > 0) & (b < 0); P = c.eye + d * (-b - np.sqrt(np.maximum(q, 0)))[..., None]; return np.degrees(np.arctan2(P[..., 1], P[..., 0])), np.degrees(np.arcsin(np.clip(P[..., 2], -1, 1))), np.where(hit, np.clip(-(P * d).sum(-1) * 5, 0, 1), 0).astype(np.float32)
def post(c, sat=1.12, con=.25):
    """a colour as it will look once the picture is developed, so that the key and the map agree"""
    c = lin(c) * 1.06; c = c * (2.51 * c + .03) / (c * (2.43 * c + .59) + .14); l = c @ (.3, .6, .1); c = l + (c - l) * sat; c = c + (c * c * (3 - 2 * c) - c) * con; return tuple(255 * np.clip(c, 0, 1) ** (1 / 2.2))
def steps(v, T, C):
    """flat colours with a clean edge one pixel wide, and a fine light line where the step is"""
    gy, gx = np.gradient(v); s = np.maximum(np.hypot(gx, gy), 1e-5); o = np.empty(v.shape + (3,), np.float32); o[:] = C[0]; e = np.zeros_like(v)
    for th, c in zip(T, C[1:]): d = (v - th) / s; w = np.clip(d / 1.4 + .5, 0, 1)[..., None]; o = o * (1 - w) + np.array(c, np.float32) * w; e = np.maximum(e, np.exp(-(d / 1.1) ** 2))
    return o, e
def scrim(im, top=0, left=0, bottom=0, a=.75):
    """the edge of the picture sinks a little under the words"""
    C = np.array((5, 18, 44), np.float32)
    if top: n = int(top * Q); g = ease(1 - np.linspace(0, 1, n))[:, None, None] * a; im[:n] = (im[:n] * (1 - g) + C * g).astype(np.uint8)
    if bottom: n = int(bottom * Q); g = ease(np.linspace(0, 1, n))[:, None, None] * a; im[-n:] = (im[-n:] * (1 - g) + C * g).astype(np.uint8)
    if left: n = int(left * Q); g = ease(1 - np.linspace(0, 1, n))[None, :, None] * a; im[:, :n] = (im[:, :n] * (1 - g) + C * g).astype(np.uint8)
def melt(t, L, d=.5):
    """L: (time, picture) in order; each melts into the next. Same ground, same camera: only the paint changes"""
    i = max([0] + [k for k in range(len(L)) if t >= L[k][0]]); u = float(ease((t - L[i][0]) / d)) if i else 1.0; b = L[i][1]()
    return b if u >= 1 else np.clip(L[i - 1][1]().astype(np.float32) * (1 - u) + b * u + .5, 0, 255).astype(np.uint8)
def stroke(im, P, col, w, a=1.0):
    if a < .01 or len(P) < 2: return
    m = np.zeros((H, W), np.uint8); cv2.polylines(m, [np.round(np.asarray(P) * Q * 16).astype(np.int32)], False, 255, max(1, int(round(w * Q))), cv2.LINE_AA, 4); blend(im, m, col, a)
def upto(P, x): P = np.asarray(P, float); return P if x >= P[-1, 0] else np.concatenate([P[P[:, 0] <= x], [[x, np.interp(x, P[:, 0], P[:, 1])]]])
def glows(im, L, r=13):
    """lines with light round them: (points, colour, width, strength)"""
    q = np.zeros((H // 4, W // 4, 3), np.float32); any_ = False
    for P, col, w, a in L:
        if a > .01 and len(P) > 1: m = np.zeros((H // 4, W // 4), np.uint8); cv2.polylines(m, [np.round(np.asarray(P) * Q * 4).astype(np.int32)], False, 255, max(1, int(round(w * Q / 2.4))), cv2.LINE_AA, 4); c_ = m[..., None] / 255.0 * np.array(col, np.float32) * a; q = np.where(m[..., None] > 0, q * (1 - m[..., None] / 255.0 * a) + c_, q) if w > 5 else q + c_ * .035; any_ = True
    if any_: q = cv2.resize(cv2.GaussianBlur(q, (0, 0), r * Q / 4) + cv2.GaussianBlur(q, (0, 0), 3 * r * Q / 4) * .8, (W, H)); np.clip(im + q, 0, 255, out=q); im[:] = q.astype(np.uint8)
    for P, col, w, a in L: stroke(im, P, tuple(np.array(col) * .55 + 255 * .45), w, a)
def write(file, a, b):
    import imageio_ffmpeg; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-g", "300", "-bf", "2", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", file], stdin=subprocess.PIPE)
    for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes()); k % 60 or print(k, flush=True)
    p.stdin.close(); assert p.wait() == 0
