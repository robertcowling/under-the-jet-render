"""Warm Sector's type on a finished picture: Gloock for titles and numbers, Inter for labels. Sizes are for a 1440-high frame and scale with it."""
import os, functools, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts"); IVORY, SAND, GOLD, ICE, ROSE = (250, 244, 232), (214, 206, 192), (255, 200, 98), (150, 214, 255), (255, 110, 96)
def ease(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)
def out(x): return 1 - (1 - np.clip(x, 0, 1)) ** 4
def fade(t, a, b=1e9, i=.5, o=.4): return float(ease((t - a) / i) * (1 - ease((t - b) / o)))
@functools.lru_cache(None)
def font(k, s): return ImageFont.truetype(f"{A}/{dict(d='Gloock-Regular', s='Inter-Regular', b='Inter-Bold')[k]}.ttf", s)
@functools.lru_cache(900)
def glyph(txt, k, s, track):
    f = font(k, s); p = int(s * .5) + 6; sg = txt[0] if k == "d" and txt[0] in "−+" else ""; txt = txt[len(sg):]; o = int(s * .52) if sg else 0; w = o + int(f.getlength(txt) + track * len(txt)) + 2 * p; h = int(s * 1.35) + 2 * p; m = Image.new("L", (w, h)); d = ImageDraw.Draw(m)
    if track:
        x = p
        for c in txt: d.text((x, p), c, 255, f); x += f.getlength(c) + track
    else: d.text((p + o, p), txt, 255, f)
    if sg:                                                    # Gloock's own minus is a hairline: draw one that can be read
        L, T_ = s * .40, s * .075; y = p + s * .66; x = p + s * .02; d.rectangle((x, y - T_ / 2, x + L, y + T_ / 2), 255)
        if sg == "+": d.rectangle((x + L / 2 - T_ / 2, y - L / 2, x + L / 2 + T_ / 2, y + L / 2), 255)
    a = np.asarray(m, np.float32) / 255; b = cv2.GaussianBlur(a, (0, 0), max(s * .16, 5)); return a, np.clip(b * 1.5, 0, 1) * .62, p, w - 2 * p
def width(txt, k, s, track=0): return glyph(txt, k, s, track)[3]
def text(im, x, y, txt, k="s", s=36, col=IVORY, a=1.0, an="l", track=0, dy=0.0, shadow=1.0, clip=None):
    """x, y: top of the letters, 1440-high units"""
    if a <= .004 or not txt: return
    q = im.shape[0] / 1440; g, sh, p, w = glyph(txt, k, max(int(round(s * q)), 6), track * q); X = x * q - p - (w if an == "r" else w / 2 if an == "m" else 0); Y = (y + dy) * q - p; i, j = int(np.floor(Y)), int(np.floor(X)); fy, fx = Y - i, X - j
    if fx > .03 or fy > .03: M_ = np.float32([[1, 0, fx], [0, 1, fy]]); g = cv2.warpAffine(g, M_, g.shape[::-1]); 
    h_, w_ = g.shape; y0, y1, x0, x1 = max(i, 0), min(i + h_, im.shape[0]), max(j, 0), min(j + w_, im.shape[1])
    if y1 <= y0 or x1 <= x0: return
    c = np.s_[y0 - i:y1 - i, x0 - j:x1 - j]; r = im[y0:y1, x0:x1].astype(np.float32); r *= 1 - (sh[c] * a * shadow)[..., None]; k_ = (g[c] * a)[..., None]; im[y0:y1, x0:x1] = np.clip(r * (1 - k_) + np.array(col, np.float32) * k_, 0, 255).astype(np.uint8)
def rise(im, t, t0, t1, x, y, txt, k="d", s=120, col=IVORY, an="l", track=0, by=26):
    """comes up softly, leaves softly"""
    a = fade(t, t0, t1, .6, .35); text(im, x, y, txt, k, s, col, a, an, track, dy=by * (1 - float(out((t - t0) / .9))))
def credit(im, txt, a=1.0): text(im, 72, 1362, "Under the Jet", "d", 30, IVORY, .92 * a); text(im, 72 + 222, 1370, txt, "s", 23, SAND, .85 * a)
