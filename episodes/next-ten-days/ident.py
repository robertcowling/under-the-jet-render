"""The Weather Wrapped ident: the logo's globe comes up over the last map, the ribbon of wind wraps itself round it, then the name.
over(im, s, left): im is the map underneath, s the seconds since the ident began, left the seconds of film still to come. The sides stay free, beside the globe, for two clickable films.
python ident.py FILMDIR   writes voice/fx.wav, its three soft bells, for utj.sound (needs ident_at in timing.json: see start())"""
import json, os, sys, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CX, CY, RAD, LAND = 1280, 500, 330, 2.55      # the ribbon meets the far side at LAND seconds
def start(TM):
    """it begins as the voice says "that's your next ten days, wrapped" """
    b = TM["beats"][-1]; w = [x for x in b["words"] if x[2].lower().strip(".,?!") in ("that's", "thats")]; return (w[-1][0] if w else b["end"] - 1.5) - .1
_A = {}
def _load(q):
    if not _A:
        d = next(p for p in (f"{HERE}/../../brand/weather-wrapped/ident/", os.environ.get("N10_BASE", "") + "/ident_") if os.path.exists(p + "globe.png")); n = int(round(1024 * RAD * q / 390)); g, r = [cv2.resize(cv2.imread(f"{d}{f}.png", -1), (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., [2, 1, 0, 3]] for f in ("globe", "ribbon")]; g[..., 3:] /= 255; r[..., 3:] /= 255; k = n / 1024
        _A.update(n=n, g=g, r=r, sh=np.clip(cv2.GaussianBlur(np.roll(r[..., 3], int(8 * k), 0), (0, 0), 14 * k) * 1.2, 0, 1) * .7, gl=cv2.GaussianBlur(r[..., :3] * r[..., 3:], (0, 0), 20 * k) * .55, x=np.linspace(-1.313, 1.313, n, dtype=np.float32)[None])
    return _A
def over(im, s, left, text, rise, fade, ease):
    h, w = im.shape[:2]; q = h / 1440; A = _load(q); d = float(ease(s / 1.5)); sm = cv2.resize(im, (w // 8, h // 8), interpolation=cv2.INTER_AREA); bg = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 1 + 9 * d * q), (w, h), interpolation=cv2.INTER_CUBIC); f = im.astype(np.float32); f += (bg * .17 + np.array((4, 9, 24), np.float32) - f) * d
    a = float(ease((s - .35) / 1.2)); p = -1.1 + 2.3 * float(ease((s - .7) / (LAND - .7))); x = A["x"]; on = np.clip((p - x) / .10, 0, 1); on = (on * on * (3 - 2 * on))[..., None]; tip = np.exp(-((x - p + .04) / .07) ** 2)[..., None] * np.clip((1.1 - p) / .2, 0, 1); wave = sum(np.exp(-((x - (((s - 1.2) * .42 + j * 1.5) % 3.0 - 1.5)) / .20) ** 2) for j in (0, 1))[..., None] * .30
    g = A["g"][..., :3] * (1 - A["sh"][..., None] * on); c = A["r"][..., 3:] * on; rb = A["r"][..., :3]; rb = rb + (255 - rb) * np.clip(wave + tip * .8, 0, .85); C = g * (1 - c) + rb * c + A["gl"] * on * (1 + 1.6 * wave); al = np.maximum(A["g"][..., 3:], c) * a
    z = .93 + .07 * (1 - (1 - min(s / 3.2, 1)) ** 3) + .0035 * max(s - 1, 0); n = A["n"]; M = np.float32([[z, 0, CX * q - z * n / 2], [0, z, CY * q - z * n / 2]]); y0, y1, x0, x1 = 0, int((CY + RAD * 1.45) * q), int((CX - RAD * 1.45) * q), int((CX + RAD * 1.45) * q); M[:, 2] -= (x0, y0); sz = (x1 - x0, y1 - y0); C, al = cv2.warpAffine(C * al, M, sz, flags=cv2.INTER_LINEAR), cv2.warpAffine(al, M, sz, flags=cv2.INTER_LINEAR)[..., None]; f[y0:y1, x0:x1] = f[y0:y1, x0:x1] * (1 - al) + C
    f = np.clip(f, 0, 255).astype(np.uint8); rise(f, s, 1.75, 1e9, CX, 905, "Weather Wrapped", "d", 190, an="m"); rise(f, s, 2.35, 1e9, CX, 1165, "Weather, beautifully explained", "s", 54, (214, 206, 192), an="m", by=12); e = float(ease((.95 - left) / .85)); return (f * (1 - e)).astype(np.uint8) if e > 0 else f
def bells(film):
    from scipy.io import wavfile; from scipy.signal import fftconvolve
    T = json.load(open(f"{film}/timing.json", encoding="utf8")); SR = 48000; n = int(T["duration"] * SR); y = np.zeros((n + 6 * SR, 2)); a = start(T); r = np.random.default_rng(7)
    for at, note, lev, pan in ((1.0, 62, .8, .35), (1.55, 69, .7, .62), (2.1, 74, .75, .42), (LAND + .1, 78, .8, .56), (LAND + .1, 50, 1.0, .5)):
        t = np.arange(int(5 * SR)) / SR; f = 440 * 2 ** ((note - 69) / 12); x = sum(np.sin(2 * np.pi * f * m * t) * v * np.exp(-t * k) for m, v, k in ((1, 1, 1.1), (2, .32, 1.9), (3.01, .10, 3.2))) * np.clip(t / .012, 0, 1) * lev; i = int((a + at) * SR); e = min(len(y), i + len(x)); y[i:e] += np.outer(x[:e - i], (np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2)))
    t = np.arange(int(2.6 * SR)) / SR; ir = r.normal(size=(len(t), 2)) * np.exp(-t * 2.2)[:, None]; ir = np.stack([np.convolve(ir[:, c], np.ones(9) / 9, "same") for c in (0, 1)], 1); wet = np.stack([fftconvolve(y[:, c], ir[:, c])[:len(y)] for c in (0, 1)], 1); y = y / np.abs(y).max() + .5 * wet / np.abs(wet).max(); y = y[:n] * np.clip((T["duration"] - np.arange(n) / SR) / 1.2, 0, 1)[:, None]; wavfile.write(f"{film}/voice/fx.wav", SR, (y / np.abs(y).max() * .15 * 32767).astype(np.int16)); print("bells from", round(a + 1, 2), "s")
if __name__ == "__main__": bells(sys.argv[1])
