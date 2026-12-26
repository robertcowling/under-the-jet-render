"""Air as light: particles carried through a real, changing wind field; every frame can be asked for on its own."""
import numpy as np, cv2
from .gl import xyz
class Air:
    """f (time, 2, lat north first, lon) in m/s on a regular grid. n particles, life in frames, 'reach' = how many seconds of real wind pass each frame."""
    def __init__(s, u, v, lat, lon, times, clock, frames, n=5000, life=150, trail=36, reach=700., seed=1, box=None, weight=None, height=10., warm=60):
        s.g = (float(lat[0]), float(lat[0] - lat[1]), float(lon[0]), float(lon[1] - lon[0])); s.trail = trail; s.life = life; F = frames + trail + 1; r = np.random.default_rng(seed); box = box or (lon[0] + 2, lon[-1] - 2, lat[-1] + 2, lat[0] - 2); s.F = F
        off = r.integers(0, life, n); P = np.zeros((F, n, 2), np.float32); V = np.zeros((F, n), np.float32); A = np.zeros((F, n), np.float32)
        def field(k):
            h = clock(k - trail - 1); i = int(np.clip(np.searchsorted(times, h, "right") - 1, 0, len(times) - 2)); w = float(np.clip((h - times[i]) / (times[i + 1] - times[i]), 0, 1)); return u[i] * (1 - w) + u[i + 1] * w, v[i] * (1 - w) + v[i + 1] * w
        def samp(a, p):
            x = np.clip((p[:, 0] - s.g[2]) / s.g[3], 0, a.shape[1] - 1.001); y = np.clip((s.g[0] - p[:, 1]) / s.g[1], 0, a.shape[0] - 1.001); i, j = y.astype(int), x.astype(int); x, y = x - j, y - i; return ((a[i, j] * (1 - x) + a[i, j + 1] * x) * (1 - y) + (a[i + 1, j] * (1 - x) + a[i + 1, j + 1] * x) * y).astype(np.float32)
        def spawn(m, U, W):
            """more birds where the wind is stronger"""
            c = np.stack([r.uniform(box[0], box[1], m * 6), np.degrees(np.arcsin(r.uniform(np.sin(np.radians(box[2])), np.sin(np.radians(box[3])), m * 6)))], 1).astype(np.float32); sp = np.hypot(samp(U, c), samp(W, c)); k = r.uniform(0, 1, len(c)) < np.clip((sp / 62.) ** 2, .035, 1); c = np.concatenate([c[k], c[~k]]); return c[:m]
        U, W = field(0); p = spawn(n, U, W); K = 9.0e-6
        for k in range(F):
            U, W = field(k); age = (k + off) % life; new = np.where(age == 0)[0]
            if len(new): p[new] = spawn(len(new), U, W)
            a, b = samp(U, p), samp(W, p); P[k] = p; V[k] = np.hypot(a, b); A[k] = np.minimum(1, np.minimum(age, life - 1 - age) / (life * .16)); q = p + np.stack([a / np.cos(np.radians(np.clip(p[:, 1], -80, 80))), b], 1) * reach * K * .5; a, b = samp(U, q), samp(W, q); p = p + np.stack([a / np.cos(np.radians(np.clip(q[:, 1], -80, 80))), b], 1) * reach * K
        s.P, s.V, s.A, s.age, s.h = P, V, A, (np.arange(F)[:, None] + off) % life, height
    def draw(s, g, c, k, ramp, gain=1.0, width=.0022, floor=16., full=70.):
        """trails of the last frames, head brightest"""
        k = int(k) + s.trail + 1; T = s.trail; i = np.arange(k - T, k + 1); X = xyz(s.P[i, :, 0], s.P[i, :, 1], s.h); ok = (s.age[i[1:]] > s.age[i[:-1]]); f = (np.arange(T + 1) / T)[:, None]; v = s.V[i]; q = np.clip((v - floor) / (full - floor), 0, 1); a = (f ** 1.7) * s.A[i] * (q ** 1.35 + .015) * gain; col = ramp(q); C = np.concatenate([col, a[..., None]], -1).astype(np.float32); w = width * (.35 + .65 * f) * (.55 + .9 * q)
        m = ok & (a[1:] > .004); g.strips(c, X[:-1][m], X[1:][m], C[:-1][m], C[1:][m], w[:-1][m], w[1:][m])
def ramp(stops):
    x = np.linspace(0, 1, len(stops)); c = (np.array(stops, float) / 255) ** 2.2; return lambda q: np.stack([np.interp(q, x, c[:, i]) for i in range(3)], -1)
JET = ramp([(40, 90, 220), (60, 170, 255), (170, 235, 255), (255, 236, 190), (255, 150, 90), (255, 70, 110)])
