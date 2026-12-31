"""Loads one fetched run: D = Run("2026122800"). Arrays are (member, step, lat, lon); member 0 is the main run."""
import glob, os, json, numpy as np
BIG, BOX = (-50.0, 28.0, 45.0, 75.0), (-25.0, 34.0, 35.0, 66.0)       # W S E N, as the map wants it
SC = dict(msl=(.1, 1000), t850=(.1, 0), z500=(.5, 5500), tp=(.1, 0), sf=(.1, 0), t2=(.25, 0), fg=(.25, 0))
CITY = dict(London=(51.5, -.12), Bristol=(51.45, -2.59), Cardiff=(51.48, -3.18), Plymouth=(50.37, -4.14), Norwich=(52.63, 1.3), Birmingham=(52.48, -1.9), Manchester=(53.48, -2.24), Leeds=(53.8, -1.55), Newcastle=(54.97, -1.61), Edinburgh=(55.95, -3.19), Glasgow=(55.86, -4.25), Aberdeen=(57.15, -2.1), Inverness=(57.48, -4.22), Belfast=(54.6, -5.93), Dublin=(53.35, -6.26),
            Paris=(48.86, 2.35), Berlin=(52.52, 13.4), Madrid=(40.4, -3.7), Rome=(41.9, 12.5), Vienna=(48.2, 16.37), Oslo=(59.9, 10.75), Stockholm=(59.33, 18.07), Reykjavik=(64.15, -21.94), Lisbon=(38.7, -9.14), Athens=(37.98, 23.73), Amsterdam=(52.37, 4.9), Copenhagen=(55.68, 12.57), Prague=(50.08, 14.44), Warsaw=(52.23, 21.01), Zurich=(47.37, 8.54), Barcelona=(41.39, 2.17), Budapest=(47.5, 19.04), Belmullet=(54.2, -10.0), Stornoway=(58.2, -6.4), Anglesey=(53.3, -4.5),
            Swindon=(51.56, -1.78), Oxford=(51.75, -1.25), Reading=(51.45, -.97), Brecon=(51.9, -3.4), Scilly=(49.92, -6.3), Luton=(51.88, -.42), Dover=(51.13, 1.31), Portland=(50.55, -2.45), Cambridge=(52.2, .12), Swansea=(51.62, -3.94), Kilkenny=(52.65, -7.25))
class Run:
    def __init__(s, run, d=None):
        d = d or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cache", "n10", f"r{run}"); s.t0 = np.datetime64(f"{run[:4]}-{run[4:6]}-{run[6:8]}T{run[8:]}"); s.run = run; F = sorted(glob.glob(f"{d}/e???.npz")); s.st = np.array([int(f[-7:-4]) for f in F]); s.f = {}; s.F = F; s.d = d
    def get(s, n):
        """(steps used, array)"""
        if n not in s.f:
            k, of = SC[n]; S, A, j = [], None, 0; ty = np.float32 if n in ("msl", "z500", "t850") else np.float16      # half size: its rounding (0.06 at most) is finer than the files' own steps
            for f, h in zip(s.F, s.st):
                z = np.load(f)
                if n in z.files: x = z[n].astype(np.float32) * k + of; hv = z[n + "_have"]; assert hv.all(), (f, n, np.where(~hv)[0])
                elif n in ("tp", "sf", "fg") and h == 0: x = np.zeros((51, 129, 241), np.float32)
                else: continue
                if A is None: A = np.empty((51, len(s.F), *x.shape[1:]), ty)
                A[:, j] = x; S.append(h); j += 1
            s.f[n] = (np.array(S), A[:, :j])
        return s.f[n]
    def step(s, iso): return int((np.datetime64(iso) - s.t0) / np.timedelta64(1, "h"))
    def at(s, n, iso): S, A = s.get(n); return A[:, int(np.where(S == s.step(iso))[0][0])]
    def total(s, n, a, b): return s.at(n, b) - s.at(n, a)
    def city(s, n, c):
        """(steps, member x step) at a town, between the grid points"""
        S, A = s.get(n); la, lo = CITY[c]; y, x = (66 - la) * 4, (lo + 25) * 4; i, j = int(y), int(x); v, u = y - i, x - j; return S, A[:, :, i, j] * (1 - v) * (1 - u) + A[:, :, i + 1, j] * v * (1 - u) + A[:, :, i, j + 1] * (1 - v) * u + A[:, :, i + 1, j + 1] * v * u
    def model(s, n):
        """hres, aifs, gfs, ukmo: dict of steps and fields. hres comes back in the ensemble's boxes too"""
        z = np.load(f"{s.d}/{n}_{s.run}.npz"); R = {k: z[k] for k in z.files}
        if n == "hres": j = lambda x: x.astype(np.float32) * .1; R = dict(steps=R["steps"], msl=(j(R["msl"]) + 1000)[:, 20:209:2, 100:481:2], tp=j(R["tp"])[:, 56:185, 200:441], sf=j(R["sf"])[:, 56:185, 200:441], t2=j(R["t2"])[:, 56:185, 200:441])
        return R
def newest(): return sorted(os.path.basename(x)[1:] for x in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cache", "n10", "r20????????")) if os.path.exists(f"{x}/e240.npz"))[-1]
def land(iso=None):
    """masks on the 0.25 grid: gb+ni, england, wales, scotland, ni, and all land"""
    import cv2; r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "geo"); q = 8; o = {}
    def draw(gs): m = np.zeros((129 * q, 241 * q), np.uint8); [cv2.fillPoly(m, [np.round((np.array([v[:2] for v in R], float) - (-25, 66)) * (4 * q, -4 * q) + q / 2).astype(np.int32) for R in p], 255) for p in gs]; return cv2.resize(m, (241, 129), interpolation=cv2.INTER_AREA) > 100
    P = lambda g: [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    for f in json.load(open(f"{r}/uk_units.geojson", encoding="utf8"))["features"]: o[next(v for k, v in f["properties"].items() if isinstance(v, str) and v in ("England", "Wales", "Scotland", "Northern Ireland") or k.lower() in ("name", "geounit"))] = draw(P(f["geometry"]))
    o["all"] = draw([p for f in json.load(open(f"{r}/ne_50m_land.geojson"))["features"] for p in P(f["geometry"])]); return o
