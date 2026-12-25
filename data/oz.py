"""Open weather data for the Australian film. python data/oz.py NAME -> out/"""
import bz2, csv, gzip, io, json, os, struct, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime as D, timedelta as T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv, ARG = [sys.argv[0], "none"], sys.argv[1]
import urllib.request
O = "out"; os.makedirs(O, exist_ok=True)
def get(u, h={}, n=4, to=180):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", **h}), timeout=to).read()
        except Exception as e:
            if k == n - 1: print("missing", u[-110:], e, flush=True)
            time.sleep(2 + 3 * k)
def steps(a, b, m):
    a, b = D.fromisoformat(a), D.fromisoformat(b); o = []
    while a <= b: o.append(a); a += T(minutes=m)
    return o
# Himawari-9 infrared window (band 13) -> brightness temperature on 100..170 E, 2..-48, 0.03 degrees
def nav():
    lo, la = np.meshgrid(np.arange(100, 170, .03), np.arange(2, -48, -.03)); r = np.radians; l = r(lo - 140.7); p = np.arctan(.993305616 * np.tan(r(la))); Rn = 6356.7523 / np.sqrt(1 - .00669438003 * np.cos(p) ** 2); r1 = 42164 - Rn * np.cos(p) * np.cos(l); r2 = -Rn * np.cos(p) * np.sin(l); r3 = Rn * np.sin(p); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2); x = np.degrees(np.arctan(-r2 / r1)); y = np.degrees(np.arcsin(-r3 / rn))
    return (2750.5 + x * 20466275 / 65536 - 1).astype(np.float32), (2750.5 + y * 20466275 / 65536 - 1).astype(np.float32)
def seg(t, s):
    z = get(f"https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H09_{t:%Y%m%d_%H%M}_B13_FLDK_R20_S{s:02d}10.DAT.bz2", n=3); d = bz2.decompress(z); n = struct.unpack_from("<I", d, 70)[0]; o = 0
    for b in range(1, 5): o += struct.unpack_from("<H", d, o + 1)[0]
    _, _, _, wl, _, _, _, g, c = struct.unpack_from("<BHHdHHHdd", d, o); a = np.frombuffer(d, "<u2", offset=n).reshape(550, 5500).astype(np.float32); bad = a >= 65534; R = np.clip(a * g + c, 1e-3, None); w = wl * 1e-6; h, cc, k = 6.62607e-34, 2.99792e8, 1.38065e-23; K = h * cc / (k * w) / np.log(2 * h * cc ** 2 / (w ** 5 * R * 1e6) + 1); K[bad] = 300; return K
def hima(n, a, b, m):
    import cv2
    X, Y = nav(); os.makedirs(f"{O}/{n}", exist_ok=True)
    def one(t):
        try: A = np.concatenate([seg(t, s) for s in (5, 6, 7, 8, 9)]); z = cv2.remap(A, X, Y - 2200, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); cv2.imwrite(f"{O}/{n}/h_{t:%m%d%H%M}.jpg", np.clip((310 - z) / 130 * 255, 0, 255).astype(np.uint8), [1, 92]); return 1
        except Exception as e: print(t, repr(e)[:100], flush=True); return 0
    ts = steps(a, b, m)
    with ThreadPoolExecutor(6) as x: print(n, sum(x.map(one, ts)), "of", len(ts))
def daily():
    st = {}
    for l in get("https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt").decode().splitlines():
        if l[:3] == "ASN": st[l[:11]] = (l[41:71].strip(), float(l[12:20]), float(l[21:30]), float(l[31:37]))
    z = get("https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/2026.csv.gz", to=900); N = {}; V = {"PRCP": 0, "TMAX": 1, "TMIN": 2}; R = []
    for r in csv.reader(io.TextIOWrapper(gzip.open(io.BytesIO(z)))):
        if r[0] in st and r[2] in V and not r[5]: R.append((N.setdefault(r[0], len(N)), V[r[2]], (D.strptime(r[1], "%Y%m%d") - D(2026, 1, 1)).days, float(r[3]) / 10))
    A = np.full((len(N), 3, 366), np.nan, np.float32)
    for i, v, d, x in R: A[i, v, d] = x
    np.savez_compressed(f"{O}/daily.npz", a=A.astype(np.float16)); json.dump([[k, *st[k]] for k in N], open(f"{O}/daily.json", "w")); print(A.shape, [int(np.isfinite(A[:, v]).any(1).sum()) for v in range(3)], "last day", int(np.where(np.isfinite(A).any((0, 1)))[0].max()), "TMAX top", np.sort(np.nan_to_num(A[:, 1]).ravel())[-8:])
def hourly():
    import pandas as pd
    B = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"; L = [r for r in csv.DictReader(io.StringIO(get(f"{B}/doc/ghcnh-station-list.csv").decode("utf8", "replace"))) if r["GHCN_ID"][:2] == "AS" and -45 < float(r["LATITUDE"]) < -9 and 112 < float(r["LONGITUDE"]) < 155]; t0 = np.datetime64("2026-01-01T00:00"); S = []; A = []; V = ["temperature", "wind_gust"]
    def one(r):
        d = get(f"{B}/access/by-year/2026/parquet/GHCNh_{r['GHCN_ID']}_2026.parquet", n=1)
        if not d or d[:4] != b"PAR1": return
        f = pd.read_parquet(io.BytesIO(d)); c = {k.lower(): k for k in f.columns}; h = (pd.to_datetime(f[c["date"]], errors="coerce").values.astype("datetime64[m]") - t0).astype(float) / 60; i = np.round(np.nan_to_num(h, nan=-1)).astype(int); a = np.full((2, 8760), np.nan, np.float32)
        for k, v in enumerate(V):
            if v in c:
                x = pd.to_numeric(f[c[v]], errors="coerce").values.astype(float); q = c.get(v + "_quality_code"); ok = np.isfinite(x) & (i >= 0) & (i < 8760)
                if q: ok &= ~f[q].astype(str).str.strip().isin(["2", "3", "6", "7"]).values
                for j, z in zip(i[ok], x[ok]): a[k, j] = np.fmax(a[k, j], z)
        return r, a
    with ThreadPoolExecutor(8) as x:
        for q in x.map(one, L):
            if q and np.isfinite(q[1][0]).sum() > 200: S.append([q[0]["GHCN_ID"], q[0]["NAME"], float(q[0]["LATITUDE"]), float(q[0]["LONGITUDE"])]); A.append(q[1].astype(np.float16))
    np.savez_compressed(f"{O}/hourly.npz", a=np.array(A)); json.dump(S, open(f"{O}/hourly.json", "w")); A = np.array(A).astype(np.float32); o = np.argsort(-np.nan_to_num(np.nanmax(A[:, 0], 1)))[:15]; print(len(S), "of", len(L), [(S[k][1], float(np.nanmax(A[k, 0]))) for k in o])
def wind():
    import eccodes as e
    ts = [D(2026, 2, 14) + T(hours=6 * k) for k in range(4 * 44)]; out = [None] * len(ts); Q = (":UGRD:850 mb:", ":VGRD:850 mb:", ":UGRD:250 mb:", ":VGRD:250 mb:", ":PRMSL:mean sea level:")
    def one(i):
        t = ts[i]; b = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f000"; L = (get(b + ".idx") or b"").decode().splitlines(); r = []
        for q in Q:
            k = next((k for k, l in enumerate(L) if q in l), None)
            if k is None: return
            a, z = int(L[k].split(":")[1]), int(L[k + 1].split(":")[1]) - 1; g = e.codes_new_from_message(get(b, {"Range": f"bytes={a}-{z}"})); v = e.codes_get_values(g).reshape(721, 1440); e.codes_release(g); v = v[340:561:2, 360:721:2]; r.append(v / 100 - 1000 if "PRMSL" in q else v)
        out[i] = np.array(r, np.float16)
    with ThreadPoolExecutor(6) as x: list(x.map(one, range(len(ts))))
    ok = [i for i, o in enumerate(out) if o is not None]; np.savez_compressed(f"{O}/wind.npz", f=np.array([out[i] for i in ok]), t=np.array([f"{ts[i]:%Y-%m-%dT%H}" for i in ok]), lat=np.arange(5, -50.1, -.5), lon=np.arange(90, 180.1, .5)); print(len(ok), "of", len(ts))
def lake():
    """the lake and its rivers on every day of the year, three satellites; a clear day is chosen later"""
    from PIL import Image
    os.makedirs(f"{O}/lake", exist_ok=True); L = ["MODIS_Terra_CorrectedReflectance_TrueColor", "MODIS_Aqua_CorrectedReflectance_TrueColor", "VIIRS_NOAA20_CorrectedReflectance_TrueColor"]; q = [(D(2026, 1, 1) + T(days=d), i) for d in range(357) for i in range(3)]
    def one(p):
        t, i = p; d = get(f"https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot&LAYERS={L[i]}&CRS=EPSG:4326&TIME={t:%Y-%m-%d}&BBOX=-30.6,135.4,-26.4,141.0&FORMAT=image/jpeg&WIDTH=1600&HEIGHT=1200", n=3)
        try: Image.open(io.BytesIO(d)).convert("RGB").save(f"{O}/lake/{t:%m%d}_{i}.jpg", quality=88); return 1
        except Exception: return 0
    with ThreadPoolExecutor(6) as x: print("lake", sum(x.map(one, q)), "of", len(q))
def full(n, a, b, box):
    """every real ten-minute picture, cut to a box (west, south, east, north), as small webp files"""
    import cv2
    X, Y = nav(); w, so, e, no = box; c = np.s_[int(round((2 - no) / .03)):int(round((2 - so) / .03)), int(round((w - 100) / .03)):int(round((e - 100) / .03))]; os.makedirs(f"{O}/{n[:-1]}", exist_ok=True)
    def one(t):
        try: A = np.concatenate([seg(t, s) for s in (5, 6, 7, 8, 9)]); z = cv2.remap(A, X[c], Y[c] - 2200, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); cv2.imwrite(f"{O}/{n[:-1]}/h_{t:%m%d%H%M}.webp", cv2.cvtColor(np.clip((310 - z) / 130 * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_WEBP_QUALITY, 80]); return 1
        except Exception as e: print(t, repr(e)[:100], flush=True); return 0
    ts = steps(a, b, 10)
    with ThreadPoolExecutor(8) as x: print(n, sum(x.map(one, ts)), "of", len(ts))
N, R, Q = (104, -37, 164, 1), (108, -40, 158, -2), (112, -48, 162, -22)
{"daily": daily, "hourly": hourly, "wind": wind, "lake": lake, "n10a": lambda: full("n10a", "2026-03-17T06:00", "2026-03-20T19:50", N), "n10b": lambda: full("n10b", "2026-03-20T20:00", "2026-03-24T09:50", N), "n10c": lambda: full("n10c", "2026-03-24T10:00", "2026-03-28T00:00", N), "r10a": lambda: full("r10a", "2026-02-21T18:00", "2026-02-24T11:50", R), "r10b": lambda: full("r10b", "2026-02-24T12:00", "2026-02-27T12:00", R), "r10c": lambda: full("r10c", "2026-02-27T12:10", "2026-02-28T04:00", R), "d10b": lambda: full("d10b", "2026-12-24T12:10", "2026-12-25T08:00", Q), "d10a": lambda: full("d10a", "2026-12-21T00:00", "2026-12-24T12:00", Q)}[ARG]()
