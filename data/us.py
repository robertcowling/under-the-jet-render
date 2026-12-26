"""Open weather data for the American film. python data/us.py NAME -> out/"""
import csv, io, json, os, re, sys, time, urllib.request, numpy as np
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime as D, timedelta as T
O = "out"; os.makedirs(O, exist_ok=True); ARG = sys.argv[1]
def get(u, h={}, n=4, to=240):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", **h}), timeout=to).read()
        except Exception as e:
            if k == n - 1: print("missing", u[-110:], repr(e)[:80], flush=True)
            time.sleep(2 + 3 * k)
def listing(sat, prod, t, pre=""):
    b = f"https://noaa-goes{sat}.s3.amazonaws.com/"; s = get(f"{b}?list-type=2&prefix={prod}/{t:%Y}/{t:%j}/{t:%H}/OR_{prod}{pre}") or b""; return [(D.strptime(re.search(r"_s(\d{13})", k).group(1), "%Y%j%H%M%S"), b + k) for k in re.findall(r"<Key>([^<]+)", s.decode())]
def abi(sat, sec, ch, a, b, box, q, name, every=0):
    """real pictures from GOES, one file each, on a longitude and latitude grid (box west, south, east, north; q degrees a pixel)"""
    import cv2, h5py
    prod = "ABI-L2-CMIP" + sec[0]; pre = ("" if len(sec) == 1 else sec[1]) + f"-M6C{ch:02d}"; a, b = D.fromisoformat(a), D.fromisoformat(b); hs = []; t = a.replace(minute=0)
    while t <= b: hs.append(t); t += T(hours=1)
    F = sorted(f for h in hs for f in listing(sat, prod, h, pre) if a <= f[0] <= b)
    if every: F = F[::every]
    lo, la = np.meshgrid(np.arange(box[0] + q / 2, box[2], q), np.arange(box[3] - q / 2, box[1], -q)); r = np.radians; p = np.arctan(.99330562 * np.tan(r(la))); rc = 6356.75231414 / np.sqrt(1 - .00669438 * np.cos(p) ** 2); os.makedirs(f"{O}/{name}", exist_ok=True)
    def one(f):
        try:
            d = h5py.File(io.BytesIO(get(f[1])), "r"); g = d["goes_imager_projection"].attrs; l0 = float(np.ravel(g["longitude_of_projection_origin"])[0]); l = r(lo - l0); sx = 42164.16 - rc * np.cos(p) * np.cos(l); sy = -rc * np.cos(p) * np.sin(l); sz = rc * np.sin(p); rn = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2); x = np.arcsin(-sy / rn); y = np.arctan(sz / sx)
            sc = lambda v: (float(np.ravel(d[v].attrs["scale_factor"])[0]), float(np.ravel(d[v].attrs["add_offset"])[0])); (xs, xo), (ys, yo), (cs, co) = sc("x"), sc("y"), sc("CMI"); x0, y0 = d["x"][0] * xs + xo, d["y"][0] * ys + yo; X = ((x - x0) / xs).astype(np.float32); Y = ((y - y0) / ys).astype(np.float32); H, W = d["CMI"].shape
            i0, i1, j0, j1 = max(0, int(Y.min()) - 3), min(H, int(Y.max()) + 4), max(0, int(X.min()) - 3), min(W, int(X.max()) + 4); c = d["CMI"][i0:i1, j0:j1]; bad = c == np.ravel(d["CMI"].attrs["_FillValue"])[0]; c = c.astype(np.float32) * cs + co; c[bad] = 300 if ch > 6 else 0
            step = float(np.hypot(np.diff(X[len(X) // 2]).mean(), 0)); c = cv2.GaussianBlur(c, (0, 0), .45 * step) if step > 1.6 else c; z = cv2.remap(c, X - j0, Y - i0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); z = (310 - z) / 130 * 255 if ch > 6 else np.sqrt(np.clip(z, 0, 1.15) / 1.15) * 255
            if bad.mean() > .02: print("gaps", f[0], round(float(bad.mean()), 3), flush=True)
            cv2.imwrite(f"{O}/{name}/{'h' if ch > 6 else 'v'}_{f[0]:%m%d%H%M%S}.webp", cv2.cvtColor(np.clip(z, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_WEBP_QUALITY, 78]); return 1
        except Exception as e: print(f[0], repr(e)[:140], flush=True); return 0
    with ThreadPoolExecutor(4) as x: print(name, ch, sum(x.map(one, F)), "of", len(F), lo.shape, flush=True)
US, EA, SE = (-128, 21, -64, 52), (-108, 24, -62, 52), (-104, 18, -70, 42)
def wind():
    import eccodes as e
    W = dict(jan=("2026-01-07T00", 4 * 21), jul=("2026-07-14T00", 4 * 12), oct=("2026-10-08T00", 4 * 8)); Q = (":UGRD:850 mb:", ":VGRD:850 mb:", ":UGRD:250 mb:", ":VGRD:250 mb:", ":PRMSL:mean sea level:", ":PWAT:", ":TMP:2 m above ground:")
    for n, (a, m) in W.items():
        ts = [D.fromisoformat(a) + T(hours=6 * k) for k in range(m)]; out = [None] * m
        def one(i):
            t = ts[i]; b = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f000"; L = (get(b + ".idx") or b"").decode().splitlines(); r = []
            for q in Q:
                k = next((k for k, l in enumerate(L) if q in l), None)
                if k is None: print("no", q, t); return
                p, z = int(L[k].split(":")[1]), int(L[k + 1].split(":")[1]) - 1; g = e.codes_new_from_message(get(b, {"Range": f"bytes={p}-{z}"})); v = e.codes_get_values(g).reshape(721, 1440); e.codes_release(g); v = np.concatenate([v[:, 720:], v[:, :720]], 1)[60:321:2, 160:761:2]; r.append(v / 100 - 1000 if "PRMSL" in q else v - 273.15 if "TMP" in q else v)
            out[i] = np.array(r, np.float16)
        with ThreadPoolExecutor(6) as x: list(x.map(one, range(m)))
        ok = [i for i, o in enumerate(out) if o is not None]; np.savez_compressed(f"{O}/{n}.npz", f=np.array([out[i] for i in ok]), t=np.array([f"{ts[i]:%Y-%m-%dT%H}" for i in ok]), lat=np.arange(75, 9.9, -.5), lon=np.arange(-140, 10.1, .5)); print(n, len(ok), "of", m)
def misc():
    import h5py
    for n, d in (("sep", [f"202609{k:02d}" for k in range(1, 31)]),):
        A = []
        for q in d:
            z = get(f"https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/{q[:6]}/oisst-avhrr-v02r01.{q}.nc")
            if z: v = h5py.File(io.BytesIO(z), "r")["anom"][0, 0].astype(np.float32); v[v < -900] = np.nan; A.append(v / 100)
        m = np.nanmean(A, 0)[::-1]; np.savez_compressed(f"{O}/sst_{n}.npz", a=m.astype(np.float16)); print("sst", len(A), m.shape, "Nino 3.4", float(np.nanmean(m[340:380, 760:960])))
    R = []
    for k in range(358):
        t = D(2026, 1, 1) + T(days=k); s = (get(f"https://www.spc.noaa.gov/climo/reports/{t:%y%m%d}_rpts_torn.csv", n=2) or b"").decode("utf8", "replace")
        for r in csv.reader(s.splitlines()[1:]):
            try: R.append((k, int(r[0]), float(r[5]), float(r[6]), r[4], r[7][:160]))
            except Exception: pass
    json.dump(R, open(f"{O}/torn.json", "w")); print(len(R), "tornado reports", {s: sum(r[4] == s for r in R) for s in ("IL", "TX", "MS", "AL", "KS")})
    S = lambda l, b, w, h, t="2016-01-01": get(f"https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot&LAYERS={l}&CRS=EPSG:4326&TIME={t}&BBOX={b[1]},{b[0]},{b[3]},{b[2]}&FORMAT=image/jpeg&WIDTH={w}&HEIGHT={h}")
    for n, b, w, h in (("us", (-135, 10, -55, 60), 6400, 4000), ("mw", (-96, 36, -80, 46), 4800, 3000), ("tx", (-102, 27, -94, 32), 4800, 3000), ("wide", (-180, -20, 10, 75), 6080, 3040), ("ny", (-76, 39, -70, 43), 3600, 2400)):
        for k, l, t in (("bm", "BlueMarble_NextGeneration", "2004-08-01"), ("nt", "VIIRS_Black_Marble", "2016-01-01")): z = S(l, b, w, h, t); open(f"{O}/{n}_{k}.jpg", "wb").write(z or b""); print(n, k, len(z or b""))
def usgs():
    """rivers and rain gauges in the Hill Country, every 15 minutes"""
    z = get("https://waterservices.usgs.gov/nwis/iv/?format=json&bBox=-100.2,29.4,-98.2,30.6&parameterCd=00065,00045,00060&startDT=2026-07-13T00:00Z&endDT=2026-07-19T00:00Z&siteStatus=all"); J = json.loads(z)["value"]["timeSeries"]; o = []
    for s in J:
        g = s["sourceInfo"]["geoLocation"]["geogLocation"]; v = [(q["dateTime"][:16] + q["dateTime"][-6:], float(q["value"])) for q in s["values"][0]["value"] if float(q["value"]) > -900]
        if v: o.append([s["sourceInfo"]["siteCode"][0]["value"], s["sourceInfo"]["siteName"], g["latitude"], g["longitude"], s["variable"]["variableCode"][0]["value"], v])
    json.dump(o, open(f"{O}/usgs.json", "w")); print(len(o), [(q[1], q[4], max(x[1] for x in q[5])) for q in o if q[4] == "00065"])
def iceland():
    from PIL import Image, ImageStat
    os.makedirs(f"{O}/iceland", exist_ok=True); ts = [D(2026, 10, 12, 12) + T(minutes=10 * k) for k in range(6 * 60)]
    def one(t):
        for k in range(4):
            d = get(f"https://view.eumetsat.int/geoserver/ows?service=WMS&request=GetMap&version=1.1.1&layers=mtg_fd:ir105_hrfi&styles=&format=image/jpeg&srs=EPSG:4326&bbox=-50,40,10,70&width=2000&height=1000&time={t:%Y-%m-%dT%H:%M:00Z}", n=2)
            try:
                im = Image.open(io.BytesIO(d)).convert("L")
                if ImageStat.Stat(im).stddev[0] > 2: im.convert("RGB").save(f"{O}/iceland/h_{t:%m%d%H%M%S}.webp", quality=80); return 1
            except Exception: pass
            time.sleep(3)
        return 0
    with ThreadPoolExecutor(4) as x: print("iceland", sum(x.map(one, ts)), "of", len(ts))
def hail():
    B = (-91.5, 38.6, -85.0, 43.0)
    for s in ("M1", "M2"): abi(19, s, 2, "2026-03-10T20:30", "2026-03-11T00:20", B, .008, "hail_" + s); abi(19, s, 13, "2026-03-10T20:30", "2026-03-11T03:00", B, .02, "hail_" + s)
def gust():
    for s in ("M1", "M2"): abi(19, s, 13, "2026-06-29T06:00", "2026-06-29T14:00", (-104.5, 41, -94, 48), .02, "gust_" + s)
    abi(19, "C", 13, "2026-06-29T03:00", "2026-06-29T15:00", (-108, 39, -90, 49), .02, "gust_C")
def glm(sat, a, b, box, name):
    """every flash of lightning seen from space: seconds since the start, longitude, latitude, energy"""
    import h5py
    a, b = D.fromisoformat(a), D.fromisoformat(b); hs = []; t = a.replace(minute=0)
    while t <= b: hs.append(t); t += T(hours=1)
    F = [k for t in hs for k in re.findall(r"<Key>([^<]+)", (get(f"https://noaa-goes{sat}.s3.amazonaws.com/?list-type=2&prefix=GLM-L2-LCFA/{t:%Y/%j/%H}/") or b"").decode())]
    def one(k):
        try:
            z = h5py.File(io.BytesIO(get(f"https://noaa-goes{sat}.s3.amazonaws.com/{k}")), "r"); t0 = (D.strptime(re.search(r"_s(\d{13})", k).group(1), "%Y%j%H%M%S") - a).total_seconds(); la, lo = z["flash_lat"][:], z["flash_lon"][:]; q = z["flash_time_offset_of_first_event"]; tm = (q[:].astype("u2") if q.dtype.kind == "i" else q[:]) * float(np.ravel(q.attrs["scale_factor"])[0]) + float(np.ravel(q.attrs["add_offset"])[0]); e = z["flash_energy"][:].astype("u2") * 1.0; m = (lo > box[0]) & (lo < box[2]) & (la > box[1]) & (la < box[3]); return np.stack([t0 + np.clip(tm, -5, 25), lo, la, e], 1)[m]
        except Exception as x: print(k[-60:], repr(x)[:90]); return np.zeros((0, 4))
    with ThreadPoolExecutor(12) as x: R = np.concatenate(list(x.map(one, F)))
    np.save(f"{O}/glm_{name}.npy", R[np.argsort(R[:, 0])].astype(np.float32)); print(name, len(F), "files", R.shape)
def extra():
    glm(19, "2026-06-29T03:00", "2026-06-29T14:59", (-108, 39, -90, 49), "gust"); glm(19, "2026-03-10T20:00", "2026-03-11T04:59", (-94, 37, -83, 44), "hail"); glm(18, "2026-07-15T15:00", "2026-07-17T06:59", (-106, 25, -92, 35), "tex")
    import eccodes as e
    ts = [D(2026, 9, 6) + T(hours=6 * k) for k in range(24)]; out = [None] * 24
    def one(i):
        t = ts[i]; b = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f000"; L = get(b + ".idx").decode().splitlines(); r = []
        for q in (":UGRD:200 mb:", ":VGRD:200 mb:"):
            k = next(k for k, l in enumerate(L) if q in l); p, z = int(L[k].split(":")[1]), int(L[k + 1].split(":")[1]) - 1; g = e.codes_new_from_message(get(b, {"Range": f"bytes={p}-{z}"})); v = e.codes_get_values(g).reshape(721, 1440); e.codes_release(g); r.append(np.concatenate([v[:, 720:], v[:, :720]], 1)[180:401:2, 160:721:2])
        out[i] = np.array(r, np.float16)
    with ThreadPoolExecutor(6) as x: list(x.map(one, range(24)))
    np.savez_compressed(f"{O}/sep.npz", f=np.array(out), t=np.array([f"{t:%Y-%m-%dT%H}" for t in ts]), lat=np.arange(45, -10.1, -.5), lon=np.arange(-140, .1, .5))
J = dict(tex18b=lambda: (abi(18, "F", 13, "2026-07-15T02:00", "2026-07-15T14:55", (-106, 25, -92, 35), .025, "tex18"), glm(18, "2026-07-15T02:00", "2026-07-15T14:59", (-106, 25, -92, 35), "tex")), extra=extra, thx=lambda: abi(19, "C", 13, "2026-11-25T12:00", "2026-11-27T00:00", (-90, 30, -62, 48), .035, "thx"), tex18=lambda: abi(18, "F", 13, "2026-07-15T15:00", "2026-07-17T06:00", (-106, 25, -92, 35), .025, "tex18"), polo19=lambda: abi(19, "F", 13, "2026-09-20T18:00", "2026-09-23T06:00", (-114, 6, -92, 24), .025, "polo19"), wind=wind, misc=misc, usgs=usgs, iceland=iceland, hail=hail, gust=gust, hailc=lambda: (abi(19, "C", 2, "2026-03-10T17:00", "2026-03-11T00:10", (-94, 37, -83, 44), .01, "hailc"), abi(19, "C", 13, "2026-03-10T17:00", "2026-03-11T05:00", (-94, 37, -83, 44), .02, "hailc")),
  jan1=lambda: abi(19, "C", 13, "2026-01-07T12:00", "2026-01-09T06:00", EA, .04, "jan1"), jan2=lambda: abi(19, "C", 13, "2026-01-23T12:00", "2026-01-26T06:00", EA, .04, "jan2"), feb=lambda: abi(19, "C", 13, "2026-02-22T06:00", "2026-02-24T00:00", (-90, 30, -60, 48), .025, "feb"), night=lambda: abi(19, "C", 13, "2026-07-23T00:00", "2026-07-26T12:00", US, .05, "night"),
  tex=lambda: abi(19, "C", 13, "2026-07-15T12:00", "2026-07-17T00:00", (-106, 25, -92, 35), .02, "tex"), isa=lambda: abi(19, "C", 13, "2026-10-07T12:00", "2026-10-10T18:00", (-100, 17, -74, 38), .03, "isa"), polo=lambda: abi(18, "F", 13, "2026-09-20T18:00", "2026-09-23T06:00", (-114, 6, -92, 24), .025, "polo"), lala=lambda: abi(18, "F", 13, "2026-08-14T00:00", "2026-08-17T00:00", (-168, 10, -142, 28), .03, "lala"), xmas=lambda: abi(19, "C", 13, "2026-12-22T12:00", "2026-12-25T18:00", US, .05, "xmas"), atl=lambda: abi(19, "F", 13, "2026-09-08T00:00", "2026-09-11T00:00", (-100, 0, -10, 50), .07, "atl"))
J[ARG]()
