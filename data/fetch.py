"""Open weather data for the films. python data/fetch.py obs|gauges|jet|sat NAME -> out/"""
import csv, io, json, os, re, sys, time, urllib.request, numpy as np
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime as D, timedelta as T
O = "out"; os.makedirs(O, exist_ok=True); UA = {"User-Agent": "Mozilla/5.0"}
def get(u, h={}, n=4, to=120):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={**UA, **h}), timeout=to).read()
        except Exception as e:
            if k == n - 1: print("missing", u[-120:], e, flush=True)
            time.sleep(2 + 3 * k)
def obs():
    import pandas as pd
    B = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"; L = [r for r in csv.DictReader(io.StringIO(get(f"{B}/doc/ghcnh-station-list.csv").decode("utf8", "replace"))) if r["GHCN_ID"][:2] in ("UK", "EI", "IM", "JE", "GK") and 49 < float(r["LATITUDE"]) < 61.5 and -11 < float(r["LONGITUDE"]) < 3]
    print(len(L), "listed", flush=True); t0 = np.datetime64("2026-01-01T00"); N = 24 * 365; V = ["temperature", "wind_speed", "wind_gust", "precipitation"]; S = []; A = []
    def one(r):
        d = get(f"{B}/access/by-year/2026/parquet/GHCNh_{r['GHCN_ID']}_2026.parquet", n=2)
        if not d or d[:4] != b"PAR1": return
        f = pd.read_parquet(io.BytesIO(d)); c = {k.lower(): k for k in f.columns}; w = pd.to_datetime(f[c["date"]], errors="coerce"); h = ((w.values.astype("datetime64[m]") - t0.astype("datetime64[m]")).astype(float) / 60); i = np.round(np.nan_to_num(h, nan=-1)).astype(int); a = np.full((len(V), N), np.nan, np.float32)
        for k, v in enumerate(V):
            if v not in c: continue
            x = pd.to_numeric(f[c[v]], errors="coerce").values.astype(float); q = c.get(v + "_quality_code"); ok = np.isfinite(x) & (i >= 0) & (i < N)
            if q: ok &= ~f[q].astype(str).str.strip().isin(["2", "3", "6", "7"]).values
            for j, z in zip(i[ok], x[ok]): a[k, j] = np.fmax(a[k, j], z) if k else (z if np.isnan(a[k, j]) else a[k, j] if abs(z) < abs(a[k, j]) else z)
        return r, a
    with ThreadPoolExecutor(8) as x:
        for q in x.map(one, L):
            if q and np.isfinite(q[1][0]).sum() > 200: S.append([q[0]["GHCN_ID"], q[0]["NAME"], float(q[0]["LATITUDE"]), float(q[0]["LONGITUDE"]), float(q[0]["ELEVATION"] or 0)]); A.append(q[1].astype(np.float16))
    np.savez_compressed(f"{O}/obs.npz", a=np.array(A)); json.dump(S, open(f"{O}/obs.json", "w")); print(len(S), "stations with a year of readings")
def gauges():
    J = json.loads(get("https://environment.data.gov.uk/flood-monitoring/id/stations?parameter=rainfall&_limit=10000")); P = {}
    for s in J["items"]:
        if isinstance(s.get("lat"), (int, float)): P[s["stationReference"]] = (s["lat"], s["long"])
    days = [D(2026, 1, 1) + T(days=k) for k in range(40)]; ix = {k: i for i, k in enumerate(P)}; R = np.full((len(P), 24 * len(days)), np.nan, np.float32); rx = re.compile(rb"T(\d\d):\d\d:\d\dZ,[^,]*/([^/,]*?)-rainfall-tipping_bucket_raingauge-t-15_min-mm,([0-9.]+)")
    def one(k):
        d = get(f"https://environment.data.gov.uk/flood-monitoring/archive/readings-{days[k]:%Y-%m-%d}.csv", to=300) or b""; n = 0
        for h, s, v in rx.findall(d):
            i = ix.get(s.decode()); v = float(v)
            if i is not None and v < 40: j = k * 24 + int(h); R[i, j] = np.nan_to_num(R[i, j]) + v; n += 1
        print(days[k], len(d) // 10 ** 6, "MB", n, flush=True)
    with ThreadPoolExecutor(3) as x: list(x.map(one, range(len(days))))
    np.savez_compressed(f"{O}/gauges.npz", r=R.astype(np.float16), ll=np.array(list(P.values()), np.float32), id=np.array(list(P)))
def jet():
    import eccodes as e
    U = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"; ts = [D(2026, 1, 1) + T(hours=6 * k) for k in range(4 * 41)]; out = [None] * len(ts)
    def one(i):
        t = ts[i]; b = f"{U}/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f000"; L = (get(b + ".idx") or b"").decode().splitlines(); r = []
        for q in (":UGRD:250 mb:", ":VGRD:250 mb:", ":PRMSL:mean sea level:"):
            k = next((k for k, l in enumerate(L) if q in l), None)
            if k is None: return
            a, z = int(L[k].split(":")[1]), int(L[k + 1].split(":")[1]) - 1; d = get(b, {"Range": f"bytes={a}-{z}"}); g = e.codes_new_from_message(d); v = e.codes_get_values(g).reshape(721, 1440); e.codes_release(g); v = np.concatenate([v[:, 720:], v[:, :720]], 1)[40:301:2, 160:921:2]; r.append(v / 100 - 1000 if "PRMSL" in q else v)
        out[i] = np.array(r, np.float16)
    with ThreadPoolExecutor(6) as x: list(x.map(one, range(len(ts))))
    ok = [i for i, o in enumerate(out) if o is not None]; print(len(ok), "of", len(ts)); np.savez_compressed(f"{O}/jet.npz", f=np.array([out[i] for i in ok]), t=np.array([f"{ts[i]:%Y-%m-%dT%H}" for i in ok]), lat=np.arange(80, 14.9, -.5), lon=np.arange(-140, 50.1, .5))
def seq(a, b, m):
    a, b = D.fromisoformat(a), D.fromisoformat(b); o = []
    while a <= b: o.append(a); a += T(minutes=m)
    return o
UK, AT = ((-32, 42, 20, 66), (4160, 1920)), ((-75, 25, 25, 70), (3000, 1350)); G, I = "mtg_fd:rgb_geocolour", "mtg_fd:ir105_hrfi"
SAT = dict(gor0=(UK, seq("2026-01-06T12:00", "2026-01-07T23:50", 10)), gor1=(UK, seq("2026-01-09T12:10", "2026-01-09T21:00", 10)), goretti=(UK, seq("2026-01-08T00:00", "2026-01-09T12:00", 10)), june=(UK, seq("2026-06-26T03:00", "2026-06-26T21:30", 10)), eclipse=(UK, seq("2026-08-12T14:00", "2026-08-12T21:00", 10)), aug=(UK, seq("2026-08-13T04:00", "2026-08-13T20:00", 10)), oct=(UK, seq("2026-10-22T12:00", "2026-10-24T00:00", 10)), train=(AT, seq("2026-01-24T00:00", "2026-02-06T00:00", 30)), noon=(((-11.5, 49, 3, 61.2), (580, 840)), seq("2026-01-01T12:00", "2026-12-24T12:00", 1440)))
def sat(n):
    from PIL import Image, ImageStat
    (bb, wh), ts = SAT[n]
    def one(q):
        t, l = q; s = wh if l == G else (wh[0] // 2, wh[1] // 2); p = f"{O}/{n}/{'c' if l == G else 'h'}_{t:%m%d%H%M}.jpg"
        u = f"https://view.eumetsat.int/geoserver/ows?service=WMS&request=GetMap&version=1.1.1&layers={l}&styles=&format=image/jpeg&srs=EPSG:4326&bbox={','.join(map(str, bb))}&width={s[0]}&height={s[1]}&time={t:%Y-%m-%dT%H:%M:00Z}"
        for k in range(4):
            d = get(u, n=2)
            try:
                im = Image.open(io.BytesIO(d)).convert("RGB")
                if ImageStat.Stat(im.convert("L")).stddev[0] > 2: (im if l == G else im.convert("L")).save(p, quality=88); return 1
            except Exception: pass
            time.sleep(3)
            if k == 2 and n == "noon": u = u.replace("T12:00", "T12:10")
        print("missing", l, t, flush=True); return 0
    os.makedirs(f"{O}/{n}", exist_ok=True); s = time.time(); L = [(t, G) for t in ts] + ([(t, I) for t in ts] if n in ("gor0", "gor1", "goretti", "eclipse", "oct", "june") else [])
    with ThreadPoolExecutor(4) as x: ok = sum(x.map(one, L))
    print(n, ok, "of", len(L), round(time.time() - s), "s")
{"obs": obs, "gauges": gauges, "jet": jet}.get(sys.argv[1], lambda: sat(sys.argv[1]))()
