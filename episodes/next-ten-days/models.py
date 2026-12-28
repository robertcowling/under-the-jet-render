"""The single forecasts, same boxes and packing as ens.py: python models.py MODEL RUN OUTDIR  (hres, aifs, gfs, ukmo) -> MODEL_RUN.npz of 6-hourly msl, t850, tp, sf, t2
hres (ECMWF main run) is 3-hourly to 144 h, on a wider map, with wind near the ground and at jet height, for the moving scenes. hist: python models.py hist MOMENT OUTDIR, every earlier main run for that one moment.
AIFS: ECMWF open data, CC BY 4.0. GFS: NOAA, public domain. UKMO: Met Office global on AWS, CC BY-SA 4.0. ICON: DWD open data."""
import sys, os, io, re, json, time, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ens import get, field, crop, BIG, BOX, S, LK
STEPS = list(range(0, 241, 6))
def plain(u, rng=None, tries=6):
    for k in range(tries):
        try:
            r = S.get(u, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else None, timeout=90)
            if r.status_code in (200, 206): return r.content
            if r.status_code == 404: return None
        except Exception: pass
        time.sleep(1.5 ** k)
def aifs(run, s):
    p = f"/{run[:8]}/{run[8:]}z/aifs-single/0p25/oper/{run}0000-{s}h-oper-fc"; I = [json.loads(x) for x in get(p + ".index").decode().splitlines() if x]; R = {}
    for n, q, l in (("msl", "msl", None), ("t850", "t", "850"), ("tp", "tp", None), ("sf", "sf", None), ("t2", "2t", None)):
        e = [x for x in I if x["param"] == q and (l is None or x.get("levelist") == l)]
        if e: v = field(get(p + ".grib2", (e[0]["_offset"], e[0]["_offset"] + e[0]["_length"] - 1))); R[n] = v
    if "tp" in R and R["tp"].max() < 5: R["tp"] = R["tp"] * 1000; R["sf"] = R.get("sf", 0 * R["tp"]) * 1000
    return R
def gfs(run, s):
    b = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run[:8]}/{run[8:]}/atmos/gfs.t{run[8:]}z.pgrb2.0p25.f{s:03d}"; L = plain(b + ".idx"); 
    if L is None: return {}
    L = [x.split(":") for x in L.decode().splitlines()]; R = {}
    for n, v, l in (("msl", "PRMSL", "mean sea level"), ("t850", "TMP", "850 mb"), ("tp", "APCP", "surface"), ("t2", "TMP", "2 m above ground"), ("csnow", "CSNOW", "surface")):
        e = [i for i, x in enumerate(L) if x[3] == v and x[4] == l]
        if n == "tp": e = [i for i in e if L[i][5].startswith("0-")]
        if n == "csnow": e = e[-1:]
        if e: i = e[0]; R[n] = field(plain(b, (int(L[i][1]), int(L[i + 1][1]) - 1)))
    return R
UK = {}
def ukmo(run, s):
    """Met Office global, 10 km, put on the quarter-degree grid; snow is precipitation that is not rain"""
    import h5py, cv2
    if s > 168: return {}
    def rd(n, h):
        v = np.datetime64(f"{run[:4]}-{run[4:6]}-{run[6:8]}T{run[8:]}") + np.timedelta64(h, "h"); v = str(v).replace("-", "")[:11] + "00Z"; b = plain(f"https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/global-deterministic-10km/{run[:8]}T{run[8:]}00Z/{v}-PT{h:04d}H00M-{n}.nc", tries=3)
        if b is None: return None
        with LK: f = h5py.File(io.BytesIO(b)); k = [k for k in f if f[k].ndim == 2 and min(f[k].shape) > 100][0]; a, la, lo = f[k][:].astype(np.float32), f["latitude"][:], f["longitude"][:]
        X, Y = np.meshgrid(np.arange(1440) * .25 - 180, 90 - np.arange(721) * .25); return cv2.remap(a, ((X - lo[0]) / (lo[1] - lo[0])).astype(np.float32), ((Y - la[0]) / (la[1] - la[0])).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = rd("pressure_at_mean_sea_level", s)
    if m is None: return {}
    z = np.zeros((721, 1440), np.float32); p, r = z.copy(), z.copy()
    for h in ((s - 3, s) if s else ()): 
        for q, n in ((p, "precipitation_accumulation-PT03H"), (r, "rainfall_accumulation-PT03H")): a = rd(n, h); q += 0 if a is None else a
    t = rd("temperature_at_screen_level", s); UK[s] = 1000 * p.clip(0), 1000 * (p - r).clip(0); return dict(msl=m, t2=t if t is not None else z + 273.15, dp=UK[s][0], ds=UK[s][1])
def hist(run, s):
    """not a model: the main run of each earlier day, all for the same moment. run is the moment; s counts hours back"""
    from datetime import datetime as D, timedelta as T
    v = D.strptime(run, "%Y%m%d%H"); r0 = v - T(hours=240 - s)
    if r0 > D.utcnow() - T(hours=7): return {}
    r = r0.strftime("%Y%m%d%H"); h = 240 - s; p = f"/{r[:8]}/{r[8:]}z/ifs/0p25/{'oper' if r[8:] in ('00', '12') else 'scda'}/{r}0000-"; R = {}
    if r[8:] not in ("00", "12"): return {}
    for n, q, l, h_ in (("msl", "msl", None, h), ("t850", "t", "850", h), ("tp", "tp", None, h), ("sf", "sf", None, h), ("p0", "tp", None, h - 24), ("s0", "sf", None, h - 24), ("t2", "2t", None, h)):
        I = [json.loads(x) for x in get(f"{p}{h_}h-oper-fc.index").decode().splitlines() if x]; e = [x for x in I if x["param"] == q and (l is None or x.get("levelist") == l)][0]; R[n] = field(get(f"{p}{h_}h-oper-fc.grib2", (e["_offset"], e["_offset"] + e["_length"] - 1)))
    R["tp"] = (R["tp"] - R.pop("p0")) * 1000; R["sf"] = (R["sf"] - R.pop("s0")) * 1000; return R
WIDE = (-75.0, 50.0, 22.0, 80.0)                                       # W E S N
def hres(run, out):
    st = list(range(0, 145, 3)) + list(range(150, 241, 6)); V = [("msl", "msl", None, 1, .01, 0, .1, 1000), ("tp", "tp", None, 1, 1000, 0, .1, 0), ("sf", "sf", None, 1, 1000, 0, .1, 0), ("t2", "2t", None, 1, 1, 273.15, .1, 0), ("u10", "10u", None, 2, 1, 0, .01, 0), ("v10", "10v", None, 2, 1, 0, .01, 0), ("u300", "u", "300", 2, 1, 0, .01, 0), ("v300", "v", "300", 2, 1, 0, .01, 0), ("t850", "t", "850", 2, 1, 273.15, .1, 0)]
    def one(s):
        p = f"/{run[:8]}/{run[8:]}z/ifs/0p25/oper/{run}0000-{s}h-oper-fc"; I = [json.loads(x) for x in get(p + ".index").decode().splitlines() if x]; R = {}
        for n, q, l, d, k, of, sc, o2 in V:
            e = [x for x in I if x["param"] == q and (l is None or x.get("levelist") == l)]
            a = crop(field(get(p + ".grib2", (e[0]["_offset"], e[0]["_offset"] + e[0]["_length"] - 1))), WIDE, d) * k - of if e else None
            assert e or s == 0, (n, s); R[n] = np.clip(np.round((a - o2) / sc), -32768, 32767).astype(np.int16) if e else None
        return R
    with ThreadPoolExecutor(6) as x: D = list(x.map(one, st))
    A = {n: np.stack([d[n] if d[n] is not None else D[1][n] * 0 for d in D]) for n, *_ in V}; os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/hres_{run}.npz", steps=np.array(st), **A); print("hres", run, {k: v.shape for k, v in A.items()}, flush=True)
def finish(name, run, get1, out):
    def one(s):
        try: return s, get1(run, s)
        except Exception as e: print("miss", name, s, repr(e)[:120], flush=True); return s, {}
    with ThreadPoolExecutor(6) as x: D = [d for d in x.map(one, STEPS) if "msl" in d[1]]
    if "dp" in (D[0][1] if D else {}): a = b = 0; [(d.__setitem__("tp", a := a + d.pop("dp")), d.__setitem__("sf", b := b + d.pop("ds"))) for _, d in D]
    R = {"steps": np.array([s for s, _ in D])}
    for n, box, st, k, of in (("msl", BIG, 2, .01, 0), ("t850", BIG, 2, 1, 273.15), ("tp", BOX, 1, 1, 0), ("sf", BOX, 1, 1, 0), ("t2", BOX, 1, 1, 273.15), ("csnow", BOX, 1, 1, 0)):
        if any(n in d for _, d in D): z = crop(np.zeros((721, 1440)), box, st) * 0; R[n] = np.stack([crop(d[n], box, st) * k - of if n in d else z for _, d in D]).astype(np.float32)
    if "csnow" in R and "sf" not in R: R["sf"] = np.cumsum(np.diff(R["tp"], axis=0, prepend=R["tp"][:1] * 0).clip(0) * R.pop("csnow"), 0)
    os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/{name}_{run}.npz", **R); print(name, run, len(D), "steps to", R["steps"][-1], {k: v.shape for k, v in R.items()}, flush=True)
if __name__ == "__main__" and sys.argv[1] == "hres": hres(sys.argv[2], sys.argv[3])
elif __name__ == "__main__": finish(sys.argv[1], sys.argv[2], globals()[sys.argv[1]], sys.argv[3])
