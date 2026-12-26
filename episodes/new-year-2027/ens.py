"""One step of the ECMWF ensemble (open data, CC BY 4.0): control + 50 members over Europe, packed small.
python ens.py RUN STEP OUTDIR   e.g. 2026122612 108 out"""
import json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, eccodes as ec
HOSTS = ["https://storage.googleapis.com/ecmwf-open-data", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com", "https://data.ecmwf.int/forecasts"]
S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32)); LK = threading.Lock()
BIG, BOX = (-50.0, 45.0, 28.0, 75.0), (-25.0, 35.0, 34.0, 66.0)          # W E S N
#        name     index name(s)            level  box  step  scale offset  type
F = [("msl", ("msl",), None, BIG, 2, .1, 1000, np.int16), ("t850", ("t",), "850", BIG, 2, .1, 0, np.int16), ("z500", ("gh",), "500", BIG, 2, .5, 5500, np.int16),
     ("tp", ("tp",), None, BOX, 1, .1, 0, np.uint16), ("sf", ("sf",), None, BOX, 1, .1, 0, np.uint16), ("t2", ("2t",), None, BOX, 1, .25, 0, np.int16), ("fg", ("10fg3", "10fg", "10fg6"), None, BOX, 1, .25, 0, np.uint8)]
def get(path, rng=None, tries=9):
    for k in range(tries):
        for h in HOSTS[:2] if k % 3 else HOSTS:
            try:
                r = S.get(h + path, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else None, timeout=60)
                if r.status_code == (206 if rng else 200): return r.content
            except requests.RequestException: pass
        time.sleep(min(20, 1.5 ** k))
    raise RuntimeError("cannot fetch " + path)
def field(b):
    with LK:
        g = ec.codes_new_from_message(b); ec.codes_set(g, "missingValue", 9999); v = ec.codes_get_values(g); ni, nj = ec.codes_get(g, "Ni"), ec.codes_get(g, "Nj"); lo0 = ec.codes_get(g, "longitudeOfFirstGridPointInDegrees"); ec.codes_release(g)
    return np.roll(v.reshape(nj, ni), int(round((lo0 + 180) % 360 / .25)), 1)          # 90N down, 180W across
def crop(a, box, st): j0, j1, i0, i1 = int((90 - box[3]) * 4), int((90 - box[2]) * 4), int((box[0] + 180) * 4), int((box[1] + 180) * 4); return a[j0:j1 + 1:st, i0:i1 + 1:st]
def main(run, step, out):
    os.makedirs(out, exist_ok=True); d = f"/{run[:8]}/{run[8:]}z/ifs/0p25"; p = f"{d}/enfo/{run}0000-{step}h-enfo-ef"; q = f"{d}/oper/{run}0000-{step}h-oper-fc"; R, jobs = {}, []
    idx = [dict(json.loads(x), f=p) for x in get(p + ".index").decode().splitlines() if x] + [dict(json.loads(x), f=q, number=0) for x in get(q + ".index").decode().splitlines() if x]      # the main run is number 0
    for n, names, lev, box, st, sc, of, ty in F:
        if step % 6 and n in ("t850", "z500"): continue
        e = [x for x in idx if x["param"] in names and (lev is None or x.get("levelist") == lev)]
        if not e: continue
        mem = lambda x: int(x.get("number", 0) or 0); m = max(map(mem, e)); shape = crop(np.zeros((721, 1440)), box, st).shape; R[n] = np.zeros((51,) + shape, ty); R[n + "_have"] = np.zeros(51, bool); jobs += [(n, mem(x), x, box, st, sc, of, ty) for x in e]
    def one(j):
        n, m, x, box, st, sc, of, ty = j; a = crop(field(get(x["f"] + ".grib2", (x["_offset"], x["_offset"] + x["_length"] - 1))), box, st)
        a = {"msl": a / 100, "t850": a - 273.15, "t2": a - 273.15, "tp": a * 1000, "sf": a * 1000}.get(n, a); i = np.iinfo(ty); R[n][m] = np.clip(np.round((a - of) / sc), i.min, i.max); R[n + "_have"][m] = True
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, jobs))
    np.savez_compressed(f"{out}/e{step:03d}.npz", **R); print(run, step, {n: int(R[n].sum()) for n in R if n.endswith("_have")}, os.path.getsize(f"{out}/e{step:03d}.npz") >> 10, "KB", flush=True)
if __name__ == "__main__":
    for s in sys.argv[2].split(","): t = time.time(); main(sys.argv[1], int(s), sys.argv[3]); print(round(time.time() - t), "s", flush=True)
