"""Open weather data for the world film. python data/world.py NAME -> out/"""
import bz2, struct
exec(open("data/us.py").read().split("\nJ = dict")[0])
def every(a, b, m):
    a, b = D.fromisoformat(a), D.fromisoformat(b); o = []
    while a <= b: o.append(a); a += T(minutes=m)
    return o
def wr(p, z):
    import cv2
    cv2.imwrite(p, cv2.cvtColor(np.clip(z, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_WEBP_QUALITY, 82])
def hsd(d):
    """one Himawari segment: calibrated values and where it sits"""
    p, B = 0, {}
    for _ in range(11): n, l = d[p], struct.unpack_from("<H", d, p + 1)[0]; B[n] = p; p += l
    nc, nl = struct.unpack_from("<HH", d, B[2] + 5); q = B[3]; sub, cf, lf, co, lo = struct.unpack_from("<dIIff", d, q + 3); b, wl, _, _, _, g, c = struct.unpack_from("<HdHHHdd", d, B[5] + 3); first = struct.unpack_from("<H", d, B[7] + 5)[0]
    a = np.frombuffer(d, "<u2", offset=struct.unpack_from("<I", d, 70)[0]).reshape(nl, nc).astype(np.float32); bad = a >= 65534; R = a * g + c
    if b < 7: v = R * struct.unpack_from("<d", d, B[5] + 35)[0]; v[bad] = np.nan
    else: w = wl * 1e-6; h, cc, k = 6.62607e-34, 2.99792e8, 1.38065e-23; v = h * cc / (k * w) / np.log(2 * h * cc ** 2 / (w ** 5 * np.clip(R, 1e-3, None) * 1e6) + 1); v[bad] = 300
    return v.astype(np.float32), sub, cf, lf, co, lo, first
def ahi(lo, la, sub, cf, lf, co, lf0):
    r = np.radians; l = r(lo - sub); p = np.arctan(.993305616 * np.tan(r(la))); Rn = 6356.7523 / np.sqrt(1 - .00669438003 * np.cos(p) ** 2); r1 = 42164 - Rn * np.cos(p) * np.cos(l); r2 = -Rn * np.cos(p) * np.sin(l); r3 = Rn * np.sin(p); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2); x = np.degrees(np.arctan(-r2 / r1)); y = np.degrees(np.arcsin(-r3 / rn))
    return (co + x * cf / 65536 - 1).astype(np.float32), (lf0 + y * lf / 65536 - 1).astype(np.float32)
def shade(z, b): return (310 - z) / 130 * 255 if b > 6 else np.sqrt(np.clip(z, 0, 1.1) / 1.1) * 255
def hima(n, a, b, m, box, q):
    """whole-disc infrared, 2 km"""
    import cv2
    lo, la = np.meshgrid(np.arange(box[0] + q / 2, box[2], q), np.arange(box[3] - q / 2, box[1], -q)); os.makedirs(f"{O}/{n}", exist_ok=True); X, Y = ahi(lo, la, 140.7, 20466275, 20466275, 2750.5, 2750.5); s0, s1 = int(max(0, Y.min() - 2) // 550), int((Y.max() + 2) // 550)
    def one(t):
        if t.hour in (2, 14) and t.minute == 40: return 0
        try:
            A = np.concatenate([hsd(bz2.decompress(get(f"https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H09_{t:%Y%m%d_%H%M}_B13_FLDK_R20_S{s + 1:02d}10.DAT.bz2", n=3)))[0] for s in range(s0, s1 + 1)]); st = q * 111 / 2
            if st > 1.6: A = cv2.GaussianBlur(A, (0, 0), .4 * st)
            wr(f"{O}/{n}/h_{t:%m%d%H%M%S}.webp", shade(cv2.remap(A, X, Y - 550 * s0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 13)); return 1
        except Exception as e: print(t, repr(e)[:100], flush=True); return 0
    ts = every(a, b, m)
    with ThreadPoolExecutor(4) as x: print(n, sum(x.map(one, ts)), "of", len(ts), lo.shape, flush=True)
def target(n, a, b, box, q, band):
    """the small moving window Himawari keeps on a typhoon, every two and a half minutes"""
    import cv2
    res = {3: "R05", 13: "R20"}[band]; lo, la = np.meshgrid(np.arange(box[0] + q / 2, box[2], q), np.arange(box[3] - q / 2, box[1], -q)); os.makedirs(f"{O}/{n}", exist_ok=True)
    def one(z):
        t, k = z
        try:
            v, *g, first = hsd(bz2.decompress(get(f"https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-Target/{t:%Y/%m/%d/%H%M}/HS_H09_{t:%Y%m%d_%H%M}_B{band:02d}_R30{k}_{res}_S0101.DAT.bz2", n=2))); X, Y = ahi(lo, la, *g); st = q * 111 / {3: .5, 13: 2}[band]
            if k == 1 and t.minute == 0: print(t, v.shape, g, first, float(np.nanmin(X)), float(np.nanmax(X)), float(np.nanmin(Y)), float(np.nanmax(Y)), flush=True)
            v = np.nan_to_num(v); v = cv2.GaussianBlur(v, (0, 0), .4 * st) if st > 1.6 else v; wr(f"{O}/{n}/{'h' if band > 6 else 'v'}_{t + T(seconds=150 * (k - 1)):%m%d%H%M%S}.webp", np.clip(shade(cv2.remap(v, X, Y, cv2.INTER_CUBIC, borderValue=300 if band > 6 else 0), band), 0, 255)); return 1
        except Exception as e: print(t, k, repr(e)[:100], flush=True); return 0
    ts = [(t, k) for t in every(a, b, 10) for k in (1, 2, 3, 4)]
    with ThreadPoolExecutor(4) as x: print(n, sum(x.map(one, ts)), "of", len(ts), flush=True)
def wms(n, layer, a, b, m, box, w, h):
    from PIL import Image, ImageStat
    os.makedirs(f"{O}/{n}", exist_ok=True); ts = every(a, b, m)
    def one(t):
        for k in range(4):
            d = get(f"https://view.eumetsat.int/geoserver/ows?service=WMS&request=GetMap&version=1.1.1&layers={layer}&styles=&format=image/png&srs=EPSG:4326&bbox={box[0]},{box[1]},{box[2]},{box[3]}&width={w}&height={h}&time={t:%Y-%m-%dT%H:%M:00Z}", n=2)
            try:
                im = Image.open(io.BytesIO(d)).convert("L")
                if ImageStat.Stat(im).stddev[0] > 2: im.convert("RGB").save(f"{O}/{n}/h_{t:%m%d%H%M%S}.webp", quality=85); return 1
            except Exception: pass
            time.sleep(3)
        return 0
    with ThreadPoolExecutor(4) as x: print(n, sum(x.map(one, ts)), "of", len(ts))
def globe(n, a, b):
    """NOAA's hourly picture of the whole world's cloud, made from every weather satellite at once"""
    import cv2, h5py
    os.makedirs(f"{O}/{n}", exist_ok=True); W, H = 3600, 1800
    def one(t):
        k = re.findall(r"<Key>([^<]+)", (get(f"https://noaa-gmgsi-pds.s3.amazonaws.com/?list-type=2&prefix=GMGSI_LW/{t:%Y/%m/%d/%H}/") or b"").decode())
        try:
            z = h5py.File(io.BytesIO(get("https://noaa-gmgsi-pds.s3.amazonaws.com/" + k[0])), "r"); v = np.squeeze(z["data"][()]).astype(np.float32); la, lo = z["lat"][()], z["lon"][()]
            if t == every(a, b, 60)[0]: print(v.shape, la.shape, float(la.min()), float(la.max()), float(lo.min()), float(lo.max()), float(np.nanmin(v)), float(np.nanmax(v)), float((v == 0).mean()), flush=True)
            la1 = la[:, 0] if la.ndim == 2 else la; lo1 = (lo[0] if lo.ndim == 2 else lo) % 360; o = np.argsort(lo1); v = v[:, o]; lo1 = lo1[o]; tl = (np.arange(W) + .5) / W * 360 - 180; tt = 90 - (np.arange(H) + .5) / H * 180; s = np.argsort(la1)
            X = np.interp(tl % 360, lo1, np.arange(len(lo1))); Y = np.interp(tt, la1[s], s.astype(float)); X, Y = np.meshgrid(X.astype(np.float32), Y.astype(np.float32)); wr(f"{O}/{n}/h_{t:%m%d%H%M%S}.webp", cv2.remap(v, X, Y, cv2.INTER_AREA if False else cv2.INTER_LINEAR)); return 1
        except Exception as e: print(t, repr(e)[:120], flush=True); return 0
    ts = every(a, b, 60)
    with ThreadPoolExecutor(4) as x: print(n, sum(x.map(one, ts)), "of", len(ts), flush=True)
def s2(n, box, days, w, cc=30, keep=6):
    """Sentinel-2 in natural colour, whole passes, clearest first"""
    import cv2, rasterio; from rasterio.vrt import WarpedVRT; from rasterio.transform import from_bounds; from rasterio.enums import Resampling
    os.makedirs(f"{O}/s2", exist_ok=True); h = int(w * (box[3] - box[1]) / ((box[2] - box[0]) * np.cos(np.radians((box[1] + box[3]) / 2)))); os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
    q = json.dumps(dict(collections=["sentinel-2-l2a"], bbox=box, datetime=f"{days[0]}T00:00:00Z/{days[1]}T23:59:59Z", query={"eo:cloud_cover": {"lt": cc}}, limit=100)).encode(); J = json.loads(urllib.request.urlopen(urllib.request.Request("https://earth-search.aws.element84.com/v1/search", q, {"Content-Type": "application/json"}), timeout=60).read())["features"]; G = {}
    for f in J: G.setdefault(f["properties"]["datetime"][:10], []).append(f)
    out = []
    for d, F in G.items():
        try:
            A = np.zeros((h, w, 3), np.uint8)
            for f in F:
                with rasterio.open(f["assets"]["visual"]["href"]) as r, WarpedVRT(r, crs="EPSG:4326", transform=from_bounds(*box, w, h), width=w, height=h, resampling=Resampling.cubic) as v: b = v.read([3, 2, 1]).transpose(1, 2, 0); m = (A.max(2) == 0) & (b.max(2) > 0); A[m] = b[m]
            fill = float((A.max(2) > 0).mean()); c = float(np.mean([f["properties"]["eo:cloud_cover"] for f in F])); out.append((-(fill > .97), c, d, fill, A))
        except Exception as e: print(n, d, repr(e)[:120], flush=True)
        out = sorted(out, key=lambda o: o[:3])[:keep]
    for _, c, d, fill, A in out: cv2.imwrite(f"{O}/s2/{n}_{d}.jpg", A, [1, 93]); print(n, d, "cloud", round(c, 1), "filled", round(fill, 2), A.shape, flush=True)
def places():
    for a in [("kouga", (24.50, -33.78, 24.68, -33.66), ("2026-04-01", "2026-05-05"), 3000), ("kouga", (24.50, -33.78, 24.68, -33.66), ("2026-05-07", "2026-06-05"), 3000), ("tristan", (-12.42, -37.18, -12.16, -37.02), ("2026-01-01", "2026-12-20"), 2600, 60), ("bloomA", (-70.75, -27.75, -70.40, -27.50), ("2026-07-25", "2026-10-31"), 3400, 25, 10), ("bloomB", (-70.95, -27.95, -70.60, -27.70), ("2026-09-01", "2026-10-31"), 3400, 25, 8), ("bloomC", (-71.10, -28.35, -70.75, -28.05), ("2026-09-01", "2026-10-31"), 3400, 25, 8)]: s2(*a)
def places2():
    for a in [("snowA", (-69.6, -24.8, -68.6, -24.1), ("2026-08-01", "2026-08-20"), 3400, 40, 5), ("snowB", (-68.0, -23.3, -67.5, -22.9), ("2026-08-01", "2026-08-20"), 3400, 40, 5), ("snowC", (-70.3, -24.8, -69.6, -24.2), ("2026-08-01", "2026-08-20"), 3400, 40, 5), ("panama", (-79.62, 8.75, -79.38, 8.98), ("2026-06-01", "2026-12-20"), 3000, 40, 6), ("gatun", (-80.05, 9.05, -79.70, 9.32), ("2026-06-01", "2026-12-20"), 3200, 40, 5), ("male", (73.40, 4.10, 73.66, 4.28), ("2026-06-01", "2026-12-24"), 3200, 40, 5), ("laamu", (73.28, 1.80, 73.60, 2.04), ("2026-06-01", "2026-12-24"), 3200, 40, 5)]: s2(*a)
def places3():
    for a in [("trishuli", (85.28, 28.02, 85.42, 28.18), ("2026-04-01", "2026-08-25"), 2600, 40, 4), ("trishuli", (85.28, 28.02, 85.42, 28.18), ("2026-08-27", "2026-12-20"), 2600, 40, 5), ("devighat", (85.05, 27.80, 85.22, 27.96), ("2026-03-01", "2026-08-25"), 2600, 40, 4), ("devighat", (85.05, 27.80, 85.22, 27.96), ("2026-08-27", "2026-12-20"), 2600, 40, 5), ("palangka", (113.75, -2.60, 114.25, -2.15), ("2026-08-15", "2026-11-10"), 3200, 60, 8), ("jowhar", (45.35, 2.65, 45.75, 3.0), ("2026-08-01", "2026-12-20"), 3000, 50, 8), ("beledweyne", (45.10, 4.60, 45.35, 4.85), ("2026-08-01", "2026-12-20"), 3000, 50, 8), ("piura", (-80.75, -5.35, -80.50, -5.05), ("2026-10-01", "2026-12-24"), 3000, 60, 6)]: s2(*a)
def gibs():
    """daily true colour and fires from NASA Worldview"""
    S = lambda l, b, w, h, t, f="image/jpeg": get(f"https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot&LAYERS={l}&CRS=EPSG:4326&TIME={t}&BBOX={b[1]},{b[0]},{b[3]},{b[2]}&FORMAT={f}&WIDTH={w}&HEIGHT={h}", n=3); os.makedirs(f"{O}/gibs", exist_ok=True); job = []
    for n, b, w, h, a, z in (("ata", (-73, -28, -66, -21), 3000, 3000, "2026-08-03", "2026-08-16"), ("bor", (98, -6, 120, 8), 3300, 2100, "2026-09-08", "2026-10-20")):
        for t in every(a, z, 1440):
            for s, l in (("aqua", "MODIS_Aqua_CorrectedReflectance_TrueColor"), ("terra", "MODIS_Terra_CorrectedReflectance_TrueColor"), ("n20", "VIIRS_NOAA20_CorrectedReflectance_TrueColor")): job.append((f"{n}_{t:%m%d}_{s}.jpg", l, b, w, h, f"{t:%Y-%m-%d}"))
    for t in every("2026-07-15", "2026-11-12", 1440): job.append((f"fire_{t:%m%d}.png", "VIIRS_NOAA20_Thermal_Anomalies_375m_All", (95, -11, 120, 8), 2500, 1900, f"{t:%Y-%m-%d}", "image/png"))
    for n, b, w, h in (("pac", (100, -60, 180, 60), 6000, 9000), ("wide", (-180, -90, 180, 90), 8000, 4000), ("bor", (95, -11, 120, 8), 5000, 3800), ("ind", (62, -14, 98, 36), 4300, 6000), ("ata", (-76, -32, -64, -18), 3600, 4200), ("per", (-95, -22, -65, 8), 4500, 4500), ("tcu", (-30, -50, 10, -20), 3200, 2400), ("ant", (-90, -75, -30, -50), 5000, 2100), ("mic", (135, -20, 180, 24), 5400, 5280), ("afr", (15, -36, 55, 16), 4000, 5200), ("eur", (-12, 35, 32, 60), 4400, 2500), ("kor", (120, 28, 146, 46), 4400, 3050)):
        for k, l, t in (("bm", "BlueMarble_NextGeneration", "2004-08-01"), ("nt", "VIIRS_Black_Marble", "2016-01-01")): job.append((f"g_{n}_{k}.jpg", l, b, w, h, t))
    def one(j):
        z = S(*j[1:]); ok = z and len(z) > 3000
        if z: open(f"{O}/gibs/{j[0]}", "wb").write(z)
        return bool(ok)
    with ThreadPoolExecutor(6) as x: r = list(x.map(one, job)); print("gibs", sum(r), "of", len(job), [j[0] for j, k in zip(job, r) if not k][:20])
def colour(n, a, b, m, box, q):
    """Himawari in natural colour: red, green and blue light, the blue of the air itself taken out"""
    import cv2
    lo, la = np.meshgrid(np.arange(box[0] + q / 2, box[2], q), np.arange(box[3] - q / 2, box[1], -q)); os.makedirs(f"{O}/{n}", exist_ok=True); r = np.radians; k = {1: ("R10", 2, .185), 2: ("R10", 2, .137), 3: ("R05", 4, .056), 4: ("R10", 2, .016)}
    def sun(t):
        d = (t - D(2026, 1, 1)).total_seconds() / 86400; g = 2 * np.pi * d / 365; dec = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g); eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g)); return dec, (12 - (t.hour + t.minute / 60) - eq / 60) * 15
    U = lambda lo_, la_: np.stack([np.cos(la_) * np.cos(lo_), np.cos(la_) * np.sin(lo_), np.sin(la_)], -1)
    P = U(r(lo), r(la)); V = 6.611 * U(r(140.7), 0.) - P; V /= np.linalg.norm(V, axis=-1, keepdims=True); mu = (P * V).sum(-1)
    def one(t):
        if t.hour in (2, 14) and t.minute == 40: return 0
        try:
            dec, sl = sun(t); S = U(r(sl), dec); m0 = P @ S; c = np.clip(m0, .06, 1); cs = -(V @ S); F = {}
            for b, (res, z, tau) in k.items():
                f = 20466275 * z; off = 2750 * z + .5; X, Y = ahi(lo, la, 140.7, f, f, off, off); n_ = 550 * z; s0, s1 = int((Y.min() - 2) // n_), int((Y.max() + 2) // n_)
                A = np.concatenate([hsd(bz2.decompress(get(f"https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H09_{t:%Y%m%d_%H%M}_B{b:02d}_FLDK_{res}_S{s + 1:02d}10.DAT.bz2", n=3)))[0] for s in range(s0, s1 + 1)]); st = q * 111 * z / 2
                if st > 1.6: A = cv2.GaussianBlur(np.nan_to_num(A), (0, 0), .4 * st)
                v = cv2.remap(np.nan_to_num(A), X, Y - n_ * s0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); ray = .75 * (1 + cs ** 2) * (1 - np.exp(-tau * (1 / mu + 1 / c))) / (4 * (mu + c)); F[b] = np.clip(v / c - ray * .9, 0, 1.4)
            g = .88 * F[2] + .12 * F[4]; a_ = np.stack([F[1], g, F[3]], -1) * np.clip(m0 / .22, 0, 1)[..., None] ** .8; a_ = np.clip(a_ * 1.05, 0, 1); a_ = a_ ** (1 / 2.0); a_ = a_ + (a_ - .5) * .12
            cv2.imwrite(f"{O}/{n}/c_{t:%m%d%H%M%S}.webp", np.clip(a_ * 255, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 88]); print(t, float(a_.mean()), flush=True); return 1
        except Exception as e: print(t, repr(e)[:120], flush=True); return 0
    ts = every(a, b, m)
    with ThreadPoolExecutor(3) as x: print(n, sum(x.map(one, ts)), "of", len(ts), lo.shape, flush=True)
J = dict(haze=lambda: colour("haze", "2026-10-13T22:40", "2026-10-14T10:40", 10, (98, -6, 120, 8), .0075), wide=lambda: s2("snowW", (-68.5, -23.6, -67.3, -22.6), ("2026-08-04", "2026-08-21"), 6000, 60, 8), twin=lambda: hima("twin", "2026-04-04T00:00", "2026-04-13T00:00", 10, (130, -24, 182, 26), .04), sinv=lambda: (target("sinv", "2026-04-11T20:30", "2026-04-12T08:30", (145.5, 5.5, 156.5, 15.5), .007, 3), target("sinh", "2026-04-13T18:00", "2026-04-14T18:00", (140, 10, 152, 21), .02, 13), target("sinw", "2026-04-13T20:30", "2026-04-14T08:30", (140.5, 10, 151.5, 20), .007, 3)), aug=lambda: hima("aug", "2026-08-01T00:00", "2026-09-01T00:00", 60, (104, 0, 180, 46), .05),
  kaani=lambda: wms("kaani", "msg_iodc:ir108", "2026-12-04T00:00", "2026-12-12T00:00", 15, (62, -16, 98, 16), 2000, 1778), tris=lambda: wms("tris", "msg_fes:ir108", "2026-07-05T12:00", "2026-07-08T12:00", 15, (-35, -52, 5, -24), 1800, 1260), gm1=lambda: globe("gm1", "2026-04-02T00:00", "2026-04-14T00:00"), gm2=lambda: globe("gm2", "2026-12-02T00:00", "2026-12-14T00:00"), gm3=lambda: globe("gm3", "2026-08-01T00:00", "2026-08-12T00:00"),
  pir=lambda: abi(19, "F", 13, "2026-12-09T00:00", "2026-12-12T12:00", (-95, -20, -65, 8), .025, "pir"), ata=lambda: abi(19, "F", 13, "2026-08-02T00:00", "2026-08-08T00:00", (-95, -42, -60, -14), .03, "ata"), ata2=lambda: abi(19, "F", 13, "2026-08-09T00:00", "2026-08-14T06:00", (-95, -42, -60, -14), .03, "ata2"), places=places, places2=places2, places3=places3, gibs=gibs)
J[ARG]()
