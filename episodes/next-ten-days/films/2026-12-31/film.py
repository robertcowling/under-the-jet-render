"""Storm Eric, from the 31 December 2026 run: which scene comes when. The scenes themselves are in ../../show.py.
python film.py --stills OUT t t | --sheet OUT | --part i n OUT | --clip a b FILE | --motion a b   (UTJ_H=720 to look, 1440 for the film)"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.environ["N10_FILM"] = HERE; sys.path.insert(0, os.path.join(HERE, "..", "..")); from show import *
T = J["town"]; pc = lambda n: (lambda c: f"{T[n][c] / 51 * 100:.0f}%"); ERIC = (-15, 48, -4, 55); FRI = "2027-01-01T03"; ERT = J["tracks"]["eric"][0]
KIND["mm"] = dict(e=[1, 2, 5, 10], c=[None, (74, 120, 196), (128, 176, 236), (212, 230, 252), (255, 255, 255)], r=(0, 16), n=["1", "2", "5", "10"], u="mm, once melted"); KIND["wetmm"] = dict(e=[1, 5, 10, 15], c=[None, (40, 84, 176), (34, 140, 226), (66, 208, 214), (200, 238, 150)], r=(0, 24), n=["1", "5", "10", "15"], u="mm")
KIND["gust"] = dict(e=[30, 40, 50, 60, 70], c=[None, (44, 96, 180), (40, 168, 196), (214, 206, 104), (246, 156, 74), (240, 92, 86)], r=(0, 100), n=["30", "40", "50", "60", "70"], u="mph")
for _k in ("mm", "wetmm", "gust"): KIND[_k]["lut"] = stepped(KIND[_k]["e"], KIND[_k]["c"], *KIND[_k]["r"])
LEFT.update({"Bristol", "Swansea", "Brecon", "Scilly", "Kilkenny"}); LEFT.discard("Manchester"); num = lambda n: (lambda c: f"{T[n][c][2]:.0f}")
def ripple(im, v, h, a, big=True):
    """Eric's own pressure, written beside it as it crosses"""
    q = np.array(ERT); x, y, p = (np.interp(h, q[:, 0], gaussian_filter1d(q[:, k], .8, mode="nearest")) for k in (1, 2, 3)); X = v.px(x, y, 1440, 2560); dot(im, X[0], X[1], 13, HOT, a); text(im, X[0], X[1] - 176, "Eric", "d", 96, IVORY, a, "m", shadow=4); text(im, X[0], X[1] + 14, f"{p:.0f} hPa", "b", 60, WARM, a, "m", shadow=4)
def hook(t):
    k, k3 = b0("hook2") - .25, b0("hook3") - .25; w = cue("hook2", "swindon", .95) - .45
    if br(t) < k: return flow(t, path([(-1, -8.5, 52.8, 1750), (k + 1, -4.2, 52.4, 1220)]), [(-.5, "2027-01-01T01"), (k + .6, "2027-01-01T10")], "hook", [("L", ERIC, FRI, .2, 1e9)], title="Storm Eric", sub="Friday 1 January", clock=False)
    if br(t) < k3: L = {"London": cue("hook2", "london", .4) - .3, "Birmingham": cue("hook2", "birmingham", .5) - .3, "Swindon": w}; return bands(t, "snowfri", "chance", path([(k - 1, -3.0, 52.5, 760), (k3 + 1, -2.5, 52.1, 600)]), k, L, pc("snowfri"), title="London or Birmingham?", sub="Chance of some snow on Friday", size=112, col=lambda c: WARM if c == "Swindon" else IVORY)
    return jet(t, path([(k3 - 1, -34, 52, 4300), (S_("who") + 1, -26, 53, 3700)]), [(k3 - .5, "2026-12-31T06"), (S_("who") + 1, "2027-01-01T04")], "hookjet", tail=lambda im, v: ripple(im, v, at(clockwork([(k3 - .5, "2026-12-31T06"), (S_("who") + 1, "2027-01-01T04")]), [(k3 - .5, "2026-12-31T06"), (S_("who") + 1, "2027-01-01T04")], t), fade(t, k3 + .3)), press_=.24)
LAY = dict(Brecon=(0, -20), Bristol=(6, 26), Swindon=(0, 34), Oxford=(-40, -62), Reading=(10, 58), London=(10, -6))
def who(t):
    a, k, k2, z = S_("who"), b0("who2") - .3, b0("who3") - .25, Z_("who"); m = cue("who3", "air", .42) - .4; snowy = lambda c: SNOW if T["snowfri"][c] > 38 else IVORY
    if br(t) < k: A = {"Brecon": cue("who1", "wales", .25), "Bristol": cue("who1", "bristol", .3), "Swindon": cue("who1", "swindon", .35), "Oxford": cue("who1", "oxford", .42), "Reading": cue("who1", "reading", .46)}; return bands(t, "snowfri", "chance", path([(a - 1, -2.9, 52.2, 620), (k + 1, -2.2, 51.85, 400)]), a, {c: s - .3 for c, s in A.items()}, pc("snowfri"), title="Who gets the snow?", sub="Chance of some snow on Friday, up to 6 pm", size=100, shift=LAY, col=snowy)
    if br(t) < k2: B = {"Swindon": k + .3, "London": cue("who2", "london", .05), "Birmingham": cue("who2", "birmingham", .55), "Manchester": cue("who2", "manchester", .75)}; r = B["Manchester"] + .8; B.update({"Kilkenny": r, "Plymouth": r + .15, "Norwich": r + .3, "Leeds": r + .45}); return bands(t, "snowfri", "chance", path([(k - 1, -3.0, 52.5, 720), (k2 + 1, -3.4, 52.6, 800)]), k, {c: s - .2 for c, s in B.items()}, pc("snowfri"), title="And everyone else?", sub="Chance of some snow on Friday, up to 6 pm", size=92, shift=dict(Leeds=(0, -26), Manchester=(0, 20), London=(26, 14)), col=snowy)
    if br(t) < m: return flow(t, path([(k2 - 1, -4.6, 52.4, 1000), (m + 1, -2.0, 52.1, 900)]), [(k2 - .4, "2027-01-01T02"), (m - .2, "2027-01-01T14"), (m + 1, "2027-01-01T16")], "who3", [("L", ERIC, FRI, k2, 1e9)], wind=.8)
    return bands(t, "snowamt", "mm", path([(m - 1, -2.3, 51.95, 460), (z + 1, -2.1, 51.85, 420)]), m, ["Brecon", "Bristol", "Swindon", "Oxford", "Reading", "Luton", "London", "Birmingham"], num("snowamt"), title="How much falls?", sub="Millimetres, once melted. On cold ground, 5 mm makes up to 5 cm of snow", size=96, shift=LAY)
def wind(t):
    a, z = S_("wind"), Z_("wind"); g = cue("wind1", "gusts", .3) - .4
    if br(t) < g: return bands(t, "rainfri", "wetmm", path([(a - 1, -3.0, 51.6, 780), (g + 1, -3.2, 51.2, 760)]), a, ["Plymouth", "Bristol", "London", "Dover", "Birmingham"], num("rainfri"), title="Friday's rain and melted snow", sub="Middle of the 51, up to 6 pm", size=96, shift=dict(Dover=(0, 20)))
    L = {"Scilly": cue("wind1", "scilly", .45) - .3, "Plymouth": cue("wind1", "cornwall", .6) - .2, "Portland": cue("wind1", "cornwall", .6) + .5, "Dover": cue("wind1", "france", .72), "Paris": cue("wind1", "france", .72) + .3, "London": cue("wind1", "france", .72) + .6}; return bands(t, "gustfri", "gust", path([(g - 1, -3.4, 50.8, 860), (z + 1, -2.2, 50.3, 900)]), g, L, num("gustfri"), title="Strongest gusts on Friday", sub="Middle of the 51, 3 am to 9 pm", size=92, shift=dict(Plymouth=(40, -70), Scilly=(0, 10), London=(0, -30), Dover=(0, 20)))
def atl(t):
    a, k, k3, z = S_("atl"), b0("atl2") - .3, b0("atl3") - .3, Z_("atl"); n, m = cue("atl2", "greenland", .4) - .4, cue("atl2", "newfoundland", .6) - .4; j = cue("atl2", "hundred", .9) - .8
    if br(t) < k:
        K = [(a - .5, "2026-12-31T00"), (k + .5, "2026-12-31T04")]; im = flow(t, path([(a - 1, -36, 53, 3500), (k + 1, -40, 54, 2700)]), K, "atl1", clock=False, until=1e9); h = at(clockwork(K), K, t); ripple(im, path([(a - 1, -36, 53, 3500), (k + 1, -40, 54, 2700)])(t), h, fade(t, cue("atl1", "ripple", .7) - .5)); rise(im, t, a + .1, 1e9, 72, 58, "Wednesday night", "d", 132); return im
    if br(t) < k3:
        K = [(k - .4, "2026-12-31T01"), (m + 1, "2026-12-31T06"), (k3 + .5, "2026-12-31T18")]
        def lab(im, v):
            for (lo, la), s, w, d in (((-40, 60.8), n, "from Greenland", -120), ((-50.5, 47.2), m, "from Newfoundland", 24)): p = v.px(lo, la); text(im, p[0], p[1] + d, w, "d", 74, WARM, fade(t, s, j), "m", shadow=4)
            rise(im, t, j, 1e9, 84, 900, "Over 200 mph", "d", 170, HOT); rise(im, t, j + .15, 1e9, 94, 1110, "where the two run together", "s", 54, by=12)
        return jet(t, path([(k - 1, -38, 52.5, 4000), (k3 + 1, -30, 53.5, 3500)]), K, "atl2", title="Two jet streams become one", tail=lab, press_=.20)
    K = [(k3 - .4, "2026-12-31T06"), (z - 1.6, "2027-01-01T06"), (z + .6, "2027-01-01T08")]; h = at(clockwork(K), K, t); return jet(t, path([(k3 - 1, -32, 54, 3700), (z + 1, -13, 53, 2700)]), K, "atl3", title="From ripple to storm", tail=lambda im, v: ripple(im, v, h, fade(t, k3 + .2)), press_=.62)
def edge(t):
    a, k, z = S_("edge"), b0("edge2") - .3, Z_("edge"); m, c = cue("edge1", "mild", .62, 1) - .4, cue("edge1", "cold", .7, 1) - .4
    if br(t) < k:
        im = flow(t, path([(a - 1, -7, 52, 1500), (k + 1, -3, 51.8, 850)]), [(a - .5, "2026-12-31T22"), (m, "2027-01-01T06"), (k + .5, "2027-01-01T11")], "edge1", [("L", ERIC, FRI, a, m + .2)], temp=True, note="Colours show temperature. Blue-white is rain and snow. " + MADE, wind=1.1); v = path([(a - 1, -7, 52, 1500), (k + 1, -3, 51.8, 850)])(t); rise(im, t, m, 1e9, 84, 800, "The mild side: rain", "d", 84, WARM); rise(im, t, c, 1e9, 84, 930, "The cold side: snow", "d", 84, SNOW); return im
    n, s = cue("edge2", "here", .15, 0) - .3, cue("edge2", "here", .5, 1) - .3; return twin(t, k, [("north", ("Further north", "Birmingham gets it"), SNOW, n), ("south", ("Further south", "Bristol, Swindon get it"), WARM, s)], [(k - .5, "2027-01-01T03"), (z + .5, "2027-01-01T13")], view=(-2.4, 51.9, 860), towns=("London", "Birmingham", "Bristol", "Swindon"))
def cold(t):
    a, k, z = S_("cold"), b0("cold2") - .3, Z_("cold")
    if br(t) < k: return flow(t, path([(a - 1, -3, 54, 2500), (k + 1, -3.5, 55.2, 1900)]), [(a - .5, "2027-01-01T14"), (k + .5, "2027-01-03T06")], "cold", wind=1.1, temp=True)
    L = {n: cue("cold2", n.lower(), q) - .3 for n, q in (("Inverness", .38), ("Manchester", .45), ("Glasgow", .5), ("Birmingham", .6), ("London", .64))}; r = max(L.values()) + .8; L.update({c: r + .12 * i for i, c in enumerate(("Edinburgh", "Newcastle", "Belfast", "Norwich", "Cardiff", "Plymouth"))}); return bands(t, "monmin", "temp", path([(k - 1, -7.4, 55.3, 1440), (z + 1, -7.0, 54.9, 1310)]), k, L, title="Sunday night's frost", sub="Middle of the 51, coldest by 9 am on Monday", size=92)
LOWA = (-40, 50, -5, 66)
def nxt(t):
    a, k, k3, z = S_("next"), b0("next2") - .3, b0("next3") - .3, Z_("next"); m = cue("next1", "monday", .65)
    if br(t) < k: return jet(t, path([(a - 1, -36, 52, 4300), (k + 1, -22, 54, 3500)]), [(a - .5, "2027-01-02T12"), (m, "2027-01-04T06"), (k + .5, "2027-01-04T15")], "next1", [("L", LOWA, "2027-01-04T12", m - 2.5, 1e9)], title="The Atlantic wakes up", sub="Jet stream, Saturday to Monday", press_=.55)
    if br(t) < k3: e, f, g = cue("next2", "this", .42) - .3, cue("next2", "other", .75) - .4, cue("next2", "american", .82) - .4; return models(t, k, [("hr", "Europe", "ECMWF, main model", e), ("aifs", "Europe", "ECMWF, second model", f), ("gfs", "America", "GFS", g)], [(k - .5, "2027-01-04T12"), (e - .2, "2027-01-05T06"), (e + 1.6, "2027-01-05T12"), (k3 + .5, "2027-01-05T14")], view=(-4.0, 56.6, 2500), temp=False, storm=((-20, 50, 6, 65), "2027-01-05T12"), note="Lines join equal air pressure. Blue is rain, white is snow. ECMWF open data and NOAA GFS")
    return lights(t, "tuesday", path([(k3 - 1, -9, 57.2, 2900), (z + 1, -8, 56.8, 2500)]), k3, 3.2, "Where will it be?", "Tuesday lunchtime, in all 51 forecasts")
def end_(t):
    a = S_("end"); k = b0("end2") - .1; q, p, r, f, w = cue("end1", "snow", .1) - .3, cue("end1", "rain", .32) - .3, cue("end1", "winds", .5) - .5, cue("end1", "frost", .72) - .4, cue("end1", "milder", .9) - .4; l, l2 = cue("end2", "friday", .5) - 1.4, cue("end2", "tuesday", .62) - .3
    im = flow(t, path([(a - 1, -7, 52.6, 1500), (k, -4, 53, 1500), (DUR + 1, -3, 54, 2300)]), [(a - .5, "2026-12-31T23"), (k, "2027-01-01T12"), (IDENT, "2027-01-02T04"), (DUR + .5, "2027-01-02T12")], "end1", title="Friday and after", until=k, clock=False)
    if t < k + 1: [rise(im, t, s, k, 72, 660 + i * 118, x, "d", 82, c) for i, (s, x, c) in enumerate(((q, "Snow: Welsh hills to the Chilterns", SNOW), (p, "Rain: to the south of that", (176, 218, 255)), (r, "Wind: the far south-west", WARM), (f, "Hard frost: Sunday night", (206, 214, 255)), (w, "Then milder and wetter", IVORY)))]
    rise(im, t, l, IDENT + .1, 72, 58, "Friday: look out of the window", "d", 118); rise(im, t, l2, IDENT + .1, 72, 200, "Tuesday: look again on Sunday", "d", 118, SAND); return ident(t, im)
CUT = [(0, hook, 0), (b0("hook2") - .25, hook, .4), (b0("hook3") - .25, hook, .4), (S_("who"), who, .5), (b0("who2") - .3, who, .5), (b0("who3") - .25, who, .5), (cue("who3", "air", .42) - .4, who, .5), (S_("wind"), wind, .5), (cue("wind1", "gusts", .3) - .4, wind, .5), (S_("atl"), atl, .5), (b0("atl2") - .3, atl, .5), (b0("atl3") - .3, atl, .5), (S_("edge"), edge, .5), (b0("edge2") - .3, edge, .5), (S_("cold"), cold, .5), (b0("cold2") - .3, cold, .5), (S_("next"), nxt, .5), (b0("next2") - .3, nxt, .5), (b0("next3") - .3, nxt, .5), (S_("end"), end_, .5)]
if __name__ == "__main__": run(CUT)
