"""Britain's next ten days, from 30 December 2026: which scene comes when. The scenes themselves are in ../../show.py.
python film.py --stills OUT t t | --sheet OUT | --part i n OUT | --clip a b FILE | --motion a b   (UTJ_H=720 to look, 1440 for the film)"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.environ["N10_FILM"] = HERE; sys.path.insert(0, os.path.join(HERE, "..", "..")); from show import *
T = J["town"]; UK = ["London", "Plymouth", "Cardiff", "Birmingham", "Norwich", "Manchester", "Newcastle", "Edinburgh", "Glasgow", "Inverness", "Belfast"]; pc = lambda n: (lambda c: f"{T[n][c] / 51 * 100:.0f}%"); FRI = "2027-01-01T12"
J["hist"] = J["hist"][-6:]; Z["hist_t"], Z["hist_m"] = Z["hist_t"][-6:], Z["hist_m"][-6:]      # the last six forecasts of Monday lunchtime
def crossing(L=-3.0):
    """where each of the 51 has the storm as it passes 3 degrees west: {member: latitude}"""
    o = {}
    for i, t in enumerate(J["tracks"]["friday"]):
        if t and t[0][1] <= L <= t[-1][1]: k = next(k for k in range(1, len(t)) if t[k][1] >= L); u = (L - t[k - 1][1]) / (t[k][1] - t[k - 1][1]); o[i] = t[k - 1][2] + u * (t[k][2] - t[k - 1][2])
    return o
CR = crossing(); SOUTH, MID, NORTH = [i for i in CR if CR[i] <= 50.6], [i for i in CR if 50.6 < CR[i] <= 52.5], [i for i in CR if CR[i] > 52.5]; _o = sorted(CR, key=CR.get); LOWQ, HIGHQ = _o[:len(_o) // 4], _o[-(len(_o) // 4):]
def hook(t):
    """the storm coming in, all 51; then the same Friday three times"""
    k, k3 = b0("hook2") - .3, b0("hook3") - .25
    if br(t) < k: return trails(t, "friday", path([(-1, -13, 53.4, 2500), (k + 1, -7, 53, 1900)]), [(-.5, "2026-12-31T18"), (k + .6, "2027-01-01T13")], "New Year's Day", "One storm, 51 forecasts of where it goes", mark=FRI, warm=(49.3, 53.5))
    if br(t) < k3: p, q, r = k + .1, cue("hook2", "one", .37, 0) - .5, cue("hook2", "one", .78, 1) - .5; return twin(t, k, [("midlands", ("Birmingham", "gets the snow"), SNOW, p), ("london", ("London", "gets the snow"), SNOW, q), ("nobody", ("Neither", "it slips past to the south"), WARM, r)], [(k - .5, "2027-01-01T04"), (r, "2027-01-01T09"), (k3 + .5, "2027-01-01T11")], view=(-2.6, 52.9, 1120), towns=("London", "Birmingham"), note="Three of the 51. Lines join equal air pressure. Blue is rain, white is snow. " + MADE)
    return flow(t, path([(k3 - 1, -12, 54.5, 2900), (S_("eve") + 1, -9, 55, 2600)]), [(k3 - .5, "2026-12-31T16"), (S_("eve") + 1, "2027-01-01T08")], "hook", [("L", (-22, 49, -7, 56), "2027-01-01T03", k3, 1e9)], title="Who gets it, and what gives it away?", clock=False)
def eve(t):
    a, z, k = S_("eve"), Z_("eve"), b0("eve2") - .3
    if br(t) < k: return flow(t, path([(a - 1, -9, 56, 2700), (k + 1, -5.5, 56, 1900)]), [(a - .5, "2026-12-30T12"), (k + .5, "2026-12-31T16")], "eve", [("L", (-12, 54, 10, 64), "2026-12-31T06", a + .4, 1e9)])
    c = {n: cue("eve2", n.lower(), q) - .25 for n, q in (("London", .25), ("Manchester", .3), ("Glasgow", .45))}; r = max(c.values()) + 1.2; c.update({n: r + .1 * i for i, n in enumerate(q for q in UK if q not in c)}); return bands(t, "eve", "temp", path([(k - 1, -7.4, 55.3, 1460), (z + 1, -7.0, 54.9, 1320)]), k, c, title="Midnight on New Year's Eve", sub="Middle of the 51", size=92)
def storm(t):
    a, z = S_("storm"), Z_("storm"); k = b0("storm2"); m, s = k + .1, cue("storm2", "seventeen|17", .36) - .4; w = cue("storm2", "three|3", .66) - .4
    def lab(im, v):
        for g, sec, off, col, words in ((MID, m, s, WARM, "Wales and southern England"), (SOUTH, s, w, HOT, "Channel or France"), ([i for i in range(51) if i not in CR], w, 1e9, IVORY, "Late, or not at all")): text(im, 84, 800, str(len(g)), "d", 210, col, fade(t, sec, off, .4, .3)); text(im, 94, 1035, words, "s", 54, IVORY, fade(t, sec + .1, off, .4, .3))
    return trails(t, "friday", path([(a - 1, -22, 54, 3300), (k, -9, 53, 2300), (z + 1, -5.0, 52.2, 1900)]), [(a - .5, "2026-12-31T06"), (k - .5, "2027-01-01T11"), (z + .5, "2027-01-01T18")], "Where does it cross?", "The same storm in all 51 forecasts", [(MID, m), (SOUTH, s), ([i for i in range(51) if i not in CR], w)], mark=FRI, warm=(49.3, 53.5), tail=lab)
def side_(t):
    a, k, g, z = S_("side"), b0("side2") - .3, b0("side3") - .3, Z_("side"); w = cue("side3", "south-western", .5) - .5; cam = path([(a - 1, -7.2, 54.4, 1420), (k + 1, -6.2, 53.4, 1180)]); cam2 = path([(g - 1, -7.2, 54.2, 1420), (z + 1, -6.4, 53.4, 1200)]); rest = lambda L, s: {**{c: s + .12 * i for i, c in enumerate(q for q in UK if q not in L)}, **L}
    if br(t) < k: L = {n: cue("side1", n.lower(), q) - .3 for n, q in (("Birmingham", .62), ("Manchester", .75), ("London", .87), ("Cardiff", .92))}; im = bands(t, "snowfri", "chance", cam, a, {**{c: a + 1.4 + .12 * i for i, c in enumerate(("Edinburgh", "Glasgow", "Belfast", "Newcastle", "Norwich", "Plymouth"))}, **L}, pc("snowfri"), title="Who gets the snow?", sub="Chance of snow on New Year's Day: at least 1 mm, once melted", size=92); v = cam(t); tag(im, v, -3.75, 52.25, "92%", "Hills of mid Wales", fade(t, cue("side1", "wales", .5) - .3), SNOW, 92, "r", shift=(0, -14)); return im
    if br(t) < g: return twin(t, k, [("london", ("Falling at 1 to 2°", "London: most of it would melt"), WARM, cue("side2", "london", .05) - .4), ("midlands", ("Falling at just under 1°", "Birmingham: a better chance of settling"), SNOW, cue("side2", "birmingham", .55) - .4)], [(k - .5, "2027-01-01T06"), (g + .5, "2027-01-01T13")], view=(-2.6, 52.6, 900), towns=("London", "Birmingham"))
    if br(t) < w: L = {"London": cue("side3", "london", .4) - .3}; return bands(t, "rainfri", "wet", cam2, g, rest(L, g + 1), pc("rainfri"), title="New Year's Day: a wet one?", sub="Chance of 5 mm of rain or more on Friday", size=92)
    L = {"Plymouth": cue("side3", "plymouth", .75) - .3}; return bands(t, "gustfri", "chance", cam2, w, {**L, **{c: L["Plymouth"] + .9 + .1 * i for i, c in enumerate(["Cardiff", "London", "Birmingham", "Manchester", "Belfast", "Norwich"])}}, pc("gustfri"), title="Gusts over 50 mph", sub="Chance between 3 am on Friday and 6 am on Saturday", size=92)
def why(t):
    a, k, z = S_("why"), b0("why2") - .2, Z_("why"); n = cue("why1", "deep", .3) - .5
    def lab(im, v):
        hp = lambda L: np.mean([q[3] for i in L for q in J["tracks"]["friday"][i] if q[0] == int(hr("2026-12-31T12"))]); e, f = fade(t, n, k), fade(t, k + .2)
        text(im, 84, 860, f"{hp(HIGHQ):.0f} hPa", "d", 150, COLD, e); text(im, 94, 1040, "at Thursday midday: goes north", "s", 52, IVORY, e); text(im, 84, 860, f"{hp(LOWQ):.0f} hPa", "d", 150, WARM, f); text(im, 94, 1040, "at Thursday midday: goes south", "s", 52, IVORY, f)
    c = [(a - .5, "2026-12-31T09"), (n + 1.0, "2026-12-31T12"), (n + 3.0, "2026-12-31T15"), (k - .5, "2027-01-01T15")]; d = [(k - .5, "2026-12-31T09"), (k + 2.5, "2026-12-31T14"), (z - 2.5, "2027-01-01T15"), (z + .6, "2027-01-01T20")]; one = br(t) < k
    return trails(t, "friday", path([(a - 1, -20, 54.5, 2900), (z + 1, -11, 53, 2400)]), c if one else d, "Deep by Thursday lunchtime?" if one else "Or slow to get going?", "The quarter of forecasts that go furthest north" if one else "The quarter that go furthest south", [(HIGHQ, a - 5)] if one else [(LOWQ, k - 5)], mark=FRI, warm=(49.3, 53.5), tail=lab)
def mods(t):
    a, z = S_("mods"), Z_("mods"); g = cue("mods1", "american", .5) - .4; e = cue("mods1", "europe's|europes", .12) - .3; return models(t, a, [("hr", "Europe", "ECMWF, main model", e), ("aifs", "Europe", "ECMWF, second model", e + .6), ("gfs", "America", "GFS", g)], [(a - .5, "2026-12-31T22"), (g + 1, "2027-01-01T08"), (z + .5, "2027-01-01T13")], view=(-3.2, 52.6, 1900), temp=False, storm=((-18, 48, 4, 54), "2027-01-01T12"), note="Lines join equal air pressure. Blue is rain, white is snow. ECMWF open data and NOAA GFS")
def cold(t):
    a, k, z = S_("cold"), cue("cold1", "sunday", .5) - .5, Z_("cold")
    if br(t) < k: return flow(t, path([(a - 1, -3, 54.5, 2500), (k + 1, -3.5, 55.4, 2000)]), [(a - .5, "2027-01-01T20"), (k + .5, "2027-01-03T03")], "cold", wind=1.1, temp=True)
    L = {n: cue("cold1", n.lower(), q) - .3 for n, q in (("Glasgow", .66), ("Inverness", .72), ("Birmingham", .8), ("Manchester", .84), ("Edinburgh", .93), ("London", .97))}; r = max(L.values()) + .7; L.update({c: r + .1 * i for i, c in enumerate(q for q in UK if q not in L)}); return bands(t, "dawn", "temp", path([(k - 1, -7.4, 55.3, 1440), (z + 1, -7.0, 54.9, 1320)]), k, L, title="Sunday morning", sub="Middle of the 51, coldest between midnight and 9 am", size=92)
def last(t):
    a, k, z = S_("last"), b0("last2") - .3, Z_("last")
    if br(t) < k: return bands(t, "frost", "chance", path([(a - 1, -7.2, 55.2, 1420), (k + 1, -6.9, 54.8, 1300)]), a, {c: a + 1.2 + .12 * i for i, c in enumerate(UK)}, lambda n: f"{T['frost'][n]}", title="How many of the 51 freeze?", sub="Sunday 3 January, midnight to 9 am", size=92)
    n = len(J["hist"]); return tiles(t, k, "London", "2027-01-04T12", {i: cue("last2", w, q, c) - .3 for i, w, q, c in ((0, "three|3", .68, 0), (1, "seven|7", .76, 0), (2, "five|5", .82, 0), (4, "seven|7", .9, 1), (5, "five|5", .97, 1))}, "Six forecasts of one Monday", "London at midday on 4 January, as forecast on:")
def nxt(t):
    a, k, z = S_("next"), b0("next2") - .3, Z_("next"); s = cue("next1", "perhaps", .45) - .4
    if br(t) < s: return flow(t, path([(a - 1, -14, 55.5, 2900), (s + 1, -8, 55.5, 2300)]), [(a - .5, "2027-01-03T06"), (s + .5, "2027-01-04T18")], "next", temp=True)
    if br(t) < k: L = {"Glasgow": cue("next1", "glasgow", .97) - .5}; L.update({c: s + 1 + .12 * i for i, c in enumerate(["Edinburgh", "Newcastle", "Manchester", "Belfast", "Inverness", "Birmingham", "London", "Cardiff"])}); return bands(t, "snowmon", "chance", path([(s - 1, -7.2, 55.2, 1420), (k + 1, -6.8, 55.0, 1330)]), s, L, pc("snowmon"), title="Chance of a centimetre of snow", sub="Sunday 6 pm to Monday 6 pm", size=92)
    return rope(t, "London", k, [(k - .5, 6), (cue("next2", "tuesday", .08) + .6, "2027-01-05T12"), (z - 1.5, 238), (z + 1, 240)], "2027-01-05T12", (), "London, all 51 forecasts", last="2027-01-08T15", yr=(-5, 15), ticks=(-4, 0, 4, 8, 12))
def end_(t):
    a = S_("end"); k = b0("end2") - .1; p, q, r = cue("end1", "south", .55) - .4, cue("end1", "snow", .7) - .3, cue("end1", "frozen", .9) - .3; l = cue("end2", "look", .3) - .3
    im = flow(t, path([(a - 1, -12, 54, 2700), (k, -5, 53.5, 2150), (DUR + 1, -3, 54.5, 2500)]), [(a - .5, "2026-12-31T20"), (k, "2027-01-01T13"), (IDENT, "2027-01-02T08"), (DUR + .5, "2027-01-02T16")], "end1", title="Friday: a storm", until=k, clock=False)
    if t < k + 1: [rise(im, t, s, k, 72, 760 + i * 125, x, "d", 84, c) for i, (s, x, c) in enumerate(((p, "Most likely across the south", WARM), (q, "Snow possible along its northern edge", SNOW), (r, "A frozen weekend behind it", COLD)))]
    rise(im, t, l, IDENT + .1, 72, 58, "Look again on Thursday evening", "d", 132); return ident(t, im)
CUT = [(0, hook, 0), (b0("hook2") - .3, hook, .4), (b0("hook3") - .25, hook, .4), (S_("eve"), eve, .5), (b0("eve2") - .3, eve, .5), (S_("storm"), storm, .5), (S_("side"), side_, .5), (b0("side2") - .3, side_, .5), (b0("side3") - .3, side_, .5), (cue("side3", "south-western", .5) - .5, side_, .5), (S_("why"), why, .5), (b0("why2") - .2, why, .5), (S_("mods"), mods, .5), (S_("cold"), cold, .5), (cue("cold1", "sunday", .5) - .5, cold, .5), (S_("last"), last, .5), (b0("last2") - .3, last, .5), (S_("next"), nxt, .5), (cue("next1", "perhaps", .45) - .4, nxt, .5), (b0("next2") - .3, nxt, .5), (S_("end"), end_, .5)]
if __name__ == "__main__": run(CUT)
