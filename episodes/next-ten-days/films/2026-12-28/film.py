"""Britain's next ten days, from 28 December 2026: which scene comes when. The scenes themselves are in ../../show.py.
python film.py --stills OUT t t | --sheet OUT | --part i n OUT | --clip a b FILE | --motion a b   (UTJ_H=720 to look, 1440 for the film)"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.environ["N10_FILM"] = HERE; sys.path.insert(0, os.path.join(HERE, "..", "..")); from show import *
T = J["town"]; UK = ["London", "Plymouth", "Cardiff", "Birmingham", "Norwich", "Manchester", "Newcastle", "Edinburgh", "Glasgow", "Inverness", "Belfast"]; SUN, MON_ = "2027-01-03T07", "2027-01-04T12"; pc = lambda n: (lambda c: f"{T[n][c] / 51 * 100:.0f}%")
def hook(t):
    """this Sunday, frozen; then the same Monday twice"""
    k = b0("hook2") - .3; k3 = b0("hook3") - .25
    if br(t) < k: a = -1.0; return bands(t, "dawn", "temp", path([(-1, -7.4, 55.1, 1500), (k + 1, -6.8, 54.6, 1290)]), a, UK, title="Sunday 3 January", sub="The coldest it gets between midnight and 9 am")
    if br(t) < k3: p, q = cue("hook2", "version|this", .42) - .3, cue("hook2", "one", .62) - .2; return pair(t, k, [("frozen", "Still frozen at midday", COLD, p), ("warm", "Mild, with rain about", WARM, q)], MON_, "London")
    return flow(t, path([(k3 - 1, -6, 55.5, 2300), (Z_("hook") + 1, -8, 55.5, 2600)]), [(k3 - .5, "2027-01-03T00"), (Z_("hook") + 1, "2027-01-04T00")], "hook", title="How cold? And for how long?", clock=False, temp=True)
def week(t):
    a, z = S_("week"), Z_("week"); w = cue("week2", "wednesday", .1); e = cue("week2", "eve", .8); m = [("L", (-16, 54, 6, 66), "2026-12-30T15", w - .8, 1e9), ("H", (-40, 32, -8, 52), "2026-12-29T12", a + .6, w + 1)]
    im = flow(t, path([(a - 1, -17, 52, 3500), (w - 1, -11, 54, 3100), (z + 1, -4, 55.8, 2350)]), [(a - .5, "2026-12-28T06"), (w - .6, "2026-12-29T14"), (w + 3.5, "2026-12-30T16"), (e, "2026-12-31T10"), (z + .5, "2026-12-31T20")], "week", m); g = cue("week1", "ten|10", .8) - .3
    v = path([(a - 1, -17, 52, 3500), (w - 1, -11, 54, 3100), (z + 1, -4, 55.8, 2350)])(t); la, lo = CITY["London"]; tag(im, v, lo, la, "11°", "London", fade(t, g, w), WARM, 100); tag(im, v, lo, la, "6°", "London", fade(t, e - .1), COLD, 100); return im
def storm(t):
    a, z = S_("storm"), Z_("storm"); k = cue("storm1", "lights", .2) - .4; g = b0("storm2") - .2; cam = path([(a - 1, -9, 53.6, 2250), (g, -7.5, 53.2, 1950), (z + 1, -6.5, 52.0, 1500)])
    def more(im, v): la, lo = CITY["Plymouth"]; f = fade(t, cue("storm2", "plymouth", .2) - .2); tag(im, v, lo, la, f"{T['gustfri']['Plymouth'] / 51 * 100:.0f}%", "Plymouth: gusts over 50 mph", f, BLUE, 116, "r", 46)
    return lights(t, "friday", cam, k, max(cue("storm1", "42|forty-two|forty", .6) + .4 - k, 3.0), "New Year's Day, midday", f"Where each forecast puts the storm: {sum(p is not None for p in J['lows']['friday'])} lights", tail=more)
def door(t):
    a, z = S_("door"), Z_("door"); k = b0("door2"); m = [("L", (-12, 46, 8, 54), "2027-01-01T14", a, 1e9), ("P", "Birmingham", None, k + .8, 1e9)]; return flow(t, path([(a - 1, -3, 54.5, 2700), (k, -2, 56, 2550), (z + 1, -3.5, 55.2, 2000)]), [(a - .5, "2027-01-01T09"), (k - .3, "2027-01-02T12"), (z + .5, "2027-01-03T06")], "door", m, wind=1.1, temp=True)
def dawn(t):
    a, k = S_("dawn"), b0("dawn2") - .3; cam = path([(a - 1, -7.4, 55.3, 1460), (Z_("dawn") + 1, -7.0, 54.8, 1300)])
    if br(t) < k:
        c = {n: cue("dawn1", n.lower(), q) - .25 for n, q in (("Inverness", .28), ("Glasgow", .33), ("Edinburgh", .42), ("Manchester", .46), ("London", .5), ("Plymouth", .8))}; im = bands(t, "dawn", "temp", cam, a, c, title="Sunday morning", sub="Middle of the 51, coldest between midnight and 9 am", size=96, shift={"Edinburgh": (0, 26), "Glasgow": (0, 30), "Inverness": (0, -14)}); v = cam(t); A = Z["map_dawn"][:40, 60:100]; i, j = np.unravel_index(A.argmin(), A.shape); f = fade(t, cue("dawn1", "eight|8|minus", .66, 2 if len([1 for w in BT["dawn1"]["words"] if w[2].lower().strip(".,") == "minus"]) > 2 else 0) - .3); tag(im, v, (60 + j) / 4 - 25, 66 - i / 4, deg(A.min() * .1), "Highlands", f, COLD, 96); return im
    c = {n: cue("dawn2", n.lower(), q) - .2 for n, q in (("Inverness", .25), ("Manchester", .5), ("London", .65))}; rest = max(c.values()) + 1.6; c.update({n: rest + .1 * i for i, n in enumerate(("Belfast", "Edinburgh", "Newcastle", "Norwich", "Birmingham", "Cardiff", "Plymouth"))}); return bands(t, "frost", "chance", cam, k, c, lambda n: f"{T['frost'][n]}", title="How many of the 51 freeze?", sub="Sunday 3 January, midnight to 9 am", size=100)
def rope_(t):
    a, k3 = S_("rope"), b0("rope3") - .25; k = b0("rope2"); m = cue("rope1", "monday", .95)
    if br(t) >= k3: return tiles(t, k3, "London", MON_, {3: cue("rope3", "one", .55, 1) - .4, 5: cue("rope3", "seven|7", .97) - .3}, "Six forecasts of one Monday", "London at midday on 4 January, as forecast on:")
    F, W_ = J["groups"]["frozen"][0], J["groups"]["warm"][0]; keys = [(a - .5, 6), (cue("rope1", "friday", .7), "2027-01-01T20"), (cue("rope1", "cold", .88), "2027-01-03T08"), (m + 1.2, MON_), (k + 6.5, "2027-01-06T12"), (k3 + 1, "2027-01-06T14")]; return rope(t, "London", a, keys, MON_, [(F, cue("rope2", "freezing", .45) - .4, "0°", "down"), (W_, cue("rope2", "ten|10", .6, 1) - .3, "10°", "up")], "London, all 51 forecasts")
def why(t):
    a, k, z = S_("why"), b0("why2") - .3, Z_("why"); return roads(t, a, [("mild", ("The mild way", "Deep low, strong west wind"), WARM, cue("why1", "mildest", .4) - .4, k), ("cold", ("The cold way", "Weaker low, the cold hangs on"), COLD, k, 1e9)], [(a - .5, "2027-01-03T00"), (z + .5, "2027-01-04T18")], marks={"mild": [("L", (-32, 57, 8, 68), "2027-01-04T06")], "cold": [("L", (-32, 57, 4, 70), "2027-01-04T06")]}, town="London")
def mods(t):
    a, z = S_("mods"), Z_("mods"); g = cue("mods1", "american", .62) - .4; e = cue("mods1", "europe's|europes", .3) - .3; return models(t, a, [("hr", "Europe", "ECMWF, main model", e), ("aifs", "Europe", "ECMWF, second model", e + .6), ("gfs", "America", "GFS", g)], [(a - .5, "2027-01-03T06"), (g, "2027-01-04T14"), (z + .5, "2027-01-06T12")])
def monday(t):
    a, k, k2, z = S_("mon"), cue("mon1", "but", .38) - .3, b0("mon2") - .3, Z_("mon"); cam = path([(a - 1, -7.4, 55.2, 1480), (k2, -6.7, 54.8, 1260)])
    if br(t) < k: L = {"London": cue("mon1", "london", .3) - .3}; L.update({c: L["London"] + .9 + .1 * i for i, c in enumerate(["Plymouth", "Cardiff", "Birmingham", "Manchester", "Newcastle", "Edinburgh", "Glasgow", "Inverness", "Belfast", "Norwich"])}); return bands(t, "wetmon", "wet", cam, a, L, pc("wetmon"), title="Monday: chance of rain", sub="At least 1 mm between Sunday 6 pm and Monday 6 pm", size=92)
    if br(t) < k2: L = {"Manchester": cue("mon1", "manchester", .8) - .3, "Glasgow": cue("mon1", "better", .9) - .1}; L.update({c: L["Glasgow"] + .6 + .1 * i for i, c in enumerate(["London", "Newcastle", "Edinburgh", "Inverness", "Belfast", "Birmingham", "Cardiff"])}); return bands(t, "snowmon", "chance", cam, k, L, pc("snowmon"), title="Chance of a centimetre of snow", sub="Sunday 6 pm to Monday 6 pm", size=92)
    return flow(t, path([(k2 - 1, -4.4, 54.8, 1500), (z + 1, -3.2, 54.4, 1250)]), [(k2 - .5, "2027-01-03T20"), (z + .5, "2027-01-04T09")], "ice", temp=True, title="Rain on frozen ground", sub="One way it could go: the main forecast, Sunday night", clock=False, wind=.8)
def euro(t):
    a, z = S_("euro"), Z_("euro"); cam = path([(a - 1, 8.5, 47.4, 1500), (z + 1, 7.6, 46.3, 960)]); v = cam(t); A = Z["map_snow10"]; s = A[76:88, 124:136]; i, j = np.unravel_index(s.argmax(), s.shape); m = s.max() * .1; im = bands(t, "snow10", "snow", cam, a, (), title="New snow by 6 January", sub="Middle of the 51. About 1 cm for every 1 mm of water"); f = fade(t, cue("euro1", "blanc", .35) - .3); tag(im, v, (124 + j) / 4 - 25, 66 - (76 + i) / 4, f"{m / 100:.1f} m", "around Mont Blanc", f, IVORY, 130, "l", 50); return im
def end_(t):
    """the two days in one picture, what to do, and the ident"""
    a = S_("end"); w = cue("end1", "low", .45) - .3; p, q = cue("end1", "deepens", .56) - .3, cue("end1", "doesn't|doesnt", .82) - .3; k = b0("end2") - .1; l = cue("end2", "look", .2) - .3
    im = flow(t, path([(a - 1, -5, 56.5, 2300), (w, -9, 58.6, 2450), (DUR + 1, -12, 59.6, 2700)]), [(a - .5, "2027-01-03T04"), (IDENT, "2027-01-03T22"), (DUR + .5, "2027-01-04T06")], "end1", [("L", (-42, 56, -8, 70), "2027-01-03T12", w, IDENT)], temp=True, title="Sunday: frozen", until=k, clock=False)
    if t < k + 1: rise(im, t, p, k, 72, 830, "If it deepens: mild Monday", "d", 84, WARM); rise(im, t, q, k, 72, 955, "If it doesn't: cold for longer", "d", 84, COLD)
    rise(im, t, l, IDENT + .1, 72, 58, "Look again on Sunday evening", "d", 132); return ident(t, im)
CUT = [(0, hook, 0), (b0("hook2") - .3, hook, .4), (b0("hook3") - .25, hook, .4), (S_("week"), week, .5), (S_("storm"), storm, .5), (S_("door"), door, .5), (S_("dawn"), dawn, .5), (b0("dawn2") - .3, dawn, .5), (S_("rope"), rope_, .5), (b0("rope3") - .25, rope_, .4), (S_("why"), why, .5), (S_("mods"), mods, .5), (S_("mon"), monday, .5), (cue("mon1", "but", .38) - .3, monday, .5), (b0("mon2") - .3, monday, .5), (S_("euro"), euro, .5), (S_("end"), end_, .5)]
if __name__ == "__main__": run(CUT)
