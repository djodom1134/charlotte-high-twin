"""School furniture and grounds equipment as shared meshes, and how rooms are furnished."""
import numpy as np, shapely
from shapely.geometry import LineString, Point, box as sbox, Polygon
from .kit import box, bar, tube, lathe, disc, place, cards, tree, shrub, tuft, turn, blob
from .plan import KINDS, rail_run, muntins
from .geom import UP, E


def chair(c="plasticblue", h=.45):
    s = box(c, (-.21, -.2, h - .02), (.21, .2, h)) + place(box(c, (-.2, -.012, 0), (.2, .012, .3)), (0, .22, h + .12), tilt=turn(-10, "x"))
    for x in (-.18, .18): s += tube("steel", [(x, -.2, 0), (x, -.17, h - .03)], .011, 5) + tube("steel", [(x, .24, 0), (x, .19, h), (x, .23, h + .36)], .011, 5)
    return s


def desk(top="laminate"):
    s = box(top, (-.33, -.25, .72), (.33, .25, .745)) + box("steel", (-.27, -.2, .6), (.27, .18, .61))
    for x in (-.29, .29):
        for y in (-.2, .2): s += tube("steel", [(x, y, 0), (x, y, .72)], .012, 5)
    return s


def table(w, d, h=.74, top="laminate", leg="black", t=.03):
    s = box(top, (-w / 2, -d / 2, h - t), (w / 2, d / 2, h))
    for x in (-w / 2 + .07, w / 2 - .07):
        for y in (-d / 2 + .07, d / 2 - .07): s += box(leg, (x - .02, y - .02, 0), (x + .02, y + .02, h - t))
    return s


def octagon():
    a = np.radians(22.5 + 45 * np.arange(8)); s = []
    pts = [(np.cos(t) * .82, np.sin(t) * .82) for t in a]
    from .geom import tess
    v, t = tess(Polygon(pts)); s.append(("epoxy", np.c_[v, np.full(len(v), .91)], np.tile(UP, (len(v), 1)), v, t))
    for p, q in zip(pts, pts[1:] + pts[:1]): s += bar("epoxy", (*p, .89), (*q, .89), .02, .04)
    s += box("oaklight", (-.42, -.42, 0), (.42, .42, .87)) + tube("steel", [(0, 0, .91), (0, 0, 1.15), (.1, 0, 1.2), (.15, 0, 1.1)], .012, 6)
    return s


def cafe_table():
    s = box("laminate", (-1.8, -.38, .72), (1.8, .38, .75)) + bar("steel", (-1.6, 0, .35), (1.6, 0, .35), .05)
    for x in np.linspace(-1.5, 1.5, 6):
        for y in (-.62, .62): s += lathe("plasticblue", [(0, .4), (.16, .41), (.16, .43), (0, .44)], 12) and place(lathe("plasticblue", [(.15, .41), (.165, .43), (.15, .45), (0, .45)], 12), (x, y, 0)); s += tube("steel", [(x, y, .42), (x, y * .6, .3), (x, 0, .35)], .014, 5)
    for x in (-1.3, 0, 1.3): s += box("steel", (x - .03, -.3, .0), (x + .03, .3, .05)) + box("steel", (x - .02, -.02, .05), (x + .02, .02, .72))
    return s


def toilet():
    return blob("porcelain", (.38, .5, .4)) and box("porcelain", (-.18, -.52, .1), (.18, -.02, .4)) + box("black", (-.19, -.53, .4), (.19, -.03, .43)) + box("steel", (-.05, -.04, .5), (.05, .02, .75))


def stall(w=.95, d=1.55):
    return box("partition", (-w / 2 - .012, -d, .3), (-w / 2 + .012, 0, 1.8)) + box("partition", (-w / 2, -d - .012, .3), (-w / 2 + .16, -d + .012, 1.8)) + box("partition", (w / 2 - .16, -d - .012, .3), (w / 2, -d + .012, 1.8)) + box("partition", (-w / 2 + .17, -d - .01, .3), (w / 2 - .17, -d + .01, 1.78)) + toilet()


def sink(): return box("porcelain", (-.25, -.46, .7), (.25, 0, .86)) + tube("steel", [(0, -.06, .86), (0, -.06, 1.0), (0, -.18, 1.0)], .012, 6) + box("mirror", (-.25, -.012, 1.05), (.25, -.002, 1.75))
def urinal(): return box("porcelain", (-.2, -.34, .5), (.2, 0, 1.15)) + tube("steel", [(0, -.05, 1.15), (0, -.05, 1.35)], .015, 6)


def locker_run(n=6, w=.305, h=1.83):
    s = box("navy", (0, -.4, .1), (n * w, 0, h)) + box("black", (0, -.38, 0), (n * w, 0, .1))
    for i in range(n): s += box("navyrail", (i * w + .01, -.41, .12), ((i + 1) * w - .01, -.4, h - .02)) + box("steel", (i * w + w - .06, -.425, 1.0), (i * w + w - .04, -.41, 1.12))
    return s


def shelf(w=.92, h=2.1, d=.3, two=False):
    s = []; rng = np.random.default_rng(int(h * 10))
    for y0, y1 in ([(-d, 0), (0, d)] if two else [(-d, 0)]):
        s += box("oaklight", (-w / 2, y0, 0), (-w / 2 + .025, y1, h)) + box("oaklight", (w / 2 - .025, y0, 0), (w / 2, y1, h))
        for z in np.arange(.08, h, .36): 
            s += box("oaklight", (-w / 2, y0, z), (w / 2, y1, z + .022)); x = -w / 2 + .03
            while x < w / 2 - .2 and z + .3 < h:
                b = rng.uniform(.1, .22); s += box(f"books{rng.integers(1, 4)}", (x, y0 + .04, z + .022), (x + b, y1 - .04, z + rng.uniform(.2, .29))); x += b
    if not two: s += box("oaklight", (-w / 2, -.012, 0), (w / 2, 0, h))
    return s


def seat(c):
    return box(c, (-.25, -.25, .4), (.25, .22, .5)) + place(box(c, (-.25, -.04, 0), (.25, .05, .52)), (0, .22, .42), tilt=turn(-14, "x")) + box("black", (-.28, -.15, .0), (-.25, .25, .62)) 


def sofa(w=1.8, c="navy"): return box(c, (-w / 2, -.75, .12), (w / 2, 0, .42)) + box(c, (-w / 2, -.2, .42), (w / 2, 0, .8)) + box(c, (-w / 2, -.75, .42), (-w / 2 + .15, 0, .6)) + box(c, (w / 2 - .15, -.75, .42), (w / 2, 0, .6))


def hoop(side=False):
    """A ceiling-hung backboard; the rim centre is at x=0, z=3.05 and the board behind it at +x."""
    s = box("glass", (.375, -.915, 2.9), (.39, .915, 3.97)) 
    for y in (-.915, .895): s += box("white", (.365, y, 2.9), (.4, y + .02, 3.97))
    for z in (2.9, 3.95): s += box("white", (.365, -.915, z), (.4, .915, z + .02))
    s += box("white", (.36, -.3, 3.05), (.372, -.27, 3.5)) + box("white", (.36, .27, 3.05), (.372, .3, 3.5)) + box("white", (.36, -.3, 3.47), (.372, .3, 3.5)) + box("white", (.36, -.3, 3.05), (.372, .3, 3.08))
    a = np.linspace(0, 2 * np.pi, 21); s += tube("red", np.c_[np.cos(a) * .229, np.sin(a) * .229, np.full(21, 3.05)], .01, 6, ring=True) + box("red", (.22, -.05, 3.0), (.37, .05, 3.06))
    for t in a[:-1:2]: s += tube("white", [(np.cos(t) * .229, np.sin(t) * .229, 3.05), (np.cos(t + .3) * .15, np.sin(t + .3) * .15, 2.65)], .004, 3)
    return s


def court_pole(): return place(hoop(), (0, 0, 0)) + tube("galv", [(1.5, 0, 0), (1.5, 0, 2.9), (1.2, 0, 3.3), (.4, 0, 3.4)], .06, 8)


def palm(kind, h, seed=0):
    rng = np.random.default_rng(seed); s = []
    lean = rng.normal(0, .02 * h, 2); top = np.array([*lean, h])
    r = {"royal": .24, "foxtail": .13, "sabal": .17}[kind]; prof = np.array([1.35, 1.1, 1.0, 1.08, 1.0, .8, .7])
    t = np.linspace(0, 1, 7); s += tube("palmbark" if kind != "sabal" else "bark", np.c_[lean[0] * t ** 2, lean[1] * t ** 2, h * t], r * prof, 10)
    if kind != "sabal": s += tube("crownshaft", [top, top + [0, 0, .5 * h ** .4 * .8]], [r * .75, r * .45], 9); top = top + [0, 0, .45 * h ** .4 * .8]
    n = {"royal": 15, "foxtail": 11, "sabal": 26}[kind]; L = {"royal": 3.1, "foxtail": 2.3, "sabal": 1.0}[kind]
    for i in range(n):
        a = i * 2.4 + rng.normal(0, .15); el = np.radians(75 - 95 * (i / n) + rng.normal(0, 5)); d = np.array([np.cos(a), np.sin(a), 0]); side = np.array([-np.sin(a), np.cos(a), 0])
        if kind == "sabal":
            p = top + (d * np.cos(el) + UP * np.sin(el)) * rng.uniform(.7, 1.0); s += tube("crownshaft", [top - [0, 0, .2], p], .015, 4)
            s += cards("fan", [p - (d * .5 + UP * .2)], [d * np.cos(el) * .9 + UP * (np.sin(el) - .25)], [UP], 1.35, 1.35, [d * .3 + UP])
            continue
        k = 7; pts = [top]; e = el
        for j in range(k): e -= np.radians(6 + 13 * j / k * 1.5); pts.append(pts[-1] + (d * np.cos(e) + UP * np.sin(e)) * L / k)
        pts = np.array(pts); w = .72 if kind == "royal" else .6
        for sg in (-1, 1):  # two half blades that droop from the rib
            out = pts + sg * side * w * .85 - UP * w * .42
            u = np.linspace(0, 1, k + 1); v = np.concatenate([pts, out]); uv = np.r_[np.c_[np.full(k + 1, .5), u], np.c_[np.full(k + 1, .5 + sg * .5), u]]
            i0 = np.arange(k); q = np.r_[np.c_[i0, i0 + k + 1, i0 + k + 2], np.c_[i0, i0 + k + 2, i0 + 1]]
            nn = np.tile(UP * .8 + sg * side * .4 + d * .2, (len(v), 1)); s.append(("frond", v, nn / np.linalg.norm(nn[0]), uv, q))
    return s


def lamp_post(h=9, heads=1):
    s = tube("polegrey", [(0, 0, 0), (0, 0, h)], [.09, .06], 8) + box("concrete", (-.28, -.28, 0), (.28, .28, .7))
    for k in range(heads): s += place(box("poleblack", (.05, -.18, h - .12), (.75, .18, h)) + box("white", (.2, -.14, h - .13), (.7, .14, h - .119)), heading=180 * k)
    return s


def globe_post(): return tube("poleblack", [(0, 0, 0), (0, 0, 3.4)], [.07, .045], 8) + lathe("poleblack", [(.16, 0), (.12, .2), (.08, .3)], 12) + place(blob("white", (.36, .36, .5)), (0, 0, 3.65))
def bell_post(): 
    return tube("polegrey", [(0, 0, 0), (0, 0, 6.2)], [.1, .07], 8) + tube("polegrey", [(0, 0, 6.2), (.3, 0, 6.6), (.9, 0, 6.3), (1.1, 0, 5.9)], .03, 6) + bar("polegrey", (0, 0, 5.85), (1.1, 0, 5.85), .05) + place(lathe("polegrey", [(.38, 0), (.3, .18), (.12, .4), (.05, .6)], 14), (1.1, 0, 5.2))
def stadium_light(h=24.5):
    s = tube("galv", [(0, 0, 0), (0, 0, h)], [.38, .2], 10)
    for z in (h - .3, h - 1.3): 
        s += bar("galv", (0, -2.4, z), (0, 2.4, z), .1)
        for y in np.linspace(-2.2, 2.2, 6): s += place(lathe("polegrey", [(.3, 0), (.22, .25), (.08, .4)], 10), (.25, y, z - .1), tilt=turn(-115, "y"))
    return s


def bollard(): return lathe("poleblack", [(.17, 0), (.17, .15), (.11, .22), (.1, .85), (.13, .9), (.1, .97), (.05, 1.1), (0, 1.14)], 14)
def trash(c="plasticblue"): return lathe(c, [(.24, 0), (.29, .75), (.29, .78)], 14) + lathe("black", [(.3, .78), (.28, .9), (.1, 1.0), (0, 1.0)], 14)
def picnic(): 
    s = box("navy", (-.9, -.38, .72), (.9, .38, .76))
    for y in (-.7, .7): s += box("navy", (-.9, y - .14, .42), (.9, y + .14, .46))
    for x in (-.6, .6): s += bar("poleblack", (x, -.7, .42), (x, .7, .42), .05) + tube("poleblack", [(x, -.6, 0), (x, -.2, .72)], .025, 6) + tube("poleblack", [(x, .6, 0), (x, .2, .72)], .025, 6)
    return s
def wheelstop(): return box("curb", (-.9, -.08, 0), (.9, .08, .13))
def hydrant(): return lathe("red", [(.14, 0), (.12, .1), (.11, .55), (.15, .58), (.13, .72), (0, .82)], 12) + bar("red", (-.2, 0, .45), (.2, 0, .45), .11)
def ac(): return box("galv", (-1.4, -1.0, .1), (1.4, 1.0, 1.5)) + place(lathe("poleblack", [(.45, 1.5), (.45, 1.62), (.05, 1.6)], 16), (-.6, 0, 0)) + place(lathe("poleblack", [(.45, 1.5), (.45, 1.62), (.05, 1.6)], 16), (.6, 0, 0))


def oak(h, c, seed, leaf="leaf"): return tree("bark", leaf, height=h, crown=c, base=h * .36, trunk=.05 * h ** .8, count=int(300 + 95 * c * c), size=.5 + .04 * c, limbs=9, seed=seed)


def prototypes():
    P = dict(chair=chair(), chairgrey=chair("plasticgrey"), desk=desk(), teacher=table(1.5, .76, top="oaklight") + box("oaklight", (-.7, -.3, .1), (-.3, .3, .7)), officechair=box("black", (-.25, -.25, .42), (.25, .25, .5)) + box("black", (-.22, .2, .55), (.22, .26, 1.0)) + tube("steel", [(0, 0, .05), (0, 0, .42)], .03, 6) + box("black", (-.28, -.03, .02), (.28, .03, .07)) + box("black", (-.03, -.28, .02), (.03, .28, .07)),
        octagon=octagon(), stool=lathe("oaklight", [(.17, .58), (.17, .62), (0, .62)], 14) + sum((tube("steel", [(np.cos(a) * .2, np.sin(a) * .2, 0), (np.cos(a) * .12, np.sin(a) * .12, .58)], .011, 5) for a in np.arange(4) * np.pi / 2), []),
        cafe=cafe_table(), stall=stall(), sink=sink(), urinal=urinal(), lockers=locker_run(), shelf=shelf(), lowshelf=shelf(h=1.2, two=True), tallshelf=shelf(h=2.1, two=True), sofa=sofa(), table=table(1.8, .9, top="oaklight"), roundtable=lathe("oaklight", [(.6, .71), (.62, .74), (0, .74)], 24) + lathe("black", [(.35, 0), (.05, .06), (.05, .71)], 12), counter=box("oaklight", (-.6, -.6, 0), (.6, 0, .87)) + box("epoxy", (-.62, -.63, .87), (.62, 0, .91)) + box("steel", (-.02, -.61, .5), (.02, -.6, .6)),
        monitor=box("black", (-.28, -.02, .1), (.28, .02, .45)) + box("glassdisplay", (-.26, -.025, .12), (.26, -.02, .43)) + box("black", (-.12, -.08, 0), (.12, .08, .015)) + box("black", (-.02, 0, 0), (.02, .02, .12)), workbench=table(2.4, .9, .9, "oak", "polegrey", .06), machine=box("galv", (-.5, -.4, 0), (.5, .4, 1.0)) + box("polegrey", (-.3, -.2, 1.0), (.3, .3, 1.7)), rack=box("poleblack", (-.7, -.7, 0), (-.62, .7, .08)) + box("poleblack", (.62, -.7, 0), (.7, .7, .08)) + sum((box("poleblack", (x - .04, y - .04, 0), (x + .04, y + .04, 2.3)) for x in (-.66, .66) for y in (-.6, .6)), []) + bar("steel", (-1.1, -.7, 1.3), (1.1, -.7, 1.3), .03) + sum((place(lathe("black", [(.225, 0), (.225, .06), (0, .06)], 20), (x, -.7, 1.3), tilt=turn(90, "y")) for x in (-1.0, .92)), []), bench=box("navy", (-.6, -.14, .38), (.6, .14, .46)) + box("poleblack", (-.5, -.04, 0), (-.44, .04, .38)) + box("poleblack", (.44, -.04, 0), (.5, .04, .38)), lockerbench=box("oak", (-1.2, -.12, .4), (1.2, .12, .45)) + box("steel", (-.9, -.03, 0), (-.84, .03, .4)) + box("steel", (.84, -.03, 0), (.9, .03, .4)),
        hoop=hoop(), pole_hoop=court_pole(), stand=tube("black", [(0, 0, 0), (0, 0, 1.0)], .012, 5) + place(box("black", (-.24, -.01, 0), (.24, .01, .33)), (0, 0, .95), tilt=turn(20, "x")), piano=box("black", (-.75, -.3, 0), (.75, .3, 1.2)) + box("white", (-.65, -.5, .68), (.65, -.3, .72)),
        troffer=box("troffer", (-.57, -.265, -.006), (.57, .265, -.002)) + box("white", (-.61, -.305, -.004), (.61, .305, 0)), diffuser=box("white", (-.3, -.3, -.012), (.3, .3, -.002)) + box("plasticgrey", (-.2, -.2, -.018), (.2, .2, -.012)), downlight=lathe("white", [(.1, -.004), (.12, 0)], 16) + place(disc("downlight", .1, sides=16), (0, 0, -.005), tilt=turn(180, "x")), houselight=lathe("blackwall", [(.17, -.004), (.2, 0)], 16) + place(disc("houselight", .16, sides=16), (0, 0, -.006), tilt=turn(180, "x")), highbay=lathe("white", [(.26, -.35), (.2, -.12), (.05, 0)], 16) + place(disc("highbay", .24, sides=16), (0, 0, -.33), tilt=turn(180, "x")),
        whiteboard=box("whiteboard", (-1.83, -.03, .9), (1.83, -.012, 2.1)) + box("steel", (-1.85, -.035, .88), (1.85, 0, .9)) + box("steel", (-1.85, -.035, 2.1), (1.85, 0, 2.12)) + box("steel", (-1.85, -.09, .87), (1.85, -.03, .885)), tackboard=box("cork", (-.6, -.02, .9), (.6, 0, 2.1)) + box("steel", (-.62, -.024, .88), (.62, 0, .9)), projector=box("white", (-.18, -.15, -.55), (.18, .15, -.42)) + tube("white", [(0, 0, -.42), (0, 0, 0)], .02, 6), fountain=box("steel", (-.22, -.33, .75), (.22, 0, 1.0)) + box("steel", (.28, -.33, .62), (.72, 0, .87)), extinguisher=lathe("red", [(.07, 1.0), (.07, 1.4), (.03, 1.48)], 10), exit=box("white", (-.17, -.025, -.24), (.17, .025, -.02)) + box("exitsign", (-.13, -.028, -.19), (.13, .028, -.06)), trash=trash(), trashgrey=trash("plasticgrey"),
        globe=globe_post(), bell=bell_post(), lamp1=lamp_post(), lamp2=lamp_post(heads=2), stadlight=stadium_light(), soccerlight=stadium_light(18), bollard=bollard(), picnic=picnic(), wheelstop=wheelstop(), hydrant=hydrant(), rooftop=ac(), rangehood=box("steel", (-1.5, -.6, 1.95), (1.5, .6, 2.5)), range=box("steel", (-.6, -.4, 0), (.6, .4, .9)) + box("black", (-.55, -.35, .9), (.55, .35, .92)), steeltable=table(1.8, .76, .9, "steel", "steel"), cooler=box("steel", (-1.2, -1, 0), (1.2, 1, 2.3)) + box("galv", (-.45, -1.03, .05), (.45, -1, 2.1)), serving=box("blueaccent", (-1.2, -.4, 0), (1.2, .4, .85)) + box("steel", (-1.2, -.5, .85), (1.2, .4, .9)) + box("glass", (-1.2, -.3, 1.0), (1.2, -.29, 1.35)) + box("steel", (-1.2, -.35, 1.35), (1.2, .1, 1.37)))
    for i, c in enumerate(("purple", "teal", "brown", "navy")): P[f"seat{i}"] = seat(c)
    for k, hs in (("royal", (9, 7)), ("foxtail", (4.2, 5.4)), ("sabal", (5.5, 7))):
        for i, h in enumerate(hs): P[f"{k}{i}"] = palm(k, h, i + 3)
    for i, (h, c) in enumerate(((9, 4.8), (7.5, 3.8), (5, 2.2), (4.4, 1.7))): P[f"oak{i}"] = oak(h, c, i + 1, "leaf" if i < 2 else "leafbright")
    for i, (h, c) in enumerate(((9, 4.8), (7.5, 3.8), (5, 2.2), (4.4, 1.7))): P[f"far{i}"] = tree("bark", "leaf", height=h, crown=c, base=h * .3, trunk=.06 * h ** .8, count=int(90 + 24 * c * c), size=1.0 + .13 * c, limbs=4, seed=i + 9)
    P["hedge"] = shrub("hedge", (1.2, 1.0, .75), count=110, card=.3, seed=3); P["bush"] = shrub("leafbright", (1.5, 1.5, 1.2), count=120, card=.4, seed=4); P["grasstuft"] = tuft("blade", .55, .95, count=11, seed=2)
    return P


# --- Furnishing by room kind. Every layout keeps the door side free.

def _frame(poly):
    x0, y0, x1, y1 = poly.bounds; return x0, y0, x1, y1, x1 - x0, y1 - y0


def _rows(m, lay, poly, z, items, sx, sy, mx=1.0, my=1.0, head=0, keep=.35):
    x0, y0, x1, y1, W, D = _frame(poly); n = 0
    for x in np.arange(x0 + mx, x1 - mx * .6, sx):
        for y in np.arange(y0 + my, y1 - my * .6, sy):
            if poly.buffer(-keep).contains(Point(x, y)):
                for name, dx, dy, h in items:
                    c, s = np.cos(np.radians(head)), np.sin(np.radians(head)); m.put(lay, name, x + dx * c - dy * s, y + dx * s + dy * c, z, head + h)
                n += 1
    return n


def _wallspot(poly, side, t=.5):
    x0, y0, x1, y1, W, D = _frame(poly)
    x, y = x0 + W * t, y0 + D * t
    c = poly.intersection(LineString([(x, y0 - 1), (x, y1 + 1)] if side in "NS" else [(x0 - 1, y), (x1 + 1, y)])).bounds  # the real wall of an L-shaped room
    if len(c) < 4 or c[0] != c[0]: c = (x0, y0, x1, y1)
    return {"N": (x, c[3], 0), "S": (x, c[1], 180), "E": (c[2], y, -90), "W": (c[0], y, 90)}[side]


def classroom(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly)
    front = r.get("front") or ("S" if D > W else "W")
    if r.get("front") is None: front = r.get("board", "S")
    x, y, h = _wallspot(poly, front); m.put(lay, "whiteboard", x, y, z, h)
    if min(W, D) < 4: return
    ax = front in "NS"; L, B = (D, W) if ax else (W, D)
    s = {"S": (0, 1), "N": (0, -1), "W": (1, 0), "E": (-1, 0)}[front]
    for a in np.arange(2.9, L - .9, 1.35):
        for b in np.arange(-B / 2 + 1.3, B / 2 - .95, 1.32 if B > 7 else 1.2):
            px, py = (x + b, y + s[1] * a) if ax else (x + s[0] * a, y + b)
            if poly.buffer(-.55).contains(Point(px, py)): hd = {"S": 0, "N": 180, "W": -90, "E": 90}[front]; m.put(lay, "desk", px, py, z, hd); q = turn(hd) @ E(0, .42, 0); m.put(lay, "chair", px + q[0], py + q[1], z, hd)
    t = B / 2 - 1.6; px, py = (x + t, y + s[1] * 1.25) if ax else (x + s[0] * 1.25, y + t)
    m.put(lay, "teacher", px, py, z, h); q = turn(h) @ E(0, .6, 0); m.put(lay, "officechair", px + q[0], py + q[1], z, h); m.put(lay, "monitor", px, py, z + .74, h + 180)
    x, y, h = _wallspot(poly, {"S": "N", "N": "S", "E": "W", "W": "E"}[front], .3); m.put(lay, "tackboard", x, y, z, h); x, y, h = _wallspot(poly, {"S": "N", "N": "S", "E": "W", "W": "E"}[front], .75); m.put(lay, "shelf", x, y, z, h)
    m.put(lay, "projector", (x0 + x1) / 2, (y0 + y1) / 2, z + r["H"])


def lab(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly); x, y, h = _wallspot(poly, r.get("board", "S")); m.put(lay, "whiteboard", x, y, z, h)
    for a in np.arange(x0 + 2.2, x1 - 1.6, 2.7):
        for b in np.arange(y0 + 3.2, y1 - 1.5, 2.7):
            m.put(lay, "octagon", a, b, z, 0)
            for t in np.arange(4) * 90 + 45: m.put(lay, "stool", a + 1.08 * np.cos(np.radians(t)), b + 1.08 * np.sin(np.radians(t)), z)
    far = {"S": "N", "N": "S", "E": "W", "W": "E"}[r.get("board", "S")]; L = W if far in "NS" else D
    for k in range(int((L - 1) / 1.24)): x, y, h = _wallspot(poly, far, (.6 + .62 + k * 1.24) / L); m.put(lay, "counter", x, y, z, h)
    x, y, h = _wallspot(poly, r.get("board", "S"), .85); q = turn(h) @ E(0, -1.4, 0); m.put(lay, "teacher", x + q[0], y + q[1], z, h)


def office(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly)
    for i in range(max(1, int(W * D / 14))):
        n = max(1, int(W * D / 14)); a = (i + .5) / n; x, y = (x0 + W * a, y0 + D * .55) if W > D else (x0 + W * .55, y0 + D * a)
        if poly.buffer(-.8).contains(Point(x, y)): m.put(lay, "teacher", x, y, z, 0); m.put(lay, "monitor", x + .2, y, z + .74, 180); m.put(lay, "officechair", x, y + .7, z, 0); m.put(lay, "chairgrey", x, y - .8, z, 180)


def restroom(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly); side, opp = ("E", "W") if D >= W else ("N", "S"); L = D if D >= W else W
    if min(W, D) < 1.9: 
        if L > 1.8: x, y, h = _wallspot(poly, side, .25); 
        if L > 1.8: m.put(lay, "sink", x, y, z, h)
        return
    k = int((L - .4) / .97)
    for i in range(k): 
        x, y, h = _wallspot(poly, side, (.6 + i * .97) / L); m.put(lay, "stall" if min(W, D) > 2.9 else "sink", x, y, z, h)
    if min(W, D) > 2.9:
        for i in range(min(4, k)): x, y, h = _wallspot(poly, opp, (1.6 + i * .85) / L); m.put(lay, "sink" if i < 3 else "urinal", x, y, z, h)


def lockers(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly)
    for y in np.arange(y0 + 1.6, y1 - 1.2, 2.6):
        for x in np.arange(x0 + 1.4, x1 - 3, 1.83): m.put(lay, "lockers", x, y, z, 0); m.put(lay, "lockers", x + 1.83, y, z, 180)
        for x in np.arange(x0 + 3, x1 - 2, 3): m.put(lay, "lockerbench", x, y + 1.3, z, 0)


def cafeteria(m, lay, r, poly, z): _rows(m, lay, r.get("seats", poly), z, [("cafe", 0, 0, 0)], 4.3, 2.35, 3, 2.2, 0, .6)
def shop(m, lay, r, poly, z): _rows(m, lay, poly, z, [("workbench", 0, 0, 0), ("machine", 0, 2.0, 0)], 4.4, 4.4, 2.6, 2.2, 0, .9)
def kitchen(m, lay, r, poly, z):
    _rows(m, lay, poly, z, [("steeltable", 0, 0, 0), ("range", 0, 1.5, 0), ("range", 1.25, 1.5, 0), ("rangehood", .6, 1.5, 0)], 4.6, 4.2, 2.6, 2, 0, .9)
    x0, y0, x1, y1, W, D = _frame(poly); m.put(lay, "cooler", x1 - 1.4, y1 - 1.2, z)
def music(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly); cx, cy = (x0 + x1) / 2, y0 + 1.6
    for R in np.arange(2.6, min(D, W * .8) - 1, 1.5):
        for a in np.arange(15, 166, np.degrees(1.0 / R)):
            x, y = cx + R * np.cos(np.radians(a)), cy + R * np.sin(np.radians(a))
            if poly.buffer(-.6).contains(Point(x, y)): m.put(lay, "chairgrey", x, y, z, a - 90); m.put(lay, "stand", cx + (R - .6) * np.cos(np.radians(a)), cy + (R - .6) * np.sin(np.radians(a)), z, a - 90)
    m.put(lay, "piano", x0 + 1.4, y0 + 1.2, z, 180)
def weights(m, lay, r, poly, z): _rows(m, lay, poly, z, [("rack", 0, 0, 0), ("bench", 0, -.6, 90)], 3.2, 3.6, 2.2, 2.2, 0, 1.1)
def media(m, lay, r, poly, z):
    x0, y0, x1, y1, W, D = _frame(poly)
    for i in range(int((W - 1) / .94)): x, y, h = _wallspot(poly, "N", (.95 + i * .94) / W); m.put(lay, "shelf", x, y, z, h)
    for y in np.arange(y0 + D * .5, y1 - 2.4, 2.0):
        for x in np.arange(x0 + 2, x1 - 2, .94):
            if abs(x - (x0 + x1) / 2) > 1.1: m.put(lay, "tallshelf" if y > y0 + D * .72 else "lowshelf", x, y, z)
    for x in np.arange(x0 + 2.5, x1 - 2, 3.1):
        for y in np.arange(y0 + 2.2, y0 + D * .45, 2.9):
            m.put(lay, "roundtable", x, y, z)
            for a in (45, 135, 225, 315): m.put(lay, "chair", x + .85 * np.cos(np.radians(a)), y + .85 * np.sin(np.radians(a)), z, a - 90)


KINDS.update({"class": classroom, "lab": lab, "office": office, "wc": restroom, "locker": lockers, "cafeteria": cafeteria, "shop": shop, "kitchen": kitchen, "music": music, "weights": weights, "media": media, "press": office})
