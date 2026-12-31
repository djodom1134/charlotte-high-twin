"""Charlotte High School: buildings. Walls, roofs and heights from lidar; windows from Street View, drone and press photos;
rooms on the 2019 video route from the video. Rooms that no public picture shows are an estimate (est=True)."""
import numpy as np, shapely
from shapely.geometry import Polygon, Point, box as sb
from shapely.ops import unary_union
from campus.geom import Opening, Roof, hip, rect, E
from campus.plan import room
R = rect
U = lambda *a: unary_union(list(a))
F1, F2 = .05, 4.3
O = lambda *a, **k: Opening(*a, **k)


def wins(xs, axis, val, w, z0, z1, kind, **k):
    """Windows in a wall. axis 'y': the wall runs along y at x=val."""
    return [O(val, x, "y", w, z0, z1, kind, ext=True, **k) if axis == "y" else O(x, val, "x", w, z0, z1, kind, ext=True, **k) for x in xs]


def link(x, y, d, w, z, h=2.6, kind="open", reach=.9, **k): return O(x, y, d, w, z, z + h, kind, reach=reach, **k)


# ------------------------------------------------------------------ A: the 1926 building
cA = -1.57
footA = Polygon([(-3.53, -28.08), (14.25, -28.08), (14.25, -25.3), (16.67, -25.3), (16.67, 22.15), (14.25, 22.15), (14.25, 24.93), (-3.53, 24.93), (-3.53, 18.13), (-.76, 18.13), (-.76, 4.53), (-1.12, 4.53), (-1.12, -7.67), (-.76, -7.67), (-.76, -21.27), (-3.53, -21.27)])
A1, A2, A3 = .05, 3.95, 7.8
opA = []
sills = ((.80, 3.12), (4.62, 7.05), (8.47, 10.95))
off = [.8, 2.9, 4.5, 7.1, 8.7, 11.1, 12.75, 14.35, 17.0, 18.6]
for lv, (z0, z1) in enumerate(sills):
    ys = [cA + s * o for o in off for s in (1, -1)]
    opA += [O(-1.12 if abs(y - cA) < 6 else -.76, y, "y", 1.1, z0, z1, "sash", ext=True, cols=3, rows=6, reach=.45) for y in ys if not (lv == 0 and abs(y - cA) < 2)]
    for s in (1, -1):
        for x in (-1.9, .45, 2.8, 5.15, 7.5): opA.append(O(x, 24.93 if s > 0 else -28.08, "x", 1.1, z0, z1, "sash", ext=True))
        opA.append(O(-2.1, cA + s * 19.7, "x", .95, z0, z1, "sash", ext=True))
        opA.append(O(12.42, 24.93 if s > 0 else -28.08, "x", 2.3, (.05, 5.0, 8.85)[lv], (3.1, 7.2, 11.1)[lv] - (0 if lv != 1 else .15), "arch", ext=True, arch=lv != 1, jamb="brick", floor="quarry"))
        opA.append(O(12.42, 26.0 - 2.72 if s > 0 else -28.08 + 1.65, "x", 1.83, (A1, A2, A3)[lv], (A1, A2, A3)[lv] + 2.14, "steel2", lite="full" if lv else None))
        if lv == 0: opA += [O(-3.53, cA + s * t, "y", 1.45, z0, z1, "sash", ext=True, cols=4) for t in (21.2, 23.0, 24.8)]
    for k in range(-10, 10):
        y = cA + (k + .5) * 2.35
        if -25 < y < 21.9 and not (-14.2 < y < 12.1 and lv == 0) and not (-10.2 < y < 7.1 and lv == 1): opA.append(O(16.67, y, "y", 1.1, z0, z1, "sash", ext=True))
opA.append(O(-1.12, cA, "y", 2.3, A1, 3.1, "entry", ext=True, jamb="whitetrim", floor="concrete"))


def roomsA(z, k):
    ys = [cA + s for s in (-26.51, -18.4, -9.6, 0, 9.6, 18.4, 26.5)]
    hall = [room("Main hall", "hall", (10.9, -26.4, 13.95, 23.25), est=False, medallion=[(12.42, cA, 1.25), (12.42, 14, 1.25)] if k > 1 else [], floor="quarry" if k == 1 else "vct", border=k > 1),
            room("South porch", "store", (10.9, -28.08, 13.95, -26.4), floor="quarry", wall="brick", base="brick", ceil="white", door=None, est=False, furnish=False), room("North porch", "store", (10.9, 23.25, 13.95, 24.93), floor="quarry", wall="brick", base="brick", ceil="white", door=None, est=False, furnish=False)]
    west = []
    if k == 1:
        west = [room("Front lobby and reception", "lobby", (-1.12, cA - 5.6, 10.9, cA + 5.6), est=False, floor="quarry", base="quarrybase", leaf="double", door="auto", furnish=False), room("Administration south", "office", (-1, ys[1], 10.9, cA - 5.6)), room("Administration north", "office", (-1, cA + 5.6, 10.9, ys[5])), room("Classroom (A, SW)", "class", (-3.53, -28.08, 10.9, ys[1]), board="N"), room("Classroom (A, NW)", "class", (-3.53, ys[5], 10.9, 24.93), board="S")]
    else:
        for i in range(6): west.append(room(f"Classroom (A, floor {k}, no. {i + 1})", "class", (-3.53, ys[i], 10.9, ys[i + 1]), board="N" if i == 0 else "S"))
    e = [("Stair south", "stair", -25.3, -17.6), ("Restroom", "wc", -17.6, -12.4), ("Storage", "store", -12.4, -6.4), ("Office", "office", -6.4, -2.2), ("Elevator A126", "elevator", -2.2, .2), ("Workroom", "office", .2, 7.6), ("Restroom", "wc", 7.6, 14.4), ("Stair north", "stair", 14.4, 22.15)]
    if k == 2: e[2:6] = [("Workroom", "office", -12.4, -2.2), ("Elevator A126", "elevator", -2.2, .2)]
    east = []
    for n, kd, a, b in e:
        o = {}
        if kd == "stair": o = dict(dir="S" if a < 0 else "N", up={1: A2, 2: A3}.get(k), above=k > 1, lower=k < 3, near=1.5)
        if kd == "elevator": o = dict(est=False, leaf="double", door=None)
        east.append(room(n, kd, (13.95, a, 16.67, b), **o))
    return hall + west + east


for z, k in ((A1, 1), (A2, 2), (A3, 3)): opA.append(O(13.95, -1.0, "y", 1.1, z, z + 2.13, "double", mat="steel", lite=None))
opA += [link(13.95, 5.0 - .4, "y", 2.4, F2 - .35, 2.6)] if False else []
A = dict(name="A", title="Historic building (1926, rebuilt 2009)", foot=footA, base=0, low=12.2, top=12.55, bands=[(0, .45, "brickband"), (.45, 3.5, "brick"), (3.5, 3.66, "brickband"), (3.66, 11.2, "brick"), (11.2, 11.32, "brickband"), (11.32, 11.5, "brick"), (11.5, 11.62, "brickband"), (11.62, 12.55, "brick")],
         roof=[(footA, 11.95, .6, "gravelroof", "coping", "brick")], levels=[dict(z=A1, rooms=roomsA(A1, 1)), dict(z=A2, rooms=roomsA(A2, 2)), dict(z=A3, rooms=roomsA(A3, 3))], ops=opA)

# ------------------------------------------------------------------ link A to C
lk1 = R(16.67, -13.4, 36.81, 11.4); lk2 = R(16.67, -9.5, 36.81, 6.4)
opL = [O(26.7, 2.9, "x", w, F2 + .95, F2 + 2.9, "bronze") for w in ()]
for x in (20.2, 26.6, 33.0):
    opL += [O(x + d, 6.4, "x", 1.25, F2 + 1.0, F2 + 3.2, "bronze", ext=True) for d in (-1.45, 0, 1.45)] + [O(x + d, -9.5, "x", 1.25, F2 + 1.0, F2 + 3.2, "bronze", ext=True) for d in (-1.45, 0, 1.45)] + [O(x + d, 2.9, "x", 1.25, F2 + 1.0, F2 + 2.9, "bronze", reach=.3) for d in (-1.45, 0, 1.45)]
opL += [O(21.5, 11.4, "x", 1.0, F1, 2.2, "steel", ext=True), O(25.6, 11.4, "x", 1.83, F1, 2.2, "steel2", ext=True), O(30.0, 11.4, "x", 1.0, F1, 2.2, "steel", ext=True), O(33.6, 11.4, "x", 1.8, .6, 2.0, "louver", ext=True), O(33.2, -13.4, "x", 4.6, F1, 3.2, "glassdoor", ext=True), O(26.4, -13.4, "x", 4.2, .9, 3.0, "store", ext=True)]
Lk1 = dict(name="L1", title="Link A to C, ground floor", foot=lk1, base=0, low=5.0, top=5.35, bands=[(0, 4.6, "brick"), (4.6, 4.75, "brickband"), (4.75, 5.35, "brick")], roof=[(lk1.difference(lk2), 5.05, .3)], ops=opL[-6:],
           levels=[dict(z=F1, rooms=[room("South entrance lobby", "lobby", (29.5, -13.4, 36.81, -5.5), est=False), room("Link hall", "hall", U(R(16.67, -5.5, 36.81, -2.2))), room("Guidance", "office", (16.67, -13.4, 29.5, -5.5)), room("Mechanical room", "mech", (16.67, -2.2, 27.8, 11.4), door=None), room("Electrical room", "mech", (27.8, -2.2, 36.81, 11.4), door=None)])])
Lk2 = dict(name="L2", title="Link A to C, upper floor", foot=lk2, base=4.4, low=8.9, top=9.25, bands=[(4.4, 9.25, "stucco")], roof=[(lk2, 8.97, .28)], ops=opL[:-6],
           levels=[dict(z=F2, n=2, rooms=[room("Upper link with sash windows", "hall", (16.67, 2.9, 36.81, 6.4), est=False, h=3.4, accent={"E": "blueaccent", "W": "blueaccent"}), room("Science prep and storage", "lab", (16.67, -9.5, 36.81, 2.9))])])

# ------------------------------------------------------------------ C, D and the hall between them
footC = U(R(36.81, -28.35, 63.19, 28.35), R(42.67, -33.05, 57.1, 33.05)); footD = U(R(83.71, -34.5, 110.1, 28.35), R(89.75, -39.1, 104.02, 33.05)); footK = U(R(63.19, -9.3, 83.71, 8.2), R(67.5, -14.0, 79.4, 12.3))
roofCD = Roof(((34.7, -30.5, 65.2, 30.5) and [(34.7, -30.5), (65.2, -30.5), (65.2, 30.5), (34.7, 30.5)], [(.3335, 0, -1.87), (-.3335, 0, 31.45), (0, .3325, 19.85), (0, -.3305, 19.79)]), (R(40.7, -33.75, 59, 33.75), [(.3333, 0, -3.88), (-.3333, 0, 29.45)]),
              (R(50, -11.35, 97, 10.25), [(0, .3316, 13.465), (0, -.3295, 13.08)]), (R(65.9, -15.7, 81, 13.9), [(.33, 0, -12.05), (-.33, 0, 36.43), (0, .333, 14.93), (0, -.3338, 14.33)]),
              (R(81.6, -36.7, 112.2, 30.5), [(.3335, 0, -17.52), (-.3338, 0, 47.15), (0, .333, 21.94), (0, -.3288, 19.74)]), (R(87.8, -39.8, 106.2, 33.75), [(.3341, 0, -19.6), (-.3345, 0, 45.19)]))
topCD = lambda x, y: roofCD.height(x, y) - .2
MAIN = [(0, .5, "brickband"), (.5, 4.9, "brick"), (4.9, 5.05, "brickband"), (5.05, 20, "stucco")]
BAY = [(0, .5, "brickband"), (.5, 4.7, "brick"), (4.7, 4.85, "brickband"), (4.85, 8.75, "brick"), (8.75, 8.9, "brickband"), (8.9, 20, "stucco")]


def bandsC(p, q):
    m = (p + q) / 2; return BAY if (abs(m[1]) > 28.6 and m[0] < 70) or (m[1] < -34.8 or m[1] > 28.6) else MAIN


def pairs(cs, axis, val, d=.85): return [w for c in cs for w in wins([c - d, c + d], axis, val, 1.05, 1.45, 3.5, "bronze") + wins([c - d, c + d], axis, val, 1.05, 6.05, 8.35, "bronze")]


opC = pairs([-12.45, -16.05, -21.05, -24.75, 12.45, 16.05, 21.05, 24.75], "y", 36.81) + pairs([-12.45, -16.05, -21.05, -24.75, 12.45, 16.05, 21.05, 24.75], "y", 63.19)
for v in (-33.05, 33.05): opC += wins([46.6, 49.9, 53.2], "x", v, 1.5, .95, 3.6, "panel") + wins([46.6, 53.2] if v > 0 else [46.6, 49.9, 53.2], "x", v, 1.5, 5.35, 8.1, "panel")
opC += [O(49.9, 33.05, "x", 1.5, 5.35, 8.1, "panel", ext=True), O(42.67, -30.0, "y", 1.0, F1, 2.2, "steel", ext=True), O(57.1, 30.6, "y", 1.0, F1, 2.2, "steel", ext=True)]
opD = pairs([-31.4, -27.2, -22.2, -18.2, -13.6, 12.45, 16.05, 21.05, 24.75], "y", 83.71) + pairs([-31.4, -27.2, 16.05, 21.05, 24.75], "y", 110.1) + wins([-13, -16.5, -18.2], "y", 110.1, 1.05, 6.6, 8.35, "bronze")
for v in (-39.1, 33.05): opD += wins([93.6, 96.9, 100.2], "x", v, 1.5, .95, 3.6, "panel") + wins([93.6, 96.9, 100.2], "x", v, 1.5, 5.35, 8.1, "panel")
opD += [O(89.75, -36.5, "y", 1.0, F1, 2.2, "steel", ext=True), O(104.02, 31, "y", 1.0, F1, 2.2, "steel", ext=True)]


def wing(n, x0, xa, xb, x1, ys, ye, b0, b1, y0, y1, halls, k, labs=(), skip=None):
    """Classrooms on both sides of a north-south hall with a stair in the south-west bay and one in the north-east bay."""
    z = F2 if k == 2 else F1; up = dict(up=F2, lower=True) if k == 1 else dict(above=True)
    s1 = R(xa - 3.3, b0, xa, b0 + 8.1); s2 = R(xb, b1 - 8.1, xb + 3.3, b1)
    out = [room(f"{n} hall", "hall", U(R(xa, b0, xb, b1), *halls), est=False, medallion=[((xa + xb) / 2, 0, 1.3)]), room(f"{n} south stair", "stair", s1, dir="S", near=1.6, door=None, **up), room(f"{n} north stair", "stair", s2, dir="N", near=1.6, door=None, **up)]
    ops = [O(xa, b0 + 7.3, "y", .96, z, z + 2.14, "door"), O(xb, b1 - 7.3, "y", .96, z, z + 2.14, "door")]
    foot = U(R(x0, y0, x1, y1), R(xa - 8, b0, xb + 8, b1))
    H = U(*halls) if halls else Polygon()
    for side, (a, c), cuts in (("W", (x0, xa), ys), ("E", (xb, x1), ye)):
        for i, (p, q) in enumerate(zip(cuts[:-1], cuts[1:])):
            g = R(a, p, c, q).difference(H).difference(s1).difference(s2)
            g = max(shapely.get_parts(g), key=lambda t: t.area) if not g.is_empty else g
            if g.area < 5: continue
            small = q - p < 5
            kd = "wc" if small else "lab" if (k, side, i) in labs else "class"
            out.append(room(f"{'Restroom' if small else 'Science lab' if kd == 'lab' else 'Classroom'} ({n}, floor {k}, {side}{i + 1})", kd, g, board="N" if p < 0 and i else "S", est=(k, side, i) not in labs[:1]))
    return out, ops


def cd(k):
    a, oa = wing("C", 36.81, 48.4, 51.4, 63.19, [-33.05, -18.6, -9.3, 2.9, 6.4, 9.3, 18.6, 33.05], [-33.05, -18.6, -9.3, -3, 3, 9.3, 18.6, 33.05], -33.05, 33.05, -28.35, 28.35, [R(36.81, *((2.9, 48.4, 6.4) if k == 2 else (-5.5, 48.4, -2.2))), R(51.4, -3, 63.19, 3)], k, labs=((2, "E", 1), (2, "E", 0)))
    d, od = wing("D", 83.71, 95.4, 98.4, 110.1, [-39.1, -24.7, -15.9, -9, -3, 3, 9.3, 18.6, 33.05], [-39.1, -24.7, -15.9, -6.6, -2.8, 3, 9.3, 18.6, 33.05], -39.1, 33.05, -34.5, 28.35, [R(83.71, -3, 95.4, 3), R(98.4, -6.6, 110.1, -2.8)], k)
    return a, oa, d, od


c1, o1, d1, o2 = cd(1); c2, o3, d2, o4 = cd(2); opC += o1 + o3; opD += o2 + o4
C = dict(name="C", title="Academic building C", foot=footC, base=0, low=9.6, top=topCD, bands=bandsC, roof=[roofCD], ops=opC, levels=[dict(z=F1, rooms=c1), dict(z=F2, rooms=c2)])
D = dict(name="D", title="Academic building D", foot=footD, base=0, low=9.6, top=topCD, bands=bandsC, roof=[], ops=opD, levels=[dict(z=F1, rooms=d1), dict(z=F2, rooms=d2)])


def roomsK(k):
    z = F1 if k == 1 else F2
    return [room("Hall between C and D", "lobby" if k == 1 else "hall", (63.19, -3, 83.71, 3), est=False, medallion=[(73.45, 0, 1.8)]), room(f"Teacher planning (floor {k})", "office", U(R(67.5, 3, 79.4, 12.3), R(63.19, 3, 83.71, 8.2))), room("Computer lab" if k == 2 else "Restrooms and storage", "class" if k == 2 else "wc", U(R(67.5, -14, 79.4, -3), R(63.19, -9.3, 83.71, -3)), board="N")]


opK = wins([70.2, 73.45, 76.7], "x", 12.3, 2.6, 5.6, 8.2, "panel", cols=3) + wins([70.2, 73.45, 76.7], "x", 12.3, 1.2, .9, 3.2, "bronze") + wins([70.2, 73.45, 76.7], "x", -14.0, 2.6, 5.6, 8.2, "panel", cols=3) + wins([70.2, 76.7], "x", -14, 1.2, .9, 3.2, "bronze")
K = dict(name="K", title="Link C to D", foot=footK, base=0, low=9.6, top=topCD, bands=MAIN, roof=[], ops=opK + [link(x, 0, "y", 4.6, z, 2.5) for x in (63.19, 83.71) for z in (F1, F2)] + [link(36.81, 4.65, "y", 1.83, F2, 2.14, "double"), link(36.81, -3.85, "y", 2.4, F1), link(16.67, 4.65, "y", 1.83, F2, 2.14, "open"), O(13.95, 4.65, "y", 1.83, A2, A2 + 2.5, "open"), link(16.67, -3.85, "y", 2.4, F1)], levels=[dict(z=F1, rooms=roomsK(1)), dict(z=F2, rooms=roomsK(2))])
# the upper hall of A opens to the link through the east strip
A["levels"][1]["rooms"] = [r for r in A["levels"][1]["rooms"] if not (r["name"] == "Workroom" and r["poly"].bounds[1] > 0) and not (r["name"] == "Restroom" and r["poly"].bounds[1] > 0)] + [room("Ramp to the link", "hall", (13.95, 2.6, 16.67, 6.7), est=False, border=True), room("Restroom", "wc", (13.95, 6.7, 16.67, 14.4))]
A["levels"][0]["rooms"] = [r for r in A["levels"][0]["rooms"] if not (r["name"] in ("Storage", "Office") and r["poly"].bounds[1] < 0)] + [room("Passage to the link", "hall", (13.95, -5.5, 16.67, -2.2)), room("Storage", "store", (13.95, -12.4, 16.67, -5.5))]
opA.append(O(13.95, -3.85, "y", 2.0, A1, A1 + 2.5, "open"))

# ------------------------------------------------------------------ south-east commons, pavilions and gallery
roofS = Roof((R(112.2 - 2.1, -14.95, 143.2, 9.5), [(0, .2041, 10.53), (0, -.2056, 6.92)]))
hipP = lambda x0, y0, x1, y1, e, p=.334: hip(x0, y0, x1, y1, e, p)
pSE, pMI, pNE = hipP(127.4, -1.8, 144.9, 15.9, 10.74), hipP(121.4, 40.15, 144.8, 63.8, 8.56, .331), hipP(127.4, 88.05, 144.8, 105.75, 10.75)
wallP = [(0, .5, "brickband"), (.5, 5.0, "brick"), (5.0, 5.15, "brickband"), (5.15, 20, "stucco")]


def pav(name, title, foot, roof, eave, z0, z1, h, sill=None):
    x0, y0, x1, y1 = foot.bounds; r = Roof(roof); op = []
    for v, ax, a, b in ((y0, "x", x0, x1), (y1, "x", x0, x1), (x0, "y", y0, y1), (x1, "y", y0, y1)):
        n = 4; w = (b - a - 1.4) / n
        op += wins([a + .7 + w * (i + .5) for i in range(n)], ax, v, w - .16, z0, z1, "panel", cols=2, rows=1)
    return dict(name=name, title=title, foot=foot, base=0, low=eave - .1, top=lambda x, y: r.height(x, y) - .2, bands=wallP, roof=[r], ops=op,
                levels=[dict(z=F1, rooms=[room(title, "lobby", foot, h=h, est=False, bands=[(0, .1, "navybase"), (.1, 3.1, "wall"), (3.1, 4.6, "blueaccent"), (4.6, h, "wall")], medallion=[((x0 + x1) / 2, (y0 + y1) / 2, 3.1)], border=True)])])


P1 = pav("P1", "South-east pavilion lobby", R(129.6, .4, 142.6, 13.7), pSE, 10.74, 8.35, 10.05, 10.05); P2 = pav("P2", "Courtyard pavilion lobby", R(123.9, 42.6, 142.3, 61.4), pMI, 8.56, 6.3, 7.95, 7.95); P3 = pav("P3", "North-east pavilion lobby", R(129.6, 90.2, 142.6, 103.6), pNE, 10.75, 8.35, 10.05, 10.05)
P1["ops"] += [link(129.6, 5.2, "y", 7.0, F1, 3.0), link(136.1, .4, "x", 9, F1, 3.0), link(139, 13.7, "x", 6.0, F1, 3.0), link(142.6, 5, "y", 5, F1, 3.0)]
P2["ops"] += [link(138.7, 42.6, "x", 6.0, F1, 3.0), link(138.7, 61.4, "x", 6.0, F1, 3.0), O(123.9, 52, "y", 8.4, F1, 4.4, "glassdoor", ext=True), O(123.9, 45.8, "y", 3.2, .9, 4.4, "store", ext=True), O(123.9, 58.2, "y", 3.2, .9, 4.4, "store", ext=True), O(129.3, 42.6, "x", 7.6, .9, 4.4, "store", ext=True), O(129.3, 61.4, "x", 7.6, .9, 4.4, "store", ext=True), link(142.4, 47.5, "y", 1.83, F1, 2.14, "double"), link(142.4, 55, "y", 1.83, F1, 2.14, "double")]
P3["ops"] += [link(139, 90.2, "x", 6.0, F1, 3.0), link(129.65, 97.75, "y", 2.9, F1, 3.0), link(134, 103.6, "x", 1.83, F1, 2.14, "double"), O(131.5, 90.2, "x", 2.6, .9, 4.2, "store", ext=True)]
S1 = R(110.1, -14.2, 142.9, 9.0).difference(P1["foot"]); lowS = R(110.1, -20.3, 142.9, -14.2)
st = R(110.1, -6.6, 118.2, -2.8)
opS = wins(np.arange(112.6, 142.8, 2.55), "x", -14.2, 2.4, 5.5, 7.0, "panel", cols=2, rows=1) + wins(np.arange(112.4, 129, 2.7), "x", 9.0, 2.3, 1.0, 3.9, "store") + [O(x, -20.3, "x", w, F1, 3.6, k, ext=True) for x, w, k in ((114.4, 7.4, "store"), (120.6, 4.2, "glassdoor"), (126.4, 6.6, "store"), (131.9, 3.6, "glassdoor"), (138.4, 8.6, "store"))]
Sx = dict(name="S", title="South-east commons", foot=S1, base=0, low=5.0, high=9, top=lambda x, y: roofS.height(x, y) - .2, bands=wallP, roof=[Roof((roofS.pr[0][0].difference(R(128.6, -1.0, 143.6, 9.6)), roofS.pr[0][1]))], ops=opS + [link(110.1, -4.7, "y", 1.83, z, 2.14, "double") for z in (F1,)] + [link(110.1, -3.6, "y", 1.5, F2, 2.14, "open"), link(127, -14.2, "x", 26, F1, 3.2)],
          levels=[dict(z=F1, rooms=[room("Commons", "lobby", S1.difference(st), h=9, est=False, top=lambda x, y: roofS.height(x, y) - .55, ceil="acoustic", bands=[(0, .1, "navybase"), (.1, 3.1, "wall"), (3.1, 4.6, "blueaccent"), (4.6, 9, "wall")], medallion=[(122, -4, 2.6)], furnish=False), room("Commons stair", "stair", st, dir="E", up=F2, lower=True, near=1.9, h=3.3, est=False, door=None, ceil=None)]), dict(z=F2, rooms=[room("Commons stair landing", "stair", st, dir="E", above=True, near=1.9, h=2.9, est=False, door=None)])])
Sx["ops"].append(O(118.2, -4.7, "y", 3.0, F1, F1 + 3.0, "open", reach=.3)); Sx["ops"].append(O(113, -2.8, "x", 4.0, F1, F1 + 3, "open", reach=.3))
Lf = dict(name="F", title="South entrance", foot=lowS, base=0, low=5.0, top=5.0, bands=[(0, .5, "brickband"), (.5, 3.8, "brick"), (3.8, 5.0, "stucco")], roof=[(R(110.3, -23.8, 143.9, -14.2), 5.05, .12)], ops=[], levels=[dict(z=F1, rooms=[room("South entrance", "lobby", lowS, est=False, h=3.6, furnish=False)])])


def gallery(name, title, y0, y1, east):
    foot = R(134.9, y0, 142.9, y1); r = Roof((R(133.5, y0, 143.0, y1), [(.2103, 0, -23.264)])); n = int((y1 - y0) / 4.6); s = (y1 - y0) / n
    return dict(name=name, title=title, foot=foot, base=0, low=4.6, top=lambda x, y: r.height(x, y) - .2, bands=[(0, 20, "brick")], roof=[r], ops=wins([y0 + s * (i + .5) for i in range(n)], "y", 134.9, s - .75, .12, 4.0, "store", bay=1.25, rows=3) + east, levels=[dict(z=F1, rooms=[room(title, "hall", foot, h=4.1, est=False, border=True, accent={"E": "wall"}, wall="wall", furnish=False)])])


G1 = gallery("G1", "Glazed gallery, south part", 13.7, 42.6, [link(142.9, y, "y", 5.2, .9, 2.1, "store", glass="glass") for y in (34.5, 40.5)] + [link(142.9, 28.5, "y", 3.6, F1, 2.9, "glassdoor")])
G2 = gallery("G2", "Glazed gallery, north part", 61.4, 90.2, [link(142.9, 74, "y", 1.83, F1, 2.14, "double"), link(142.9, 84, "y", 5.5, .9, 1.4, "case", back=-1)])

# ------------------------------------------------------------------ B: media center and career shops
footB = U(R(52.51, 76.8, 94.18, 150.3), R(46.43, 81, 100.25, 102.6), R(46.43, 117.7, 73, 137.4), R(64.4, 73.1, 82.6, 154.2))
roofB = Roof((R(50.7, 74.7, 96.4, 152.4), [(.3341, 0, -6.77), (-.3337, 0, 42.22), (0, .3305, -14.54), (0, -.3317, 60.69)]), (R(45.2, 78.9, 101.5, 104.7), [(0, .3325, -16.07), (0, -.3327, 44.97)]), (R(45.2, 115.6, 74, 139.5), [(0, .3287, -27.83), (0, -.3307, 56.3)]), (R(62.3, 72.3, 84.7, 155), [(.3337, 0, -10.55), (-.3327, 0, 38.34)]))


def bandsB(p, q):
    m = (p + q) / 2; g = m[0] < 47 or m[0] > 100 or m[1] < 74 or m[1] > 153.5
    return [(a, b, "splitface" if k == "brick" and m[1] > 104 else k) for a, b, k in (BAY if g else MAIN)] if False else (BAY if g else MAIN)


opB = [O(73.5, 73.1, "x", 7.6, F1, 3.1, "glassdoor", ext=True)] + wins([66.6, 80.4], "x", 73.1, 1.2, .9, 3.2, "bronze")
for x in (55.2, 59.6): opB += wins([x - .9, x + .9], "x", 76.8, 1.3, 1.45, 3.4, "bronze") + wins([x - .9, x + .9], "x", 76.8, 1.3, 6.3, 8.2, "bronze")
for x in (87.2, 91.6): opB += wins([x - .9, x + .9], "x", 76.8, 1.3, 1.45, 3.4, "bronze") + wins([x - .9, x + .9], "x", 76.8, 1.3, 6.3, 8.2, "bronze")
opB += wins([69.8, 73.5, 77.2], "x", 154.2, 1.9, .5, 3.3, "panel") + wins([69.8, 73.5, 77.2], "x", 154.2, 1.9, 5.2, 8.2, "panel") + wins([55.4, 57.9, 60.4], "x", 150.3, 2.1, 5.9, 8.4, "panel") + wins([86.6, 89.1, 91.6], "x", 150.3, 2.1, 5.9, 8.4, "panel")
opB += wins([144.9, 141.1], "y", 52.51, 2.3, 6.3, 8.9, "panel") + wins([119.7, 123.1, 127.0, 131.0], "y", 46.43, 2.2, 6.6, 8.7, "panel") + [O(46.43, y, "y", 4.1, F1, 4.6, "roll", ext=True) for y in (121.1, 129.8)]
for y in (147.2, 143.0, 135.5, 131.3, 123.8, 119.6, 111.5): opB += wins([y - .85, y + .85], "y", 94.18, 1.25, 1.45, 3.4, "bronze") + wins([y - .85, y + .85], "y", 94.18, 1.25, 6.3, 8.3, "bronze")
opB += wins([83.6, 87.4], "y", 100.25, 1.3, 6.3, 8.2, "bronze") + wins([83.6, 87.4], "y", 100.25, 1.3, 1.45, 3.4, "bronze") + wins([98.4, 100.8], "y", 46.43, 1.2, 6.3, 8.2, "bronze") + [O(46.43, 113, "y", 1, F1, 2.2, "steel", ext=True) for _ in ()]
octB = lambda x, y, r: Polygon([(x + r * np.cos(np.radians(a)) / np.cos(np.pi / 8), y + r * np.sin(np.radians(a)) / np.cos(np.pi / 8)) for a in np.arange(22.5, 360, 45)])
o1b, o2b = octB(73.5, 91.9, 5.6), octB(89.6, 91.9, 4.6)


def roomsB(k):
    z = F1 if k == 1 else F2; up = dict(up=F2, lower=True) if k == 1 else dict(above=True)
    s1, s2 = R(52.51, 97.2, 56.0, 105.2), R(90.6, 97.2, 94.18, 105.2); ent = U(R(66, 73.1, 81, 84.6), R(70.9, 84.6, 76.1, 88)).difference(o1b); med = R(60, 97.4, 88, 118)
    westL = R(46.43, 88.2, 56, 97.2); hw = R(56, 90.2, 100.25, 93.6)
    halls = U(R(88.0, 93.6, 90.6, 121), R(66, 118, 90.6, 121), R(72, 121, 75, 140), R(94.18, 93.6, 100.25, 102.6), R(52.51, 105.2, 55, 121), R(55, 118, 66, 121)); mus = U(o1b, o2b)
    lobbies = [room("West lobby" + ("" if k == 1 else ", upper"), "lobby", westL, est=False, medallion=[(51.2, 92.4, 2.2)], accent={"S": "blueaccent", "W": "blueaccent"}, wall="wall")]
    core = [room("Media center lobby" if k == 1 else "Upper lobby", "lobby", o1b.difference(hw.intersection(R(0, 0, 0.1, .1))), est=False, wall="mustard" if k == 1 else "wall", medallion=[(73.5, 91.9, 3.2)]), room("East lobby" if k == 1 else "Upper east lobby", "lobby", o2b, est=False, wall="mustard" if k == 1 else "wall", medallion=[(89.6, 91.9, 2.6)])]
    H = [room("Trophy hall" if k == 1 else "Upper hall", "hall", R(56, 90.2, 78, 93.6).difference(o1b).intersection(R(0, 0, 73.5, 200)), est=False, border=True), room("Display-case passage" if k == 1 else "Upper passage", "hall", R(73.5, 90.2, 89.6, 93.6).difference(mus), est=False, border=True, wall="wall"), room("Hall to the arts wing", "hall", U(R(89.6, 90.2, 100.25, 93.6), R(94.18, 93.6, 100.25, 102.6)).difference(o2b), est=False), room("Career hall", "hall", U(R(88.0, 95.9, 90.6, 121), R(66, 118, 90.6, 121), R(72, 121, 75, 140), R(52.51, 105.2, 55, 121), R(55, 118, 66, 121)).difference(o2b))]
    used = U(westL, o1b, o2b, hw, *[h["poly"] for h in H], s1, s2)
    st_ = [room("B west stair", "stair", s1, dir="N", near=1.6, est=False, door=None, **up), room("B east stair", "stair", s2, dir="N", near=1.6, door=None, **up)]
    rs = []
    if k == 1: rs += [room("Courtyard entrance lobby", "lobby", ent, h=7.6, est=False, medallion=[(73.5, 79, 2.6)], bands=[(0, .1, "navybase"), (.1, 3.2, "wall"), (3.2, 4.3, "blueaccent"), (4.3, 7.6, "wall")], door=None), room("Blackwell Artman Media Center", "media", med, est=False, h=6.6, door=None)]
    used = U(used, ent, med)
    if k == 2: rs += []
    grid = [("Class", 46.43, 76.8, 56, 88.2), ("Class", 56, 73, 66, 90.2), ("Class", 81, 73, 90, 90.2), ("Class", 90, 76.8, 100.25, 90.2), ("Office", 46.43, 97.2, 52.51, 102.6), ("Office", 56, 93.6, 68.0, 97.4), ("Office", 79.2, 93.6, 88, 97.4), ("Store", 56, 97.4, 60, 118), ("Office", 90.6, 105.2, 94.18, 118),
            ("Shop", 46.43, 121, 72, 137.4), ("Class", 52.51, 137.4, 64.4, 150.3), ("Class", 64.4, 140, 73.5, 154.2), ("Class", 73.5, 140, 82.6, 154.2), ("Class", 82.6, 137.4, 94.18, 150.3), ("Lab", 75, 121, 94.18, 129.2), ("Lab", 75, 129.2, 94.18, 140), ("Store", 64.4, 137.4, 72, 140), ("Store", 46.43, 117.7, 52.51, 121)]
    for n, a, b, c, d in grid:
        g = R(a, b, c, d).intersection(footB).difference(used)
        if g.is_empty: continue
        g = max(shapely.get_parts(g), key=lambda t: t.area)
        if g.area < 6: continue
        used = U(used, g); kd = {"Class": "class", "Office": "office", "Store": "store", "Shop": "shop", "Lab": "lab"}[n]
        if k == 2 and kd == "shop": kd = "class"
        nm = {"class": "Classroom", "office": "Office", "store": "Storage", "shop": "Career and technical shop", "lab": "Career lab"}[kd]
        o = dict(h=3.9, wall="wall", leaf="double") if kd == "shop" else {}
        rs.append(room(f"{nm} (B, floor {k}, {len(rs)})", kd, g, board="E" if g.bounds[2] - g.bounds[0] > g.bounds[3] - g.bounds[1] else "S", **o))
    return lobbies + core + H + st_ + rs


opB += [O(54.2, 97.2, "x", 1.83, z, z + 2.14, "double") for z in (F1, F2)] + [O(90.6, 98.1, "y", .96, z, z + 2.14, "door") for z in (F1, F2)] + [O(56, 91.9, "y", 3.0, z, z + 2.7, "open", reach=.3) for z in (F1, F2)] + [O(67.9, 91.9, "y", 3.1, z, z + 2.85, "open", reach=.3) for z in (F1, F2)] + [O(79.1, 91.9, "y", 3.1, z, z + 2.85, "open", reach=.3) for z in (F1, F2)] + [O(85.0, 91.9, "y", 3.1, z, z + 2.85, "open", reach=.3) for z in (F1, F2)] + [O(94.2, 91.9, "y", 3.1, z, z + 2.85, "open", reach=.3) for z in (F1, F2)] + [O(89.3, 96.5, "x", 2.0, z, z + 2.6, "open", reach=.4) for z in (F1, F2)]
opB += [O(73.5, 97.45, "x", 3.6, F1, 2.6, "glassdoor", mat="oak", reach=.35), O(73.5, 86.35, "x", 3.4, F1, 2.8, "open", reach=.35), O(53.7, 105.2, "x", 1.0, F1, 2.2, "door"), O(53.7, 105.2, "x", 1.0, F2, F2 + 2.14, "door")]
opB += [O(x, y, "x", 3.1, .85, 2.5, "case", reach=.3, back=1 if y > 92 else -1) for x in (80.6, 83.7) for y in (90.2, 93.6)] + [O(x, 90.2, "x", 3.2, .85, 2.5, "case", reach=.3, back=-1) for x in (58.6, 62.2, 65.8)]
opB += [O(x, 144, "y", .96, z, z + 2.14, "door") for x in (64.4, 82.6) for z in (F1, F2)]
B = dict(name="B", title="Media center and career building", foot=footB, base=0, low=9.9, top=lambda x, y: roofB.height(x, y) - .2, bands=bandsB, roof=[roofB], ops=opB, levels=[dict(z=F1, rooms=roomsB(1)), dict(z=F2, rooms=roomsB(2))])

# ------------------------------------------------------------------ N: north-west wing
footN = Polygon([(-9.64, 78.8), (46.43, 78.8), (46.43, 104.6), (-7.78, 104.6), (-7.78, 100.9), (-9.64, 100.9)])
roofN = Roof((R(-9.75, 78.65, 46.43, 104.75), [(0, .0454, 4.8), (0, -.0421, 12.75)]))
opN = []
for z0, z1 in ((1.3, 3.3), (5.95, 7.85)):
    opN += wins([102.0, 103.4], "y", -7.78, 1.05, z0, z1, "bronze") + (wins([93.9, 92.2, 90.3, 88.9], "y", -9.64, 1.05, z0, z1, "bronze") if z0 < 2 else wins([91.0, 89.6], "y", -9.64, 1.05, z0, z1, "bronze"))
    for c in np.arange(-6.6, 45, 4.45):
        opN += wins([c - .72, c + .72], "x", 104.6, 1.05, z0, z1, "bronze")
        if not 1.2 < c < 7.4: opN += wins([c - .72, c + .72], "x", 78.8, 1.05, z0, z1, "bronze")


def roomsN(k):
    up = dict(up=F2, lower=True) if k == 1 else dict(above=True); s = R(-9.64, 89.9, -2.5, 93.9)
    out = [room("North-west hall" + ("" if k == 1 else ", upper"), "hall", U(R(-2.5, 90.2, 46.43, 93.6), R(2.4, 78.8, 6.4, 90.2)), est=False, medallion=[(4.4, 91.9, 1.4)]), room("NW stair", "stair", s, dir="W", near=1.6, door=None, **up)]
    for i, (a, b) in enumerate(((-9.64, 2.4), (6.4, 16.4), (16.4, 26.4), (26.4, 36.4), (36.4, 46.43))): out.append(room(f"Classroom (N, floor {k}, S{i + 1})", "class", R(a, 78.8, b, 90.2).difference(s), board="E"))
    for i, (a, b) in enumerate(((-9.64, 1.6), (1.6, 11.6), (11.6, 21.6), (21.6, 26.4), (26.4, 36.4), (36.4, 46.43))): out.append(room(f"{'Restrooms' if i == 3 else 'Classroom'} (N, floor {k}, N{i + 1})", "wc" if i == 3 else "class", R(a, 93.6, b, 104.6).difference(s), board="E"))
    return out


opN += [O(-2.5, 91.9, "y", 1.83, z, z + 2.14, "double", reach=.3) for z in (F1, F2)] + [O(4.4, 78.8, "x", 1.9, z, z + 2.3, "steel2", ext=True, lite="full") for z in (F1, F2)] + [link(46.43, 91.9, "y", 3.0, z, 2.7) for z in (F1, F2)] + [O(-9.64, 91.9, "y", 1, F1, 2.2, "steel", ext=True) for _ in ()]
N = dict(name="N", title="North-west classroom wing", foot=footN, base=0, low=8.2, top=lambda x, y: roofN.height(x, y) - .1, bands=lambda p, q: [(0, .5, "brickband"), (.5, 5.6, "brick"), (5.6, 5.75, "brickband"), (5.75, 20, "stucco")], roof=[roofN], ops=opN, levels=[dict(z=F1, rooms=roomsN(1)), dict(z=F2, rooms=roomsN(2))])

# ------------------------------------------------------------------ E: arts classrooms between B and the north-east pavilion
footE = R(100.25, 96, 129.7, 117.7); roofE = Roof((R(100.4, 94.5, 129.8, 119), [(0, .207, -14.7), (0, -.208, 32.2)]))
opE = wins(np.arange(102.3, 129, 2.83), "x", 117.7, 2.3, 4.5, 6.6, "panel") + wins(np.arange(103.4, 128, 3.6), "x", 96.0, 2.6, .9, 3.3, "store") + [link(100.25, 97.75, "y", 2.8, F1, 2.7)]
Eb = dict(name="E", title="Arts classrooms", foot=footE, base=0, low=4.9, high=9, top=lambda x, y: roofE.height(x, y) - .2, bands=[(0, .5, "brickband"), (.5, 3.7, "brick"), (3.7, 3.85, "brickband"), (3.85, 9, "stucco")], roof=[roofE], ops=opE, levels=[dict(z=F1, rooms=[room("Arts hall", "hall", (100.25, 96, 129.7, 99.6), h=3.6, est=False, border=True), room("Art studio west", "lab", (100.25, 99.6, 115, 117.7), h=6, top=lambda x, y: roofE.height(x, y) - .5, ceil="deck", light=False, board="S"), room("Art studio east", "lab", (115, 99.6, 129.7, 117.7), h=6, top=lambda x, y: roofE.height(x, y) - .5, ceil="deck", board="S")])])
Ez = dict(name="Ez", title="Service link", foot=R(94.18, 104.9, 100.25, 117.4), base=0, low=4.8, top=4.95, bands=[(0, 4.95, "brick")], roof=[(R(94.18, 104.9, 100.25, 117.4), 4.95, .0)], ops=[], levels=[])

# ------------------------------------------------------------------ Q: halls and rooms between the cafeteria and gyms
footQ = U(R(142.9, -18.9, 162, 23.8), R(162, 3.3, 212.2, 23.8))
hq = U(R(145.2, -18.9, 148.6, 23.8), R(142.9, 2.5, 145.2, 7.5), R(148.6, 3.3, 212.2, 6.7))
opQ = [link(146.9, 23.8, "x", 1.83, F1, 2.14, "double"), O(212.2, 5.0, "y", 1.9, F1, 2.2, "steel2", ext=True), link(170, 3.3, "x", 1.83, F1, 2.14, "double"), link(187.7, 3.3, "x", 2.6, F1, 2.6), link(200, 3.3, "x", 1.83, F1, 2.14, "double"), link(148.6 + 6, -18.9, "x", 1.83, F1, 2.14, "double"), link(146.9, -18.9, "x", 1.83, F1, 2.14, "double")]
Q = dict(name="Q", title="Athletic halls and locker rooms", foot=footQ, base=0, low=5.0, top=5.35, bands=[(0, .5, "brickband"), (.5, 5.35, "stucco")], roof=[(footQ, 5.12, .23)], ops=opQ, levels=[dict(z=F1, rooms=[room("Gym hall", "hall", hq, est=False, medallion=[(146.9, 5, 1.4)]), room("Coaches", "office", (142.9, 7.5, 145.2, 23.8)), room("Storage", "store", (142.9, -18.9, 145.2, 2.5)), room("Boys locker room", "locker", (148.6, 6.7, 168, 23.8)), room("Boys restroom", "wc", (168, 6.7, 173.5, 23.8)), room("Athletic training", "office", (173.5, 6.7, 183, 23.8)), room("Girls restroom", "wc", (183, 6.7, 188.5, 23.8)), room("Girls locker room", "locker", (188.5, 6.7, 206, 23.8)), room("Laundry and equipment", "store", (206, 6.7, 212.2, 23.8)), room("Team room", "class", (148.6, -8, 162, 3.3), board="E"), room("PE storage", "store", (148.6, -18.9, 162, -8), door=None)])])

# ------------------------------------------------------------------ H: cafeteria and kitchen
footH1 = R(142.9, 23.8, 198.8, 58.8)
H1 = dict(name="H", title="Cafeteria and kitchen", foot=footH1, base=0, low=5.9, top=6.2, bands=[(0, .5, "brickband"), (.5, 6.2, "stucco")], roof=[(footH1, 6.07, .13)], ops=[], levels=[dict(z=F1, rooms=[room("Cafeteria", "cafeteria", (142.9, 23.8, 180, 48.5), h=4.3, est=False, door=None, bands=[(0, .1, "navybase"), (.1, 3.5, "wall"), (3.5, 4.3, "blueaccent")], seats=R(148, 25, 179, 47.5)), room("Serving lines", "kitchen", (180, 23.8, 198.8, 48.5), floor="vct", via=False, furnish=False), room("Kitchen", "kitchen", (150, 48.5, 198.8, 58.8)), room("Dish room", "kitchen", (142.9, 48.5, 150, 58.8), furnish=False)])])
H1["ops"] += [O(180, 29 + i * 5, "y", 3.4, F1, 2.7, "open", reach=.3) for i in range(4)] + [O(170, 48.5, "x", 1.83, F1, 2.2, "double"), O(146, 48.5, "x", 2.6, .95, 2.1, "open")]
H2 = dict(name="H2", title="Service rooms east", foot=R(198.8, 23.8, 212.2, 38.2), base=0, low=5.0, top=5.35, bands=[(0, .5, "brickband"), (.5, 5.35, "stucco")], roof=[(R(198.8, 23.8, 212.2, 38.2), 5.12, .23)], ops=[O(212.2, 31, "y", 3.2, F1, 3.1, "roll", ext=True), O(205, 38.2, "x", 1.0, F1, 2.2, "steel", ext=True)], levels=[dict(z=F1, rooms=[room("Custodial and receiving", "store", (198.8, 23.8, 212.2, 38.2), h=3.6, door=None)])])
footH3 = U(R(142.9, 58.8, 179, 70), R(142.9, 70, 154.9, 105.9).difference(R(150.9, 96.9, 154.9, 105.9)))
H3 = dict(name="H3", title="Offices and storage", foot=footH3, base=0, low=4.95, top=5.3, bands=[(0, .5, "brickband"), (.5, 5.3, "stucco")], roof=[(footH3, 5.07, .23)], ops=[O(179, 64.5, "y", 3.0, F1, 3.1, "roll", ext=True), O(168, 70, "x", 1.83, F1, 2.2, "steel2", ext=True), O(160, 70, "x", 1.0, F1, 2.2, "steel", ext=True)], levels=[dict(z=F1, rooms=[room("Service hall", "hall", U(R(142.9, 72.3, 154.9, 75.7), R(151, 70, 154.9, 72.3)), h=2.9), room("Dry storage", "store", (142.9, 58.8, 160, 70), door=None), room("Mechanical room", "mech", (160, 58.8, 179, 70), door=None), room("Student activities", "office", (142.9, 75.7, 154.9, 86)), room("Yearbook and journalism", "class", (142.9, 86, 154.9, 96.9), board="N"), room("Costume storage", "store", (142.9, 96.9, 150.9, 105.9), door=None)])])
H3["ops"] += [O(148, 86, "x", .96, F1, 2.2, "door"), O(156, 58.8, "x", 1.83, F1, 2.2, "double", reach=.9), O(147, 96.9, "x", .96, F1, 2.2, "door"), O(152, 70, "x", .1, F1, 2.2, "open")][:3]
footH4 = U(R(154.9, 82.9, 178.9, 96.9), R(150.9, 96.9, 178.9, 109.8))
H4 = dict(name="M", title="Band and chorus", foot=footH4, base=0, low=7.4, top=8.05, bands=[(0, .5, "brickband"), (.5, 8.05, "stucco")], roof=[(footH4.intersection(R(100, 0, 250, 95.4)), 7.75, .3), (footH4.intersection(R(100, 95.4, 250, 200)), 7.27, .78)], ops=[O(160, 82.9, "x", 1.83, F1, 2.2, "steel2", ext=True), O(178.9, 90, "y", 1.83, F1, 2.2, "steel2", ext=True), O(178.9, 104, "y", 1.83, F1, 2.2, "steel2", ext=True)] + [link(154.9, 90, "y", 1.83, F1, 2.14, "double"), O(165, 96.9, "x", 1.83, F1, 2.2, "double")], levels=[dict(z=F1, rooms=[room("Band room", "music", (154.9, 82.9, 178.9, 96.9), h=5.4, door=None), room("Chorus room", "music", (150.9, 96.9, 168, 109.8), h=5.0, door=None), room("Instrument storage", "store", (168, 96.9, 178.9, 109.8), door=None)])])
H4["ops"] += [O(168, 103, "y", .96, F1, 2.2, "door")]

# ------------------------------------------------------------------ G: gyms
rg1 = Roof((R(161.6, -58.2, 212.8, -18.5), [(.163, 0, -18.73), (-.163, 0, 42.3)])); rg2 = Roof((R(134.6, -58.2, 161.6, -18.5), [(.1645, 0, -14.4), (-.1645, 0, 34.55)])); rg3 = Roof((R(161.6, -18.5, 212.8, 3.8), [(.1658, 0, -22.4), (-.1655, 0, 39.75)]))
GB = [(0, .5, "splitband"), (.5, 4.5, "stucco"), (4.5, 4.7, "splitband"), (4.7, 20, "stucco")]
gymR, lobG = R(162, -50.6, 212.2, -18.9), R(181, -57.6, 205, -50.6)
opG = [O(x, -57.6, "x", w, F1, 3.0, k, ext=True) for x, w, k in ((183.8, 1.9, "steel2"), (186.9, 2.0, "glassdoor"), (190.2, 2.2, "steel2"), (196.7, 1.9, "steel2"), (199.4, 2.0, "glassdoor"), (202.6, 1.9, "steel2"))] + [O(x, -57.6, "x", .9, 1.1, 2.1, "store", ext=True, rows=1) for x in (193.0, 194.5)] + [O(x, -50.6, "x", 1.83, F1, 2.2, "double", mat="bronzedoor") for x in (185, 193, 201)] + [O(212.2, -35, "y", 1.83, F1, 2.2, "steel2", ext=True), O(212.2, -53, "y", 1.0, F1, 2.2, "steel", ext=True)] + [link(187.7, -18.9, "x", 1.83, F1, 2.14, "double")]
G = dict(name="G", title="Main gymnasium", foot=R(162, -57.6, 212.2, -18.9), base=0, low=7.6, top=lambda x, y: rg1.height(x, y) - .2, bands=GB, roof=[rg1], ops=opG, levels=[dict(z=F1, rooms=[room("Main gymnasium", "gym", gymR, h=12, est=False, door=None, top=lambda x, y: rg1.height(x, y) - .9, bands=[(0, .1, "blackbase"), (.1, 12, "wall")]), room("Gym lobby", "lobby", lobG, h=3.4, est=True, medallion=[(193, -54.1, 2)]), room("Concessions", "store", (172, -57.6, 181, -50.6)), room("Restroom west", "wc", (162, -57.6, 172, -50.6), door=None), room("Ticket office", "office", (205, -57.6, 212.2, -50.6))])])
G["ops"] += [O(172, -54, "y", .96, F1, 2.2, "door")]
opG2 = [O(145, -57.6, "x", 1.83, F1, 2.2, "steel2", ext=True), O(156, -57.6, "x", 1.0, F1, 2.2, "steel", ext=True), O(135.2, -40, "y", 1.83, F1, 2.2, "steel2", ext=True), link(162, -36, "y", 1.83, F1, 2.14, "double")]
Gx = dict(name="AG", title="Auxiliary gymnasium", foot=R(135.2, -57.6, 162, -18.9), base=0, low=7.8, top=lambda x, y: rg2.height(x, y) - .2, bands=GB, roof=[rg2], ops=opG2, levels=[dict(z=F1, rooms=[room("Auxiliary gymnasium", "gym", (135.2, -57.6, 162, -18.9), h=12, top=lambda x, y: rg2.height(x, y) - .9, bands=[(0, .1, "blackbase"), (.1, 12, "wall")], door=None)])])
wr = R(162, -18.9, 186.1, 3.3)
W = dict(name="W", title="Wrestling and weights", foot=R(162, -18.9, 212.2, 3.3), base=0, low=4.4, top=lambda x, y: rg3.height(x, y) - .2, bands=GB, roof=[rg3], ops=[O(212.2, -8, "y", 1.83, F1, 2.2, "steel2", ext=True)], levels=[dict(z=F1, rooms=[room("Wrestling room", "wrestling", wr, h=3.7, est=False, door=None, bands=[(0, 1.85, "bluepads"), (1.85, 3.7, "yellowwall")]), room("Gym passage", "hall", (186.1, -18.9, 189.3, 3.3), est=False), room("Weight room", "weights", (189.3, -18.9, 212.2, 3.3), h=3.9, ceil="acoustic")])])

# ------------------------------------------------------------------ T: Charlotte Performing Arts Center
arc = lambda R_, a0, a1, n=17, cx=164.9, cy=114.5: [(cx + R_ * np.sin(np.radians(a)), cy + R_ * np.cos(np.radians(a))) for a in np.linspace(a0, a1, n)]
drum = Polygon([(150.9, 121.7), (178.8, 121.7), (178.8, 149.6), (172.6, 151.3), (172.2, 153.0), *[(x, 153.9 - (x - 164.9) ** 2 * .0165) for x in np.linspace(171.5, 158.3, 9)], (157.6, 153.0), (157.2, 151.3), (150.9, 149.6)])
lobT = Polygon([(150.9, 149.6 - 1), *arc(47.6, -17.2, 17.2), (178.8, 148.6)]).difference(drum)
stage = R(150.9, 109.8, 178.8, 121.7)
wT, eT = U(R(135.9, 105.9, 150.9, 150.9), R(144.9, 150.9, 150.9, 159)), U(R(178.8, 105.6, 193.5, 150.9), R(178.8, 150.9, 184.6, 159))
SF = lambda top: [(0, .8, "splitband"), (.8, top, "stucco")]
cone = [(-.36 * np.sin(np.radians(a)), -.36 * np.cos(np.radians(a)), 8.1 + .36 * (48.7 + 164.9 * np.sin(np.radians(a)) + 114.5 * np.cos(np.radians(a)))) for a in np.arange(-17.2, 17.3, 4.3)] + [(.4, 0, -52.1), (-.4, 0, 79.82)]
rT = Roof((Polygon([(150.2, 146), *arc(48.75, -17.9, 17.9), (179.6, 146)]).difference(drum), cone))
T1 = dict(name="T1", title="Arts center, stage house", foot=stage, base=0, low=19.5, top=20.35, bands=[(0, 20.35, "stucco")], roof=[(stage, 20.0, .35)], ops=[O(164.85, 121.7, "x", 15.2, F1, 6.6, "open", reach=.9, jamb="maroon", floor="stagefloor")], levels=[dict(z=F1, rooms=[room("Stage", "stage", stage, h=18.5, est=False, door=None)])])
T2 = dict(name="T2", title="Arts center, auditorium", foot=drum, base=0, low=14, top=14.6, bands=[(0, 14.6, "stucco")], roof=[(drum, 14.3, .3)], ops=[link(x, 151.6, 0, 1.83, F1, 2.14, "double", reach=1.4) for x in ()], levels=[dict(z=F1, rooms=[room("Auditorium", "auditorium", drum, h=11.5, est=False, door=None, floor=None, bands=[(-1.35, 0, "maroon"), (0, 3.4, "maroon"), (3.4, 11.5, "blackwall")])])])
def onarc(a, w, z0, z1, k, r=47.6, **o): p = arc(r, a, a, 1)[0]; return O(*p, -a, w, z0, z1, k, ext=True, **o)
opT3 = [onarc(a, 1.9, 5.3, 7.1, "panel", rows=2) for a in (-7.6, -4.6, 0, 4.6, 7.6)[1:4]] + [onarc(a, 3.4, F1, 3.2, "glassdoor") for a in (-4.8, 0, 4.8)]
T3 = dict(name="T3", title="Arts center, lobby", foot=lobT, base=0, low=7.6, top=lambda x, y: rT.height(x, y) - .2, bands=SF(20), roof=[rT], ops=opT3, levels=[dict(z=F1, rooms=[room("Arts center lobby", "lobby", lobT, h=4.6, est=True, medallion=[(164.9, 158, 2.2)], furnish=False)])])
T4 = dict(name="T4", title="Arts center, west side", foot=wT, base=0, low=7.0, top=7.6, bands=SF(7.6), roof=[(wT, 7.27, .33)], ops=[O(135.9, y, "y", 3.4, .9, 3.0, "store", ext=True) for y in (133, 138.5, 144)] + [O(135.9, 148.6, "y", 1.83, F1, 2.2, "steel2", ext=True), link(150.9, 153.4, "y", 2.4, F1, 2.6), O(150.9, 118, "y", 1.83, F1, 2.2, "double", reach=.9), link(150.9, 142.5, "y", 1.83, F1, 2.14, "double")], levels=[dict(z=F1, rooms=[room("Arts center west hall", "hall", U(R(147, 105.9, 150.9, 159), R(135.9, 146.5, 147, 150.9)), h=3.2), room("Black box theatre", "music", (135.9, 121, 147, 134), h=5, wall="blackwall", ceil="blackceil"), room("Dance studio", "music", (135.9, 134, 147, 146.5), h=4, floor="maple", furnish=False), room("Dressing room women", "locker", (135.9, 105.9, 147, 113.5)), room("Dressing room men", "locker", (135.9, 113.5, 147, 121)), room("Box office", "office", (144.9, 150.9, 147, 159))])])
T5 = dict(name="T5", title="Arts center, east side", foot=eT, base=0, low=7.0, top=7.6, bands=SF(7.6), roof=[(eT, 7.27, .33)], ops=[O(193.5, 113, "y", 3.4, F1, 4.0, "roll", ext=True), O(193.5, 126, "y", 1.0, F1, 2.2, "steel", ext=True), O(188.5, 150.9, "x", 1.83, F1, 2.2, "steel2", ext=True), O(184.6, 155, "y", 1.0, F1, 2.2, "steel", ext=True), O(178.8, 114, "y", 3.2, F1, 4.2, "open", reach=.9), link(178.8, 153.4, "y", 2.4, F1, 2.6), link(178.8, 142.5, "y", 1.83, F1, 2.14, "double")], levels=[dict(z=F1, rooms=[room("Arts center east hall", "hall", U(R(178.8, 122.5, 182.4, 159), R(182.4, 146.5, 193.5, 150.9)), h=3.2), room("Scene shop", "shop", (178.8, 105.6, 193.5, 122.5), h=6.4), room("Restrooms women", "wc", (182.4, 138, 193.5, 146.5)), room("Restrooms men", "wc", (182.4, 130, 193.5, 138)), room("Orchestra storage", "store", (182.4, 122.5, 193.5, 130)), room("Usher room", "office", (182.4, 150.9, 184.6, 159), door=None)])])
fy = R(130, 105.9, 135.9, 129)
T6 = dict(name="T6", title="Arts center, foyer from the school", foot=U(fy, R(130, 103.6, 135.9, 105.9)), base=0, low=4.9, top=5.35, bands=[(0, .5, "brickband"), (.5, 5.35, "stucco")], roof=[(U(fy, R(130, 103.6, 135.9, 105.9)), 5.1, .25)], ops=wins([113.5, 118.5, 123.5], "y", 130, 3.4, .9, 3.3, "store") + [O(133, 129, "x", 2.4, F1, 3, "glassdoor", ext=True)], levels=[dict(z=F1, rooms=[room("Arts foyer", "lobby", U(fy, R(130, 103.6, 135.9, 105.9)), medallion=[(133, 116, 1.8)])])])
T6["ops"] += [link(135.9, 107.5, "y", .96, F1, 2.14, "door"), link(135.9, 126, "y", .96, F1, 2.14, "door")]

# ------------------------------------------------------------------ stand-alone buildings
rY = Roof((R(248.4, 57.0, 269.2, 77.5), [(.3367, 0, -76.68), (-.3358, 0, 97.33), (0, .3303, -11.66), (0, -.3353, 32.9)]))
Y = dict(name="Y", title="Central plant", foot=R(250.6, 59.2, 266.9, 75.3), base=0, low=6.8, top=lambda x, y: rY.height(x, y) - .2, bands=[(0, .8, "splitband"), (.8, 20, "stucco")], roof=[rY], ops=[O(258.7, 75.3, "x", 3.6, F1, 3.6, "roll", ext=True), O(250.6, 66, "y", 1.83, F1, 2.2, "steel2", ext=True), O(266.9, 66, "y", 1.0, F1, 2.2, "steel", ext=True)], levels=[dict(z=F1, rooms=[room("Chiller plant", "mech", (250.6, 59.2, 266.9, 75.3), h=5, door=None)])])
rF = Roof((R(346.9, -187.0, 429.2, -161.2), [(0, -.3333, -49.13), (0, .3335, 66.6), (.3343, 0, -111.4), (-.3341, 0, 148.05)]), (R(371.8, -187.7, 404.6, -160.0), [(.3348, 0, -120.7), (-.3342, 0, 138.92)]), *[(R(x - 2.3, y - 3 if y > -174 else y - 1, x + 2.3, y + 1 if y > -174 else y + 3), [(.7, 0, 7.6 - .7 * x), (-.7, 0, 7.6 + .7 * x)]) for x in (359.5, 368.2, 406.8, 415.8) for y in (-166.6, -180.8)])
fF = R(348.6, -185.4, 427.6, -162.8)
opF = wins([353, 362, 371, 408, 417, 424], "x", -162.8, 1.6, 2.2, 3.1, "panel", rows=1) + wins([353, 362, 371, 408, 417, 424], "x", -185.4, 1.6, 2.2, 3.1, "panel", rows=1) + [O(x, -162.8, "x", w, F1, h, k, ext=True) for x, w, h, k in ((377, 1.83, 2.2, "steel2"), (383.5, 3.0, 2.6, "roll"), (388.1, 3.2, 3, "glassdoor"), (393, 3.0, 2.6, "roll"), (399, 1.83, 2.2, "steel2"))] + [O(x, -185.4, "x", 1.83, F1, 2.2, "steel2", ext=True) for x in (358, 379.5, 397.5, 420)] + [O(388.1, -185.4, "x", 3.2, F1, 3, "glassdoor", ext=True)]
Fh = dict(name="FH", title="Stadium fieldhouse", foot=fF, base=0, low=4.4, top=lambda x, y: rF.height(x, y) - .2, bands=[(0, .9, "splitband"), (.9, 20, "stucco")], roof=[rF], ops=opF, levels=[dict(z=F1, rooms=[room("Fieldhouse hall", "hall", U(R(385.8, -185.4, 390.4, -162.8), R(355, -175.6, 421, -172.8)), h=2.8), room("Home locker room", "locker", (348.6, -172.8, 372, -162.8)), room("Home meeting room", "class", (348.6, -185.4, 366, -175.6), board="W"), room("Coaches and trainers", "office", (366, -185.4, 376, -175.6)), room("Restrooms south-west", "wc", (376, -185.4, 385.8, -175.6)), room("Concessions west", "kitchen", (372, -172.8, 385.8, -162.8)), room("Concessions east", "kitchen", (390.4, -172.8, 404, -162.8)), room("Visitor locker room", "locker", (404, -172.8, 427.6, -162.8)), room("Restrooms south-east", "wc", (390.4, -185.4, 400, -175.6)), room("Officials", "office", (400, -185.4, 410, -175.6)), room("Equipment", "store", (410, -185.4, 427.6, -175.6))])])
rPr = Roof((R(319.2, -73.6, 325.2, -58.4), [(.3014, 0, -84.8), (0, 0, 12.35)]))
Pr = dict(name="PB", title="Press box", foot=R(319.6, -73.2, 324.9, -58.8), base=7.4, low=11, top=lambda x, y: rPr.height(x, y) - .2, bands=[(7.4, 20, "stucco")], roof=[rPr], ops=[O(324.9, y, "y", 2.5, 9.4, 10.7, "panel", ext=True, cols=2, rows=1) for y in np.arange(-71.6, -59, 2.8)], levels=[dict(z=8.4, rooms=[room("Press box", "press", (319.6, -73.2, 324.9, -58.8), h=2.7, door=None)])])
HG = R(278.4, 143.2, 317.6, 176.6)
Hg = dict(name="HG", title="Aviation hangar (new, seen only from above)", foot=HG, base=0, low=8, top=9.0, bands=[(0, 1.2, "splitface"), (1.2, 9.0, "canopywhite")], roof=[Roof((R(277.8, 142.6, 318.2, 177.2), [(0, .06, 9.0 - .06 * 142.6), (0, -.06, 9.0 + .06 * 177.2)]))], ops=[O(317.6, 160, "y", 24, F1, 7, "roll", ext=True), O(284, 143.2, "x", 1.83, F1, 2.2, "steel2", ext=True)], levels=[dict(z=F1, rooms=[room("Hangar bay", "mech", R(290, 143.2, 317.6, 176.6), h=8, door=None), room("Aviation classroom", "class", (278.4, 160, 290, 176.6), board="N", h=3.2, door=None), room("Aviation lab", "lab", (278.4, 143.2, 290, 160), h=3.2, door=None)])])
Hg["ops"] += [O(290, 158, "y", 1.0, F1, 2.2, "door"), O(290, 162, "y", 1.0, F1, 2.2, "door")]

ALL = [A, Lk1, Lk2, C, D, K, Sx, Lf, P1, P2, P3, G1, G2, B, N, Eb, Ez, Q, H1, H2, H3, H4, G, Gx, W, T1, T2, T3, T4, T5, T6, Y, Fh, Pr, Hg]
