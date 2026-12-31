"""Floor plans to geometry: rooms with finishes, openings with frames, stairs, ceilings and furniture.

A building is a dict: name, foot, bands (outside wall materials by height), top (height function or number),
roof (list of Roof or flat), levels [{z, rooms}], ops (openings). A room is made with `room`.
"""
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, Point, box as sbox
from shapely.ops import unary_union
from . import kit
from .geom import Opening, inner, rect, wall_face, UP, E
from .kit import box, bar, tube, lathe

KINDS = {}


def room(name, kind, shape, h=None, **o):
    p = shape if hasattr(shape, "geom_type") else rect(*shape) if len(shape) == 4 and np.isscalar(shape[0]) else Polygon(shape)
    return dict(name=name, kind=kind, poly=p, h=h, **o)


STYLE = {  # floor, wall, base, ceiling, height
    "hall": ("vct", "wall", "navybase", "acoustic", 3.0), "lobby": ("vct", "wall", "navybase", "acoustic", 3.2), "class": ("vct", "wall", "navybase", "acoustic", 3.3),
    "lab": ("vct", "wall", "navybase", "acoustic", 3.3), "office": ("carpet", "wall", "navybase", "acoustic", 2.75), "wc": ("quarrygrey", "tilewall", "tilenavy", "acoustic", 2.7),
    "store": ("sealed", "wall", "navybase", "acoustic", 2.9), "stair": ("vct", "wall", "navybase", "acoustic", 3.0), "media": ("carpetblue", "wall", "navybase", "acoustic", 6.5),
    "shop": ("sealed", "wall", "navybase", "deck", 4.0), "gym": ("maple", "wall", "blackbase", "gymdeck", 7.5), "wrestling": ("mat", "wall", "blackbase", "acousticblue", 3.6),
    "cafeteria": ("vct", "wall", "navybase", "acoustic", 4.2), "kitchen": ("quarry", "tilewall", "quarrybase", "acoustic", 3.0), "auditorium": ("carpet", "maroon", "blackbase", "blackceil", 9.0),
    "stage": ("stagefloor", "blackwall", "blackbase", "blackceil", 9.0), "music": ("carpet", "wall", "navybase", "acoustic", 4.0), "mech": ("sealed", "block", "sealed", "deck", 4.0),
    "locker": ("sealedgrey", "wall", "navybase", "acoustic", 2.75), "weights": ("rubber", "wall", "blackbase", "deck", 5.0), "elevator": ("rubber", "steel", "steel", "acoustic", 2.6),
    "press": ("carpet", "wall", "navybase", "acoustic", 2.7),
}


def ring_edges(poly, cw):
    for g in shapely.get_parts(poly):
        if g.geom_type != "Polygon": continue
        for i, r in enumerate([g.exterior, *g.interiors]):
            c = np.array(r.coords); inside_left = shapely.is_ccw(r) == (i == 0)
            if inside_left == cw: c = c[::-1]
            yield from zip(c[:-1], c[1:])


def auto_doors(level, ops):
    """Give each room without an entry a door to the nearest hall or lobby on its longest shared wall."""
    halls = [r for r in level["rooms"] if r["kind"] in ("hall", "lobby") or r.get("via")]
    for i, r in enumerate(level["rooms"]):
        d = r.get("door", None if r["kind"] in ("hall", "lobby") else "auto")
        if d is None: continue
        best = None
        for h in halls:
            if h is r: continue
            s = r["poly"].boundary.intersection(h["poly"].buffer(0.03, join_style=2))
            for g in shapely.get_parts(shapely.line_merge(s) if s.geom_type == "MultiLineString" else s):
                if g.geom_type != "LineString": continue
                c = np.array(g.coords)
                for a, b in zip(c[:-1], c[1:]):
                    L = np.hypot(*(b - a))
                    if L > 1.15 and (best is None or L > best[0]): best = (L, a, b)
        if not best: level.setdefault("nodoor", []).append(r["name"]); continue
        L, a, b = best
        if (a[0] + a[1]) > (b[0] + b[1]): a, b = b, a
        kind = r.get("leaf", "double" if r["kind"] in ("gym", "cafeteria", "media", "music", "auditorium", "wrestling", "weights", "shop", "stair") else "door")
        w = 1.83 if kind == "double" else 0.96
        t = min(L / 2, 0.45 + w / 2) if (i % 2) else max(L / 2, L - 0.45 - w / 2)
        if L > 6 and kind == "double": t = L / 2
        for t in ([t] if L < 14 or kind == "double" else [0.45 + w / 2, L - 0.45 - w / 2]):
            p = a + (b - a) / L * t
            ops.append(Opening(*p, "x" if abs(b[0] - a[0]) > abs(b[1] - a[1]) else "y", w, level["z"], level["z"] + 2.14, kind, into=np.array(r["poly"].representative_point().coords[0]), sign=r["name"]))


def build(m, blds, floor_lift=0.0):
    for b in blds:
        for lv in b["levels"]: auto_doors(lv, b["ops"])
    every = [o for b in blds for o in b["ops"]]
    for b in blds:
        n, foot = b["name"], b["foot"]
        near = [o for o in every if foot.buffer(1.2).intersects(Point(*o.p))]
        others = [k for k in blds if k is not b and k["foot"].buffer(0.5).intersects(foot)]
        top = b["top"]; high = b.get("high", 40)
        for g in shapely.get_parts(foot):
            for p, q in ring_edges(g, False):
                L = np.hypot(*(q - p));
                if L < 0.02: continue
                u = (q - p) / L; cut = []
                for k in others:
                    line = LineString([p + E(u[1], -u[0]) * 0.12, q + E(u[1], -u[0]) * 0.12]).intersection(k["foot"].buffer(0.35, join_style=2))
                    for s in shapely.get_parts(line):
                        if s.geom_type == "LineString" and s.length > 0.3:
                            a, c = sorted((np.array(s.coords)[[0, -1]] - p) @ u); cut.append(sbox(a - 0.02, k["base"], c + 0.02, k["low"]))
                bl = b["bands"](p, q) if callable(b["bands"]) else b["bands"]
                bands = [x for x in bl if x[0] < (top if np.isscalar(top) else high)]
                if np.isscalar(top): bands[-1] = (bands[-1][0], top, bands[-1][2]); wall_face(m, n + "|x", p, q, bands, [o for o in near if o.ext], None, cut)
                else: wall_face(m, n + "|x", p, q, bands[:-1] + [(bands[-1][0], high, bands[-1][2])], [o for o in near if o.ext], top, cut)
        for r in b.get("roof", []):
            if isinstance(r, tuple): flat_roof(m, n, *r)
            else: r.build(m, n + "|r", walls=foot)
        for i, lv in enumerate(b["levels"], 1):
            lay = f"{n}|{lv.get('n', i)}"
            solid = foot
            for r in lv["rooms"]:
                poly = r["inner"] = inner(r["poly"], foot, ext=r.get("ext", 0.30))
                if poly.is_empty: print("empty room", n, r["name"]); continue
                fl, wl, bs, cl, h = STYLE[r["kind"]]
                fl, wl, bs, cl = r.get("floor", fl), r.get("wall", wl), r.get("base", bs), r.get("ceil", cl)
                z, h = lv["z"], r["h"] or h
                if r["kind"] == "stair" and r.get("up"): h = r["up"] - z  # the well is open to the floor above
                r.update(z=z, H=h, layer=lay)
                bands = r.get("bands") or [(0, 0.1, bs), (0.1, h, wl)]
                acc = r.get("accent", {})
                for p, q in ring_edges(poly, True):
                    u = (q - p) / max(np.hypot(*(q - p)), 1e-9); side = "ENWS"[int(np.round(np.degrees(np.arctan2(u[0], -u[1])) / 90)) % 4]  # wall's compass side in the room
                    bd = [(z + a, z + c, acc.get(side, k) if k == wl else k) for a, c, k in bands]
                    tp = r.get("top")
                    wall_face(m, lay, p, q, bd, near, tp)
                if r["kind"] == "stair": stairs(m, lay, r, poly, lv, b); 
                else:
                    F = poly.difference(r["void"]) if r.get("void") is not None else poly
                    if fl: m.flat(lay, fl, F, z + floor_lift, res=1.2)
                    if fl == "vct" and r["kind"] in ("hall", "lobby"): borders(m, lay, r, F, z)
                if cl and not (r["kind"] == "stair" and r.get("lower")):
                    if r.get("top"): m.face(lay, cl, shapely.affinity.scale(poly, 1, -1, origin=(0, 0)), (0, 0, 0), (1, 0, 0), (0, -1, 0), 2.0, z=lambda x, y, t=r["top"]: t(x, y))
                    else: m.flat(lay, cl, poly, z + h, down=True, res=1.6)
                if r["kind"] in LIGHTS or r.get("light"): lights(m, lay, r, poly)
                m.rooms.append(dict(b=n, level=lv.get("n", i), name=r["name"], kind=r["kind"], z=round(z, 2), h=h, est=bool(r.get("est", True)), at=[round(float(v), 2) for v in poly.representative_point().coords[0]], box=[round(float(v), 2) for v in poly.bounds]))
                fn = KINDS.get(r["kind"])
                if fn and r.get("furnish", True):
                    had = {k: len(v) for k, v in m.inst.items()}; fn(m, lay, r, poly, z); safe = poly.buffer(0.02)
                    for k, v in m.inst.items():
                        if k[0] == lay: v[had.get(k, 0):] = [i for i in v[had.get(k, 0):] if safe.contains(Point(i[0, 3], i[1, 3]))]
                solid = solid.difference(poly)
            for o in b["ops"]:
                if o.z0 <= lv["z"] + 2.3 and o.z1 >= lv["z"] + 2.3: pass
            for lo in b["levels"]:  # tall rooms from the floor below stay open
                for r in lo["rooms"]:
                    if lo["z"] < lv["z"] - .5 and r.get("inner") is not None and lo["z"] + r.get("H", 0) > lv["z"] + 1: solid = solid.difference(r["inner"])
            if not solid.is_empty: m.flat(f"{n}|c{lv.get('n', i)}", "cap", solid, lv["z"] + 2.3, res=None)
        if b.get("floors", True):
            for lv in b["levels"][1:]:  # slab edge seen from below in voids is not modelled
                pass
        m.foot = getattr(m, "foot", []) + [foot]
    for b in blds:
        for o in b["ops"]: fill(m, b, o)


LIGHTS = {"hall", "lobby", "class", "lab", "office", "wc", "store", "media", "wrestling", "cafeteria", "kitchen", "music", "locker", "stair", "elevator", "press", "shop", "weights", "mech"}


def lights(m, lay, r, poly):
    x0, y0, x1, y1 = poly.bounds; W, D = x1 - x0, y1 - y0
    z = r["z"] + r["H"] - 0.004
    long_x = W > D; zt = (lambda x, y: float(np.ravel(r["top"](x, y))[0]) - 0.03) if r.get("top") else (lambda x, y: z)
    if r["kind"] in ("shop", "weights", "mech"):
        nx, ny = max(1, round(W / 3)), max(1, round(D / 3))
        for i in range(nx):
            for j in range(ny):
                x, y = x0 + W * (i + .5) / nx, y0 + D * (j + .5) / ny
                if poly.buffer(-.4).contains(Point(x, y)): m.put(lay, "troffer", x, y, min(zt(x, y), r["z"] + 6) - .25)
        return
    if r["kind"] in ("hall", "wc", "store", "office", "locker", "stair"): sx, sy = (3.6, 2.6) if long_x else (2.6, 3.6)
    else: sx, sy = (3.05, 2.44)
    if r["kind"] == "elevator": sx = sy = 3
    nx, ny = max(1, int(round(W / sx))), max(1, int(round(D / sy)))
    if r["kind"] == "stair" and r.get("lower"): return
    if r["kind"] == "hall" and poly.area < .8 * W * D:  # halls that branch: one row along the middle of each arm
        done = []
        for ax in (0, 1):
            for t in np.arange((x0, y0)[ax] + 1.6, (x1, y1)[ax], 3.6):
                cut = poly.intersection(LineString([(t, y0 - 1), (t, y1 + 1)] if ax == 0 else [(x0 - 1, t), (x1 + 1, t)]))
                for g in shapely.get_parts(cut):
                    if .9 < g.length < 6 and all(np.hypot(g.centroid.x - a, g.centroid.y - b) > 2.6 for a, b in done): done.append((g.centroid.x, g.centroid.y)); m.put(lay, "troffer", g.centroid.x, g.centroid.y, zt(g.centroid.x, g.centroid.y), 0 if ax == 0 else 90)
        return
    for i in range(nx):
        for j in range(ny):
            x, y = x0 + W * (i + 0.5) / nx, y0 + D * (j + 0.5) / ny
            q = round(x / 0.61) * 0.61 + 0.305, round(y / 0.61) * 0.61 + 0.305
            if poly.buffer(-0.35).contains(Point(q)): x, y = q
            if poly.buffer(-0.35).contains(Point(x, y)): m.put(lay, "troffer", x, y, zt(x, y), 0 if W >= D else 90)
    if r["kind"] in ("class", "lab", "cafeteria", "hall", "lobby") and W * D > 25:
        for i in range(max(1, int(W * D / 45))):
            x, y = x0 + W * ((i + 0.5) / max(1, int(W * D / 45))), y0 + D * (0.35 if W > D else (i + 0.3) / max(1, int(W * D / 45)))
            x, y = round(x / 0.61) * 0.61, round(y / 0.61) * 0.61 + 0.915
            if poly.buffer(-0.5).contains(Point(x, y)): m.put(lay, "diffuser", x, y, zt(x, y), 0)


def borders(m, lay, r, poly, z):
    """Navy edge strips, and the round navy and yellow medallions in the lobbies."""
    ring = poly.difference(poly.buffer(-0.30, join_style=2))
    if r["kind"] == "lobby" or r.get("border"): m.flat(lay, "vctnavy", ring, z + 0.003, res=2)
    for cx, cy, rad in r.get("medallion", []):
        c = Point(cx, cy)
        d = Polygon([(cx - rad * .62, cy), (cx, cy - rad * .62), (cx + rad * .62, cy), (cx, cy + rad * .62)])
        m.flat(lay, "vctnavy", c.buffer(rad, 32).difference(d).intersection(poly), z + 0.004, res=1.2)
        m.flat(lay, "vctyellow", d.intersection(poly), z + 0.005, res=1.2)


def stairs(m, lay, r, poly, lv, b):
    """A dog-leg stair. `r['dir']` points from the door into the stair; `r['up']` is the next floor height."""
    x0, y0, x1, y1 = poly.bounds; d = r["dir"]; z0 = lv["z"]
    L, W = (x1 - x0, y1 - y0) if d in "EW" else (y1 - y0, x1 - x0)
    head = {"E": 0, "N": 90, "W": 180, "S": 270}[d]
    org = {"E": (x0, (y0 + y1) / 2), "W": (x1, (y0 + y1) / 2), "N": ((x0 + x1) / 2, y0), "S": ((x0 + x1) / 2, y1)}[d]
    P = lambda s: kit.place(s, (*org, 0), head)
    H = r.get("up"); near = r.get("near", 1.7)
    strip = {"E": sbox(x0, y0, x0 + near, y1), "W": sbox(x1 - near, y0, x1, y1), "N": sbox(x0, y0, x1, y0 + near), "S": sbox(x0, y1 - near, x1, y1)}[d]
    if r.get("lower") or not r.get("above", False): m.flat(lay, r.get("floor", "vct"), poly, z0, res=1.2)
    else: m.flat(lay, "vct", strip, z0, res=1.2); m.flat(lay, "wall", strip, z0 - 0.3, down=True, res=1.2)
    if r.get("above"):
        ex = near
        m.add(lay, P(rail_run([(ex, 0.12, z0), (ex, W / 2 - 0.05, z0)], "navyrail") + box("navybase", (ex - .02, -W / 2, z0 - 0.3), (ex + .02, W / 2, z0))))
    if not H: return
    n = int(np.ceil((H - z0) / 0.172)); n += n % 2; rise = (H - z0) / n; half = n // 2; going = min(0.29, (L - near - 1.3) / half); land = near + going * half
    out = []
    for i in range(half):
        a, zt = near + i * going, z0 + (i + 1) * rise
        out += box("navystep", (a, 0.06, zt - 0.05), (a + going + 0.03, W / 2, zt)) + box("wall", (a + .02, 0.08, zt - rise - 0.12), (a + going, W / 2 - .01, zt - 0.05))
        a2, z2 = land - i * going, z0 + (half + i + 1) * rise
        out += box("navystep", (a2 - going - 0.03, -W / 2, z2 - 0.05), (a2, -0.06, z2)) + box("wall", (a2 - going, -W / 2 + .01, z2 - rise - 0.12), (a2 - .02, -0.08, z2 - 0.05))
    zm = z0 + half * rise
    out += box("navystep", (land, -W / 2, zm - 0.2), (L, W / 2, zm))
    out += rail_run([(near, 0.1, z0 + rise), (land, 0.1, zm + rise * .5)], "navyrail") + rail_run([(land, -0.1, zm + rise), (near, -0.1, H + rise * .5)], "navyrail")
    for y, a, c in ((W / 2 - 0.09, (near, z0 + rise), (land, zm + rise)), (-W / 2 + 0.09, (land, zm + rise), (near, H + rise))):
        out += tube("navyrail", [(a[0], y, a[1] + 0.86), (c[0], y, c[1] + 0.86)], 0.02, 6)
    for sx, zz in ((L - .06, zm + 2.35), (.0, 0)):
        if zz: out += box("troffer", (sx - .06, -.6, zz), (sx, .6, zz + .16))
    out += box("troffer", (near * .5 - .5, W / 2 - .07, z0 + 2.45), (near * .5 + .5, W / 2, z0 + 2.6))
    m.add(lay, P(out))


def rail_run(pts, mat="bronze", h=1.07, gap=0.115, post=1.6, thin=0.016):
    """Picket railing along points at floor height."""
    out = []; p = np.asarray(pts, float)
    for a, b in zip(p[:-1], p[1:]):
        L = np.linalg.norm((b - a)[:2])
        if L < 0.05: continue
        for z in (0.1, h): out += bar(mat, a + UP * z, b + UP * z, 0.045, 0.045)
        k = max(1, int(L / gap)); s = (np.arange(k) + 0.5) / k
        out += pickets(mat, a + (b - a) * s[:, None], 0.1, h, thin)
        k = max(1, int(np.ceil(L / post)))
        for t in np.linspace(0, 1, k + 1): out += box(mat, (*((a + (b - a) * t)[:2] - .025), (a + (b - a) * t)[2]), (*((a + (b - a) * t)[:2] + .025), (a + (b - a) * t)[2] + h))
    return out


def pickets(mat, base, z0, z1, w):
    """Many thin upright bars: two crossed quads each, seen from both sides."""
    n = len(base); v, no, t = [], [], []
    for k, (dx, dy) in enumerate(((w / 2, 0), (0, w / 2))):
        for s in (1, -1):
            q = np.stack([base + (-dx * s, -dy * s, z0), base + (dx * s, dy * s, z0), base + (dx * s, dy * s, z1), base + (-dx * s, -dy * s, z1)], 1)
            t.append((np.array([(0, 1, 2), (0, 2, 3)]) + 4 * (np.arange(n)[:, None, None] + n * len(v))).reshape(-1, 3)); v.append(q.reshape(-1, 3)); no.append(np.tile((dy * s, -dx * s, 0) / np.hypot(dx, dy), (4 * n, 1)))
    v = np.concatenate(v)
    return [(mat, v, np.concatenate(no), v[:, [0, 2]], np.concatenate(t))]


def flat_roof(m, n, poly, z, parapet=0.4, mat="membrane", cope="coping", side="stucco"):
    m.flat(n + "|r", mat, poly.buffer(-0.28, join_style=2) if parapet else poly, z, res=3)
    if parapet:
        w = poly.buffer(0.03, join_style=2).difference(poly.buffer(-0.32, join_style=2))
        m.slab(n + "|r", cope, w, z + parapet - 0.06, z + parapet)
        m._hole = False
        for g in shapely.get_parts(poly.buffer(-0.3, join_style=2)):
            for p, q in ring_edges(g, True): wall_face(m, n + "|r", p, q, [(z, z + parapet - 0.06, side)], [])


# --- What fills an opening

def muntins(w, h, cols, rows, f=0.05, t=0.022, deep=0.05, mat="bronze", glass="glass", split=None):
    """A glazed frame, x in -w/2..w/2, z 0..h, centred on y=0."""
    s = box(mat, (-w / 2, -deep / 2, 0), (w / 2, deep / 2, f)) + box(mat, (-w / 2, -deep / 2, h - f), (w / 2, deep / 2, h)) + box(mat, (-w / 2, -deep / 2, f), (-w / 2 + f, deep / 2, h - f)) + box(mat, (w / 2 - f, -deep / 2, f), (w / 2, deep / 2, h - f))
    for i in range(1, cols): x = -w / 2 + w * i / cols; s += box(mat, (x - t / 2, -deep * .3, f), (x + t / 2, deep * .3, h - f))
    for i in range(1, rows):
        z = h * i / rows; k = f * .8 if split and i == split else t / 2
        s += box(mat, (-w / 2 + f, -deep * .3, z - k), (w / 2 - f, deep * .3, z + k))
    q = [(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)]
    s += [(glass, E(*q), np.tile(E(0, -1, 0), (4, 1)), E(*[(a[0], a[2]) for a in q]), np.array([(0, 1, 2), (0, 2, 3)]))]
    return s


def leaf(w, h, lite="narrow", mat="oak", push=True):
    """A door leaf hinged at x=0, closed along +x."""
    t = 0.045; s = []
    if lite == "narrow" and w > 0.6:
        a, b, z0, z1 = w - 0.27, w - 0.15, 1.05, 1.75
        s += box(mat, (0, -t / 2, 0.01), (a, t / 2, h)) + box(mat, (b, -t / 2, 0.01), (w, t / 2, h)) + box(mat, (a, -t / 2, 0.01), (b, t / 2, z0)) + box(mat, (a, -t / 2, z1), (b, t / 2, h)) + box("glass", (a, -.004, z0), (b, .004, z1))
    elif lite == "full":
        f = 0.11
        s += box(mat, (0, -t / 2, 0.01), (f, t / 2, h)) + box(mat, (w - f, -t / 2, 0.01), (w, t / 2, h)) + box(mat, (f, -t / 2, 0.01), (w - f, t / 2, 0.26)) + box(mat, (f, -t / 2, h - f), (w - f, t / 2, h)) + box("glass", (f, -.004, .26), (w - f, .004, h - f))
    else: s += box(mat, (0, -t / 2, 0.01), (w, t / 2, h))
    for y in (-1, 1):
        if push: s += box("steel", (0.12, y * 0.055 - .012, 0.98), (w - 0.08, y * 0.055 + .012, 1.04))
        else: s += box("steel", (w - 0.17, y * 0.06 - .01, 0.99), (w - 0.05, y * 0.06 + .01, 1.01)) + box("steel", (w - 0.09, y * 0.035 - .012, 0.93), (w - 0.05, y * 0.035 + .012, 1.07))
        if mat == "oak": s += box("steel", (0.02, y * 0.0245 - .001, 0.03), (w - 0.02, y * 0.0245 + .001, 0.28))
    return s


def fill(m, b, o):
    if not (o.lo or o.hi): m.missed = getattr(m, "missed", []) + [(b["name"], o.kind, tuple(np.round(o.p, 1)), round(o.z0, 1))]; return
    lo, hi = min(o.lo + o.hi), max(o.lo + o.hi)
    if hi - lo < 0.04: lo, hi = lo - .1, hi + .1
    lv = 1
    for i, l in enumerate(b["levels"], 1):
        if o.z0 >= l["z"] - 0.4: lv = l.get("n", i)
    lay = f"{b['name']}|{'x' if o.ext else lv}"
    outside = -1 if not b["foot"].buffer(0.05).contains(Point(*(o.p - o.n * 0.6))) else 1  # n side that is outdoors
    head = np.degrees(np.arctan2(o.d[1], o.d[0])); w, h = o.w, o.z1 - o.z0
    P = lambda s, y=0.0: kit.place(s, (*(o.p + o.n * y), o.z0), head)
    k = o.kind; dark = o.o.get("mat", "bronze" if k not in ("sash",) else "whitetrim")
    jm = o.o.get("jamb", {"sash": "whitetrim", "open": "wall", "arch": "brick", "cased": "wall"}.get(k, "bronze" if k in ("door", "double", "steel", "steel2", "store", "glassdoor", "entry") else "wall"))
    # reveal: jambs, head and sill or threshold
    D = hi - lo; mid = (lo + hi) / 2; s = []
    if o.o.get("arch"):
        r = w / 2; th = np.linspace(0, np.pi, 17); c = np.c_[r * np.cos(th), h - r + r * np.sin(th)]; c = np.r_[[(r, 0)], c, [(-r, 0)]]
        for a, e in zip(c[:-1], c[1:]):
            v = E((a[0], lo, a[1]), (e[0], lo, e[1]), (e[0], hi, e[1]), (a[0], hi, a[1])); nn = np.cross(v[1] - v[0], v[3] - v[0]); nn /= np.linalg.norm(nn); inw = E(0, 0, h - r) - v.mean(0)
            t = np.array([(0, 1, 2), (0, 2, 3)]); 
            if nn @ (inw * [1, 0, 1]) < 0: nn, t = -nn, t[:, ::-1]
            s.append((jm, v, np.tile(nn, (4, 1)), v[:, [1, 2]], t))
    else:
        for q, nn, mt in ((((-w / 2, lo, 0), (-w / 2, hi, 0), (-w / 2, hi, h), (-w / 2, lo, h)), (1, 0, 0), jm), (((w / 2, hi, 0), (w / 2, lo, 0), (w / 2, lo, h), (w / 2, hi, h)), (-1, 0, 0), jm), (((-w / 2, lo, h), (-w / 2, hi, h), (w / 2, hi, h), (w / 2, lo, h)), (0, 0, -1), jm)):
            v = E(*q); f = np.cross(v[1] - v[0], v[2] - v[0]); t = np.array([(0, 1, 2), (0, 2, 3)]); t = t if f @ E(*nn) > 0 else t[:, ::-1]
            s.append((mt, v, np.tile(E(*nn), (4, 1)), v[:, [1, 2]] if nn[0] else v[:, :2], t))
    q = E((-w / 2, lo, 0), (w / 2, lo, 0), (w / 2, hi, 0), (-w / 2, hi, 0)); floor = o.o.get("floor", "vct" if k in ("door", "double", "open", "store", "glassdoor", "steel", "steel2", "entry") else "sill")
    s.append((floor, q + [0, 0, .002 if floor == "vct" else 0], np.tile(UP, (4, 1)), (q @ kit.turn(head).T + [*o.p, 0])[:, :2], np.array([(0, 1, 2), (0, 2, 3)])))
    m.add(lay, P(s))
    y = mid if not o.ext else (lo + 0.11 if outside < 0 else hi - 0.11)
    s = []
    if k == "sash": s = muntins(w, h, o.o.get("cols", 3), o.o.get("rows", 6), 0.06, 0.022, 0.07, "whitetrim", "glassblind", split=o.o.get("rows", 6) // 2); s += box("whitetrim", (-w / 2 - .06, outside * .11 - .05, -.07), (w / 2 + .06, outside * .11 + .05, 0))
    elif k == "bronze": s = muntins(w, h, o.o.get("cols", 3), o.o.get("rows", 4), 0.05, 0.022, 0.07, "bronze", "glassdark"); s += box("sill", (-w / 2 - .05, outside * .11 - .06, -.07), (w / 2 + .05, outside * .11 + .05, 0))
    elif k == "panel": s = muntins(w, h, o.o.get("cols", 2), o.o.get("rows", 2), 0.06, 0.05, 0.08, "bronze", "glassdark")
    elif k == "store": s = muntins(w, h, max(1, round(w / o.o.get("bay", 1.3))), o.o.get("rows", 3 if h > 3 else 2), 0.05, 0.05, 0.11, "bronze", o.o.get("glass", "glassdark"))
    elif k in ("glassdoor", "entry"):
        dh = min(h, 2.2); mt = "bronze" if k == "glassdoor" else "whitetrim"; W = min(w, 1.9)
        if h > dh + .1: s += kit.place(muntins(w, h - dh, max(2, round(w / .9)), 1, .05, .04, .1, mt, "glassdark"), (0, 0, dh))
        if w > W + .3:
            for a in (-1, 1): s += kit.place(muntins((w - W) / 2, dh, 1, 1, .05, .04, .1, mt, "glassdark"), (a * (w + W) / 4, 0, 0))
        s += kit.place(leaf(W / 2 - .01, dh - .02, "full", mt), (-W / 2, 0, 0)) + kit.place(leaf(W / 2 - .01, dh - .02, "full", mt), (W / 2, 0, 0), 180)
    elif k in ("door", "double", "steel", "steel2"):
        mt = o.o.get("mat", "oak" if k in ("door", "double") else "bronzedoor"); f = .05; lt = o.o.get("lite", "narrow" if mt == "oak" else None)
        for a in (-1, 1): s += box("bronze", (a * (w / 2 - f / 2) - f / 2, -.07, 0), (a * (w / 2 - f / 2) + f / 2, .07, h))
        s += box("bronze", (-w / 2, -.07, h - f), (w / 2, .07, h)); iw = w - 2 * f
        if k in ("door", "steel"): s += kit.place(leaf(iw, h - f, lt, mt, push=k == "steel"), (-iw / 2, 0, 0))
        else: s += kit.place(leaf(iw / 2 - .005, h - f, lt, mt), (-iw / 2, 0, 0)) + kit.place(leaf(iw / 2 - .005, h - f, lt, mt), (iw / 2, 0, 0), 180)
        if not o.ext: s += box("signplate", (w / 2 + .12, (lo - mid) - .012, 1.4), (w / 2 + .32, (lo - mid) - .002, 1.62)) + box("signplate", (-w / 2 - .32, (hi - mid) + .002, 1.4), (-w / 2 - .12, (hi - mid) + .012, 1.62))
    elif k == "roll":
        s = box("rollframe", (-w / 2, -.05, 0), (-w / 2 + .08, .05, h)) + box("rollframe", (w / 2 - .08, -.05, 0), (w / 2, .05, h))
        for i in range(int(h / .3)): s += box("rolldoor", (-w / 2 + .08, -.025, i * .3), (w / 2 - .08, .02, i * .3 + .285))
    elif k == "louver":
        s = box("bronze", (-w / 2, .02, 0), (w / 2, .03, h))
        for i in range(int(h / .11)): s += kit.place(box("bronze", (-w / 2, -.045, -.006), (w / 2, .045, .006)), (0, 0, .05 + i * .11), tilt=kit.turn(-35 * (-outside), "x"))
    elif k == "case":  # display case: glass front, lit shelves behind
        s = muntins(w, h, max(1, round(w / 1.5)), 1, .05, .05, .06, "bronze", "glass")
        d = o.o.get("back", 1) * .34
        if d:
            a, b = sorted((d, d * .94)); s += box("whitetrim", (-w / 2, a, 0), (w / 2, b, h)) + box("whitetrim", (-w / 2, min(d, 0), -.03), (w / 2, max(d, 0), 0)) + box("whitetrim", (-w / 2, min(d, 0), h), (w / 2, max(d, 0), h + .03))
            for e in (-1, 1): s += box("whitetrim", (min(e * w / 2, e * (w / 2 + .02)), min(d, 0), 0), (max(e * w / 2, e * (w / 2 + .02)), max(d, 0), h))
            c = o.p + o.n * d
            for key in [q for q in m.inst if q[0] == lay and q[1] in ("tackboard", "whiteboard", "board", "corkboard", "cork")]: m.inst[key] = [a for a in m.inst[key] if np.hypot(a[0, 3] - c[0], a[1, 3] - c[1]) > w / 2 + 1]
            for key in [q for q in m.inst if not m.inst[q]]: del m.inst[key]
            for zz in (h * .34, h * .67): s += box("glassshelf", (-w / 2 + .05, min(d, 0) * .95, zz), (w / 2 - .05, max(d, 0) * .95, zz + .012))
    if s: m.add(lay, P(s, y))
