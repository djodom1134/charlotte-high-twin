"""Detailed parts for a building, its garden and what stands around it.

A shape is a list of `(material, vertices, normals, uvs, triangles)`. Shapes are
joined with `+`, moved with `place`, and written with `save` for `build.py`.
Lengths are metres, Z is up, and the front of a part faces +Y. UVs are metres
too, so a texture keeps its real size. Foliage cards use UVs from 0 to 1.
"""

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def turn(degrees, axis="z"):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def place(shape, at=(0, 0, 0), heading=0, scale=1, tilt=None):
    """Scale, tilt by a 3x3 matrix, turn about Z in degrees, then move."""
    m = turn(heading) @ (np.eye(3) if tilt is None else tilt)
    return [(k, v * scale @ m.T + at, _unit(n / np.asarray(scale) @ m.T), uv, t) for k, v, n, uv, t in shape]


def save(path, layers):
    """Write `{cover: shape}`, joining all parts that share a cover and a material."""
    out = {}
    for cover, shape in layers.items():
        for mat in dict.fromkeys(part[0] for part in shape):
            parts = [part[1:] for part in shape if part[0] == mat]
            shift = np.cumsum([0] + [len(v) for v, *_ in parts])
            arrays = [np.concatenate([p[i] for p in parts]).astype("f4") for i in range(3)]
            arrays.append(np.concatenate([p[3] + s for p, s in zip(parts, shift)]).astype("i4"))
            for key, value in zip("vnut", arrays):
                out[f"{cover}|{mat}|{key}"] = value
    np.savez_compressed(path, **out)


# --- Basic solids

def box(mat, low, high):
    """An upright box. Texture grain follows its longest side."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    long = int(np.argmax(high - low))
    v, n, uv, t = [], [], [], []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, 1):
            corners = np.tile(low, (4, 1))
            corners[:, axis] = (low, high)[side][axis]
            corners[:, a] = [low[a], high[a], high[a], low[a]] if side else [low[a], low[a], high[a], high[a]]
            corners[:, b] = [low[b], low[b], high[b], high[b]] if side else [low[b], high[b], high[b], low[b]]
            u, w = (a, b) if a == long or (b != long and b == 2) else (b, a)
            t += [[4 * len(v) + k for k in tri] for tri in ((0, 1, 2), (0, 2, 3))]
            v.append(corners)
            n.append(np.tile(np.eye(3)[axis] * (2 * side - 1), (4, 1)))
            # Offset by position so that neighbouring boards do not look identical.
            uv.append(corners[:, [u, w]] + 0.37 * low[axis])
    return [(mat, np.concatenate(v), np.concatenate(n), np.concatenate(uv), np.array(t))]


def bar(mat, a, b, width, height=None):
    """A square-cut board or post between two points. `height` is its upright side."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    height = height or width
    length = np.linalg.norm(b - a)
    x = (b - a) / length
    side = np.cross(UP, x) if abs(x[2]) < 0.999 else np.array([0.0, 1, 0])
    side = _unit(side)
    m = np.stack([x, side, np.cross(x, side)], 1)
    shape = box(mat, (0, -width / 2, -height / 2), (length, width / 2, height / 2))
    shift = 0.61 * float(np.abs(a).sum() % 7)
    return [(k, v @ m.T + a, n @ m.T, uv + shift, t) for k, v, n, uv, t in shape]


def _grid(mat, points, uv, closed=False, normals=None):
    """A smooth surface through a rows x columns array of points."""
    r, c = points.shape[:2]
    i = np.arange(r * c).reshape(r, c)
    a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    t = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, e], -1).reshape(-1, 3)])
    v = points.reshape(-1, 3)
    if normals is None:
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        n = np.zeros_like(v)
        for k in range(3):
            np.add.at(n, t[:, k], face)
        if closed:  # The seam has two copies of each point.
            n = n.reshape(r, c, 3)
            n[:, 0] = n[:, -1] = n[:, 0] + n[:, -1]
            n = n.reshape(-1, 3)
        normals = _unit(n)
    return [(mat, v, normals.reshape(-1, 3), uv.reshape(-1, 2), t)]


def tube(mat, path, radius, sides=8, ring=False):
    """A round pipe along a path. `radius` may vary. Bark runs along v."""
    p = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radius, float), len(p))
    way = _unit(np.gradient(p, axis=0))
    if ring:
        way[0] = way[-1] = _unit(p[1] - p[-2])
    side = np.cross(way[0], UP if abs(way[0][2]) < 0.9 else (1, 0, 0))
    a = np.linspace(0, 2 * np.pi, sides + 1)
    rows = []
    for w, q, s in zip(way, p, r):
        side = _unit(side - w * (side @ w))
        rows.append(q + s * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(w, side)))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.outer(np.full(len(p), max(r.max(), 1e-3)), a)
    return _grid(mat, np.array(rows), np.dstack([u, np.repeat(along[:, None], sides + 1, 1)]), closed=True)


def lathe(mat, profile, sides=24):
    """A turned part from `(radius, height)` points, listed from the bottom up. Repeat a point for a crease."""
    p = np.asarray(profile, float)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    pts = np.stack([np.outer(p[:, 0], np.cos(a)), np.outer(p[:, 0], np.sin(a)), np.repeat(p[:, 1:], sides + 1, 1)], -1)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    uv = np.dstack([np.outer(np.full(len(p), p[:, 0].max()), a), np.repeat(along[:, None], sides + 1, 1)])
    out = []
    # Split at repeated points so that each run is smooth and edges stay sharp.
    cuts = [0] + [i for i in range(1, len(p)) if np.allclose(p[i], p[i - 1])] + [len(p)]
    for i, j in zip(cuts, cuts[1:]):
        if j - i > 1:
            out += _grid(mat, pts[i:j], uv[i:j], closed=True)
    return out


def disc(mat, radius, z=0.0, sides=24):
    return lathe(mat, [(radius, z), (0, z)], sides)


def blob(mat, size, *, power=1.0, rough=0.0, seed=0, detail=18):
    """An ellipsoid of full `size`, centred at the origin. A power below 1 makes it boxy, as for a cushion."""
    a = np.linspace(0, 2 * np.pi, 2 * detail + 1)
    b = np.linspace(-np.pi / 2, np.pi / 2, detail + 1)
    f = lambda x: np.sign(x) * np.abs(x) ** power
    d = np.stack([np.outer(f(np.cos(b)), f(np.cos(a))), np.outer(f(np.cos(b)), f(np.sin(a))), np.repeat(f(np.sin(b))[:, None], len(a), 1)], -1)
    if rough:
        rng = np.random.default_rng(seed)
        lump = np.zeros(d.shape[:2])
        for k in range(1, 5):
            waves = rng.normal(0, 1.6 * k, (3, 3))
            lump += np.sin(d @ waves.T + rng.uniform(0, 6, 3)).sum(-1) / (3 * k)
        d = d * (1 + rough * lump)[..., None]
    v = d * np.asarray(size) / 2
    uv = np.dstack([np.repeat(a[None], len(b), 0), np.repeat(b[:, None], len(a), 1)]) * np.mean(size) / 2
    return _grid(mat, v, uv, closed=True)


def raised(mat, width, height, depth, bevel):
    """A raised rectangular panel on the XZ plane that faces +Y, centred at the origin."""
    w, h = width / 2, height / 2
    outer = np.array([(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)])
    inner = np.array([(-w + bevel, depth, -h + bevel), (w - bevel, depth, -h + bevel), (w - bevel, depth, h - bevel), (-w + bevel, depth, h - bevel)])
    quads = [inner] + [np.array([outer[i], outer[(i + 1) % 4], inner[(i + 1) % 4], inner[i]]) for i in range(4)]
    v = np.concatenate(quads)
    n = np.concatenate([np.tile(_unit(np.cross(q[2] - q[0], q[1] - q[0])), (4, 1)) for q in quads])
    t = np.concatenate([np.array([(0, 2, 1), (0, 3, 2)]) + 4 * i for i in range(5)])
    return [(mat, v, n, v[:, [0, 2]], t)]


# --- Openings. The origin is the bottom middle of the opening on the wall face.

def window(width, height, *, panes=2, sash="slide", blind=0.0, curtain=False, grid=None, trim=0.1, still=0.0, frame="trim", see=False):
    """A trimmed window. With `see` only the frame is built, for a house that has rooms behind it.

    `panes` is a number, or the list of places from 0 to 1 where the sash divides.
    `blind` is the closed part and `grid` holds (rows, columns) of glazing bars.
    """
    w, out = width / 2, []
    splits = np.arange(1, panes) / panes if np.ndim(panes) == 0 else panes
    for x in (-w - trim, w):
        out += box(frame, (x, 0, -trim), (x + trim, 0.035, height + trim))
    out += box(frame, (-w - trim, 0, height), (w + trim, 0.04, height + trim))
    out += box(frame, (-w - trim - still, 0, -trim), (w + trim + still, 0.045 + still, 0))
    if not see:
        out += box("dark", (-w, 0, 0), (w, 0.004, height)) + box("pane", (-w + 0.02, 0.014, 0.02), (w - 0.02, 0.016, height - 0.02))
    if blind:
        out += box("blind", (-w + 0.03, 0.004, height * (1 - blind)), (w - 0.03, 0.01, height - 0.03))
    if curtain:
        for s in (-1, 1):
            x = np.linspace(0, 0.2 * width, 25)
            y = 0.008 + 0.003 * np.sin(x / (0.2 * width) * 9 * np.pi)
            top = np.c_[s * (w - 0.03 - x), y, np.full(25, height - 0.03)]
            foot = np.c_[s * (w - 0.03 - x * 0.7), y, np.full(25, 0.04)]
            pts = np.stack([foot, top] if s < 0 else [top, foot])
            out += _grid("fabric", pts, pts[..., [0, 2]])
    edge = 0.04
    for x in (-w, w - edge):
        out += box("vinyl", (x, 0.004, 0), (x + edge, 0.026, height))
    for z in (0, height - edge):
        out += box("vinyl", (-w, 0.004, z), (w, 0.026, z + edge))
    for k in splits:
        if sash == "hung":
            out += box("vinyl", (-w, 0.004, height * k - 0.022), (w, 0.03, height * k + 0.022))
        else:
            x = -w + width * k
            out += box("vinyl", (x - 0.025, 0.004, 0), (x + 0.025, 0.03, height))
    if grid:
        rows, columns = grid
        for i in range(1, rows):
            out += box("vinyl", (-w, 0.012, height * i / rows - 0.009), (w, 0.022, height * i / rows + 0.009))
        for i in range(1, columns):
            x = -w + width * i / columns
            out += box("vinyl", (x - 0.009, 0.012, 0), (x + 0.009, 0.022, height))
    return out


def panel_door(width, height, mat="door", metal="black", hand=-1):
    """A six-panel door with a deadbolt and a handle set."""
    out = box(mat, (-width / 2, 0, 0), (width / 2, 0.04, height))
    pw = width * 0.31
    for x in (-width * 0.21, width * 0.21):
        for low, high in ((0.09, 0.385), (0.46, 0.745), (0.815, 0.93)):
            c = (x, 0.04, height * (low + high) / 2)
            h = height * (high - low)
            out += place(raised(mat, pw, h, -0.012, 0.018), c)
            for sx in (-1, 1):
                out += place(box(mat, (-0.007, 0, -h / 2), (0.007, 0.007, h / 2)), (x + sx * pw / 2, 0.04, c[2]))
            for sz in (-1, 1):
                out += place(box(mat, (-pw / 2, 0, -0.007), (pw / 2, 0.007, 0.007)), (x, 0.04, c[2] + sz * h / 2))
            out += place(raised(mat, pw - 0.07, h - 0.07, 0.007, 0.02), c)
    x = hand * (width / 2 - 0.07)
    knob = turn(-90, "x")
    out += place(lathe(metal, [(0.035, 0), (0.035, 0.02), (0.022, 0.03), (0, 0.032)]), (x, 0.04, height * 0.53), tilt=knob)
    out += place(lathe(metal, [(0.032, 0), (0.032, 0.015), (0, 0.02)]), (x, 0.04, height * 0.465), tilt=knob)
    return out + tube(metal, [(x, 0.05, height * 0.455), (x, 0.09, height * 0.44), (x, 0.09, height * 0.36), (x, 0.05, height * 0.34)], 0.009)


def garage_door(width, height, *, columns=4, rows=4, lights=0, mat="white"):
    """A sectional door as one shape for each row, from the bottom up, so that it can roll open.

    `lights` is the number of four-pane windows in the top row.
    """
    shapes, h = [], height / rows
    for r in range(rows):
        out = []
        shapes.append(out)
        out += box(mat, (-width / 2, -0.04, r * h + 0.003), (width / 2, 0, (r + 1) * h - 0.003))
        if r == rows - 1 and lights:
            for i in range(lights):
                c = np.array([-width / 2 + width * (i + 0.5) / lights, 0, (r + 0.52) * h])
                pw, ph = min(0.4, width / lights * 0.72), h * 0.5
                out += place(box(mat, (-pw / 2 - 0.03, 0, -ph / 2 - 0.03), (pw / 2 + 0.03, 0.012, ph / 2 + 0.03)), c)
                for sx in (-1, 1):
                    for sz in (-1, 1):
                        q = c + (sx * pw / 4, 0.012, sz * ph / 4)
                        out += place(box("dark", (-pw / 4 + 0.012, 0, -ph / 4 + 0.012), (pw / 4 - 0.012, 0.004, ph / 4 - 0.012)), q)
        else:
            for i in range(columns):
                c = (-width / 2 + width * (i + 0.5) / columns, 0, (r + 0.5) * h)
                pw, ph = width / columns - 0.14, h - 0.17
                out += place(raised(mat, pw + 0.05, ph + 0.05, 0.004, 0.012), c)
                out += place(raised(mat, pw, ph, 0.016, 0.035), c)
    shapes[0] += box("black", (-width / 2, -0.03, 0), (width / 2, 0.004, 0.02))
    shapes[1] += box("metal", (-0.07, 0, h * 1.05), (0.07, 0.03, h * 1.05 + 0.02))
    return shapes


def round_vent(radius):
    """A louvred gable vent."""
    a = np.linspace(0, 2 * np.pi, 33)
    out = tube("trim", np.c_[radius * np.cos(a), np.full(33, 0.02), radius * np.sin(a)], 0.03, ring=True)
    out += place(disc("dark", radius), (0, 0.004, 0), tilt=turn(-90, "x"))
    for z in np.linspace(-radius, radius, 9)[1:-1]:
        w = np.sqrt(radius**2 - z**2)
        out += place(box("trim", (-w, -0.004, -radius * 0.12), (w, 0.004, radius * 0.12)), (0, 0.02, z), tilt=turn(35, "x"))
    return out


def lantern():
    """A black wall lantern, about 45 cm high, hung on a curled arm."""
    out = box("black", (-0.05, 0, -0.06), (0.05, 0.02, 0.12))
    out += tube("black", [(0, 0.02, 0.02), (0, 0.08, 0.13), (0, 0.15, 0.14), (0, 0.16, 0.08)], 0.01)
    body = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            body += bar("black", (sx * 0.05, sy * 0.05, -0.26), (sx * 0.075, sy * 0.075, -0.02), 0.012)
    body += lathe("black", [(0.12, -0.02), (0.06, 0.05), (0.02, 0.08), (0, 0.1)], 4)
    body += lathe("black", [(0, -0.31), (0.03, -0.28), (0.075, -0.26), (0.075, -0.25), (0, -0.25)], 4)
    body += lathe("lamp", [(0.03, -0.24), (0.03, -0.06), (0, -0.05)], 10)
    return out + place(body, (0, 0.16, 0), heading=45)


# --- Fences and garden fittings

def fence(mat, points, *, height=1.2, rails=3, spacing=2.4, post=0.11, rail=(0.04, 0.14), low=0.28, cap=True, sides=1):
    """Posts and level rails along a line of ground points."""
    out = []
    pts = [np.asarray(p, float) for p in points]
    posts = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        n = max(1, round(np.linalg.norm(b - a) / spacing))
        posts += [a + (b - a) * i / n for i in range(1, n + 1)]
    for p in posts:
        x, y, z = *p[:2], p[2] if len(p) > 2 else 0
        out += box(mat, (x - post / 2, y - post / 2, z - 0.05), (x + post / 2, y + post / 2, z + height))
        if cap:
            r = post * 0.62
            out += box(mat, (x - r, y - r, z + height), (x + r, y + r, z + height + 0.03))
    for a, b in zip(posts, posts[1:]):
        a, b = np.r_[a, 0][:3], np.r_[b, 0][:3]
        way = _unit(b - a)
        off = np.cross(UP, way) * (post / 2 + rail[0] / 2) * sides
        for z in np.linspace(low, height - rail[1] / 2 - 0.02, rails):
            out += bar(mat, a + off + (0, 0, z), b + off + (0, 0, z), *rail)
    return out


def gate(mat, width, height=1.2, boards=7):
    """A board gate with a frame and black strap hinges. Its origin is the bottom middle."""
    out, w = [], width / boards
    for i in range(boards):
        x = -width / 2 + i * w
        out += box(mat, (x + 0.003, 0, 0.06), (x + w - 0.003, 0.02, height))
    for z in (0.2, height - 0.25):
        out += box(mat, (-width / 2, -0.04, z), (width / 2, 0, z + 0.09))
        out += box("black", (-width / 2 - 0.02, 0.02, z + 0.03), (-width / 2 + 0.3, 0.026, z + 0.065))
    return out + box("black", (width / 2 - 0.1, 0.02, height * 0.62), (width / 2 + 0.03, 0.035, height * 0.62 + 0.05))


def path_light():
    out = lathe("black", [(0.012, 0), (0.012, 0.33), (0.055, 0.34), (0.055, 0.35), (0, 0.35)], 10)
    out += lathe("lamp", [(0.04, 0.35), (0.045, 0.44), (0, 0.44)], 10)
    return out + lathe("black", [(0.09, 0.43), (0.09, 0.44), (0.02, 0.5), (0, 0.51)], 10)


def hose(mat, center, *, loops=6, radius=0.45, seed=0):
    """A loosely thrown hose lying on the ground."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi * loops, 40 * loops)
    wander = sum(rng.normal(0, 0.22, 2) * np.sin(a[:, None] * f + rng.uniform(0, 6, 2)) for f in (0.31, 0.53, 1.4))
    r = radius * (1 + 0.35 * np.sin(a * 0.37 + rng.uniform(0, 6)))
    p = np.c_[np.asarray(center[:2]) + np.c_[r * np.cos(a), r * np.sin(a)] + wander * radius, np.zeros(len(a))]
    p[:, 2] = center[2] + 0.012 + 0.012 * (1 + np.sin(a * 1.7))
    return tube(mat, p, 0.0095, 6)


def pot(mat, radius, height, *, taper=0.7, rim=0.03):
    """A round planter with soil in it."""
    lip = [(radius * taper, 0), (radius * 0.98, height * 0.72), (radius, height - 0.05), (radius, height - 0.05)]
    lip += [(radius + rim, height - 0.05), (radius + rim, height), (radius + rim, height), (radius - 0.02, height)]
    return lathe(mat, [(0, 0), (radius * taper, 0), *lip, (radius - 0.02, height), (radius - 0.03, height - 0.05)]) + disc("mulch", radius - 0.02, height - 0.045)


def hanging_basket(leaf, *, drop=0.75, radius=0.19, spread=0.42, seed=0, mat="black", count=70, size=0.26):
    """A basket whose hook is at the origin."""
    out = place(pot(mat, radius, 0.2, taper=0.65), (0, 0, -drop))
    for a in np.radians((0, 120, 240)):
        out += tube("metal", [(radius * np.cos(a), radius * np.sin(a), 0.2 - drop), (0, 0, -0.06)], 0.0025, 4)
    out += tube("metal", [(0, 0, 0), (0, 0, -0.07)], 0.005, 5)
    return out + place(shrub(leaf, (spread * 2, spread * 2, spread * 1.3), count=count, card=size, seed=seed, core=False), (0, 0, 0.05 - drop))


def flower_box(leaf, length=0.75, seed=0):
    out = box("terracotta", (-length / 2, 0, 0), (length / 2, 0.19, 0.17))
    out += box("mulch", (-length / 2 + 0.02, 0.02, 0.17), (length / 2 - 0.02, 0.17, 0.172))
    return out + place(shrub(leaf, (length, 0.3, 0.26), count=40, card=0.17, seed=seed, core=False), (0, 0.095, 0.13))


# --- Furniture

def lounge_chair():
    """A low teak armchair with thick pale cushions."""
    out = []
    for x in (-0.36, 0.36):
        out += bar("teak", (x, 0.36, 0), (x, 0.3, 0.6), 0.045) + bar("teak", (x, -0.4, 0), (x, -0.34, 0.6), 0.045)
        out += bar("teak", (x, -0.46, 0.6), (x, 0.4, 0.63), 0.07, 0.03)
        out += bar("teak", (x, -0.36, 0.27), (x, 0.34, 0.32), 0.03, 0.06)
    out += bar("teak", (-0.36, 0.33, 0.31), (0.36, 0.33, 0.31), 0.03, 0.07)
    out += bar("teak", (-0.36, -0.36, 0.27), (0.36, -0.36, 0.27), 0.03, 0.06)
    out += place(box("rope", (-0.33, -0.03, 0), (0.33, 0.0, 0.52)), (0, -0.37, 0.32), tilt=turn(18, "x"))
    out += place(blob("fabric", (0.66, 0.7, 0.17), power=0.35), (0, 0.0, 0.4), tilt=turn(4, "x"))
    return out + place(blob("fabric", (0.64, 0.19, 0.48), power=0.45), (0, -0.33, 0.68), tilt=turn(20, "x"))


def side_table(width=0.6, depth=0.62, height=0.46):
    """A lattice-sided table with a grey top."""
    w, d = width / 2, depth / 2
    out = box("porch", (-w, -d, height - 0.05), (w, d, height))
    for x in (-w + 0.03, w - 0.03):
        for y in (-d + 0.03, d - 0.03):
            out += box("greywood", (x - 0.02, y - 0.02, 0), (x + 0.02, y + 0.02, height - 0.05))
        for y in np.linspace(-d + 0.07, d - 0.07, 9):
            out += box("rope", (x - 0.004, y - 0.006, 0.08), (x + 0.004, y + 0.006, height - 0.05))
        for z in np.linspace(0.08, height - 0.07, 6):
            out += box("rope", (x - 0.004, -d + 0.04, z - 0.006), (x + 0.004, d - 0.04, z + 0.006))
    return out


def porch_swing(length=1.45, drop=1.95):
    """A slatted swing with striped cushions. The origin is on the deck below it."""
    out, w, seat = [], length / 2, 0.44
    for y in np.linspace(-0.2, 0.26, 6):
        out += box("teak", (-w, y - 0.03, seat), (w, y + 0.03, seat + 0.02))
    for x in (-w + 0.05, 0, w - 0.05):
        out += box("teak", (x - 0.02, -0.24, seat - 0.05), (x + 0.02, 0.29, seat))
        out += bar("teak", (x, -0.23, seat - 0.02), (x, -0.36, seat + 0.55), 0.04)
    for k in np.linspace(0.1, 0.55, 5):
        out += bar("teak", (-w, -0.225 - 0.235 * k, seat + k), (w, -0.225 - 0.235 * k, seat + k), 0.018, 0.065)
    for x in (-w + 0.04, w - 0.04):
        out += bar("teak", (x, -0.3, seat + 0.27), (x, 0.28, seat + 0.27), 0.05, 0.025)
        out += bar("teak", (x, 0.24, seat - 0.03), (x, 0.24, seat + 0.27), 0.04)
        out += tube("metal", [(x, 0.24, seat + 0.27), (x, 0, 1.15), (x, 0, drop)], 0.006, 5)
        out += tube("metal", [(x, -0.33, seat + 0.45), (x, 0, 1.15)], 0.006, 5)
    for x in (-w / 2 + 0.02, w / 2 - 0.02):
        out += place(blob("stripe", (0.56, 0.17, 0.46), power=0.5), (x, -0.13, seat + 0.27), tilt=turn(16, "x"))
    return out


def picnic_table(length=2.4, mat="greywood", width=0.76, reach=0.72, benches=(1, 1)):
    """A plank table with two benches. Its long side runs along X."""
    out, w = [], length / 2
    for y in np.linspace(-width / 2, width / 2, 6)[:-1]:
        out += box(mat, (-w, y + 0.004, 0.7), (w, y + width / 5 - 0.004, 0.74))
    for side, on in zip((-1, 1), benches):
        for k in (0, 1) if on else ():
            y = side * reach + (k - 1) * 0.14
            out += box(mat, (-w, y + 0.003, 0.41), (w, y + 0.137, 0.45))
    for x in (-w * 0.72, w * 0.72):
        for s in (-1, 1):
            out += bar(mat, (x, s * 0.6, 0), (x, s * 0.22, 0.7), 0.04, 0.09)
        out += bar(mat, (x + 0.04, -reach - 0.12, 0.37), (x + 0.04, reach + 0.12, 0.37), 0.04, 0.09)
        out += bar(mat, (x, -width / 2 + 0.03, 0.66), (x, width / 2 - 0.03, 0.66), 0.04, 0.08)
    return out


def glass_table(width=1.0, depth=1.5):
    w, d = width / 2, depth / 2
    out = box("frosted", (-w + 0.03, -d + 0.03, 0.71), (w - 0.03, d - 0.03, 0.72))
    for x in (-w, w):
        out += bar("black", (x, -d, 0.71), (x, d, 0.71), 0.04, 0.03) + bar("black", (-w, x * depth / width, 0.71), (w, x * depth / width, 0.71), 0.04, 0.03)
        for y in (-d, d):
            out += tube("black", [(x, y, 0.7), (x * 0.94, y * 0.96, 0)], 0.018)
    return out


def patio_chair():
    """A black steel chair with a mesh seat and back."""
    out = box("mesh", (-0.25, -0.24, 0.42), (0.25, 0.24, 0.432))
    out += place(box("mesh", (-0.25, -0.006, 0), (0.25, 0.006, 0.5)), (0, -0.24, 0.45), tilt=turn(12, "x"))
    for x in (-0.27, 0.27):
        out += tube("black", [(x, 0.27, 0), (x, 0.25, 0.42), (x, 0.25, 0.63), (x, 0.18, 0.66), (x, -0.26, 0.64)], 0.012)
        out += tube("black", [(x, -0.3, 0), (x, -0.24, 0.43), (x, -0.36, 0.97)], 0.012)
    return out + tube("black", [(-0.27, -0.36, 0.97), (0.27, -0.36, 0.97)], 0.012)


def grill():
    """A gas grill on a wheeled cart."""
    out = box("black", (-0.38, -0.25, 0.12), (0.38, 0.25, 0.8))
    for x in (-0.38, 0.01):
        out += box("dark", (x + 0.02, 0.25, 0.16), (x + 0.35, 0.262, 0.74))
        out += box("metal", (x + 0.12, 0.262, 0.68), (x + 0.26, 0.285, 0.695))
    out += box("steel", (-0.68, -0.22, 0.82), (0.68, 0.22, 0.86)) + box("steel", (-0.38, 0.25, 0.8), (0.38, 0.29, 0.92))
    for x in np.linspace(-0.27, 0.27, 4):
        out += place(lathe("black", [(0.025, 0), (0.022, 0.03), (0, 0.032)], 12), (x, 0.29, 0.86), tilt=turn(-90, "x"))
    out += place(blob("black", (0.8, 0.58, 0.52), power=0.55), (0, 0, 0.98))
    out += bar("steel", (-0.28, 0.33, 1.02), (0.28, 0.33, 1.02), 0.022)
    for x in (-0.33, 0.33):
        out += place(lathe("rubber", [(0, -0.02), (0.07, -0.02), (0.07, -0.02), (0.07, 0.02), (0.07, 0.02), (0, 0.02)], 16), (x, 0.2, 0.07), tilt=turn(90, "y"))
    return out


def bin_with_lid(body="black", lid="black", width=0.55, depth=0.6, height=0.95, wheels=True):
    """A wheeled refuse or compost bin."""
    out, w, d = [], width / 2, depth / 2
    ring = lambda s, z: np.array([(-w * s, -d * s, z), (w * s, -d * s, z), (w * s, d * s, z), (-w * s, d * s, z), (-w * s, -d * s, z)])
    pts = np.stack([ring(0.8, 0.02), ring(0.98, height - 0.06)])
    for i in range(4):
        q = pts[:, i : i + 2]
        out += _grid(body, q, q[..., [0, 2]] + q[..., [1, 1]])
    out += box(body, (-w - 0.02, -d - 0.02, height - 0.08), (w + 0.02, d + 0.02, height - 0.04))
    out += place(blob(lid, (width + 0.08, depth + 0.1, 0.14), power=0.3), (0, 0.01, height - 0.02))
    if wheels:
        for x in (-w + 0.03, w - 0.03):
            out += place(lathe("rubber", [(0, -0.03), (0.11, -0.03), (0.11, -0.03), (0.11, 0.03), (0.11, 0.03), (0, 0.03)], 18), (x, -d * 0.85, 0.11), tilt=turn(90, "y"))
        out += tube(body, [(-w, -d - 0.02, height - 0.06), (-w, -d - 0.09, height), (w, -d - 0.09, height), (w, -d - 0.02, height - 0.06)], 0.014)
    return out


def air_conditioner(size=0.8, height=0.78):
    """A square condenser with a louvred body and a fan under a wire guard."""
    s, out = size / 2, []
    out += box("dark", (-s + 0.04, -s + 0.04, 0.06), (s - 0.04, s - 0.04, height - 0.05))
    out += box("acgrey", (-s, -s, 0), (s, s, 0.07))
    for x in (-s, s - 0.05):
        for y in (-s, s - 0.05):
            out += box("acgrey", (x, y, 0), (x + 0.05, y + 0.05, height))
    for z in np.linspace(0.12, height - 0.12, 15):
        for a in range(4):
            out += place(box("acdark", (-s + 0.05, 0, -0.012), (s - 0.05, 0.008, 0.012)), turn(90 * a) @ (0, s - 0.02, z), 90 * a)
    top = np.linspace(0, 2 * np.pi, 41)
    edge = np.c_[np.cos(top), np.sin(top)]
    square = edge / np.abs(edge).max(1, keepdims=True) * s
    r = s * 0.8
    pts = np.stack([np.c_[square, np.full(41, height)], np.c_[edge * r, np.full(41, height + 0.012)]])
    out += _grid("acgrey", pts, pts[..., :2])
    for x, y, w, d in ((0, s, size, 0.012), (0, -s, size, 0.012), (s, 0, 0.012, size), (-s, 0, 0.012, size)):
        out += box("acgrey", (x - w / 2, y - d / 2, height - 0.06), (x + w / 2, y + d / 2, height))
    out += disc("dark", r, height - 0.05)
    for a in np.linspace(0, 360, 60, endpoint=False):
        way = turn(a) @ (1, 0, 0)
        out += bar("steel", way * 0.07 + (0, 0, height + 0.02), way * r + (0, 0, height + 0.008), 0.005)
    out += place(lathe("acgrey", [(0.09, 0), (0.08, 0.02), (0, 0.025)]), (0, 0, height + 0.01))
    for a in (0, 120, 240):
        out += place(box("acdark", (0.05, -0.08, 0), (r - 0.04, 0.08, 0.006)), (0, 0, height - 0.04), a, tilt=turn(16, "x"))
    return out


def heat_pump(width=0.8, height=0.6, depth=0.3):
    """A wall-hung mini split condenser."""
    out = box("white", (-width / 2, 0, 0), (width / 2, depth, height))
    c, r = np.array([-0.1, depth + 0.004, height / 2]), height * 0.42
    out += place(disc("dark", r), c, tilt=turn(-90, "x"))
    for k in np.linspace(0.12, 1, 8):
        a = np.linspace(0, 2 * np.pi, 33)
        out += tube("white", c + np.c_[np.cos(a), np.full(33, 0.008), np.sin(a)] * (r * k, 1, r * k), 0.004, 4, ring=True)
    for x in (-width / 3, width / 3):
        out += box("metal", (x - 0.02, 0, -0.05), (x + 0.02, depth, 0))
    return out


# --- Garage contents

def _wheel(radius, tyre=0.02, spokes=16, rim="metal"):
    """A wheel in the XZ plane with its axle at the origin."""
    a = np.linspace(0, 2 * np.pi, 41)
    ring = np.c_[np.cos(a), np.zeros(41), np.sin(a)]
    out = tube("rubber", ring * radius, tyre, 8, ring=True) + tube(rim, ring * (radius - tyre * 1.3), tyre * 0.45, 6, ring=True)
    for i, b in enumerate(np.linspace(0, 2 * np.pi, spokes, endpoint=False)):
        out += bar(rim, (0, 0.02 * (-1) ** i, 0), (np.cos(b) * (radius - tyre), 0, np.sin(b) * (radius - tyre)), 0.003 if tyre < 0.04 else 0.02)
    return out + place(lathe(rim, [(0, -0.03), (0.02, -0.03), (0.02, 0.03), (0, 0.03)], 10), tilt=turn(90, "x"))


def bicycle(frame="black", radius=0.34, tyre=0.024):
    """A bicycle that points along +X, standing on the ground."""
    back, front = np.array([-0.52, 0, radius]), np.array([0.55, 0, radius])
    crank, seat, head = np.array([-0.08, 0, 0.3]), np.array([-0.24, 0, 0.78]), np.array([0.36, 0, 0.82])
    neck = head + (0.05, 0, -0.14)
    out = place(_wheel(radius, tyre), back) + place(_wheel(radius, tyre), front)
    for a, b, r in ((crank, seat, 0.016), (seat, head, 0.016), (crank, neck, 0.02), (head, neck, 0.02), (seat, seat + (-0.04, 0, 0.12), 0.013)):
        out += tube(frame, [a, b], r)
    for y in (-0.05, 0.05):
        side = np.array([0, y, 0])
        out += tube(frame, [back + side, crank + side * 0.6], 0.009) + tube(frame, [back + side, seat], 0.008)
        out += tube(frame, [front + side, neck + side * 0.8], 0.014)
    top = head + (-0.02, 0, 0.1)
    out += tube("metal", [head, top], 0.014) + tube("black", [top + (-0.02, -0.33, 0.02), top, top + (-0.02, 0.33, 0.02)], 0.012)
    out += place(blob("black", (0.26, 0.14, 0.06), power=0.8), seat + (-0.05, 0, 0.14))
    out += place(lathe("metal", [(0, -0.01), (0.09, -0.01), (0.09, 0.01), (0, 0.01)], 20), crank + (0, 0.05, 0), tilt=turn(90, "x"))
    for s in (-1, 1):
        out += bar("metal", crank + (0, s * 0.07, 0), crank + (s * 0.11, s * 0.09, -s * 0.12), 0.014)
        out += place(box("black", (-0.04, -0.045, -0.01), (0.04, 0.045, 0.01)), crank + (s * 0.11, s * 0.14, -s * 0.12))
    return out


def motorcycle(paint="mototank"):
    """A naked sport-touring motorcycle that points along +X."""
    out = place(_wheel(0.31, 0.06, 5, "steel"), (-0.7, 0, 0.32)) + place(_wheel(0.31, 0.055, 5, "steel"), (0.74, 0, 0.32))
    out += place(blob("acdark", (0.5, 0.36, 0.42), power=0.5), (0.02, 0, 0.45))
    out += place(blob(paint, (0.58, 0.34, 0.3), power=0.75), (0.16, 0, 0.86), tilt=turn(8, "y"))
    out += place(blob("black", (0.72, 0.28, 0.14), power=0.6), (-0.4, 0, 0.84), tilt=turn(-4, "y"))
    out += place(blob(paint, (0.42, 0.22, 0.13), power=0.7), (-0.78, 0, 0.91), tilt=turn(12, "y"))
    out += place(blob(paint, (0.36, 0.36, 0.42), power=0.8), (0.58, 0, 0.92), tilt=turn(-24, "y"))
    out += place(blob("lamp", (0.08, 0.24, 0.14), power=0.7), (0.745, 0, 0.9))
    out += place(box("pane", (-0.005, -0.13, 0), (0.005, 0.13, 0.26)), (0.62, 0, 1.08), tilt=turn(-38, "y"))
    for y in (-0.1, 0.1):
        out += tube("steel", [(0.74, y, 0.32), (0.5, y, 1.02)], 0.022) + tube("black", [(-0.7, y, 0.32), (-0.18, y * 1.2, 0.45)], 0.026)
        out += tube("black", [(0.5, y, 1.04), (0.42, y * 3.4, 1.08)], 0.014)
        out += tube("black", [(0.5, y * 1.6, 1.1), (0.52, y * 3, 1.22)], 0.007) + place(blob("black", (0.03, 0.14, 0.09)), (0.52, y * 3.4, 1.25))
    out += tube("steel", [(0.25, -0.12, 0.3), (0, -0.17, 0.22), (-0.35, -0.18, 0.3), (-0.8, -0.2, 0.52)], [0.022, 0.024, 0.045, 0.05])
    return out + bar("black", (-0.05, 0.12, 0.3), (-0.12, 0.3, 0), 0.02)


def pop_up_camper(length=4.6, width=1.2, height=1.2):
    """A folded tent trailer, long side along X, with the hitch at +X."""
    w, l, out = width / 2, length / 2, []
    out += box("cream_paint", (-l, -w, 0.38), (l, w, 0.86)) + box("black", (-l + 0.1, -w + 0.12, 0.28), (l - 0.1, w - 0.12, 0.38))
    out += box("black", (-l - 0.01, -w - 0.01, 0.86), (l + 0.01, w + 0.01, 0.885))
    out += place(blob("cream_paint", (length + 0.06, width + 0.05, 0.62), power=0.18), (0, 0, height - 0.32))
    for s in (-1, 1):
        y = s * (w + 0.003)
        out += box("acdark", (-l, y - 0.003, 0.5), (l, y + 0.003, 0.525))
        for x in (-0.75, 0.15):
            out += box("acdark", (x, y - 0.002, 0.4), (x + 0.012, y + 0.002, 0.85))
        for x in (-1.3, -0.5, 0.45):
            out += box("metal", (x, y - 0.008, 0.7), (x + 0.16, y + 0.008, 0.735))
        out += place(_wheel(0.24, 0.07, 6, "white"), (-0.95, s * (w - 0.08), 0.31))
    for y in (-0.35, 0.35):
        out += bar("black", (l, y, 0.36), (l + 0.8, 0, 0.36), 0.06)
    return out + tube("black", [(l + 0.62, 0, 0.02), (l + 0.62, 0, 0.6)], 0.03)


def fridge(width=0.92, depth=0.74, height=1.75):
    """A side-by-side fridge with a dispenser and magnets."""
    w, out = width / 2, box("white", (-width / 2, -depth, 0.03), (width / 2, -0.07, height))
    split = width * 0.08
    for a, b in ((-w, split - 0.004), (split + 0.004, w)):
        out += box("white", (a, -0.06, 0.1), (b, 0, height))
    for x in (split - 0.05, split + 0.05):
        out += tube("white", [(x, 0, 0.5), (x, 0.05, 0.56), (x, 0.05, 1.42), (x, 0, 1.48)], 0.014)
    out += place(disc("acgrey", 0.15), (w * 0.62, 0.003, 1.35), tilt=turn(-90, "x"))
    rng = np.random.default_rng(4)
    for i in range(16):
        x, z, s = rng.uniform(-w + 0.06, split - 0.12), rng.uniform(0.95, 1.65), rng.uniform(0.02, 0.05)
        out += box(("red", "blue", "acdark", "marigold_paint", "green")[i % 5], (x, 0, z), (x + s, 0.004, z + s * 0.8))
    return out


def rack(width=1.35, depth=0.5, height=1.85, shelves=(0.12, 0.55, 0.98, 1.4, 1.83)):
    """An open steel rack. The origin is the bottom middle of its front."""
    out, w = [], width / 2
    for x in (-w, w - 0.035):
        for y in (-depth, -0.035):
            out += box("black", (x, y, 0), (x + 0.035, y + 0.035, height))
    for z in shelves:
        for y in (-depth, -0.02):
            out += box("black", (-w, y, z - 0.035), (w, y + 0.02, z + 0.005))
        out += box("mesh", (-w, -depth, z - 0.006), (w, 0, z))
    return out


def clutter(low, high, *, count=14, seed=0, mats=("cardboard", "acgrey", "blue", "black", "white", "red", "green"), size=(0.1, 0.28)):
    """Boxes, tins and bags standing on a rectangle, for shelves and benches."""
    rng, out = np.random.default_rng(seed), []
    for i in range(count):
        s = rng.uniform(*size, 3) * (1, 1, rng.uniform(0.6, 1.2))
        p = np.array([rng.uniform(low[0], high[0]), rng.uniform(low[1], high[1]), low[2]])
        mat = mats[rng.integers(len(mats))]
        kind = rng.uniform()
        if kind < 0.5:
            item = box(mat, -s / 2 * (1, 1, 0), s / 2 * (1, 1, 2))
        elif kind < 0.8:
            item = lathe(mat, [(0, 0), (s[0] / 3, 0), (s[0] / 3, 0), (s[0] / 3, s[2]), (s[0] / 3, s[2]), (s[0] / 4, s[2] + 0.01), (0, s[2] + 0.01)], 14)
        else:
            item = place(blob(mat, s, power=0.8, rough=0.12, seed=i, detail=8), (0, 0, s[2] * 0.45))
        out += place(item, p, rng.uniform(-25, 25))
    return out


def long_tools(length, *, count=9, seed=0):
    """Rakes, shovels and brooms leaning on a wall. They stand along X with the wall at -Y."""
    rng, out = np.random.default_rng(seed), []
    for x in np.linspace(0, length, count):
        h, lean = rng.uniform(1.3, 1.7), rng.uniform(-0.12, 0.12)
        a, b = np.array([x, 0.16, 0.25]), np.array([x + lean, 0.02, h])
        out += tube(("teak", "stud", "greywood")[rng.integers(3)], [a, b], 0.014, 6)
        k = rng.integers(3)
        if k == 0:
            out += place(blob("steel", (0.2, 0.03, 0.3), power=0.7), (x, 0.17, 0.15))
        elif k == 1:
            out += box("acdark", (x - 0.2, 0.13, 0.2), (x + 0.2, 0.17, 0.23))
            for d in np.linspace(-0.19, 0.19, 12):
                out += bar("acdark", (x + d, 0.16, 0.2), (x + d, 0.2, 0.06), 0.006)
        else:
            out += box("teak", (x - 0.16, 0.12, 0.2), (x + 0.16, 0.18, 0.25)) + box("cream", (x - 0.15, 0.125, 0.04), (x + 0.15, 0.175, 0.2))
    return out


# --- Plants

def cards(mat, base, up, face, width, height, normals=None, middle=False):
    """Upright foliage quads. `up` is the growing direction and `face` roughly where each looks."""
    base, up, face = (np.atleast_2d(np.asarray(x, float)) for x in (base, up, face))
    up = _unit(up)
    side = _unit(np.cross(up, face))
    w, h = (np.broadcast_to(np.asarray(x, float), len(base))[:, None] for x in (width, height))
    if middle:
        base = base - up * h / 2
    v = np.stack([base - side * w / 2, base + side * w / 2, base + side * w / 2 + up * h, base - side * w / 2 + up * h], 1)
    n = _unit(np.cross(side, up)) if normals is None else _unit(normals)
    uv = np.tile([(0, 0), (1, 0), (1, 1), (0, 1)], (len(base), 1, 1))
    t = (np.array([(0, 1, 2), (0, 2, 3)]) + 4 * np.arange(len(base))[:, None, None]).reshape(-1, 3)
    return [(mat, v.reshape(-1, 3), np.repeat(n, 4, 0), uv.reshape(-1, 2).astype(float), t)]


def _curve(a, b, lift, n=6):
    """A branch from a to b that leaves flat and then bends upward by `lift`."""
    t = np.linspace(0, 1, n)[:, None]
    return a + (b - a) * t + UP * lift * (t**2 - t)


def tree(bark, leaf, *, height, crown, base, trunk, count=1500, size=0.5, limbs=11, stems=1, lean=(0, 0), seed=0, gap=0.0):
    """A broadleaf tree. `crown` is its radius and `base` the height where the crown starts."""
    rng, out = np.random.default_rng(seed), []
    middle = np.array([lean[0], lean[1], (base + height) / 2])
    radii = np.array([crown, crown, (height - base) / 2])
    spots, ways = [], []
    for s in range(stems):
        foot = np.r_[rng.normal(0, 0.12, 2) if stems > 1 else (0, 0), 0]
        top = middle + np.r_[rng.normal(0, 0.35 if stems > 1 else 0.08, 2) * crown, radii[2] * 0.75]
        t = np.linspace(0, 1, 9)[:, None]
        stem = foot + (top - foot) * t + np.c_[rng.normal(0, 0.025 * height, (9, 2)) * np.sin(np.pi * t), np.zeros(9)]
        r = trunk / np.sqrt(stems)
        out += tube(bark, stem, r * (1 - 0.88 * t[:, 0]) * np.where(t[:, 0] == 0, 1.3, 1), 12)
        for i in range(max(4, limbs // stems)):
            k = rng.uniform(0.05, 0.95) if i else 1
            z0 = base * 0.85 + (stem[-1, 2] - base * 0.85) * k * 0.85
            a = np.array([np.interp(z0, stem[:, 2], stem[:, c]) for c in range(3)])
            turn_ = i * 2.4 + rng.normal(0, 0.3)
            d = _unit(np.array([np.cos(turn_), np.sin(turn_), 1.7 * k - 0.6 + rng.normal(0, 0.15)]))
            b = middle + d * radii * rng.uniform(0.62, 0.78)
            limb = _curve(a, b, 0.25 * crown)
            r0 = r * (0.42 - 0.22 * k)
            out += tube(bark, limb, np.linspace(r0, r0 * 0.3, 6), 7)
            for _ in range(6):
                j = rng.uniform(0.3, 1)
                p = np.array([np.interp(j, np.linspace(0, 1, 6), limb[:, c]) for c in range(3)])
                q = middle + _unit(p - middle + rng.normal(0, 0.55, 3) * radii) * radii * rng.uniform(0.75, 1.0)
                twig = _curve(p, q, 0.1 * crown)
                out += tube(bark, twig, np.linspace(r0 * 0.33, 0.004, 6), 5)
                spots.append(twig[2:])
                ways.append(np.gradient(twig, axis=0)[2:])
    spots, ways = np.concatenate(spots), _unit(np.concatenate(ways))
    pick = rng.integers(len(spots), size=count)
    at = spots[pick] + rng.normal(0, 0.17 * crown * (1 - gap), (count, 3))
    outward = _unit((at - middle) / radii)
    way = _unit(ways[pick] + rng.normal(0, 0.5, (count, 3)) + (0, 0, 0.1))
    s = size * rng.uniform(0.7, 1.25, count)
    return out + cards(leaf, at, way, outward + rng.normal(0, 0.6, (count, 3)) + (0, 0, 0.5), s, s, outward + (0, 0, 0.35), middle=True)


def conifer(bark, leaf, *, height, radius, base=0.3, trunk=0.12, tiers=18, around=9, size=0.6, rise=0.0, power=0.9, ragged=0.15, lean=(0, 0), seed=0):
    """Whorls of flat sprays on a central trunk. A large `rise` makes a column-shaped evergreen."""
    rng = np.random.default_rng(seed)
    top = np.array([lean[0], lean[1], height])
    t = np.linspace(0, 1, 8)[:, None]
    stem = top * t + np.c_[rng.normal(0, 0.01 * height, (8, 2)) * np.sin(np.pi * t), np.zeros(8)]
    out = tube(bark, stem, trunk * (1 - 0.93 * t[:, 0]) * np.where(t[:, 0] == 0, 1.25, 1), 10)
    at, way, face, big, light = [], [], [], [], []
    for k, z in enumerate(np.linspace(base, height * 0.97, tiers)):
        f = (z - base) / (height - base)
        a0 = np.array([np.interp(z, stem[:, 2], stem[:, c]) for c in range(3)])
        n = max(4, round(around * (1 - 0.55 * f)))
        for a in 2 * np.pi * (np.arange(n) + 0.5 * (k % 2)) / n + rng.normal(0, 0.12, n):
            reach = radius * max(0.06, (1 - f) ** power) * rng.uniform(1 - 2 * ragged, 1 + ragged)
            d = _unit(np.array([np.cos(a), np.sin(a), rise + 0.5 * f - 0.15]))
            tip = a0 + d * reach
            if reach > 0.35:
                out += tube(bark, _curve(a0, tip, 0.18 * reach, 5), np.linspace(trunk * 0.22 * (1 - 0.7 * f), 0.004, 5), 5)
            for j in np.arange(0.25, 1.01, max(0.13, size * 0.42 / reach)):
                for s in (-1, 0, 1) if j < 0.95 else (0,):
                    p = a0 + d * reach * j + UP * 0.18 * reach * (j**2 - j)
                    w = _unit(d + s * 0.85 * np.cross(UP, d) + rng.normal(0, 0.12, 3) + (0, 0, 0.12))
                    at.append(p - w * size * 0.25)
                    way.append(w)
                    face.append(UP * (1 if rise < 0.8 else 0.2) + rng.normal(0, 0.35, 3) + (d if rise >= 0.8 else 0))
                    big.append(size * rng.uniform(0.75, 1.15) * (1 - 0.35 * f))
                    light.append(np.array([d[0], d[1], 0.65]))
    big = np.array(big)
    return out + cards(leaf, at, way, face, big, big, light)


def shrub(leaf, size, *, count=160, card=0.28, seed=0, power=0.8, core=True, dark="undergrowth"):
    """A rounded or clipped bush of full `size`, standing on the ground."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 2 * np.pi, count), np.arcsin(rng.uniform(-0.15, 1, count))
    f = lambda x: np.sign(x) * np.abs(x) ** power
    d = np.c_[f(np.cos(b)) * f(np.cos(a)), f(np.cos(b)) * f(np.sin(a)), f(np.sin(b))]
    half = np.asarray(size, float) * (0.5, 0.5, 1)
    at = d * np.maximum(half - card * 0.3, half * 0.4) * rng.uniform(0.82, 1.0, (count, 1))
    at[:, 2] = np.maximum(at[:, 2], card * 0.3)
    n = _unit(d / half + (0, 0, 0.25))
    way = _unit(UP * 0.8 + n * 0.6 + rng.normal(0, 0.45, (count, 3)))
    s = card * rng.uniform(0.75, 1.25, count)
    out = cards(leaf, at, way, n + rng.normal(0, 0.45, (count, 3)), s, s, n, middle=True)
    if core:
        out += blob(dark, (size[0] * 0.7, size[1] * 0.7, size[2] * 1.4), power=power, detail=10)
    return out


def tuft(leaf, radius, height, *, count=9, seed=0, lean=0.35):
    """Grass or strap leaves that fan out from one crown."""
    rng = np.random.default_rng(seed)
    a = np.pi * (np.arange(count) + rng.uniform(0, 0.5, count)) * 2.4
    d = np.c_[np.cos(a), np.sin(a), np.zeros(count)]
    face = np.c_[-np.sin(a), np.cos(a), np.zeros(count)] * 0.9 + d * 0.5
    r = rng.uniform(0, 0.25, (count, 1)) * radius
    return cards(leaf, d * r, UP + d * lean * rng.uniform(0.3, 1.3, (count, 1)), face, 2 * radius, height * rng.uniform(0.8, 1.1, count), UP + d * 0.5)


def boulder(mat, size, seed=0):
    """A rock sunk a little into the ground."""
    return place(blob(mat, size, power=0.75, rough=0.24, seed=seed, detail=16), (0, 0, size[2] * 0.32))
