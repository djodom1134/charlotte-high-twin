"""Buildings from plans: planar faces, roofs from fitted planes, walls with openings, GLB output.

Lengths are metres, z is up. A `Model` holds triangles by (layer, material) and
instances of shared meshes by (layer, name). Layers are "<building>|<part>",
where part is x (outside), r (roof), 1..n (level), c (cut caps).
"""
import base64, json, struct
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, box as sbox
from shapely.ops import unary_union

UP = np.array([0, 0, 1.0])
E = lambda *a: np.array(a, float)


def tess(poly, res=None):
    """Triangles (v2, t) of a polygon, cut on a world-aligned grid of `res` metres."""
    poly = shapely.make_valid(poly) if not poly.is_valid else poly
    if poly.is_empty: return np.zeros((0, 2)), np.zeros((0, 3), int)
    out = []
    if res:
        x0, y0, x1, y1 = poly.bounds
        rx = np.array_split([], 1)
        gx = np.unique(np.r_[x0, np.arange(np.ceil(x0 / res), np.floor(x1 / res) + 1) * res, x1])
        gy = np.unique(np.r_[y0, np.arange(np.ceil(y0 / res), np.floor(y1 / res) + 1) * res, y1])
        gx, gy = gx[np.r_[True, np.diff(gx) > 1e-4]], gy[np.r_[True, np.diff(gy) > 1e-4]]
        a, b = np.meshgrid(np.arange(len(gx) - 1), np.arange(len(gy) - 1))
        a, b = a.ravel(), b.ravel()
        cells = shapely.box(gx[a], gy[b], gx[a + 1], gy[b + 1])
        shapely.prepare(poly)
        full = shapely.covers(poly, cells)
        i = np.flatnonzero(full)
        if len(i):
            q = np.stack([np.c_[gx[a[i]], gy[b[i]]], np.c_[gx[a[i] + 1], gy[b[i]]], np.c_[gx[a[i] + 1], gy[b[i] + 1]], np.c_[gx[a[i]], gy[b[i] + 1]]], 1)
            out += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        part = cells[~full & shapely.intersects(poly, cells)]
        geo = shapely.intersection(poly, part) if len(part) else np.array([])
    else:
        geo = np.array([poly])
    if len(geo):
        geo = shapely.get_parts(geo)
        geo = geo[(shapely.get_type_id(geo) == 3) & (shapely.area(geo) > 1e-6)] if len(geo) else geo
        if len(geo):
            tri = shapely.get_parts(shapely.constrained_delaunay_triangles(geo))
            tri = tri[shapely.get_type_id(tri) == 3]
            out.append(shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3])
    if not out: return np.zeros((0, 2)), np.zeros((0, 3), int)
    p = np.concatenate(out)
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    neg = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    p[neg] = p[neg][:, ::-1]
    v, back = np.unique(np.round(p.reshape(-1, 2), 4), axis=0, return_inverse=True)
    t = back.reshape(-1, 3)
    return v, t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]


class Model:
    def __init__(self):
        self.parts, self.inst, self.proto, self.rooms, self.lamps = {}, {}, {}, [], []

    def add(self, layer, shape):
        for mat, v, n, uv, t in shape:
            if len(t): self.parts.setdefault((layer, mat), []).append((np.asarray(v, float), np.asarray(n, float), np.asarray(uv, float), np.asarray(t)))

    def face(self, layer, mat, poly, o, u, v, res=1.5, uv=None, z=None):
        """A polygon in the plane o + s*u + t*v. It faces cross(u, v)."""
        p, t = tess(poly, res)
        if not len(t): return
        o, u, v = np.asarray(o, float), np.asarray(u, float), np.asarray(v, float)
        w = o + p[:, :1] * u + p[:, 1:] * v
        n = np.tile(np.cross(u, v), (len(w), 1)); n /= np.linalg.norm(n, axis=1, keepdims=True)
        if z is not None: w[:, 2] += z(w[:, 0], w[:, 1])
        self.add(layer, [(mat, w, n, p if uv is None else uv(w), t)])

    def flat(self, layer, mat, poly, z, down=False, res=1.5, uv=None, dz=None):
        if down: self.face(layer, mat, shapely.affinity.scale(poly, 1, -1, origin=(0, 0)), (0, 0, z), (1, 0, 0), (0, -1, 0), res, uv)
        else: self.face(layer, mat, poly, (0, 0, z), (1, 0, 0), (0, 1, 0), res, uv, dz)

    def slab(self, layer, mat, poly, z0, z1, side=None, res=2.0):
        """A solid with vertical sides."""
        self.flat(layer, mat, poly, z1, res=res); self.flat(layer, mat, poly, z0, down=True, res=res)
        for g in shapely.get_parts(poly):
            for ring in [g.exterior, *g.interiors]:
                self.skirt(layer, side or mat, ring, z0, z1, res)

    def skirt(self, layer, mat, ring, z0, z1, res=2.0):
        """Outward faces round a ring of a polygon. z0 and z1 may be functions of (x, y)."""
        c = np.array(ring.coords)
        if not shapely.is_ccw(ring): c = c[::-1]
        if getattr(self, "_hole", False): c = c[::-1]
        for a, b in zip(c[:-1], c[1:]):
            L = np.hypot(*(b - a))
            if L < 1e-4: continue
            u = (b - a) / L
            k = max(1, int(np.ceil(L / res))) if callable(z0) or callable(z1) else 1
            s = np.linspace(0, L, k + 1)
            q = a + s[:, None] * u
            lo = z0(q[:, 0], q[:, 1]) if callable(z0) else np.full(len(s), z0)
            hi = z1(q[:, 0], q[:, 1]) if callable(z1) else np.full(len(s), z1)
            if (hi - lo).max() < 1e-3: continue
            self.face(layer, mat, Polygon(np.r_[np.c_[s, lo], np.c_[s, np.maximum(hi, lo + 1e-3)][::-1]]), (*a, 0), (*u, 0), UP, res)

    def put(self, layer, name, x, y, z=0, heading=0, scale=1.0):
        c, s = np.cos(np.radians(heading)), np.sin(np.radians(heading))
        sc = np.broadcast_to(np.asarray(scale, float), 3)
        m = np.eye(4); m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) * sc; m[:3, 3] = x, y, z
        self.inst.setdefault((layer, name), []).append(m)

    def join(self):
        out = {}
        for key, parts in self.parts.items():
            sh = np.cumsum([0] + [len(p[0]) for p in parts])
            out[key] = [np.concatenate([p[i] for p in parts]).astype("f4") for i in range(3)] + [np.concatenate([p[3] + s for p, s in zip(parts, sh)]).astype("i4")]
        return out


# --- Roofs

class Roof:
    """The highest of several prisms. A prism is a plan outline with planes z = ax + by + c; it is their minimum."""

    def __init__(self, *prisms):
        self.pr = [(Polygon(o) if not hasattr(o, "geom_type") else o, np.asarray(p, float)) for o, p in prisms]
        self.outline = unary_union([o for o, _ in self.pr])

    def height(self, x, y, plan=None):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        best = np.full(x.shape, -np.inf); far = best.copy()
        for o, p in self.pr:
            h = (p[:, 0, None] * x + p[:, 1, None] * y + p[:, 2, None]).min(0)
            inside = shapely.intersects_xy(o.buffer(0.03), x, y)
            best = np.where(inside, np.maximum(best, h), best); far = np.maximum(far, h)
        return np.where(np.isfinite(best), best, far)

    @staticmethod
    def _half(poly, a, b, c):
        """The part of poly where ax + by + c >= 0."""
        n = np.hypot(a, b)
        if n < 1e-9: return poly if c >= 0 else Polygon()
        g = np.array([a, b]) / n; o = -c / n * g; s = np.array([-g[1], g[0]]); R = 5000
        return poly.intersection(Polygon([o - s * R, o + s * R, o + s * R + g * R, o - s * R + g * R]))

    def facets(self):
        out = []
        for i, (o, P) in enumerate(self.pr):
            for j, p in enumerate(P):
                f = o
                for q in np.delete(P, j, 0): f = self._half(f, *(q - p))
                for k, (o2, P2) in enumerate(self.pr):
                    if k == i or f.is_empty: continue
                    over = o2
                    for q in P2: over = self._half(over, *(q - p + [0, 0, 1e-6 * (1 if k > i else -1)]))
                    f = f.difference(over.buffer(1e-6))
                if f.area > 0.02: out.append((f, p))
        return out

    def build(self, m, layer, top="roof", edge="fascia", under="soffit", thick=0.22, walls=None, res=3.0):
        for f, p in self.facets():
            g = np.hypot(p[0], p[1])
            down = -p[:2] / g if g > 1e-6 else E(0, -1)
            along = np.array([-down[1], down[0]])
            k = np.sqrt(1 + g * g)
            uv = lambda w: np.c_[w[:, :2] @ along, -(w[:, :2] @ down) * k]
            z = lambda x, y: p[0] * x + p[1] * y + p[2]
            v, t = tess(f, res)
            if not len(t): continue
            w = np.c_[v, z(v[:, 0], v[:, 1])]
            n = np.tile([-p[0], -p[1], 1] / np.sqrt(1 + g * g), (len(w), 1))
            m.add(layer, [(top, w, n, uv(w), t)])
            lo = f.difference(walls.buffer(-0.6)) if walls is not None else f
            v, t = tess(lo, res)
            if len(t):
                w = np.c_[v, z(v[:, 0], v[:, 1]) - thick]
                m.add(layer, [(under, w, -np.tile(n[:1], (len(w), 1)), uv(w), t[:, ::-1])])
        h = lambda x, y: self.height(x, y)
        for g in shapely.get_parts(self.outline):
            m.skirt(layer, edge, g.exterior, lambda x, y: h(x, y) - thick, h, 1.0)
            m._hole = True
            for r in g.interiors: m.skirt(layer, edge, r, lambda x, y: h(x, y) - thick, h, 1.0)
            m._hole = False


def hip(x0, y0, x1, y1, eave, pitch=1 / 3, sides="WESN"):
    """A hip roof over an eaves rectangle. Leave out a side to make a gable there."""
    P = {"W": (pitch, 0, eave - pitch * x0), "E": (-pitch, 0, eave + pitch * x1), "S": (0, pitch, eave - pitch * y0), "N": (0, -pitch, eave + pitch * y1)}
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [P[s] for s in sides]


# --- Walls, rooms and openings

def rect(x0, y0, x1, y1): return sbox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


class Opening:
    def __init__(s, x, y, d, w, z0, z1, kind, ext=False, reach=None, **o):
        s.p, s.w, s.z0, s.z1, s.kind, s.ext, s.o = E(x, y), w, z0, z1, kind, ext, o
        s.d = E(1, 0) if d == "x" else E(0, 1) if d == "y" else E(np.cos(np.radians(d)), np.sin(np.radians(d)))
        s.n = E(-s.d[1], s.d[0]); s.reach = reach or (0.62 if ext else 0.3); s.lo, s.hi = [], []

    def holes(s, a, u, L, note=True):
        """The interval of this opening on the edge a + s*u, or None."""
        c = u @ s.d
        if abs(c) < 0.985: return None
        k = s.n @ (a - s.p)
        k2 = s.n @ (a + u * L - s.p)
        t = (s.p - a) @ u
        k = k + (k2 - k) * np.clip(t / L, 0, 1)
        if abs(k) > s.reach: return None
        if t + s.w / 2 < 0.02 or t - s.w / 2 > L - 0.02: return None
        if note: (s.hi if k > 0 else s.lo).append(k) if abs(k) > 1e-6 else (s.lo.append(k), s.hi.append(k))
        return max(t - s.w / 2, 0), min(t + s.w / 2, L)


def wall_face(m, layer, a, b, bands, ops, top=None, cut=None, res=1.5):
    """One wall surface on the right of a->b as seen from above... it faces the right-hand side of the walking direction."""
    a, b = E(*a), E(*b); L = np.hypot(*(b - a))
    if L < 0.02: return
    u = (b - a) / L
    z0, z1 = bands[0][0], bands[-1][1]
    if top is not None:
        s = np.unique(np.r_[np.linspace(0, L, max(2, int(L / 0.25) + 1))])
        q = a + s[:, None] * u
        h = top(q[:, 0], q[:, 1])
        poly = Polygon(np.r_[np.c_[s, np.full(len(s), z0)], np.c_[s, np.maximum(h, z0 + 0.01)][::-1]]).simplify(0.01)
    else: poly = sbox(0, z0, L, z1)
    hole = []
    for op in ops:
        if op.z1 <= z0 or op.z0 >= z1 + 3: continue
        h = op.holes(a, u, L)
        if h:
            if op.o.get("arch"):
                r = op.w / 2; c = (h[0] + h[1]) / 2; th = np.linspace(0, np.pi, 17)
                hole.append(Polygon([(c - r, op.z0), (c + r, op.z0), *np.c_[c + r * np.cos(th), op.z1 - r + r * np.sin(th)]]))
            else: hole.append(sbox(h[0], op.z0, h[1], op.z1))
    if cut: hole += cut
    if hole: poly = poly.difference(unary_union(hole))
    # u x up faces right of the walking direction
    for lo, hi, mat in bands:
        if mat is None: continue
        f = poly.intersection(sbox(-1, lo, L + 1, hi if hi is not bands[-1][1] or top is None else 99))
        if not f.is_empty: m.face(layer, mat, f, (*a, 0), (*u, 0), UP, res, uv=lambda w: np.c_[w[:, :2] @ u, w[:, 2]])


def inner(room, foot, thick=0.075, ext=0.30):
    return room.buffer(-thick, join_style=2).intersection(foot.buffer(-ext, join_style=2))


# --- Output

def write_glb(path, joined, mats, proto=None, inst=None, light=None, folder=None, extra=None):
    """One GLB: a node for each layer and material, plus nodes that share meshes for instances."""
    from pathlib import Path
    blob, views, acc, meshes, nodes, images, texs, gm, mi = bytearray(), [], [], [], [], [], [], [], {}

    def view(raw, target=None):
        while len(blob) % 4: blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw), **({"target": target} if target else {})}); blob.extend(raw)
        return len(views) - 1

    def access(a, kind, comp, target=None, norm=False, box=False):
        d = {"bufferView": view(a.tobytes(), target), "componentType": comp, "count": len(a), "type": kind}
        if norm: d["normalized"] = True
        if box: d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        acc.append(d); return len(acc) - 1

    def image(file):
        raw = Path(folder, file).read_bytes()
        images.append({"bufferView": view(raw), "mimeType": "image/" + {"png": "png", "webp": "webp"}.get(file.rsplit(".", 1)[1], "jpeg"), "name": file}); texs.append({"sampler": 0, "extensions": {"EXT_texture_webp": {"source": len(images) - 1}}} if file.endswith("webp") else {"source": len(images) - 1, "sampler": 0})
        return len(texs) - 1

    def material(name):
        if name in mi: return mi[name]
        base = name.split("#")[0]; s = dict(mats.get(base, {}))
        if "#" in name:
            h = name.split("#")[1]; s["color"] = [((int(h[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)]
        pbr = {"baseColorFactor": [*(s.get("color", (1, 1, 1) if "image" in s else (0.6, 0.6, 0.6))), s.get("alpha", 1)], "roughnessFactor": s.get("rough", 0.9), "metallicFactor": s.get("metal", 0)}
        g = {"name": name, "pbrMetallicRoughness": pbr, "extras": {k: s[k] for k in ("size", "glow", "sky", "var") if k in s}}
        if "image" in s: pbr["baseColorTexture"] = {"index": image(s["image"])}
        if "roughmap" in s: pbr["metallicRoughnessTexture"] = {"index": image(s["roughmap"])}
        if "normal" in s: g["normalTexture"] = {"index": image(s["normal"]), "scale": s.get("bump", 1)}
        if "glow" in s: g["emissiveFactor"] = list(s.get("color", (1, 1, 1)))
        if s.get("cutout"): g["alphaMode"], g["alphaCutoff"], g["doubleSided"] = "MASK", 0.4, True
        elif s.get("alpha", 1) < 1: g["alphaMode"] = "BLEND"
        if s.get("double"): g["doubleSided"] = True
        gm.append(g); mi[name] = len(gm) - 1
        return mi[name]

    def mesh(name, prims):
        out = []
        for mat, v, n, uv, t, li in prims:
            size = mats.get(mat.split("#")[0], {}).get("size", 1)
            at = {"POSITION": access(v.astype("f4"), "VEC3", 5126, 34962, box=True), "NORMAL": access(np.c_[np.round(n * 127).clip(-127, 127), np.zeros(len(n))].astype("i1"), "VEC3", 5120, 34962, True)}
            views[acc[-1]["bufferView"]]["byteStride"] = 4
            uv = np.c_[uv[:, 0], -uv[:, 1]] / size
            at["TEXCOORD_0"] = access((uv - np.floor(uv.min(0))).astype("f4"), "VEC2", 5126, 34962)
            if li is not None: at["_DAY"], at["_LAMP"] = (access(np.c_[x, np.full(len(x), 255, "u1")], "VEC4", 5121, 34962, True) for x in li)
            t = t.astype("u4")
            if len(v) < 65535: ia = access(t.ravel().astype("u2"), "SCALAR", 5123, 34963)
            else: ia = access(t.ravel(), "SCALAR", 5125, 34963)
            out.append({"attributes": at, "indices": ia, "material": material(mat)})
        meshes.append({"name": name, "primitives": out}); return len(meshes) - 1

    by = {}
    for (layer, mat), (v, n, uv, t) in joined.items(): by.setdefault(layer, []).append((mat, v, n, uv, t, light and light.get((layer, mat))))
    # y-up for glTF: the root node turns z-up into y-up
    kids = []
    for layer, prims in by.items(): nodes.append({"name": layer, "mesh": mesh(layer, prims)}); kids.append(len(nodes) - 1)
    pid = {}
    for (layer, name), ms in (inst or {}).items():
        if name not in pid: pid[name] = mesh(name, [(k, np.asarray(v), np.asarray(n), np.asarray(uv), np.asarray(t), None) for k, v, n, uv, t in proto[name]])
        A = np.array(ms, "f4")
        S = np.linalg.norm(A[:, :3, :3], axis=1); R = A[:, :3, :3] / S[:, None]
        ang = np.arctan2(R[:, 1, 0], R[:, 0, 0]); q = np.c_[np.zeros((len(A), 2)), np.sin(ang / 2), np.cos(ang / 2)].astype("f4")
        nodes.append({"name": f"{layer}~{name}", "mesh": pid[name], "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": access(A[:, :3, 3], "VEC3", 5126), "ROTATION": access(q, "VEC4", 5126), "SCALE": access(S.astype("f4"), "VEC3", 5126)}}}})
        if light and (layer, name) in light.get("inst", {}): nodes[-1]["extras"] = {"light": base64.b64encode(light["inst"][layer, name].tobytes()).decode()}
        kids.append(len(nodes) - 1)
    nodes.append({"name": "root", "rotation": [-0.70710678, 0, 0, 0.70710678], "children": kids, "extras": extra or {}})
    doc = {"asset": {"version": "2.0", "generator": "campus"}, "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes, "materials": gm, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]}
    if inst: doc["extensionsUsed"] = doc["extensionsRequired"] = ["EXT_mesh_gpu_instancing"]
    if images: doc["images"], doc["textures"] = images, texs
    if any("extensions" in x for x in texs):
        for k in ("extensionsUsed", "extensionsRequired"): doc[k] = doc.get(k, []) + ["EXT_texture_webp"]
    j = json.dumps(doc, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4); blob.extend(b"\0" * (-len(blob) % 4))
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob))); f.write(struct.pack("<II", len(j), 0x4E4F534A) + j); f.write(struct.pack("<II", len(blob), 0x004E4942) + blob)
