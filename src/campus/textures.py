"""Seamless building and garden textures made from measured sizes and colours.

Each function returns `(color, height)`: an RGB or RGBA uint8 image and a float
relief in metres, or None. `save` writes the image and a normal map. Colours are
sRGB triples, normally sampled from photographs of the site. Every texture
repeats without a seam, so `size` is the length in metres that one copy covers.
"""

from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

N = 1024


def noise(seed, *, beta=1.0, stretch=(1, 1), n=N):
    """Periodic noise with zero mean and unit deviation.

    A larger beta is smoother. A small x or y stretch gives fine detail that way.
    """
    rng = np.random.default_rng(seed)
    fy, fx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.rfftfreq(n) * n, indexing="ij")
    f = np.hypot(fx * stretch[0], fy * stretch[1])
    f[0, 0] = np.inf
    spectrum = np.fft.rfft2(rng.standard_normal((n, n))) / f**beta
    out = np.fft.irfft2(spectrum, s=(n, n))
    return (out - out.mean()) / out.std()


def paint(base, *layers):
    """An RGB image from one colour and `(noise, strength)` brightness layers."""
    img = np.broadcast_to(np.asarray(base, float), (N, N, 3)).copy()
    for field, strength in layers:
        img *= 1 + strength * field[..., None]
    return img


def finish(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def normal_map(height, size):
    """OpenGL-style tangent normals from a periodic relief in metres."""
    step = 2 * size / height.shape[0]
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / step
    dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) / step
    n = np.dstack([-dx, -dy, np.ones_like(dx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return finish(127.5 + 127.5 * n)


def save(folder, name, texture, size=1.0):
    """Write a texture and return the material keys that `build.py` reads."""
    color, height = texture
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"size": size}
    alpha = color.shape[2] == 4
    file = folder / f"{name}.{'png' if alpha else 'jpg'}"
    code = cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR
    cv2.imwrite(str(file), cv2.cvtColor(color, code), [] if alpha else [cv2.IMWRITE_JPEG_QUALITY, 90])
    spec["image"] = f"{folder.name}/{file.name}"
    if height is not None:
        relief = folder / f"{name}-normal.jpg"
        cv2.imwrite(str(relief), normal_map(height, size)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        spec["normal"] = f"{folder.name}/{relief.name}"
    return spec


def siding(color, *, courses=8, seed=1):
    """Horizontal lap siding. The tile holds `courses` boards from its lower edge."""
    up = np.linspace(courses, 0, N, endpoint=False)[:, None] % 1
    grain = noise(seed, beta=0.9, stretch=(1, 0.06))
    img = paint(color, (noise(seed + 1, beta=1.4), 0.012), (grain, 0.012))
    rng = np.random.default_rng(seed)
    row = np.broadcast_to((np.linspace(courses, 0, N, endpoint=False) % courses).astype(int)[:, None], (N, N))
    img *= rng.normal(1, 0.008, courses)[row][..., None]
    # The butt of each board throws a thin shadow on the board below it.
    shade = 1 - 0.5 * np.exp(-((1 - up) / 0.028) ** 2) - 0.08 * np.exp(-((1 - up) / 0.13) ** 2)
    img *= shade[..., None]
    height = np.broadcast_to((1 - up) * 0.011, (N, N)) + 0.00025 * grain
    return finish(img), height


def brick(palette, mortar, wash, *, across=8, courses=24, seed=2, vary=1.0):
    """Running bond. `wash` is the pale colour smeared over tumbled bricks."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N] / N
    row = (y * courses).astype(int)
    shifted = x * across + 0.5 * (row % 2)
    column = shifted.astype(int) % across
    fx, fy = shifted % 1, y * courses % 1
    wobble = 0.05 * noise(seed, beta=1.3)
    # Distance to the brick edge in metres for 203 x 57 mm bricks.
    edge = np.minimum(np.minimum(fx, 1 - fx) * 0.2032, np.minimum(fy, 1 - fy) * 0.0667)
    face = np.clip((edge - 0.0048 + 0.002 * wobble) / 0.0025, 0, 1)
    pick = rng.integers(0, len(palette), (courses, across))
    tone = np.asarray(palette, float)[pick[row, column]]
    tone = tone * rng.normal(1, 0.09 * vary, (courses, across))[row, column][..., None]
    grit = noise(seed + 1, beta=0.5)
    tone *= 1 + 0.07 * grit[..., None]
    amount = rng.uniform(-0.9, 1.1, (courses, across))[row, column]
    smear = np.clip((noise(seed + 2, beta=0.75) + amount - 0.75) * 0.8, 0, 0.7)
    tone += (np.asarray(wash, float) - tone) * smear[..., None] * vary
    joint = paint(mortar, (grit, 0.06))
    img = joint + (tone - joint) * face[..., None]
    return finish(img), face * 0.007 + 0.0006 * grit * face


def shingles(palette, *, courses=16, seed=3):
    """Laminated asphalt shingles with random tab widths and shadow bands."""
    rng = np.random.default_rng(seed)
    y = np.arange(N) * courses / N
    img, height = np.zeros((N, N, 3)), np.zeros((N, N))
    for c in range(courses):
        rows = np.flatnonzero(y.astype(int) == c)
        down = (y[rows] % 1)[:, None]
        cuts = np.sort(rng.choice(np.arange(0, N, 12), 26, replace=False))
        tab = np.searchsorted(cuts, np.arange(N)) % len(cuts)
        tone = np.asarray(palette, float)[rng.integers(0, len(palette), len(cuts))]
        tone *= rng.normal(1, 0.06, len(cuts))[:, None]
        thick = (np.arange(len(cuts)) % 2)[tab]
        img[rows] = tone[tab][None] * (1 - 0.09 * (1 - thick))[None, :, None]
        img[rows] *= (1 - 0.42 * np.exp(-((down / 0.07) ** 2)) - 0.1 * np.exp(-(((1 - down) / 0.12) ** 2)))[..., None]
        height[rows] = down * 0.004 + thick * 0.003
    grit = noise(seed, beta=0.15)
    img *= (1 + 0.075 * grit + 0.03 * noise(seed + 1, beta=1.5))[..., None]
    return finish(img), height + 0.0004 * grit


def concrete(color, *, seed=4, relief=0.0005):
    grit = noise(seed, beta=0.3)
    img = paint(color, (noise(seed + 1, beta=1.7), 0.012), (noise(seed + 2, beta=1), 0.02), (grit, 0.025))
    return finish(img), relief * grit


def asphalt(color, *, seed=5):
    grit = noise(seed, beta=0.05)
    img = paint(color, (noise(seed + 1, beta=1.6), 0.02), (grit, 0.09))
    pale = noise(seed + 2, beta=0.05) > 2.5
    img[pale] *= 1.3
    return finish(img), 0.0009 * grit


def strokes(palette, *, count, length, width, back, seed=6, angle=None, relief=0.0):
    """Overlapping short strokes: grass blades, straw or bark chips. Sizes are in pixels."""
    rng = np.random.default_rng(seed)
    img = np.full((N, N, 3), back, np.uint8)
    height = np.zeros((N, N), np.float32)
    pal = np.asarray(palette, float)
    for i in range(count):
        level = i / count
        p = rng.uniform(0, N, 2)
        a = rng.uniform(0, 2 * np.pi) if angle is None else rng.normal(*angle)
        d = rng.uniform(*length) * np.array([np.cos(a), np.sin(a)])
        tone = pal[rng.integers(len(pal))] * (0.55 + 0.5 * level) * rng.normal(1, 0.1)
        w = int(rng.integers(width[0], width[1] + 1))
        for ox, oy in product((-N, 0, N), repeat=2):
            a0, a1 = p + (ox, oy), p + d + (ox, oy)
            if (np.maximum(a0, a1) > -9).all() and (np.minimum(a0, a1) < N + 9).all():
                a0, a1 = (tuple(int(v) for v in a) for a in (a0, a1))
                cv2.line(img, a0, a1, tuple(float(v) for v in np.clip(tone, 0, 255)), w, cv2.LINE_AA)
                if relief:
                    cv2.line(height, a0, a1, float(relief * level), w, cv2.LINE_AA)
    return img, height.astype(float) if relief else None


def pebbles(palette, back, *, count, size, seed=7):
    """Rounded stones packed on soil. `size` is the tile length in metres."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (count, 2))
    y, x = np.mgrid[0:N, 0:N] / N
    warp = 0.12 / np.sqrt(count)
    q = np.dstack([x + warp * noise(seed, beta=1.5), y + warp * noise(seed + 1, beta=1.5)]) % 1
    d, i = cKDTree(pts, boxsize=1).query(q.reshape(-1, 2), k=2)
    gap = ((d[:, 1] - d[:, 0]) * np.sqrt(count)).reshape(N, N)
    dome = np.clip(gap / 0.55, 0, 1)
    dome = 1 - (1 - dome) ** 2
    who = i[:, 0].reshape(N, N)
    tone = np.asarray(palette, float)[rng.integers(0, len(palette), count)]
    tone = (tone * rng.normal(1, 0.1, count)[:, None])[who]
    tone *= (1 + 0.06 * noise(seed + 2, beta=0.6))[..., None]
    img = np.asarray(back, float) + (tone - back) * np.clip(dome * 1.6, 0, 1)[..., None]
    img *= (0.62 + 0.38 * dome)[..., None]
    return finish(img), dome * 0.35 * size / np.sqrt(count)


def wood(color, *, knots=5, contrast=0.12, seed=8):
    """Grain runs along u."""
    rng = np.random.default_rng(seed)
    grain = noise(seed, beta=1.0, stretch=(1, 0.05))
    img = paint(color, (grain, contrast), (noise(seed + 1, beta=0.6, stretch=(1, 0.03)), contrast / 2))
    y, x = np.mgrid[0:N, 0:N]
    for _ in range(knots):
        kx, ky, r = *rng.uniform(60, N - 60, 2), rng.uniform(7, 15)
        d = np.hypot((x - kx) / 1.7, y - ky) / r
        img *= (1 - 0.55 * np.exp(-(d**2)) - 0.1 * np.exp(-((d - 1.8) ** 2) * 6))[..., None]
    return finish(img), 0.0006 * grain


def bark(color, *, seed=9):
    ridge = noise(seed, beta=1.1, stretch=(0.18, 1))
    img = paint(color, (ridge, 0.2), (noise(seed + 1, beta=0.4), 0.08))
    return finish(img), 0.004 * ridge


def weave(color, *, threads=64, seed=10):
    y, x = np.mgrid[0:N, 0:N] * threads / N
    over = (x.astype(int) + y.astype(int)) % 2
    bump = np.where(over, np.abs(np.sin(np.pi * y)), np.abs(np.sin(np.pi * x)))
    img = paint(color, (noise(seed, beta=0.8), 0.04)) * (0.78 + 0.24 * bump)[..., None]
    return finish(img), 0.0008 * bump


def solar(cells=(6, 10)):
    """One all-black panel, with faint cell lines."""
    img = np.full((N, N, 3), (17, 20, 32), float)
    for n, axis in zip(cells, (1, 0)):
        for k in range(1, n):
            at = int(k * N / n)
            img[(slice(None), slice(at - 1, at + 2)) if axis else (slice(at - 1, at + 2),)] = (38, 42, 54)
    img[:, ::16] *= 1.18
    for edge in (slice(0, 14), slice(-14, None)):
        img[edge] = img[:, edge] = (12, 12, 14)
    return finish(img), None


# --- Foliage cards: small bunches of leaves on a transparent background.

def _shape(kind):
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    if kind == "heart":
        # Broad at the stem and drawn out to a point.
        y = (1 - np.cos(t)) / 2
        w = 0.44 * np.sin(np.minimum(np.pi, np.pi * y**0.6)) ** 0.8
        return np.c_[np.sign(np.sin(t)) * w, y]
    if kind == "lobed":
        r = 0.36 + 0.13 * np.cos(5 * t) + 0.03 * np.cos(15 * t)
        return np.c_[r * np.sin(t), 0.45 - r * np.cos(t)]
    if kind == "lance":
        y = (1 - np.cos(t)) / 2
        return np.c_[np.sign(np.sin(t)) * 0.13 * np.sin(np.pi * y**0.8), y]
    y = (1 - np.cos(t)) / 2
    return np.c_[np.sign(np.sin(t)) * 0.27 * np.sin(np.pi * y**0.85) ** 0.9, y]


def _card(draw, n=512, over=2):
    """Run `draw(canvas, put)` at a higher resolution and fill hidden pixels with leaf colour."""
    big = n * over
    canvas, mask = np.zeros((big, big, 3), np.uint8), np.zeros((big, big), np.uint8)

    def put(points, color, line=0):
        p = np.round(np.asarray(points) * big * 16).astype(np.int32)
        c = tuple(float(v) for v in np.clip(color, 0, 255))
        if line:
            for img, v in ((canvas, c), (mask, 255)):
                cv2.polylines(img, [p], False, v, max(1, int(line * big)), cv2.LINE_AA, 4)
        else:
            for img, v in ((canvas, c), (mask, 255)):
                cv2.fillPoly(img, [p], v, cv2.LINE_AA, 4)

    draw(put)
    a = cv2.resize(mask, (n, n), interpolation=cv2.INTER_AREA)
    img = cv2.resize(canvas, (n, n), interpolation=cv2.INTER_AREA)
    solid = a > 200
    img = np.where(solid[..., None], img, img[solid].mean(0).astype(np.uint8))
    return np.dstack([img, a]).astype(np.uint8), None


def leaves(kind, palette, *, count=26, length=0.3, stem=(96, 80, 55), dots=None, seed=11):
    """A leafy twig. `dots` adds small blossoms or berries as `(colour, count, radius)`."""
    rng = np.random.default_rng(seed)
    pal, shape = np.asarray(palette, float), _shape(kind)

    def draw(put):
        for _ in range(5):
            tip = 0.5 + rng.normal(0, 0.24, 2)
            put([(0.5, 0.98), (0.5 + (tip[0] - 0.5) * 0.4, 0.6), tip], stem, line=0.008)
        for i in range(count):
            r, a = 0.36 * np.sqrt(rng.uniform(0, 1)), rng.uniform(0, 2 * np.pi)
            at = 0.5 + r * np.array([np.cos(a), np.sin(a)])
            out = np.arctan2(at[0] - 0.5, -(at[1] - 0.62)) + rng.normal(0, 0.6)
            s = length * rng.uniform(0.7, 1.05)
            c, d = np.cos(out), np.sin(out)
            turn = np.array([[c, d], [d, -c]]) * s
            tone = pal[rng.integers(len(pal))] * (0.62 + 0.45 * i / count) * rng.normal(1, 0.06)
            where = lambda p: np.clip(at + (np.asarray(p) - (0, 0.4)) @ turn.T, 0.01, 0.99)
            put(where(shape), tone)
            half = shape.copy()
            half[:, 0] = np.maximum(half[:, 0], 0)
            put(where(half), tone * 1.1)
            put(where([(0, 0.02), (0, 0.92)]), tone * 1.28, line=0.003)
        if dots:
            color, total, radius = dots
            t = np.linspace(0, 2 * np.pi, 20)
            for _ in range(total):
                at = 0.5 + rng.uniform(-0.36, 0.36, 2)
                petal = radius * (1 + 0.16 * np.cos(5 * t))
                put(at + np.c_[np.cos(t), np.sin(t)] * petal[:, None], np.asarray(color) * rng.normal(1, 0.1))
                put(at + np.c_[np.cos(t), np.sin(t)] * radius * 0.25, np.asarray(color) * 0.45)

    return _card(draw)


def needles(palette, *, twigs=7, length=0.13, spread=1.0, count=70, seed=12, stem=(92, 70, 48)):
    """Conifer sprays that fan out from the lower edge."""
    rng = np.random.default_rng(seed)
    pal = np.asarray(palette, float)

    def draw(put):
        for k in range(twigs):
            a = np.linspace(-0.95, 0.95, twigs)[k] * spread + rng.normal(0, 0.08)
            base = np.array([0.5, 0.96])
            way = np.array([np.sin(a), -np.cos(a)])
            reach = rng.uniform(0.62, 0.8) * (1 - 0.18 * abs(a))
            put([base, base + way * reach], stem, line=0.009)
            for t in np.sort(rng.uniform(0.12, 1, count)):
                at = base + way * reach * t
                side = rng.choice((-1, 1)) * rng.uniform(0.35, 1.0)
                d = np.array([np.sin(a + side), -np.cos(a + side)]) * length * rng.uniform(0.7, 1.1)
                tone = pal[rng.integers(len(pal))] * (0.55 + 0.6 * t) * rng.normal(1, 0.08)
                put([at, np.clip(at + d, 0.01, 0.99)], tone, line=0.0055)

    return _card(draw)


def twigs(color=(96, 84, 72), *, stems=7, seed=14):
    """A spray of bare branches for a tree in winter, fanning out from the lower edge."""
    rng = np.random.default_rng(seed)

    def draw(put):
        def grow(at, a, reach, thick, depth):
            bend = rng.normal(0, 0.16)
            t = np.linspace(0, 1, 7)[:, None]
            way = lambda q: np.array([np.sin(q), -np.cos(q)])
            line = at + reach * (t * way(a) + t**2 * 0.5 * (way(a + bend) - way(a)))
            put(np.clip(line, 0.01, 0.99), np.asarray(color) * rng.normal(1, 0.1), line=thick)
            if depth:
                for j in np.linspace(0.25, 0.95, 5):
                    p = line[int(j * 6)]
                    grow(p, a + rng.choice((-1, 1)) * rng.uniform(0.35, 0.8), reach * rng.uniform(0.3, 0.5), max(thick * 0.6, 0.0028), depth - 1)

        for k in range(stems):
            grow(np.array([0.5, 0.97]), np.linspace(-0.7, 0.7, stems)[k] + rng.normal(0, 0.06), rng.uniform(0.5, 0.72) * (1 - 0.35 * abs(np.linspace(-0.7, 0.7, stems)[k])), 0.0075, 2)

    return _card(draw)


def ribbed(*, ribs=6, color=(226, 226, 226), seed=15):
    """Sheet metal with raised ribs that run along v."""
    x = np.linspace(0, ribs, N, endpoint=False)[None] % 1
    rib = np.clip((0.13 - np.abs(x - 0.5)) / 0.05, 0, 1)
    img = paint(color, (noise(seed, beta=1.2, stretch=(1, 0.2)), 0.02)) * (1 - 0.12 * np.exp(-(((np.abs(x - 0.5) - 0.15) / 0.03) ** 2)))[..., None]
    return finish(img), np.broadcast_to(rib * 0.02, (N, N))


def blades(palette, *, count=60, width=0.013, arch=0.5, tips=None, seed=13):
    """A tuft of grass or strap leaves. `tips` puts a flower spike on some: `(colour, count)`."""
    rng = np.random.default_rng(seed)
    pal = np.asarray(palette, float)

    def curve(lean, high):
        t = np.linspace(0, 1, 14)
        x = 0.5 + rng.normal(0, 0.05) + lean * t + arch * lean * t**3
        return np.clip(np.c_[x, 0.99 - high * (t - 0.25 * abs(arch * lean) * 2 * t**3)], 0.005, 0.995)

    def draw(put):
        for i in range(count):
            p = curve(rng.normal(0, 0.2), rng.uniform(0.5, 0.95))
            w = width * np.linspace(1, 0.1, len(p))[:, None] * (0.5, 0)
            tone = pal[rng.integers(len(pal))] * (0.55 + 0.55 * i / count)
            put(np.r_[p - w, (p + w)[::-1]], tone)
        for _ in range(tips[1] if tips else 0):
            p = curve(rng.normal(0, 0.16), rng.uniform(0.75, 0.96))
            put(p, pal[0] * 0.9, line=0.006)
            for j, q in enumerate(np.linspace(p[-5], p[-1], 9)):
                r = 0.02 * (1 - 0.06 * j)
                t = np.linspace(0, 2 * np.pi, 10)
                put(q + r * np.c_[np.cos(t), np.sin(t)], np.asarray(tips[0], float) * rng.normal(1, 0.12))

    return _card(draw)


# --- Interiors. Grey ones have a mean of about 1 and are multiplied by a colour from the shape.

def grey(img, mean=226):
    """A neutral texture for colours such as `fabric#334455`."""
    img = np.asarray(img, float)
    img = img.mean(2) if img.ndim == 3 else img
    return finish(np.repeat((img * mean / img.mean())[..., None], 3, 2)), None


def planks(palette, *, rows=16, length=2, gap=1.2, contrast=0.09, seed=21, grain=0.05):
    """Floor boards that run along u. `length` is the number of boards end to end in each row."""
    rng = np.random.default_rng(seed)
    tall, img = N // rows, np.empty((N, N, 3))
    streak = noise(seed + 1, stretch=(1, grain))
    cloud = noise(seed + 2, beta=1.4, stretch=(1, 0.2))
    for r in range(rows):
        cuts = np.sort((rng.uniform(0, 1 / length) + np.arange(length) / length + rng.uniform(-0.12, 0.12, length) / length) % 1)
        which = np.searchsorted(cuts, np.arange(N) / N) % length
        tone = np.asarray(palette, float)[rng.integers(len(palette), size=length)] * rng.normal(1, 0.035, (length, 1))
        rowing = slice(r * tall, (r + 1) * tall if r < rows - 1 else N)
        shift = int(rng.integers(N))
        img[rowing] = tone[which][None] * (1 + contrast * np.roll(streak, shift, 1)[rowing] + 0.03 * np.roll(cloud, shift, 1)[rowing])[..., None]
        k = max(1, int(gap))
        img[r * tall : r * tall + k] *= 0.62
        for c in cuts:
            img[rowing, int(c * N) % N] *= 0.6
    return finish(img), None


def tiles(color, grout, *, across=2, courses=4, shift=0.5, line=5, cloud=0.05, vein=0.0, seed=22, spread=0.006):
    """Rectangular tiles in a running bond."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N]
    row = y * courses // N
    u = (x + (row * shift % 1) * N / across) % N
    col = (u * across // N).astype(int)
    tone = rng.normal(1, spread, (courses, across))[row, col]
    img = np.asarray(color, float) * (tone * (1 + cloud * noise(seed + 1, beta=1.3)))[..., None]
    if vein:
        lines = np.exp(-np.abs(noise(seed + 2, beta=1.6)) * 14)
        img *= (1 - vein * lines)[..., None]
    edge = np.minimum.reduce([u % (N / across), N / across - u % (N / across), (y % (N / courses)), N / courses - y % (N / courses)])
    k = np.clip((edge - line / 2) / 2, 0, 1)[..., None]
    return finish(img * k + np.asarray(grout, float) * (1 - k)), None


def marble(color, vein, *, strength=0.35, fine=18, seed=23):
    """Pale stone with thin, broken veins."""
    a, b = noise(seed, beta=1.5), noise(seed + 1, beta=1.2)
    lines = np.exp(-np.abs(a) * fine) * np.clip(b + 0.4, 0, 1)
    k = (strength * lines)[..., None]
    return finish(np.asarray(color, float) * (1 - k) + np.asarray(vein, float) * k + 1.2 * noise(seed + 2, beta=0.5)[..., None]), None


def blocks(palette, *, rows=22, length=3, seed=24):
    """Edge-glued wood such as a butcher block."""
    return planks(palette, rows=rows, length=length, gap=1, contrast=0.07, seed=seed)


def plaid(base, dark, bright, *, repeats=4, seed=25):
    """A tartan with wide dark bands and thin bright lines."""
    t = np.arange(N) * repeats / N % 1
    band = ((t > 0.08) & (t < 0.3) | (t > 0.38) & (t < 0.6)).astype(float)
    line = ((np.abs(t - 0.34) < 0.012) | (np.abs(t - 0.8) < 0.014)).astype(float)
    k = (band[None] + band[:, None])[..., None] / 2 * 0.85
    img = np.asarray(base, float) * (1 - k) + np.asarray(dark, float) * k
    m = np.clip(line[None] + line[:, None], 0, 1)[..., None] * 0.75
    img = img * (1 - m) + np.asarray(bright, float) * m
    return finish(img * (1 + 0.05 * noise(seed, beta=0.3))[..., None]), None


def fibres(*, relief=0.16, seed=26):
    """Grey carpet pile with soft marks from feet and a vacuum cleaner."""
    fine, mid, wide = noise(seed, beta=0.55), noise(seed + 1, beta=1.0), noise(seed + 2, beta=1.7)
    return grey(200 * (1 + relief * 0.6 * fine + 0.05 * mid + 0.035 * wide))
