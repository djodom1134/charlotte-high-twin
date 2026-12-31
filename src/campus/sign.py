"""Flat lettering and outlines as geometry."""
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon
from shapely.ops import unary_union
from .geom import UP, E
FONTS = {"serif": "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", "sans": "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "slab": "/System/Library/Fonts/Supplemental/Rockwell.ttc", "script": "/System/Library/Fonts/Supplemental/Brush Script.ttf"}


def outline(text, font="serif", spacing=0):
    """Polygons of a line of text with cap height 1, centred on x=0 with its baseline at 0."""
    f = ImageFont.truetype(FONTS[font], 200); w = int(sum(f.getlength(c) + spacing * 140 for c in text)) + 80
    im = Image.new("L", (w, 320), 0); d = ImageDraw.Draw(im); x = 20
    for c in text: d.text((x, 240), c, 255, f, anchor="ls"); x += f.getlength(c) + spacing * 140
    cs, hi = cv2.findContours(cv2.threshold(np.array(im), 127, 255, 0)[1], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); out = []
    for i, c in enumerate(cs):
        if hi[0][i][3] >= 0 or len(c) < 8: continue
        g = Polygon(c[:, 0]).buffer(0); j = hi[0][i][2]
        while j >= 0:
            if len(cs[j]) > 6: g = g.difference(Polygon(cs[j][:, 0]).buffer(0))
            j = hi[0][j][0]
        out.append(g.simplify(1.0))
    g = unary_union(out); cap = f.getbbox("H")[3] - f.getbbox("H")[1]
    import shapely
    return shapely.transform(g, lambda p: (p - [(x + 20) / 2, 240]) / [cap, -cap])


def write(m, layer, mat, text, at, u, height, font="serif", spacing=0, up=UP, res=None):
    """Lettering on a wall: `u` is the reading direction."""
    import shapely
    g = shapely.transform(outline(text, font, spacing), lambda p: p * height)
    m.face(layer, mat, g, at, u, up, res)


FISH = [(-.95, .5), (-.6, .2), (-.35, .32), (-.05, .4), (.12, .72), (.2, .4), (.55, .3), (.85, .12), (1.0, -.02), (.82, -.1), (.92, -.2), (.6, -.3), (.2, -.36), (.08, -.6), (-.1, -.34), (-.45, -.2), (-.62, -.06), (-1.0, -.45), (-.78, 0)]


def fish(m, layer, at, u, size, up=UP, mat="gold", back=None):
    from shapely import affinity
    g = Polygon(FISH)
    if back: m.face(layer, back, affinity.scale(g.buffer(.07), size, size, origin=(0, 0)), E(*at) + np.cross(u, up) * .004, u, up, None)
    m.face(layer, mat, affinity.scale(g, size, size, origin=(0, 0)), E(*at) + np.cross(u, up) * .012, u, up, None)
