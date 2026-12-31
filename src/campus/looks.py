"""Materials for a school campus. `make(folder)` writes textures and returns material settings."""
import cv2, numpy as np
from . import textures as T
from .textures import N, noise, paint, finish


def seam_roof(color=(196, 200, 201), ribs=4):
    x = np.arange(N) * ribs / N % 1
    rib = np.exp(-((np.minimum(x, 1 - x) / 0.035) ** 2))
    img = paint(color, (noise(41, beta=1.5, stretch=(1, .15)), .035), (noise(42, beta=.6), .012))
    img *= (1 - .22 * np.exp(-(((x - .06) / .03) ** 2)) + .05 * rib)[None, :, None]
    return finish(img), np.repeat((rib * .025)[None], N, 0)


def jointed(color, k=1, joint=.72, seed=4, wide=5):
    img, h = T.concrete(color, seed=seed)
    img = img.astype(float) * (1 + .012 * noise(seed + 7, beta=1.8))[..., None]
    for i in range(k):
        a = int(i * N / k); img[a:a + wide] *= joint; img[:, a:a + wide] *= joint
    return finish(img), h


def acoustic(color=(232, 231, 226), k=2, grid=(246, 246, 244)):
    r = noise(51, beta=.1); img = paint(color, (r, .012)); img[noise(52, beta=.15) > 2.1] *= .86
    for i in range(k):
        a = int(i * N / k); img[(np.arange(N) - a) % N < 20] = grid; img[:, (np.arange(N) - a) % N < 20] = grid
        for d in (20, -1): img[(a + d) % N] *= .8; img[:, (a + d) % N] *= .8
    return finish(img), None


def deck(color=(215, 214, 208), ribs=6):
    x = np.arange(N) * ribs / N % 1; f = np.clip(np.minimum(x, 1 - x) * 8 - 1.2, 0, 1)
    img = paint(color, (noise(61, beta=1.4), .02)) * (.72 + .28 * f)[None, :, None]
    return finish(img), np.repeat((f * .035)[None], N, 0)


def frond(kind="feather", col=((92, 130, 52), (114, 152, 64), (136, 166, 78))):
    rng = np.random.default_rng(5); pal = np.array(col, float)
    def draw(put):
        if kind == "feather":
            for i in range(120):
                v = .02 + .96 * (i // 2) / 60; s = 1 if i % 2 else -1
                L = .47 * np.sin(np.pi * min(1, .18 + .8 * v)) ** .6 * rng.uniform(.88, 1.05); a = .5 + .35 * v
                p = np.array([.5, 1 - v]); q = p + [s * L, -L * a * .55 - .02]; m = (p + q) / 2 + [0, -.02]
                put([p + [0, .007], m + [0, .009], q, m - [0, .007], p - [0, .007]], pal[rng.integers(3)] * rng.uniform(.8, 1.15))
            put([(.5, 1), (.5, .02)], (150, 150, 80), line=.012)
        else:
            for i in range(44):
                a = np.radians(-152 + 304 * i / 43 + rng.normal(0, 1)); d = np.array([np.sin(a), -np.cos(a)]); n = np.array([-d[1], d[0]]); L = .47 * rng.uniform(.86, 1.03)
                c = np.array([.5, .55]); put([c, c + d * L * .55 + n * .017, c + d * L, c + d * L * .55 - n * .017], pal[rng.integers(3)] * rng.uniform(.8, 1.15))
    return T._card(draw)


def court_glass():
    img = np.full((N, N, 3), 150, float); return finish(img), None


def make(folder):
    s = lambda n, t, size=1.0, **k: {**T.save(folder, n, t, size), **k}
    B = [(224, 190, 150), (229, 196, 157), (219, 184, 143), (232, 201, 164), (225, 191, 152)]
    st = lambda c, sd: T.concrete(c, seed=sd, relief=.0008)
    M = dict(
        brick=s("brick", T.brick(B, (196, 178, 146), (226, 206, 168), seed=2, vary=.4), 1.6), brickband=s("brickband", T.brick([(208, 166, 126), (216, 176, 136)], (176, 156, 122), (220, 196, 150), seed=3, vary=.5), 1.6),
        redbrick=s("redbrick", T.brick([(150, 82, 62), (166, 92, 70), (138, 74, 58)], (160, 130, 112), (170, 120, 100), seed=5), 1.6),
        stucco=s("stucco", st((226, 196, 140), 31), 3), stuccolight=s("stuccolight", st((228, 206, 160), 32), 3), stuccoyellow=s("stuccoyellow", st((221, 180, 104), 33), 3),
        splitface=s("splitface", T.tiles((212, 184, 138), (188, 160, 118), across=2, courses=4, line=5, cloud=.05), .813), splitband=s("splitband", T.tiles((196, 160, 104), (170, 136, 88), across=2, courses=4, line=5, cloud=.06, seed=28), .813),
        wall=s("cmu", T.tiles((233, 224, 200), (219, 210, 186), across=2, courses=4, line=6, cloud=.004), .813), block=s("block", T.tiles((190, 188, 182), (165, 163, 157), across=2, courses=4, line=6), .813),
        roof=s("roof", seam_roof(), 1.63, rough=.45, metal=.15), membrane=s("membrane", T.concrete((226, 226, 222), seed=36), 6, rough=.8), gravelroof=s("gravelroof", T.asphalt((170, 168, 160), seed=37), 3),
        soffit=s("soffit", deck((226, 220, 204), 8), 1.2), deck=s("deck", deck(), 1.2), gymdeck=s("gymdeck", deck((224, 219, 202), 5), 1.2), tandeck=s("tandeck", deck((206, 170, 108), 5), 1.2),
        vct=s("vct", T.tiles((226, 223, 212), (206, 203, 192), across=4, courses=4, shift=0, line=2, cloud=.01), 1.22, rough=.22), vctnavy=s("vctnavy", T.tiles((52, 70, 108), (42, 58, 92), across=4, courses=4, shift=0, line=2, cloud=.02), 1.22, rough=.22), vctyellow=s("vctyellow", T.tiles((222, 196, 108), (204, 178, 94), across=4, courses=4, shift=0, line=2, cloud=.012), 1.22, rough=.22),
        acoustic=s("acoustic", acoustic(), 1.22), acousticblue=s("acousticblue", acoustic((70, 98, 158), 2, (120, 140, 180)), 1.22),
        quarry=s("quarry", T.tiles((146, 88, 68), (116, 94, 82), across=6, courses=6, shift=0, line=7, cloud=.05, spread=.03), .92, rough=.5), quarrygrey=s("quarrygrey", T.tiles((188, 184, 174), (150, 148, 142), across=12, courses=12, shift=0, line=6, cloud=.04), .61, rough=.5),
        tilewall=s("tilewall", T.tiles((236, 232, 218), (206, 202, 190), across=4, courses=8, line=4, cloud=.01), .813, rough=.3),
        maple=s("maple", T.planks([(214, 170, 108), (222, 180, 118), (206, 160, 98)], rows=16, length=2, contrast=.05), .92, rough=.28), stagefloor=s("stagefloor", T.planks([(58, 50, 44), (64, 55, 48)], rows=12, length=2, contrast=.06, seed=29), 1.4, rough=.5),
        carpet=s("carpet", T.weave((122, 126, 138), threads=96), .8), carpetblue=s("carpetblue", T.weave((70, 84, 118), threads=96, seed=18), .8), mat=s("mat", T.concrete((38, 84, 170), seed=39), 3, rough=.55), rubber=s("rubber", T.asphalt((74, 76, 82), seed=44), 1),
        oak=s("oak", T.wood((198, 142, 78), knots=0, contrast=.07), 1.2, rough=.45), oaklight=s("oaklight", T.wood((212, 172, 116), knots=0, contrast=.05, seed=19), 1.2, rough=.5),
        concrete=s("concrete", jointed((206, 201, 188), 1), 1.83), plaza=s("plaza", jointed((212, 206, 192), 1, .78, 14, 4), 3.05), sealed=s("sealed", T.concrete((168, 164, 156), seed=46), 3, rough=.4), sealedgrey=s("sealedgrey", T.concrete((140, 146, 156), seed=47), 3, rough=.4), curb=s("curb", T.concrete((200, 196, 186), seed=48), 2),
        asphalt=s("asphalt", T.asphalt((128, 128, 128)), 3), grass=s("grass", T.strokes([(130, 144, 84), (144, 152, 96), (118, 134, 74), (164, 160, 110)], count=26000, length=(14, 34), width=(1, 2), back=(104, 112, 66)), 1.6), field=s("field", T.strokes([(116, 144, 78), (128, 152, 84), (106, 134, 70)], count=26000, length=(12, 28), width=(1, 2), back=(94, 116, 62), seed=16), 1.6),
        mulch=s("mulch", T.strokes([(98, 66, 50), (120, 80, 60), (76, 52, 42)], count=9000, length=(24, 70), width=(4, 10), back=(52, 36, 30), seed=26, relief=.012), 1.2), clay=s("clay", T.concrete((196, 112, 66), seed=49), 3), track=s("track", T.asphalt((64, 92, 152), seed=50), 1), courtblue=s("courtblue", T.asphalt((66, 82, 158), seed=53), 2), courtgreen=s("courtgreen", T.asphalt((92, 148, 112), seed=54), 2), water=dict(color=(.05, .09, .1), rough=.1),
        bark=s("bark", T.bark((122, 106, 88)), 1), palmbark=s("palmbark", T.bark((178, 170, 154), seed=57), 1.4), crownshaft=dict(color=(.2, .32, .1)), leaf=s("leaf", T.leaves("oval", [(74, 98, 40), (92, 116, 50), (60, 84, 34)], count=34, length=.24), 1, cutout=True), leafbright=s("leafbright", T.leaves("oval", [(104, 134, 48), (124, 152, 62), (88, 118, 42)], count=30, length=.27, seed=15), 1, cutout=True), frond=s("frond", frond(), 1, cutout=True), fan=s("fan", frond("fan", ((104, 132, 76), (122, 148, 90), (140, 156, 98))), 1, cutout=True), blade=s("blade", T.blades([(150, 146, 100), (130, 134, 84), (168, 158, 112)]), 1, cutout=True), hedge=s("hedge", T.leaves("oval", [(58, 88, 40), (72, 102, 46), (48, 74, 34)], count=40, length=.2, seed=17), 1, cutout=True), undergrowth=dict(color=(.03, .05, .02)),
        mesh=s("mesh", chainlink(), .6, cutout=True, double=True), meshfar=dict(color=(.5, .52, .52)),
        pv=s("pv", T.solar(), 1), 
    )
    flat = lambda r, g, b, **k: dict(color=tuple(((c / 255 + .055) / 1.055) ** 2.4 for c in (r, g, b)), **k)
    M.update(
        fascia=flat(206, 208, 206, rough=.5, metal=.2), coping=flat(200, 186, 156), sill=flat(222, 206, 172), bronze=flat(58, 50, 44, rough=.5), bronzedoor=flat(74, 58, 48, rough=.6), whitetrim=flat(238, 236, 228, rough=.6), steel=flat(176, 178, 180, rough=.35, metal=.8), galv=flat(168, 172, 174, rough=.5, metal=.5), canopywhite=flat(222, 224, 222, rough=.5), polegrey=flat(120, 122, 122, rough=.6), poleblack=flat(44, 48, 50, rough=.6),
        glass=dict(color=(.75, .85, .88), alpha=.16, rough=.05), glassshelf=dict(color=(.6, .75, .72), alpha=.35, rough=.05), mirror=flat(168, 180, 184, rough=.1), glassdark=dict(color=(.12, .15, .17), alpha=.45, rough=.06), glassblind=dict(color=(.5, .62, .56), alpha=.62, rough=.12), glassdisplay=dict(color=(.02, .02, .025), rough=.15),
        navybase=flat(38, 46, 70), navyrail=flat(46, 60, 108, rough=.5), navystep=flat(44, 52, 78), navy=flat(54, 72, 132, rough=.6), blueaccent=flat(84, 128, 172), mustard=flat(186, 148, 62), blackbase=flat(30, 30, 32), quarrybase=flat(120, 66, 50), tilenavy=flat(60, 78, 116),
        oldasphalt=dict(M['asphalt'],tint=1) if 0 else flat(158, 155, 149), grassfar=flat(130, 142, 86), yellowwall=flat(214, 176, 52), pads=flat(222, 178, 40, rough=.6), bluepads=flat(34, 74, 160, rough=.6), panels=flat(38, 46, 78), maroon=flat(112, 48, 52), blackwall=flat(34, 33, 34), blackceil=flat(44, 42, 42), shell=flat(228, 224, 212), cap=flat(66, 62, 60), white=flat(240, 240, 238), linewhite=flat(236, 236, 232), lineyellow=flat(222, 190, 60), lineblue=flat(60, 100, 180), linenavy=flat(36, 46, 82), linegold=flat(226, 186, 60),
        rolldoor=flat(176, 180, 182), rollframe=flat(150, 154, 156), signplate=flat(40, 42, 50), black=flat(26, 26, 28, rough=.5), plasticblue=flat(44, 84, 158, rough=.5), plasticgrey=flat(130, 134, 140), tan=flat(206, 184, 148), laminate=flat(206, 196, 176, rough=.4), whiteboard=flat(246, 247, 248, rough=.2), cork=flat(178, 138, 92), red=flat(180, 40, 34), yellow=flat(232, 190, 40), blue=flat(40, 84, 170), teal=flat(50, 120, 126), purple=flat(86, 62, 118), brown=flat(120, 82, 58), porcelain=flat(244, 244, 240, rough=.15), books1=flat(120, 60, 50), books2=flat(60, 84, 120), books3=flat(150, 140, 110), epoxy=flat(38, 38, 42, rough=.35), scoreboard=flat(20, 24, 40), letters=flat(150, 150, 146, rough=.4, metal=.5), gold=flat(214, 164, 44), partition=flat(70, 84, 120), rust=flat(98, 56, 40), curtain=flat(70, 26, 34), astro=flat(60, 120, 60), solid=flat(170, 170, 168),
        troffer=dict(color=(1, .97, .9), glow=6), downlight=dict(color=(1, .93, .8), glow=14), houselight=dict(color=(1, .9, .74), glow=14), highbay=dict(color=(1, .96, .88), glow=22), exitsign=dict(color=(1, .08, .05), glow=.8), led=dict(color=(.05, .12, .7), glow=.8), stagelight=dict(color=(1, .9, .75), glow=30),
    )
    from . import scans
    if scans.ROOT.exists(): scans.materials(folder, M)  # scanned surfaces, when they have been fetched
    return M


def chainlink(n=6):
    big = 1024; img = np.zeros((big, big, 4), np.uint8); img[..., :3] = (176, 180, 180); s = big // n
    for k in range(-n, 2 * n):
        for a, b in (((k * s, 0), (k * s + big, big)), ((k * s, 0), (k * s - big, big))): cv2.line(img, a, b, (176, 180, 180, 255), 13, cv2.LINE_AA)
    return img, None
