"""Things attached to or between the buildings, and the fittings of special rooms."""
import numpy as np,shapely
from shapely.geometry import Polygon,Point,LineString,box as sb
from shapely.ops import unary_union
from campus import kit,sign
from campus.kit import box,bar,tube,lathe,place,turn
from campus.geom import UP,E,rect as R,Roof,hip
from campus.plan import rail_run,muntins,stairs
import bld
from bld import F1,F2,cA
X=E(1,0,0);Y=E(0,1,0)

def brickpier(x,y,z0,z1,w=.9,d=.9,cap='coping'):
    s=box('brick',(x-w/2,y-d/2,z0),(x+w/2,y+d/2,z1))+box('brickband',(x-w/2-.05,y-d/2-.05,z0),(x+w/2+.05,y+d/2+.05,z0+1.0))
    return s+box(cap,(x-w/2-.04,y-d/2-.04,z1),(x+w/2+.04,y+d/2+.04,z1+.08))

def historic(m):
    L='A|x'
    # pediment over the entrance, with a coping and a louvred vent
    P=[(-7.72,12.5),(4.58,12.5),(4.58,13.15),(3.3,13.35),(cA+.5,14.42),(cA,14.5),(cA-.5,14.42),(-6.4,13.35),(-7.72,13.15)]
    g=Polygon([(-a,b) for a,b in P]);m.face(L,'brick',g,(-1.12,0,0),-Y,UP,1.5);m.face(L,'brick',Polygon(P),(-.72,0,0),Y,UP,1.5)
    for a,b in zip(P[1:],P[2:]+P[:1]): 
        if a[1]>12.6 or b[1]>12.6: m.add(L,bar('coping',(-.92,a[0],a[1]),(-.92,b[0],b[1]),.5,.09))
    for i in range(9): m.add(L,box('bronze',(-1.15,cA-.42,12.75+i*.1),(-1.12,cA+.42,12.81+i*.1)))
    m.add(L,box('blackbase',(-1.13,cA-.42,12.72),(-1.12,cA+.42,13.66)))
    for y in np.arange(-7.4,4.4,.42): m.add(L,box('brickband',(-1.17,y,11.05),(-1.12,y+.2,11.2)))
    # brick surround of the front door, white inner frame
    for a in(-1.62,1.42): m.add(L,box('whitetrim',(-1.24,cA+a,0),(-1.1,cA+a+.2+.0,3.45)))
    m.add(L,box('whitetrim',(-1.24,cA-1.62,3.12),(-1.1,cA+1.62,3.45))+box('brickband',(-1.3,cA-2.05,4.18),(-1.12,cA+2.05,4.32)))
    for a in(-2.0,1.65): m.add(L,box('brick',(-1.26,cA+a,0),(-1.12,cA+a+.35,4.2)))
    m.add(L,box('brick',(-1.26,cA-1.65,3.45),(-1.12,cA+1.65,3.62)))
    for y in np.arange(cA-1.6,cA+1.6,.21): m.add(L,box('brickband',(-1.25,y,3.68),(-1.12,y+.1,4.12)))
    for w in(1.15,): 
        for s in(-1,1): m.add(L,box('white',(-1.12,cA+s*1.28-.13,F1),(-1.1,cA+s*1.28+.13,3.12)))
    sign.write(m,L,'letters','CHARLOTTE HIGH SCHOOL',(-1.16,cA,7.55),-Y,.44,'serif',.32)
    # end wings: a raised step in the parapet, and a framed panel in the brick
    for c in(cA-23.05,cA+23.05):
        q=Polygon([(-3.3,12.5),(3.3,12.5),(3.3,12.56),(1.5,12.6),(1.05,13.0),(.6,13.08),(-.6,13.08),(-1.05,13.0),(-1.5,12.6),(-3.3,12.56)])
        m.face(L,'brick',q,(-3.53,c,0),-Y,UP,2);m.face(L,'brick',q,(-3.13,c,0),Y,UP,2);m.add(L,bar('coping',(-3.33,c-.6,13.08),(-3.33,c+.6,13.08),.44,.08))
        for a,b in(((-2.75,4.15),(2.75,4.15)),((2.75,4.15),(2.75,10.9)),((2.75,10.9),(-2.75,10.9)),((-2.75,10.9),(-2.75,4.15))): m.add(L,bar('brickband',(-3.54,c+a[0],a[1]),(-3.54,c+b[0],b[1]),.05,.1) if a[1]==b[1] else box('brickband',(-3.565,c+a[0]-.05,min(a[1],b[1])),(-3.52,c+a[0]+.05,max(a[1],b[1]))))
    for y in(24.6,-27.75):  # white balustrades and the grille of the end porches
        for z in(5.0-1.0,8.85-1.0): m.add(L,rail_run([(11.3,y,z+.0),(13.55,y,z+.0)],'whitetrim',1.0,.14))
    for x in np.arange(11.45,13.5,.16): m.add(L,box('whitetrim',(x-.012,-27.98,.05),(x+.012,-27.95,3.0-abs(x-12.42)**2*.75)))
    for z in(.9,1.9): m.add(L,box('whitetrim',(11.3,-27.98,z),(13.55,-27.95,z+.03)))

def pvroof(m,L,poly,z,frame='canopywhite'):
    """solar panels on a tilted frame; z=(a,b,c) plane"""
    a,b,c=z;h=lambda x,y:a*x+b*y+c;x0,y0,x1,y1=poly.bounds
    for x in np.arange(x0,x1-.3,1.0):
        for y in np.arange(y0,y1-.5,1.66):
            v=E((x+.02,y+.02),(x+.98,y+.02),(x+.98,y+1.64),(x+.02,y+1.64));w=np.c_[v,h(v[:,0],v[:,1])];n=E(-a,-b,1)/np.sqrt(1+a*a+b*b);uv=E((0,0),(1,0),(1,1),(0,1));t=np.array([(0,1,2),(0,2,3)])
            m.add(L,[('pv',w,np.tile(n,(4,1)),uv,t),('pv',w-n*.04,np.tile(-n,(4,1)),uv,t[:,::-1])])
    for x in np.arange(x0,x1+.1,(x1-x0)/max(1,round((x1-x0)/1.95))): m.add(L,bar(frame,(x,y0,h(x,y0)-.1),(x,y1,h(x,y1)-.1),.06,.12))
    for y in np.arange(y0,y1+.1,(y1-y0)/max(1,round((y1-y0)/1.66))): m.add(L,bar(frame,(x0,y,h(x0,y)-.16),(x1,y,h(x1,y)-.16),.06,.12))
    for p,q in(((x0,y0),(x1,y0)),((x1,y0),(x1,y1)),((x1,y1),(x0,y1)),((x0,y1),(x0,y0))): m.add(L,bar(frame,(*p,h(*p)-.06),(*q,h(*q)-.06),.06,.24))

def bridge(m):
    L='BR|x';D=F2-.02
    deck=unary_union([R(1.55,24.93,7.15,78.8),R(-.9,45.4,9.9,59.0),R(7.0,24.93,14.2,27.2)])
    m.slab(L,'concrete',deck,D-.35,D,side='stucco')
    # stucco spandrel beams with an upstand, then the rail
    ring=[((1.55,24.93),(1.55,45.4)),((1.55,45.4),(-.9,45.4)),((-.9,45.4),(-.9,59)),((-.9,59),(1.55,59)),((1.55,59),(1.55,78.8)),((7.15,78.8),(7.15,59)),((7.15,59),(9.9,59)),((9.9,59),(9.9,56.4)),((9.9,54.0),(9.9,50.6)),((9.9,48.2),(9.9,45.4)),((9.9,45.4),(7.15,45.4)),((7.15,45.4),(7.15,27.2)),((7.15,27.2),(14.2,27.2)),((14.2,27.2),(14.2,24.93))]
    for a,b in ring: m.add(L,bar('stucco',(*a,D-.45),(*b,D-.45),.3,1.4)+rail_run([(*a,D+.22),(*b,D+.22)],'bronze',.88,.125))
    for a,b in(((9.9,56.4),(9.9,54)),((9.9,50.6),(9.9,48.2))): m.add(L,bar('stucco',(*a,D-.6),(*b,D-.6),.3,1.1))
    piers=[26.0,31.4,36.9,42.2,48.4,59.6-.2,63.9,69.1,74.4,78.2]
    for y in piers:
        for x in((1.55,7.15) if not 45<y<59.5 else(-.9,9.9)): m.add(L,brickpier(x,y,0,D+.95))
    for x in(1.55,7.15):
        for y in(45.4,59.0): m.add(L,brickpier(x,y,0,D-.4,cap='brick'))
    for y in(45.4,): 
        for x in(-.9,9.9): m.add(L,brickpier(x,y,0,D+.95))
    # solar panel roofs on steel posts
    for y0,y1 in((25.6,45.4),(60.8,79.0)):
        x1=7.3;pvroof(m,L,R(1.35,y0,x1,y1),(.084,0,7.37))
        for y in[p for p in piers if y0-.5<p<y1+.5]:
            for x in(1.75,6.95): m.add(L,box('canopywhite',(x-.08,y-.08,D+.95),(x+.08,y+.08,.084*x+7.15)))
            m.add(L,bar('canopywhite',(1.4,y,.084*1.4+7.12),(7.2,y,.084*7.2+7.12),.12,.2))
    pvroof(m,L,R(7.3,25.6,10.1,31.6),(.084,0,7.37))
    # hip pavilion with brown steel
    r=Roof(hip(-2.95,43.0,12.1,61.05,7.98,.3345));r.build(m,'BR|r',under='tandeck',thick=.16)
    h=lambda x,y:float(r.height(x,y)[0])-.35
    for x in(-.9,4.5,9.9):
        for y in(45.4,52.2,59.0):
            if x==4.5 and y==52.2: continue
            m.add(L,box('rust',(x-.09,y-.09,D+.95),(x+.09,y+.09,min(8.3,h(x,y)))))
    for y in(45.4,52.2,59): m.add(L,bar('rust',(-1,y,7.95),(10,y,7.95),.14,.28)+bar('rust',(-2.6,y,min(7.78,h(-2.6,y))),(4.5,y,h(4.5,y)-.05),.12,.2)+bar('rust',(11.8,y,min(7.78,h(11.8,y))),(4.5,y,h(4.5,y)-.05),.12,.2))
    for x in(-.9,9.9): m.add(L,bar('rust',(x,45.3,7.95),(x,59.1,7.95),.14,.28))
    for a in((-2.8,43.1),(12,43.1),(-2.8,60.9),(12,60.9)): m.add(L,bar('rust',(*a,7.6),(4.58,52.0,10.04),.12,.22))
    for x in(1.8,7.2): m.put(L,'downlight',x,52,7.9)
    # two stair flights down to the courtyard
    for yc in(55.2,49.4):
        n=25;g=.285
        for i in range(n):
            z=D-(i+1)*D/n;x=9.95+i*g;m.add(L,box('concrete',(x,yc-1.1,z-.16),(x+g+.03,yc+1.1,z)))
        for y in(yc-1.1,yc+1.1): m.add(L,bar('stucco',(9.9,y,D-.42),(9.95+n*g,y,-.1),.14,.42)+rail_run([(9.95,y,D-.05),(9.95+n*g,y,.0)],'bronze',.95,.125))
    # picket gates under the bridge on the street side
    for y0,y1 in zip([26.5,31.9,37.4,42.7,45.9,59.9,64.4,69.6],[30.9,36.4,41.7,45.0,58.6,63.4,68.6,73.9]): m.add(L,rail_run([(1.55 if y0<45 or y0>59 else -.9,y0,0),(1.55 if y0<45 or y0>59 else -.9,y1,0)],'bronze',2.1,.125,2.2,.02))
    m.rooms.append(dict(b='BR',level=2,name='Bridge, upper deck',kind='deck',z=round(D,2),h=3,est=False,at=[4.3,40],box=[1.6,25,7.1,78.8]));m.rooms.append(dict(b='BR',level=2,name='Bridge pavilion',kind='deck',z=round(D,2),h=3,est=False,at=[4.3,52],box=[-.8,45.5,9.8,58.9]))
    for yc in(55.2,49.4): m.rooms.append(dict(b='BR',level=1,name='Bridge stair',kind='ramp',z=0,h=3,est=False,at=[16,yc],box=[9.9,yc-1.1,17.1,yc+1.1],ramp=[9.95,round(D,2),17.08,0]))
    for y in(38.6,65.4):  # courtyard shade canopies
        z=(0,.12 if y<50 else -.12,3.3+(-.12*(y-3) if y<50 else .12*(y+3)));pvroof(m,L,R(25.0,y-3.0,31.9,y+3.0),z)
        for x in(26.6,30.3):
            for yy in(y-1.6,y+1.6): m.add(L,box('canopywhite',(x-.11,yy-.11,0),(x+.11,yy+.11,z[1]*yy+z[2]-.2)))
        for yy in(y-1.6,y+1.6): m.add(L,bar('canopywhite',(25.2,yy,z[1]*yy+z[2]-.32),(31.7,yy,z[1]*yy+z[2]-.32),.14,.26))

def strip(path,w,off=0):
    return LineString(path).offset_curve(off).buffer(w/2,cap_style=2) if off else LineString(path).buffer(w/2,cap_style=2)

def canopies(m):
    L='CP|x'
    def slab(p,z,t=.16): m.slab(L,'canopywhite',p,z-t,z,res=4)
    def posts(line,step,z,s=.1,mat='canopywhite'):
        for d in np.arange(step/2,line.length,step): p=line.interpolate(d);m.add(L,box(mat,(p.x-s/2,p.y-s/2,0),(p.x+s/2,p.y+s/2,z)))
    # the curved double canopy of the bus loop
    c=[(-2.4,-79),(-1.4,-73),(1.0,-67),(5,-60.5),(10,-55.8),(17,-51.8),(25,-49.2),(33,-48.2),(41,-48.2),(49,-48.6),(57,-49.4),(65,-50.6),(73,-51.9),(81,-53.6),(89,-55.9),(97,-58.6),(105,-61.7),(113,-65.1),(121,-69),(127,-74),(130,-79),(131.2,-85)]
    from scipy.interpolate import splprep,splev
    tck,_=splprep(np.array(c).T,s=2);c=np.array(splev(np.linspace(0,1,70),tck)).T
    a=LineString(c);lo=a.offset_curve(1.35);hi=a.offset_curve(-1.15)
    slab(lo.buffer(1.35,cap_style=2),2.99);slab(hi.buffer(1.3,cap_style=2),4.07)
    posts(lo,4.8,2.85);posts(hi,4.8,3.95)
    for d in np.arange(2.4,hi.length,4.8):
        p,q=hi.interpolate(d),hi.interpolate(d+.1);n=E(-(q.y-p.y),q.x-p.x)/.1;m.add(L,bar('canopywhite',(p.x-n[0]*1.2,p.y-n[1]*1.2,3.85),(p.x+n[0]*1.2,p.y+n[1]*1.2,3.85),.1,.14))
    for p,z in((R(24.9,-49.5,27.8,-13.4),2.99),(R(72.0,-52.2,74.9,-14.9),2.99),(R(63.3,-17.6,82.7,-14.9),3.2)): slab(p,z);b=p.bounds;[posts(LineString([(x,b[1]),(x,b[3])]),4.6,z-.12) for x in(b[0]+.25,b[2]-.25)] if b[3]-b[1]>5 else posts(LineString([(b[0],b[1]+.2),(b[2],b[1]+.2)]),4.6,z-.12)
    slab(R(82.7,-23.5,83.6,-14),3.2) if 0 else None
    # long canopy south of the gyms
    s=R(130.4,-64.1,253.7,-57.75);slab(s,4.52,.3);posts(LineString([(131,-63.6),(253.2,-63.6)]),5.1,4.25,.16);posts(LineString([(213,-58.3),(253.2,-58.3)]),5.1,4.25,.16)
    slab(R(113.6,-23.8,129,-20.3),5.0,.2) if 0 else None;posts(LineString([(111.5,-23.4),(142.5,-23.4)]),5.2,4.95,.2)
    # covered walk from the south canopy to the entrance, as in the drone photograph
    slab(R(134.4-6,-58,135.0,-23.8),3.6,.18);[posts(LineString([(x,-57),(x,-24.4)]),4.8,3.5,.12) for x in(128.8,)]
    # courtyard entrance canopy of B
    slab(R(66.8,70.2,80.2,73.1),4.68,.22);m.add(L,sum((bar('canopywhite',(x,70.5,4.65),(x,73.05,5.9),.05) for x in(68,73.5,79)),[]))
    # arts center: entry portico, side canopies, link to the hangar
    arc=bld.arc;band=Polygon([*arc(50.9,-13.0,13.0),*arc(50.3,13.0,-13.0)]);m.slab(L,'stucco',band,3.5,4.95,res=2);m.slab(L,'membrane',Polygon([*arc(50.4,-13,13),*arc(47.7,13,-13)]),4.5,4.65,res=3)
    for a_ in(-12.4,-6.6,6.6,12.4): p=arc(50.6,a_,a_,1)[0];m.add(L,place(box('splitface',(-.65,-.42,0),(.65,.42,3.5)),(*p,0),-a_))
    front=Polygon([*arc(54.6,-7.6,7.6),*arc(54.2,7.6,-7.6)]);m.slab(L,'stucco',front,2.6,3.6,res=2)
    for a_ in(-7.4,7.4): p=arc(54.4,a_,a_,1)[0];m.add(L,box('splitface',(p[0]-.4,p[1]-.4,0),(p[0]+.4,p[1]+.4,3.6)))
    for i in range(3): x=160.7+i*4.2;m.slab(L,'canopywhite',R(x-1.7,166,x+1.7,171.6),3.05,3.2);m.add(L,sum((box('canopywhite',(x+dx-.06,171.2-.06,0),(x+dx+.06,171.2+.06,3.05)) for dx in(-1.5,1.5)),[]))
    w=unary_union([R(132.5,129,135.9,155),R(132.5,150.9,144.9,155)]);slab(w,3.25);posts(LineString([(132.8,130),(132.8,154.7),(144.5,154.7)]),4.6,3.1)
    slab(R(184.6,150.9,193.5,154.4),3.25);v=unary_union([R(193.6,151,196.5,169.6),R(193.6,166.3,279,169.6)]);slab(v,3.6,.25)
    posts(LineString([(193.9,152),(193.9,169.3),(279,169.3)]),6.1,3.4,.14);posts(LineString([(196.3,152),(196.3,166.6),(279,166.6)]),6.1,3.4,.14)
    slab(R(207.9,168,214.6,172.5),4.6,.2)
    # service gable by the kitchen
    r=Roof((R(176.3,70.6,184.4,82.2),[(0,.4985,-30.4),(0,-.5,45.55)]));r.build(m,'CP|r',thick=.12);[m.add(L,box('canopywhite',(x-.1,y-.1,0),(x+.1,y+.1,float(r.height(x,y)[0])-.1))) for x in(177,183.7) for y in(71.6,81.2)]
    # yard walls: chiller enclosure, service court of B, garden wall
    for a,b in(((250.9,57),(250.9,36.1)),((250.9,36.1),(266.2,36.1)),((266.2,36.1),(266.2,57))): m.add(L,bar('splitface',(*a,1.8),(*b,1.8),.25,3.6)+bar('coping',(*a,3.63),(*b,3.63),.32,.08))
    cool=box('galv',(0,0,.6),(5.2,3.9,4.4))+box('polegrey',(0,0,0),(5.2,3.9,.6))+place(lathe('poleblack',[(1.6,4.4),(1.65,5.1),(1.5,5.1),(1.45,4.6),(0,4.6)],24),(2.6,1.95,0))
    for i in range(3): m.add(L,place(cool,(256.2,44.6+i*4.0,0)))
    m.add(L,box('galv',(254,37.6,0),(261.5,40.2,2.6)))
    th=np.linspace(60,300,26);yard=[(46.4+15.9*np.cos(np.radians(t)),127.9+17.5*np.sin(np.radians(t))) for t in th if 95<t<265]
    for a,b in zip(yard[:-1],yard[1:]): m.add(L,bar('splitface',(*a,1.2),(*b,1.2),.22,2.4)+bar('coping',(*a,2.43),(*b,2.43),.3,.08))
    g=np.array(splev(np.linspace(0,1,40),splprep(np.array([(94.4,139.7),(101,139.6),(107,138),(112,134.6),(116,131.3),(121,128.7),(126,127.6),(129.8,127.4)]).T,s=.3)[0])).T
    for a,b in zip(g[:-1],g[1:]): m.add(L,bar('splitface',(*a,.75),(*b,.75),.22,1.5)+bar('coping',(*a,1.53),(*b,1.53),.3,.07))
    # rooftop units on the flat roofs, from the 2026 aerial
    for x,y,z in((206,47.5-20,5.12),(151,81,5.07),(170,64,5.07),(150,-6,5.12),(156,6,5.12),(175,14,5.12),(170,97,7.27),(163,104,7.27),(188,125,7.27),(141,140,7.27),(185,40,6.07),(168,35,6.07),(155,52,6.07)): m.put('CP|r','rooftop',x,y,z)

def stadium(m):
    L='ST|x'
    def stand(x0,z0,x1,z1,y0,y1,rows,front):
        s=np.sign(x1-x0);g=(x1-x0)/rows;h=(z1-z0)/rows
        for i in range(rows):
            x=x0+i*g;z=z0+i*h
            m.add(L,box('galv',(min(x,x+g),y0,z-.08),(max(x,x+g),y1,z-.03))+box('steel',(min(x+g*.55,x+g),y0,z+.38),(max(x+g*.55,x+g),y1,z+.43))+box('galv',(x+g*.98-.01,y0,z-.05),(x+g*.98+.01,y1,z+h-.05)))
        for y in np.arange(y0,y1+.1,(y1-y0)/round((y1-y0)/9)):
            for i in range(0,rows+1,4): x=x0+i*g;z=z0+i*h;m.add(L,box('galv',(x-.08,y-.08,0),(x+.08,y+.08,max(.2,z-.1))))
            m.add(L,bar('galv',(x0,y,z0-.25),(x1,y,z1-.25),.1,.22))
        for y in(y0,y1): m.add(L,rail_run([(x0,y,z0),(x1,y,z1+.0)],'galv',1.1,.14,2,.014))
        m.add(L,rail_run([(x1,y0,z1),(x1,y1,z1)],'galv',1.1,.14,2.4,.014))
        f0=x0-s*1.9;m.slab(L,'galv',sb(min(f0,x0),y0,max(f0,x0),y1),z0-.14,z0-.05)
        for a,b in front: m.add(L,rail_run([(f0,a,z0-.05),(f0,b,z0-.05)],'galv',1.05,.14,2.4,.014))
        for y in np.arange(y0+.3,y1,4): m.add(L,box('galv',(f0-.05,y,0),(f0+.05,y+.1,z0-.1)))
        for y in(y0+.0,y1-1.6): m.add(L,sum((box('galv',(f0-s*(1+k)*.29-.15,y,z0-(k+1)*.19-.05),(f0-s*(1+k)*.29+.15,y+1.6,z0-(k+1)*.19)) for k in range(int(z0/.19))),[]))
    stand(336.9,1.45,324.0,7.75,-96.8,-34.6,22,((-94,-75),(-73,-59.5),(-57.5,-37)))
    stand(435.9,1.4,446.9,6.6,-82.0,-49.8,18,((-80,-68),(-66,-52)))
    # stucco bays under the home stand
    m.add(L,sum((box('stucco',(322.0,y,0),(323.2,y+9.4,5.6))+box('coping',(321.9,y-.05,5.6),(323.3,y+9.45,5.72))+box('bronzedoor',(321.97,y+3.6,0),(322.02,y+5.4,2.2))+box('splitband',(321.95,y,0),(323.2,y+9.4,.8)) for y in(-96.4,-85.8,-55.6,-45.0)),[]))
    m.add(L,box('stucco',(319.7,-73.1,0),(324.8,-58.9,7.4)));m.add(L,box('stucco',(320.6,-69.4,12.3),(324.9,-62.3,14.0))+box('coping',(320.5,-69.5,14.0),(325,-62.2,14.12)))
    sign.write(m,L,'navy','CHARLOTTE HIGH SCHOOL',(319.56,-66,6.35),-Y,.62,'sans',.12);sign.write(m,L,'navy','TARPON STADIUM',(319.56,-66,5.2),-Y,.62,'sans',.12);sign.fish(m,L,(319.55,-66,3.6),-Y,1.0,back='navy')
    # ticket gate
    c,s_=np.cos(np.radians(-47)),np.sin(np.radians(-47));r=Roof((Polygon([(297.3+c*a-s_*b,-73.4+s_*a+c*b) for a,b in((-5.0,-3.6),(5.0,-3.6),(5.0,3.6),(-5.0,3.6))]),[(.338,-.3661,-121.85),(-.3403,.3623,133.3)]));r.build(m,'ST|r',thick=.18)
    tk=box('stucco',(-1.9,-1.4,0),(1.9,1.4,3.2))+box('splitband',(-1.95,-1.45,0),(1.95,1.45,.9))+box('glassdisplay',(-1.2,-1.42,1.1),(-.3,-1.4,2.0))+box('glassdisplay',(.3,-1.42,1.1),(1.2,-1.4,2.0))
    m.add(L,place(tk,(297.3,-73.4,0),45)+sum((place(brickpier(a,b,0,3.4,.6,.6),(297.3,-73.4,0),-47) for a in(-4.4,4.4) for b in(-3,3)),[]))
    # patio awning of the fieldhouse
    aw=Polygon([(366.2,-150.6),*[(x,-157.0+((x-387.9)/21.6)**2*5.6) for x in np.linspace(370,406,13)],(409.4,-150.6),(409.4,-161.2),(366.2,-161.2)]);m.slab(L,'canopywhite',aw,3.68,3.9,res=4)
    for x in(367,376,384,392,400,408.6): m.add(L,box('stucco',(x-.35,-157.8+((x-387.9)/21.6)**2*5.2,0),(x+.35,-157.1+((x-387.9)/21.6)**2*5.2,3.7)))
    # goal posts, scoreboard, track fittings
    for y,d in((-9.9,1),(-119.7,-1)):
        m.add(L,tube('yellow',[(385.9,y+d*1.9,0),(385.9,y+d*1.9,2.4),(385.9,y+d*1.2,3.05),(385.9,y,3.05)],.08,8)+tube('yellow',[(383.05,y,3.05),(388.75,y,3.05)],.05,8)+sum((tube('yellow',[(x,y,3.05),(x,y,9.2)],.04,8) for x in(383.05,388.75)),[]))
    def board(p,q,z0,z1):
        p,q=E(*p),E(*q);u=(q-p)/np.linalg.norm(q-p);L_=np.linalg.norm(q-p);h=np.degrees(np.arctan2(u[1],u[0]))
        s=box('navy',(0,-.2,z0),(L_,.2,z1))+box('scoreboard',(.2,-.23,z0+.2),(L_-.2,-.2,z1-1.1))+box('white',(.2,-.23,z1-1.0),(L_-.2,-.2,z1-.2))+box('galv',(L_*.2,.0,0),(L_*.2+.3,.3,z0))+box('galv',(L_*.8-.3,0,0),(L_*.8,.3,z0))
        for i in range(2): s+=box('exitsign',(.8+i*(L_-3),-.24,z0+1),(2.0+i*(L_-3),-.23,z0+1.7))
        m.add(L,place(s,(*p,0),h))
    board((389,9.4),(396.6,7.3),2.6,6.4);board((412.8,-124),(405.8,-128.6),2.6,6.4)
    # campus monuments: pylon sign, corner sign with the message board, marker, arts center sign
    s=box('brickband',(-1.5,-1.5,0),(1.5,1.5,.35))+box('blue',(-.75,-.2,.35),(.75,.2,2.5))+box('blue',(-1.95,-.25,2.45),(1.95,.25,4.85))+box('white',(-1.8,-.27,2.6),(1.8,.27,4.7));m.add(L,place(s,(-30.6,-62.2,0),0))
    for d,u in((-1,X),(1,-X)): sign.write(m,L,'navy','CHARLOTTE',(-30.6,-62.2+d*.285,3.95),u,.44,'slab',.06);sign.write(m,L,'navy','HIGH SCHOOL',(-30.6,-62.2+d*.285,3.45),u,.3,'sans',.05);sign.write(m,L,'rust','Home of the Fighting Tarpons!',(-30.6,-62.2+d*.285,2.86),u,.22,'script')
    a=[(-28.4,283.8),(-27.6,287.2),(-25.4,290.4),(-22.2,292.6),(-18.6,293.3)];a=np.array(splev_(a));
    for p,q in zip(a[:-1],a[1:]): m.add(L,bar('brick',(*p,.6),(*q,.6),.4,1.25)+bar('coping',(*p,1.32),(*q,1.32),.5,.2))
    m.add(L,place(box('brick',(-1,-.6,0),(1,.6,4.0))+box('coping',(-1.1,-.7,4.0),(1.1,.7,4.2))+box('black',(-.8,-.66,2.8),(.8,-.6,3.7))+box('led',(-.72,-.67,2.88),(.72,-.66,3.62))+box('black',(-.8,.6,2.8),(.8,.66,3.7))+box('led',(-.72,.66,2.88),(.72,.67,3.62)),(-28.6,282.6,0),55))
    d=E(np.cos(np.radians(55)),np.sin(np.radians(55)),0);sign.fish(m,L,(*(E(-28.6,282.6)-E(-d[1],d[0])*.63),1.7),d,.75,back='navy')
    o=a[len(a)//2];sign.write(m,L,'letters','CHARLOTTE HIGH SCHOOL',(o[0]-.62,o[1]+.62-.15,.5),E(.72,.69,0)*-1*-1,.4,'serif',.2) if 0 else None
    m.add(L,box('brick',(-23.6,5.7,0),(-23.0,6.3,1.0))+place(box('bronze',(-.35,-.26,0),(.35,.26,.05)),(-23.3,6,1.05),90,tilt=turn(20,'x')))
    q=[(160.2+3.6*np.cos(t)*1.35+1.2,195.4+3.0*np.sin(t)) for t in np.linspace(2.75,.55,14)]
    for p,k in zip(q[:-1],q[1:]): m.add(L,bar('splitface',(*p,.65),(*k,.65),.4,1.3)+bar('coping',(*p,1.34),(*k,1.34),.5,.1))

def splev_(p,n=18):
    from scipy.interpolate import splprep,splev
    return np.array(splev(np.linspace(0,1,n),splprep(np.array(p).T,s=0,k=3)[0])).T

def line(m,L,pts,w=.05,mat='black',z=F1+.004,closed=False):
    g=LineString(list(pts)+([pts[0]] if closed else [])).buffer(w/2,cap_style=2,join_style=2);m.flat(L,mat,g,z,res=3)

def bball(m,L,cx,cy,long=25.6,wide=15.24,ax='x',z=F1+.004,mat='linenavy',hoops=True,kind='hoop',key='linenavy'):
    f=(lambda x,y:(cx+x,cy+y)) if ax=='x' else (lambda x,y:(cx-y,cy+x));T=lambda ps:[f(*p) for p in ps];a,b=long/2,wide/2
    line(m,L,T([(-a,-b),(a,-b),(a,b),(-a,b)]),.05,mat,z,True);line(m,L,T([(0,-b),(0,b)]),.05,mat,z);c=lambda x,y,r,t0=0,t1=360:T([(x+r*np.cos(np.radians(t)),y+r*np.sin(np.radians(t))) for t in np.linspace(t0,t1,40)])
    line(m,L,c(0,0,1.83),.05,mat,z)
    for s in(-1,1):
        if key: m.flat(L,key,Polygon(T([(s*a,-1.83),(s*(a-5.8),-1.83),(s*(a-5.8),1.83),(s*a,1.83)])),z-.001,res=2)
        line(m,L,c(s*(a-5.8),0,1.83,90 if s>0 else -90,270 if s>0 else 90),.05,mat,z);line(m,L,c(s*(a-1.6),0,6.02,90 if s>0 else -90,270 if s>0 else 90),.05,mat,z)
        for y in(-6.02,6.02): line(m,L,T([(s*a,y),(s*(a-1.6),y)]),.05,mat,z)
        if hoops: x,y=f(s*(a-1.6),0);h=(0 if s>0 else 180)+(0 if ax=='x' else 90);m.put(L,kind,x,y,0 if kind!='hoop' else F1,h)

def gyms(m):
    L='G|1';z=F1;top=bld.rg1.height;cx,cy=187.1,-34.75
    bball(m,L,cx,cy);sign.fish(m,L,(cx,cy,z+.006),X,1.25,up=Y,back='linenavy')
    m.flat(L,'linenavy',R(cx-14.2,cy-9,cx+14.2,cy+9).difference(R(cx-12.8,cy-7.62,cx+12.8,cy+7.62)),z+.003,res=3)
    for x in(cx-6.8,cx+6.8): bball(m,L,x,cy,15.2,12.4,'y',z+.003,'lineyellow',True,key=None)
    roofz=lambda x:float(top(x,cy)[0])-1.0
    for x in(cx-12.8+1.6,cx+12.8-1.6): 
        s=1 if x>cx else -1
        for y in(-.6,.6): m.add(L,tube('poleblack',[(x+s*.4,cy+y,3.9),(x-s*1.6,cy+y,roofz(x-s*1.6))],.035,6)+tube('poleblack',[(x+s*.4,cy+y,3.9),(x+s*1.2,cy+y,roofz(x+s*1.2))],.03,6))
    # steel frames and lights
    for x in np.arange(166,210,7.2):
        zt=roofz(x);m.add(L,bar('white',(x,-50.3,zt-.35),(x,-19.2,zt-.35),.18,.55)+bar('white',(x,-50.3,zt-1.1),(x,-19.2,zt-1.1),.12,.12));[m.add(L,bar('white',(x,y,zt-.5),(x,y+1.5,zt-1.1),.05)+bar('white',(x,y+1.5,zt-1.1),(x,y+3,zt-.5),.05)) for y in np.arange(-50,-20,3)]
        for y in np.arange(-47,-20,5.4): m.put(L,'highbay',x+3.6 if x<207 else x+1.5,y,zt-.4)
    # bleachers on the north and south sides, pads, sound panels, scoreboards
    for y,s in((-50.2,1),(-19.3,-1)):
        for x0 in(170.5,182.4,194.3):
            for i in range(6): a=y+s*(3.9-i*.65);m.add(L,box('navy',(x0,min(a,a-s*.28),z+.32+i*.29),(x0+11,max(a,a-s*.28),z+.4+i*.29))+box('polegrey',(x0,min(a-s*.28,a-s*.65),z+.1+i*.29),(x0+11,max(a-s*.28,a-s*.65),z+.14+i*.29))+box('navy',(x0,min(a,a-s*.03),z),(x0+11,max(a,a-s*.03),z+.32+i*.29)))
        for x in np.arange(166,209,2.7): h=min(6.9,roofz(x)-1.0);m.add(L,box('panels',(x,min(y,y+s*.06),4.4),(x+2.4,max(y,y+s*.06),max(5.2,h))))
    for x,s in((162.32,1),(211.88,-1)):
        m.add(L,box('pads',(min(x,x+s*.06),cy-6.5,.12),(max(x,x+s*.06),cy+6.5,2.0)))
        for y in np.arange(-49,-20,2.7): m.add(L,box('panels',(min(x,x+s*.06),y,3.9),(max(x,x+s*.06),y+2.4,6.2))) if abs(y+1.2-cy)>3.2 else None
        m.add(L,box('scoreboard',(min(x,x+s*.2),-24.6,3.2),(max(x,x+s*.2),-21.4,5.2)));u=Y*(-s) if s>0 else Y
        from shapely import affinity
        m.face(L,'linenavy',Point(0,0).buffer(1.5,24),(x+s*.07,cy,5.3),-Y if s>0 else Y,UP,None) if 0 else m.face(L,'linenavy',Point(0,0).buffer(1.5,24),(x+s*.07,cy,5.3),Y if s>0 else -Y,UP,None)
        sign.fish(m,L,(x+s*.09,cy,5.3),Y if s>0 else -Y,1.05)
    L='AG|1';bball(m,L,148.6,-38.2,25.6,15.24,'y')
    for x in(139,144,153,158):
        for y in np.arange(-54,-20,5.6): m.put(L,'highbay',x,y,float(bld.rg2.height(x,y)[0])-.95)
    m.add(L,box('pads',(142,-57.3,.12),(155,-57.24,2.0))+box('pads',(142,-19.26,.12),(155,-19.2,2.0)))
    L='W|1'
    for x in(167.5,174.1,180.7):
        for y in(-13.8,-7.8,-1.8):
            for r in(2.9,.6): line(m,L,[(x+r*np.cos(t),y+r*np.sin(t)) for t in np.linspace(0,6.284,48)],.06,'lineyellow')
    # wrestling mat border and logo
    line(m,L,[(162.7,-18.2),(185.5,-18.2),(185.5,2.6),(162.7,2.6)],.12,'lineyellow',closed=True)
    # exterior courts on the slab east of the gyms
    for cx in(222,240.5):
        for cy in(-44,-22,-1,14): bball(m,'CP|x',cx,cy,15.2,13,'x',.05,'linewhite',True,'pole_hoop',None) if cy<10 else None
    sign.fish(m,'G|x',(187.5,-57.64,8.75),X,1.35,back='navy')

def theatre(m):
    L='T2|1';cx,cy=164.9,110.0;D=bld.drum.buffer(-.3,join_style=2);z0,z1=-1.2,F1+.02
    h=lambda x,y:np.clip(z1-(z1-z0)*np.clip((38.5-np.hypot(x-cx,y-cy))/23.5,0,1),z0,z1)
    m.flat(L,'carpet',D,0,res=1.2,dz=h)
    rs=np.arange(16.2,38.2,.96);k=0
    for r in rs:
        for a in np.arange(-62,62,np.degrees(.56/r)):
            x,y=cx+r*np.sin(np.radians(a)),cy+r*np.cos(np.radians(a))
            if abs(abs(x-cx)-4.6)<.6 or not D.buffer(-1.5).contains(Point(x,y)): continue
            if r>30.5 and 31.8<r<33.6: continue
            m.put(L,f'seat{(int(x*3.1)+int(y*2.3)*7)%7%4}',x,y,float(h(x,y)),-a+180);k+=1
    m.seats=k
    # faceted side walls, control booth, ceiling clouds
    for s in(-1,1):
        for i in range(5):
            y=124.6+i*4.6;x=cx+s*13.55;p=[(x,y),(x,y+4.4),(x-s*1.25,y+4.2)];g=Polygon(p);m.slab(L,'maroon',g if g.exterior.is_ccw else Polygon(p[::-1]),z0,7.4-.0*i)
    m.add(L,box('blackwall',(cx-4,150.6,2.75),(cx+4,153.0,5.6))+box('glassdisplay',(cx-3.5,150.57,3.5),(cx+3.5,150.6,5.0)))
    for y,z in((127,8.6),(133,9.2),(139,9.4),(145,9.2)): m.add(L,place(box('shell',(-8,-1.9,0),(8,1.9,.12)),(cx,y,z),tilt=turn(8 if y<135 else 2,'x')))
    for y,z in((127,8.6),(133,9.2),(139,9.4),(145,9.2)):
        for x in(-6.4,-3.2,0,3.2,6.4): m.put(L,'houselight',cx+x,y+1.1,z-.0-(.17 if y<135 else .05))
    for x in np.arange(153.5,178,4.1):
        for y in np.arange(125,150,4.6): 
            if D.buffer(-1).contains(Point(x,y)): m.put(L,'downlight',x,y,9.35 if abs(x-cx)<8.2 and 0 else 11.5)
    S='T1|1';m.add(S,sum((box('shell',(cx-7.6+i*3.04+.02,111.2+abs(i-2)*.25,F1),(cx-7.6+(i+1)*3.04-.02,111.35+abs(i-2)*.25,6.2)) for i in range(5)),[]))
    for s in(-1,1): m.add(S,place(box('shell',(-2.4,-.08,0),(2.4,.08,6.2)),(cx+s*8.6,114.6,F1),s*62)+box('curtain',(cx+s*7.6-.9 if s>0 else cx-7.6-.1,121.1,F1),(cx+s*7.6+.1 if s>0 else cx-7.6+.9,121.3,6.6)))
    m.add(S,box('curtain',(cx-7.7,121.1,5.7),(cx+7.7,121.25,6.7))+box('shell',(cx-7.4,112,6.1),(cx+7.4,116.5,6.2)))
    for y in(113.5,116.5,119.5): m.add(S,bar('polegrey',(cx-9,y,8.6),(cx+9,y,8.6),.06));[m.put(S,'downlight',x,y,8.4) for x in np.arange(cx-7,cx+8,2.4)]
    m.put(S,'piano',cx+5,117,F1,20)
    # painted bleachers in the commons are temporary and are left out
    sign.write(m,'B|1','bronze','The Blackwell Artman Media Center',(73.5,97.0,2.95),X,.2,'slab',.03)

def fittings(m):
    """fountains, extinguishers, exit signs, bins and benches in the halls"""
    for r in list(m.rooms):
        if r['kind'] in('hall',) and r['b'] not in('BR',) and r['box'][2]-r['box'][0]>5:
            x0,y0,x1,y1=r['box'];L=f"{r['b']}|{r['level']}"
            if x1-x0>y1-y0 and y1-y0<5: m.put(L,'exit',x0+1.2,(y0+y1)/2,r['z']+r['h'],90);m.put(L,'exit',x1-1.2,(y0+y1)/2,r['z']+r['h'],90)
    for L,x,y,z,h in(('B|1',52,96.7,F1,0),('C|1',48.55,8,F1,90),('D|1',95.55,8,F1,90),('N|1',20,93.4,F1,0),('A|1',11.05,8.6,F1,90),('N|2',20,93.4,F2,0),('C|2',48.55,8,F2,90),('D|2',95.55,8,F2,90),('Q|1',150.5,6.5,F1,0)): m.put(L,'fountain',x,y,z,h)
    for L,x,y,z in(('B|1',68.6,88.4,F1),('S|1',112,8,F1),('P2|1',125,43.6,F1),('P1|1',130.6,13,F1),('G|1',182,-52,F1),('H|1',146,26,F1),('H|1',178,47,F1),('B|2',47.4,89,F2)): m.put(L,'trash',x,y,z)
    for x,y,h in((69.6,95.4,45),(77.4,95.4,-45),(69.8,88.6,135)): m.put('B|1','bench',x,y,F1,h)
    # front lobby: reception counter and display cases
    m.add('A|1',box('oak',(3.2,cA-2.6,F1),(3.9,cA-.0+2.6-3.2,1.1))+box('oaklight',(3.1,cA-2.7,1.1),(4.0,cA-.5,1.16))+box('oak',(8,3.4,F1),(10.4,3.9,1.0))+box('glassdisplay',(8,3.5,1.0),(10.4,3.9,2.2)));m.put('A|1','officechair',4.8,cA-1.6,F1,-90)
    for i in range(5): m.put('H|1','serving',182.6,27+i*4.2,F1,90)
    # cafeteria columns
    for x in(155,167.5): 
        for y in(32,40.5): m.add('H|1',box('white',(x-.2,y-.2,F1),(x+.2,y+.2,4.35)))
    for y0,y1 in((13.7,42.6),(61.4,90.2)):  # brick piers inside the gallery
        n=int((y1-y0)/4.6);s=(y1-y0)/n;L='G1|1' if y0<50 else 'G2|1'
        for i in range(1,n): m.add(L,box('brick',(135.2,y0+s*i-.36,F1),(135.62,y0+s*i+.36,4.1)))

def add(m):
    historic(m);bridge(m);canopies(m);stadium(m);gyms(m);theatre(m);fittings(m)
    # stair data for walking, and a good first view of each room: the longest clear look from inside it
    ent={}
    for b in bld.ALL:
        for l in b['levels']:
            for r in l['rooms']: ent[(b['name'],r['name'],round(l['z'],2))]=(b,l,r)
    for q in m.rooms:
        if (q['b'],q['name'],round(q['z'],2)) not in ent: continue
        b,l,r=ent[(q['b'],q['name'],round(q['z'],2))]
        if r['kind']=='stair' and r.get('up'):
            x0,y0,x1,y1=r['inner'].bounds;L=(x1-x0) if r['dir'] in 'EW' else y1-y0;H=r['up']-l['z'];n=int(np.ceil(H/.172));n+=n%2;g=min(.29,(L-r['near']-1.3)/(n//2));q['stair']=dict(dir=r['dir'],near=round(r['near'],2),land=round(r['near']+g*(n//2),2),up=r['up'])
        if r['kind']=='stair':
            x0,y0,x1,y1=r['inner'].bounds;d=r['dir'];q['view']=[round(v,2) for v in {'E':(x0+.35,y0*.75+y1*.25,85),'W':(x1-.35,y0*.25+y1*.75,265),'N':(x0*.25+x1*.75,y0+.35,-5),'S':(x0*.75+x1*.25,y1-.35,175)}[d]];continue
        p=r['inner'];core=p.buffer(-min(.8,.35*(p.area/p.length)*2));core=core if not core.is_empty else p.buffer(-.1);x0,y0,x1,y1=core.bounds;best=(-1,)
        spots=[(x,y) for x in np.linspace(x0,x1,9) for y in np.linspace(y0,y1,9)]
        if core.area<.45*(x1-x0)*(y1-y0): spots+=[g.interpolate(t).coords[0] for c in shapely.get_parts(core) for g in [c.exterior] for t in np.arange(0,g.length,1.5)]
        stalls=[(float(M_[0,3]),float(M_[1,3])) for (lay_,k_),A_ in m.inst.items() if k_=='stall' and lay_==r['layer'] for M_ in A_] if r['kind']=='wc' else []
        for x,y in spots:
            if all(np.hypot(x-a,y-b_)>1.9 for a,b_ in stalls):
                if not core.buffer(.02).contains(Point(x,y)): continue
                for a in range(0,360,20):
                    t=0
                    for k,w in((-30,.6),(-15,.8),(0,1.2),(15,.8),(30,.6)):
                        v=np.radians(a+k);c=p.intersection(LineString([(x,y),(x+60*np.sin(v),y+60*np.cos(v))]));c=min(shapely.get_parts(c),key=lambda g:g.distance(Point(x,y))) if c.geom_type!='LineString' else c;t+=w*min(c.length,16)**.8
                    if t>best[0]: best=(t,x,y,a)
        if best[0]>0: q['view']=[round(float(v),2) for v in best[1:]];q['poly']=[[round(float(a),2),round(float(b_),2)] for a,b_ in p.exterior.coords[:-1]]
        if r['kind']=='locker': bx=r['inner'].bounds;q['view']=[round(bx[0]+.8,2),round(bx[1]+1.6+1.85,2),90]
        if r['kind']=='auditorium': q['view']=[165,147,180]
        if r['kind']=='stage': q['view']=[165,113.6,0]
