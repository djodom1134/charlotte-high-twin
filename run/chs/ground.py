"""Everything on the ground: paving, sports fields, planting, fences, lights and the neighbours."""
import numpy as np,pickle,json,shapely,os
from shapely.geometry import Polygon,LineString,Point,MultiPoint,box as B
from shapely.ops import unary_union as U
from shapely import affinity
from scipy.ndimage import map_coordinates
from campus.kit import box,bar,tube,lathe,place
from campus.geom import rect as R
from campus.plan import rail_run
import bld,extras
HERE=os.path.dirname(os.path.abspath(__file__));G=pickle.load(open(HERE+'/gis/ground.pkl','rb'));X0,X1,Y0,Y1=G['ext'];D=G['dtm']
FOOT=U([b['foot'] for b in bld.ALL]);S='SITE|x';BR=U([R(-.9,24.9,14.2,79)])
near=U([FOOT,BR]);shapely.prepare(near)
FLAT=U([R(340,-160,432,30),R(219,-300,319,-170),R(338,-298,412,-222),R(268,-8,330,112),R(413,50,450,121)])
def z(x,y):
    """ground height; it comes up to the floor beside the buildings"""
    x,y=np.atleast_1d(np.asarray(x,float)),np.atleast_1d(np.asarray(y,float))
    h=map_coordinates(D,[(Y1-y)/2-.5,(x-X0)/2-.5],order=1,mode='nearest').clip(-1.2,.6)
    d=shapely.distance(near,shapely.points(x,y));k=np.clip((d-1.0)/7,0,1);k=k*k*(3-2*k);return np.minimum(h*k-.02*(1-k),h*k+0)
L_=lambda p,w:LineString(p).buffer(w/2,cap_style=2)
def zones():
    loop=Polygon([(-1,-99),(-1,-84),(2,-74),(6,-66),(14,-58),(25,-53),(40,-51.3),(60,-53),(80,-57),(100,-63.5),(116,-71),(122,-79),(127,-99)])
    ring=Point(164.5,190).buffer(20.2,32)
    lots=[R(38,201,150,297),R(23,160.5,133,191.8),R(-29.5,25,-14,192),R(-29,112,20.5,192),R(-38,186,22,200),R(14,196,40,217),ring,R(153,205,177,303),R(146,243,184,257),R(181,201,349,297),R(209,191.5,366,200),R(208.5,20,217.5,199),R(185,25,250,112),L_([(359.5,302),(359.5,150),(361,139),(367,132),(378,129.5),(450,129.5),(456,127),(459.5,120),(459.5,50),(455,41),(445,37.5),(420,37.5),(410,41),(405.5,50),(405.5,112),(410,122),(418,129)],8),L_([(448,37),(457,32),(460,24),(460,-45),(464,-56),(472,-63),(484,-65.5),(566,-65.5)],7.6),R(181,-167,306,-101),R(184,-101,272,-63),R(167,-306,219,-160),loop,R(323,-219,430,-205),R(323,-306,336,-205),R(414,-303,430,-205),R(388,192,556,290),R(-30,-300,60,-225),L_([(259,22),(259.5,-5),(262,-22),(268,-26),(320,-26)],3),L_([(263,-24),(268,-38),(270,-56)],3)]
    old=[R(-46.5,-345,-37.2,320),R(-62,303,600,320),R(-62,-317,600,-307),R(563.5,-345,580.5,320),R(-38,-107.5,306,-98.6),R(165,-345,173,-306),R(38,-215,98,-108),R(-38,-216,100,-206),R(181,-107,183,-99)]
    return U(lots),U(old)
def lay(m,mat,g,up=0,res=5):
    for p in shapely.get_parts(g):
        if p.area>.05: m.flat(S,mat,p,up,res=res,dz=z)
def lines(m,pts,w=.1,mat='linewhite',closed=False,up=.035): 
    g=LineString(list(pts)+([pts[0]] if closed else [])).buffer(w/2,cap_style=3,join_style=2);lay(m,mat,g,up,4)
def rect(m,x0,y0,x1,y1,**k): lines(m,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],closed=True,**k)
arc=lambda x,y,r,a,b,n=32:[(x+r*np.cos(t),y+r*np.sin(t)) for t in np.radians(np.linspace(a,b,n))]

ROWS,ARROWS=pickle.load(open(HERE+'/gis/rows.pkl','rb'))
_n=(ROWS[:,4]==0)&(ROWS[:,1]>118)&(ROWS[:,1]<186);_l=ROWS[_n&(ROWS[:,0]>-14)&(ROWS[:,0]<-1)];_r=_n&(ROWS[:,0]>3)&(ROWS[:,0]<18)
ROWS=np.concatenate([ROWS[~_r],_l+np.array([18.1,0,0,0,0])])  # NW lot: the east pair of rows repeats the west pair (checked on the aerial)
def stripes(asph):
    W=G['white'];W=W[shapely.contains_xy(asph.buffer(-.1),W[:,0],W[:,1])&(W[:,3]<.7)&(W[:,2]<14)];inn=asph.buffer(-.15);out=[];L=[]
    for x,y,l,w,a in ROWS:
        c,s=(l/2,0) if a==0 else(0,l/2)
        for g in shapely.get_parts(LineString([(x-c,y-s),(x+c,y+s)]).intersection(inn)):
            if g.length>1.6: m_=g.interpolate(.5,normalized=True);out.append((m_.x,m_.y,g.length,w,a));L.append(g)
    B_=U(L).buffer(1.15);shapely.prepare(B_);ang=W[:,4];near_=shapely.contains_xy(B_,W[:,0],W[:,1])
    keep=~near_&((ang%45<3)|(ang%45>42)|(W[:,2]>5));return out+[tuple(w) for w in W[keep]],[]
def stops(m,asph,w):
    """A concrete wheel stop at the closed end of each bay: the end that meets another row, or the edge of the lot."""
    from collections import defaultdict
    rows=defaultdict(list);out=[]
    for x,y,l,_w,a in ROWS: rows[(int(a),round(float(y if a==90 else x),1),round(float(l),1))].append(float(x if a==90 else y))
    band=[(k[0],k[1],k[2],min(v),max(v)) for k,v in rows.items()];ok=asph.buffer(-.25);shapely.prepare(ok)
    for (a,mid,l),v in rows.items():
        v=sorted(v)
        for p,q in zip(v[:-1],v[1:]):
            if not 2.2<q-p<3.4: continue
            c=(p+q)/2;best=None
            for s in(1,-1):
                e=mid+s*l/2;P=(c,e+s*1.4) if a==90 else(e+s*1.4,c)
                row=any(b[0]==a and b[1]!=mid and abs(b[1]-(mid+s*(l/2+b[2]/2)))<1.9 and b[3]-1<c<b[4]+1 for b in band)
                if row or not asph.contains(Point(P)): best=s;break
            if best is None: continue
            e=mid+best*(l/2-.45);P=(c,e) if a==90 else(e,c)
            if ok.contains(Point(P)) and all(not ADA_.contains(Point(P)) for _ in(0,)): out.append((P[0],P[1],0 if a==90 else 90))
    for x,y,t in out: m.put(S,'wheelstop',x,y,float(z(x,y)[0]),t)
    print('wheel stops',len(out));T=np.array([(x,y) for x,y,_ in out])
    return [r for r in w if not(r[2]<2.6 and np.hypot(T[:,0]-r[0],T[:,1]-r[1]).min()<1.5)]
# accessible bays and crossings, traced on the 2026 aerial: hatched strips (x0,y0,x1,y1), single stripes, zebra bars
HATCH=[(199.0,-81.9,201.4,-76.4),*[(x-.75,-81.8,x+.75,-76.4) for x in(206.4,215.7,224.5,233.4,242.1,251)],(108.8,201.6,111.3,206.6),*[(x-.75,201.6,x+.75,206.6) for x in(119.2,128.3,137.2)],(-25.3,93.4,-13.2,95),(-25.3,49.1,-13.2,50.6),(-25.3,40.3,-13.2,41.7)]
SINGLE=[(x,-81.8,x,-76.8) for x in(211.3,220.2,229,237.9,246.7,255)]+[(x,201.6,x,206.6) for x in(115,124,132.8,141.6)]
ADA_=U([R(198.5,-83,255.6,-76),R(108.5,201,142.2,207),*[R(*h).buffer(.6) for h in HATCH]])
def marks(m,asph):
    for h in HATCH:
        g=R(*h);lines(m,g.exterior.coords[:-1],.1,closed=True,up=.034);a,b,c,d=h
        for t in np.arange(a+b-(d-b),c+d+(d-b),.95): lay(m,'linewhite',LineString([(a,t-a),(c,t-c+2*0)]).buffer(.09,cap_style=2).intersection(g) if c-a<d-b else LineString([(t-b,b),(t-d,d)]).buffer(.09,cap_style=2).intersection(g),.034,4)
    for a,b,c,d in SINGLE: lines(m,[(a,b),(c,d)],.12,up=.034)
    ed=sorted([199.0,201.4]+[v for x in(206.4,215.7,224.5,233.4,242.1,251) for v in(x-.75,x+.75)]+[211.3,220.2,229,237.9,246.7,255])
    for a,b in zip(ed[:-1],ed[1:]):
        if 2.4<b-a<4.8: x=(a+b)/2;m.put(S,'wheelstop',x,-77.1,float(z(x,-77.1)[0]),0)
    for x0,x1 in((205.3,207.4),(247,249.8)):
        for y in np.arange(-70,-63.6,1.05): lay(m,'linewhite',R(x0,y,x1,y+.5),.034,4)
    g=Polygon([(192.5,-73),(190,-75),(188.6,-79),(188.7,-84),(192,-83),(196.5,-82),(194,-79.5),(192.6,-76)]);lines(m,g.exterior.coords[:-1],.1,closed=True)
    for t in np.arange(-290,-260,1.5): lay(m,'linewhite',LineString([(180,180+t+20),(200,200+t+20)]).buffer(.11,cap_style=2).intersection(g),.034,4)
LAMPS=[(194.3,-113.8),(194.6,-131),(195,-149),(243.9,-113.2),(244.1,-130.5),(244.2,-148.7),(290.7,-111.5),(291,-130.5),(291.2,-149.5),(260.5,-95),(203.5,-73.3),(251.5,-73),(107,273),(106.5,256),(106.7,237.3),(107,218),(51.5,273),(51.5,256),(51.5,238),(51.5,219),(-8.2,162.5),(10.5,163),(-7.7,120.5),(11,120.5)]
def arrows(m):
    for x,y,l,s,a in ARROWS:
        c,k=np.cos(np.radians(a)),np.sin(np.radians(a));g=Polygon([(-l/2,-.1),(l*.12,-.1),(l*.12,-s/2),(l/2,0),(l*.12,s/2),(l*.12,.1),(-l/2,.1)]);lay(m,'linewhite',affinity.affine_transform(g,[c,-k,k,c,x,y]),.03)
def quads(m,mat,L,up=.03,w=None):
    L=np.array(L);c,s=np.cos(np.radians(L[:,4])),np.sin(np.radians(L[:,4]));l=L[:,2]/2;w=(np.clip(L[:,3]*.75,.1,.6) if w is None else np.full(len(L),w))/2
    V=np.stack([np.stack([L[:,0]+c*a*l-s*b*w,L[:,1]+s*a*l+c*b*w],1) for a,b in((-1,-1),(1,-1),(1,1),(-1,1))],1).reshape(-1,2);h=z(V[:,0],V[:,1])+up
    n=len(L);k=np.arange(n)[:,None]*4;t=np.concatenate([k+[0,1,2],k+[0,2,3]]);m.add(S,[(mat,np.c_[V,h],np.tile([0,0,1.],(4*n,1)),V,t)])

def fence(m,pts,h=1.8,mat='mesh',post='poleblack',gap=3.0):
    for a,b in zip(pts[:-1],pts[1:]):
        a,b=np.array(a,float),np.array(b,float);L=np.hypot(*(b-a))
        if L<.3: continue
        n=max(1,round(L/gap));P=a+(b-a)*np.linspace(0,1,n+1)[:,None];Z=z(P[:,0],P[:,1])
        for i in range(n):
            p,q=(*P[i],Z[i]),(*P[i+1],Z[i+1]);v=np.array([p,q,(q[0],q[1],q[2]+h),(p[0],p[1],p[2]+h)]);d=(b-a)/L;u0=i*L/n;u1=(i+1)*L/n
            m.add(S,[(mat,v,np.tile([d[1],-d[0],0],(4,1)),np.array([(u0,0),(u1,0),(u1,h),(u0,h)]),np.array([(0,1,2),(0,2,3)]))])
            m.add(S,bar(post,(p[0],p[1],p[2]+h),(q[0],q[1],q[2]+h),.045)+bar(post,p,(p[0],p[1],p[2]+h+.05),.055))
        m.add(S,bar(post,(*P[-1],Z[-1]),(*P[-1],Z[-1]+h),.055))

def oval(d):  # track outline, d metres out from the kerb line
    r=30.4+d;return Polygon([*arc(386.6,-13.2,r,0,180,60),*arc(386.6,-115.6,r,180,360,60)])
def soccer(m,x0,y0,x1,y1):
    c=(x0+x1)/2;k=(y0+y1)/2;q=dict(w=.12);rect(m,x0,y0,x1,y1,**q);lines(m,[(x0,k),(x1,k)],**q);lines(m,arc(c,k,9.15,0,360,48),**q)
    for y,s in((y0,1),(y1,-1)):
        lines(m,[(c-20.15,y),(c-20.15,y+s*16.5),(c+20.15,y+s*16.5),(c+20.15,y)],**q);lines(m,[(c-9.15,y),(c-9.15,y+s*5.5),(c+9.15,y+s*5.5),(c+9.15,y)],**q);lines(m,arc(c,y+s*11,9.15,37 if s>0 else 217,143 if s>0 else 323),**q)
        h=float(z(c,y)[0]);w=3.66;m.add(S,tube('white',[(c-w,y,h),(c-w,y,h+2.44),(c+w,y,h+2.44),(c+w,y,h)],.06,8)+sum((tube('white',[(c+a,y,h+2.44),(c+a,y-s*.9,h+2.44),(c+a,y-s*2,h)],.03,6) for a in(-w,w)),[])+tube('white',[(c-w,y-s*2,h),(c+w,y-s*2,h)],.03,6))
def tennis(m,x0,y0):
    x1,y1=x0+10.97,y0+23.77;cx,cy=(x0+x1)/2,(y0+y1)/2;lay(m,'courtblue',R(x0-.02,y0-.02,x1+.02,y1+.02),.02)
    q=dict(w=.07,up=.045);rect(m,x0,y0,x1,y1,**q)
    for x in(x0+1.37,x1-1.37): lines(m,[(x,y0),(x,y1)],**q)
    for y in(cy-6.4,cy+6.4): lines(m,[(x0+1.37,y),(x1-1.37,y)],**q)
    lines(m,[(cx,cy-6.4),(cx,cy+6.4)],**q);h=float(z(cx,cy)[0]);a,b=x0-.9,x1+.9
    m.add(S,box('poleblack',(a-.05,cy-.05,h),(a+.05,cy+.05,h+1.1))+box('poleblack',(b-.05,cy-.05,h),(b+.05,cy+.05,h+1.1))+box('white',(a,cy-.02,h+.93),(b,cy+.02,h+1.0)));v=np.array([(a,cy,h),(b,cy,h),(b,cy,h+.95),(a,cy,h+.95)]);m.add(S,[('mesh',v,np.tile([0,-1.,0],(4,1)),v[:,[0,2]]*4,np.array([(0,1,2),(0,2,3)]))])

def sports(m):
    track=U([oval(9.9),R(345.6,-118,356.4,17),R(417,-145,427.4,-12)]).difference(oval(0));Dz=R(371.9,-140,402.5,-124.4)
    strips=U([R(362,-3.1,410,-1.9),R(439.2,-25.5,440.7,19.5),R(444.2,-16,445.7,29)]);sand=U([R(438.2,19.5,441.7,29.5),R(443.2,-26,446.7,-16)])
    lay(m,'track',track);lay(m,'track',Dz);lay(m,'track',strips);lay(m,'tan',sand)
    for k in range(9):
        d=.02+k*1.22;o=oval(d);lines(m,list(o.exterior.coords),w=.06)
        if k: lines(m,[(356.2-k*1.22,17),(356.2-k*1.22,-13)],w=.06);lines(m,[(417+k*1.22,-115),(417+k*1.22,-145)],w=.06)
    for a,b in(((346.4,-24),(356.2,-24)),((346.4,-10),(356.2,-10)),((417,-108.5),(427,-108.5)),((417,-10),(427,-10)),((346.4,-104.7),(356.2,-104.7)),((346.4,-112.7),(356.2,-112.7))): lines(m,[a,b],w=.08)
    # football
    fx0,fx1,fy0,fy1=362.4,411.1,-119.7,-9.95;lay(m,'field',oval(-1.5).difference(U([Dz,strips])).intersection(R(350,-121.5,424,-4.5)));rect(m,fx0,fy0,fx1,fy1,w=.12)
    for i in range(21):
        y=fy0+9.14+i*4.572;lines(m,[(fx0,y),(fx1,y)],w=.1)
        for x in(fx0+16.3,fx1-16.3): 
            if i<20: quads(m,'linewhite',[(x,y+j*.9144,.6,.1,0) for j in range(1,5)],w=.1)
    # soccer: practice field and the south stadium field
    lay(m,'field',R(268,-8,330,112));soccer(m,271,-3.5,325.5,108.5);lay(m,'field',R(220.5,-299,318,-170.5));soccer(m,232.8,-288.8,301,-187)
    # tennis and north courts
    lay(m,'courtgreen',R(340.8,-297.2,409.4,-223.8));[tennis(m,x,y) for x in(345.0,360.1,379.0,393.4) for y in(-254,-291)]
    lay(m,'courtgreen',R(413.6,50.8,449.2,87.4));lay(m,'courtblue',R(413.6,87.4,449.2,120));[tennis(m,x,57.3) for x in(417.6,434.6)]
    for cx in(422.9,440): extras.bball(m,S,cx,103.7,28,15.2,'y',float(z(cx,103.7)[0])+.06,'linewhite',True,'pole_hoop',None)
    # ball fields
    lay(m,'clay',CLAY);bx=lambda x,y,a:m.add(S,place(box('white',(-.2,-.2,0),(.2,.2,.07)),(x,y,float(z(x,y)[0])),a))
    for (hx,hy),a0,bs,far in(((461.5,-186.2),4,27.4,96),((453.5,-224.8-3.2),-4,18.3,60)):
        s=1 if bs>20 else -1;d1=np.radians(a0+ (0 if s>0 else 0));e=np.array([np.cos(d1),np.sin(d1)]);f=np.array([-e[1],e[0]])*s
        for p in(e*bs,(e+f)*bs,f*bs): bx(hx+p[0],hy+p[1],a0)
        h=np.array([hx,hy]);lines(m,[h,h+e*far],w=.1);lines(m,[h,h+f*far],w=.1);bx(hx,hy,a0+45);q=h+(e+f)*bs*.476;lines(m,[q-e*.3,q+e*.3],w=.15)
    for p,c in(([(446.6,-176),(449.6,-176),(449.6,-162.5),(446.6,-162.5)],'blue'),([(474.3,-200.6),(491.3,-198.6),(491,-195.8),(474,-197.8)],'blue'),([(460.5,-224.4),(476,-224),(476,-221.2),(460.5,-221.6)],'blue'),([(446.2,-246.5),(449,-246.5),(449,-236),(446.2,-236)],'yellow')):
        g=Polygon(p);h=float(z(*p[0])[0]);m.slab(S,c,g,h+2.7,h+2.9);m.slab(S,'splitface',g.difference(g.buffer(-.2)).intersection(LineString([p[0],p[3],p[2]] if abs(p[0][0]-p[2][0])<4 else [p[0],p[1],p[2]]).buffer(.25)),h,h+2.7)

def planting(m,paved):
    brick=[[(13.5,68.5),(24.2,68.5),(24.2,61.7),(17,61.7),(13.5,64.8)],[(32,68.5),(42.6,68.5),(42.6,64.8),(39.4,61.7),(32,61.7)],[(13.5,36.2),(24.2,36.2),(24.2,43),(16.8,43),(13.5,39.8)],[(32,36.2),(38.9,36.2),(41,38),(41,41),(38.9,43),(32,43)],[(51.4,66),(53,66.3),(59.5,60.5),(57.8,56.5),(54.3,56.5),(51.4,59.2)],[(94,66),(92.8,66.3),(85.5,60.5),(87.7,56.5),(92,56.5),(94,59)],[(51.5,44.5),(54,48.6),(57.8,48.6),(59,45.2),(53.7,41.3)],[(87.8,48.7),(91.8,48.7),(94.3,45.5),(92.2,41.3),(86.8,45.5)],[(118,79.8),(127.2,79.8),(129,78),(129,68),(125.6,68),(121.2,73),(121.2,75.5),(118,75.5)],[(118,25.2),(127.3,25.2),(129,27.5),(129,37),(125.5,37),(118,29)]]
    rng=np.random.default_rng(4);pl=[]
    for p in brick:
        g=Polygon(p);g=g if g.exterior.is_ccw else Polygon(p[::-1]);w=g.difference(g.buffer(-.4,join_style=2));m.slab(S,'brick',w,-.4,.42);m.slab(S,'coping',g.buffer(.04,join_style=2).difference(g.buffer(-.46,join_style=2)),.42,.52);m.flat(S,'mulch',g.buffer(-.4),.4);pl.append(g)
        q=g.buffer(-1.1)
        for i in range(int(g.area/9)):
            c=q.bounds;x,y=rng.uniform(c[0],c[2]),rng.uniform(c[1],c[3])
            if q.contains(Point(x,y)): m.put(S,'grasstuft' if i%3 else 'bush',x,y,.4,rng.uniform(0,360),rng.uniform(.6,.9))
        c=q.representative_point();m.put(S,'foxtail0' if g.area<40 else 'sabal0',c.x,c.y,.4,rng.uniform(0,360))
    sq=[(20.9,57.6),(35.8,57.6),(42.9,57.6),(20.9,47.1),(35.8,47.1),(42.9,47.1),(-3.6,68.2),(-3.6,63),(-7,57.5),(-6.7,47.5),(-3.6,41.8),(-3.6,37.2)];tr=[(109.5,73),(102.5,65.5),(109.5,65.5),(102.5,58),(109.5,58),(102.5,47.5),(109.5,47.5),(102.5,40),(109.5,40)]
    SQ=[R(x-1,y-1,x+1,y+1) for x,y in sq+tr]
    for x,y in tr: m.put(S,'oak3',x,y,float(z(x,y)[0]),rng.uniform(0,360))
    for i,(x,y) in enumerate(sq): m.put(S,'foxtail1' if i>1 else 'sabal0',x,y,float(z(x,y)[0]),rng.uniform(0,360))
    for a in range(20,360,40): x,y=73+16.6*np.cos(np.radians(a)),52.5+16.6*np.sin(np.radians(a)); m.put(S,'globe',x,y,float(z(x,y)[0])) if paved.contains(Point(x,y)) and not any(g.buffer(.3).contains(Point(x,y)) for g in pl) else None
    for x in(11.5,28.5,46): 
        for y in(45.5,59.5): m.put(S,'globe',x,y,float(z(x,y)[0]))
    # tufts in the beds beside the round plaza
    for bed in([(60,66),(66,69.5),(74,71),(82,69.5),(88,66),(92,72),(82,69.9),(74,72.6),(64,70)],[(56,38.5),(60,41),(68,36.6),(58,36.5)],[(81,37),(86,41),(91,37)]):
        g=Polygon(bed).buffer(.3).difference(Point(73,52.5).buffer(15.8));b=g.bounds
        for _ in range(int(g.area*1.1)):
            x,y=rng.uniform(b[0],b[2]),rng.uniform(b[1],b[3])
            if g.contains(Point(x,y)): m.put(S,'grasstuft',x,y,float(z(x,y)[0]),rng.uniform(0,360),rng.uniform(.8,1.15))
    # trees where the lidar saw them
    no=U([R(338,-300,412,-220),R(412,48,451,122),R(318,-100,346,-30),R(428,-85,450,-45),R(-15,24,132,82),R(340,-160,432,30),R(219,-302,320,-168.5),R(262,35,268,60),R(276,120,345,190),FOOT.buffer(2.6)]);n=0
    palms=U([R(-32,-32,-2,30),R(130,118,212,200),R(276,-62,315,-34),R(35,296,366,304),R(150,200,180,300),R(129,-80,175,-66),R(94,124,131,150),R(24,110,48,160),R(255,-60,300,-90) if 0 else R(276,-92,300,-75)]);mainb=FOOT.buffer(28);shapely.prepare(no);keep=[]
    for x,y,h,cr,gr in G['trees']:
        p=Point(x,y)
        if (h>12 and x>150) or any(np.hypot(x-a,y-b)<5 for a,b in POLES) or no.contains(p) or x<-60 or (-47<x<-11 and -70<y<110) or x>598 or y<-343 or h>22 or(37<x<100 and -216<y<-107) or any(np.hypot(x-a,y-b)<1.6 for a,b in keep): continue
        
        if FOOT.distance(p)<min(cr,h*.5)*.75+.4 and h>2.4: continue
        keep.append((x,y));g=float(z(x,y)[0]);a=rng.uniform(0,360);n+=1
        if palms.contains(p):
            k,hs=('royal',(9.9,7.8)) if h>6.6 else('foxtail',(5.2,6.5)) if h>3.2 else('bush',None)
            if hs: i=int(np.argmin([abs(h-v) for v in hs]));s=np.clip(h/hs[i],.65,1.4);m.put(S,f'{k}{i}',x,y,g,a,s)
            else: m.put(S,'bush',x,y,g,a,max(.6,h/2.2))
        elif h<2.4: m.put(S,'bush',x,y,g,a,(max(.6,min(2,cr/.9)),max(.6,min(2,cr/.9)),h/1.6))
        else:
            hero=mainb.contains(p);sets=((9,4.8),(7.5,3.8),(5,2.2),(4.4,1.7));cr=max(cr,h*.22)*(.52 if LOT.contains(p) else 1);i=int(np.argmin([abs(np.log(h/a_))+abs(np.log(cr/b_)) for a_,b_ in sets]));s=np.clip(cr/sets[i][1],.6,1.8);m.put(S,f'oak{i}' if hero else f'far{i}',x,y,g,a,(s,s,np.clip(h/sets[i][0],.6,2.2)))
    print('trees',n)
    return pl,SQ

LOT=U([R(38,201,150,297),R(181,201,349,297),R(181,-167,306,-101),R(-28,112,20,190),R(23,161,133,191),R(169,-300,219,-165)])
POLES=[(332,-30.5),(332,-99),(338,5),(434,5.5),(440.5,-31),(441,-98),(446,-129),(434,-135),(339,-136),(444,-170),(312,-197),(225.6,-274),(224.5,-196),(315,-272),(464.5,-222),(505,-222),(269,25),(269,80),(330,25),(330,80)]
def lights(m,asph):
    T=np.load(HERE+'/gis/top.npy');q=.5
    import cv2
    H=T-map_coordinates(D,np.meshgrid(np.arange(T.shape[0])/4-.375,np.arange(T.shape[1])/4-.375,indexing='ij'),order=1,mode='nearest');op=cv2.morphologyEx(cv2.dilate(H,np.ones((2,2))),cv2.MORPH_OPEN,np.ones((5,5)));M=((H>6.5)&(H<13)&(H-op>5)).astype(np.uint8);n,lb,st,ce=cv2.connectedComponentsWithStats(cv2.dilate(M,np.ones((3,3))));g=asph.buffer(3);out=[]
    for i in range(1,n):
        x,y=X0+(ce[i][0]+.5)*q,Y1-(ce[i][1]+.5)*q;h=H[lb==i].max() if st[i,4]<60 else 0
        if h and g.contains(Point(x,y)) and x<350 and y>-306 and FOOT.distance(Point(x,y))>3 and not(35<x<100 and y<-107) and all(np.hypot(x-a,y-b)>8 for a,b in out): out.append((x,y));m.put(S,'lamp2' if x>25 else 'lamp1',x,y,float(z(x,y)[0]),90,(1,1,h/9))
    for x,y in LAMPS:
        if all(np.hypot(x-a,y-b)>8 for a,b in out): out.append((x,y));m.put(S,'lamp2',x,y,float(z(x,y)[0]),90,1)
    print('lot lights',len(out))
    for x,y,a in((332,-30.5,0),(332,-99,0),(338,5,0),(434,5.5,180),(440.5,-31,180),(441,-98,180),(446,-129,0),(434,-135,180),(339,-136,0),(444,-170,0),(312,-197,180),(225.6,-274,0),(224.5,-196,0),(315,-272,180),(464.5,-222,-60),(505,-222,-110)): m.put(S,'stadlight',x,y,float(z(x,y)[0]),a,(1,1,.77 if y==-222 else 1))
    for x,y,a in((269,25,0),(269,80,0),(330,25,180),(330,80,180)): m.put(S,'soccerlight',x,y,float(z(x,y)[0]),a)
    m.add(S,tube('galv',[(-1,-55.5,-.4),(-1,-55.5,36)],[.55,.28],14))
    for y in(-12.5,8.5): m.put(S,'bell',-15.2,y,-.3,180)

def neighbours(m):
    import cv2
    T=np.load(HERE+'/gis/top.npy').astype(np.float32);T=cv2.medianBlur(np.where(T<-8,0,T),5);F=json.load(open(HERE+'/gis/foot_local.json'));N='CTX|x'
    def shell(g,wall,roof,lo=2.3,step=2.0):
        g=g.simplify(.25);inner=g.buffer(-1.0)
        def h(x,y):
            p=shapely.points(x,y);d=shapely.distance(inner,p) if not inner.is_empty else 0;c=inner.centroid if not inner.is_empty else g.centroid;near_=shapely.get_coordinates(shapely.line_interpolate_point(shapely.shortest_line(p,inner),1,normalized=True)) if not inner.is_empty else np.c_[x,y];return map_coordinates(T,[(Y1-near_[:,1])*2-.5,(near_[:,0]-X0)*2-.5],order=1,mode='nearest').clip(lo)
        m.flat(N,roof,g,0,res=step,dz=h)
        for p in shapely.get_parts(g):
            for r in[p.exterior]: m.skirt(N,wall,r,-1.0,h,3)
    for f in F:
        g=Polygon(f['p']).buffer(0);b=g.bounds
        if b[2]<-60 or b[0]>600 or b[1]<-343.9 or b[3]>320: continue
        if f['id'] in(114508,114509,114510,114511,114512,114513,114514,114525,114526,114527): continue
        shell(g,'stuccolight' if f['id']!=68475 else 'tan','solid' if f['id']==114524 else 'membrane' if f['id']==68475 else 'solid',step=1.5 if f['id']==114524 else 2)
    for p in([(519,-194),(543,-190.5),(545.5,-216),(521.5,-219.5)],[(545.5,-190),(561,-188),(563.5,-207),(548,-210)],[(478,84),(497,84),(497,63),(478,63)],[(70.5,-242.5),(79.5,-242.5),(79.5,-266),(70.5,-266)],[(81.5,-242.5),(90,-242.5),(90,-266),(81.5,-266)]): shell(Polygon(p),'stuccolight','membrane' if p[0][0]>200 else 'solid')

def fences(m):
    k=dict(h=1.8);[fence(m,p,**k) for p in([(-16.5,-27.5),(-16.5,-98)],[(334,112),(334,-24.3)],[(320.5,-24.3),(343,-24.3)],[(343.2,21.5),(343.2,-26)],[(310.5,-118),(341.5,-118)],[(310.5,-118),(310.5,-166),(349,-166)],[(431.3,-92),(431.3,-150)],[(431.3,-38),(431.3,-5)],[(464.5,30),(464.5,-50),(472,-59),(561.5,-59),(561.5,93.5),(526,93.5)],[(268,112),(334,112)],[(220,-170),(319,-170),(319,-300)],[(219.6,-300.5),(319,-300.5)],[(219.6,-205),(219.6,-170)],[(219.6,-300.5),(219.6,-285)])]
    for r in((413.2,50.4,449.6,120.4),(340.4,-297.6,409.8,-223.4)): fence(m,[(r[0],r[1]),(r[2],r[1]),(r[2],r[3]),(r[0],r[3]),(r[0],r[1])],h=3.0)
    fence(m,[(375.1,-297.6),(375.1,-223.4)],h=3.0);fence(m,[(340.4,-260.5),(409.8,-260.5)],h=1.2);fence(m,[(413.2,87.4),(449.6,87.4)],h=3.0)
    ex=oval(12.0).exterior;c=[p for p in ex.coords];run=[]
    for p in c:
        if 343.5<p[0]<430 and not(-100<p[1]<-30 and p[0]<350) and not(p[1]<-150): run.append(p)
        else: fence(m,run,1.2) if len(run)>1 else None;run=[]
    fence(m,run,1.2) if len(run)>1 else None
    for g in sorted(shapely.get_parts(CLAY),key=lambda g:-Polygon(g.exterior).area)[:2] if 0 else [Polygon(p) for p in OUTF]: fence(m,list(g.exterior.coords),2.4)
    # chain link round the outdoor courts by the gym, and the picket fence in front of the 1926 building
    fence(m,[(212.6,22.8),(254.4,22.8),(254.4,-57.4)],3.0)
    for a,b in(((-13.6,25),(-13.6,3)),((-13.6,-5),(-13.6,-27.5)),((-13.6,-27.5),(-4,-27.5))): m.add(S,rail_run([(*a,-.3),(*b,-.3)],'bronze',1.5,.125,2.4,.018))
OUTF=[[(458,-88),(470,-83.5),(490,-81.5),(510,-84),(530,-92),(546,-105),(557,-122),(562,-142),(562.5,-160),(560.5,-186),(518,-191.5),(462,-198.5),(449,-188.5),(450.5,-160),(454,-125)],[(449.5,-226),(462,-223.6),(513,-224.6),(516.5,-240),(514,-258),(506,-273),(493,-285),(478,-291),(463,-291.8),(450,-288)]]

ROAD=R(-44.7,-344,-38.3,320);DRIVE=Polygon([(-38.4,41),(-37.2,38.6),(-35.2,36.2),(-32.5,34.5),(-29.5,33.6),(-25.5,33.3),(-25.5,25),(-27.5,24.2),(-29.5,22),(-31,20.6),(-38.4,19.5)])
FRONT_TREES=[('royal0',-28.4,7.6,1.05),('royal0',-28.5,-9.6,1.05),('royal0',-15.8,6.2,.85),('royal0',-16.2,-8.2,.85),('royal0',-26.3,69.8,1),('royal0',-26.6,41.6,1.05),
  *[('oak0',x,y,k) for x,y,k in((-28.4,36.4,.85),(-27.3,27.5,.9),(-26.6,79,.85),(-31,71.5,.7),(-29.3,94.5,1),(-35.6,104,1),(-28.6,-18,1),(-21.8,-22.5,.9),(-30.6,-31,.85),(-27.3,-41,1),(-26.2,-54.5,.95))]]
def marker(m,x,y):  # state historical marker, a cast plate on a post, facing the street
    h=float(z(x,y)[0]);m.add(S,box('polegrey',(x-.05,y-.05,h),(x+.05,y+.05,h+1.35))+box('poleblack',(x-.03,y-.53,h+1.35),(x+.03,y+.53,h+2.12))+box('galv',(x-.036,y-.47,h+1.41),(x-.03,y+.47,h+1.98))+box('poleblack',(x-.03,y-.2,h+2.12),(x+.03,y+.2,h+2.36)))
def flagpole(m,x,y,H=10.7):  # pad and pole on the 2026 aerial, height from its shadow; the flags themselves are drawn by the viewer
    h=float(z(x,y)[0]);lay(m,'concrete',U([R(x-1.5,y-1.3,x+1.4,y+1.3),R(x+1.3,y-.45,x+2.9,y+.45)]),.03);m.add(S,lathe('whitetrim',[(.16,h),(.16,h+.12),(.075,h+.16),(.07,h+H*.4),(.045,h+H),(0,h+H)],16,x,y) if 0 else tube('whitetrim',[(x,y,h),(x,y,h+H)],[.075,.045],14)+tube('whitetrim',[(x,y,h),(x,y,h+.14)],[.17,.15],14)+tube('gold',[(x,y,h+H),(x,y,h+H+.07),(x,y,h+H+.15),(x,y,h+H+.2)],[.05,.095,.08,.01],12)+tube('galv',[(x+.09,y,h+1.1),(x+.07,y,h+H-.1)],.006,5))
def front(m):
    flagpole(m,-17.0,-13.8);marker(m,-29.3,-11.2);q=[[-41.5,y,3.0,.15,90] for y in np.arange(-330,315,12.2)];quads(m,'lineyellow',q,.05,.12);lines(m,[(-38.6,-330),(-38.6,19)],.12,up=.05);lines(m,[(-38.6,42),(-38.6,290)],.12,up=.05);lines(m,[(-44.4,-330),(-44.4,290)],.12,up=.05)
    fence(m,[(-26.9,196),(-26.9,40)],1.5,post='galv');fence(m,[(-24,21.5),(-13.6,21.5)],1.5,post='galv');fence(m,[(-17,-27.5),(-17,-97)],1.5,post='galv')
    for k,x,y,q in FRONT_TREES: m.put(S,k,x,y,float(z(x,y)[0]),(x*37+y*91)%360,q)
    lay(m,'redbrick',U([R(-24.2,-4,-22.4,2.2),R(-21.6,-4,-19.8,2.2)]),.02)
    for s in(1,-1):
        f=lambda y:-1+s*(y+1)
        for p in([(-31,5.2),(-29.4,3.9),(-27.2,2.9),(-24.4,2.6)],[(-19.6,2.6),(-17.6,2.9),(-15.6,3.9),(-14.4,5.0)]):
            for a,b in zip(p[:-1],p[1:]): h=-.35;m.add(S,bar('brick',(a[0],f(a[1]),h+.35),(b[0],f(b[1]),h+.35),.42,.75)+bar('coping',(a[0],f(a[1]),h+.77),(b[0],f(b[1]),h+.77),.5,.1))
    for y in(4.0,.65,-2.7,-6.0): m.put(S,'bollard',-31.6 if abs(y+1)<4 else -31.4,y,-.38)
    for x,y in((-6.5,3.6),(-6.5,-6.8)): m.put(S,'bush',x,y,-.05,0,.9)
    for y in[*np.arange(5.5,24,1.5),*np.arange(-25,-8.5,1.5)]: m.put(S,'hedge',-2.2,y,-.02,90,(.95,.8,.9))

def add(m):
    global CLAY
    ext=B(-62,-344,599,320);A,O=zones();trk=U([oval(9.9),R(345.6,-118,356.4,17),R(417,-145,427.4,-12)]);infield=oval(0);Dz=R(371.9,-140,402.5,-124.4)
    fields=U([R(268,-8,330,112),R(220.5,-299,318,-170.5)]);courts=U([R(340.8,-297.2,409.4,-223.8),R(413.6,50.8,449.2,120)]);runs=U([R(438.2,-26,446.7,29.5)]).intersection(U([R(439.2,-25.5,440.7,19.5),R(444.2,-16,445.7,29),R(438.2,19.5,441.7,29.5),R(443.2,-26,446.7,-16)]))
    CLAY=G['clay'].buffer(0).intersection(U([Polygon(p).buffer(1.2) for p in OUTF]));spec=U([trk,fields,courts,runs,CLAY])
    slab=R(212.2,-57.75,254.6,22.8)
    paved=U([G['paved'],slab,R(300,-100,345,-26),R(428,-86,450,-42),FOOT.buffer(1.2)]).intersection(ext).difference(infield)
    paved=paved.difference(U([Polygon([(9,-88),(16,-68),(40,-59),(70,-61),(100,-71),(116,-86),(108,-96),(20,-96)])]))
    # front of the 1926 building, traced: tree shadows hide the edges there
    fb=R(-37.2,-97.3,-1.1,24.9);flare=Polygon([(-34,5.6),(-31,5),(-27,2.6),(-24,2.2),(-19.8,2.2),(-17,2.6),(-14.3,4.8),(-9,4.8),(-8,4.4),(-1.0,4.2),(-1.0,-6.6),(-9.9,-6.6),(-14.3,-6.9),(-17,-4.5),(-19.8,-4),(-24.2,-4),(-27,-4.4),(-31,-6.9),(-34,-7.4)])
    walk=U([R(-34,-97.3,-32.3,24.9),flare,R(-12.9,-27,-9.9,24.9),L_([(-11.3,-26.9),(-11.3,-39),(-10.4,-43),(-8,-45.8),(-4.5,-46.8),(0,-46.8)],3.1),Point(-17.2,-14).buffer(1.1),R(-17,-14.6,-12.8,-13.4),R(-19,15.8,-12.8,16.8),L_([(-13,-97.6),(-9,-95),(-5,-90.5),(-3,-85),(-2.6,-78)],2.0),R(-3.5,-88,0,-60)])
    paved=paved.difference(fb).union(walk.intersection(fb)).difference(Polygon([(100.6,157),(130.2,157),(130.2,129.2),(126,129.8),(118,131.8),(112,136.2),(106,140),(100.6,141.4)]))
    c_=R(65.7,18,84.2,36.8);paved=paved.difference(c_).union(R(72.0,18,74.7,37.2))
    # hangar site: the finished apron, without the earthworks of 2026
    paved=paved.difference(R(218.5,96,356,190)).union(U([R(278,177,318,191.5),R(318,143,322,178),R(193.6,166.3,279,169.6)]))
    paved=paved.buffer(.8,quad_segs=3).buffer(-1.25,quad_segs=3).buffer(.45,quad_segs=3).simplify(.07);paved=U([Polygon(g.exterior,[h for h in g.interiors if Polygon(h).area>4]) for g in shapely.get_parts(paved) if g.area>3])
    st=R(-55,-97,-26.0,196);paved=paved.difference(st).union(U([ROAD.intersection(st),R(-34.1,-97,-32.3,196).difference(DRIVE),DRIVE,R(-49.9,-97,-48.3,196),flare,L_([(-41,-6.5),(-55,-4)],7),L_([(-41,-20.5),(-55,-20.5)],3.6),L_([(-41,-46.5),(-55,-46.5)],4)]).intersection(st));O=O.difference(DRIVE).union(ROAD.intersection(st));A=A.union(DRIVE).difference(ROAD.intersection(st)).difference(R(-38,-97,-26,20.4)).difference(R(-55,-97,-44.8,196))
    lot=R(-25.4,40,-19,188).difference(U([R(-25.6,118.3,-20.6,121.8),R(-25.6,180,-20.6,183.6)]).buffer(-.8).buffer(.8));paved=paved.union(lot);A=A.union(lot);O=O.difference(lot)
    pl,SQ=planting(m,paved);cut=U([spec,FOOT,*SQ,*pl]);pv=paved.difference(cut).buffer(0)
    asph=pv.intersection(A).difference(slab).buffer(0);old=pv.intersection(O).difference(asph);conc=pv.difference(U([asph,old]))
    ring=Point(73,52.5).buffer(15.3,24);ri=Point(73,52.5).buffer(9.3,24);plz=conc.intersection(ring);conc=conc.difference(ring)
    grass=ext.difference(U([pv.buffer(0),spec.difference(infield) if 0 else spec.difference(infield.difference(U([Dz,R(350,-121.5,424,-4.5).intersection(oval(-1.5)),R(362,-3.1,410,-1.9)]))),FOOT,*pl]))
    lay(m,'asphalt',asph);lay(m,'oldasphalt',old);lay(m,'concrete',conc);lay(m,'plaza',plz.difference(ri));lay(m,'concrete',plz.intersection(ri));lay(m,'grass',grass);lay(m,'grassfar',B(-900,-1100,1500,1100).difference(ext.buffer(-.5)),-.15,60)
    lay(m,'curb',asph.boundary.intersection(G['paved'].boundary.buffer(.5)).buffer(.085,cap_style=2).difference(FOOT.buffer(.5)),.045,6)
    sports(m);w,fill=stripes(asph);w=stops(m,asph,w);w=[r for r in w if not ADA_.contains(Point(r[0],r[1]))];marks(m,asph);print('stripes',len(w));quads(m,'linewhite',w)
    Yw=G['yellow'];Yw=Yw[shapely.contains_xy(asph,Yw[:,0],Yw[:,1])&(Yw[:,2]<12)];Yw[:,3]=Yw[:,3].clip(.3,1.2);quads(m,'lineyellow',Yw,.028)
    arrows(m);fences(m);lights(m,asph);neighbours(m);front(m)
