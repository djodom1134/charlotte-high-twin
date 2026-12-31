"""Ground data from lidar and aerials -> gis/ground.pkl: height grid, paved polygons, clay, stripes, trees"""
import numpy as np,cv2,geo,pickle,json,shapely,sys,time
from scipy import ndimage as nd
from shapely.geometry import Polygon,MultiPolygon,box as B
from shapely.ops import unary_union
sys.path.insert(0,'/Users/d/Code/Charlotte/src');import bld
X0,X1,Y0,Y1=-62,640,-430,320;T=time.time()
P=np.load('gis/pts.npy',mmap_mode='r');P=np.array(P[(P[:,0]>X0-20)&(P[:,0]<X1)&(P[:,1]>Y0)&(P[:,1]<Y1+20)&(P[:,2]>-4)&(P[:,2]<42)&(P[:,3]<7)])
foot=unary_union([b['foot'] for b in bld.ALL])
# --- height of the ground, 2 m cells
r=2.0;W,Hh=int((X1-X0)/r),int((Y1-Y0)/r);g=P[P[:,3]==2];i=((Y1-g[:,1])/r).astype(int).clip(0,Hh-1)*W+((g[:,0]-X0)/r).astype(int).clip(0,W-1)
n=np.bincount(i,minlength=W*Hh);s=np.bincount(i,g[:,2],minlength=W*Hh);D=np.where(n>0,s/np.maximum(n,1),np.nan).reshape(Hh,W)
k=np.isnan(D);d0=np.where(k,0,D);w=(~k).astype(float);D=np.where(nd.gaussian_filter(w,2.0)>.02,nd.gaussian_filter(d0,2.0)/np.maximum(nd.gaussian_filter(w,2.0),1e-6),np.nan)
j=nd.distance_transform_edt(np.isnan(D),return_distances=False,return_indices=True);D=nd.gaussian_filter(D[tuple(j)],1.5);print('dtm',D.min(),D.max(),round(time.time()-T,1))
# --- top surface, .5 m
q=.5;w5,h5=int((X1-X0)/q),int((Y1-Y0)/q);o=np.argsort(P[:,2]);H=np.full((h5,w5),-9.,np.float32);H[((Y1-P[o,1])/q).astype(int).clip(0,h5-1),((P[o,0]-X0)/q).astype(int).clip(0,w5-1)]=P[o,2];np.save('gis/top.npy',H)
# --- paved
S=np.load('gis/seg.npy').astype(np.uint8);res=.25
def rast(g,grow=0):
    M=np.zeros(S.shape,np.uint8)
    for p in shapely.get_parts(g): cv2.fillPoly(M,[np.round((np.array(p.exterior.coords)-[X0,Y1])*[1,-1]/res).astype(np.int32)],1)
    return M
sports=unary_union([B(340,-160,432,30),B(412,48,450,122),B(338,-298,412,-222),B(438,-30,450,32)])
bad=((S==4)&(rast(sports)==0))|(rast(foot.buffer(.4))>0)
nb=nd.distance_transform_edt(bad,return_distances=False,return_indices=True);S=S[tuple(nb)]
pav=((S==2)|(S==3)).astype(np.uint8);K=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
pav=cv2.morphologyEx(cv2.morphologyEx(pav,cv2.MORPH_OPEN,K(5)),cv2.MORPH_CLOSE,K(7))
def poly(M,small=6,tol=.16,hole=2.5):
    M=(cv2.GaussianBlur(cv2.resize(M.astype(np.float32),None,fx=2,fy=2,interpolation=1),(0,0),2.2)>.5).astype(np.uint8)
    cs,h=cv2.findContours(M,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE);out=[];f=lambda c:(c[:,0]+.5)*[res/2,-res/2]+[X0,Y1]
    for a,c in enumerate(cs):
        if h[0][a][3]>=0 or len(c)<8: continue
        g=Polygon(f(c)).buffer(0)
        if g.area<small: continue
        b=h[0][a][2];hs=[]
        while b>=0:
            if len(cs[b])>7:
                t=Polygon(f(cs[b])).buffer(0)
                if t.area>hole: hs.append(t)
            b=h[0][b][0]
        out.append(g.difference(unary_union(hs)))
    return shapely.simplify(unary_union(out),tol).buffer(0)
clay=poly(cv2.morphologyEx((S==5).astype(np.uint8),cv2.MORPH_CLOSE,K(9)),20)
paved=poly(pav);print('paved',round(paved.area),'clay',round(clay.area),round(time.time()-T,1))
# --- painted stripes: thin bright marks, both years
def marks(name):
    ppm=16;out=[];ye=[]
    for x in range(X0,X1,100):
        for y in range(-345,Y1,100):
            t=B(x,y,x+100,y+100)
            if not t.intersects(paved): continue
            im=geo.ortho(name,x-6,y-6,x+106,y+106,ppm);lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);L=lab[...,0]
            bg=cv2.medianBlur(cv2.resize(im,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),21);bg=cv2.resize(cv2.cvtColor(bg,cv2.COLOR_BGR2LAB),(L.shape[1],L.shape[0])).astype(np.float32)
            for M,O,wm in(((L-bg[...,0]>20)&(abs(lab[...,2]-128)<14),out,.75),((lab[...,2]-bg[...,2]>13)&(L-bg[...,0]>12),ye,1.4)):
                n,lb,st,ce=cv2.connectedComponentsWithStats(M.astype(np.uint8),connectivity=8)
                for a in range(1,n):
                    if st[a,4]<50 or st[a,4]>30000: continue
                    sl=lb[st[a,1]:st[a,1]+st[a,3],st[a,0]:st[a,0]+st[a,2]]==a;v,u=np.nonzero(sl);(cx,cy),(p,q_),an=cv2.minAreaRect(np.c_[u,v].astype(np.float32))
                    if p<q_: p,q_,an=q_,p,an+90
                    l,wd=p/ppm,q_/ppm
                    if l<1.8 or wd>wm or l/max(wd,.05)<3 or len(u)<.45*p*max(q_,1): continue
                    X=(cx+st[a,0]+.5)/ppm+x-6;Y=y+106-(cy+st[a,1]+.5)/ppm;an=(-an)%180
                    if not(x<=X<x+100 and y<=Y<y+100): continue
                    for z in(0,90,180):
                        if abs(an-z)<5: an=z%180
                    O.append((X,Y,l,wd,an))
    return np.array(out),np.array(ye)
A,Ya=marks('2026');Bm,Yb=marks('2024')
def merge(a,b):
    from scipy.spatial import cKDTree
    d,_=cKDTree(a[:,:2]).query(b[:,:2]);return np.r_[a,b[d>1.1]]
W_,Y_=merge(A,Bm),merge(Ya,Yb);print('marks',len(A),len(Bm),len(W_),'yellow',len(Y_),round(time.time()-T,1))
# --- trees: tall things that are not buildings, green in 2026
gz=cv2.resize(D.astype(np.float32),(w5,h5));C=np.where(H>-8,H-gz,0);F=json.load(open('gis/foot_local.json'));allf=unary_union([foot.buffer(1.2)]+[Polygon(f['p']).buffer(1.5) for f in F])
M=np.zeros(C.shape,np.uint8)
for p in shapely.get_parts(allf): cv2.fillPoly(M,[np.round((np.array(p.exterior.coords)-[X0,Y1])*[1,-1]/q).astype(np.int32)],1)
C[M>0]=0;C=cv2.morphologyEx(cv2.dilate(C,np.ones((3,3))),cv2.MORPH_OPEN,np.ones((3,3)));cs=cv2.GaussianBlur(C,(0,0),1.4)
im=geo.ortho('2026',X0,Y0,X1,Y1,2);im4=geo.ortho('2024',X0,Y0,X1,Y1,2);G=lambda a:cv2.blur((2.*a[...,1]-a[...,0]-a[...,2]),(5,5));gr=np.maximum(G(im),0);g4=np.maximum(G(im4),0)
pk=(cs==cv2.dilate(cs,np.ones((9,9))))&(cs>1.6);vy,vx=np.nonzero(pk);tr=[]
for v,u in zip(vy,vx):
    a=C[max(0,v-14):v+15,max(0,u-14):u+15];cr=np.sqrt((a>.45*C[v,u]).sum()*q*q/np.pi)
    if gr[v,u]<9 and g4[v,u]<9: continue
    tr.append((X0+(u+.5)*q,Y1-(v+.5)*q,float(C[max(0,v-1):v+2,max(0,u-1):u+2].max()),float(cr),float(gr[v,u])))
tr=np.array(tr);print('trees',len(tr),round(time.time()-T,1))
pickle.dump(dict(dtm=D,ext=(X0,X1,Y0,Y1),paved=paved,clay=clay,white=W_,yellow=Y_,trees=tr),open('gis/ground.pkl','wb'))
o=geo.ortho('2026',X0,Y0,X1,Y1,3)
f=lambda x,y:(int((x-X0)*3),int((Y1-y)*3))
for p in shapely.get_parts(paved):
    for rg in[p.exterior,*p.interiors]: cv2.polylines(o,[np.array([f(*c) for c in rg.coords])],True,(255,0,255),1)
for x,y,l,wd,a in W_: c,s=np.cos(np.radians(a))*l/2,np.sin(np.radians(a))*l/2;cv2.line(o,f(x-c,y-s),f(x+c,y+s),(0,0,255),1)
for x,y,h,cr,_ in tr: cv2.circle(o,f(x,y),int(cr*3),(0,255,255) if h>6 else (255,255,0),1)
cv2.imwrite('sheets/g1.jpg',geo.grid(o,X0,Y1,3,20)[:2010,:2000])
