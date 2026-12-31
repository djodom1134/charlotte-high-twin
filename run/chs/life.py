"""life.py: people, cars, grass blades and flags for the viewer -> out/life/life.json + life.bin (after model.py and light.py)
Walking routes come from a raster of everything solid between knee and head height; seats come from the chairs in the model;
parked cars stand in the bays read off the aerial. Everything here is invented life, kept apart from the measured campus."""
import sys,os,json,pickle,glob,numpy as np,cv2,shapely
from shapely.geometry import Polygon,Point,box as R
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra,connected_components
from scipy.spatial import cKDTree
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,'/Users/d/Code/Charlotte/src']
from campus import stuff
import bld,ground
O=H+'/out/life';J,I,ROOMS,_=pickle.load(open(H+'/out/model.pkl','rb'));P=stuff.prototypes();rng=np.random.default_rng(11);gz=lambda x,y:float(ground.z(x,y)[0])
AV=sorted(os.path.basename(f)[:-4] for f in glob.glob(O+'/*_*.npz'));STAFF=[a for a in AV if a.startswith('Business') or a in('Female_Adult_09','Female_Adult_14')];KID=[a for a in AV if a not in STAFF];print(len(AV),'avatars',len(STAFF),'staff')
CARS=dict(zip('020 046 042 028 021 014 008 026 013 007 038 017 035'.split(),(20,20,12,11,9,7,6,7,4,2,2,2,1)))
X0,Y0,X1,Y1=-62,-344,599,320
def tris(key): v,n,uv,t=J[key];return v[t]
def fill(mask,T,s,x0,y1,val=1):
    q=np.round(np.stack([(T[...,0]-x0)/s,(y1-T[...,1])/s],-1)*16).astype('i4')
    for a in q: cv2.fillConvexPoly(mask,a,val,cv2.LINE_8,4)
# ---- lawn mask and ground height for the grass blades
S=.25;lawn=np.zeros((int((Y1-Y0)/S),int((X1-X0)/S)),'u1');fill(lawn,tris(('SITE|x','grass')),S,X0,Y1,255);fill(lawn,tris(('SITE|x','field')),S,X0,Y1,120)
for k in J:
    if k[0].startswith('SITE') and k[1] in('concrete','plaza','asphalt','mulch','redbrick','track','clay','curb','brick'): fill(lawn,tris(k),S,X0,Y1,0)
cv2.imwrite(O+'/lawn.png',lawn);gx,gy=np.meshgrid(np.arange(X0,X1+1,2.),np.arange(Y0,Y1+1,2.));hgt=ground.z(gx.ravel(),gy.ravel()).reshape(gx.shape).astype('f4')
asph=np.zeros_like(lawn);fill(asph,tris(('SITE|x','asphalt')),S,X0,Y1,1)
isin=lambda m,x,y:m[np.clip(((Y1-np.asarray(y))/S).astype(int),0,m.shape[0]-1),np.clip(((np.asarray(x)-X0)/S).astype(int),0,m.shape[1]-1)]
# ---- parked cars
from collections import defaultdict
rows=defaultdict(list);stalls=[]
for x,y,l,_w,a in ground.ROWS: rows[(int(a),round(float(y if a==90 else x),1),round(float(l),1))].append(float(x if a==90 else y))
band=[(k[0],k[1],k[2],min(v),max(v)) for k,v in rows.items()]
solid=np.array([m[:2,3] for (l,k),A in I.items() if l=='SITE|x' and k.startswith(('oak','royal','sabal','foxtail','far','lamp','globe','bush')) for m in A]);ST=cKDTree(solid);sq=np.stack(np.meshgrid(np.linspace(-.95,.95,5),np.linspace(-2.2,2.2,9)),-1).reshape(-1,2)
for (a,mid,l),v in rows.items():
    v=sorted(v)
    if l<4: continue
    for p,q in zip(v[:-1],v[1:]):
        if not 2.3<q-p<3.3: continue
        c=(p+q)/2;best=0
        for s in(1,-1):
            e=mid+s*l/2;Q=(c,e+s*1.4) if a==90 else(e+s*1.4,c)
            if any(b[0]==a and b[1]!=mid and abs(b[1]-(mid+s*(l/2+b[2]/2)))<1.9 and b[3]-1<c<b[4]+1 for b in band) or not isin(asph,*Q): best=s;break
        x,y=(c,mid) if a==90 else(mid,c);w=sq if a==90 else sq[:,::-1]
        if isin(asph,x+w[:,0],y+w[:,1]).mean()<.97 or ST.query((x,y))[0]<1.9 or ground.ADA_.contains(Point(x,y)): continue
        stalls.append((x,y,a,best or 1))
S_=np.array(stalls);keep=[]
for i,s in enumerate(S_):
    if not any(np.hypot(*(S_[j,:2]-s[:2]))<2.2 for j in keep): keep.append(i)
S_=S_[keep];near=np.hypot(S_[:,0]-100,S_[:,1]-60);full=np.interp(near,[60,140,260,400],[.93,.85,.6,.3]);PAINT=['e9eaea']*5+['15171a']*4+['8b9095']*4+['4c5157']*4+['b3b7ba']*3+['6d1318']*2+['17315c']*2+['27506f','8a1f1c','3a4a3f','a59a83','c2a25a'];CN=list(CARS);cars=[]
for (x,y,a,s),f in zip(S_,full):
    if rng.random()>f: continue
    n=rng.choice(CN,p=np.array(list(CARS.values()))/sum(CARS.values()));nose=s*(1 if rng.random()<.86 else -1);yaw={(90,1):180,(90,-1):0,(0,1):90,(0,-1):-90}[(int(a),int(nose))]+rng.normal(0,1.1);off=rng.normal(0,.09);sl=rng.normal(0,.14)-.1*nose
    dx,dy=(off,sl) if a==90 else(sl,off);cars.append([CN.index(n),round(x+dx,2),round(y+dy,2),round(gz(x,y)+.012,3),round(np.radians(yaw),3),int(PAINT[rng.integers(len(PAINT))],16),round(float(rng.random()),2)])
CN+=['268','005']
for y in(52,65.5,79,92.5): cars.append([CN.index('268'),-39.95,y,round(gz(-39.95,y)+.03,3),round(np.pi,3),0xffffff,.05])
cars+=[[CN.index('005'),94.,71.5,.09,1.2,0xf2f2ee,.1]]
print('stalls',len(S_),'cars',len(cars))
# ---- light at a point: the baked light of the closest floor vertex
back,_ib=pickle.load(open(H+'/out/probes.pkl','rb'));L=np.load(H+'/out/light.npy').astype('f4').clip(0,50);LV=[];LI=[]
for k,i in back.items():
    v,n=J[k][0],J[k][1];s=(n[:,2]>.9);LV.append(v[s]);LI.append(i[s])
LV,LI=np.concatenate(LV),np.concatenate(LI);LK=cKDTree(LV*[1,1,4]);LAMP=float(os.environ.get('LAMP','1.8'))
def lit(p):
    d,j=LK.query(np.asarray(p,float)*[1,1,4],k=6);w=1/(d+.15);w/=w.sum(-1,keepdims=True);q=L[LI[j]];day=((q[...,0,:]+q[...,1,:])*w[...,None]).sum(-2);lamp=(q[...,2,:]*w[...,None]).sum(-2)*LAMP;return np.r_[day.mean(-1) if day.ndim>1 else day,lamp].round(3).tolist() if 0 else np.concatenate([day,lamp],-1).round(3).tolist()
# ---- free floor, one raster per storey
G=.2;gx0,gy1,gx1,gy0=-37,205,480,-175;sh=(int((gy1-gy0)/G),int((gx1-gx0)/G));px=lambda x,y:(int((gy1-y)/G),int((x-gx0)/G));xy=lambda r,c:(gx0+(c+.5)*G,gy1-(r+.5)*G)
FLOOR={0:'plaza concrete redbrick'.split()}
allT={k:tris(k) for k in J};inst={}
for (l,n),A in I.items():
    for part in P[n]:
        v=np.asarray(part[1],float)[np.asarray(part[4])]
        for m in A: m=np.asarray(m);inst.setdefault(l,[]).append(v@m[:3,:3].T+m[:3,3])
def raster(layers,zf,poly=None,floor=None):
    """free cells and clearance in metres around height zf (a number, or 'g' for the ground)"""
    ob=np.zeros(sh,'u1');T=[allT[k] for k in J if k[0] in layers and k[1] not in('grass','asphalt','field','linewhite','lineyellow','curb')]+[t for l in layers for t in inst.get(l,[])]
    T=np.concatenate(T);lo,hi=T[...,2].min(1),T[...,2].max(1);c=T.mean(1);b=np.full(len(T),zf) if zf!='g' else ground.z(c[:,0],c[:,1]);s=(hi>b+.17)&(lo<b+1.75)&(c[:,0]>gx0-2)&(c[:,0]<gx1+2)&(c[:,1]>gy0-2)&(c[:,1]<gy1+2);T=T[s]
    q=np.round(np.stack([(T[...,0]-gx0)/G,(gy1-T[...,1])/G],-1)*16).astype('i4');[cv2.fillConvexPoly(ob,a,1,cv2.LINE_8,4) for a in q];cv2.polylines(ob,list(q),True,1,1,cv2.LINE_8,4)
    fl=np.zeros(sh,'u1')
    if floor is not None:
        for k in floor: fill(fl,allT[k],G,gx0,gy1,1)
    else: [cv2.fillPoly(fl,[np.round(np.array([[(x-gx0)/G,(gy1-y)/G] for x,y in p])*16).astype('i4')],1,cv2.LINE_8,4) for p in poly]
    return nd.distance_transform_edt((fl>0)&(ob==0))*G
def graph(cl,m):
    ok=cl>m;ix=np.full(sh,-1);ix[ok]=np.arange(ok.sum());rc=np.argwhere(ok);w=1+1.6*np.exp(-(cl[ok]-m)/.45);A=[];B=[];W=[]
    for dr,dc,d in((0,1,1),(1,0,1),(1,1,1.414),(1,-1,1.414)):
        a=ix[max(0,-dr):sh[0]-max(0,dr),max(0,-dc):sh[1]-max(0,dc)];b=ix[max(0,dr):,max(0,dc):sh[1]+min(0,dc)] if dc>=0 else ix[dr:,:sh[1]+dc];a=a if dc>=0 else ix[:sh[0]-dr,-dc:];s=(a>=0)&(b>=0);A.append(a[s]);B.append(b[s]);W.append(d*(w[a[s]]+w[b[s]])/2)
    n=len(rc);g=coo_matrix((np.concatenate(W),(np.concatenate(A),np.concatenate(B))),(n,n)).tocsr();g=g+g.T;return g,rc,ix,cl[ok]
def loop(rc,pred,a,b,cl,wide=.5):
    """out along the right-hand side, back along the other"""
    p=[b]
    while p[-1]!=a:
        q=pred[p[-1]]
        if q<0: return None
        p.append(q)
    p=np.array([xy(*rc[i]) for i in p[::-1]]);p=nd.gaussian_filter1d(p,5,axis=0,mode='nearest')
    if len(p)<12: return None
    d=np.gradient(p,axis=0);d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6);r=np.c_[d[:,1],-d[:,0]];c=np.array([cl[px(*q)] for q in p]);o=np.clip(nd.minimum_filter1d(c,9)-.32,.05,wide)[:,None];o=nd.gaussian_filter1d(o,6,axis=0)
    k=np.r_[p+r*o,(p-r*o)[::-1]];s=np.r_[0,np.cumsum(np.hypot(*np.diff(np.r_[k,k[:1]],axis=0).T))];n=int(s[-1]/.4);u=np.linspace(0,s[-1],n,endpoint=False);k2=np.r_[k,k[:1]];k=np.c_[np.interp(u,s,k2[:,0]),np.interp(u,s,k2[:,1])];return nd.gaussian_filter1d(k,1.6,axis=0,mode='wrap')
loops=[];people=[];SHIRT=[None]*7+['1d2f5e']*5+['d9a62b']*3+['e8e8e6']*4+['22252b']*4+['7d8791']*3+['8c2f39','2f6b52','6e9bc4','b56b7e','5a4a7a','c9793f','3e7f8c','a9c3a0'];PACK=['1c1f26']*5+['24304f']*4+['5b6470']*3+['7a2230','2d5a46','b0452f','3f6fa3','6b4a86','c9a23c','87909a','a8557a']
def person(kind,clip,lvl,staff=False,pack=.0,**k):
    a=str(rng.choice(STAFF if staff else KID));s=SHIRT[rng.integers(len(SHIRT))] if not staff else None
    d=dict(a=AV.index(a),c=clip,l=lvl,t=round(float(rng.random()),3),s=round(float(rng.uniform(.93,1.01) if not staff else 1),3),**k)
    if s: d['h']=int(s,16)
    if rng.random()<pack: d['p']=int(PACK[rng.integers(len(PACK))],16)
    people.append(d);return d
def walkers(k,z,lvl,every,fast=None):
    """evenly spread, one speed for the whole loop, so nobody runs into anybody"""
    n=len(k);le=n*.4;m=max(1,int(le/every*rng.uniform(.7,1.2)));zz=np.array(z if np.ndim(z) else [z]*n);i=len(loops);sp=round(float(rng.uniform(1.15,1.42)) if fast is None else fast,2);LL=lit(np.c_[k,zz])
    loops.append(dict(p=[[round(float(a),2),round(float(b),2),round(float(c),3)] for (a,b),c in zip(k,zz)],v=sp,l=LL));wide=1
    for j in range(m):
        ph=(j+rng.uniform(-.22,.22))/m;person('w','walk' if rng.random()<.6 else 'stroll',lvl,rng.random()<.06,.86,o=i,u=round(ph%1,4))
        if rng.random()<.32 and fast is None: people[-1]['e']=round(-.05,2);q=dict(people[-1]);person('w',q['c'],lvl,False,.86,o=i,u=round((ph-.75/le)%1,4),e=.3)
def groups(cl,z,lvl,n,clear=1.05,bias=None,rc=None):
    c=np.argwhere((cl>clear)&(cl<clear+1.4)) if rc is None else rc
    if not len(c): return
    done=[]
    for _ in range(n*6):
        if len(done)>=n: break
        x,y=xy(*c[rng.integers(len(c))])
        if any(np.hypot(x-a,y-b)<4 for a,b in done): continue
        done.append((x,y));k=int(rng.choice([1,2,3,4],p=[.24,.36,.27,.13]));zz=z(x,y) if callable(z) else z;t0=rng.uniform(0,6.28)
        if k==1: person('s','text' if rng.random()<.7 else 'idle',lvl,False,.7,x=round(x,2),y=round(y,2),z=round(zz,3),r=round(t0,2),i=lit((x,y,zz)));continue
        rad={2:.46,3:.58,4:.7}[k]
        for j in range(k):
            t=t0+j*2*np.pi/k+rng.uniform(-.15,.15);a,b=x+rad*np.cos(t),y+rad*np.sin(t);yaw=np.arctan2(y-b,x-a)+np.pi/2+rng.uniform(-.2,.2);person('s','talk' if j==0 else ['listen','listen','idle','text'][rng.integers(4)],lvl,False,.72,x=round(a,2),y=round(b,2),z=round(zz,3),r=round(float(yaw),2),i=lit((a,b,zz)))
# halls and lobbies: each building storey is one raster
for b in bld.ALL:
    for lv in sorted({int(r['level']) for r in ROOMS if r['b']==b['name']}):
        rs=[r for r in ROOMS if r['b']==b['name'] and int(r['level'])==lv and r['kind'] in('hall','lobby','cafeteria','media','gym')]
        for r in rs:
            po=r.get('poly') or [(r['box'][0],r['box'][1]),(r['box'][2],r['box'][1]),(r['box'][2],r['box'][3]),(r['box'][0],r['box'][3])];ar=Polygon(po).area
            lay={f"{b['name']}|{lv}",f"{b['name']}|x"};key=(b['name'],lv)
            cl=raster(lay,r['z'],[po]);x0,y0,x1,y1=r['box']
            if (cl>.42).sum()<60: continue
            g,rc,ix,c1=graph(cl,.42);nc,lb=connected_components(g,False);big=np.flatnonzero(lb==np.bincount(lb).argmax());a=big[0]
            d=dijkstra(g,indices=a);d[~np.isfinite(d)]=-1;a=int(d.argmax());done=0
            for t in range({'hall':3,'lobby':2}.get(r['kind'],1)):
                d,pr=dijkstra(g,indices=a,return_predecessors=True);d[~np.isfinite(d)]=-1;e=int(d.argmax()) if t==0 else int(rng.choice(big))
                if d[e]*G<7: continue
                k=loop(rc,pr,a,e,cl)
                if k is not None: walkers(k,r['z'],lv,6.5 if t==0 else 18);done+=1
                a=int(rng.choice(big))
            groups(cl,r['z'],lv,int(np.clip(ar/(95 if r['kind']!='gym' else 300),1 if r['kind']!='media' else 0,8)),.8)
for q in ROOMS: q.pop('_',None)
print('indoor loops',len(loops),'people',len(people))
# courtyard and walks
fl=[k for k in J if k[0] in('SITE|x','BR|x') and k[1] in FLOOR[0]];cl=raster({k[0] for k in J if k[0].endswith('|x')},'g',floor=fl);foot=np.zeros(sh,'u1')
for b in bld.ALL:
    for p in shapely.get_parts(b['foot']): cv2.fillPoly(foot,[np.round(np.array([[(x-gx0)/G,(gy1-y)/G] for x,y in p.exterior.coords])*16).astype('i4')],1,cv2.LINE_8,4)
cl[foot>0]=0;g,rc,ix,c1=graph(cl,.5);nc,lb=connected_components(g,False);sz=np.bincount(lb);good=np.flatnonzero(sz[lb]>4000);co=np.array([xy(*q) for q in rc[good]]);core=good[(co[:,0]>-36)&(co[:,0]<200)&(co[:,1]>-30)&(co[:,1]<120)&(c1[good]>.9)];n0=len(loops);print('outdoor cells',len(rc),'large areas',(sz>4000).sum(),'core',len(core))
for t in range(46):
    a=int(rng.choice(core if t<34 else good));d,pr=dijkstra(g,indices=a,return_predecessors=True,limit=900);c=core if t<34 else good;c=c[(d[c]*G>28)&(d[c]*G<120)]
    if not len(c): continue
    k=loop(rc,pr,a,int(rng.choice(c)),cl,.9)
    if k is not None: walkers(k,ground.z(k[:,0],k[:,1])+.03,0,25)
cr=rc[core];groups(cl,lambda x,y:gz(x,y)+.03,0,46,rc=cr[c1[core]<4])
print('outdoor loops',len(loops)-n0,'people',len(people))
# around the running track
e=lambda t:(386.7+np.cos(t)*34,-64.8+np.sin(t)*34)
for o in(3.2,6.6):
    q=ground.oval(o).exterior;n=int(q.length/.4);k=np.array([q.interpolate(i*.4).coords[0] for i in range(n)]);walkers(k,ground.z(k[:,0],k[:,1])+.05,0,46)
# seats
def room_at(x,y,l,b): return next((i for i,r in enumerate(ROOMS) if r['b']==b and int(r['level'])==l and r['box'][0]-.1<x<r['box'][2]+.1 and r['box'][1]-.1<y<r['box'][3]+.1),None)
busy={};packs=[];v=np.concatenate([np.asarray(x[1])[np.asarray(x[4])].reshape(-1,3) for x in P['cafe'] if x[0]=='plasticblue']);sc=[]
for q in v[(v[:,2]>.35)]:
    for s in sc:
        if np.hypot(*(np.mean(s,0)[:2]-q[:2]))<.3: s.append(q);break
    else: sc.append([q])
CAFE=[np.array(s).max(0)*.5+np.array(s).min(0)*.5 for s in sc];print('stools at a cafeteria table',len(CAFE),np.round(CAFE[:2],2).tolist())
M=lambda A:np.asarray(A,float)
desks={l:cKDTree(np.array([M(a)[:2,3] for a in A])) for (l,k),A in I.items() if k=='desk'}
for (l,k),A in I.items():
    if k not in('chair','chairgrey','officechair','cafe','stool'): continue
    b,lv=l.split('|');lv=int(lv) if lv.isdigit() else 0
    for a in A:
        a=M(a);x,y,z=a[:3,3];yaw=np.arctan2(a[1,0],a[0,0]);i=room_at(x,y,lv,b)
        if i not in busy: r=ROOMS[i] if i is not None else {'kind':''};on=rng.random()<(.7 if r['kind'] in('class','lab','music','cafeteria') else .5);busy[i]=rng.uniform(.6,.92) if on else 0
        f=busy[i]
        if k=='cafe':
            for s in CAFE:
                if rng.random()<.5:
                    p=a[:3,:3]@s+a[:3,3];d=a[:3,:3]@np.array([0,-np.sign(s[1]),0]);person('t','desk' if rng.random()<.5 else 'desk2',lv,False,.0,x=round(p[0]+d[0]*-.03,2),y=round(p[1]-d[1]*.03,2),z=round(z,3),r=round(float(np.arctan2(d[1],d[0])+np.pi/2),2),i=lit((p[0],p[1],z)))
            continue
        if rng.random()>f*(1 if k!='stool' else .7): continue
        dk=l in desks and desks[l].query((x,y))[0]<1.0;staff=k=='officechair';bk=a[:2,1]
        person('t',('desk' if rng.random()<.65 else 'desk2') if dk or staff or k=='stool' else 'sit',lv,staff,.0,x=round(x+bk[0]*.06,2),y=round(y+bk[1]*.06,2),z=round(z+(.17 if k=='stool' else .02 if staff else 0),3),r=round(float(yaw),2),i=lit((x,y,z)))
        if not staff and k!='stool' and rng.random()<.62: sd=a[:2,0]*(1 if rng.random()<.8 else -1);packs.append([round(x+sd[0]*.43+bk[0]*.1,2),round(y+sd[1]*.43+bk[1]*.1,2),round(z,3),round(float(yaw+rng.normal(0,.35)),2),int(PACK[rng.integers(len(PACK))],16),*lit((x,y,z)),lv])
for (l,k),A in I.items():
    if k!='whiteboard': continue
    b,lv=l.split('|');lv=int(lv)
    for a in A:
        a=M(a);p=a[:3,:3]@np.array([rng.choice([-1.25,1.25]),-.85,0])+a[:3,3];i=room_at(p[0],p[1],lv,b)
        if i is None or not busy.get(i) or busy.get((i,'t')): continue
        busy[(i,'t')]=1;person('s','teach',lv,True,x=round(p[0],2),y=round(p[1],2),z=round(ROOMS[i]['z'],3),r=round(float(np.arctan2(a[1,0],a[0,0])),2),i=lit((p[0],p[1],ROOMS[i]['z'])))
# on the planter walls of the courtyard
import ast
src=open(H+'/ground.py').read();s=src.index('brick=[[(13.5,68.5)')+6;dep=0
for e_ in range(s,len(src)):
    dep+=src[e_]=='[';dep-=src[e_]==']'
    if dep==0: break
try: PL=ast.literal_eval(src[s:e_+1])
except Exception as ex: PL=[];print('planters',ex)
T=np.concatenate([allT[k] for k in J if k[0]=='SITE|x' and k[1] in('coping','sill','brick','curb')]);cT=T.mean(1);n=0
for p in PL:
    q=Polygon(p);q=q if q.exterior.is_ccw else Polygon(p[::-1]);c=np.array(q.exterior.coords)
    for a,b in zip(c[:-1],c[1:]):
        le=np.hypot(*(b-a));t=.9
        while t<le-.9:
            if rng.random()<.34:
                d=(b-a)/le;o=np.array([d[1],-d[0]]);m=a+d*t;s=np.hypot(cT[:,0]-m[0],cT[:,1]-m[1])<.8;top=T[s][...,2].max() if s.any() else 0
                if .35<top<.85: x,y=m-o*.02;person('t','sit',0,False,.25,x=round(x,2),y=round(y,2),z=round(float(top)-.45,3),r=round(float(np.arctan2(o[1],o[0])+np.pi/2),2),i=lit((m[0]+o[0]*.6,m[1]+o[1]*.6,.05)));n+=1;t+=.35
            t+=.6
print('on planters',n)
# ---- pack meshes
raw=bytearray();idx={}
def put(a,t):
    a=np.ascontiguousarray(a.astype(t))
    while len(raw)%4: raw.append(0)
    o=len(raw);raw.extend(a.tobytes());return [o,t,int(a.size)]
i4=lambda n:np.c_[np.round(n*127).clip(-127,127),np.zeros(len(n))]
av=[]
for a in AV:
    d=np.load(f'{O}/{a}.npz');q=json.loads(str(d['info']));e=dict(name=a,**q,F=put(d['F'],'f2'),shape=list(d['F'].shape),lod=[],pack=dict(v=put(d['pv'],'f4'),n=put(i4(d['pn']),'i1'),c=put(d['pc'],'u1'),t=put(d['pt'],'u2')))
    for i in range(3): e['lod'].append(dict(v=put(d[f'v{i}'],'f4'),n=put(i4(d[f'n{i}']),'i1'),uv=put(d[f'uv{i}'].clip(0,1)*65535,'u2'),j=put(d[f'j{i}'],'u1'),w=put(d[f'w{i}'],'u1'),t=put(d[f't{i}'],'u2')))
    del e['bones'];av.append(e)
cr_=[]
for c in CN:
    d=np.load(f'{O}/car{c}.npz');e=dict(name=c,lod=[],size=(d['v0'].max(0)-d['v0'].min(0)).round(2).tolist())
    for i in range(3): u=d[f'uv{i}'];e['lod'].append(dict(v=put(d[f'v{i}'],'f4'),n=put(i4(d[f'n{i}']),'i1'),uv=put(u,'f4'),c=put(np.c_[d[f'c{i}'],np.full(len(u),255)],'u1'),k=put(np.c_[d[f'k{i}'],np.full(len(u),255)],'u1'),t=put(d[f't{i}'],'u4'),g=put(d[f'g{i}'],'u4')))
    cr_.append(e)
fx,fy=-17.0,-13.8;json.dump(dict(avatars=av,cars=cr_,park=cars,people=people,loops=loops,packs=packs,lawn=dict(x0=X0,y1=Y1,s=S,w=lawn.shape[1],h=lawn.shape[0]),height=dict(x0=X0,y0=Y0,s=2,w=hgt.shape[1],h=hgt.shape[0],d=put(hgt,'f4')),flag=[fx,fy,round(gz(fx,fy),3),10.7]),open(O+'/life.json','w'),separators=(',',':'));open(O+'/life.bin','wb').write(raw)
from collections import Counter
print('people',len(people),Counter(p['c'] for p in people),'packs on floor',len(packs),'bin',round(len(raw)/1e6,1),'MB json',round(os.path.getsize(O+'/life.json')/1e6,1))
