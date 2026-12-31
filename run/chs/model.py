import sys,time,json,os;sys.path.insert(0,'/Users/d/Code/Charlotte/src');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pickle
from campus.geom import Model,write_glb
from campus.plan import build
from campus import stuff,looks
import bld
H=os.path.dirname(os.path.abspath(__file__));t=time.time()
m=Model();build(m,bld.ALL)
print('build',round(time.time()-t,1),'missed',len(getattr(m,'missed',[])));[print('  ',x) for x in getattr(m,'missed',[])]
for b in bld.ALL:
    for l in b['levels']:
        if l.get('nodoor'): print('no door',b['name'],l['nodoor'])
import extras;extras.add(m)
if os.path.exists(H+'/ground.py'): import ground;ground.add(m)
J=m.join()
for (lay,mat),a in J.items(): # outer walls run on into the ground, so no sky shows under them
    if lay.endswith('|x') and lay!='SITE|x' and mat.split('#')[0] in('brick','brickband','splitband','splitface','whitetrim','concrete'):
        q=abs(a[0][:,2])<.003;a[0][q,2]-=.12;a[2][q,1]-=.12
P=stuff.prototypes();print('tris',sum(len(v[3]) for v in J.values()),'verts',sum(len(v[0]) for v in J.values()),'inst',sum(map(len,m.inst.values())),round(time.time()-t,1))
M=json.load(open(H+'/out/mats.json'));used={k[1].split('#')[0] for k in J}|{x[0].split('#')[0] for k in m.inst for x in P[k[1]]};print('unknown materials',used-set(M))
pickle.dump((J,m.inst,m.rooms,{b['name']:b['title'] for b in bld.ALL}|dict(BR='Bridge',CP='Canopies',ST='Stadium',SITE='Grounds',CTX='Neighbours')),open(H+'/out/model.pkl','wb'))
light=None
if os.path.exists(H+'/out/light.npy') and '--plain' not in sys.argv:
    back,ib=pickle.load(open(H+'/out/probes.pkl','rb'));R=np.load(H+'/out/light.npy').astype('f4').clip(0,50);enc=lambda a:(np.sqrt(np.clip(a,0,4)/4)*255+.5).astype('u1');LAMP=float(os.environ.get('LAMP','1'))
    day,lamp=R[:,0]+R[:,1],R[:,2]*LAMP;same=all(k in back and len(back[k])==len(v[0]) for k,v in J.items() if not M[k[1].split('#')[0]].get('glow'))
    if same: light={k:(enc(day[i]),enc(lamp[i])) for k,i in back.items()};light['inst']={k:np.c_[enc((day[a:a+n]+day[a+n:a+2*n])/2),enc((lamp[a:a+n]+lamp[a+n:a+2*n])/2)] for k,(a,n) in ib.items()}
    else: print('light is stale: run light.py')
write_glb(H+'/out/chs.glb',J,M,P,m.inst,light,H+'/out',extra=dict(rooms=m.rooms,buildings={b['name']:b['title'] for b in bld.ALL}|dict(BR='Bridge',CP='Canopies',ST='Stadium',SITE='Grounds',CTX='Neighbours')))
print(os.path.getsize(H+'/out/chs.glb')/1e6,'MB',round(time.time()-t,1))
