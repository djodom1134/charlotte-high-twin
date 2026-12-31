"""light.py [samples]: bake -> out/light.npz used by model.py --light"""
import sys,os,json,pickle,subprocess,numpy as np,cv2,time
sys.path.insert(0,'/Users/d/Code/Charlotte/src');from campus import stuff
H=os.path.dirname(os.path.abspath(__file__));O=H+'/out';J,I,_,_=pickle.load(open(O+'/model.pkl','rb'));M=json.load(open(O+'/mats.json'));P=stuff.prototypes();S=sys.argv[1] if len(sys.argv)>1 else '64'
def rgb(n):
    b=n.split('#')[0];s=M[b]
    if '#' in n: c=np.array([int(n.split('#')[1][i:i+2],16) for i in(0,2,4)])/255;return np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4)
    if 'image' in s: c=cv2.resize(cv2.imread(f"{O}/{s['image']}")[...,:3],(64,64),interpolation=3)[...,::-1]/255.;return np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4).mean((0,1))
    return np.array(s.get('color',(.6,.6,.6)))
skip=lambda n:M[n.split('#')[0]].get('alpha',1)<1 or M[n.split('#')[0]].get('cutout') or n.startswith('line')
names=sorted({k[1] for k in J}|{x[0] for p in P.values() for x in p});ix={n:i for i,n in enumerate(names)};D=dict(mat_names=np.array(names),mat_rgb=np.array([np.clip(rgb(n),0,.9) for n in names]),mat_glow=np.array([M[n.split('#')[0]].get('glow',0)*{'highbay':7,'downlight':16,'houselight':45,'led':.2}.get(n,1) for n in names],float))
by={}
for (l,n),a in J.items():
    if not skip(n) and not l.split('|')[1].startswith('c'): by.setdefault(ix[n],[]).append(a)
for i,L in by.items(): o=np.cumsum([0]+[len(a[0]) for a in L]);D[f's{i}_v']=np.concatenate([a[0] for a in L]);D[f's{i}_t']=np.concatenate([a[3]+k for a,k in zip(L,o)])
D['soup']=np.array(sorted(by));use=[]
OUT=('royal','foxtail','sabal','oak','far','hedge','bush','grass','stad','soccer','lamp','globe','bell','bollard','chair','stool','monitor','stand','diffuser','exit','ext','pole_')
for (l,k),A in I.items():
    if not k.startswith(OUT): use.append(k);D.setdefault('i_'+k,[]).extend(A)
use=sorted(set(use));D['protos']=np.array(use)
for k in use:
    ms=[]
    for n,v,_n,_u,t in [x for x in P[k] if not skip(x[0])]:
        if k in('troffer','downlight','highbay','houselight','diffuser') and n not in('troffer','downlight','highbay','houselight'): continue
        if n in('troffer','downlight','highbay','houselight'): t=np.asarray(t);t=t[np.asarray(_n)[t[:,0],2]<-.5]
        i=ix[n];ms.append(i);key=f'p_{k}_{i}'
        if key+'_v' in D: q=len(D[key+'_v']);D[key+'_v']=np.r_[D[key+'_v'],v];D[key+'_t']=np.r_[D[key+'_t'],np.asarray(t)+q]
        else: D[key+'_v'],D[key+'_t']=np.asarray(v,float),np.asarray(t)
    D['p_'+k]=np.array(sorted(set(ms)));D['i_'+k]=np.array(D['i_'+k])
# probes
def probes(v,n,t):
    v=v.astype(float);mid=v[t].mean(1);pull=np.zeros_like(v);cnt=np.zeros(len(v))
    for k in range(3): np.add.at(pull,t[:,k],mid-v[t[:,k]]);np.add.at(cnt,t[:,k],1)
    _,f,s=np.unique(np.c_[np.round(v,3),np.round(n*2)],axis=0,return_index=True,return_inverse=True);s=s.ravel();tot=np.zeros((len(f),3));w=np.zeros(len(f));np.add.at(tot,s,pull);np.add.at(w,s,cnt)
    m=tot/np.maximum(w,1)[:,None]*.25;L=np.linalg.norm(m,axis=1,keepdims=True);m*=np.minimum(1,.06/np.maximum(L,1e-9));return v[f]+m+n[f]*np.where(n[f][:,2:]<-.9,.05,.006),n[f],s
V,N,back,st=[],[],{},0
for key,(v,n,uv,t) in J.items():
    if M[key[1].split('#')[0]].get('glow'): continue
    p,q,s=probes(v,n,t);V.append(p);N.append(q);back[key]=s+st;st+=len(p)
ib={}
for (l,k),A in I.items():
    A=np.array(A);lift=np.array(max(np.asarray(x[1])[:,2].max() for x in P[k]));low=min(np.asarray(x[1])[:,2].min() for x in P[k]);c=A[:,:3,3].copy();hang=lift<.05;c[:,2]+=(low-.25 if hang else min(lift+.07,1.25)*(A[:,2,2] if k.startswith(OUT[:9]) else 1))
    wall=not hang and (max(np.asarray(x[1])[:,1].max() for x in P[k])<.02 or lift>1.3) and not k.startswith(OUT)
    if wall: d_=-min(np.asarray(x[1])[:,1].min() for x in P[k])+.25;c-=A[:,:3,1]*d_
    for s in(1,-1): V.append(c);N.append(np.tile([0,0,float(s)],(len(c),1)))
    ib[(l,k)]=(st,len(c));st+=2*len(c)
nv=st;Va,Na=np.concatenate(V),np.concatenate(N);side=np.flatnonzero((abs(Na[:,2])<.5)&(np.arange(nv)<max(int(s.max()) for s in back.values())+1));V=[Va,Va[side]+Na[side]*.13];N=[Na,Na[side]]  # second look further off the wall: sills, boards and readers bury the first
D['v'],D['n']=np.concatenate(V).astype('f4'),np.concatenate(N).astype('f4');d=np.array([np.sin(np.radians(133))*np.cos(np.radians(42)),np.cos(np.radians(133))*np.cos(np.radians(42)),np.sin(np.radians(42))]);D['sun']=d;D['sun_power']=3.3;D['sky']=.62
np.savez(O+'/job.npz',**D);print('job',len(D['v']),flush=True);t=time.time()
r=subprocess.run(['/opt/homebrew/bin/blender','-b','--factory-startup','-P','/Users/d/Code/Charlotte/src/campus/bake.py','--',O+'/job.npz',O+'/light.npy',S],capture_output=True,text=True);print('\n'.join(l for l in r.stdout.split('\n') if l.startswith(('scene','pass','Error','Traceback'))),r.stderr[-800:] if r.returncode else '',round(time.time()-t))
R=np.load(O+'/light.npy');a,b=R[side],R[nv:];pick=b.astype('f4').sum((1,2))>1.25*a.astype('f4').sum((1,2));a[pick]=b[pick];R=R[:nv];R[side]=a;np.save(O+'/light.npy',R);print('moved off the wall',int(pick.sum()),'of',len(side))
pickle.dump((back,ib),open(O+'/probes.pkl','wb'));os.remove(O+'/job.npz')
