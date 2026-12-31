"""Scanned surfaces (CC0) recoloured to the colours measured on site.

`Scan(name)` loads the 2K maps from run/assets/surf. `recolour` keeps the grain of the
scan and moves its average to the site colour. `brick` keeps the coursing of a real
wall and gives every brick its own colour from a palette. `dress` lays the grain and
relief of a scan over a drawn texture (block, tile). `save` writes WebP maps.
"""
import os
from pathlib import Path
import cv2,numpy as np
from scipy import ndimage as nd
ROOT=Path(__file__).resolve().parents[2]/'run/assets/surf'
class Scan:
    def __init__(s,name,n=2048):
        r=lambda k:cv2.resize(cv2.imread(f'{ROOT}/{name}/{k}.jpg'),(n,n),interpolation=cv2.INTER_AREA)[...,::-1].astype('f4')/255
        s.c=r('Color');s.n=r('NormalGL')*2-1;s.r=r('Roughness').mean(2) if (ROOT/name/'Roughness.jpg').exists() else np.full((n,n),.85,'f4')
        s.ao=r('AmbientOcclusion').mean(2) if (ROOT/name/'AmbientOcclusion.jpg').exists() else np.ones((n,n),'f4')
        s.h=r('Displacement').mean(2) if (ROOT/name/'Displacement.jpg').exists() else None
flat=lambda a,s:a/np.maximum(cv2.GaussianBlur(np.tile(a,(3,3)) if 0 else a,(0,0),s,borderType=cv2.BORDER_WRAP) if 0 else nd.gaussian_filter(a,s,mode='wrap'),1e-3)
def recolour(s,rgb,contrast=1.,chroma=.6,even=.6,ao=.5):
    """even: 1 removes the large light and dark patches, which would show as repeats"""
    c=s.c*(s.ao[...,None]**ao);l=c.mean(2);ch=c/(l[...,None]+.02);ch/=ch.mean((0,1));L=(l/np.maximum(nd.gaussian_filter(l,180,mode='wrap'),.02))*even+(l/l.mean())*(1-even);L=np.clip(L,.05,4)**contrast;L/=L.mean()
    o=np.asarray(rgb,'f4')/255*L[...,None]*(1+chroma*(ch-1));return np.clip(o*(np.asarray(rgb)/255/o.mean((0,1))),0,1)
def brick(s,palette,mortar,seed=1,vary=.12,grain=1.):
    n=len(s.c);h=nd.gaussian_filter(s.h,2,mode='wrap');lo,hi=np.percentile(h,[4,75]);t=lo+(hi-lo)*.5;m=nd.binary_opening(h>t,iterations=5)
    lab,k=nd.label(m)
    for a,b in((lab[0],lab[-1]),(lab[:,0],lab[:,-1])):  # join bricks across the edges of the tile
        for i,j in {(int(x),int(y)) for x,y in zip(a,b) if x and y and x!=y}: lab[lab==j]=i
    rng=np.random.default_rng(seed);P=np.asarray(palette,'f4')/255;pick=P[rng.integers(0,len(P),k+1)]*(1+vary*rng.standard_normal((k+1,1)).clip(-2,2)*.5)
    near=nd.distance_transform_edt(~m,return_indices=True,return_distances=False);lab=lab[near[0],near[1]]
    soft=np.clip(nd.gaussian_filter(m.astype('f4'),1.5,mode='wrap')*1.3-.1,0,1)[...,None];l=s.c.mean(2);lb=np.clip(l/np.maximum(nd.gaussian_filter(l*m,40,mode='wrap')/np.maximum(nd.gaussian_filter(m.astype('f4'),40,mode='wrap'),.02),.01),.3,2.2)**grain;q=~m;lm=np.clip(l/np.maximum(nd.gaussian_filter(l*q,60,mode='wrap')/np.maximum(nd.gaussian_filter(q.astype('f4'),60,mode='wrap'),.02),.01),.4,1.8)**.7
    out=pick[lab]*lb[...,None]*soft+np.asarray(mortar,'f4')/255*lm[...,None]*(1-soft);out*=(s.ao**.3)[...,None];return np.clip(out,0,1),k
def dress(tex,s,size_m,scan_m,colour=.6,relief=1.,n=2048,rough=None):
    """tex: (rgb u8, height) drawn; the scan is repeated a whole number of times so the seam stays closed"""
    from . import textures as T
    im,h=tex;k=max(1,round(size_m/scan_m));z=lambda a:np.tile(cv2.resize(a,(n//k,n//k),interpolation=cv2.INTER_AREA),(k,k)+(1,)*(a.ndim-2))[:n,:n];pad=lambda a:cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA) if a.shape[0]!=n else a
    l=pad(z(s.c.mean(2)));l=np.clip(l/np.maximum(nd.gaussian_filter(l,60,mode='wrap'),.02),.3,2)**colour;c=cv2.resize(im[...,:3],(n,n),interpolation=cv2.INTER_CUBIC).astype('f4')/255*l[...,None]
    N=pad(z(s.n)).copy();N[...,:2]*=relief
    if h is not None: b=cv2.resize(T.normal_map(h,size_m),(n,n),interpolation=cv2.INTER_CUBIC).astype('f4')/127.5-1;N[...,:2]+=b[...,:2]
    return np.clip(c,0,1),N,pad(z(s.r))
def joints(c,N,r,every,n_m,dark=.74,wide=.006,seed=3):
    """saw cuts across a slab texture `n_m` metres wide, one every `every` metres"""
    n=len(c);px=n/n_m;w=max(2,wide*px);x=np.arange(n);rng=np.random.default_rng(seed)
    for ax in(0,1):
        wob=nd.gaussian_filter1d(rng.standard_normal(n),30,mode='wrap')*5
        for a in np.arange(0,n_m-1e-6,every):
            d=((x[None,:] if ax else x[:,None])-a*px-(wob[:,None] if ax else wob[None,:])*.35+n/2)%n-n/2;g=np.exp(-(d/w)**2);e=np.exp(-(d/(w*7))**2)*.06
            c*=(1-g*(1-dark)-e)[...,None];s=np.sign(d)*np.exp(-((abs(d)-w)/w)**2)*.55;N[...,0 if ax else 1]+=s*(1 if ax else -1);r[...]=np.clip(r+.1*g,0,1)
    return c,N,r
def save(folder,name,c,N,r,size,q=82,n=2048,**k):
    f=Path(folder);f.mkdir(parents=True,exist_ok=True);z=lambda a,m:cv2.resize(a,(m,m),interpolation=cv2.INTER_AREA) if a.shape[0]!=m else a
    N=N/np.maximum(np.linalg.norm(N,axis=2,keepdims=True),1e-6);u=lambda a:np.clip(a*255+.5,0,255).astype('u1')
    cv2.imwrite(f'{f}/{name}.webp',u(z(c.astype('f4'),n))[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,q]);cv2.imwrite(f'{f}/{name}-normal.webp',u(z((N*.5+.5).astype('f4'),n))[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,q])
    g=np.zeros((n//2,n//2,3),'u1');g[...,1]=u(z(r.astype('f4'),n//2));g[...,0]=255;cv2.imwrite(f'{f}/{name}-rough.webp',g[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,70])
    return {'size':size,'image':f'{f.name}/{name}.webp','normal':f'{f.name}/{name}-normal.webp','roughmap':f'{f.name}/{name}-rough.webp','rough':1.0,**k}
def materials(folder,M):
    """Replace the drawn materials in M. `var`: [second sample, large-scale mottling, slab tint, dry patches]"""
    from concurrent.futures import ThreadPoolExecutor
    from . import textures as T,looks
    def plain(n,scan,rgb,size,var,q=80,px=2048,bump=1,rmul=1,**k):
        s=Scan(scan);return n,save(folder,n,recolour(s,rgb,**k),s.n,np.clip(s.r*rmul,0,1),size,q,px,var=var,bump=bump)
    def bricks(n,pal,mortar,seed,vary):
        s=Scan('brick_wall_10');c,k=brick(s,pal,mortar,seed,vary,.6);rows=ROWS;return n,save(folder,n,c,s.n,s.r*.25+.7,rows*.0677,82,var=[0,.10,0,0],bump=1.1)
    s=Scan('brick_wall_10');p=nd.gaussian_filter(s.h,2,mode='wrap').mean(1);f=abs(np.fft.rfft(p-p.mean()));ROWS=int(np.argmax(f[4:60])+4);print('brick courses',ROWS)
    def slab(n,rgb,every,size,var,scan='Concrete034',scan_m=2.4,contrast=.8):
        s=Scan(scan);b=Scan('concrete_floor_worn_001');c=recolour(s,rgb,contrast=contrast,chroma=.3,even=.75);g=b.c.mean(2);g=np.clip(g/nd.gaussian_filter(g,25,mode='wrap'),.6,1.5);c=c*g[...,None]**.45;N=s.n.copy();N[...,:2]=N[...,:2]*.7+b.n[...,:2]*.45;r=np.clip(s.r*.3+.62,0,1)
        c*=np.asarray(rgb)/255/c.mean((0,1));c,N,r=joints(c,N,r,every,size);return n,save(folder,n,np.clip(c,0,1),N,r,size,82,var=var)
    def worked(n,tex,scan,size,scan_m,var,colour=.6,relief=.8,px=2048,rough=(.3,.55),**k):
        s=Scan(scan);c,N,r=dress(tex,s,size,scan_m,colour,relief);return n,save(folder,n,c,N,np.clip(r*rough[0]+rough[1],0,1),size,80,px,var=var,**k)
    B=[(224,190,150),(229,196,157),(219,184,143),(232,201,164),(225,191,152),(213,176,134)];tl=T.tiles
    J=[lambda:bricks('brick',B,(216,202,172),2,.08),lambda:bricks('brickband',[(208,166,126),(216,176,136),(198,156,116)],(176,156,122),3,.12),lambda:bricks('redbrick',[(150,82,62),(166,92,70),(138,74,58)],(160,140,122),5,.2),
     lambda:plain('grass','Grass004',(118,134,72),1.7,[1,.20,0,.55],82,contrast=1.05,chroma=.8,even=.9,bump=1.2),lambda:plain('field','Grass001',(108,132,74),1.8,[1,.14,0,.18],82,contrast=1.0,chroma=.3,even=.9,bump=1.1),
     lambda:plain('asphalt','Asphalt031',(122,122,122),2.2,[1,.16,0,0],80,contrast=.9,chroma=.2,even=.85,rmul=1.0),lambda:plain('oldasphalt','Asphalt015',(152,149,143),2.0,[1,.16,0,0],80,contrast=.8,chroma=.15),lambda:plain('grassfar','Grass004',(126,138,82),2.2,[1,.2,0,.5],76,1024,contrast=1,chroma=.6,even=.9),lambda:plain('track','Asphalt015',(64,92,152),1.2,[1,.06,0,0],76,1024,contrast=.6,chroma=.1),lambda:plain('courtblue','Asphalt015',(66,82,158),1.6,[1,.07,0,0],76,1024,contrast=.4,chroma=.1),lambda:plain('courtgreen','Asphalt015',(92,148,112),1.6,[1,.07,0,0],76,1024,contrast=.4,chroma=.1),
     lambda:plain('stucco','Plaster001',(226,196,140),2.4,[1,.09,0,0],82,contrast=.8,chroma=.2,even=.9,bump=1.3),lambda:plain('stuccolight','Plaster001',(228,206,160),2.4,[1,.08,0,0],80,1024,contrast=.8,chroma=.2,even=.9),lambda:plain('stuccoyellow','Plaster001',(221,180,104),2.4,[1,.08,0,0],80,1024,contrast=.8,chroma=.2,even=.9),
     lambda:slab('concrete',(206,201,188),1.83,3.66,[0,.10,1.83,0]),lambda:slab('plaza',(212,206,192),3.05,3.05,[0,.10,3.05,0]),lambda:plain('curb','Concrete047A',(196,191,180),2,[1,.1,0,0],78,1024,contrast=.8,chroma=.3),lambda:plain('sealed','Concrete042A',(168,164,156),3,[1,.08,0,0],78,1024,chroma=.2,rmul=.7),lambda:plain('sealedgrey','Concrete042A',(140,146,156),3,[1,.08,0,0],76,1024,chroma=.2,rmul=.7),lambda:plain('membrane','Concrete016',(226,226,222),5,[1,.10,0,0],76,1024,contrast=.5,chroma=.1),
     lambda:plain('mulch','yellow_flower_mulch',(98,66,48),1.3,[1,.15,0,0],80,contrast=1.1,chroma=.6),lambda:plain('clay','withered_grass',(196,112,66),3,[1,.08,0,0],76,1024,contrast=.35,chroma=.15),lambda:plain('bark','Bark012',(122,106,88),1.2,[0,0,0,0],78,1024,chroma=.4),lambda:worked('palmbark',tl((176,168,152),(146,136,120),across=1,courses=14,line=9,shift=0,cloud=.05,seed=57),'Concrete047A',1.4,1.4,[0,.1,0,0],1.3,1.2,1024),
     lambda:plain('carpet','Carpet016',(118,122,134),.9,[1,.05,0,0],76,1024,chroma=.1,contrast=1.2),lambda:plain('carpetblue','Carpet016',(70,84,118),.9,[1,.05,0,0],76,1024,chroma=.1,contrast=1.2),lambda:plain('maple','WoodFloor051',(214,170,108),1.6,[0,.05,0,0],82,chroma=.5,contrast=.8,rmul=.75),lambda:plain('oak','Wood049',(196,142,82),1.4,[0,0,0,0],78,1024,chroma=.4,contrast=.8,even=.8),lambda:plain('oaklight','Wood049',(212,172,116),1.4,[0,0,0,0],78,1024,chroma=.4,contrast=.6,even=.8),
     lambda:worked('splitface',tl((212,184,138),(188,160,118),across=2,courses=4,line=5,cloud=.05),'Asphalt015',.813,.8,[0,.10,0,0],.8,1.6),lambda:worked('splitband',tl((196,160,104),(170,136,88),across=2,courses=4,line=5,cloud=.06,seed=28),'Asphalt015',.813,.8,[0,.10,0,0],.8,1.6,1024),
     lambda:worked('cmu',tl((233,224,200),(219,210,186),across=2,courses=4,line=6,cloud=.004),'Concrete047A',.813,.8,[0,.03,0,0],.22,.55,1024,(.25,.45)),lambda:worked('block',tl((190,188,182),(165,163,157),across=2,courses=4,line=6),'Concrete047A',.813,.8,[0,.05,0,0],.7,.8,1024),
     lambda:worked('quarry',tl((146,88,68),(116,94,82),across=6,courses=6,shift=0,line=7,cloud=.05,spread=.03),'Concrete047A',.92,.9,[0,.05,0,0],.5,.4,1024,(.3,.3)),lambda:worked('vct',tl((226,223,212),(206,203,192),across=4,courses=4,shift=0,line=2,cloud=.01),'concrete_floor_worn_001',1.22,1.2,[0,.03,0,0],.35,.25,1024,(.35,.06))]
    with ThreadPoolExecutor(5) as ex:
        for n,k in ex.map(lambda f:f(),J): M['wall' if n=='cmu' else n]=k
    return M
