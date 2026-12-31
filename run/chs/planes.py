"""RANSAC roof planes per window: slope dir, pitch, z at centre, extents"""
import numpy as np,sys
P=np.load('gis/pts.npy');P=P[(P[:,2]>2.4)&(P[:,2]<25)&(P[:,4]==1)];rng=np.random.default_rng(1)
W=dict(FH=(340,-192,432,-158),pat=(362,-162,412,-150),tick=(286,-82,306,-64),stW=(316,-98,342,-33),press=(316,-76,326,-57),stE=(430,-84,450,-48),jhA=(428,180,515,245),jhB=(412,138,540,178),newSW=(-14,-292,40,-230),kitgab=(174,68,186,85),mid=(140,-24,164,16),dug=(440,-180,452,-160))
for n,(x0,y0,x1,y1) in W.items():
    q=P[(P[:,0]>x0)&(P[:,0]<x1)&(P[:,1]>y0)&(P[:,1]<y1)];tot=len(q);print('==',n,tot)
    q=q[rng.permutation(len(q))[:40000]] if len(q)>40000 else q;sc=tot/len(q);N=len(q)
    for _ in range(12):
        if len(q)<max(60,.012*N): break
        best=None
        for _ in range(260):
            a=q[rng.integers(len(q))];d=q[(abs(q[:,0]-a[0])<4)&(abs(q[:,1]-a[1])<4)] if len(q)<8000 else q[rng.integers(0,len(q),3000)];d=d[(abs(d[:,0]-a[0])<5)&(abs(d[:,1]-a[1])<5)]
            if len(d)<3: continue
            t=np.vstack([a[:3],d[rng.integers(0,len(d),2),:3]]);M=np.c_[t[:,:2],np.ones(3)]
            if abs(np.linalg.det(M))<1: continue
            c=np.linalg.solve(M,t[:,2])
            if np.hypot(c[0],c[1])>.8: continue
            m=abs(q[:,0]*c[0]+q[:,1]*c[1]+c[2]-q[:,2])<.07;k=m.sum()
            if best is None or k>best[0]: best=(k,m)
        if best is None: break
        m=best[1]
        for _ in range(3): c=np.linalg.lstsq(np.c_[q[m][:,:2],np.ones(m.sum())],q[m][:,2],rcond=None)[0];m=abs(q[:,0]*c[0]+q[:,1]*c[1]+c[2]-q[:,2])<.08
        s=q[m];lo=np.percentile(s[:,:2],.7,0);hi=np.percentile(s[:,:2],99.3,0)
        print(f'  {int(len(s)*sc):6d} z={c[0]:+.4f}x{c[1]:+.4f}y{c[2]:+.3f}  x {lo[0]:.1f}:{hi[0]:.1f} y {lo[1]:.1f}:{hi[1]:.1f} z {np.percentile(s[:,2],1):.2f}:{np.percentile(s[:,2],99):.2f}')
        if m.sum()<max(50,.01*N): break
        q=q[~m]
