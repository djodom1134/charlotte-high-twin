"""peaks.py : list straight wall planes: x or y lines from under-eave returns, in windows"""
import numpy as np,cv2
P=np.load('gis/pts.npy');H=np.load('gis/hmap.npy');K=cv2.dilate(H,np.ones((5,5)))
P=P[(P[:,0]>-12)&(P[:,0]<248)&(P[:,1]>-78)&(P[:,1]<148)&(P[:,2]>.8)&(P[:,2]<14)]
i=((P[:,0]+10)*4).astype(int).clip(0,H.shape[1]-1);j=((150-P[:,1])*4).astype(int).clip(0,H.shape[0]-1);P=P[K[j,i]>P[:,2]+1.5]
def lines(ax,span=8,ppb=.1,thr=26):
    o=1-ax;R=[]
    for s in np.arange(-76,250,span/2):
        q=P[(P[:,o]>=s)&(P[:,o]<s+span)]
        if len(q)<20: continue
        h=np.bincount(((q[:,ax]+80)/ppb).astype(int),minlength=3400).astype(float);w=np.convolve(h,[1,1,1],'same');b=np.convolve(h,np.ones(21),'same')
        for k in np.where((w>=thr)&(w==np.array([w[max(0,m-6):m+7].max() for m in range(len(w))]))&(w>.45*b))[0]:
            v=q[(abs(q[:,ax]-(k+.5)*ppb+80)<.18)];R.append((round(float(np.median(v[:,ax])),2),s,s+span,len(v),round(float(v[:,2].max()),1)))
    R.sort();G=[]
    for r in R:
        for g in G:
            if abs(g[0]-r[0])<.25 and r[1]<=g[2]+4 and r[2]>=g[1]-4: g[1]=min(g[1],r[1]);g[2]=max(g[2],r[2]);g[3]+=r[3];g[4]=max(g[4],r[4]);break
        else: G.append(list(r))
    return G
for ax,n in((0,'x'),(1,'y')): print(n,' '.join(f'{g[0]}[{g[1]:.0f}:{g[2]:.0f};{g[3]};z{g[4]}]' for g in lines(ax)))
