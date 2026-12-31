import numpy as np,geo,json,math
P=np.load('gis/pts.npy',mmap_mode='r');p=np.array(P[(P[:,0]>-15)&(P[:,0]<215)&(P[:,1]>-62)&(P[:,1]<110)&(P[:,2]>.8)&(P[:,2]<14)])
H=np.load('gis/hmap.npy');import cv2;K=cv2.dilate(H,np.ones((5,5)));i=((p[:,0]+10)*4).astype(int).clip(0,H.shape[1]-1);j=((150-p[:,1])*4).astype(int).clip(0,H.shape[0]-1);p=p[K[j,i]>p[:,2]+2.5]
print(len(p))
def sc(d,ax):
    a=math.radians(d);c,s=math.cos(a),math.sin(a);v=p[:,0]*c+p[:,1]*s if ax==0 else -p[:,0]*s+p[:,1]*c
    h=np.bincount(((v+80)*20).astype(int).clip(0));return float((h.astype(float)**2).sum())
g=np.arange(-1.5,1.5,.02)
for ax in(0,1): S=[sc(d,ax) for d in g];print(ax,round(g[int(np.argmax(S))],2))
b=[sc(d,0)/max(sc(e,0) for e in g)+sc(d,1)/max(sc(e,1) for e in g) for d in g];d=float(g[int(np.argmax(b))]);print('turn',d)
f=json.load(open('frame.json'));f['rot']+=math.radians(d);json.dump(f,open('frame.json','w'));print(math.degrees(f['rot']))
a=math.radians(d);Q=np.load('gis/pts.npy');x=Q[:,0]*math.cos(a)+Q[:,1]*math.sin(a);y=-Q[:,0]*math.sin(a)+Q[:,1]*math.cos(a);Q[:,0]=x;Q[:,1]=y;np.save('gis/pts.npy',Q)
F=json.load(open('gis/foot_local.json'))
for q in F: q['p']=[[round(u*math.cos(a)+v*math.sin(a),2),round(-u*math.sin(a)+v*math.cos(a),2)] for u,v in q['p']]
json.dump(F,open('gis/foot_local.json','w'))
