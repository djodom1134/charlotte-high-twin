"""Parking rows as periodic patterns in the two aerials -> gis/rows.npy (x,y,length,width,angle), plus arrows"""
import numpy as np,cv2,geo,pickle
from scipy.signal import find_peaks
from scipy.ndimage import median_filter,gaussian_filter1d
LOTS=[((38,150,200.5,297),0),((181,349,200.5,297),0),((22,133,160,192.5),0),((-29,21,112,190),1),((-30,-14,26,112),1),((184,306,-168,-63),0),((169,219,-300,-162),1),((334,416,-219,-204),0),((322,337,-303,-205),1),((414,430,-303,-205),1),((210,250,24,80),1),((388,540,240,292),0),((515,556,190,275),1)]
p=12;out=[];arrows=[]
for (x0,x1,y0,y1),ax in LOTS:
    T=0;B=0
    for n in('2026','2024'):
        L=cv2.cvtColor(geo.ortho(n,x0,y0,x1,y1,p),cv2.COLOR_BGR2LAB)[...,0].astype(np.float32)
        if ax: L=L.T[::-1] if 0 else L.T
        T=T+np.clip(L-median_filter(L,size=(1,13)),0,45)
    # columns run along the row; lines are positions across it
    h,w=T.shape;t=np.arange(w)/p;E=np.zeros(h)
    for s in np.arange(2.55,3.75,.025): 
        c=T@np.exp(-2j*np.pi*t/s);E=np.maximum(E,abs(c))
    E=gaussian_filter1d(E,3);thr=.30*np.percentile(E,93);e=np.flatnonzero(np.diff(np.r_[0,(E>thr).astype(int),0])).reshape(-1,2);nn=0
    for a,b in e:
        if not 3.2<(b-a)/p<7.5: continue
        P=gaussian_filter1d(T[a+4:b-4].mean(0),1.2);pk,_=find_peaks(P,distance=int(1.9*p),height=.28*np.percentile(P,97))
        if len(pk)<4: continue
        r=(pk+.5)/p;g=np.diff(r);g=g[(g>2.2)&(g<4)];
        if len(g)<3: continue
        sp=np.median(g);pos=[r[0]]
        for q in r[1:]:
            d=q-pos[-1];j=round(d/sp)
            if j>=2 and j<=5 and abs(d/j-sp)<.25: z=pos[-1];pos+=[z+d*i/j for i in range(1,j)]
            pos.append(q)
        nn+=len(pos)
        for q in pos:
            m=(a+b)/2/p;l=(b-a)/p
            out.append((x0+q,y1-m,l,.12,90) if not ax else(x0+m,y1-q,l,.12,0))
    print((x0,x1,y0,y1),len(e),'rows',nn,'stripes')
# aisle arrows
for (x0,x1,y0,y1),ax in LOTS[:6]:
    im=geo.ortho('2026',x0,y0,x1,y1,p);L=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);k=cv2.resize(cv2.medianBlur(cv2.resize(im,None,fx=.25,fy=.25,interpolation=3),21),(im.shape[1],im.shape[0]));M=((L[...,0]-cv2.cvtColor(k,cv2.COLOR_BGR2LAB)[...,0]>28)&(abs(L[...,2]-128)<14)).astype(np.uint8)
    n,lb,st,ce=cv2.connectedComponentsWithStats(M)
    for i in range(1,n):
        a,b,w,h,A=st[i];l,s=max(w,h)/p,min(w,h)/p
        if 2.0<l<3.6 and .7<s<1.4 and .3<A/(w*h)<.75:
            m=lb[b:b+h,a:a+w]==i;pr=m.sum(0 if w>h else 1);f=pr[:len(pr)//2].sum()>pr[len(pr)//2:].sum();an=(180 if f else 0) if w>h else(90 if f else -90);arrows.append((x0+(a+w/2)/p,y1-(b+h/2)/p,l,s,an))
print(len(out),'stripes',len(arrows),'arrows');pickle.dump((np.array(out),np.array(arrows)),open('gis/rows.pkl','wb'))
