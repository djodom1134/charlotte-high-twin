"""model roof height minus lidar, building by building (0.5 m cells)"""
import pickle,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__));J=pickle.load(open(H+'/out/model.pkl','rb'))[0];P=np.load(H+'/gis/pts.npy');P=P[P[:,3]==6] if (P[:,3]==6).sum()>1000 else P[P[:,2]>2.5]
by={}
for (l,n),a in J.items():
    b,p=l.split('|')
    if p=='r': by.setdefault(b,[]).append(a[0][a[3]])
al=[]
for b,T in sorted(by.items()):
    T=np.concatenate(T).astype(float);nz=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])[:,2];T=T[abs(nz)>1e-3]
    x0,y0=T[...,0].min(),T[...,1].min();w=int((T[...,0].max()-x0)*2)+2;h=int((T[...,1].max()-y0)*2)+2;Z=np.full((h,w),-99.)
    for t in T:
        a,c=t.min(0),t.max(0);i=np.arange(max(0,int((a[0]-x0)*2)),int((c[0]-x0)*2)+1);j=np.arange(max(0,int((a[1]-y0)*2)),int((c[1]-y0)*2)+1);X,Y=np.meshgrid(x0+(i+.5)/2,y0+(j+.5)/2)
        (p,q,r)=t;d=(q[1]-r[1])*(p[0]-r[0])+(r[0]-q[0])*(p[1]-r[1])
        u=((q[1]-r[1])*(X-r[0])+(r[0]-q[0])*(Y-r[1]))/d;v=((r[1]-p[1])*(X-r[0])+(p[0]-r[0])*(Y-r[1]))/d;ok=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6);z=np.where(ok,u*p[2]+v*q[2]+(1-u-v)*r[2],-99);s=np.ix_(j,i);Z[s]=np.maximum(Z[s],z)
    I=((P[:,0]-x0)*2).astype(int);K=((P[:,1]-y0)*2).astype(int);k=(P[:,0]>x0)&(P[:,1]>y0)&(I<w)&(K<h);z=Z[K[k],I[k]];d=z-P[k,2];d=d[z>-90]
    if len(d)>50: al.append(d);print(f'{b:4} n={len(d):6} median {np.median(d):+.2f}  half within {np.percentile(abs(d),50):.2f}  90% within {np.percentile(abs(d),90):.2f}')
d=np.concatenate(al);print('ALL',len(d),'median',round(np.median(d),2),'half within',round(np.percentile(abs(d),50),2),'90% within',round(np.percentile(abs(d),90),2))
