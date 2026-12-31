import json,math,numpy as np,geo,cv2,importlib
d=json.load(open('gis/foot.json'));A=[]
for f in d['features']:
    g=f['geometry'];rs=[g['coordinates'][0]] if g['type']=='Polygon' else [p[0] for p in g['coordinates']]
    for r in rs:
        x,y=geo.ll(*np.array(r)[:,:2].T)
        if abs(x.mean()-90)<120 and abs(y.mean()-40)<130:
            for i in range(len(x)-1): dx,dy=x[i+1]-x[i],y[i+1]-y[i];A.append((((math.degrees(math.atan2(dy,dx))+45)%90)-45,math.hypot(dx,dy)))
A=np.array(A);m=abs(A[:,0])<4;rot=np.average(A[m,0],weights=A[m,1]);print('rotation',rot)
P=np.load('gis/lidar.npy');json.dump(dict(rot=math.radians(rot),z0=0),open('frame.json','w'));importlib.reload(geo)
x,y=geo.merc(P[:,0],P[:,1]);z=P[:,2];k=(P[:,3]==2)&(x>0)&(x<200)&(y>-60)&(y<110);z0=float(np.percentile(z[k],50));print('ground',np.percentile(z[k],[5,50,95]))
json.dump(dict(rot=math.radians(rot),z0=round(z0,2)),open('frame.json','w'))
np.save('gis/pts.npy',np.c_[x,y,z-z0,P[:,3],P[:,4],P[:,5],P[:,6]].astype(np.float32))
Q=[]
for f in d['features']:
    g=f['geometry'];rs=[g['coordinates']] if g['type']=='Polygon' else g['coordinates']
    for p in rs: x,y=geo.ll(*np.array(p[0])[:,:2].T);Q.append(dict(id=f['id'],p=[[round(float(a),2),round(float(b),2)] for a,b in zip(x,y)],area=f['properties'].get('AREAFLOOR')))
json.dump(Q,open('gis/foot_local.json','w'))
for q in Q:
    a=np.array(q['p'])
    if a[:,0].max()>0 and a[:,0].min()<420 and a[:,1].max()>-180 and a[:,1].min()<120 and len(a)>4 and np.ptp(a[:,0])*np.ptp(a[:,1])>120: print(q['id'],len(a),a.min(0),a.max(0))
