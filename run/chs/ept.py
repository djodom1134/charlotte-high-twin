import json,math,subprocess,io,os,numpy as np,laspy
from concurrent.futures import ThreadPoolExecutor
B="https://s3-us-west-2.amazonaws.com/usgs-lidar-public/FL_Peninsular_FDEM_Charlotte_2018/"
def get(p): return subprocess.run(['curl','-sS','-f','-m','90','--retry','3',B+p],capture_output=True).stdout
e=json.loads(get('ept.json'));print(e['srs'].get('horizontal'),e['bounds'],e['points'],e['span'])
R=6378137;mx=lambda l:R*math.radians(l);my=lambda l:R*math.log(math.tan(math.pi/4+math.radians(l)/2))
q=(mx(-82.0428),my(26.9240),mx(-82.0336),my(26.9304));b=e['bounds'];S=b[3]-b[0]
def hit(k):
    d,x,y,z=map(int,k.split('-'));s=S/2**d;a=b[0]+x*s;c=b[1]+y*s
    return a<q[2] and a+s>q[0] and c<q[3] and c+s>q[1]
nodes={};todo=['0-0-0-0'];seen=set()
while todo:
    k=todo.pop();seen.add(k);h=json.loads(get(f'ept-hierarchy/{k}.json'))
    for n,c in h.items():
        if not hit(n): continue
        if c==-1 and n not in seen: todo.append(n)
        elif c>0: nodes[n]=c
print(len(nodes),sum(nodes.values()))
def rd(k):
    l=laspy.read(io.BytesIO(get(f'ept-data/{k}.laz')));x,y=np.array(l.x),np.array(l.y);m=(x>q[0])&(x<q[2])&(y>q[1])&(y<q[3])
    return np.c_[x,y,np.array(l.z),np.array(l.classification),np.array(l.return_number),np.array(l.number_of_returns),np.array(l.intensity)][m]
with ThreadPoolExecutor(12) as p: P=np.vstack(list(p.map(rd,nodes)))
np.save('lidar.npy',P);print(P.shape,P.min(0),P.max(0));print(np.unique(P[:,3],return_counts=True))
