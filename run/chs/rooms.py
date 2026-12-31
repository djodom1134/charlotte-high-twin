"""contact sheets of every room, as the room list opens it"""
import cv2,numpy as np,pickle,os,shot
H=os.path.dirname(os.path.abspath(__file__));R=pickle.load(open(H+'/out/model.pkl','rb'))[2]
S=[f"js:(()=>{{const r=twin.rooms[{i}];twin.enter(r.at[0],r.at[1],r.z,0,r);return 1}})()" for i in range(len(R))]
N=3
import sys,subprocess
if len(sys.argv)>1: k=int(sys.argv[1]);np.save(H+f'/out/_r{k}.npy',np.array(shot.shots(S[k::N],400,260)));sys.exit()
ps=[subprocess.Popen([sys.executable,__file__,str(k)],env=dict(os.environ,SLOT=str(k+1))) for k in range(N)];[p.wait() for p in ps]
ims=[None]*len(S)
for k in range(N):
    f=H+f'/out/_r{k}.npy';ims[k::N]=list(np.load(f));os.remove(f)
out=[]
for r,im in zip(R,ims): im=im.copy();cv2.putText(im,f"{r['b']}{r['level']} {r['name'][:38]}",(5,16),0,.45,(0,0,0),3,16);cv2.putText(im,f"{r['b']}{r['level']} {r['name'][:38]}",(5,16),0,.45,(255,255,255),1,16);out.append(im)
n=0
for k in range(0,len(out),54): cv2.imwrite(H+f'/sheets/r{n}.jpg',shot.sheet(out[k:k+54],6),[1,85]);n+=1
print(len(R),'rooms',n,'sheets')
