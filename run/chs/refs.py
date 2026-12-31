import cv2,numpy as np,glob,os
fs=[f for p in('hm','pbk','wm','ajax') for f in sorted(glob.glob(f'run/chs/ref/{p}-*'))];ims=[]
for f in fs:
    i=cv2.imread(f)
    if i is None: print('unreadable',f);continue
    h=int(i.shape[0]*800/i.shape[1]);i=cv2.resize(i,(800,h))[:540];c=np.zeros((540,800,3),np.uint8);c[:i.shape[0]]=i;cv2.putText(c,os.path.basename(f)[:14],(8,30),0,1,(0,0,255),2);ims.append(c)
while len(ims)%4: ims.append(ims[0]*0)
cv2.imwrite('run/chs/sheets/refs.jpg',np.vstack([np.hstack(ims[k:k+4]) for k in range(0,len(ims),4)]))
