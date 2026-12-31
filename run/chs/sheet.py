"""sheet.py video step prefix [t0 t1] : contact sheets with times"""
import cv2,sys,numpy as np
v,step,pre=sys.argv[1],float(sys.argv[2]),sys.argv[3];t0,t1=(map(float,sys.argv[4:6]) if len(sys.argv)>4 else (0,1e9))
c=cv2.VideoCapture(v);fps=c.get(5);k=round(step*fps);i=0;out=[];n=0
def flush():
    global out,n
    if not out: return
    while len(out)%5: out.append(out[0]*0)
    cv2.imwrite(f'{pre}-{n:02}.jpg',np.vstack([np.hstack(out[j:j+5]) for j in range(0,len(out),5)]),[1,85]);out=[];n+=1
while True:
    if not c.grab(): break
    if i%k==0 and t0<=i/fps<=t1:
        f=cv2.resize(c.retrieve()[1],(480,270),interpolation=cv2.INTER_AREA);cv2.putText(f,'%.1f'%(i/fps),(6,24),0,.8,(0,0,0),4);cv2.putText(f,'%.1f'%(i/fps),(6,24),0,.8,(0,255,255),2);out.append(f)
        if len(out)==30: flush()
    i+=1
flush();print(pre,n,'sheets',i/fps)
