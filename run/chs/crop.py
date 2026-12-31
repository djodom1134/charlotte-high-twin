"""crop.py out t1 t2 ... : lip-dub frames without black bars, 3 per row"""
import cv2,sys,numpy as np
c=cv2.VideoCapture('/Users/d/Code/Charlotte/run/chs/video/'+sys.argv[1]);o=[]
for t in map(float,sys.argv[3:]):
    c.set(0,t*1000);f=c.retrieve()[1] if c.grab() else np.zeros((1080,1920,3),np.uint8)
    if 'lip' in sys.argv[1]: f=f[86:996]
    f=cv2.resize(f,(760,int(760*f.shape[0]/1920)),interpolation=3);cv2.putText(f,'%.1f'%t,(6,24),0,.8,(0,0,0),4);cv2.putText(f,'%.1f'%t,(6,24),0,.8,(0,255,255),2);o.append(f)
while len(o)%3:o.append(o[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(o[i:i+3]) for i in range(0,len(o),3)]),[1,86])
