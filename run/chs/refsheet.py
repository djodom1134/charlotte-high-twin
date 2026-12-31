import json,cv2,numpy as np
L=[l for l in json.load(open('list.json')) if l[1]];o=[];n=0
for i,l in enumerate(L):
    im=cv2.imread(l[0]);h,w=im.shape[:2];s=min(330/w,230/h);im=cv2.resize(im,(int(w*s),int(h*s)),interpolation=3);c=np.zeros((250,335,3),np.uint8);c[20:20+im.shape[0],:im.shape[1]]=im
    cv2.putText(c,l[0][:4]+f' {w}x{h}',(2,15),0,.45,(0,255,255),1);o.append(c)
    if len(o)==42 or i==len(L)-1:
        while len(o)%7:o.append(o[0]*0)
        cv2.imwrite(f'../sheets/ref-{n}.jpg',np.vstack([np.hstack(o[j:j+7]) for j in range(0,len(o),7)]));n+=1;o=[]
print(n,len(L))
