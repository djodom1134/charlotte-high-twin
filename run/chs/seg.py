"""ground classes from two aerial years: 1 grass 2 concrete 3 asphalt 4 track/blue 5 clay 6 green court; 0.25 m"""
import cv2,numpy as np,geo,json
X0,X1,Y0,Y1=-62,640,-430,320;p=8
def one(n):
    a=geo.ortho(n,X0,Y0,X1,Y1,p);a=cv2.bilateralFilter(a,5,30,3)
    h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV));b,g,r=[c.astype(int) for c in cv2.split(a)]
    L=np.zeros(v.shape,np.uint8);ok=v>62
    blue=(h>100)&(h<130)&(s>75)&ok;clay=(h<16)&(s>95)&(v>120);grass=((g-b>22)&(s>50))|((2*g-r-b)>16);teal=(h>60)&(h<95)&(s>60)&(v>110)
    gray=(s<48)&ok
    L[gray&(v>=168)]=2;L[gray&(v<168)]=3;L[grass&ok]=1;L[clay]=5;L[blue]=4;L[teal]=6
    return a,L
A={n:one(n) for n in('2024','2026')}
a26=A['2026'][0];L=A['2026'][1].copy();m=(L==0);L[m]=A['2024'][1][m]
# majority filter per class at 0.25 m
small=[cv2.resize(cv2.GaussianBlur((L==k).astype(np.float32),(0,0),3),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA) for k in range(1,7)]
M=np.argmax(small,0)+1;np.save('gis/seg.npy',M.astype(np.uint8))
C=np.array([[0,0,0],[90,170,90],[215,215,215],[110,105,105],[200,90,60],[60,110,210],[140,170,60]],np.uint8)
o=cv2.resize(C[M],None,fx=.75,fy=.75,interpolation=1);cv2.imwrite('sheets/seg.jpg',geo.grid(o,X0,Y1,3,20))
cv2.imwrite('sheets/o-all.jpg',geo.grid(geo.ortho('2026',X0,Y0,X1,Y1,3),X0,Y1,3,20))
