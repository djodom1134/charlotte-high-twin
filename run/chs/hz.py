import numpy as np,geo,cv2
P=np.load('gis/pts.npy',mmap_mode='r')
def h(x0,y0,x1,y1,ppm,out,step=5):
    r=.2;p=np.array(P[(P[:,0]>x0)&(P[:,0]<x1)&(P[:,1]>y0)&(P[:,1]<y1)&(P[:,2]<45)]);p=p[np.argsort(p[:,2])]
    H=np.full((int((y1-y0)/r),int((x1-x0)/r)),np.nan,np.float32);H[((y1-p[:,1])/r).astype(int).clip(0,H.shape[0]-1),((p[:,0]-x0)/r).astype(int).clip(0,H.shape[1]-1)]=p[:,2]
    m=np.isnan(H);H[m]=-9;H=np.where(m,cv2.dilate(H,np.ones((3,3))),H);z=np.clip(H,0,20)
    c=cv2.applyColorMap((z/20*255).astype(np.uint8),cv2.COLORMAP_TURBO);g=cv2.Sobel(H,5,1,0)-cv2.Sobel(H,5,0,1);c=np.clip(c*np.clip(.8+g*.15,.3,1.25)[...,None],0,255).astype(np.uint8)
    c=cv2.resize(c,(int((x1-x0)*ppm),int((y1-y0)*ppm)),interpolation=cv2.INTER_AREA);cv2.imwrite(out,geo.grid(c,x0,y1,ppm,step))
h(40,65,215,175,11,'sheets/h-n.png');h(245,-215,470,95,7,'sheets/h-stad.png',10)
cv2.imwrite('sheets/o-stad.jpg',geo.grid(geo.ortho('2026',245,-215,470,95,7),245,95,7,10))
cv2.imwrite('sheets/o-n.jpg',geo.grid(geo.ortho('2024',40,65,215,205,11),40,205,11,5))
