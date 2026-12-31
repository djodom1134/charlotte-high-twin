"""plot laser returns under roofs: walls show up as lines. Writes sheets/w-*.png and plane list"""
import numpy as np,geo,cv2,sys
P=np.load('gis/pts.npy',mmap_mode='r');H=np.load('gis/hmap.npy');X0,Y1=-10,150
def plot(x0,y0,x1,y1,ppm,out,lo=.7,gap=1.0):
    p=np.array(P[(P[:,0]>x0)&(P[:,0]<x1)&(P[:,1]>y0)&(P[:,1]<y1)&(P[:,2]>lo)&(P[:,2]<20)])
    i=np.clip(((p[:,0]-X0)*4).astype(int),0,H.shape[1]-1);j=np.clip(((Y1-p[:,1])*4).astype(int),0,H.shape[0]-1)
    # any roof within .5 m well above point
    K=cv2.dilate(H,np.ones((5,5)))
    m=(K[j,i]>p[:,2]+gap)&(K[j,i]>3);p=p[m]
    im=np.zeros((int((y1-y0)*ppm),int((x1-x0)*ppm)),np.float32);np.add.at(im,(((y1-p[:,1])*ppm).astype(int).clip(0,im.shape[0]-1),((p[:,0]-x0)*ppm).astype(int).clip(0,im.shape[1]-1)),1)
    im=np.clip(im*90,0,255).astype(np.uint8);im=cv2.dilate(im,np.ones((2,2)));cv2.imwrite(out,geo.grid(cv2.cvtColor(im,cv2.COLOR_GRAY2BGR),x0,y1,ppm,5))
plot(-10,-45,120,40,14,'sheets/w-south.png');plot(-12,65,106,150,14,'sheets/w-north.png');plot(100,-70,250,110,10,'sheets/w-east.png')
