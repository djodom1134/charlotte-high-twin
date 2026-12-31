import numpy as np,geo,cv2
P=np.load('gis/pts.npy',mmap_mode='r');x0,y0,x1,y1=-10,-80,250,150;r=.25
P=np.array(P[(P[:,0]>x0)&(P[:,0]<x1)&(P[:,1]>y0)&(P[:,1]<y1)&(P[:,4]==1)&(P[:,2]<40)])
w,h=int((x1-x0)/r),int((y1-y0)/r);i=((P[:,0]-x0)/r).astype(int);j=((y1-P[:,1])/r).astype(int)
H=np.full((h,w),-9.,np.float32);np.maximum.at(H,(j,i),P[:,2]);m=(H<-8).astype(np.uint8);H=np.where(m,cv2.dilate(H,np.ones((3,3))),H);np.save('gis/hmap.npy',H)
c=cv2.applyColorMap(np.clip(H/18*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO);gx=cv2.Sobel(H,5,1,0);gy=cv2.Sobel(H,5,0,1);s=np.clip(.75+(gx-gy)*.12,.3,1.2)
c=np.clip(c*s[...,None],0,255).astype(np.uint8);c=cv2.resize(c,None,fx=2,fy=2);cv2.imwrite('sheets/height.png',geo.grid(c,x0,y1,8))
cv2.imwrite('sheets/ortho26.jpg',geo.grid(geo.ortho('2026',x0,y0,x1,y1,8),x0,y1,8));cv2.imwrite('sheets/ortho24.jpg',geo.grid(geo.ortho('2024',x0,y0,x1,y1,8),x0,y1,8))
