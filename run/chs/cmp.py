import cv2,numpy as np,geo,sys;from shot import shots
def top(x0,y0,x1,y1,ppm=8,out='sheets/cmp.jpg'):
    w,h=int((x1-x0)*ppm),int((y1-y0)*ppm);cx,cy=(x0+x1)/2,(y0+y1)/2;H=900;f=2*np.degrees(np.arctan((y1-y0)/2/H))
    a=shots([f'{cx},{cy-.01},{H};{cx},{cy},0;{f}'],w,h)[0];b=geo.ortho('2026',x0,y0,x1,y1,ppm);cv2.imwrite(out,np.hstack([geo.grid(b,x0,y1,ppm),geo.grid(a,x0,y1,ppm)]))
if __name__=='__main__': top(*map(float,sys.argv[1:5]),ppm=float(sys.argv[5]),out=sys.argv[6])
