"""One frame: metres, origin at LAT0,LON0, x/y turned by ROT so buildings are square; z above NAVD ground Z0."""
import math,json,numpy as np,cv2,os
H=os.path.dirname(os.path.abspath(__file__));R=6378137;LAT0,LON0=26.92706,-82.03912;C=math.cos(math.radians(LAT0))
F=json.load(open(H+'/frame.json')) if os.path.exists(H+'/frame.json') else dict(rot=0,z0=0)
mx=lambda l:R*np.radians(l);my=lambda l:R*np.log(np.tan(np.pi/4+np.radians(l)/2));X0,Y0=mx(LON0),my(LAT0)
def merc(X,Y):
    x=(np.asarray(X)-X0)*C;y=(np.asarray(Y)-Y0)*C;c,s=math.cos(F['rot']),math.sin(F['rot']);return x*c+y*s,-x*s+y*c
def unmerc(x,y):
    c,s=math.cos(F['rot']),math.sin(F['rot']);x,y=np.asarray(x),np.asarray(y);return (x*c-y*s)/C+X0,(x*s+y*c)/C+Y0
def ll(lon,lat): return merc(mx(np.asarray(lon)),my(np.asarray(lat)))
def ortho(name,x0,y0,x1,y1,ppm):
    """north-up picture of the local frame, ppm pixels per metre"""
    m=json.load(open(f'{H}/gis/a-{name}.jpg.json'));im=cv2.imread(f'{H}/gis/a-{name}.jpg')
    w,h=int((x1-x0)*ppm),int((y1-y0)*ppm);u,v=np.meshgrid((np.arange(w)+.5)/ppm+x0,y1-(np.arange(h)+.5)/ppm)
    X,Y=unmerc(u,v);return cv2.remap(im,((X-m['x0'])/m['r']-.5).astype(np.float32),((m['y1']-Y)/m['r']-.5).astype(np.float32),cv2.INTER_CUBIC)
def grid(im,x0,y1,ppm,step=10):
    im=im.copy();h,w=im.shape[:2]
    for X in range(math.ceil(x0/step)*step,int(x0+w/ppm)+1,step):
        u=int((X-x0)*ppm);cv2.line(im,(u,0),(u,h),(0,255,255) if X%50==0 else (0,200,200),1);cv2.putText(im,str(X),(u+2,12),0,.42,(0,0,255),1,16)
    for Y in range(math.ceil((y1-h/ppm)/step)*step,int(y1)+1,step):
        v=int((y1-Y)*ppm);cv2.line(im,(0,v),(w,v),(0,255,255) if Y%50==0 else (0,200,200),1);cv2.putText(im,str(Y),(2,v-2),0,.42,(0,0,255),1,16)
    return im
