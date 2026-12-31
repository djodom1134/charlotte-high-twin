"""getair.py service out W S E N(metres web-merc offsets handled) : stitch native-res county aerial"""
import subprocess,sys,math,urllib.request,json,numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
svc,out=sys.argv[1:3];lo0,la0,lo1,la1=map(float,sys.argv[3:7])
R=6378137;mx=lambda l:R*math.radians(l);my=lambda l:R*math.log(math.tan(math.pi/4+math.radians(l)/2))
r=0.13229193125052918;T=2048;x0,x1,y0,y1=mx(lo0),mx(lo1),my(la0),my(la1)
nx=math.ceil((x1-x0)/r/T);ny=math.ceil((y1-y0)/r/T)
def g(a):
    i,j=a;b=(x0+i*T*r,y1-(j+1)*T*r,x0+(i+1)*T*r,y1-j*T*r)
    u=f"https://agis3.charlottecountyfl.gov/arcgis/rest/services/Aerials/{svc}/MapServer/export?bbox={','.join(map(str,b))}&bboxSR=3857&imageSR=3857&size={T},{T}&format=jpg&f=image"
    for k in range(4):
        try:
            im=cv2.imdecode(np.frombuffer(subprocess.run(['curl','-sS','-m','60',u],capture_output=True).stdout,np.uint8),1)
            if im is not None: return i,j,im
        except Exception as e: err=e
    print('fail',locals().get('err'))
    print('fail',i,j);return i,j,np.zeros((T,T,3),np.uint8)
im=np.zeros((ny*T,nx*T,3),np.uint8)
with ThreadPoolExecutor(6) as p:
    for i,j,t in p.map(g,[(i,j) for i in range(nx) for j in range(ny)]): im[j*T:(j+1)*T,i*T:(i+1)*T]=t
cv2.imwrite(out,im,[1,93]);json.dump(dict(x0=x0,y1=y1,r=r,w=nx*T,h=ny*T),open(out+'.json','w'));print(out,im.shape)
