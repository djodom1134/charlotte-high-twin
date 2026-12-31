"""Blender: blender -b --factory-startup -P cars.py -- IN.glb OUT.npz LENGTH [turn] : one car as three levels of detail with one atlas.
Vertex 'k' holds paint, roughness and metalness; glass triangles are kept apart."""
import bpy,sys,json,re
import numpy as np
from mathutils import Matrix
src,out,LEN,*tr=sys.argv[sys.argv.index('--')+1:];LEN=float(LEN);turn=float(tr[0]) if tr else 0
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=src);bpy.context.view_layer.update()
obs=[o for o in bpy.data.objects if o.type=='MESH'];T=[]
for o in obs: o.data=o.data.copy();o.data.transform(o.matrix_world);o.parent=None;o.matrix_world=Matrix()
for o in bpy.data.objects: o.select_set(o in obs)
bpy.context.view_layer.objects.active=obs[0]
for o in obs:
    if o.data.uv_layers: o.data.uv_layers[0].name='UVMap'
if len(obs)>1: bpy.ops.object.join()
ob=bpy.context.view_layer.objects.active;me=ob.data
v=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',v);v=v.reshape(-1,3)
if np.ptp(v[:,2])>1.2*min(np.ptp(v[:,0]),np.ptp(v[:,1])) and 0: pass
if np.ptp(v[:,0])>np.ptp(v[:,1]): v=np.c_[-v[:,1],v[:,0],v[:,2]]
if turn==180: v[:,:2]*=-1
if turn==1: v=np.c_[v[:,0],v[:,2],-v[:,1]]
lo,hi=v.min(0),v.max(0);v=(v-[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]])*(LEN/(hi[1]-lo[1]));me.vertices.foreach_set('co',v.astype('f4').ravel());me.update()
# materials -> atlas cells
S=512;info=[];cells=[]
def px(im,n=S):
    w,h=im.size;a=np.array(im.pixels[:],'f4').reshape(h,w,-1);a=a if a.shape[2]==4 else np.dstack([a[...,:3],np.ones((h,w))]);k=max(1,w//n),max(1,h//n);b=a[:h//k[1]*k[1],:w//k[0]*k[0]].reshape(h//k[1],k[1],w//k[0],k[0],4).mean((1,3));return b[(np.arange(n)*b.shape[0]//n)][:,(np.arange(n)*b.shape[1]//n)]
for m in me.materials:
    n=m.name.lower();p=next((x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None);im=None;base=(.5,.5,.5)
    if p:
        base=tuple(p.inputs['Base Color'].default_value)[:3];todo=[l.from_node for l in p.inputs['Base Color'].links]
        while todo:
            q=todo.pop()
            if q.type=='TEX_IMAGE': im=q.image;break
            todo+=[l.from_node for i in q.inputs for l in i.links]
    if im is None:
        im=next((x.image for x in m.node_tree.nodes if x.type=='TEX_IMAGE' and x.image and x.image.colorspace_settings.name=='sRGB'),None)
    glass=('glass' in n and not re.search('rim|frame|headlight|light',n));chrome='chrome' in n or 'rim' in n and 'glass' not in n
    paint=im is None and re.search(r'(^|_)body(color|$)|bodycolor|^wx220$|^body|solar_body|dust_body|krmlghtbdy85_body|w451_body$',n) is not None or (n in('body',) and 'MODERN' not in m.name)
    if n in('modernhatch_body','body') and im is not None: paint=True
    if im is not None: cells.append(px(im));c=len(cells)-1
    else: c=-1
    info.append(dict(name=m.name,cell=c,base=base,glass=glass,paint=bool(paint),rough=.18 if chrome else .28 if paint else .3 if 'light' in n else .62,metal=.85 if chrome and im is None else 0.))
print('CAR',src,[(i['name'],i['paint'],i['glass'],i['cell'],tuple(round(x,2) for x in i['base'])) for i in info])
side=2 if len(cells)<=4 else 3 if len(cells)<=9 else 4;N=S*side;AT=np.zeros((N,N,4),'f4');AT[...,3]=1
for i,c in enumerate(cells): y,x=divmod(i,side);AT[y*S:y*S+S,x*S:x*S+S]=c
im=bpy.data.images.new('a',N,N,alpha=False);im.colorspace_settings.name='Non-Color';A2=AT.copy();A2[...,3]=1;im.pixels.foreach_set(A2.ravel());im.filepath_raw=out.replace('.npz','.webp');im.file_format='WEBP';im.save(quality=86)
srgb=lambda c:np.where(np.asarray(c)<.0031308,np.asarray(c)*12.92,1.055*np.maximum(np.asarray(c),1e-9)**(1/2.4)-.055)
D={}
def grab(m,l):
    m.calc_loop_triangles();n=len(m.loop_triangles);t=np.empty(n*3,'i4');m.loop_triangles.foreach_get('loops',t);t=t.reshape(-1,3);mi=np.empty(n,'i4');m.loop_triangles.foreach_get('material_index',mi);nl=len(m.loops);vi=np.empty(nl,'i4');m.loops.foreach_get('vertex_index',vi);co=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',co);co=co.reshape(-1,3);nn=np.empty(nl*3,'f4');m.corner_normals.foreach_get('vector',nn);nn=nn.reshape(-1,3);uv=np.zeros((nl,2),'f4')
    if m.uv_layers: a=np.empty(nl*2,'f4');m.uv_layers[0].data.foreach_get('uv',a);uv=a.reshape(-1,2)
    V,N_,U,C,K=co[vi[t]].reshape(-1,3),nn[t].reshape(-1,3),uv[t],np.ones((n*3,3),'f4'),np.zeros((n*3,3),'f4');U=U-np.floor(U.mean(1,keepdims=True));gl=np.zeros(n,bool)
    for i,x in enumerate(info):
        s=np.repeat(mi==i,3);gl|=(mi==i)&x['glass']
        if x['cell']>=0: r,c=divmod(x['cell'],side);U[mi==i]=(np.clip(U[mi==i],.004,.996)+[c,r])/side
        else: U[mi==i]=-1;C[s]=srgb(x['base']) if not x['paint'] else 1
        K[s]=(x['paint'],x['rough'],x['metal'])
    U=U.reshape(-1,2);key=np.c_[np.round(V*5000),np.round(N_*16),np.round(U*4096),np.round(C*255),np.round(K*100)].astype(int);_,f,inv=np.unique(key,axis=0,return_index=True,return_inverse=True);inv=inv.ravel().reshape(-1,3)
    D.update({f'v{l}':V[f],f'n{l}':N_[f],f'uv{l}':U[f],f'c{l}':(C[f].clip(0,1)*255).astype('u1'),f'k{l}':(K[f]*255).astype('u1'),f't{l}':inv[~gl],f'g{l}':inv[gl]});print('  lod',l,n,len(f))
for l,r in enumerate((1,.22,.045)):
    n=len(me.polygons);r=min(1,r*20000/max(n,1)) if l==0 and n>30000 else r
    if r<1:
        for q in list(ob.modifiers): ob.modifiers.remove(q)
        md=ob.modifiers.new('d','DECIMATE');md.ratio=r;grab(bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())),l)
    else: grab(me,l)
np.savez(out,**D);print('  size',np.ptp(v,axis=0)*(LEN/np.ptp(v[:,1])))
