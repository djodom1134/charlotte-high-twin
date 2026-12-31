"""Blender: blender -b --factory-startup -P people.py -- ASSETS OUT NAME...
Turns Rocketbox avatars into meshes with three levels of detail, a colour and normal atlas, and skin matrices for every clip frame."""
import bpy,sys,json,os
import numpy as np
from mathutils import Matrix,Vector
A,O,*NAMES=sys.argv[sys.argv.index('--')+1:]
SKIP=('Eye','Jaw','Lip','lip','Tongue','Mouth','Masseter','Caninus','Cheek','Eyebrow','Nose')
CLIPS=dict(walk=('walk_neutral',30,None),stroll=('walk_neutral_02',30,None),desk=('sit_table_idle_neutral_01',10,8),desk2=('sit_table_idle_look_around',10,5),sit=('sit_chair_idle_neutral_01',10,8),talk=('gestic_talk_neutral_01',12,9),listen=('gestic_listen_neutral_01',10,8),text=('cell_phone_textmessage',10,8),idle=('idle_neutral_01',10,6),teach=('gestic_presentation_left_01',12,6))
clear=lambda:bpy.ops.wm.read_factory_settings(use_empty=True)
def keep(n): return not any(s in n for s in SKIP) and not (('Finger' in n) and len(n.split('Finger')[1])==2 and n.endswith('2')) and 'Nub' not in n and 'Footsteps' not in n
def anims(sex):
    """name -> (fps, frames[{bone: local matrix}], pelvis positions in metres)"""
    out={}
    for c,(f,fps,sec) in CLIPS.items():
        clear();bpy.ops.import_scene.fbx(filepath=f'{A}/anim/{sex}_{f}.fbx');r=[o for o in bpy.data.objects if o.type=='ARMATURE'][0];a,b=r.animation_data.action.frame_range;src=30
        n0=0 if sec is None else min(40,int((b-a)*.05));L=int(b-a) if sec is None else min(int(sec*src),int(b-a)-n0);step=src/fps;fr=np.arange(0,L,step);mix=0 if sec is None else int(1.2*fps);ext=fr if mix==0 else np.arange(0,min(L+mix*step,b-a-n0),step)
        F=[]
        for t in ext:
            bpy.context.scene.frame_set(int(a+n0+t));F.append({p.name:((p.parent.matrix.inverted()@p.matrix) if p.parent else r.matrix_world@p.matrix) for p in r.pose.bones})
        s=r.matrix_world.copy();N=len(fr)-(0 if mix==0 else 0)
        out[c]=dict(fps=fps,F=F,n=len(fr),mix=max(0,len(ext)-len(fr)),W=s,rest={p.name:p.bone.matrix_local.copy() for p in r.pose.bones})
    return out
def image(p,size):
    im=bpy.data.images.load(p);w,h=im.size;a=np.array(im.pixels[:],'f4').reshape(h,w,4);bpy.data.images.remove(im);k=(h//size[1],w//size[0])
    return a[:h//k[0]*k[0],:w//k[1]*k[1]].reshape(size[1],k[0],size[0],k[1],4).mean((1,3)) if k[0]>=1 and k[1]>=1 else a
def write(p,a,q=88):
    im=bpy.data.images.new('x',a.shape[1],a.shape[0],alpha=True,float_buffer=False);im.colorspace_settings.name='Non-Color';im.alpha_mode='CHANNEL_PACKED';im.pixels.foreach_set(a.astype('f4').ravel());im.filepath_raw=p;im.file_format='WEBP';im.save(quality=q);bpy.data.images.remove(im)
def tri(me):
    me.calc_loop_triangles();n=len(me.loop_triangles);t=np.empty(n*3,'i4');me.loop_triangles.foreach_get('loops',t);m=np.empty(n,'i4');me.loop_triangles.foreach_get('material_index',m);return t.reshape(-1,3),m
def pack(V,W,bones):
    """A backpack fitted to the back and shoulders of this mesh, in metres. Returns v,n,t,part"""
    v,n,t,c=[],[],[],[];k0=[0]
    def grid(P,part,cl=True):
        P=np.array(P);r,s=P.shape[:2];ix=np.arange(r*s).reshape(r,s);f=[]
        for i in range(r-1):
            for j in range(s if cl else s-1): a,b,d,e=ix[i,j],ix[i,(j+1)%s],ix[i+1,(j+1)%s],ix[i+1,j];f+=[(a,b,d),(a,d,e)]
        q=P.reshape(-1,3);f=np.array(f);nn=np.zeros_like(q);fn=np.cross(q[f[:,1]]-q[f[:,0]],q[f[:,2]]-q[f[:,0]]);[np.add.at(nn,f[:,i],fn) for i in range(3)]
        ctr=q.mean(0)
        if part!=2 and ((q-ctr)*nn).sum()<0: f=f[:,::-1];nn=-nn
        nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9);v.append(q);n.append(nn);t.append(f+k0[0]);c.append(np.full(len(q),part));k0[0]+=len(q)
    def puff(cx,cy,cz,w,d,h,part,e=.45,rn=20,sn=36):
        R=[]
        for u in np.linspace(-np.pi/2,np.pi/2,rn):
            cu=np.sign(np.cos(u))*abs(np.cos(u))**e;su=np.sign(np.sin(u))*abs(np.sin(u))**e;R.append([(cx+w/2*cu*np.sign(np.cos(p))*abs(np.cos(p))**e,cy+d/2*cu*np.sign(np.sin(p))*abs(np.sin(p))**e*(1-.18*max(su,0)),cz+h/2*su) for p in np.linspace(0,2*np.pi,sn,endpoint=False)])
        grid(R,part)
    tors=np.isin(np.argmax(W,1),[bones.index(b) for b in bones if any(s in b for s in('Spine','Clavicle','Neck','UpperArm'))]);T=V[tors];sh=np.percentile(T[abs(T[:,0])<.1][:,2],97)
    top=sh-.03;mid=top-.23;bk=T[(abs(T[:,0])<.09)&(T[:,2]>mid-.12)&(T[:,2]<top-.05)][:,1].max();y=bk+.075
    puff(0,y,mid,.30,.17,.45,0);puff(0,y+.085,mid-.09,.235,.075,.22,1);puff(-.15,y,mid-.12,.05,.11,.17,1);puff(.15,y,mid-.12,.05,.11,.17,1)
    puff(0,y+.055,mid+.115,.265,.075,.014,2,.6,8);puff(0,y+.092,mid+.005,.21,.07,.012,2,.6,8)
    grid([[(-.035+x_*.07,y-.04+.012*np.cos(a),top+.02+.03*np.sin(np.pi*x_)+.012*np.sin(a)) for a in np.linspace(0,2*np.pi,8,endpoint=False)] for x_ in np.linspace(0,1,10)],2)
    for s in(-1,1):  # straps follow the shoulder: outermost torso point at each angle round the armhole centre
        S=T[(abs(T[:,0]*s-.1)<.035)&(T[:,2]>mid-.05)];c0=np.array([(S[:,1].max()+S[:,1].min())/2,top-.10]);d=S[:,1:]-c0;an=np.arctan2(d[:,1],d[:,0]);ra=np.hypot(*d.T);path=[]
        for a in np.linspace(.25,np.pi+.35,22):
            w=np.exp(-((an-a+np.pi)%(2*np.pi)-np.pi)**2/.03);r=(ra**6*w).sum()/max(w.sum(),1e-9);r=max(r,1e-9)**(1/6)+.012;path.append((s*.1,c0[0]+r*np.cos(a),c0[1]+r*np.sin(a)))
        e=np.array(path[-1]);path+=[tuple(e*(1-u)+np.array([s*.15,bk-.02,mid-.17])*u+np.array([s*.035*np.sin(np.pi*u),0,0])) for u in np.linspace(.12,1,8)]
        path=np.array(path);R=[]
        for i,p in enumerate(path):
            tg=path[min(i+1,len(path)-1)]-path[max(i-1,0)];tg/=np.linalg.norm(tg);sd=np.array([1.,0,0]);sd-=tg*(sd@tg);sd/=np.linalg.norm(sd);up=np.cross(tg,sd);w=.028 if i<22 else .014
            R.append([p+sd*w*np.sign(np.cos(a))*abs(np.cos(a))**.5+up*.007*np.sign(np.sin(a))*abs(np.sin(a))**.5 for a in np.linspace(0,2*np.pi,10,endpoint=False)])
        grid(R,3)
    return np.concatenate(v),np.concatenate(n),np.concatenate(t),np.concatenate(c),y+.05
AN={}
for name in NAMES:
    sex='f' if 'Female' in name else 'm'
    if sex not in AN: AN[sex]=anims(sex)
    clear();d=f'{A}/people/{name}';bpy.ops.import_scene.fbx(filepath=f'{d}/{name}.fbx');arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0];ob=max((o for o in bpy.data.objects if o.type=='MESH'),key=lambda o:len(o.data.polygons))
    rest={b.name:b.matrix_local.copy() for b in arm.data.bones};par={b.name:b.parent.name if b.parent else None for b in arm.data.bones};order=[b.name for b in arm.data.bones];bones=[b for b in order if keep(b)]
    def up(b):
        while b and b not in bones: b=par.get(b)
        return bones.index(b) if b else 0
    WM=ob.matrix_world.copy();AW=arm.matrix_world.copy();gi={g.index:up(g.name) if g.name in par else 0 for g in ob.vertex_groups};me=ob.data
    mats=[m.name.split('.')[0].split('_')[-1] for m in me.materials];files=os.listdir(d);get=lambda k,s:next((f'{d}/{f}' for f in files if f.endswith(f'{k}_{s}.tga')),None)
    # atlas: body 1024 at the left, head 768 upper right, hair and lashes 768x256 lower right
    BOX=dict(body=(0,0,1024,1024),head=(1024,256,768,768),opacity=(1024,0,768,256));AT=np.zeros((1024,1792,4),'f4');NM=np.zeros((1024,1792,4),'f4');NM[...,:2]=.5;NM[...,3]=1
    for k in('body','head','opacity'):
        x,y,w,h=BOX[k];p=get(k,'color')
        if p:
            big=image(p,(1024,1024));yi=(np.arange(h)*1024//h);xi=(np.arange(w)*1024//w);im=big if (w,h)==(1024,1024) else np.stack([bpy_r for bpy_r in [big[yi][:,xi]]])[0];AT[y:y+h,x:x+w]=im
            if k!='opacity': AT[y:y+h,x:x+w,3]=1
        p=get(k,'normal')
        if p: big=image(p,(1024,1024));NM[y:y+h,x:x+w,:2]=big[(np.arange(h)*1024//h)][:,(np.arange(w)*1024//w)][...,:2]
    def grab(m):
        t,mi=tri(m);nl=len(m.loops);vi=np.empty(nl,'i4');m.loops.foreach_get('vertex_index',vi);uv=np.empty(nl*2,'f4');m.uv_layers[0].data.foreach_get('uv',uv);uv=uv.reshape(-1,2);co=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',co);co=co.reshape(-1,3);nn=np.empty(nl*3,'f4');m.corner_normals.foreach_get('vector',nn);nn=nn.reshape(-1,3)
        R=np.array(WM);co=co@R[:3,:3].T+R[:3,3];nn=nn@np.linalg.inv(R[:3,:3]);nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
        W=np.zeros((len(co),len(bones)),'f4')
        for v in m.vertices:
            for g in v.groups: W[v.index,gi.get(g.group,0)]+=g.weight
        lm=np.zeros(nl,'i4');lm[t.ravel()]=np.repeat(mi,3);U=np.empty_like(uv);u=np.clip(uv-np.floor(uv.mean(0)),.001,.999) if 0 else uv%1.0
        for i,k in enumerate(mats):
            x,y,w,h=BOX.get(k,BOX['body']);s=lm==i;U[s]=np.c_[(x+u[s,0]*w)/1792,(y+u[s,1]*h)/1024]
        key=np.c_[vi,np.round(U*4096).astype(int),np.round(nn*20).astype(int)];_,f,inv=np.unique(key,axis=0,return_index=True,return_inverse=True);inv=inv.ravel();ww=W[vi[f]];ix=np.argsort(-ww,1)[:,:4];wt=np.take_along_axis(ww,ix,1);wt/=np.maximum(wt.sum(1,keepdims=True),1e-9);wb=np.round(wt*255).astype(int);wb[:,0]+=255-wb.sum(1)
        return dict(v=co[vi[f]],n=nn[f],uv=U[f],t=inv[t],j=ix.astype('u1'),w=wb.astype('u1'),mi=mi,W=ww)
    LO=[]
    for k in(1,.24,.055):
        if k<1:
            for m in list(ob.modifiers): ob.modifiers.remove(m)
            md=ob.modifiers.new('d','DECIMATE');md.ratio=k;dg=bpy.context.evaluated_depsgraph_get();m2=bpy.data.meshes.new_from_object(ob.evaluated_get(dg));LO.append(grab(m2))
        else:
            for m in list(ob.modifiers): ob.modifiers.remove(m)
            LO.append(grab(me))
    L=LO[0]
    # shirt mask: texels on torso and arms that do not look like skin; stored in the blue channel of the normal atlas
    hx=AT[256:1024,1024:1792,:3];face=hx[330:430,330:440].reshape(-1,3);skin=np.median(face,0);b=AT[:1024,:1024,:3];lum=b.mean(2,keepdims=True)+.02;ch=b/lum-skin/(skin.mean()+.02);sk=(np.sqrt((ch**2).sum(2))<.22)&(abs(np.log((b.mean(2)+.02)/(skin.mean()+.02)))<.75)
    ub=np.array([any(s in b_ for s in('Spine','Clavicle','UpperArm','Forearm')) for b_ in bones]);tt=L['t'][L['mi']==mats.index('body')];top=ub[np.argmax(L['W'][tt].sum(1),1)];M=np.zeros((1024,1024),'f4')
    for q in L['uv'][tt[top]]*[1792,1024]:
        lo=np.floor(q.min(0)).astype(int)-1;hi=np.ceil(q.max(0)).astype(int)+2;lo=np.maximum(lo,0);hi=np.minimum(hi,1024)
        if (hi<=lo).any(): continue
        X,Y=np.meshgrid(np.arange(lo[0],hi[0])+.5,np.arange(lo[1],hi[1])+.5);e=[(q[(i+1)%3,0]-q[i,0])*(Y-q[i,1])-(q[(i+1)%3,1]-q[i,1])*(X-q[i,0]) for i in range(3)];s=np.sign((q[1,0]-q[0,0])*(q[2,1]-q[0,1])-(q[1,1]-q[0,1])*(q[2,0]-q[0,0]))
        M[lo[1]:hi[1],lo[0]:hi[0]]=np.maximum(M[lo[1]:hi[1],lo[0]:hi[0]],np.all([x*s>-1.5*np.hypot(*(q[(i+1)%3]-q[i])) for i,x in enumerate(e)],0))
    from numpy.lib.stride_tricks import sliding_window_view as sw
    soft=lambda a,r=2:sw(np.pad(a,r,'edge'),(2*r+1,2*r+1)).mean((2,3));M=soft(M*(soft(sk.astype('f4'),4)<.5));NM[:1024,:1024,2]=M;mlum=float((AT[:1024,:1024,:3].mean(2)*M).sum()/max(M.sum(),1))
    write(f'{O}/{name}.webp',AT,86);write(f'{O}/{name}-n.webp',NM,84)
    # clips
    legs=lambda R:np.linalg.norm((R['Bip01 L Thigh'].translation-R['Bip01 L Calf'].translation))+np.linalg.norm((R['Bip01 L Calf'].translation-R['Bip01 L Foot'].translation))
    IR={b:rest[b].inverted() for b in order};loc={b:(rest[par[b]].inverted()@rest[b]).to_translation() if par[b] else rest[b].to_translation() for b in order};frames=[];info={};at=0;AWi=AW.inverted()
    for c,a in AN[sex].items():
        kk=float(legs(rest)/legs(a['rest']));ex=a['n']+a['mix'];S=np.empty((ex,len(bones),4,4),'f8');feet=np.empty((ex,2,3))
        for i,F in enumerate(a['F'][:ex]):
            G={}
            for b_ in order:
                if b_ not in F: G[b_]=(G[par[b_]] if par[b_] else Matrix())@Matrix.Translation(loc[b_]);continue
                R=F[b_].to_quaternion().to_matrix().to_4x4()
                if par[b_] is None:  # the clip holds world matrices for the root: put them in this rig's own space
                    q=Matrix.Translation(F[b_].translation*(kk if c not in('desk','desk2','sit') else 1))@R;g=AWi@q;G[b_]=Matrix.Translation(g.translation)@g.to_quaternion().to_matrix().to_4x4()
                else: G[b_]=G[par[b_]]@Matrix.Translation(loc[b_])@R
            for k,b_ in enumerate(bones): S[i,k]=np.array(AW@G[b_]@IR[b_]@AWi)
            for k,b_ in enumerate(('Bip01 L Foot','Bip01 R Foot')): feet[i,k]=np.array((AW@G[b_]).translation)
        pv=bones.index('Bip01 Pelvis');P=(np.array(AW@rest['Bip01 Pelvis']))[:3,3];pel=np.array([S[i,pv,:3,:3]@P+S[i,pv,:3,3] for i in range(ex)]);n=a['n'];sp=0
        if c in('walk','stroll'):
            dy=(pel[-1]-pel[0])/(ex-1);v=dy[:2];sp=float(np.hypot(*v)*a['fps'])
            for i in range(ex): S[i,:,:2,3]-=v*i+pel[0,:2]
        else: S[:,:,:2,3]-=pel[:,:2].mean(0)[None,None]
        for i in range(a['mix']): w=(i+1)/(a['mix']+1);S[i]=S[i]*w+S[n+i]*(1-w)
        if c not in('desk','desk2','sit'):  # soles on the ground
            v=L['v'];lowf=[]
            for i in range(0,n,max(1,n//8)):
                Q=np.einsum('nk,nkij->nij',L['w']/255.,S[i][L['j']]);lowf.append((np.einsum('nij,nj->ni',Q[:,:3,:3],v)+Q[:,:3,3])[:,2].min())
            S[:,:,2,3]-=np.median(lowf)
        info[c]=dict(at=at,n=n,fps=a['fps'],speed=round(sp,3));at+=n;frames.append(S[:n,:,:3,:].astype('f4'))
    F=np.concatenate(frames);pk=pack(L['v'],L['W'],bones);sb=bones.index('Bip01 Spine2');hand=bones.index('Bip01 R Hand');hp=np.array(AW@rest['Bip01 R Hand'])[:3,3];fp=np.array(AW@rest['Bip01 R Finger2'])[:3,3]
    out=dict(F=F.astype('f2'),info=json.dumps(dict(clips=info,bones=bones,shirt=mlum,spine=sb,hand=hand,palm=((hp*.35+fp*.65)).round(3).tolist(),height=float(L['v'][:,2].max()),back=float(pk[4]))),pv=pk[0].astype('f4'),pn=pk[1].astype('f4'),pt=pk[2].astype('i4'),pc=pk[3].astype('u1'))
    for i,l in enumerate(LO):
        for k in'v n uv t j w'.split(): out[f'{k}{i}']=l[k]
    np.savez(f'{O}/{name}.npz',**out);print('DONE',name,[len(l['t']) for l in LO],F.shape,{k:(v['n'],v['speed']) for k,v in info.items()},'shirt',round(mlum,2),flush=True)
