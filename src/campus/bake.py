"""Light for every vertex of the campus. Runs inside Blender:
    blender -b --factory-startup -P src/campus/bake.py -- job.npz light.npy
job.npz: v,n (probe points and normals), soup_<i>_v/t with colours `rgb` and glow, instances, sun direction.
Result: float16 (probes, 3 passes, rgb): sky, sun bounce, lamps, as radiance of a white surface."""
import sys,time
import bpy,numpy as np
from mathutils import Matrix
job,out=sys.argv[sys.argv.index("--")+1:][:2];S=int((sys.argv[sys.argv.index("--")+3:]+["64"])[0]);J=np.load(job,allow_pickle=True);T0=time.time()
bpy.ops.wm.read_factory_settings(use_empty=True);C=bpy.context.collection
def mesh(name,v,t,mat):
    d=bpy.data.meshes.new(name);d.vertices.add(len(v));d.vertices.foreach_set("co",v.astype("f4").ravel());d.loops.add(t.size);d.loops.foreach_set("vertex_index",t.astype("i4").ravel());d.polygons.add(len(t));d.polygons.foreach_set("loop_start",np.arange(0,t.size,3,dtype="i4"));d.update();d.materials.append(mat);return d
glows=[]
def material(name,rgb,glow):
    m=bpy.data.materials.new(name);m.use_nodes=True;N=m.node_tree.nodes;N.clear();o=N.new("ShaderNodeOutputMaterial")
    if glow: s=N.new("ShaderNodeEmission");s.inputs["Color"].default_value=(*rgb,1);s.inputs["Strength"].default_value=glow;glows.append((s.inputs["Strength"],glow))
    else: s=N.new("ShaderNodeBsdfDiffuse");s.inputs["Color"].default_value=(*rgb,1)
    m.node_tree.links.new(s.outputs[0],o.inputs["Surface"]);return m
names,rgb,glow=J["mat_names"],J["mat_rgb"],J["mat_glow"];M=[material(str(a),b,float(g)) for a,b,g in zip(names,rgb,glow)]
for i in J["soup"]: C.objects.link(bpy.data.objects.new(f"s{i}",mesh(f"s{i}",J[f"s{i}_v"],J[f"s{i}_t"],M[i])))
for k in J["protos"]:
    ds=[mesh(f"{k}.{i}",J[f"p_{k}_{i}_v"],J[f"p_{k}_{i}_t"],M[int(i)]) for i in J[f"p_{k}"]]
    for A in J[f"i_{k}"]:
        for d in ds: o=bpy.data.objects.new(d.name,d);o.matrix_world=Matrix(A.tolist());C.objects.link(o)
p,n=J["v"].astype("f8"),J["n"].astype("f8");side=np.cross(n,np.where(abs(n[:,2:])<.9,(0,0,1.),(1.,0,0)));side/=np.linalg.norm(side,axis=1,keepdims=True);up=np.cross(n,side)
c=np.stack([p+.002*(side*a+up*b) for a,b in((1,0),(-.5,.87),(-.5,-.87))],1).reshape(-1,3);pr=bpy.data.objects.new("probe",mesh("probe",c,np.arange(len(c)).reshape(-1,3),material("w",(1,1,1),0)));C.objects.link(pr)
for r in("camera","diffuse","glossy","transmission","volume_scatter","shadow"): setattr(pr,"visible_"+r,False)
L=pr.data.color_attributes.new("light","FLOAT_COLOR","CORNER");pr.data.color_attributes.active_color=L
from mathutils import Vector
sun=bpy.data.lights.new("sun","SUN");sun.energy=float(J["sun_power"]);sun.color=(1,.95,.86);sun.angle=.01;so=bpy.data.objects.new("sun",sun);so.rotation_euler=Vector((-J["sun"]).tolist()).to_track_quat("-Z","Y").to_euler();C.objects.link(so)
sc=bpy.context.scene;w=bpy.data.worlds.new("sky");w.use_nodes=True;bg=next(k for k in w.node_tree.nodes if k.type=="BACKGROUND");bg.inputs["Color"].default_value=(.74,.88,1,1);sc.world=w;sc.render.engine="CYCLES"
P=bpy.context.preferences.addons["cycles"].preferences;P.compute_device_type="METAL";P.get_devices()
for d in P.devices: d.use=d.type!="CPU"
sc.cycles.device="GPU";sc.cycles.samples=S;sc.cycles.use_adaptive_sampling=False;sc.cycles.max_bounces=sc.cycles.diffuse_bounces=5;sc.cycles.sample_clamp_indirect=4;sc.cycles.caustics_reflective=sc.cycles.caustics_refractive=False
pr.select_set(True);bpy.context.view_layer.objects.active=pr;R=np.zeros((len(p),3,3),"f2");print("scene",len(p),"probes",round(time.time()-T0,1),flush=True)
for k,(sky,s,lamp,flt) in enumerate(((float(J["sky"]),0,0,{"DIRECT","INDIRECT"}),(0,1,0,{"INDIRECT"}),(0,0,1,{"DIRECT","INDIRECT"}))):
    bg.inputs["Strength"].default_value=sky;so.hide_render=not s
    for q,g in glows: q.default_value=g*lamp
    bpy.ops.object.bake(type="DIFFUSE",pass_filter=flt,target="VERTEX_COLORS");g=np.empty(12*len(p),"f4");pr.data.color_attributes["light"].data.foreach_get("color",g);R[:,k]=g.reshape(-1,3,4)[...,:3].mean(1);print("pass",k,np.percentile(R[:,k].astype("f4").mean(1),[5,50,95]).round(3),round(time.time()-T0,1),flush=True)
np.save(out,R)
