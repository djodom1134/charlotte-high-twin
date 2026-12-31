import bpy,sys,glob
from mathutils import Vector
import numpy as np
w=sys.argv[sys.argv.index('--')+1]
def clear(): bpy.ops.wm.read_factory_settings(use_empty=True)
if w=='people':
    clear();bpy.ops.import_scene.fbx(filepath='people/Male_Adult_06/Male_Adult_06.fbx')
    for o in bpy.data.objects: print('OBJ',o.type,o.name,len(o.data.polygons) if o.type=='MESH' else '',[m.name for m in o.data.materials] if o.type=='MESH' else '',o.matrix_world.to_scale()[:],[round(x,2) for x in o.dimensions],o.parent and o.parent.name)
    a=[o for o in bpy.data.objects if o.type=='ARMATURE'][0];print('BONES',len(a.data.bones),[b.name for b in a.data.bones])
    for m in bpy.data.materials: print('MAT',m.name,[n.image.filepath for n in (m.node_tree.nodes if m.node_tree else []) if n.type=='TEX_IMAGE' and n.image])
    for f in('anim/m_walk_neutral.fbx','anim/m_sit_table_idle_neutral_01.fbx','anim/m_sit_chair_idle_neutral_01.fbx','anim/m_cell_phone_textmessage.fbx'):
        b0=set(bpy.data.objects)
        try: bpy.ops.import_scene.fbx(filepath=f)
        except Exception as e: print('ERR',f,e);continue
        n=[o for o in set(bpy.data.objects)-b0];r=[o for o in n if o.type=='ARMATURE'][0];ac=r.animation_data.action;print('ANIM',f,ac.name,ac.frame_range[:],bpy.context.scene.render.fps,len(r.data.bones),r.matrix_world.to_scale()[:])
        for fr in np.linspace(*ac.frame_range,5):
            bpy.context.scene.frame_set(int(fr));print('  ',int(fr),*[(k,[round(x,3) for x in (r.matrix_world@r.pose.bones[k].head)]) for k in('Bip01','Bip01 Pelvis','Bip01 R Foot','Bip01 L Foot','Bip01 R Hand') if k in r.pose.bones])
else:
    for f in sorted(glob.glob('cars/*.glb')):
        clear();bpy.ops.import_scene.gltf(filepath=f);bpy.context.view_layer.update();P=np.concatenate([np.array([o.matrix_world@Vector(c) for c in o.bound_box]) for o in bpy.data.objects if o.type=='MESH'])
        print('CAR',f,(P.max(0)-P.min(0)).round(2),P.min(0).round(2),sum(len(o.data.polygons) for o in bpy.data.objects if o.type=='MESH'));
        for m in bpy.data.materials: 
            if m.node_tree: print('   ',m.name,[(n.image.name,n.image.size[:]) for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image],[tuple(round(c,2) for c in n.inputs['Base Color'].default_value) for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'])
        print('    objs',[(o.name,len(o.data.polygons)) for o in bpy.data.objects if o.type=='MESH'][:14])
