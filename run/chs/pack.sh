#!/bin/zsh
# Copies the finished build into twin/ (viewer, model, life layer, Blender file).
cd "${0:A:h}/../.."; mkdir -p twin/life
cp run/chs/out/chs.glb twin/campus.glb; cp src/campus/web/* twin/
.venv/bin/python - <<'P'
import json,shutil
O='run/chs/out/life/';J=json.load(open(O+'life.json'))
for f in ['life.json','life.bin','lawn.png']+[a['name']+x for a in J['avatars'] for x in('.webp','-n.webp')]+['car%s.webp'%c['name'] for c in J['cars']]: shutil.copy(O+f,'twin/life/'+f)
P
blender -b --factory-startup -P run/chs/toblend.py -- twin/campus.glb twin/campus.blend | tail -1; rm -f twin/campus.blend1
