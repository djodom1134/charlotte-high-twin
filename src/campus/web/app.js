// Campus viewer. The model is z-up metres; three.js is y-up, so campus (x, y, z) is three (x, z, -y).
import * as THREE from 'three'
import { OrbitControls } from './OrbitControls.js'
import { GLTFLoader } from './GLTFLoader.js'
import { makeLife } from './life.js'
const $ = (id) => document.getElementById(id), Q = new URLSearchParams(location.search)
const V = (x, y, z) => new THREE.Vector3(x, z, -y)
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: false, preserveDrawingBuffer: Q.has('shot') })
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; renderer.shadowMap.autoUpdate = false
renderer.toneMapping = THREE.NeutralToneMapping; renderer.localClippingEnabled = true
document.body.prepend(renderer.domElement)
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, 0.08, 2500), orbit = new OrbitControls(camera, renderer.domElement)
orbit.enableDamping = true; orbit.dampingFactor = 0.12; orbit.maxPolarAngle = 1.54; orbit.maxDistance = 900
const sun = new THREE.DirectionalLight(0xffffff, 3); sun.castShadow = true; sun.shadow.mapSize.set(4096, 4096); sun.shadow.bias = -0.0002; sun.shadow.normalBias = 0.05; scene.add(sun, sun.target)
const hemi = new THREE.HemisphereLight(0xbfd6f2, 0xb9ae94, 1.0); scene.add(hemi)
const U = { uDay: { value: 1 }, uLamp: { value: 1 }, uSky: { value: new THREE.Color() }, uEst: { value: 0 } }
const clip = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e4)
const sky = new THREE.Mesh(new THREE.SphereGeometry(2000, 32, 16), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, uniforms: { top: { value: new THREE.Color() }, low: { value: new THREE.Color() }, sun: { value: new THREE.Vector3() }, glow: { value: new THREE.Color() } },
  vertexShader: 'varying vec3 d;void main(){d=normalize(position);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: `varying vec3 d;uniform vec3 top,low,sun,glow;
float h2(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
float n2(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*n2(p);p=mat2(1.6,1.2,-1.2,1.6)*p;a*=.5;}return s;}
void main(){vec3 n=normalize(d);vec3 c=mix(low,top,pow(max(n.y,0.),.45));float s=max(dot(n,sun),0.);
if(n.y>.02){vec2 q=n.xz/(n.y+.12)*1.25;float m=fbm(q+vec2(3.7,1.2)),w=smoothstep(.53,.78,m)*smoothstep(.02,.2,n.y),lit=clamp(1.15-(fbm(q+vec2(3.7,1.2)+sun.xz*.16)-.45)*1.5,.55,1.15);vec3 cl=(low*.55+glow*.55+vec3(.12)*low)*lit;c=mix(c,cl,w*.86);}
c+=glow*(pow(s,900.)*8.+pow(s,14.)*.18);gl_FragColor=vec4(c,1.);
#include <tonemapping_fragment>
#include <colorspace_fragment>
}` })); sky.frustumCulled = false; sky.renderOrder = -9; scene.add(sky)
let life = null, clock = 0, hour = +(Q.get('hour') || 10.5), mode = 'outside', level = 0, rooms = [], titles = {}, layers = [], dirty = 2, walk = null

function sunAt(h) { // Punta Gorda, late February, local standard time
  const lat = 26.93 * Math.PI / 180, dec = -9 * Math.PI / 180, H = (h - 12.7) * 15 * Math.PI / 180
  const el = Math.asin(Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(H)), az = Math.atan2(-Math.cos(dec) * Math.sin(H), Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(H))
  return [V(Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)), el]
}
function light() {
  const [d, el] = sunAt(hour), k = THREE.MathUtils.smoothstep(el, -0.02, 0.35), day = THREE.MathUtils.smoothstep(el, -0.16, 0.3), c = sky.material.uniforms
  sun.userData.d = d; sun.intensity = 3.3 * k; sun.color.setRGB(1, 0.62 + 0.32 * k, 0.36 + 0.5 * k); sun.visible = k > 0.001
  c.top.value.setRGB(0.012 + 0.10 * day, 0.018 + 0.25 * day, 0.05 + 0.62 * day); c.low.value.setRGB(0.03 + 0.62 * day, 0.03 + 0.72 * day, 0.06 + 0.84 * day); c.sun.value.copy(d); c.glow.value.setRGB(1, .8, .5).multiplyScalar(day * k)
  U.uDay.value = 0.03 + day; U.uLamp.value = 1; hemi.intensity = 0.05 + 1.45 * day; exposure()
  $('hour').value = hour; $('clock').textContent = `${Math.floor(hour)}:${String(Math.floor(hour % 1 * 60)).padStart(2, '0')}`; dirty = 3
}
const isInside = () => mode === 'walk' && walk?.in
function exposure() { const k = U.uDay.value; renderer.toneMappingExposure = isInside() || mode === 'floor' ? 1.0 : 1.0 + 0.5 * (1 - Math.min(k, 1)) }

const NOISE = `
float h3(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
float n3(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}
const mat2 TURN=mat2(.8,.6,-.6,.8);
`
function patch(m) { // var: [second sample, large mottling, slab size, dry patches]
  const v = m.userData.var
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, U)
    s.vertexShader = 'attribute vec4 lDay;attribute vec4 lLamp;varying vec3 vDay;varying vec3 vLamp;varying vec3 vAt;\n' + s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvDay=lDay.rgb*lDay.rgb*4.;vLamp=lLamp.rgb*lLamp.rgb*4.;{vec4 q=vec4(position,1.);\n#ifdef USE_INSTANCING\nq=instanceMatrix*q;\n#endif\nvAt=(modelMatrix*q).xyz;}')
    s.fragmentShader = 'varying vec3 vDay;varying vec3 vLamp;varying vec3 vAt;uniform float uDay;uniform float uLamp;\n' + (v ? NOISE : '') + s.fragmentShader.replace('#include <lights_fragment_maps>', '#include <lights_fragment_maps>\nirradiance=(vDay*uDay+vLamp*uLamp)*PI;')
    if (v && m.map) {
      const f = (x) => x.toFixed(3)
      s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', `vec4 tx=texture2D(map,vMapUv);float mixK=0.;vec2 uvB=TURN*vMapUv*.87+vec2(.37,.61);
${v[0] ? 'mixK=smoothstep(.38,.62,n3(vAt*.9)*.6+n3(vAt*2.7)*.4);tx=mix(tx,texture2D(map,uvB),mixK);' : ''}
float big=n3(vAt*.055)*.5+n3(vAt*.21)*.3+n3(vAt*.8)*.2;tx.rgb*=1.+${f(v[1])}*(big-.5)*2.4;
${v[2] ? 'vec2 slab=floor(vMapUv);float sh=h3(vec3(slab,7.));tx.rgb*=.955+.09*sh;tx.rgb*=mix(vec3(1.),vec3(1.012,1.,.975),h3(vec3(slab,3.)));float grime=smoothstep(.55,.85,n3(vAt*.42+9.)*.6+n3(vAt*2.1)*.4);tx.rgb*=1.-.13*grime;' : ''}
${v[3] ? `float dry=smoothstep(.46,.74,n3(vAt*.12+4.)*.55+n3(vAt*.5)*.3+n3(vAt*2.3)*.15);tx.rgb=mix(tx.rgb,tx.rgb*vec3(1.32,1.10,.86),dry*${f(v[3])});float lush=smoothstep(.5,.8,n3(vAt*.19+17.));tx.rgb*=mix(vec3(1.),vec3(.84,.95,.80),lush*${f(v[3])});` : ''}
diffuseColor*=tx;`)
      s.fragmentShader = s.fragmentShader.replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>\n${v[3] ? 'material.specularColor*=.12;material.roughness=1.;' : m.roughnessMap ? 'material.specularColor*=.7;' : ''}`)
      if (v[0]) s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_maps>', THREE.ShaderChunk.normal_fragment_maps.replace(/vec3 mapN = texture2D\( normalMap, vNormalMapUv \)\.xyz \* 2\.0 - 1\.0;/, 'vec3 mapN=texture2D(normalMap,vNormalMapUv).xyz*2.-1.;{vec3 nb=texture2D(normalMap,TURN*vNormalMapUv*.87+vec2(.37,.61)).xyz*2.-1.;nb.xy=nb.xy*TURN;mapN=mix(mapN,nb,mixK);}'))
    }
  }
  m.customProgramCacheKey = () => 'baked' + (v && m.map ? v.join() : '')
}
const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0))

new GLTFLoader().load(Q.get('model') || './campus.glb', (g) => {
  const root = g.scene.getObjectByName('root'); rooms = root.userData.rooms; titles = root.userData.buildings; const mats = new Set()
  root.traverse((o) => {
    if (!o.isMesh) return
    const m = o.material; mats.add(m); for (const k of ['map', 'normalMap', 'roughnessMap']) if (m[k]) m[k].anisotropy = k === 'map' ? 16 : 8
    const baked = !!o.geometry.attributes._day, name = (o.name.match(/^[^~]*/)[0]), layer = (o.parent !== root && o.parent.name && o.parent !== g.scene ? o.parent.name : o.name).replace(/_\d+$/, '')
    if (baked) { o.geometry.setAttribute('lDay', o.geometry.attributes._day); o.geometry.setAttribute('lLamp', o.geometry.attributes._lamp); m.userData.baked = true }
    layers.push(o)
  })
  // glTF names lose punctuation in three.js, so read the layer from the parsed file instead
  const nodes = g.parser.json.nodes
  g.parser.associations.forEach((a, o) => { if (a.nodes !== undefined && o.isObject3D) { o.userData.layer = nodes[a.nodes].name; o.userData.light = nodes[a.nodes].extras?.light } })
  for (const o of layers) {
    let p = o; while (p && !p.userData.layer) p = p.parent
    const full = p.userData.layer; o.userData.L = full; const [b, rest = ''] = full.split('|'); o.userData.b = b; o.userData.part = rest.split('~')[0]
    const m = o.material, e = m.userData
    const glass = m.transparent, glow = e.glow
    m.metalness = 0; if (glow) { m.emissiveIntensity = glow; m.color.setScalar(0) }
    if (o.isInstancedMesh) {
      let q = o; while (q && !q.userData.light) q = q.parent; const ex = q?.userData.light
      if (ex) { const raw = b64(ex), n = o.count, geo = o.geometry = o.geometry.clone(), D = new Uint8Array(n * 4), K = new Uint8Array(n * 4); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { D[i * 4 + c] = raw[i * 6 + c]; K[i * 4 + c] = raw[i * 6 + 3 + c] } geo.setAttribute('lDay', new THREE.InstancedBufferAttribute(D, 4, true)); geo.setAttribute('lLamp', new THREE.InstancedBufferAttribute(K, 4, true)); m.userData.bakedInst = true; if (!glow) { o.material = m.userData.clone ||= (() => { const c = m.clone(); patch(c); return c })() } }
      o.computeBoundingSphere()
    } else if (e.baked && !glow) patch(m)
    o.material.shadowSide = THREE.DoubleSide; o.material.clippingPlanes = [clip]; o.material.clipShadows = false
    o.castShadow = !glass && !glow && !/^c\d/.test(o.userData.part) && !/grass|asphalt|plaza|field|line|track|court|mulch|clay/.test(m.name); o.receiveShadow = !glass && !glow
    if (/^line|curb/.test(m.name)) { m.polygonOffset = true; m.polygonOffsetFactor = -2; m.polygonOffsetUnits = -4 }
    if (glass) { o.renderOrder = 2; m.depthWrite = false; m.side = THREE.DoubleSide }
    if (/mesh/.test(m.name)) o.castShadow = false
  }
  scene.add(g.scene); menu(); const v = Q.get('eye') ? null : 'outside'; show('outside'); light(); view('front'); if (Q.get('eye')) test(Object.fromEntries(Q))
  $('load').remove(); loop(); makeLife({ scene, camera, renderer, sun, sky, U, clip }).then((l) => { life = l; life.on = $('life').checked = !Q.has('empty'); dirty = 3 }).catch((e) => { console.error(e); $('lifeRow').remove() }).finally(() => { window.ready = true })
}, (e) => { if (e.total) $('load').textContent = `Loading the campus… ${Math.round(100 * e.loaded / e.total)}%` }, (e) => { $('load').textContent = 'The model did not load: ' + e.message })

function show(m, l = 0) { // outside | floor l | walk
  mode = m; level = l; const cut = { 1: 2.35, 2: 6.6, 3: 10.1 }[l]
  clip.constant = m === 'floor' ? cut : 1e4
  for (const o of layers) {
    const p = o.userData.part, n = o.userData.L.split('~')[1]
    if (m !== 'floor') o.visible = !/^c/.test(p)
    else o.visible = /^c/.test(p) ? p === 'c' + l || (l === 3 && p === 'c3') : p === 'r' ? false : !/^\d/.test(p) || +p <= l
    if (/^c/.test(p)) o.material.clippingPlanes = null
    if (m === 'floor' && /troffer|diffuser|projector|exit|downlight|highbay/.test(n || '')) o.visible = false
  }
  document.querySelectorAll('#modes button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.m === m + (l || '')))
  orbit.enabled = m !== 'walk'; if (m !== 'walk') { walk = null; camera.near = 0.5; camera.fov = 50 } else { camera.near = 0.06; camera.fov = 68 }
  camera.updateProjectionMatrix(); exposure(); $('tip').textContent = m === 'walk' ? 'Drag to look. W A S D or the arrow keys to walk, Shift to run. Stairs work.' : 'Drag to turn, right-drag to move, scroll to zoom. Double-click a floor to stand there.'; dirty = 3
}
function view(k) { const P = { front: [[-62, -52, 34], [40, 20, 2]], top: [[180, -60, 520], [180, -40, 0]] }[k]; camera.position.copy(V(...P[0])); orbit.target.copy(V(...P[1])); orbit.update() }
function menu() {
  const M = [['outside', 0, 'Outside'], ['floor', 1, 'Floor 1'], ['floor', 2, 'Floor 2'], ['floor', 3, 'Floor 3'], ['walk', 0, 'Walk']]
  for (const [m, l, t] of M) { const b = document.createElement('button'); b.textContent = t; b.dataset.m = m + (l || ''); b.onclick = () => { if (m === 'walk') enter(-14, -1.6, 0, 90); else { const from = mode; show(m, l); if (m === 'floor' && from !== 'floor') { camera.position.copy(V(75, -110, 130)); orbit.target.copy(V(85, 45, 0)) } else if (from === 'walk') view('front') } }; $('modes').append(b) }
  const draw = () => {
    const q = $('q').value.toLowerCase(), by = {}; $('rooms').textContent = ''
    for (const r of rooms) if (r.kind !== 'ramp' && (!q || (r.name + ' ' + titles[r.b]).toLowerCase().includes(q))) (by[r.b] ||= []).push(r)
    for (const b in by) { const h = document.createElement('h2'); h.textContent = titles[b]; $('rooms').append(h); for (const r of by[b]) { const e = document.createElement('button'); e.textContent = r.name + (by[b].some((k) => k.level !== r.level) ? `, floor ${r.level}` : ''); if (r.est) { const i = document.createElement('i'); i.textContent = 'estimate'; i.title = 'No public picture shows this room; its layout is an estimate.'; e.append(i) } e.onclick = () => enter(r.at[0], r.at[1], r.z, 0, r); $('rooms').append(e) } }
  }
  $('q').oninput = draw; draw(); $('hour').oninput = () => { hour = +$('hour').value; light() }; $('est').onchange = tint; $('life').onchange = () => { if (life) { life.on = $('life').checked; dirty = 3 } }
}
let tints
function tint() {
  if (!tints) { tints = new THREE.Group(); for (const r of rooms) if (r.est) { const [a, b, c, d] = r.box, g = new THREE.Mesh(new THREE.PlaneGeometry(c - a, d - b), new THREE.MeshBasicMaterial({ color: 0xd9a62b, transparent: true, opacity: .45, depthWrite: false })); g.rotation.x = -Math.PI / 2; g.position.copy(V((a + c) / 2, (b + d) / 2, r.z + .03)); g.userData.l = +r.level; tints.add(g) } scene.add(tints) }
  tints.visible = $('est').checked
}
// --- Walking: the floor height comes from the room under the feet, and stairs from their plan
const within = (p, x, y) => { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c || near(p, x, y) }
const near = (p, x, y) => p.some((a, i) => { const b = p[(i + 1) % p.length], dx = b[0] - a[0], dy = b[1] - a[1], t = THREE.MathUtils.clamp(((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy || 1), 0, 1); return Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy) < .35 })
const inside = (r, x, y, m = 0.05) => x > r.box[0] - m && y > r.box[1] - m && x < r.box[2] + m && y < r.box[3] + m
function floorAt(x, y, z) {
  let best = 0, gap = Math.abs(z), room = null
  for (const r of rooms) if (inside(r, x, y, .35)) {
    if (r.poly && !within(r.poly, x, y)) continue
    let h = r.z; if (r.ramp) h = THREE.MathUtils.clamp(THREE.MathUtils.mapLinear(x, r.ramp[0], r.ramp[2], r.ramp[1], r.ramp[3]), Math.min(r.ramp[1], r.ramp[3]), Math.max(r.ramp[1], r.ramp[3])); if (r.stair) h = stairAt(r, x, y, z)
    const d = Math.abs(h - z) - (r.stair ? .3 : 0); if (d < gap - 1e-4 && d < 1.2) { gap = d; best = h; room = r }
  }
  return [best, room]
}
function stairAt(r, x, y, z) {
  const s = r.stair, [a, b, c, d] = r.box, E = { E: [x - a, y - (b + d) / 2], W: [c - x, (b + d) / 2 - y], N: [y - b, (a + c) / 2 - x], S: [d - y, x - (a + c) / 2] }[s.dir], [u, v] = E, t = THREE.MathUtils.clamp((u - s.near) / (s.land - s.near), 0, 1), half = (s.up - r.z) / 2
  if (u < s.near) return Math.abs(z - s.up) < Math.abs(z - r.z) ? s.up : r.z
  return u >= s.land ? r.z + half : v > 0 ? r.z + half * t : s.up - half * t
}
function enter(x, y, z, head, r) {
  show('walk'); walk = { x, y, z: z || 0, yaw: head * Math.PI / 180, pitch: 0, in: !!r }
  if (r?.view) { [walk.x, walk.y] = r.view; walk.yaw = r.view[2] * Math.PI / 180 } else if (r) { const [a, b, c, d] = r.box, wide = c - a > d - b; walk.yaw = wide ? Math.PI / 2 : 0; if (wide) walk.x = Math.max(a + .7, x - (c - a) * .4); else walk.y = Math.max(b + .7, y - (d - b) * .4); if (r.kind === 'stair') { walk.x = x; walk.y = y } }
  exposure(); place()
}
function place() { camera.position.copy(V(walk.x, walk.y, walk.z + 1.65)); const c = Math.cos(walk.pitch); camera.lookAt(camera.position.clone().add(V(Math.sin(walk.yaw) * c, Math.cos(walk.yaw) * c, Math.sin(walk.pitch)))); dirty = Math.max(dirty, 1) }
const keys = new Set(); addEventListener('keydown', (e) => { if (e.target.tagName !== 'INPUT') keys.add(e.code) }); addEventListener('keyup', (e) => keys.delete(e.code)); addEventListener('blur', () => keys.clear())
let drag = null; const el = renderer.domElement
el.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; document.activeElement?.blur() }); addEventListener('pointerup', () => drag = null)
addEventListener('pointermove', (e) => { if (drag && walk) { walk.yaw -= (e.clientX - drag[0]) * .0034; walk.pitch = THREE.MathUtils.clamp(walk.pitch + (e.clientY - drag[1]) * .0034, -1.4, 1.4); drag = [e.clientX, e.clientY]; place() } })
el.addEventListener('dblclick', (e) => { if (mode === 'walk') return; const r = new THREE.Raycaster(); r.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), camera); const z = mode === 'floor' ? { 1: .05, 2: 4.3, 3: 7.8 }[level] : 0, p = r.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -z), new THREE.Vector3()); if (p) { const [h, room] = floorAt(p.x, -p.z, z); enter(p.x, -p.z, h, 0); walk.in = !!room; exposure() } })
let last = performance.now()
function loop(now = performance.now()) {
  requestAnimationFrame(loop); const dt = Math.min(.05, (now - last) / 1000); last = now
  if (walk && keys.size) {
    const k = (a, b) => (keys.has(a) || keys.has(b) ? 1 : 0), f = k('KeyW', 'ArrowUp') - k('KeyS', 'ArrowDown'), s = k('KeyD') - k('KeyA'), t = k('ArrowRight') - k('ArrowLeft'), v = (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 9 : 2.6) * dt
    walk.yaw += t * dt * 1.9; walk.x += (Math.sin(walk.yaw) * f + Math.cos(walk.yaw) * s) * v; walk.y += (Math.cos(walk.yaw) * f - Math.sin(walk.yaw) * s) * v
    const [h, r] = floorAt(walk.x, walk.y, walk.z); walk.z += (h - walk.z) * Math.min(1, dt * 12); if (walk.in !== !!r) { walk.in = !!r; exposure() } if (r) $('tip').textContent = `${r.name}, ${titles[r.b]}`; place()
  }
  if (!walk) { orbit.update() }
  clock += dt; camera.updateMatrixWorld()
  if (life?.update(clock, { mode, level, hour, in: isInside() })) renderer.shadowMap.needsUpdate = true
  shadow(); renderer.render(scene, camera)
}
const seen = new THREE.Vector3(1e9)
function shadow() {
  const at = walk ? camera.position : orbit.target, dist = walk ? 45 : THREE.MathUtils.clamp(camera.position.distanceTo(orbit.target) * .9, 60, 330)
  if (seen.distanceTo(at) > dist * .12 || Math.abs(sun.userData.r - dist) > dist * .15 || dirty > 1) {
    seen.copy(at); sun.userData.r = dist; const c = sun.shadow.camera; c.left = c.bottom = -dist; c.right = c.top = dist; c.near = 1; c.far = 900; c.updateProjectionMatrix()
    sun.target.position.copy(at); sun.position.copy(at).addScaledVector(sun.userData.d, 450); sun.updateMatrixWorld(); sun.target.updateMatrixWorld(); renderer.shadowMap.needsUpdate = true; if (dirty > 1) dirty--
  }
}
function test(o) { // eye=x,y,z&at=x,y,z&fov=&hour=&level=
  const n = (s) => (Array.isArray(s) ? s : s.split(',').map(Number)); if (o.hour) { hour = +o.hour }
  if (+o.level) show('floor', +o.level); else show('outside'); light(); const e = n(o.eye), a = n(o.at); camera.up.set(0, 1, 0); orbit.maxPolarAngle = 3.1; camera.near = .1; camera.fov = +(o.fov || 50); camera.position.copy(V(...e)); orbit.target.copy(V(...a)); orbit.enableDamping = false; orbit.update(); camera.updateProjectionMatrix()
  if (o.in) { mode = 'walk'; walk = { in: true }; exposure(); renderer.toneMappingExposure = 1.05; walk = null; mode = 'outside' } dirty = 3
}
window.twin = { get life() { return life }, set clock(v) { clock = v }, floorAt, test, show, enter, scene, camera, renderer, layers, get walk() { return walk }, get rooms() { return rooms } }
function size() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix() } addEventListener('resize', size); size()
