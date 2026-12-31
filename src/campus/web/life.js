// People, cars, grass blades and flags. Drawn over the measured campus and switched off with one checkbox.
import * as THREE from 'three'
const V = (x, y, z) => new THREE.Vector3(x, z, -y)
const TYPES = { f4: Float32Array, f2: Uint16Array, i1: Int8Array, u1: Uint8Array, u2: Uint16Array, u4: Uint32Array }
// campus z-up metres -> three y-up, written once for all the shaders here
const YUP = 'vec3 yup(vec3 p){return vec3(p.x,p.z,-p.y);}\n'

export async function makeLife({ scene, camera, renderer, sun, sky, U, clip, base = './life/' }) {
  const [J, buf] = await Promise.all([fetch(base + 'life.json').then((r) => r.json()), fetch(base + 'life.bin').then((r) => r.arrayBuffer())])
  const arr = ([o, t, n]) => new TYPES[t](buf, o, n), root = new THREE.Group(); root.name = 'life'; scene.add(root)
  const loader = new THREE.TextureLoader(), tex = (f, srgb) => { const t = loader.load(base + f); t.flipY = true; t.anisotropy = 4; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t }
  const cap = (n, k) => { const a = new THREE.InstancedBufferAttribute(new Float32Array(n * k), k); a.setUsage(THREE.DynamicDrawUsage); return a }

  // ------------------------------------------------------------------ people
  const SKIN = `
attribute vec4 aPos;attribute vec4 aAnim;attribute vec4 aTint;attribute vec4 aDay;attribute vec4 aLamp;
#ifdef PERSON
attribute vec4 aJ;attribute vec4 aW;
#endif
uniform sampler2D tBones;uniform float uBones;
mat4 bone(float f,float j){int x=int(j)*3,y=int(f);return transpose(mat4(texelFetch(tBones,ivec2(x,y),0),texelFetch(tBones,ivec2(x+1,y),0),texelFetch(tBones,ivec2(x+2,y),0),vec4(0,0,0,1)));}
mat4 pose(float f){
#ifdef PERSON
 return bone(f,aJ.x)*aW.x+bone(f,aJ.y)*aW.y+bone(f,aJ.z)*aW.z+bone(f,aJ.w)*aW.w;
#else
 return bone(f,RIGID);
#endif
}
mat4 person(){float t=aAnim.z,n=aAnim.y,a=floor(t),b=mod(a+1.,n);return pose(aAnim.x+a)*(1.-fract(t))+pose(aAnim.x+b)*fract(t);}
vec3 place(vec3 p){float c=cos(aPos.w),s=sin(aPos.w);p*=aAnim.w;return vec3(c*p.x-s*p.y+aPos.x,s*p.x+c*p.y+aPos.y,p.z+aPos.z);}
vec3 turn(vec3 p){float c=cos(aPos.w),s=sin(aPos.w);return vec3(c*p.x-s*p.y,s*p.x+c*p.y,p.z);}
`
  const LIT = { v: 'varying vec3 vDay;varying vec3 vLamp;varying vec3 vUpN;\n', f: 'varying vec3 vDay;varying vec3 vLamp;varying vec3 vUpN;uniform float uDay;uniform float uLamp;\n', use: '#include <lights_fragment_maps>\nirradiance=(vDay*uDay+vLamp*uLamp)*PI*(.84+.16*normalize(vUpN).y);' }
  function skinned(m, uni, defs, extra) {
    m.defines = { ...(m.defines || {}), ...defs }
    m.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, U, uni)
      s.vertexShader = YUP + SKIN + LIT.v + 'varying vec4 vTint;varying float vPart;\n#ifndef PERSON\nattribute float aPart;\n#endif\n' + s.vertexShader
        .replace('#include <beginnormal_vertex>', 'mat4 B=person();vec3 objectNormal=yup(turn(mat3(B)*normal));vUpN=objectNormal;')
        .replace('#include <begin_vertex>', 'vec3 transformed=yup(place((B*vec4(position,1.)).xyz));vTint=aTint;vDay=aDay.rgb;vLamp=aLamp.rgb;\n#ifndef PERSON\nvPart=aPart;\n#endif')
      s.fragmentShader = LIT.f + 'varying vec4 vTint;varying float vPart;\n' + s.fragmentShader.replace('#include <lights_fragment_maps>', LIT.use); extra?.(s)
    }
    m.customProgramCacheKey = () => JSON.stringify(defs) + !!extra
    const d = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide }); d.defines = { ...d.defines, ...defs }
    d.onBeforeCompile = (s) => { Object.assign(s.uniforms, uni); s.vertexShader = YUP + SKIN + s.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed=yup(place((person()*vec4(position,1.)).xyz));') }
    d.customProgramCacheKey = () => 'd' + JSON.stringify(defs)
    return d
  }
  const CAP = [48, 170, 900], people = new THREE.Group(); root.add(people); const AV = []
  for (const a of J.avatars) {
    const [F, B] = a.shape, w = B * 3, half = arr(a.F), data = new Uint16Array(F * B * 12) // three rows of four per bone
    data.set(half); const bones = new THREE.DataTexture(data, w, F, THREE.RGBAFormat, THREE.HalfFloatType); bones.needsUpdate = true
    const uni = { tBones: { value: bones }, uBones: { value: B }, uMask: { value: tex(a.name + '-n.webp') }, uShirt: { value: a.shirt } }
    const shared = { aPos: cap(1200, 4), aAnim: cap(1200, 4), aTint: cap(1200, 4), aDay: cap(1200, 4), aLamp: cap(1200, 4) }
    const mat = new THREE.MeshStandardMaterial({ map: tex(a.name + '.webp', true), roughness: .82, alphaTest: .45, side: THREE.DoubleSide, clippingPlanes: [clip] })
    const deep = skinned(mat, uni, { PERSON: 1 }, (s) => {
      s.fragmentShader = 'uniform sampler2D uMask;uniform float uShirt;\n' + s.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
vec3 nm=texture2D(uMask,vMapUv).rgb;if(vTint.a>.5){float L=dot(diffuseColor.rgb,vec3(.333));float k=clamp(sqrt(L)/max(uShirt,.08),.25,1.7);diffuseColor.rgb=mix(diffuseColor.rgb,vTint.rgb*k*k,smoothstep(.3,.7,nm.b));}`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
#ifndef FAR
{vec2 d=nm.xy*2.-1.;vec3 q0=dFdx(-vViewPosition),q1=dFdy(-vViewPosition);vec2 s0=dFdx(vMapUv),s1=dFdy(vMapUv);vec3 a1=cross(q1,normal),a0=cross(normal,q0);vec3 T=a1*s0.x+a0*s1.x,BB=a1*s0.y+a0*s1.y;float dt=max(dot(T,T),dot(BB,BB));if(dt>0.)normal=normalize((T*d.x+BB*d.y)*inversesqrt(dt)*.9+normal);}
#endif`)
    })
    const lod = a.lod.map((l, i) => {
      const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(arr(l.v), 3)); g.setAttribute('normal', new THREE.BufferAttribute(arr(l.n), 4, true)); g.setAttribute('uv', new THREE.BufferAttribute(arr(l.uv), 2, true)); g.setAttribute('aJ', new THREE.BufferAttribute(arr(l.j), 4)); g.setAttribute('aW', new THREE.BufferAttribute(arr(l.w), 4, true)); g.setIndex(new THREE.BufferAttribute(arr(l.t), 1))
      const at = {}; for (const k in shared) { at[k] = cap(CAP[i], 4); g.setAttribute(k, at[k]) } g.instanceCount = 0
      const m = new THREE.Mesh(g, mat); m.frustumCulled = false; m.castShadow = i < 2; m.receiveShadow = true; m.customDepthMaterial = deep; people.add(m); return { g, at, n: 0, cap: CAP[i] }
    })
    // backpack on the upper spine
    const p = a.pack, pg = new THREE.InstancedBufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(arr(p.v), 3)); pg.setAttribute('normal', new THREE.BufferAttribute(arr(p.n), 4, true)); pg.setAttribute('aPart', new THREE.BufferAttribute(arr(p.c), 1)); pg.setIndex(new THREE.BufferAttribute(arr(p.t), 1))
    const pat = {}; for (const k in shared) { pat[k] = cap(300, 4); pg.setAttribute(k, pat[k]) } pg.instanceCount = 0
    const pm = new THREE.MeshStandardMaterial({ roughness: .9, side: THREE.DoubleSide, clippingPlanes: [clip] }), pd = skinned(pm, { tBones: uni.tBones, uBones: uni.uBones }, { RIGID: a.spine.toFixed(1) }, packLook)
    const pmesh = new THREE.Mesh(pg, pm); pmesh.frustumCulled = false; pmesh.castShadow = pmesh.receiveShadow = true; pmesh.customDepthMaterial = pd; people.add(pmesh)
    // a phone for those who are texting: posed in the clip, then carried back to the hand's rest frame
    const tc = a.clips.text, fm = (tc.at + (tc.n >> 1)) * w * 4 + a.hand * 12, h = (i) => THREE.DataUtils.fromHalfFloat(data[fm + i]), HM = new THREE.Matrix4().set(h(0), h(1), h(2), h(3), h(4), h(5), h(6), h(7), h(8), h(9), h(10), h(11), 0, 0, 0, 1)
    const at0 = new THREE.Vector3(...a.palm).applyMatrix4(HM), nz = new THREE.Vector3(0, -.09, a.height - .13).sub(at0).normalize(), uy = new THREE.Vector3(0, -.35, 1).addScaledVector(nz, -new THREE.Vector3(0, -.35, 1).dot(nz)).normalize(), ux = new THREE.Vector3().crossVectors(uy, nz)
    const bg = new THREE.BoxGeometry(.072, .15, .009).applyMatrix4(new THREE.Matrix4().makeBasis(ux, uy, nz).setPosition(at0.clone().addScaledVector(uy, .045).addScaledVector(nz, .012))).applyMatrix4(HM.clone().invert())
    const hg = new THREE.InstancedBufferGeometry(); hg.setAttribute('position', bg.attributes.position); hg.setAttribute('normal', bg.attributes.normal); hg.setAttribute('aPart', new THREE.BufferAttribute(new Float32Array(24), 1)); hg.setIndex(bg.index); const hat = {}; for (const k in shared) { hat[k] = cap(60, 4); hg.setAttribute(k, hat[k]) } hg.instanceCount = 0
    const hm = new THREE.MeshStandardMaterial({ roughness: .25, clippingPlanes: [clip] }); skinned(hm, { tBones: uni.tBones, uBones: uni.uBones }, { RIGID: a.hand.toFixed(1) }, packLook); const hmesh = new THREE.Mesh(hg, hm); hmesh.frustumCulled = false; people.add(hmesh)
    AV.push({ ...a, lod, phone: { g: hg, at: hat, n: 0, cap: 60 }, pack: { g: pg, at: pat, n: 0, cap: 300 }, palm: V(...a.palm) })
  }
  function packLook(s) { s.fragmentShader = s.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\nfloat q=floor(vPart+.5);diffuseColor.rgb=vTint.rgb*(q==1.?.82:1.);if(q==2.)diffuseColor.rgb=vec3(.03);if(q==3.)diffuseColor.rgb=mix(vec3(.02),vTint.rgb,.25);') }

  const loops = J.loops.map((l) => { const n = l.p.length, s = [0]; for (let i = 1; i <= n; i++) { const a = l.p[i - 1], b = l.p[i % n]; s.push(s[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1])) } return { ...l, s, len: s[n], n } })
  const col = new THREE.Color(), rgb = (h) => { col.setHex(h); return [col.r, col.g, col.b] }
  const folk = J.people.map((p, i) => { const L = p.i || [1, 1, 1, 0, 0, 0]; return { ...p, texting: p.c === 'text', c: AV[p.a].clips[p.c], tint: p.h !== undefined ? [...rgb(p.h), 1] : [0, 0, 0, 0], bag: p.p !== undefined ? [...rgb(p.p), 1] : null, day: L.slice(0, 3), lamp: L.slice(3), x: p.x || 0, y: p.y || 0, z: p.z || 0, r: p.r || 0, off: ((i * 7919) % 997) / 997, away: ((i * 104729) % 1009) / 1009 } })
  function walkAt(p, t) {
    const l = loops[p.o], d = ((p.u * l.len + t * l.v) % l.len + l.len) % l.len; let i = Math.min(l.n - 1, Math.floor(d / l.len * l.n)); while (i > 0 && l.s[i] > d) i--; while (i < l.n - 1 && l.s[i + 1] <= d) i++
    const a = l.p[i], b = l.p[(i + 1) % l.n], c = l.p[(i + 3) % l.n], k = (d - l.s[i]) / Math.max(l.s[i + 1] - l.s[i], 1e-6), A = l.l[i], B = l.l[(i + 1) % l.n], dx = c[0] - a[0], dy = c[1] - a[1], m = Math.hypot(dx, dy) || 1, e = p.e || 0
    p.x = a[0] + (b[0] - a[0]) * k + dy / m * e; p.y = a[1] + (b[1] - a[1]) * k - dx / m * e; p.z = a[2] + (b[2] - a[2]) * k; p.r = Math.atan2(dy, dx) + Math.PI / 2
    for (let j = 0; j < 3; j++) { p.day[j] = A[j] + (B[j] - A[j]) * k; p.lamp[j] = A[j + 3] + (B[j + 3] - A[j + 3]) * k }
    p.frame = (d / (p.c.speed * p.s) * p.c.fps + p.off * p.c.n) % p.c.n
  }
  const DARK = [.02, .02, .025, 1], fr = new THREE.Frustum(), pv = new THREE.Matrix4(), ball = new THREE.Sphere(new THREE.Vector3(), 1.1)
  function put(b, p, tint) {
    if (b.n >= b.cap) return false; const i = b.n++, k = i * 4, a = b.at
    const P = a.aPos.array, N = a.aAnim.array, T = a.aTint.array, D = a.aDay.array, L = a.aLamp.array
    P[k] = p.x; P[k + 1] = p.y; P[k + 2] = p.z; P[k + 3] = p.r; N[k] = p.c.at; N[k + 1] = p.c.n; N[k + 2] = p.frame; N[k + 3] = p.s
    for (let j = 0; j < 4; j++) T[k + j] = tint[j]; for (let j = 0; j < 3; j++) { D[k + j] = p.day[j]; L[k + j] = p.lamp[j] } return true
  }
  const flush = (b) => { b.g.instanceCount = b.n; if (b.n) for (const k in b.at) { b.at[k].clearUpdateRanges(); b.at[k].addUpdateRange(0, b.n * 4); b.at[k].needsUpdate = true } }
  let shown = 0
  function crowd(t, st) {
    for (const a of AV) { for (const l of a.lod) l.n = 0; a.pack.n = a.phone.n = 0 }
    pv.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse); fr.setFromProjectionMatrix(pv); const f = innerHeight / 2 / Math.tan(camera.fov * Math.PI / 360), C = camera.position; shown = 0; let close = 1e9
    const here = st.hour > 7 && st.hour < 14.6 ? 1 : st.hour > 6.4 && st.hour < 17.5 ? .3 : .02 // the school day
    for (const p of folk) {
      if (p.away > here) continue
      if (st.mode === 'floor') { if (p.l > st.level) continue } else if (st.mode === 'outside' && p.l && (p.x - C.x) ** 2 + (p.y + C.z) ** 2 > 3600) continue
      if (p.o !== undefined) walkAt(p, t); else p.frame = (t * p.c.fps * (.9 + p.off * .2) + p.off * p.c.n) % p.c.n
      const dx = p.x - C.x, dy = p.z + 1 - C.y, dz = -p.y - C.z, d = Math.sqrt(dx * dx + dy * dy + dz * dz), px = 1.7 / d * f; if (px < 6) continue
      if (Math.hypot(dx, dz) < .55 && Math.abs(dy) < 1.4) continue
      ball.center.set(p.x, p.z + 1, -p.y); const seen = fr.intersectsSphere(ball); if (!seen && d > 14) continue
      const A = AV[p.a]; let k = px > 330 ? 0 : px > 80 ? 1 : 2; if (!seen) k = Math.max(k, 1); while (k < 3 && !put(A.lod[k], p, p.tint)) k++
      if (k < 3) { shown++; close = Math.min(close, d); if (p.bag && px > 14) put(A.pack, p, p.bag); if (p.texting && px > 40) put(A.phone, p, DARK) }
    }
    for (const a of AV) { a.lod.forEach(flush); flush(a.pack); flush(a.phone) }
    return close
  }
  // bags standing beside the desks: the same mesh without a skeleton
  const bags = (() => {
    const p = J.avatars[0].pack, v = arr(p.v).slice(); let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < v.length; i++) { lo[i % 3] = Math.min(lo[i % 3], v[i]); hi[i % 3] = Math.max(hi[i % 3], v[i]) }
    const c = arr(p.c), T = arr(p.t), keep = []; for (let i = 0; i < T.length; i += 3) if (c[T[i]] !== 3) keep.push(T[i], T[i + 1], T[i + 2])
    let zl = 1e9; for (const i of keep) zl = Math.min(zl, v[i * 3 + 2]); const cy = J.avatars[0].back - .05; for (let i = 0; i < v.length; i += 3) { v[i + 1] -= cy; v[i + 2] -= zl }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(v, 3)); g.setAttribute('normal', new THREE.BufferAttribute(arr(p.n), 4, true)); g.setAttribute('aPart', new THREE.BufferAttribute(c, 1)); g.setIndex(keep); g.rotateX(-Math.PI / 2)
    const n = J.packs.length, D = new Float32Array(n * 3), L = new Float32Array(n * 3), m = new THREE.MeshStandardMaterial({ roughness: .9, clippingPlanes: [clip] })
    m.onBeforeCompile = (s) => { Object.assign(s.uniforms, U); s.vertexShader = 'attribute vec3 aD;attribute vec3 aL;attribute float aPart;varying vec4 vTint;varying float vPart;\n' + LIT.v + s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvDay=aD;vLamp=aL;vPart=aPart;vTint=vec4(instanceColor,1.);vUpN=objectNormal;'); s.fragmentShader = LIT.f + 'varying vec4 vTint;varying float vPart;\n' + s.fragmentShader.replace('#include <lights_fragment_maps>', LIT.use); packLook(s) }
    const o = new THREE.InstancedMesh(g, m, n), M = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0)
    J.packs.forEach((b, i) => { M.compose(V(b[0], b[1], b[2]), q.setFromAxisAngle(up, b[3]), new THREE.Vector3(1, 1, 1)); o.setMatrixAt(i, M); o.setColorAt(i, col.setHex(b[4])); D.set(b.slice(5, 8), i * 3); L.set(b.slice(8, 11), i * 3) })
    g.setAttribute('aD', new THREE.InstancedBufferAttribute(D, 3)); g.setAttribute('aL', new THREE.InstancedBufferAttribute(L, 3)); o.receiveShadow = true; o.computeBoundingSphere(); root.add(o)
    const up2 = J.packs.map((b) => b[11]); let was = ''; o.userData.floor = (st) => { const k = st.mode === 'floor' ? st.level : 9, key = k + ''; if (key === was) return; was = key; J.packs.forEach((b, i) => { const s = up2[i] <= k ? 1 : 0; M.compose(V(b[0], b[1], b[2]), q.setFromAxisAngle(up, b[3]), new THREE.Vector3(s, s, s)); o.setMatrixAt(i, M) }); o.instanceMatrix.needsUpdate = true }
    return o
  })()

  // ------------------------------------------------------------------ cars
  const cars = new THREE.Group(); root.add(cars); const pm = new THREE.PMREMGenerator(renderer); let env = null, envHour = -1
  const envScene = new THREE.Scene(), dome = new THREE.Mesh(sky.geometry, sky.material), earth = new THREE.Mesh(new THREE.CircleGeometry(900, 32), new THREE.MeshBasicMaterial({ color: 0x77766e })); earth.rotation.x = -Math.PI / 2; earth.position.y = -2; envScene.add(dome, earth)
  const glass = new THREE.MeshStandardMaterial({ color: 0x0c1114, roughness: .06, metalness: .35, transparent: true, opacity: .78, clippingPlanes: [clip] }), carMats = [glass]
  const CARS = J.cars.map((c) => {
    const m = new THREE.MeshPhysicalMaterial({ map: tex(`car${c.name}.webp`, true), clearcoat: 1, clearcoatRoughness: .04, vertexColors: false, side: THREE.DoubleSide, clippingPlanes: [clip] }); carMats.push(m)
    m.onBeforeCompile = (s) => {
      s.vertexShader = 'attribute vec4 aC;attribute vec4 aK;varying vec3 vC;varying vec3 vK;varying vec3 vPaint;\n' + s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvC=aC.rgb;vK=aK.rgb;vPaint=instanceColor;')
      s.fragmentShader = 'varying vec3 vC;varying vec3 vK;varying vec3 vPaint;\n' + s.fragmentShader.replace('#include <map_fragment>', 'vec3 cc=pow(vC,vec3(2.2));if(vMapUv.x>=0.)cc*=texture2D(map,vMapUv).rgb;if(vK.x>.5)cc=vPaint*(vMapUv.x>=0.?clamp(dot(cc,vec3(.4))*2.,.15,1.):1.);diffuseColor.rgb=cc;').replace('#include <color_fragment>', '')
        .replace('#include <roughnessmap_fragment>', 'float roughnessFactor=vK.y;').replace('#include <metalnessmap_fragment>', 'float metalnessFactor=vK.z;').replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nmaterial.clearcoat*=vK.x;')
    }
    m.customProgramCacheKey = () => 'car'
    const n = J.park.filter((p) => J.cars[p[0]] === c).length
    const lod = c.lod.map((l, i) => {
      const at = { position: new THREE.BufferAttribute(arr(l.v).slice(), 3), normal: new THREE.BufferAttribute(new Float32Array(arr(l.n)).map((x) => x / 127), 4), uv: new THREE.BufferAttribute(arr(l.uv), 2), aC: new THREE.BufferAttribute(arr(l.c), 4, true), aK: new THREE.BufferAttribute(arr(l.k), 4, true) }
      const nn = at.normal, N3 = new Float32Array(nn.count * 3); for (let q = 0; q < nn.count; q++) { N3[q * 3] = nn.array[q * 4]; N3[q * 3 + 1] = nn.array[q * 4 + 2]; N3[q * 3 + 2] = -nn.array[q * 4 + 1] } at.normal = new THREE.BufferAttribute(N3, 3)
      const p = at.position.array; for (let q = 0; q < p.length; q += 3) { const y = p[q + 1]; p[q + 1] = p[q + 2]; p[q + 2] = -y }
      return [l.t, l.g].map((ix, gl) => { const g = new THREE.BufferGeometry(); for (const k in at) if (!gl || k === 'position' || k === 'normal') g.setAttribute(k, at[k]); g.setIndex(new THREE.BufferAttribute(arr(ix), 1)); const o = new THREE.InstancedMesh(g, gl ? glass : m, Math.max(1, n)); if (!gl) o.setColorAt(0, col.setHex(0xffffff)); o.count = 0; o.frustumCulled = false; o.castShadow = !gl && i > 0 | 0 ? true : !gl; o.receiveShadow = !gl; if (gl) o.renderOrder = 3; cars.add(o); return o })
    }); return { lod }
  })
  // soft contact shadow under every car
  const under = (() => { const c = document.createElement('canvas'); c.width = 64; c.height = 128; const x = c.getContext('2d'); x.filter = 'blur(7px)'; x.fillStyle = 'rgba(0,0,0,.72)'; x.fillRect(11, 12, 42, 104); const t = new THREE.CanvasTexture(c), g = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), o = new THREE.InstancedMesh(g, new THREE.MeshBasicMaterial({ map: t, color: 0, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -6 }), J.park.length); o.renderOrder = 1; cars.add(o); return o })()
  const parked = J.park.map((p, i) => { const s = J.cars[p[0]].size, M = new THREE.Matrix4().compose(V(p[1], p[2], p[3]), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), p[4]), new THREE.Vector3(1, 1, 1)); under.setMatrixAt(i, M.clone().multiply(new THREE.Matrix4().makeScale(s[0] * 1.22, 1, s[1] * 1.12)).setPosition(p[1], p[3] + .012, -p[2])); return { k: p[0], M, c: new THREE.Color(p[5]), pos: V(p[1], p[2], p[3] + .7), away: p[6] } }); under.computeBoundingSphere()
  const lastCam = new THREE.Vector3(1e9); let lastHere = -1, lastFov = 0
  function park(st) {
    const here = st.hour > 6.9 && st.hour < 15 ? 1 : st.hour > 6.4 && st.hour < 18 ? .35 : .06; if (lastCam.distanceTo(camera.position) < 2.5 && here === lastHere && lastFov === camera.fov) return false
    lastCam.copy(camera.position); lastHere = here; lastFov = camera.fov; const f = innerHeight / 2 / Math.tan(camera.fov * Math.PI / 360), Z = new THREE.Matrix4().makeScale(0, 0, 0)
    for (const c of CARS) for (const l of c.lod) l[0].count = l[1].count = 0
    parked.forEach((p, i) => { const on = p.away <= here || J.cars[p.k].name === '268' && here === 1; if (!on) { p.gone = true; return } const px = 1.5 / p.pos.distanceTo(camera.position) * f, L = CARS[p.k].lod[px > 150 ? 0 : px > 32 ? 1 : 2], n = L[0].count; L[0].setMatrixAt(n, p.M); L[0].setColorAt(n, p.c); L[1].setMatrixAt(n, p.M); L[0].count++; L[1].count++; p.gone = false })
    for (const c of CARS) for (const l of c.lod) { l[0].instanceMatrix.needsUpdate = l[1].instanceMatrix.needsUpdate = true; if (l[0].instanceColor) l[0].instanceColor.needsUpdate = true }
    const M = new THREE.Matrix4(); parked.forEach((p, i) => { const s = J.cars[p.k].size, q = J.park[i]; under.setMatrixAt(i, p.gone ? Z : M.copy(p.M).multiply(new THREE.Matrix4().makeScale(s[0] * 1.22, 1, s[1] * 1.12)).setPosition(q[1], q[3] + .012, -q[2])) }); under.instanceMatrix.needsUpdate = true
    return true
  }

  // ------------------------------------------------------------------ grass blades round the walker
  const H = J.height, ht = new THREE.DataTexture(arr(H.d), H.w, H.h, THREE.RedFormat, THREE.FloatType); ht.needsUpdate = true; const lawn = tex('lawn.png'); lawn.flipY = true; lawn.generateMipmaps = false; lawn.minFilter = THREE.LinearFilter
  const wind = { uT: { value: 0 }, uC: { value: new THREE.Vector2() }, tLawn: { value: lawn }, tH: { value: ht } }, RAD = 15, NB = 105000
  const blades = (() => {
    const g = new THREE.InstancedBufferGeometry(), P = [], I = [], seg = 3
    for (let b = 0; b < 3; b++) { const a = b * 2.1 + .3, o = P.length / 4; for (let i = 0; i < seg; i++) for (const s of [-1, 1]) P.push(s, i / seg, a, b); P.push(0, 1, a, b); for (let i = 0; i < seg - 1; i++) { const k = o + i * 2; I.push(k, k + 1, k + 2, k + 1, k + 3, k + 2) } I.push(o + seg * 2 - 2, o + seg * 2 - 1, o + seg * 2) }
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P.length / 4 * 3), 3)); g.setAttribute('aB', new THREE.BufferAttribute(new Float32Array(P), 4)); g.setIndex(I); const R = new Float32Array(NB * 4); for (let i = 0; i < R.length; i++) R[i] = Math.random(); g.setAttribute('aR', new THREE.InstancedBufferAttribute(R, 4)); g.instanceCount = NB
    const m = new THREE.MeshStandardMaterial({ roughness: .95, side: THREE.DoubleSide })
    m.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, U, wind)
      s.vertexShader = `attribute vec4 aB;attribute vec4 aR;uniform float uT;uniform vec2 uC;uniform sampler2D tLawn;uniform sampler2D tH;varying vec3 vTip;\n` + s.vertexShader
        .replace('#include <beginnormal_vertex>', 'vec3 objectNormal=vec3(0.,1.,0.);')
        .replace('#include <begin_vertex>', `const float W=${(RAD * 2).toFixed(1)};vec2 q=aR.xy*W;vec2 w=uC+mod(q-uC,W)-W*.5;w=uC+mod(q-uC+W*.5,W)-W*.5;
vec2 lu=vec2((w.x-(${J.lawn.x0}.))/${(J.lawn.w * J.lawn.s).toFixed(2)},1.-((${J.lawn.y1}.)-w.y)/${(J.lawn.h * J.lawn.s).toFixed(2)});float mk=texture2D(tLawn,lu).r;
float zz=texture2D(tH,(vec2(w.x-(${H.x0}.),w.y-(${H.y0}.))/${H.s}.+.5)/vec2(${H.w}.,${H.h}.)).r;
float ds=length(w-uC),keep=step(.42,mk)*step(.3,min(min(texture2D(tLawn,lu+vec2(.0003,0.)).r,texture2D(tLawn,lu-vec2(.0003,0.)).r),min(texture2D(tLawn,lu+vec2(0.,.0003)).r,texture2D(tLawn,lu-vec2(0.,.0003)).r)))*smoothstep(${RAD}.,${RAD - 7}.,ds);float hh=(.034+.036*aR.z)*mix(.55,1.,step(.7,mk))*keep;
float an=aB.z+aR.w*6.28,b=aB.y;vec2 dir=vec2(cos(an),sin(an)),sd=vec2(-dir.y,dir.x);float lean=(.35+.5*fract(aR.z*7.+aB.w*.37))*b*b*hh;float gust=sin(uT*1.7+w.x*.35+w.y*.22)*.5+sin(uT*3.1+w.x*1.3)*.25;
vec2 xy=w+dir*(.012*aB.w+lean)+sd*aB.x*.0032*(1.-b*.75)*(1.+ds*.16)+vec2(1.,.3)*gust*hh*.22*b*b;vec3 transformed=vec3(xy.x,zz+hh*b,-xy.y);if(keep<.02)transformed=vec3(0.,-50.,0.);
float hue=fract(aR.x*13.7+aR.y*5.1);vTip=mix(mix(vec3(.075,.105,.022),vec3(.13,.165,.045),hue),vec3(.24,.21,.085),step(.86,hue))*(.55+.75*b);`)
      s.fragmentShader = 'varying vec3 vTip;\n' + s.fragmentShader.replace('#include <color_fragment>', 'diffuseColor.rgb=vTip*1.9;').replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\nnormal=normalize((viewMatrix*vec4(0.,1.,0.,0.)).xyz);').replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nmaterial.specularColor*=.1;')
    }
    const o = new THREE.Mesh(g, m); o.frustumCulled = false; o.receiveShadow = true; root.add(o); return o
  })()

  // ------------------------------------------------------------------ flags
  const flags = new THREE.Group(); scene.add(flags)
  function star(x, cx, cy, r) { x.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * .382 : r; x.lineTo(cx + q * Math.cos(a), cy + q * Math.sin(a)) } x.fill() }
  function us() { const c = document.createElement('canvas'), w = c.width = 1520, h = c.height = 800, x = c.getContext('2d'); for (let i = 0; i < 13; i++) { x.fillStyle = i % 2 ? '#f4f3ef' : '#a8182f'; x.fillRect(0, i * h / 13, w, h / 13 + 1) } const cw = .4 * w, ch = h * 7 / 13; x.fillStyle = '#1f2a56'; x.fillRect(0, 0, cw, ch); x.fillStyle = '#f4f3ef'; for (let r = 0; r < 9; r++) for (let k = 0; k < (r % 2 ? 5 : 6); k++) star(x, cw * (r % 2 ? k * 2 + 2 : k * 2 + 1) / 12, ch * (r + 1) / 10, h * .0308); return c }
  function florida() { // white field, red saltire, and a plain drawing of the seal
    const c = document.createElement('canvas'), w = c.width = 1200, h = c.height = 800, x = c.getContext('2d'); x.fillStyle = '#f5f4f0'; x.fillRect(0, 0, w, h); x.strokeStyle = '#b3172b'; x.lineWidth = h / 5; for (const s of [0, 1]) { x.beginPath(); x.moveTo(-60, s ? h + 40 : -40); x.lineTo(w + 60, s ? -40 : h + 40); x.stroke() }
    const X = w / 2, Y = h / 2, R = h * .235; const disc = (r, f) => { x.fillStyle = f; x.beginPath(); x.arc(X, Y, r, 0, 7); x.fill() }; disc(R, '#7a5a22'); disc(R * .97, '#e9d9a4'); disc(R * .8, '#7a5a22'); disc(R * .78, '#f3dfa0'); x.save(); x.beginPath(); x.arc(X, Y, R * .78, 0, 7); x.clip()
    x.fillStyle = '#f2b542'; for (let i = 0; i < 24; i++) { const a = i * Math.PI / 12; x.beginPath(); x.moveTo(X + R * .1, Y); x.lineTo(X + R * .1 + R * Math.cos(a - .05), Y + R * Math.sin(a - .05)); x.lineTo(X + R * .1 + R * Math.cos(a + .05), Y + R * Math.sin(a + .05)); x.fill() } x.fillStyle = '#4f86a8'; x.fillRect(X - R, Y + R * .1, 2 * R, R * .35); x.fillStyle = '#6d8b45'; x.beginPath(); x.ellipse(X - R * .1, Y + R * .72, R, R * .42, 0, 0, 7); x.fill(); x.strokeStyle = '#6b4d2a'; x.lineWidth = R * .05; x.beginPath(); x.moveTo(X - R * .42, Y + R * .45); x.lineTo(X - R * .36, Y - R * .25); x.stroke(); x.strokeStyle = '#3f6b34'; x.lineWidth = R * .045; for (let i = 0; i < 9; i++) { const a = i * Math.PI / 4.5; x.beginPath(); x.moveTo(X - R * .36, Y - R * .25); x.quadraticCurveTo(X - R * .36 + R * .16 * Math.cos(a), Y - R * .33 + R * .1 * Math.sin(a), X - R * .36 + R * .28 * Math.cos(a), Y - R * .2 + R * .24 * Math.sin(a)); x.stroke() } x.fillStyle = '#f7f5ec'; x.fillRect(X + R * .15, Y + R * .1, R * .36, R * .07); x.fillRect(X + R * .3, Y - R * .08, R * .08, R * .18); x.fillStyle = '#7d4a34'; x.fillRect(X - R * .12, Y + R * .2, R * .09, R * .32); x.restore(); return c }
  const [fx, fy, fz, fh] = J.flag
  for (const [draw, w, h, top, ph] of [[us, 2.44, 1.52, fh - .12, 0], [florida, 1.83, 1.22, fh - 1.86, 2.1]]) {
    const t = new THREE.CanvasTexture(draw()); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; const g = new THREE.PlaneGeometry(w, h, 48, 26).translate(w / 2, -h / 2, 0), m = new THREE.MeshStandardMaterial({ map: t, side: THREE.DoubleSide, roughness: .8 }), uf = { uT: wind.uT, uL: { value: w }, uP: { value: ph } }
    const WAVE = `uniform float uT;uniform float uL;uniform float uP;vec3 cloth(vec3 p){float u=p.x/uL,a=u*(.35+.65*u);float t=uT*5.2+uP;float g=.75+.25*sin(uT*.61+uP);float w=a*(.20*sin(p.x*4.1-t+p.y*1.1)+.085*sin(p.x*8.3-t*1.6+p.y*2.3)+.05*sin(p.y*5.-t*.7))*g;return vec3(p.x*(.955-.03*a)+a*.02*sin(t),p.y-a*uL*(.20-.10*g)+a*.05*sin(p.x*3.-t*.8),w);}\n`
    const V_ = (s) => { Object.assign(s.uniforms, uf); s.vertexShader = WAVE + s.vertexShader.replace('#include <beginnormal_vertex>', 'vec3 c0=cloth(position),c1=cloth(position+vec3(.02,0.,0.)),c2=cloth(position+vec3(0.,.02,0.));vec3 objectNormal=normalize(cross(c1-c0,c2-c0));').replace('#include <begin_vertex>', 'vec3 transformed=cloth(position);') }
    m.onBeforeCompile = (s) => { V_(s); s.fragmentShader = s.fragmentShader.replace('#include <opaque_fragment>', 'outgoingLight+=diffuseColor.rgb*.10;\n#include <opaque_fragment>') }; const d = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide }); d.onBeforeCompile = V_
    const o = new THREE.Mesh(g, m); o.customDepthMaterial = d; o.castShadow = o.receiveShadow = true; o.frustumCulled = false; o.position.copy(V(fx, fy, fz + top)); o.rotation.y = -.62; o.position.x += .05; flags.add(o)
  }

  let tick = 0
  return {
    root, flags, get shown() { return shown }, counts: { people: folk.length, cars: parked.length },
    set on(v) { root.visible = flags.visible = v; lastCam.set(1e9, 0, 0) }, get on() { return root.visible },
    // returns true when the shadow map should be drawn again
    update(t, st) {
      if (!root.visible) return false; tick++; wind.uT.value = t
      if (envHour !== st.hour) { envHour = st.hour; env?.dispose(); earth.material.color.setRGB(.2, .2, .185).multiplyScalar(Math.min(1, U.uDay.value)); env = pm.fromScene(envScene, .015); for (const m of carMats) { m.envMap = env.texture; m.envMapIntensity = .8; m.needsUpdate = true } }
      const close = crowd(t, st), moved = park(st); bags.userData.floor(st)
      const low = camera.position.y < 14; blades.visible = low && !st.in; if (blades.visible) wind.uC.value.set(camera.position.x, -camera.position.z)
      return moved || (close < 45 ? tick % 2 === 0 : close < 120 ? tick % 4 === 0 : tick % 12 === 0)
    },
  }
}
