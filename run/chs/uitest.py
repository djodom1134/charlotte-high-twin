"""Drives the real viewer: buttons, room search, walking along halls, climbing every stair with the keyboard."""
import json,pickle,cv2,os,math,shot
H=os.path.dirname(os.path.abspath(__file__));R=pickle.load(open(H+'/out/model.pkl','rb'))[2]
# stairs: follow the lower lane up, turn on the landing, take the upper lane; report the height reached
js='''(async()=>{const o=[];const w=()=>twin.walk;
for(const r of twin.rooms.filter(r=>r.stair)){const s=r.stair,[a,b,c,d]=r.box,L='EW'.includes(s.dir)?c-a:d-b,W='EW'.includes(s.dir)?d-b:c-a;
 const P=(u,v)=>({E:[a+u,(b+d)/2+v],W:[c-u,(b+d)/2-v],N:[(a+c)/2-v,b+u],S:[(a+c)/2+v,d-u]})[s.dir];
 let z=r.z;const path=[];for(let u=.3;u<L-.4;u+=.1)path.push(P(u,W/4));for(let v=W/4;v>-W/4;v-=.1)path.push(P(L-.5,v));for(let u=L-.5;u>.3;u-=.1)path.push(P(u,-W/4));
 let jump=0;for(const p of path){const [h]=twin.floorAt(p[0],p[1],z);jump=Math.max(jump,Math.abs(h-z));z=h}
 o.push([r.b,r.name,r.level,+z.toFixed(2),s.up,+jump.toFixed(2)])}
window.__out=JSON.stringify(o)})()'''
import sys
v=shot.__dict__
ims=shot.shots(["js:0","js:document.querySelectorAll('#modes button')[1].click()","js:document.querySelectorAll('#modes button')[2].click()","js:(()=>{const q=document.getElementById('q');q.value='gym';q.dispatchEvent(new Event('input'));})()","js:document.querySelector('#rooms button, #rooms a, #rooms li, #rooms div[role=button]')?.click()","js:(async()=>{dispatchEvent(new KeyboardEvent('keydown',{code:'KeyW'}));await new Promise(r=>setTimeout(r,2500));dispatchEvent(new KeyboardEvent('keyup',{code:'KeyW'}))})()","js:"+js+";document.getElementById('tip').textContent='';const pre=document.createElement('pre');pre.style='position:fixed;inset:0;background:#fff;color:#000;z-index:9;font:15px monospace;white-space:pre';pre.textContent=JSON.parse(window.__out||'[[\"no result\"]]').map(x=>x.join('  ')).join('\\n');document.body.append(pre)"],1200,760,True)
cv2.imwrite(H+'/sheets/ui.jpg',shot.sheet(ims,2),[1,88])
