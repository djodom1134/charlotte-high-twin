"""Frames per second at busy viewpoints, three seconds each, on the real GPU."""
import shot
V=[('plaza','62,30,1.7;80,55,1.5;60'),('aerial','-60,60,45;60,20,0;55'),('car park','-10,122,1.7;8,134,.8;60'),('cafeteria','144,25,1.7;160,36,1;68;0;;1'),('floor view','75,-110,130;85,45,0;50;1')]
specs=[]
for n,v in V: specs+=[v,"js:(async()=>{let n=0;const g=twin.renderer.getContext(),px=new Uint8Array(4),t=performance.now();while(performance.now()-t<3000){await new Promise(requestAnimationFrame);g.readPixels(0,0,1,1,g.RGBA,g.UNSIGNED_BYTE,px);n++}console.warn('%s',(n/(performance.now()-t)*1000).toFixed(1)+' fps, people '+twin.life.shown+', triangles '+twin.renderer.info.render.triangles)})()"%n]
shot.shots(specs,1600,1000)
