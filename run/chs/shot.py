"""shot.py out.jpg 'eye;at;fov;level;hour;in' ... : renders in one headless Chrome, joined in a sheet. eye/at are x,y,z"""
import sys,json,subprocess,time,base64,os,urllib.request,numpy as np,cv2,websocket,threading,http.server,functools
H=os.path.dirname(os.path.abspath(__file__));PORT=8791+int(os.environ.get('SLOT','0'));DBG=9337+int(os.environ.get('SLOT','0'))
def serve():
    class S(http.server.SimpleHTTPRequestHandler):
        def translate_path(s,p):
            p=p.split('?')[0].lstrip('/') or 'index.html'
            if os.environ.get('ROOT'): return os.environ['ROOT']+'/'+p
            return H+'/out/chs.glb' if p=='campus.glb' else H+'/out/life/'+p[5:] if p.startswith('life/') else '/Users/d/Code/Charlotte/src/campus/web/'+p
        def log_message(*a): pass
    s=http.server.ThreadingHTTPServer(('127.0.0.1',PORT),S);threading.Thread(target=s.serve_forever,daemon=True).start()
def shots(specs,w=1200,h=760,panel=False):
    serve();prof='/tmp/chs-chrome-%d'%os.getpid()
    c=subprocess.Popen(['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome','--headless=new','--use-angle=metal','--enable-gpu',f'--remote-debugging-port={DBG}','--remote-allow-origins=*',f'--window-size={w},{h}','--user-data-dir='+prof,'--no-first-run','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    out=[]
    try:
        for _ in range(60):
            try: t=[x for x in json.load(urllib.request.urlopen(f'http://127.0.0.1:{DBG}/json')) if x['type']=='page'][0];break
            except Exception: time.sleep(.25)
        ws=websocket.create_connection(t['webSocketDebuggerUrl'],max_size=None,timeout=120);n=[0]
        def cmd(m,**p):
            n[0]+=1;ws.send(json.dumps(dict(id=n[0],method=m,params=p)))
            while 1:
                r=json.loads(ws.recv())
                if r.get('method') in('Runtime.exceptionThrown',): print('JS',json.dumps(r['params'])[:600])
                if r.get('method')=='Runtime.consoleAPICalled' and r['params']['type'] in('error','warning'): print('console',str([a.get('value') or a.get('description') for a in r['params']['args']])[:1500])
                if r.get('id')==n[0]: return r.get('result',r)
        ev=lambda e:cmd('Runtime.evaluate',expression=e,awaitPromise=True,returnByValue=True).get('result',{}).get('value')
        cmd('Runtime.enable');cmd('Page.enable');cmd('Emulation.setDeviceMetricsOverride',width=w,height=h,deviceScaleFactor=1,mobile=False);cmd('Page.bringToFront');cmd('Page.navigate',url=f'http://127.0.0.1:{PORT}/index.html?shot=1')
        t0=time.time()
        while not ev('!!window.ready') and time.time()-t0<90:
            time.sleep(.3);bad=ev("(document.getElementById('load')||{}).textContent||''")
            if bad and 'did not' in bad: raise SystemExit(bad)
        if not panel: ev("document.body.classList.add('bare')")
        for s in specs:
            if s.startswith('js:'): ev(s[3:])
            else:
                p=(s.split(';')+['']*6)[:6];o=dict(eye=p[0],at=p[1],fov=p[2] or 50,level=p[3] or 0,hour=p[4] or 10.5);
                if p[5]: o['in']=1
                ev('twin.test(%s)'%json.dumps(o))
            ev('new Promise(r=>{let k=0;const f=()=>++k>5?r(1):requestAnimationFrame(f);f()})')
            b=cmd('Page.captureScreenshot',format='jpeg',quality=90)['data'];im=cv2.imdecode(np.frombuffer(base64.b64decode(b),np.uint8),1);out.append(im)
        ws.close()
    finally: c.terminate();c.wait();subprocess.run(['rm','-rf',prof])
    return out
def sheet(ims,cols=2):
    while len(ims)%cols: ims.append(ims[0]*0)
    return np.vstack([np.hstack(ims[i:i+cols]) for i in range(0,len(ims),cols)])
if __name__=='__main__':
    a=sys.argv[2:];cols=2
    if a[0].startswith('cols='): cols=int(a.pop(0)[5:])
    im=sheet(shots(a),cols);cv2.imwrite(sys.argv[1],im,[1,88])
