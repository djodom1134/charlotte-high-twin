import subprocess,re,html,json,urllib.parse,sys,os,hashlib
from concurrent.futures import ThreadPoolExecutor
qs=['"Charlotte High School" Punta Gorda campus building','"Charlotte High School" Punta Gorda homes.com aerial','"Charlotte Performing Arts Center" Punta Gorda auditorium','"Charlotte Performing Arts Center" Punta Gorda lobby stage','"Charlotte High School" Punta Gorda gym basketball wally keller','"Charlotte High School" Punta Gorda classroom students','"Charlotte High School" Punta Gorda cafeteria','"Charlotte High School" Punta Gorda library media center Blackwell Artman','"Charlotte High School" Punta Gorda courtyard','"Charlotte High School" Punta Gorda Tarpon stadium football field press box','"Charlotte High School" Punta Gorda hallway lobby','"Charlotte High School" Tarpons wrestling room weight room Punta Gorda','"Charlotte High School" Punta Gorda new gymnasium construction 2026','"Charlotte High School" Punta Gorda aviation hangar','"Charlotte High School" Punta Gorda tennis courts baseball field']
UA='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/143 Safari/537.36'
def q(s):
    o=subprocess.run(['curl','-sSL','-m','25','-A',UA,'https://www.bing.com/images/search?first=1&count=35&q='+urllib.parse.quote(s)],capture_output=True,text=True).stdout
    r=[]
    for m in re.findall(r' m="(\{[^"]+\})"',o):
        try: d=json.loads(html.unescape(m));r.append((d.get('t',''),d['murl'],d.get('purl',''),d.get('turl','')))
        except Exception: pass
    return s,r
seen={}
with ThreadPoolExecutor(5) as p:
    for s,r in p.map(q,qs):
        print('##',s,len(r))
        for t,m,pg,tu in r:
            if m not in seen: seen[m]=dict(t=t,page=pg,q=s,thumb=tu)
json.dump(seen,open('bing.json','w'),indent=0)
k=lambda v:re.search('punta gorda|charlotte (county )?(high|perform)|tarpon|chs',(v['t']+v['page']).lower()) and not re.search('north carolina|michigan|, nc|rochester|eaton|port-charlotte|port charlotte high',(v['t']+v['page']).lower())
K={m:v for m,v in seen.items() if k(v)};print(len(seen),len(K))
def g(a):
    i,(m,v)=a;f=f'b{i:03}.jpg'
    subprocess.run(['curl','-sSL','-m','30','-A',UA,'-e',v['page'],'-o',f,m],capture_output=True)
    import cv2;im=cv2.imread(f)
    if im is None:
        subprocess.run(['curl','-sSL','-m','20','-A',UA,'-o',f,v['thumb']],capture_output=True);im=cv2.imread(f)
    return f,None if im is None else im.shape[:2][::-1],v['t'][:70],m
with ThreadPoolExecutor(12) as p: L=list(p.map(g,enumerate(K.items())))
json.dump(L,open('list.json','w'),indent=0);print(sum(l[1] is not None for l in L))
