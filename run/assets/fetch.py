"""Downloads the free source assets: cars (CC BY, via Objaverse), avatars (MIT, Microsoft Rocketbox), surfaces (CC0, ambientCG and Poly Haven)."""
import json,os,re,sys,time,zipfile,io,urllib.request,urllib.parse,concurrent.futures as f
H={'User-Agent':'Mozilla/5.0'};SP=sys.argv[1]
def get(u,o,k=3):
    if os.path.exists(o) and os.path.getsize(o)>0: return
    for i in range(k):
        try:
            b=urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=180).read();open(o,'wb').write(b);return
        except Exception as e: err=e;time.sleep(1)
    print('FAILED',u,err)
jobs=[];cred=[]
S=json.load(open(SP+'/obj/sel2.json'))
for i in(0,5,7,8,13,14,17,20,21,26,28,35,38,42,46,268,312,15):
    s=S[i];jobs.append(('https://huggingface.co/datasets/allenai/objaverse/resolve/main/'+s['path'],f"cars/{i:03d}.glb"));cred.append(s)
json.dump(cred,open('cars/credits.json','w'),indent=1)
T=json.load(open(SP+'/rb.json'))['tree'];R='https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/master/'
AV='Female_Adult_01 Female_Adult_05 Female_Adult_07 Female_Adult_09 Female_Adult_12 Female_Adult_13 Female_Adult_14 Female_Adult_17 Female_Child_02 Male_Adult_01 Male_Adult_04 Male_Adult_06 Male_Adult_09 Male_Adult_10 Male_Adult_11 Male_Adult_12 Male_Adult_16 Male_Adult_17 Male_Adult_18 Business_Female_02 Business_Male_06 Business_Male_07'.split()
for x in T:
    p=x['path'];q=p.split('/')
    if p.startswith('Assets/Avatars') and x['type']=='blob' and q[3] in AV and not re.search('facial|wrinkle|specular',p) and p.endswith(('.fbx','.tga')):
        os.makedirs('people/'+q[3],exist_ok=True);jobs.append((R+urllib.parse.quote(p),f'people/{q[3]}/{q[-1]}'))
A=[x['path'] for x in T if 'Assets/Animations/' in x['path'] and x['path'].endswith('.fbx')]
W=[a for a in A if re.search('walk',a,re.I)];print(len(W),[w.split('/',2)[2] for w in W])
P=['m_walk_neutral','f_walk_neutral']
for n in('m_sit_chair_idle_neutral_01','f_sit_chair_idle_neutral_01','m_sit_table_idle_neutral_01','f_sit_table_idle_neutral_01','m_sit_table_idle_look_around','f_sit_table_idle_look_around','m_gestic_talk_neutral_01','f_gestic_talk_neutral_01','m_gestic_listen_neutral_01','f_gestic_listen_neutral_01','m_cell_phone_textmessage','f_cell_phone_textmessage','m_idle_neutral_01','f_idle_neutral_01','m_gestic_presentation_left_01','f_gestic_presentation_left_01'):
    c=[a for a in A if a.split('/')[-1]==n+'.max.fbx' and '_static' in a];jobs.append((R+urllib.parse.quote(c[0]),'anim/'+n+'.fbx'))
json.dump(W,open('walks.json','w'))
def acg(a):
    o='surf/'+a
    if os.path.isdir(o): return
    b=urllib.request.urlopen(urllib.request.Request(f'https://ambientcg.com/get?file={a}_2K-JPG.zip',headers=H),timeout=180).read();z=zipfile.ZipFile(io.BytesIO(b));os.makedirs(o)
    for n in z.namelist():
        m=re.search(r'_(Color|NormalGL|Roughness|AmbientOcclusion|Displacement)\.jpg$',n)
        if m: open(f'{o}/{m[1]}.jpg','wb').write(z.read(n))
def ph(a):
    o='surf/'+a;os.makedirs(o,exist_ok=True);j=json.load(urllib.request.urlopen(urllib.request.Request('https://api.polyhaven.com/files/'+a,headers=H),timeout=60))
    for k,n in(('Diffuse','Color'),('nor_gl','NormalGL'),('Rough','Roughness'),('AO','AmbientOcclusion'),('Displacement','Displacement')):
        if k in j: get(j[k]['2k']['jpg']['url'],f'{o}/{n}.jpg')
def safe(fn): 
    def g(a):
        try: fn(a)
        except Exception as e: print('FAILED',a,e)
    return g
t=time.time()
with f.ThreadPoolExecutor(12) as ex:
    r=[ex.submit(get,*j) for j in jobs]+[ex.submit(safe(acg),a) for a in 'Bricks053 Bricks097 Bricks072 Asphalt031 Asphalt015 Asphalt025C Concrete034 Concrete048 Concrete042A Concrete016 Concrete047A Grass001 Grass004 Grass005 Ground037 Ground003 Plaster001 Plaster003 PaintedPlaster017 Bark007 Bark012 WoodFloor051 Wood049 Carpet016 Carpet012'.split()]+[ex.submit(safe(ph),a) for a in 'factory_brick brick_wall_10 concrete_block_wall leafy_grass sparse_grass withered_grass asphalt_04 clean_asphalt concrete_floor_worn_001 concrete_pavement_02 white_stucco plastered_wall palm_tree_bark yellow_flower_mulch'.split()]
    [x.result() for x in r]
print(len(jobs),round(time.time()-t))
