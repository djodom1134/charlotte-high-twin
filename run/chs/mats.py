import sys,time;sys.path.insert(0,'/Users/d/Code/Charlotte/src')
from campus import looks,stuff
t=time.time();M=looks.make('/Users/d/Code/Charlotte/run/chs/out/tex');print(len(M),time.time()-t);P=stuff.prototypes();print({k:sum(len(x[4]) for x in v) for k,v in P.items()},time.time()-t)
import json;json.dump(M,open('/Users/d/Code/Charlotte/run/chs/out/mats.json','w'))
