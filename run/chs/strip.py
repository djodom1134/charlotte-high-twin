import sys;sys.path.insert(0,'run/chs');import geo,cv2,numpy as np
a=geo.grid(geo.ortho('2026',-56,-70,-8,110,9),-56,110,9)
cv2.imwrite('run/chs/sheets/street.jpg',np.hstack([a[:810],a[810:]]))
