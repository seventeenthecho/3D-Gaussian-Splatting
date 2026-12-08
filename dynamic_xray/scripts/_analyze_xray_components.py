from pathlib import Path
import numpy as np
from scipy import ndimage
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk')
for cyc in [1,4,8]:
 v=np.load(root/f'cycle_{cyc:02d}'/'volume_attenuation.npy')
 print('CYCLE',cyc,'shape',v.shape,'range',float(v.min()),float(v.max()))
 for th in [.005,.01,.015,.02,.03]:
  labels,n=ndimage.label(v>th)
  sl=ndimage.find_objects(labels)
  comps=[]
  for i,s in enumerate(sl,1):
   if s is None: continue
   count=int(np.count_nonzero(labels[s]==i))
   if count<30: continue
   coords=np.argwhere(labels[s]==i)+np.array([x.start for x in s])
   centroid=coords.mean(axis=0)
   dims=np.array([x.stop-x.start for x in s])
   comps.append((count,dims.tolist(),np.round(centroid,1).tolist()))
  comps.sort(reverse=True)
  print(' TH',th,'n',len(comps),'top',comps[:8])
