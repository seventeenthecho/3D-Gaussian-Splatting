from pathlib import Path
import numpy as np
from skimage.measure import label,regionprops
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk')
for cyc in range(1,9):
 v=np.load(root/f'cycle_{cyc:02d}'/'volume_attenuation.npy')[37]
 roi=v[:,26:44]
 for th in [.005,.01,.015,.02,.025]:
  lab=label(roi>th); cand=[]
  for r in regionprops(lab):
   y0,x0,y1,x1=r.bbox
   if 5<=y1-y0<=22 and 5<=x1-x0<=18 and 20<=r.area<=600:
    cand.append((r.area,round(r.centroid[0],2),round(r.centroid[1]+26,2),r.bbox))
  if th==.01: print('cycle',cyc,'th',th,'candidates',cand)
