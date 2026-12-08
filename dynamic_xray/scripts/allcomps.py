from pathlib import Path
import numpy as np
from skimage.measure import label,regionprops
p=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk\cycle_08\volume_attenuation.npy')
v=np.load(p)[37];lab=label(v[:,20:50]>.01)
for r in regionprops(lab):
 y0,x0,y1,x1=r.bbox
 print('area',r.area,'centroid',r.centroid[0],r.centroid[1]+20,'bbox',r.bbox)
