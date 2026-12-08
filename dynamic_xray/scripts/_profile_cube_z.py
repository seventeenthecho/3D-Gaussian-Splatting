from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage.measure import label,regionprops
p=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk\cycle_04\volume_attenuation.npy')
v=np.load(p); im=v[37]; roi=label(im[:,26:44]>.01)
r=max([q for q in regionprops(roi) if 5<=q.bbox[2]-q.bbox[0]<=22 and 5<=q.bbox[3]-q.bbox[1]<=18 and 100<=q.area<=300],key=lambda q:q.area)
y0,x0,y1,x1=r.bbox; ya=max(0,y0-2);yb=min(v.shape[1],y1+2);xa=max(0,26+x0-2);xb=min(v.shape[2],26+x1+2)
bin=(v>.01); m=np.zeros_like(bin);m[:,ya:yb,xa:xb]=1; lab,n=ndimage.label(bin&m.astype(bool)); seed=lab[37,round(r.centroid[0]),round(r.centroid[1]+26)]; obj=lab==seed
print('bbox',r.bbox,'roi',ya,yb,xa,xb,'obj',obj.sum())
for z in range(v.shape[0]):
 sl=obj[z]; cnt=int(sl.sum())
 if cnt: 
  yy,xx=np.where(sl); print(z,cnt,(yy.min(),yy.max()+1,xx.min(),xx.max()+1))
