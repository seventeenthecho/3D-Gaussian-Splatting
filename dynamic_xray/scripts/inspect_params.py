from pathlib import Path
import scipy.io as sio, numpy as np
p=Path(r'F:\ylm\3DGS_Reconstruction\data\raw\unused')
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\data\raw')
d=sio.loadmat(root/'stempo_static_3d_b32.mat',squeeze_me=True,struct_as_record=False)['CtData']
print('CtData type',d.type,'sinogram',d.sinogram.shape,d.sinogram.dtype,float(np.nanmin(d.sinogram)),float(np.nanmax(d.sinogram)))
q=d.parameters
print('parameter fields',q._fieldnames)
for f in q._fieldnames:
 v=getattr(q,f)
 if hasattr(v,'_fieldnames'):
  print(f,'struct',v._fieldnames)
  for g in v._fieldnames:
   x=getattr(v,g)
   print(' ',g,type(x).__name__,getattr(x,'shape',None),str(x)[:500] if getattr(x,'size',1)<=30 else '<array>')
 else:
  print(f,type(v).__name__,getattr(v,'shape',None),str(v)[:500] if getattr(v,'size',1)<=30 else '<array>')
