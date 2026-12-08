from pathlib import Path
import h5py,numpy as np
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\data\raw')
for fname in ['stempo_seq8x45_3d_b32.mat','stempo_cont360_3d_b32.mat']:
 print('FILE',fname)
 with h5py.File(root/fname,'r') as f:
  g=f['CtData']; print('root fields',list(g.keys()))
  ds=g['sinogram']; print('sinogram stored shape',ds.shape,'dtype',ds.dtype,'chunks',ds.chunks,'compression',ds.compression)
  a=ds[...]; print('sinogram stats',float(a.min()),float(a.max()),float(a.mean()),'sample angle0 minmax',float(a[:,0,:].min()),float(a[:,0,:].max()))
  p=g['parameters']
  for name in ['geometryType','distanceSourceDetector','distanceSourceOrigin','geometricMagnification','numberImages','angles','pixelSizePost','effectivePixelSizePost','projectionRows','projectionCols','exposureTime','exposureTimeUnit']:
   v=p[name][...]
   if p[name].attrs.get('MATLAB_class',b'') == b'char':
    v=''.join(chr(int(x)) for x in v.ravel() if int(x))
   else: v=np.asarray(v).reshape(-1).tolist()
   print(' ',name,v if len(str(v))<180 else f'len={len(v)} first={v[:6]} last={v[-6:]}')
