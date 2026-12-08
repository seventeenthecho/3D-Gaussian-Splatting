from pathlib import Path
import numpy as np
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk')
for c in range(1,9):
 v=np.load(root/f'cycle_{c:02d}'/'volume_attenuation.npy')[37]
 idx=np.unravel_index(np.argmax(v),v.shape)
 print(c,'max',v[idx],'at yx',idx,'p99',np.percentile(v,99),'roi max',v[:,15:50].max())
