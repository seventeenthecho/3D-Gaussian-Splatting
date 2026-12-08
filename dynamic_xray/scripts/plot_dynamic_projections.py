from pathlib import Path
import h5py,numpy as np,scipy.io as sio,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\data\raw')
with h5py.File(root/'stempo_seq8x45_3d_b32.mat','r') as f: seq=f['CtData/sinogram'][...]
st=sio.loadmat(root/'stempo_static_3d_b32.mat',squeeze_me=True,struct_as_record=False)['CtData'].sinogram.transpose(2,1,0)
# Eight repeated view directions at angle zero, in acquisition order.
fig,axs=plt.subplots(2,4,figsize=(12,6))
vals=[]
for i,ax in enumerate(axs.flat):
 im=seq[:,i*45,:];vals.append(im)
 ax.imshow(im,cmap='gray',vmin=-.1,vmax=2.5,origin='lower');ax.set_title(f'cycle {i+1} angle 0°');ax.axis('off')
fig.tight_layout();fig.savefig(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk\same_angle_projections.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,4))
axs[0].imshow(st[:,0,:],cmap='gray',vmin=-.1,vmax=2.5,origin='lower');axs[0].set_title('static scan angle 0°');axs[0].axis('off')
axs[1].imshow(seq[:,0,:],cmap='gray',vmin=-.1,vmax=2.5,origin='lower');axs[1].set_title('dynamic cycle 1 angle 0°');axs[1].axis('off')
fig.tight_layout();fig.savefig(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\outputs\seq8x45_cycle_fdk\static_vs_dynamic_angle0.png',dpi=160);plt.close(fig)
print('Saved same-angle projection quicklooks')
