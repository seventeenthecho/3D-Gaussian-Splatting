from pathlib import Path
import json,time
import numpy as np
from scipy.linalg import solve
from skimage import measure,filters
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
SRC=ROOT/'outputs'/'seq8x45_cycle_fdk'/'cycle_volumes_attenuation.npz'
OUT=ROOT/'outputs'/'seq8x45_temporal_prior'
OUT.mkdir(parents=True,exist_ok=True)
t0=time.perf_counter(); data=np.load(SRC)
F=data['volumes'].astype(np.float32,copy=False); voxel=float(data['voxel_size_mm'])
T,nz,ny,nx=F.shape
lam=0.5
# Solve argmin_X sum_t ||X_t-F_t||^2 + lambda sum_t ||X_t-X_(t-1)||^2.
# This is temporal smoothing of already reconstructed volumes, not a joint projection-domain solver.
A=np.eye(T,dtype=np.float64)
for t in range(T-1):
 A[t,t]+=lam; A[t+1,t+1]+=lam; A[t,t+1]-=lam; A[t+1,t]-=lam
X=solve(A,F.reshape(T,-1).astype(np.float64),assume_a='pos').reshape(F.shape).astype(np.float32)
np.savez_compressed(OUT/'temporally_smoothed_volumes.npz',volumes=X,voxel_size_mm=voxel,lambda_temporal=lam)
ex=nx*voxel;ey=ny*voxel;ez=nz*voxel
rows=[]
for t in range(T):
 d=OUT/f'cycle_{t+1:02d}';d.mkdir(exist_ok=True);v=X[t];np.save(d/'volume_attenuation.npy',v)
 pos=v[np.isfinite(v)&(v>0)];level=float(filters.threshold_otsu(pos))
 vv,faces,_,_=measure.marching_cubes(v,level=level,spacing=(voxel,voxel,voxel));vv=vv[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
 mesh=trimesh.Trimesh(vertices=vv,faces=faces,process=False);mesh.export(d/'mesh_otsu_visualization.ply')
 rows.append({'cycle':t+1,'temporal_lambda':lam,'threshold_visualization_only':level,'mesh_vertices':len(vv),'mesh_faces':len(faces)})
# temporal variation before/after is a regularization effect indicator, not a quality metric.
def tv(arr): return float(np.linalg.norm(np.diff(arr,axis=0).ravel())/np.sqrt(np.diff(arr,axis=0).size))
tv_before=tv(F);tv_after=tv(X)
vmin=float(np.percentile(X,1));vmax=float(np.percentile(X,99.5))
fig,axs=plt.subplots(2,4,figsize=(14,7))
for t,ax in enumerate(axs.flat):
 ax.imshow(X[t,nz//2],cmap='gray',vmin=vmin,vmax=vmax);ax.set_title(f'Cycle {t+1} | temporal prior λ={lam}');ax.axis('off')
fig.suptitle('Offline post-reconstruction temporal Tikhonov smoothing; no motion compensation')
fig.tight_layout();fig.savefig(OUT/'temporal_prior_axial_mid_montage.png',dpi=160);plt.close(fig)
metrics={'dataset':'STEMPO stempo_seq8x45_3d_b32','experiment':'B: temporal Tikhonov smoothing applied after independent per-cycle FDK','objective':'sum_t ||X_t-F_t||^2 + lambda*sum_t ||X_t-X_(t-1)||^2','lambda':lam,'temporal_rms_difference_before':tv_before,'temporal_rms_difference_after':tv_after,'relative_temporal_difference_after_over_before':tv_after/max(tv_before,1e-12),'classification':'offline post-reconstruction regularization of completed volumes; no joint projection-domain optimization, no physical motion model, no online recovery','ground_truth_error':'N/A','elapsed_sec':time.perf_counter()-t0}
(OUT/'run_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print(f'input_shape={F.shape} lambda={lam} temporal_rms_before={tv_before:.8g} after={tv_after:.8g} ratio={metrics["relative_temporal_difference_after_over_before"]:.8g} elapsed_sec={metrics["elapsed_sec"]:.4f}',flush=True)
print(f'outputs={OUT}',flush=True);print('TEMPORAL_TIKHONOV_POST_RECON=PASS',flush=True)
