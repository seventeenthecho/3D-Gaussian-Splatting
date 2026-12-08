from pathlib import Path
import json,time,sys
import h5py,numpy as np
import astra
from skimage import measure,filters
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
DATA=ROOT/'data'/'raw'/'stempo_cont360_3d_b32.mat'; OUT=ROOT/'outputs'/'cont360_static_fdk'; OUT.mkdir(parents=True,exist_ok=True)
total=time.perf_counter()
with h5py.File(DATA,'r') as f:
 g=f['CtData']; raw=g['sinogram'][...]; p=g['parameters']
 angles_deg=np.asarray(p['angles'][...],dtype=np.float64).reshape(-1)
 def scalar(k): return float(np.asarray(p[k][...]).reshape(-1)[0])
 rows=int(scalar('projectionRows')); cols=int(scalar('projectionCols'))
 sod=scalar('distanceSourceOrigin'); sdd=scalar('distanceSourceDetector'); dp=scalar('pixelSizePost'); mag=scalar('geometricMagnification')
assert raw.shape==(rows,360,cols)
sino=raw.astype(np.float32,copy=False); angles=np.deg2rad(np.mod(angles_deg,360)).astype(np.float32)
voxel=dp/mag; nx=ny=cols; nz=rows; ex=nx*voxel; ey=ny*voxel; ez=nz*voxel
vg=astra.create_vol_geom(ny,nx,nz,-ex/2,ex/2,-ey/2,ey/2,-ez/2,ez/2)
pg=astra.create_proj_geom('cone',dp,dp,rows,cols,angles,sod,sdd-sod)
print(f'python={sys.version.split()[0]} astra={astra.__version__} h5py={h5py.__version__}',flush=True)
print(f'input={DATA.name} sinogram_shape={sino.shape} dtype={raw.dtype} views={len(angles)} angle_deg={angles_deg[0]}..{angles_deg[-1]}',flush=True)
print(f'geometry=SOD={sod}mm SDD={sdd}mm detector_pitch={dp}mm voxel={voxel:.9f}mm volume_zyx={(nz,ny,nx)}',flush=True)
ids=[]
try:
 sid=astra.data3d.create('-sino',pg,sino); ids.append(('data3d',sid))
 rid=astra.data3d.create('-vol',vg); ids.append(('data3d',rid))
 cfg=astra.astra_dict('FDK_CUDA'); cfg['ProjectionDataId']=sid; cfg['ReconstructionDataId']=rid
 aid=astra.algorithm.create(cfg); ids.append(('algorithm',aid))
 t=time.perf_counter(); astra.algorithm.run(aid); fdk_s=time.perf_counter()-t
 vol=astra.data3d.get(rid).astype(np.float32,copy=True)
 np.save(OUT/'volume_attenuation.npy',vol)
 positive=vol[np.isfinite(vol)&(vol>0)]; level=float(filters.threshold_otsu(positive))
 verts,faces,_,_=measure.marching_cubes(vol,level=level,spacing=(voxel,voxel,voxel)); verts=verts[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
 mesh=trimesh.Trimesh(vertices=verts,faces=faces,process=False); mesh.export(OUT/'mesh_otsu_visualization.ply'); mesh.export(OUT/'mesh_otsu_visualization.stl')
 fig,axs=plt.subplots(1,3,figsize=(12,4)); axs[0].imshow(vol[nz//2],cmap='gray');axs[0].set_title('Axial z mid');axs[1].imshow(vol[:,ny//2,:],cmap='gray');axs[1].set_title('Coronal y mid');axs[2].imshow(vol[:,:,nx//2],cmap='gray');axs[2].set_title('Sagittal x mid')
 for a in axs:a.axis('off')
 fig.tight_layout();fig.savefig(OUT/'slices_mid.png',dpi=160);plt.close(fig)
 print(f'fdk_seconds={fdk_s:.6f} volume_range={float(vol.min()):.8g}..{float(vol.max()):.8g} mesh_faces={len(faces)} threshold={level:.8g}',flush=True)
finally:
 for kind,obj in reversed(ids):
  try:(astra.algorithm.delete if kind=='algorithm' else astra.data3d.delete)(obj)
  except Exception:pass
 astra.clear()
metrics={'dataset':'STEMPO stempo_cont360_3d_b32','experiment':'offline one-cycle 360-view FDK of moving object','volume_shape_zyx':[nz,ny,nx],'voxel_size_mm':voxel,'fdk_seconds':fdk_s,'total_elapsed_seconds':time.perf_counter()-total,'peak_vram':'N/A (not sampled at process level)','ground_truth_error':'N/A','classification':'offline completed reconstruction; not live updates or unknown-shape recovery'}
(OUT/'run_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print(f'outputs={OUT}',flush=True);print('CONT360_OFFLINE_FDK=PASS',flush=True)
