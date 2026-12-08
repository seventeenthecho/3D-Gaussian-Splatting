from pathlib import Path
import csv,json,time,sys
import h5py,numpy as np,astra,trimesh
from skimage import measure,filters
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
DATA=ROOT/'data'/'raw'/'stempo_seq8x45_3d_b32.mat'
BASE=ROOT/'outputs'/'seq8x45_cycle_fdk'
OUT=ROOT/'outputs'/'seq8x45_incremental_sirt'
OUT.mkdir(parents=True,exist_ok=True)
ITER=5; t_total=time.perf_counter()
with h5py.File(DATA,'r') as f:
 g=f['CtData']; raw=g['sinogram'][...]; p=g['parameters']
 angles_deg=np.asarray(p['angles'][...],dtype=np.float64).reshape(-1)
 def scalar(k):return float(np.asarray(p[k][...]).reshape(-1)[0])
 rows=int(scalar('projectionRows'));cols=int(scalar('projectionCols'));sod=scalar('distanceSourceOrigin');sdd=scalar('distanceSourceDetector');dp=scalar('pixelSizePost');mag=scalar('geometricMagnification')
assert raw.shape==(rows,360,cols)
voxel=dp/mag;nx=ny=cols;nz=rows;ex=nx*voxel;ey=ny*voxel;ez=nz*voxel
vg=astra.create_vol_geom(ny,nx,nz,-ex/2,ex/2,-ey/2,ey/2,-ez/2,ez/2)
prev=np.load(BASE/'cycle_01'/'volume_attenuation.npy').astype(np.float32,copy=False)
assert prev.shape==(nz,ny,nx)
print(f'python={sys.version.split()[0]} astra={astra.__version__} h5py={h5py.__version__}',flush=True)
print(f'experiment=offline batch replay; update_batch=45 projections; SIRT3D_CUDA iterations={ITER}; initial state=cycle_01 FDK',flush=True)
print('absolute acquisition timestamps=N/A; throughput is not a real-time claim',flush=True)
rows_out=[];vols=[prev]
for cyc in range(1,8):
    i0=cyc*45;i1=i0+45; ang=np.mod(angles_deg[i0:i1],360.0); a=np.deg2rad(ang).astype(np.float32)
    pg=astra.create_proj_geom('cone',dp,dp,rows,cols,a,sod,sdd-sod); sino=np.asarray(raw[:,i0:i1,:],dtype=np.float32)
    update_start=time.perf_counter();ids=[]
    try:
        sid=astra.data3d.create('-sino',pg,sino);ids.append(('data3d',sid))
        rid=astra.data3d.create('-vol',vg,prev.copy());ids.append(('data3d',rid))
        cfg=astra.astra_dict('SIRT3D_CUDA');cfg['ProjectionDataId']=sid;cfg['ReconstructionDataId']=rid;cfg['option']={'MinConstraint':0.0}
        aid=astra.algorithm.create(cfg);ids.append(('algorithm',aid))
        comp_start=time.perf_counter();astra.algorithm.run(aid,iterations=ITER);comp_s=time.perf_counter()-comp_start
        cur=astra.data3d.get(rid).astype(np.float32,copy=True)
    finally:
        for kind,obj in reversed(ids):
            try:(astra.algorithm.delete if kind=='algorithm' else astra.data3d.delete)(obj)
            except Exception:pass
        astra.clear()
    od=OUT/f'update_{cyc+1:02d}';od.mkdir(exist_ok=True);np.save(od/'volume_attenuation.npy',cur)
    positive=cur[np.isfinite(cur)&(cur>0)];level=float(filters.threshold_otsu(positive)) if positive.size else float('nan')
    if np.isfinite(level) and level>float(cur.min()) and level<float(cur.max()):
        v,faces,_,_=measure.marching_cubes(cur,level=level,spacing=(voxel,voxel,voxel));v=v[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
        mesh=trimesh.Trimesh(vertices=v,faces=faces,process=False);mesh.export(od/'mesh_otsu_visualization.ply');mesh.export(od/'mesh_otsu_visualization.stl');nfaces=len(faces)
    else:nfaces=0
    update_s=time.perf_counter()-update_start
    row={'update_cycle':cyc+1,'projection_index_start_0based':i0,'projection_index_end_exclusive':i1,'view_count':45,'iterations':ITER,'initialization':'previous update volume','sirt_compute_sec':comp_s,'end_to_end_update_sec_including_astra_setup_sirt_and_mesh_export':update_s,'volume_min':float(cur.min()),'volume_max':float(cur.max()),'mesh_faces':nfaces,'absolute_timestamp':'N/A'}
    rows_out.append(row);vols.append(cur);prev=cur
    print(f"update_cycle={cyc+1} indices={i0}:{i1} compute_sec={comp_s:.6f} end_to_end_sec={update_s:.6f} range={float(cur.min()):.6g}..{float(cur.max()):.6g} mesh_faces={nfaces}",flush=True)
with (OUT/'update_metrics.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows_out[0]));w.writeheader();w.writerows(rows_out)
stack=np.stack(vols);vmin=float(np.percentile(stack,1));vmax=float(np.percentile(stack,99.5))
fig,axs=plt.subplots(2,4,figsize=(14,7))
for k,ax in enumerate(axs.flat):
 ax.imshow(vols[k][nz//2],cmap='gray',vmin=vmin,vmax=vmax);ax.set_title('Initial cycle 1 (FDK)' if k==0 else f'After update batch {k+1}');ax.axis('off')
fig.suptitle('Offline warm-start SIRT batch replay; completed outputs shown')
fig.tight_layout();fig.savefig(OUT/'update_axial_mid_montage.png',dpi=160);plt.close(fig)
np.savez_compressed(OUT/'update_volumes_attenuation.npz',volumes=np.stack(vols),voxel_size_mm=voxel)
metrics={'dataset':'STEMPO stempo_seq8x45_3d_b32','experiment':'C: offline replay using previous reconstruction as SIRT3D_CUDA initial estimate','initial_volume':'cycle 1 FDK result','batch_views':45,'sirt_iterations_per_batch':ITER,'update_compute_sec':[r['sirt_compute_sec'] for r in rows_out],'update_end_to_end_sec':[r['end_to_end_update_sec_including_astra_setup_sirt_and_mesh_export'] for r in rows_out],'absolute_timestamps':'N/A','peak_vram':'N/A (not sampled at process level)','position_error':'N/A (no approved 3D ground truth)','classification':'offline batch replay of previously acquired data; not true online acquisition or real-time unknown-shape recovery','total_elapsed_seconds':time.perf_counter()-t_total}
(OUT/'run_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print(f'outputs={OUT}',flush=True);print('INCREMENTAL_WARMSTART_SIRT=PASS',flush=True)
