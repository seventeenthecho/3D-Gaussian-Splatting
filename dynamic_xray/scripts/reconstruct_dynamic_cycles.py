from pathlib import Path
import csv, json, time, sys
import h5py
import numpy as np
from skimage import measure, filters
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import astra

ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
DATA=ROOT/'data'/'raw'/'stempo_seq8x45_3d_b32.mat'
OUT=ROOT/'outputs'/'seq8x45_cycle_fdk'
OUT.mkdir(parents=True,exist_ok=True)
start=time.perf_counter()
with h5py.File(DATA,'r') as f:
    g=f['CtData']; raw=g['sinogram'][...]
    p=g['parameters']
    angles_deg=np.asarray(p['angles'][...],dtype=np.float64).reshape(-1)
    def scalar(key): return float(np.asarray(p[key][...]).reshape(-1)[0])
    nviews=int(scalar('numberImages'))
    rows=int(scalar('projectionRows')); cols=int(scalar('projectionCols'))
    sdd=scalar('distanceSourceDetector'); sod=scalar('distanceSourceOrigin')
    det_pitch=scalar('pixelSizePost'); magnification=scalar('geometricMagnification')
    exposure_ms=float('nan')
    expds=p['exposureTime'][...]
    if p['exposureTime'].attrs.get('MATLAB_class',b'')==b'char':
        exposure_ms=float(''.join(chr(int(x)) for x in expds.ravel() if int(x)))
    else: exposure_ms=float(np.asarray(expds).reshape(-1)[0])
assert raw.shape==(rows,nviews,cols), f'Expected ASTRA order {(rows,nviews,cols)}, got {raw.shape}'
assert nviews==360 and len(angles_deg)==nviews
ncycles=8; views_per_cycle=45
assert nviews==ncycles*views_per_cycle
sino_all=np.asarray(raw,dtype=np.float32)
voxel=det_pitch/magnification
nx=ny=cols; nz=rows
ex=nx*voxel; ey=ny*voxel; ez=nz*voxel
vol_geom=astra.create_vol_geom(ny,nx,nz,-ex/2,ex/2,-ey/2,ey/2,-ez/2,ez/2)

def read_char(ds):
    a=ds[...]
    if ds.attrs.get('MATLAB_class',b'')==b'char': return ''.join(chr(int(x)) for x in a.ravel() if int(x))
    return np.asarray(a).reshape(-1).tolist()
print(f'python={sys.version.split()[0]} astra={astra.__version__} h5py={h5py.__version__}',flush=True)
print(f'data={DATA.name} hdf5_shape_rows_views_cols={raw.shape} dtype={raw.dtype}',flush=True)
print(f'geometry=cone SOD={sod}mm SDD={sdd}mm detector_pitch={det_pitch}mm magnification={magnification:.9f} voxel={voxel:.9f}mm',flush=True)
print(f'angles_unwrapped_first_last={angles_deg[0]}..{angles_deg[-1]} exposure_ms_metadata={exposure_ms} cycles={ncycles} views_per_cycle={views_per_cycle}',flush=True)
rows_out=[]; volumes=[]; times=[]; paths=[]
for cyc in range(ncycles):
    i0=cyc*views_per_cycle; i1=i0+views_per_cycle
    ang=np.mod(angles_deg[i0:i1],360.0)
    angles=np.deg2rad(ang).astype(np.float32)
    sino=sino_all[:,i0:i1,:]
    pg=astra.create_proj_geom('cone',det_pitch,det_pitch,rows,cols,angles,sod,sdd-sod)
    ids=[]
    try:
        sid=astra.data3d.create('-sino',pg,sino); ids.append(('data3d',sid))
        rid=astra.data3d.create('-vol',vol_geom); ids.append(('data3d',rid))
        cfg=astra.astra_dict('FDK_CUDA'); cfg['ProjectionDataId']=sid; cfg['ReconstructionDataId']=rid
        aid=astra.algorithm.create(cfg); ids.append(('algorithm',aid))
        t0=time.perf_counter(); astra.algorithm.run(aid); elapsed=time.perf_counter()-t0
        vol=astra.data3d.get(rid).astype(np.float32,copy=True)
    finally:
        for kind,obj in reversed(ids):
            try: (astra.algorithm.delete if kind=='algorithm' else astra.data3d.delete)(obj)
            except Exception: pass
        astra.clear()
    od=OUT/f'cycle_{cyc+1:02d}'; od.mkdir(exist_ok=True)
    np.save(od/'volume_attenuation.npy',vol)
    positive=vol[np.isfinite(vol)&(vol>0)]
    level=float(filters.threshold_otsu(positive)) if positive.size else float('nan')
    if np.isfinite(level) and level>float(vol.min()) and level<float(vol.max()):
        verts,faces,_,_=measure.marching_cubes(vol,level=level,spacing=(voxel,voxel,voxel))
        verts_xyz=verts[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
        mesh=trimesh.Trimesh(vertices=verts_xyz,faces=faces,process=False)
        mesh.export(od/'mesh_otsu_visualization.ply')
        mesh.export(od/'mesh_otsu_visualization.stl')
        nv,nf=len(verts_xyz),len(faces)
    else: nv,nf=0,0
    rows_out.append({'cycle':cyc+1,'projection_index_start_0based':i0,'projection_index_end_exclusive':i1,'angle_start_deg_mod360':float(ang[0]),'angle_step_deg':float(np.median(np.diff(ang))),'view_count':views_per_cycle,'exposure_ms_metadata_only':exposure_ms,'absolute_timestamp':'N/A','fdk_seconds':elapsed,'volume_min':float(np.nanmin(vol)),'volume_max':float(np.nanmax(vol)),'mesh_threshold_otsu_visualization':level,'mesh_vertices':nv,'mesh_faces':nf})
    volumes.append(vol); times.append(elapsed); paths.append(od)
    print(f'cycle={cyc+1} indices={i0}:{i1} angles={ang[0]:g}..{ang[-1]:g}deg views={views_per_cycle} fdk_seconds={elapsed:.6f} range={float(vol.min()):.6g}..{float(vol.max()):.6g} mesh_faces={nf}',flush=True)
# Same display scale across panels, percentile-based display only.
stack=np.stack(volumes)
vmin=float(np.percentile(stack,1)); vmax=float(np.percentile(stack,99.5))
fig,axs=plt.subplots(2,4,figsize=(14,7))
for cyc,ax in enumerate(axs.flat):
    ax.imshow(volumes[cyc][nz//2],cmap='gray',vmin=vmin,vmax=vmax)
    ax.set_title(f'Cycle {cyc+1} | views {cyc*45}-{(cyc+1)*45-1}')
    ax.axis('off')
fig.suptitle('Offline per-cycle static FDK; not online reconstruction')
fig.tight_layout(); fig.savefig(OUT/'cycle_axial_mid_montage.png',dpi=160); plt.close(fig)
with (OUT/'cycle_metrics.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
np.savez_compressed(OUT/'cycle_volumes_attenuation.npz',volumes=np.stack(volumes),voxel_size_mm=voxel)
metrics={'dataset':'STEMPO stempo_seq8x45_3d_b32','experiment':'A: independent offline static FDK per sequential 45-view cycle','cycle_count':ncycles,'views_per_cycle':views_per_cycle,'stored_hdf5_sinogram_shape_rows_views_cols':list(raw.shape),'volume_shape_zyx':[nz,ny,nx],'voxel_size_mm':voxel,'exposure_ms_metadata':exposure_ms,'absolute_timestamps':'N/A','fdk_times_sec':times,'total_elapsed_seconds':time.perf_counter()-start,'peak_vram':'N/A (not sampled at process level)','motion_error':'N/A (no approved 3D motion ground truth)','classification':'offline reconstructions completed first, montage is playback of known completed results; not streamed incremental reconstruction or live recovery'}
(OUT/'run_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print(f'outputs={OUT}',flush=True)
print('SEQ8X45_PER_CYCLE_STATIC_FDK=PASS',flush=True)
