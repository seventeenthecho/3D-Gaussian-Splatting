from pathlib import Path
import csv, json, time, sys
import numpy as np
import scipy.io as sio
from skimage import measure, filters
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import astra

ROOT = Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
DATA = ROOT/'data'/'raw'/'stempo_static_3d_b32.mat'
OUT = ROOT/'outputs'/'static_fdk'
OUT.mkdir(parents=True, exist_ok=True)
LOG = ROOT/'logs'/'static_fdk_metrics.json'

start = time.perf_counter()
mat = sio.loadmat(DATA, squeeze_me=True, struct_as_record=False)
ct = mat['CtData']
raw = np.asarray(ct.sinogram)
params = ct.parameters
# STEMPO stores 3-D arrays as detector-columns x projections x detector-rows.
# ASTRA cone geometry expects detector-rows x projections x detector-columns.
sino = np.transpose(raw, (2, 1, 0)).astype(np.float32, copy=True)
angles_deg = np.asarray(params.angles, dtype=np.float64).reshape(-1)
angles = np.deg2rad(angles_deg).astype(np.float32)
assert sino.shape == (int(params.projectionRows), int(params.numberImages), int(params.projectionCols)), (sino.shape, params.projectionRows, params.numberImages, params.projectionCols)
assert len(angles) == sino.shape[1]

pixel_det_mm = float(params.pixelSizePost)
sod_mm = float(params.distanceSourceOrigin)
sdd_mm = float(params.distanceSourceDetector)
odd_mm = sdd_mm - sod_mm
magnification = float(params.geometricMagnification)
pixel_obj_mm = pixel_det_mm / magnification
# Isotropic voxel grid sized to the b32 detector sampling; vertical extent uses all detector rows.
nx = int(params.projectionCols)
ny = int(params.projectionCols)
nz = int(params.projectionRows)
extent_x = nx * pixel_obj_mm
extent_y = ny * pixel_obj_mm
extent_z = nz * pixel_obj_mm
vol_geom = astra.create_vol_geom(ny, nx, nz, -extent_x/2, extent_x/2, -extent_y/2, extent_y/2, -extent_z/2, extent_z/2)
proj_geom = astra.create_proj_geom('cone', pixel_det_mm, pixel_det_mm, sino.shape[0], sino.shape[2], angles, sod_mm, odd_mm)
print(f'python={sys.version.split()[0]} astra={astra.__version__}', flush=True)
print(f'data={DATA.name} raw_shape={raw.shape} astra_sino_shape={sino.shape} dtype={raw.dtype}', flush=True)
print(f'geometry=cone SOD_mm={sod_mm} SDD_mm={sdd_mm} ODD_mm={odd_mm} detector_pitch_mm={pixel_det_mm} magnification={magnification:.9f} object_voxel_mm={pixel_obj_mm:.9f}', flush=True)
print(f'volume_shape_zyx=({nz},{ny},{nx}) extent_xyz_mm=({extent_x:.4f},{extent_y:.4f},{extent_z:.4f})', flush=True)
print(f'sinogram_min={float(sino.min()):.8g} max={float(sino.max()):.8g} mean={float(sino.mean()):.8g}', flush=True)
ids=[]
try:
    sid = astra.data3d.create('-sino', proj_geom, sino); ids.append(('data3d',sid))
    rid = astra.data3d.create('-vol', vol_geom); ids.append(('data3d',rid))
    cfg = astra.astra_dict('FDK_CUDA'); cfg['ProjectionDataId']=sid; cfg['ReconstructionDataId']=rid
    aid = astra.algorithm.create(cfg); ids.append(('algorithm',aid))
    t0=time.perf_counter(); astra.algorithm.run(aid); recon_s=time.perf_counter()-t0
    volume = astra.data3d.get(rid).astype(np.float32,copy=False)
    np.save(OUT/'volume_attenuation.npy',volume)
    sio.savemat(OUT/'volume_attenuation.mat',{'volume':volume,'voxel_size_mm':pixel_obj_mm,'origin_xyz_mm':[-extent_x/2,-extent_y/2,-extent_z/2]},do_compression=True)
    # Reproject the FDK volume as a geometry/order sanity check; this is not an independent accuracy metric.
    fwd_id, reproj = astra.create_sino3d_gpu(volume, proj_geom, vol_geom); ids.append(('data3d',fwd_id))
    residual = reproj - sino
    rr = float(np.linalg.norm(residual.ravel()) / max(np.linalg.norm(sino.ravel()),1e-12))
    rmse = float(np.sqrt(np.mean(residual.astype(np.float64)**2)))
    print(f'fdk_seconds={recon_s:.6f} reprojection_relative_l2={rr:.8g} reprojection_rmse={rmse:.8g}',flush=True)
    print(f'volume_min={float(np.nanmin(volume)):.8g} max={float(np.nanmax(volume)):.8g} mean={float(np.nanmean(volume)):.8g}',flush=True)
    # Mid-slice quicklook.
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    axs[0].imshow(volume[nz//2],cmap='gray'); axs[0].set_title('Axial z mid')
    axs[1].imshow(volume[:,ny//2,:],cmap='gray'); axs[1].set_title('Coronal y mid')
    axs[2].imshow(volume[:,:,nx//2],cmap='gray'); axs[2].set_title('Sagittal x mid')
    for ax in axs: ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT/'slices_mid.png',dpi=160); plt.close(fig)
    # Otsu is a visualization threshold only. Preserve attenuation volume separately.
    positive=volume[np.isfinite(volume) & (volume>0)]
    level=float(filters.threshold_otsu(positive)) if positive.size else 0.0
    if level>float(volume.min()) and level<float(volume.max()):
        verts,faces,normals,values=measure.marching_cubes(volume,level=level,spacing=(pixel_obj_mm,pixel_obj_mm,pixel_obj_mm))
        # marching_cubes returns z,y,x; map to x,y,z in millimetres.
        verts_xyz=verts[:,[2,1,0]] + np.array([-extent_x/2,-extent_y/2,-extent_z/2])
        mesh=trimesh.Trimesh(vertices=verts_xyz,faces=faces,process=False)
        mesh.export(OUT/'mesh_otsu_visualization.ply')
        mesh.export(OUT/'mesh_otsu_visualization.stl')
        print(f'mesh_threshold_otsu={level:.8g} vertices={len(verts_xyz)} faces={len(faces)}',flush=True)
    else:
        print('mesh_export=SKIPPED (no valid positive Otsu threshold)',flush=True)
finally:
    for kind,obj_id in reversed(ids):
        try: (astra.algorithm.delete if kind=='algorithm' else astra.data3d.delete)(obj_id)
        except Exception: pass
    astra.clear()
metrics={'dataset':'STEMPO stempo_static_3d_b32','method':'ASTRA FDK_CUDA','input_shape_source_order':list(raw.shape),'input_shape_astra_order':list(sino.shape),'volume_shape_zyx':[nz,ny,nx],'SOD_mm':sod_mm,'SDD_mm':sdd_mm,'ODD_mm':odd_mm,'detector_pitch_mm':pixel_det_mm,'magnification':magnification,'voxel_size_mm':pixel_obj_mm,'fdk_seconds':recon_s,'reprojection_relative_l2_geometry_check_only':rr,'reprojection_rmse_geometry_check_only':rmse,'total_elapsed_seconds':time.perf_counter()-start,'note':'No calibrated ground truth comparison; reprojection residual is a geometry/order sanity check, not reconstruction accuracy.'}
LOG.write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print(f'outputs={OUT}',flush=True)
print('STATIC_FDK_REAL_DATA=PASS',flush=True)
