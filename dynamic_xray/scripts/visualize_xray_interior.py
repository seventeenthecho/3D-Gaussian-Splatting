from pathlib import Path
import csv, json
import numpy as np
from scipy import ndimage
from skimage.measure import label, regionprops, marching_cubes
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
SRC=ROOT/'outputs'/'seq8x45_cycle_fdk'
OUT=ROOT/'outputs'/'interior_inspection'
OUT.mkdir(parents=True,exist_ok=True)
voxel=1.6/1.348414747
rows=[]
fig,axs=plt.subplots(2,4,figsize=(14,7))
for cyc,ax in enumerate(axs.flat,1):
    vol=np.load(SRC/f'cycle_{cyc:02d}'/'volume_attenuation.npy')
    zmid=vol.shape[0]//2
    im=vol[zmid]
    roi_x0,roi_x1=26,44
    labs=label(im[:,roi_x0:roi_x1]>.01)
    candidates=[]
    for r in regionprops(labs):
        y0,x0,y1,x1=r.bbox
        h,w=y1-y0,x1-x0
        if 5<=h<=22 and 5<=w<=18 and 100<=r.area<=300:
            candidates.append(r)
    if not candidates:
        raise RuntimeError(f'cycle {cyc}: moving block component not detected')
    reg=max(candidates,key=lambda q:q.area)
    y0,x0,y1,x1=reg.bbox
    # Expand the detected mid-slice block footprint slightly; preserve its original coordinates.
    ya=max(0,y0-2); yb=min(vol.shape[1],y1+2)
    xa=max(0,roi_x0+x0-2); xb=min(vol.shape[2],roi_x0+x1+2)
    cropmask=np.zeros(vol.shape,dtype=bool)
    cropmask[:,ya:yb,xa:xb]=True
    binary=(vol>.01)&cropmask
    labels,n=ndimage.label(binary)
    sy=int(round(reg.centroid[0])); sx=int(round(reg.centroid[1]+roi_x0))
    seed=int(labels[zmid,sy,sx])
    if seed==0:
        counts=np.bincount(labels.ravel()); counts[0]=0; seed=int(counts.argmax())
    obj=(labels==seed)
    if int(obj.sum())<100:
        raise RuntimeError(f'cycle {cyc}: selected ROI component too small ({obj.sum()})')
    verts,faces,_,_=marching_cubes(obj.astype(np.float32),level=.5,spacing=(voxel,voxel,voxel))
    nz,ny,nx=vol.shape; ex=nx*voxel; ey=ny*voxel; ez=nz*voxel
    xyz=verts[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
    mesh=trimesh.Trimesh(vertices=xyz,faces=faces,process=False)
    mesh.export(OUT/f'inner_block_cycle_{cyc:02d}.stl')
    mesh.export(OUT/f'inner_block_cycle_{cyc:02d}.ply')
    # Plot a zoomed cross-section and overlay the selected object component.
    pad=3; zlo=max(0,y0-pad); zhi=min(vol.shape[1],y1+pad)
    xlo=max(0,roi_x0+x0-pad); xhi=min(vol.shape[2],roi_x0+x1+pad)
    ax.imshow(im[zlo:zhi,xlo:xhi],cmap='gray',vmin=np.percentile(vol,1),vmax=np.percentile(vol,99.5),interpolation='nearest')
    local_obj=obj[zmid,zlo:zhi,xlo:xhi]
    ax.imshow(np.ma.masked_where(~local_obj,local_obj),cmap='autumn',alpha=.6,interpolation='nearest')
    ax.set_title(f'Cycle {cyc} | {len(faces):,} faces')
    ax.axis('off')
    rows.append({'cycle':cyc,'roi_yx':[int(ya),int(yb),int(xa),int(xb)],'threshold_attenuation':.01,'selected_voxels_3d':int(obj.sum()),'mesh_vertices':int(len(xyz)),'mesh_faces':int(len(faces)),'file_stl':f'inner_block_cycle_{cyc:02d}.stl','classification':'ROI-isolated visualization only; not a validated material boundary'})
fig.suptitle('Interior moving block extracted from per-cycle FDK (ROI visualization; not ground truth)')
fig.tight_layout()
fig.savefig(OUT/'inner_block_cycle_montage.png',dpi=180)
plt.close(fig)
with (OUT/'manifest.json').open('w',encoding='utf-8') as f: json.dump({'source':'outputs/seq8x45_cycle_fdk/cycle_XX/volume_attenuation.npy','method':'threshold > 0.01 within a crop around the moving-block component on the middle axial slice; largest connected 3D component containing the seed voxel','warning':'This is a visualization extraction. Crop and threshold can truncate the object and do not establish geometric accuracy. Use the full attenuation volumes for scientific analysis.','voxel_pitch_mm':voxel,'cycles':rows},f,indent=2)
with (OUT/'README.txt').open('w',encoding='utf-8') as f:
 f.write('Interior block inspection artifacts\n\n')
 f.write('Each STL/PLY contains only a thresholded, spatially cropped ROI around the moving block detected in the corresponding offline FDK volume. This makes the block visible in a mesh-only viewer. Crop bounds are derived from the middle axial slice and can truncate the 3D extent; these are visualization aids, not validated surfaces or geometric accuracy results.\n\n')
 f.write('Open inner_block_cycle_01.stl ... inner_block_cycle_08.stl separately in Microsoft 3D Viewer to compare positions. Montage image overlays the selected 3D component on each cycle middle slice. Full volume data remains in outputs/seq8x45_cycle_fdk/.\n')
print('INTERIOR_VISUALIZATION_EXPORT=PASS')
for r in rows: print(f"cycle={r['cycle']} voxels={r['selected_voxels_3d']} mesh_faces={r['mesh_faces']} roi={r['roi_yx']}")
print(f'outputs={OUT}')
