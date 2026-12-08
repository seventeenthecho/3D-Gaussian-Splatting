from pathlib import Path
import csv,json,time
import numpy as np
from skimage.measure import label,regionprops
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
SRC=ROOT/'outputs'/'seq8x45_cycle_fdk'/'cycle_volumes_attenuation.npz'
OUT=ROOT/'outputs'/'seq8x45_cycle_fdk';t0=time.perf_counter()
d=np.load(SRC);V=d['volumes'];voxel=float(d['voxel_size_mm']);T,nz,ny,nx=V.shape
# Fixed ROI and threshold chosen to isolate the moving rectangular block in the mid-axial FDK slices.
roi_x0,roi_x1=26,44;threshold=0.01
rows=[];frames=[]
vmin=float(np.percentile(V,1));vmax=float(np.percentile(V,99.5))
for t in range(T):
 im=V[t,nz//2]; labs=label(im[:,roi_x0:roi_x1]>threshold); candidates=[]
 for r in regionprops(labs):
  y0,x0,y1,x1=r.bbox;h=y1-y0;w=x1-x0
  if 5<=h<=22 and 5<=w<=18 and 100<=r.area<=300:
   candidates.append(r)
 if not candidates: raise RuntimeError(f'No moving-block component detected for cycle {t+1}')
 r=max(candidates,key=lambda q:q.area)
 cy=float(r.centroid[0]);cx=float(r.centroid[1]+roi_x0)
 rows.append({'cycle':t+1,'projection_index_start_0based':t*45,'projection_index_end_exclusive':(t+1)*45,'component_centroid_row_voxel':cy,'component_centroid_col_voxel':cx,'relative_row_displacement_mm_from_cycle1':(cy-rows[0]['component_centroid_row_voxel'])*voxel if rows else 0.0,'nominal_per_cycle_motion_mm_from_dataset_description':(t*45*0.18),'absolute_timestamp':'N/A','segmentation_threshold_recon_attenuation':threshold,'roi_cols':[roi_x0,roi_x1]})
 # Make explicitly ordinal playback of already-computed FDK outputs.
 fig,ax=plt.subplots(figsize=(5,5));ax.imshow(im,cmap='gray',vmin=vmin,vmax=vmax);ax.set_title(f'Completed offline FDK | cycle {t+1}/8');ax.set_xlabel('column voxel');ax.set_ylabel('row voxel');fig.tight_layout()
 path=OUT/f'_cycle_preview_{t+1:02d}.png';fig.savefig(path,dpi=100);plt.close(fig);frames.append(Image.open(path).convert('P',palette=Image.Palette.ADAPTIVE))
first=rows[0]['component_centroid_row_voxel']
for r in rows:r['relative_row_displacement_mm_from_cycle1']=(r['component_centroid_row_voxel']-first)*voxel
with (OUT/'motion_track_estimated_from_fdk.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
frames[0].save(OUT/'offline_fdk_cycle_playback.gif',save_all=True,append_images=frames[1:],duration=650,loop=0,optimize=False)
for t in range(T): (OUT/f'_cycle_preview_{t+1:02d}.png').unlink()
# Plot FDK estimated displacement against nominal nominal movement accumulation; not ground-truth error.
cy=np.array([r['cycle']-1 for r in rows],float);pos=np.array([r['relative_row_displacement_mm_from_cycle1'] for r in rows]);nom=cy*45*0.18
fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(cy,pos,'o-',label='FDK segmented block centroid (coarse b32)');ax.plot(cy,nom,'--',label='nominal 0.18 mm/projection');ax.set_xlabel('45-view cycle index from first cycle');ax.set_ylabel('relative displacement (mm)');ax.set_title('Estimated in-plane path; no 3D ground-truth comparison');ax.grid(True,alpha=.3);ax.legend();fig.tight_layout();fig.savefig(OUT/'motion_track_estimated.png',dpi=160);plt.close(fig)
summary={'track_type':'approximate 2D in-plane row displacement from thresholded mid-slice per-cycle FDK volumes','roi_columns':[roi_x0,roi_x1],'attenuation_threshold':threshold,'voxel_pitch_mm':voxel,'first_to_last_displacement_mm':float(pos[-1]),'nominal_first_to_last_from_dataset_motion_description_mm':float(nom[-1]),'absolute_position_error':'N/A: no approved/available 3D ground truth; nominal travel is only a consistency reference','time_values':'cycle ordinal only; no absolute timestamps','classification':'post-hoc analysis of completed offline reconstructions'}
(OUT/'motion_track_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('cycle, centroid_row_voxel, relative_displacement_mm, nominal_mm')
for r,n in zip(rows,nom):print(r['cycle'],round(r['component_centroid_row_voxel'],3),round(r['relative_row_displacement_mm_from_cycle1'],3),round(float(n),3))
print(f"first_to_last_estimated_mm={pos[-1]:.4f} nominal_mm={nom[-1]:.4f} outputs={OUT} elapsed_sec={time.perf_counter()-t0:.4f}")
print('MOTION_TRACK_ESTIMATE=PASS (coarse 2D track only)')
