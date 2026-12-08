from pathlib import Path
import csv, json
import numpy as np
from scipy import ndimage
from skimage.measure import label, regionprops, marching_cubes
import trimesh
from trimesh.visual.material import PBRMaterial
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
SRC=ROOT/'outputs'/'seq8x45_cycle_fdk'
OUT=ROOT/'outputs'/'real_fdk_transparent_overlay'
OUT.mkdir(parents=True,exist_ok=True)
voxel=1.6/1.348414747
vols=[np.load(SRC/f'cycle_{i:02d}'/'volume_attenuation.npy') for i in range(1,9)]
mean=np.mean(vols,axis=0)
nz,ny,nx=mean.shape; ex,ey,ez=nx*voxel,ny*voxel,nz*voxel
# Extract the stationary shell from attenuation values in an annular ROI of the measured FDK volume.
z,y,x=np.ogrid[:nz,:ny,:nx]; rad=np.sqrt((y-34.5)**2+(x-35.0)**2)
shell=(mean>.009)&(rad>=26.0)&(rad<=33.5)
shell=ndimage.binary_closing(shell,structure=ndimage.generate_binary_structure(3,1),iterations=1)
lab,n=ndimage.label(shell); counts=np.bincount(lab.ravel()); counts[0]=0
if counts.max()==0: raise RuntimeError('No outer shell voxels selected from FDK volumes')
shell=lab==int(counts.argmax())
sv,sf,_,_=marching_cubes(shell[::2,::2,::2].astype(np.float32),.5,spacing=(2*voxel,2*voxel,2*voxel))
sxyz=sv[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
shell_mesh=trimesh.Trimesh(vertices=sxyz,faces=sf,process=False)
shell_mat=PBRMaterial(name='FDK-derived translucent shell',baseColorFactor=[75,170,225,68],metallicFactor=0,roughnessFactor=.9,alphaMode='BLEND',doubleSided=True)
shell_mesh.visual=trimesh.visual.TextureVisuals(material=shell_mat)
shell_mesh.export(OUT/'outer_shell_from_fdk_mean.ply')
shell_mesh.export(OUT/'outer_shell_from_fdk_mean.stl')
block_mat=PBRMaterial(name='FDK-derived internal attenuation component',baseColorFactor=[255,105,20,255],metallicFactor=0,roughnessFactor=.75,alphaMode='OPAQUE',doubleSided=True)
metrics=[]; frames=[]
for ci,vol in enumerate(vols,1):
    zmid=vol.shape[0]//2; rx0,rx1=26,44
    mid_labels=label(vol[zmid,:,rx0:rx1]>.01)
    seeds=[]
    for q in regionprops(mid_labels):
        y0,x0,y1,x1=q.bbox; h,w=y1-y0,x1-x0
        if 100<=q.area<=350 and 5<=h<=22 and 5<=w<=18: seeds.append(q)
    if not seeds: raise RuntimeError(f'cycle {ci}: no internal component seed in central axial slice')
    seed=max(seeds,key=lambda q:q.area); cy,cx=seed.centroid[0],seed.centroid[1]+rx0
    block=np.zeros(vol.shape,dtype=bool); picked=[]
    # Slice-wise component extraction directly from this cycle's reconstructed attenuation volume.
    # A narrow x ROI and proximity to the measured middle-slice component reject shell/streak components.
    for zi in range(nz):
        labs=label(vol[zi,:,rx0:rx1]>.01)
        candidates=[]
        for q in regionprops(labs):
            y0,x0,y1,x1=q.bbox; h,w=y1-y0,x1-x0
            gy,gx=q.centroid[0],q.centroid[1]+rx0
            d=float(np.hypot(gy-cy,gx-cx))
            if q.area>=10 and 3<=h<=30 and 3<=w<=18 and d<=6.0:
                candidates.append((d,q))
        if candidates:
            _,q=min(candidates,key=lambda pair:pair[0])
            block[zi,:,rx0:rx1] |= (labs==q.label)
            picked.append(zi)
    if len(picked)<10: raise RuntimeError(f'cycle {ci}: only {len(picked)} axial slices selected')
    # Keep only the 3D connected component attached to the real central-slice seed.
    cc,ncc=ndimage.label(block,structure=np.ones((3,3,3),dtype=bool))
    sy,sx=int(round(cy)),int(round(cx))-rx0
    seed_id=int(cc[zmid,sy,rx0+sx]) if 0<=sy<ny and 0<=rx0+sx<nx else 0
    if seed_id==0:
        counts=np.bincount(cc.ravel()); counts[0]=0; seed_id=int(counts.argmax())
    block=(cc==seed_id)
    picked=np.flatnonzero(block.any(axis=(1,2))).tolist()
    bv,bf,_,_=marching_cubes(block.astype(np.float32),.5,spacing=(voxel,voxel,voxel))
    bxyz=bv[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
    block_mesh=trimesh.Trimesh(vertices=bxyz,faces=bf,process=False)
    block_mesh.visual=trimesh.visual.TextureVisuals(material=block_mat)
    block_mesh.export(OUT/f'internal_component_cycle_{ci:02d}.ply')
    block_mesh.export(OUT/f'internal_component_cycle_{ci:02d}.stl')
    scene=trimesh.Scene()
    scene.add_geometry(shell_mesh.copy(),node_name='outer_shell_segmented_from_FDK',geom_name='outer_shell')
    scene.add_geometry(block_mesh.copy(),node_name='inner_component_segmented_from_cycle_FDK',geom_name='inner_component')
    (OUT/f'real_fdk_cycle_{ci:02d}_transparent_overlay.glb').write_bytes(trimesh.exchange.gltf.export_glb(scene))
    # Reproducible static view: translucent FDK-derived shell and opaque FDK-derived internal mesh.
    fig=plt.figure(figsize=(7.2,6.2),dpi=110); ax=fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Poly3DCollection(shell_mesh.vertices[shell_mesh.faces],facecolor=(.20,.58,.82,.18),edgecolor='none',linewidth=0))
    ax.add_collection3d(Poly3DCollection(block_mesh.vertices[block_mesh.faces],facecolor=(1,.31,.06,.98),edgecolor=(.25,.06,.02,.22),linewidth=.025))
    ax.set_xlim(-ex/2,ex/2);ax.set_ylim(-ey/2,ey/2);ax.set_zlim(-ez/2,ez/2);ax.set_box_aspect((1,1,1.05));ax.view_init(elev=22,azim=-58);ax.set_axis_off()
    ax.set_title(f'FDK-derived segmentation | cycle {ci}/8\ntranslucent shell · orange internal component',pad=12)
    fig.tight_layout(pad=.2);fp=OUT/f'_frame_{ci:02d}.png';fig.savefig(fp,facecolor='white');plt.close(fig)
    frames.append(Image.open(fp).convert('P',palette=Image.Palette.ADAPTIVE))
    metrics.append({'cycle':ci,'mid_slice_seed_voxels':int(seed.area),'selected_axial_slices':[int(picked[0]),int(picked[-1])], 'selected_slice_count':len(picked),'internal_component_voxels':int(block.sum()),'mesh_vertices':int(len(bv)),'mesh_faces':int(len(bf)),'attenuation_threshold':.01,'classification':'threshold/ROI segmentation from real FDK volume; visualization only, not ground truth geometry'})
frames[0].save(OUT/'real_fdk_internal_motion_3d.gif',save_all=True,append_images=frames[1:],duration=850,loop=0,optimize=False)
for p in OUT.glob('_frame_*.png'): p.unlink()
manifest={'source_volumes':'outputs/seq8x45_cycle_fdk/cycle_XX/volume_attenuation.npy','shell_extraction':'mean of eight real per-cycle FDK volumes; attenuation >0.009 within radial band 26.0-33.5 voxels around (y=34.5,x=35.0); binary closing and largest connected component; mesh downsampled 2x','inner_component_extraction':'each real per-cycle FDK volume; threshold >0.01 within x voxel ROI [26,44); select per-slice connected components near the central-slice seed centroid, area >=10 voxels, bbox 3..30 by 3..18, centroid distance <=6 voxels','voxel_pitch_mm':voxel,'shell_voxels':int(shell.sum()),'shell_mesh_faces':int(len(sf)),'cycles':metrics,'gif':'real_fdk_internal_motion_3d.gif','interactive_models':'real_fdk_cycle_01_transparent_overlay.glb through cycle_08','caveat':'Both displayed components are extracted from FDK attenuation data, not analytic phantom meshes. Thresholds and spatial ROIs are visualization segmentation choices; coarse b32 reconstruction artifacts and partial volume can affect boundaries. GIF is offline playback after reconstruction.'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(OUT/'README.txt').write_text('Real FDK transparent overlay\n\nThe blue shell and orange inner component are both segmented from the saved real per-cycle FDK attenuation volumes. No nominal-size cylinder or cuboid is used in the overlay. The outer shell is segmented from the mean of 8 FDK volumes in an annular ROI; the inner component is segmented independently for each cycle. See manifest.json for exact thresholds and caveats.\n\nOpen real_fdk_cycle_04_transparent_overlay.glb in Blender, MeshLab, or another GLB viewer. The cycle 01-08 files show each reconstructed state. The GIF is a post-hoc animation of offline FDK reconstructions, not live reconstruction. STL files do not preserve transparency; use GLB for the layered view.\n',encoding='utf-8')
print('REAL_FDK_TRANSPARENT_OVERLAY=PASS')
for m in metrics: print(f"cycle={m['cycle']} slices={m['selected_slice_count']} z={m['selected_axial_slices']} voxels={m['internal_component_voxels']} faces={m['mesh_faces']}")
print('shell_voxels=',int(shell.sum()),'shell_faces=',len(sf),'outputs=',OUT)
