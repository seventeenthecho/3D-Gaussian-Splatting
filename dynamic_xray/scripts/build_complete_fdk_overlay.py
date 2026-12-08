from pathlib import Path
import json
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
OUT=ROOT/'outputs'/'complete_fdk_overlay'
OUT.mkdir(parents=True,exist_ok=True)
voxel=1.6/1.348414747
vols=[np.load(SRC/f'cycle_{i:02d}'/'volume_attenuation.npy') for i in range(1,9)]
mean=np.mean(vols,axis=0)
nz,ny,nx=mean.shape; ex,ey,ez=nx*voxel,ny*voxel,nz*voxel

def mesh_from_mask(mask, step=1):
    if step==1:
        vv,ff,_,_=marching_cubes(mask.astype(np.float32),.5,spacing=(voxel,voxel,voxel))
    else:
        vv,ff,_,_=marching_cubes(mask[::step,::step,::step].astype(np.float32),.5,spacing=(step*voxel,step*voxel,step*voxel))
    xyz=vv[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
    return trimesh.Trimesh(vertices=xyz,faces=ff,process=False)

# Data-derived outer pipe wall: thresholded mean FDK attenuation inside the measured pipe annulus.
z,y,x=np.ogrid[:nz,:ny,:nx];rad=np.sqrt((y-34.5)**2+(x-35.0)**2)
shell=(mean>.009)&(rad>=26.0)&(rad<=33.5)
shell=ndimage.binary_closing(shell,structure=ndimage.generate_binary_structure(3,1),iterations=1)
lab,n=ndimage.label(shell);cnt=np.bincount(lab.ravel());cnt[0]=0
if cnt.max()==0: raise RuntimeError('outer shell segmentation empty')
shell=lab==int(cnt.argmax())
shell_mesh=mesh_from_mask(shell,step=2)
shell_mat=PBRMaterial(name='Transparent outer wall extracted from FDK',baseColorFactor=[70,165,225,34],metallicFactor=0,roughnessFactor=.9,alphaMode='BLEND',doubleSided=True)
shell_mesh.visual=trimesh.visual.TextureVisuals(material=shell_mat)
shell_mesh.export(OUT/'outer_shell_FDK_translucent.ply')
shell_mesh.export(OUT/'outer_shell_FDK.stl')

# Static cutout object, present in all states: connected threshold component in its documented location.
static_roi=np.zeros(mean.shape,dtype=bool)
static_roi[27:45,8:63,45:58]=True
static_mask=(mean>.025)&static_roi
lab,n=ndimage.label(static_mask,structure=np.ones((3,3,3),dtype=bool));cnt=np.bincount(lab.ravel());cnt[0]=0
if cnt.max()==0: raise RuntimeError('static interior structure segmentation empty')
static_mask=lab==int(cnt.argmax())
static_mesh=mesh_from_mask(static_mask)
static_mat=PBRMaterial(name='Static inner cutout structure extracted from mean FDK',baseColorFactor=[70,210,120,255],metallicFactor=0,roughnessFactor=.75,alphaMode='OPAQUE',doubleSided=True)
static_mesh.visual=trimesh.visual.TextureVisuals(material=static_mat)
static_mesh.export(OUT/'static_inner_structure_FDK.ply')
static_mesh.export(OUT/'static_inner_structure_FDK.stl')

# Cutaway alternative: remove one half of the segmented pipe voxels, so visibility does not depend on alpha support.
cut_mask=shell.copy();cut_mask[:,:,:nx//2]=False
cut_mesh=mesh_from_mask(cut_mask,step=2)
cut_mat=PBRMaterial(name='FDK outer wall cutaway',baseColorFactor=[70,165,225,255],metallicFactor=0,roughnessFactor=.9,alphaMode='OPAQUE',doubleSided=True)
cut_mesh.visual=trimesh.visual.TextureVisuals(material=cut_mat)

block_mat=PBRMaterial(name='Moving internal block extracted from each FDK cycle',baseColorFactor=[255,105,20,255],metallicFactor=0,roughnessFactor=.75,alphaMode='OPAQUE',doubleSided=True)
frames=[];metrics=[]
for ci,vol in enumerate(vols,1):
    zmid=vol.shape[0]//2;rx0,rx1=26,44
    mids=label(vol[zmid,:,rx0:rx1]>.01)
    seeds=[q for q in regionprops(mids) if 100<=q.area<=350 and 5<=q.bbox[2]-q.bbox[0]<=22 and 5<=q.bbox[3]-q.bbox[1]<=18]
    if not seeds: raise RuntimeError(f'cycle {ci}: dynamic block seed not found')
    seed=max(seeds,key=lambda q:q.area); cy,cx=seed.centroid[0],seed.centroid[1]+rx0
    block=np.zeros(vol.shape,bool); picked=[]
    for zi in range(nz):
        labs=label(vol[zi,:,rx0:rx1]>.01); candidates=[]
        for q in regionprops(labs):
            y0,x0,y1,x1=q.bbox;h,w=y1-y0,x1-x0;gy,gx=q.centroid[0],q.centroid[1]+rx0;d=float(np.hypot(gy-cy,gx-cx))
            if q.area>=10 and 3<=h<=30 and 3<=w<=18 and d<=6.0:candidates.append((d,q))
        if candidates:
            _,q=min(candidates,key=lambda pair:pair[0]);block[zi,:,rx0:rx1]|=(labs==q.label);picked.append(zi)
    cc,ncc=ndimage.label(block,structure=np.ones((3,3,3),dtype=bool))
    sy,sx=int(round(cy)),int(round(cx))
    seed_id=int(cc[zmid,sy,sx]) if 0<=sy<ny and 0<=sx<nx else 0
    if seed_id==0:
        cnt=np.bincount(cc.ravel());cnt[0]=0;seed_id=int(cnt.argmax())
    block=cc==seed_id
    if int(block.sum())<100:raise RuntimeError(f'cycle {ci}: extracted block too small')
    block_mesh=mesh_from_mask(block)
    block_mesh.visual=trimesh.visual.TextureVisuals(material=block_mat)
    block_mesh.export(OUT/f'moving_block_FDK_cycle_{ci:02d}.ply')
    block_mesh.export(OUT/f'moving_block_FDK_cycle_{ci:02d}.stl')
    for cut,sh_mesh,suffix in [(False,shell_mesh,'transparent'),(True,cut_mesh,'cutaway')]:
        scene=trimesh.Scene()
        scene.add_geometry(sh_mesh.copy(),node_name='outer_shell_from_FDK')
        scene.add_geometry(static_mesh.copy(),node_name='static_cutout_structure_from_FDK_mean')
        scene.add_geometry(block_mesh.copy(),node_name=f'moving_block_from_FDK_cycle_{ci:02d}')
        (OUT/f'cycle_{ci:02d}_{suffix}.glb').write_bytes(trimesh.exchange.gltf.export_glb(scene))
    fig=plt.figure(figsize=(7.4,6.5),dpi=110);ax=fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Poly3DCollection(shell_mesh.vertices[shell_mesh.faces],facecolor=(.19,.54,.80,.09),edgecolor='none',linewidth=0))
    ax.add_collection3d(Poly3DCollection(static_mesh.vertices[static_mesh.faces],facecolor=(.08,.72,.32,.98),edgecolor='none',linewidth=0))
    ax.add_collection3d(Poly3DCollection(block_mesh.vertices[block_mesh.faces],facecolor=(1,.30,.04,.98),edgecolor=(.25,.06,.02,.20),linewidth=.02))
    ax.set_xlim(-ex/2,ex/2);ax.set_ylim(-ey/2,ey/2);ax.set_zlim(-ez/2,ez/2);ax.set_box_aspect((1,1,1.05));ax.view_init(elev=22,azim=-58);ax.set_axis_off()
    ax.set_title(f'Actual FDK components | cycle {ci}/8\nblue shell · green static insert · orange moving block',pad=12)
    fig.tight_layout(pad=.2);fp=OUT/f'_frame_{ci:02d}.png';fig.savefig(fp,facecolor='white');plt.close(fig)
    frames.append(Image.open(fp).convert('P',palette=Image.Palette.ADAPTIVE))
    metrics.append({'cycle':ci,'block_voxels':int(block.sum()),'block_faces':int(len(block_mesh.faces)),'block_z_range':[int(np.where(block.any(axis=(1,2)))[0].min()),int(np.where(block.any(axis=(1,2)))[0].max())]})
frames[0].save(OUT/'all_three_FDK_components.gif',save_all=True,append_images=frames[1:],duration=850,loop=0,optimize=False)
for p in OUT.glob('_frame_*.png'):p.unlink()
manifest={'source':'outputs/seq8x45_cycle_fdk/cycle_XX/volume_attenuation.npy','components':{'shell':'mean FDK volume, attenuation >0.009 within radial band 26-33.5 voxels around (y=34.5,x=35); actual segmented shell mesh; GLB BLEND alpha 34/255','static_inner_structure':'mean FDK volume; attenuation >0.025 in ROI z[27:45],y[8:63],x[45:58], 26-connected largest component; ROI guided by visible stable cutout structure','moving_block':'per-cycle FDK volume; attenuation >0.01; slice components near central-slice seed in x[26:44], then 26-connected component attached to seed','voxel_pitch_mm':voxel},'static_voxels':int(static_mask.sum()),'static_mesh_faces':int(len(static_mesh.faces)),'shell_voxels':int(shell.sum()),'shell_mesh_faces':int(len(shell_mesh.faces)),'cycles':metrics,'viewer_files':'cycle_XX_transparent.glb uses alpha shell; cycle_XX_cutaway.glb removes half of the FDK-derived shell so internals remain visible without transparency support. Green=static cutout insert; orange=moving block.','caveat':'All parts are segmented from actual FDK attenuation volumes. Thresholding/ROIs are for visualization, not validated physical boundaries; b32 FDK artifacts remain. The animation is offline playback.'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(OUT/'README.txt').write_text('Three-part FDK-derived overlay\n\nGreen is the static inner insert with cutouts, segmented from the mean of the eight real FDK volumes. Orange is the per-cycle moving block, segmented from each real FDK volume. Blue is the real FDK-derived pipe wall. No analytic cube or cylinder is used.\n\nOpen cycle_04_cutaway.glb for a viewer-independent half-shell cutaway, or cycle_04_transparent.glb in a material-aware viewer (Blender Material Preview/Rendered). STL does not store transparency. Animation: all_three_FDK_components.gif.\n\nSegmentation is threshold/ROI guided and intended for inspection; it is not a validated ground-truth surface.\n',encoding='utf-8')
print('COMPLETE_FDK_OVERLAY=PASS')
print('static_voxels=',int(static_mask.sum()),'static_faces=',len(static_mesh.faces),'shell_voxels=',int(shell.sum()),'shell_faces=',len(shell_mesh.faces))
for m in metrics:print(f"cycle={m['cycle']} block_voxels={m['block_voxels']} z={m['block_z_range']} faces={m['block_faces']}")
print('outputs=',OUT)
