from pathlib import Path
import csv,json,struct
import numpy as np
from scipy import ndimage
from skimage.measure import label,regionprops,marching_cubes
import trimesh
from trimesh.visual.material import PBRMaterial
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
CYC=ROOT/'outputs'/'seq8x45_cycle_fdk'; OUT=ROOT/'outputs'/'transparent_shell_animation'; OUT.mkdir(parents=True,exist_ok=True)
voxel=1.6/1.348414747
vols=np.stack([np.load(CYC/f'cycle_{i:02d}'/'volume_attenuation.npy') for i in range(1,9)])
mean=vols.mean(0); nz,ny,nx=mean.shape; ex=nx*voxel;ey=ny*voxel;ez=nz*voxel
# Segment the static outer phantom wall in an annulus about its measured cross-section center.
z,y,x=np.ogrid[:nz,:ny,:nx];cy,cx=34.5,35.0;rad=np.sqrt((y-cy)**2+(x-cx)**2)
shell=(mean>.009)&(rad>=26.0)&(rad<=33.5)
shell=ndimage.binary_closing(shell,structure=ndimage.generate_binary_structure(3,1),iterations=1)
lab,n=ndimage.label(shell); counts=np.bincount(lab.ravel());counts[0]=0;shell=lab==int(counts.argmax())
shell_verts,shell_faces,_,_=marching_cubes(shell[::2,::2,::2].astype(np.float32),.5,spacing=(2*voxel,2*voxel,2*voxel))
shell_xyz=shell_verts[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
shell_mesh=trimesh.Trimesh(vertices=shell_xyz,faces=shell_faces,process=False)
shell_mat=PBRMaterial(name='Translucent blue phantom shell',baseColorFactor=[100,185,230,90],metallicFactor=0,roughnessFactor=.85,alphaMode='BLEND',doubleSided=True)
block_mat=PBRMaterial(name='Orange moving internal block',baseColorFactor=[255,95,20,255],metallicFactor=0,roughnessFactor=.7,alphaMode='OPAQUE',doubleSided=True)
shell_mesh.visual=trimesh.visual.TextureVisuals(material=shell_mat)
shell_mesh.export(OUT/'outer_shell_translucent_source.ply')
frames=[];metrics=[]
for cyc,vol in enumerate(vols,1):
 zmid=vol.shape[0]//2; im=vol[zmid]; roi_x0,roi_x1=26,44
 mids=label(im[:,roi_x0:roi_x1]>.01);cand=[]
 for r in regionprops(mids):
  y0,x0,y1,x1=r.bbox;h,w=y1-y0,x1-x0
  if 5<=h<=22 and 5<=w<=18 and 100<=r.area<=300:cand.append(r)
 if not cand: raise RuntimeError(f'cycle {cyc}: no mid-slice block')
 reg=max(cand,key=lambda q:q.area); y0,x0,y1,x1=reg.bbox; cy0,cx0=reg.centroid[0],reg.centroid[1]+roi_x0
 ya=max(0,y0-3);yb=min(ny,y1+3); xa=max(0,roi_x0+x0-3);xb=min(nx,roi_x0+x1+3)
 # Slice-wise components avoid a streak connecting the inner block to shell artifacts far away in z.
 block=np.zeros(vol.shape,bool); picked=[]
 for zi in range(nz):
  local=label(vol[zi,ya:yb,xa:xb]>.01)
  good=[]
  for q in regionprops(local):
   hy,hx=q.bbox[2]-q.bbox[0],q.bbox[3]-q.bbox[1]
   gy,gx=q.centroid[0]+ya,q.centroid[1]+xa
   if 40<=q.area<=300 and 5<=hy<=22 and 5<=hx<=18 and np.hypot(gy-cy0,gx-cx0)<=4.0:
    good.append(q)
  if good:
   q=min(good,key=lambda q:np.hypot(q.centroid[0]+ya-cy0,q.centroid[1]+xa-cx0))
   block[zi,ya:yb,xa:xb]|=(local==q.label)
   picked.append(zi)
 if len(picked)<8:raise RuntimeError(f'cycle {cyc}: only {len(picked)} axial slices selected')
 verts,faces,_,_=marching_cubes(block.astype(np.float32),.5,spacing=(voxel,voxel,voxel))
 xyz=verts[:,[2,1,0]]+np.array([-ex/2,-ey/2,-ez/2])
 block_mesh=trimesh.Trimesh(vertices=xyz,faces=faces,process=False)
 block_mesh.visual=trimesh.visual.TextureVisuals(material=block_mat)
 block_mesh.export(OUT/f'inner_block_refined_cycle_{cyc:02d}.stl')
 block_mesh.export(OUT/f'inner_block_refined_cycle_{cyc:02d}.ply')
 scene=trimesh.Scene()
 scene.add_geometry(shell_mesh.copy(),node_name='translucent_outer_shell',geom_name='shell')
 scene.add_geometry(block_mesh.copy(),node_name='moving_internal_block',geom_name='block')
 (OUT/f'stempo_cycle_{cyc:02d}_shell_and_block.glb').write_bytes(trimesh.exchange.gltf.export_glb(scene))
 # Fixed orthographic-like camera/limits show the object motion without re-centering each frame.
 fig=plt.figure(figsize=(7.2,6.2),dpi=110);ax=fig.add_subplot(111,projection='3d')
 ax.add_collection3d(Poly3DCollection(shell_mesh.vertices[shell_mesh.faces],facecolor=(.30,.63,.84,.22),edgecolor='none',linewidth=0))
 ax.add_collection3d(Poly3DCollection(block_mesh.vertices[block_mesh.faces],facecolor=(1,.24,.04,.98),edgecolor=(.25,.06,.02,.30),linewidth=.025))
 ax.set_xlim(-ex/2,ex/2);ax.set_ylim(-ey/2,ey/2);ax.set_zlim(-ez/2,ez/2);ax.set_box_aspect((1,1,1.05));ax.view_init(elev=22,azim=-58);ax.set_axis_off()
 ax.set_title(f'STEMPO offline FDK | cycle {cyc}/8\nblue translucent shell · orange internal block',pad=12)
 fig.tight_layout(pad=.2);fp=OUT/f'_refined_frame_{cyc:02d}.png';fig.savefig(fp,facecolor='white');plt.close(fig)
 frames.append(Image.open(fp).convert('P',palette=Image.Palette.ADAPTIVE))
 metrics.append({'cycle':cyc,'selected_axial_slices':[int(picked[0]),int(picked[-1])],'selected_slice_count':len(picked),'block_voxels':int(block.sum()),'mesh_vertices':len(xyz),'mesh_faces':len(faces),'classification':'slice-wise ROI threshold visualization; no ground-truth accuracy claim'})
frames[0].save(OUT/'stempo_internal_motion_3d.gif',save_all=True,append_images=frames[1:],duration=850,loop=0,optimize=False)
for fp in OUT.glob('_refined_frame_*.png'):fp.unlink()
glb=(OUT/'stempo_cycle_04_shell_and_block.glb').read_bytes();jl=struct.unpack_from('<I',glb,12)[0];j=json.loads(glb[20:20+jl].decode('utf-8').rstrip('\0 '))
summary={'shell_method':'mean of eight FDK volumes; attenuation threshold 0.009; radial band 26.0–33.5 voxels about center (y=34.5,x=35.0); downsampled 2x for mesh','shell_voxels':int(shell.sum()),'shell_faces':int(len(shell_faces)),'glb_shell_alpha_mode':j['materials'][0].get('alphaMode'),'glb_shell_rgba':j['materials'][0]['pbrMetallicRoughness']['baseColorFactor'],'block_method':'per-slice 2D connected component around the moving-block center detected in the middle axial slice; threshold >0.01; selects 40–300 voxel components near tracked center','cycles':metrics,'gif':'stempo_internal_motion_3d.gif','interactive_model':'stempo_cycle_04_shell_and_block.glb','caveat':'Visualization from coarse b32 offline FDK; shell is an annular ROI approximation and the internal block can contain streak artifacts, especially at boundary cycles. GIF plays completed reconstructions; not live reconstruction.'}
(OUT/'refined_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('REFINED_TRANSPARENT_SHELL_ANIMATION=PASS')
for m in metrics:print(f"cycle={m['cycle']} z={m['selected_axial_slices']} slices={m['selected_slice_count']} voxels={m['block_voxels']} faces={m['mesh_faces']}")
print('glb shell material:',j['materials'][0])
print('outputs=',OUT)
