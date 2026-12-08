from pathlib import Path
import csv,json,struct
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes
import trimesh
from trimesh.visual.material import PBRMaterial
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray')
CYC=ROOT/'outputs'/'seq8x45_cycle_fdk';OUT=ROOT/'outputs'/'transparent_shell_animation';OUT.mkdir(parents=True,exist_ok=True)
track=list(csv.DictReader((CYC/'motion_track_estimated_from_fdk.csv').open(encoding='utf-8')))
voxel=1.6/1.348414747
vols=np.stack([np.load(CYC/f'cycle_{i:02d}'/'volume_attenuation.npy') for i in range(1,9)])
mean=vols.mean(0);nz,ny,nx=mean.shape;ex=nx*voxel;ey=ny*voxel;ez=nz*voxel
# Closed semi-transparent phantom shell proxy aligned to the reconstructed center.
# STEMPO describes a PP pipe with nominal 80 mm outer diameter and 56 mm height.
nominal_shell=trimesh.creation.cylinder(radius=40.0,height=56.0,sections=96)
shell_mesh=nominal_shell
shell_mesh.visual=trimesh.visual.TextureVisuals(material=PBRMaterial(name='Translucent blue outer shell including end caps',baseColorFactor=[95,180,230,42],metallicFactor=0,roughnessFactor=.85,alphaMode='BLEND',doubleSided=True))
shell_mesh.export(OUT/'nominal_outer_shell_proxy.stl')
block_material=PBRMaterial(name='Orange moving block position overlay',baseColorFactor=[255,85,15,255],metallicFactor=0,roughnessFactor=.7,alphaMode='OPAQUE',doubleSided=True)
# Published phantom block dimensions; block position is estimated from the reconstructed middle slice.
block_dims_mm=[15.0,15.0,20.0]
z_center_idx=33.0
centers=[]
for row in track:
    centers.append([float(row['component_centroid_col_voxel']),float(row['component_centroid_row_voxel']),z_center_idx])
centers=np.asarray(centers)
frames=[]
for i,(cycle,c) in enumerate(zip(range(1,9),centers)):
    cube=trimesh.creation.box(extents=block_dims_mm)
    cube.apply_translation([c[0]*voxel-ex/2,c[1]*voxel-ey/2,c[2]*voxel-ez/2])
    cube.visual=trimesh.visual.TextureVisuals(material=block_material)
    scene=trimesh.Scene()
    scene.add_geometry(shell_mesh.copy(),node_name='translucent_outer_shell',geom_name='shell')
    scene.add_geometry(cube,node_name='moving_block_position_from_FDK',geom_name='moving_block')
    (OUT/f'stempo_cycle_{cycle:02d}_shell_and_block.glb').write_bytes(trimesh.exchange.gltf.export_glb(scene))
    fig=plt.figure(figsize=(7.2,6.2),dpi=110);ax=fig.add_subplot(111,projection='3d')
    theta=np.linspace(0,2*np.pi,80); zline=np.linspace(-28,28,24)
    th,zz=np.meshgrid(theta,zline); xx=40*np.cos(th); yy=40*np.sin(th)
    ax.plot_surface(xx,yy,zz,color=(.22,.62,.88),alpha=.13,linewidth=0,shade=False,antialiased=False)
    rr,tt=np.meshgrid(np.linspace(0,40,18),theta)
    capx=rr*np.cos(tt);capy=rr*np.sin(tt)
    ax.plot_surface(capx,capy,np.full_like(capx,28.0),color=(.22,.62,.88),alpha=.055,linewidth=0,shade=False,antialiased=False)
    ax.plot_surface(capx,capy,np.full_like(capx,-28.0),color=(.22,.62,.88),alpha=.055,linewidth=0,shade=False,antialiased=False)
    tri=cube.vertices[cube.faces]
    ax.add_collection3d(Poly3DCollection(tri,facecolor=(1,.22,.02,.98),edgecolor=(.25,.06,.02,.55),linewidth=.12))
    # Position trail: cycle centers are shown as small markers on the same physical trajectory.
    path_xyz=np.column_stack([centers[:,0]*voxel-ex/2,centers[:,1]*voxel-ey/2,centers[:,2]*voxel-ez/2])
    ax.plot(path_xyz[:,0],path_xyz[:,1],path_xyz[:,2],color=(.95,.35,.05,.65),linestyle='--',linewidth=1.2)
    ax.scatter(path_xyz[:i+1,0],path_xyz[:i+1,1],path_xyz[:i+1,2],color=(.95,.28,.02,.8),s=13,depthshade=False)
    ax.set_xlim(-ex/2,ex/2);ax.set_ylim(-ey/2,ey/2);ax.set_zlim(-ez/2,ez/2);ax.set_box_aspect((1,1,1.05));ax.view_init(elev=22,azim=-58);ax.set_axis_off()
    ax.set_title(f'STEMPO FDK position overlay | cycle {cycle}/8\ncomplete translucent shell with end caps · orange block · dashed estimated path',pad=12)
    fig.tight_layout(pad=.2);fp=OUT/f'_frame_{cycle:02d}.png';fig.savefig(fp,facecolor='white');plt.close(fig)
    frames.append(Image.open(fp).convert('P',palette=Image.Palette.ADAPTIVE))
    row=track[i]
    row['center_x_voxel']=c[0];row['center_y_voxel']=c[1];row['center_z_voxel']=c[2]
    row['block_nominal_dimensions_mm']='15x15x20';row['position_source']='2D centroid from middle axial FDK slice; z center fixed from central-cycle segmented extent'
with (OUT/'estimated_block_positions.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(track[0]));w.writeheader();w.writerows(track)
frames[0].save(OUT/'stempo_internal_motion_3d.gif',save_all=True,append_images=frames[1:],duration=850,loop=0,optimize=False)
for fp in OUT.glob('_frame_*.png'):fp.unlink()
glb=(OUT/'stempo_cycle_04_shell_and_block.glb').read_bytes();jl=struct.unpack_from('<I',glb,12)[0];j=json.loads(glb[20:20+jl].decode('utf-8').rstrip('\0 '))
summary={'shell_method':'semi-transparent closed cylinder proxy aligned to reconstructed center; nominal STEMPO pipe 80 mm outer diameter x 56 mm height','shell_mesh_faces':int(len(shell_mesh.faces)),'glb_shell_material':j['materials'][0],'block_visualization':'15x15x20 mm nominal STEMPO block proxy; x/y center from tracked threshold component in the reconstructed middle axial slice; z center fixed at 33 voxels from central-cycle block extent','gif':'stempo_internal_motion_3d.gif','interactive_glb':'stempo_cycle_04_shell_and_block.glb (cycle_01 through cycle_08 available)','position_csv':'estimated_block_positions.csv','caveat':'Orange block is a nominal-size pose overlay, not an independently recovered 3D surface. Position is a coarse 2D FDK centroid with fixed z. The blue shell is a nominal-dimension cylinder proxy with end caps. GIF is post-hoc playback of completed offline reconstructions, not live reconstruction.'}
(OUT/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('TRANSLUCENT_SHELL_MOTION_DEMO=PASS')
print('shell_faces=',len(shell_mesh.faces),'shell_alphaMode=',j['materials'][0].get('alphaMode'),'shell_color_rgba=',j['materials'][0]['pbrMetallicRoughness']['baseColorFactor'])
print('cycle1_to8_centroid_shift_mm=',float(np.linalg.norm((centers[-1,:2]-centers[0,:2])*voxel)))
print('outputs=',OUT)
