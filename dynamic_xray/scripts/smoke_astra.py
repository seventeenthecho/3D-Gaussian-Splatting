import sys, time
import astra
import numpy as np
import scipy
import torch
print(f'python={sys.version.split()[0]} astra={astra.__version__} numpy={np.__version__} scipy={scipy.__version__} torch={torch.__version__} torch_cuda={torch.version.cuda} torch_cuda_available={torch.cuda.is_available()}', flush=True)
if not torch.cuda.is_available():
    raise RuntimeError('Torch CUDA unavailable; stopping before reconstruction')
vol_geom = astra.create_vol_geom(16, 16, 16)
angles = np.linspace(0, 2*np.pi, 32, endpoint=False, dtype=np.float32)
proj_geom = astra.create_proj_geom('cone', 1.0, 1.0, 24, 24, angles, 50.0, 50.0)
volume = np.zeros((16, 16, 16), dtype=np.float32)
volume[4:12, 4:12, 4:12] = 1.0
ids = []
t0 = time.perf_counter()
try:
    sino_id, sino = astra.create_sino3d_gpu(volume, proj_geom, vol_geom)
    ids.append(('data3d', sino_id))
    print(f'forward_projection_shape={sino.shape}', flush=True)
    rec_id = astra.data3d.create('-vol', vol_geom)
    ids.append(('data3d', rec_id))
    cfg = astra.astra_dict('FDK_CUDA')
    cfg['ProjectionDataId'] = sino_id
    cfg['ReconstructionDataId'] = rec_id
    aid = astra.algorithm.create(cfg)
    ids.append(('algorithm', aid))
    astra.algorithm.run(aid)
    rec = astra.data3d.get(rec_id)
    print(f'fdk_shape={rec.shape} min={float(rec.min()):.6g} max={float(rec.max()):.6g} elapsed_sec={time.perf_counter()-t0:.4f}', flush=True)
finally:
    for kind, obj_id in reversed(ids):
        try:
            (astra.algorithm.delete if kind == 'algorithm' else astra.data3d.delete)(obj_id)
        except Exception:
            pass
    astra.clear()
print('ASTRA_CUDA_SMOKE=PASS', flush=True)
