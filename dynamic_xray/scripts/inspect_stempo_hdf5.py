from pathlib import Path
import h5py
ROOT=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\data\raw')
def show(name,obj):
    attrs={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in obj.attrs.items()}
    print(f'{name}: {type(obj).__name__} shape={getattr(obj,"shape",None)} dtype={getattr(obj,"dtype",None)} attrs={attrs}')
for p in sorted(ROOT.glob('*.mat')):
    print('\nFILE',p.name)
    try:
        with h5py.File(p,'r') as f:
            for k,v in f.items(): show('/'+k,v)
            f.visititems(lambda n,o: show('/'+n,o))
    except Exception as e: print('ERROR',type(e).__name__,e)
