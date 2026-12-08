from pathlib import Path
import scipy.io as sio
import csv
root=Path(r'F:\ylm\3DGS_Reconstruction\dynamic_xray\data\raw')
for path in sorted(root.glob('*.mat')):
    print(f'FILE {path.name}')
    try:
        for name, shape, dtype in sio.whosmat(path):
            print(f'  {name}: shape={shape}, dtype={dtype}')
        data=sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        for key,val in data.items():
            if key.startswith('__'): continue
            print(f'  VALUE {key}: type={type(val).__name__}, shape={getattr(val,"shape",None)}')
            if hasattr(val,'_fieldnames'):
                print(f'    fields={val._fieldnames}')
                for field in val._fieldnames:
                    fv=getattr(val,field)
                    print(f'    {field}: {type(fv).__name__} shape={getattr(fv,"shape",None)} value={str(fv)[:300] if getattr(fv,"size",1)<=20 else "<array>"}')
    except Exception as e:
        print(f'ERROR {type(e).__name__}: {e}')
print('GEOMETRIES CSV')
with (root/'stempo_data_geometries.csv').open(newline='',encoding='utf-8-sig') as f:
    for row in csv.reader(f): print(row)
