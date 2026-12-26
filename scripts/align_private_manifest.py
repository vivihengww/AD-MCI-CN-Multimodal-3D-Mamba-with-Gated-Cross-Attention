"""Recover archived row ordering from local filenames without publishing them."""
import argparse,csv,hashlib,json
from pathlib import Path
from adni_multimodal.splits import verify_archived_order

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--order',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args();source=Path(a.manifest).resolve();rows=json.loads(source.read_text());by={}
    for r in rows:
        path=Path(r['image_path']);r['image_path']=str((source.parent/path).resolve()) if not path.is_absolute() else str(path)
        fingerprint=hashlib.sha256(path.name.encode('utf-8')).hexdigest()
        if fingerprint in by:raise ValueError('Duplicate filename fingerprint in local manifest')
        by[fingerprint]=r
    ordered=[]
    for row in csv.DictReader(Path(a.order).open()):
        if int(row['index'])!=len(ordered):raise ValueError('Invalid order table')
        ordered.append(by[row['basename_sha256']])
    verify_archived_order(ordered,a.order)
    out=Path(a.out)
    if out.exists():raise FileExistsError('Refusing to overwrite an existing private manifest')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(ordered,indent=2)+'\n')
