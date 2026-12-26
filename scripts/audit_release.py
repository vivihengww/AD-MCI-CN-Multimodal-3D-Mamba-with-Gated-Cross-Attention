"""Check the export directory contains code/splits, not private study assets."""
import csv,json,re,hashlib
from pathlib import Path
import numpy as np


def audit(root):
    root=Path(root);issues=[];files=[]
    banned=('.nii','.nii.gz','.dcm','.mgz','.pt','.pth','.ckpt','.bin','.safetensors','.sqlite','.pem')
    sensitive=re.compile(r'/Users/|/root/|root@|connect\.[a-z]+\.seetacloud\.com|\d{3}_S_\d{4}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----')
    for p in sorted(root.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(root)
        if '__pycache__' in rel.parts or p.suffix=='.pyc':issues.append(str(rel)+': compiled cache')
        if p.name.endswith(banned):issues.append(str(rel)+': excluded data/checkpoint extension')
        if p.suffix=='.npz':
            if rel.parts[0]!='splits':issues.append(str(rel)+': array outside approved split directory')
            with np.load(p,allow_pickle=False) as z:
                if set(z.files)!={'train_idx','val_idx','test_idx'} or any(z[k].dtype.kind not in 'iu' or z[k].ndim!=1 for k in z.files):issues.append(str(rel)+': non-index array payload')
        elif p.suffix in ['.py','.md','.json','.toml','.txt','.yml'] or p.name=='.gitignore':
            # The scanner's literal patterns are rules, not leaked file content.
            if p.name!='audit_release.py' and sensitive.search(p.read_text()):issues.append(str(rel)+': raw identifier, machine path or access material')
        elif p.suffix=='.csv':
            rows=list(csv.DictReader(p.open()))
            if p.name!='sample_order_sha256.csv' or not rows or set(rows[0])!={'index','basename_sha256'} or any(not re.fullmatch('[0-9a-f]{64}',r['basename_sha256']) for r in rows):issues.append(str(rel)+': unexpected record-bearing CSV')
            elif [int(r['index']) for r in rows]!=list(range(len(rows))) or len({r['basename_sha256'] for r in rows})!=len(rows):issues.append(str(rel)+': invalid or duplicated ordering entries')
        # Still scan the saved audit, but exclude it from its own hash manifest.
        if rel != Path('docs/release_audit.json'):
            files.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return dict(status='PASSED' if not issues else 'FAILED',issues=issues,n_files=len(files),total_bytes=sum(x['bytes'] for x in files),manifest_excludes=['docs/release_audit.json'],files=files)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];report=audit(root)
    print(json.dumps(report,indent=2))
    if report['issues']:raise SystemExit(1)
