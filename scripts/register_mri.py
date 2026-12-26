"""Optional FSL registration stage; never deletes a dataset or overwrites inputs."""
import argparse,json,subprocess,tempfile,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--reference',required=True,help='User-supplied MNI152 reference')
    p.add_argument('--output',required=True)
    p.add_argument('--execute',action='store_true',help='Otherwise only print commands')
    a=p.parse_args();src=Path(a.input).resolve();ref=Path(a.reference).resolve();dest=Path(a.output).resolve()
    if not src.is_file() or not ref.is_file():raise FileNotFoundError('Input/reference missing')
    matrix=Path(str(dest)+'.mat');record=Path(str(dest)+'.json')
    if dest in [src,ref] or any(p.exists() for p in [dest,matrix,record]):raise FileExistsError('Use new output/sidecar paths; source/reference are read-only')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='mri_registration_',dir=dest.parent) as directory:
        oriented=Path(directory)/'oriented.nii.gz';registered=Path(directory)/'registered.nii.gz';transform=Path(directory)/'registration.mat'
        commands=[['fslreorient2std',str(src),str(oriented)],['flirt','-in',str(oriented),'-ref',str(ref),'-out',str(registered),'-omat',str(transform),'-bins','256','-cost','corratio','-searchrx','-90','90','-searchry','-90','90','-searchrz','-90','90','-dof','12','-interp','spline']]
        print(json.dumps(dict(commands=commands,executed=a.execute,scope='Registration stage only; preceding denoising/skull-stripping provenance is not established here'),indent=2))
        if a.execute:
            for command in commands:subprocess.run(command,check=True)
            import nibabel as nib,numpy as np
            img=nib.load(registered);template=nib.load(ref)
            if img.shape!=template.shape or not np.allclose(img.affine,template.affine):raise ValueError('Registration output grid differs from reference')
            registered.replace(dest)
            transform.replace(matrix)
            record.write_text(json.dumps(dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),commands=commands,output_affine=img.affine.tolist(),output_shape=list(img.shape),scope='Registration only; no verified denoising/skull-stripping stage'),indent=2)+'\n')


if __name__=='__main__':main()
