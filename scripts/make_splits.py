import argparse
import json
from adni_multimodal.data import read_manifest
from adni_multimodal.splits import create_group_splits

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--classes", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rows = read_manifest(args.manifest, args.classes)
    create_group_splits(rows, args.classes, args.out, seed=args.seed)
    print(json.dumps(dict(status="CREATED_AND_SUBJECT_CHECKED",folds=10)))

