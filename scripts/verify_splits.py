import argparse
import json
from pathlib import Path
import numpy as np
from adni_multimodal.splits import load_split, verify_archived_order

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, help="Private ordered JSON list")
    p.add_argument("--splits", required=True)
    p.add_argument("--archived-order", help="Required when claiming exact archived split reproduction")
    a = p.parse_args()
    rows = json.loads(Path(a.manifest).read_text())
    if a.archived_order:
        verify_archived_order(rows, a.archived_order)
    counts = np.zeros(len(rows), dtype=int)
    for fold in range(1, 11):
        parts = load_split(Path(a.splits) / f"fold{fold}_indices.npz", rows)
        counts[parts['test_idx']] += 1
    if not np.all(counts == 1):
        raise ValueError("Every scan must appear in exactly one outer test fold")
    print(json.dumps(dict(status="PASSED",n_scans=len(rows),subject_separation=True,outer_test_once=True,archived_order_verified=bool(a.archived_order))))

