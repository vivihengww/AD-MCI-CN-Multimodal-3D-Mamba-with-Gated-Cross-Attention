"""Subject separation and immutable outer-test membership checks."""
import csv
import hashlib
from pathlib import Path
import numpy as np

KEYS = ("train_idx", "val_idx", "test_idx")


def load_split(path, rows):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(KEYS):
            raise ValueError("Split must contain exactly train_idx, val_idx and test_idx")
        parts = {k: saved[k].copy() for k in KEYS}
    n = len(rows)
    if any(v.ndim != 1 or v.dtype.kind not in 'iu' for v in parts.values()):
        raise ValueError("Split arrays must be one-dimensional integer indices")
    all_indices = np.concatenate(list(parts.values()))
    if len(all_indices) != n or not np.array_equal(np.sort(all_indices), np.arange(n)):
        raise ValueError("Partitions must cover each row exactly once, without overlap")
    subjects = [{rows[int(i)]["subject_id"] for i in parts[k]} for k in KEYS]
    if any(subjects[i] & subjects[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Subject leakage between train, validation and test")
    return parts


def verify_archived_order(rows, order_csv):
    expected = list(csv.DictReader(Path(order_csv).open()))
    if len(rows) != len(expected):
        raise ValueError("Row count differs from archived cohort")
    for i, (row, saved) in enumerate(zip(rows, expected)):
        fingerprint = hashlib.sha256(Path(row['image_path']).name.encode('utf-8')).hexdigest()
        if int(saved['index']) != i or fingerprint != saved['basename_sha256']:
            raise ValueError(f"Archived row-order mismatch at row {i}; do not apply saved split indices")


def create_group_splits(rows, classes, output, n_outer=10, n_inner=10, seed=42):
    from sklearn.model_selection import StratifiedGroupKFold
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    y = np.array([classes.index(r['label']) for r in rows])
    groups = np.array([r['subject_id'] for r in rows])
    indices = np.arange(len(rows))
    outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    for fold, (trainval, test) in enumerate(outer.split(indices, y, groups), 1):
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        train_local, val_local = next(inner.split(trainval, y[trainval], groups[trainval]))
        dest = output / f"fold{fold}_indices.npz"
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite {dest}")
        np.savez(dest, train_idx=trainval[train_local], val_idx=trainval[val_local], test_idx=test)
        load_split(dest, rows)

