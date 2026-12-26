"""Dataset adapter for a privately held, ordered JSON manifest."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .preprocessing import load_preprocessed, training_augmentation


def read_manifest(path, classes):
    path = Path(path)
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError("Manifest must be an ordered JSON list")
    for row in rows:
        if not {"sample_id", "subject_id", "image_path", "label", "clinical_sentence"} <= row.keys():
            raise ValueError("A manifest row is missing required fields")
        if row["label"] not in classes or not isinstance(row["clinical_sentence"], str):
            raise ValueError("Invalid diagnosis or clinical sentence")
        row["image_path"] = str((path.parent / row["image_path"]).resolve()) if not Path(row["image_path"]).is_absolute() else row["image_path"]
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError("sample_id must be unique for every scan")
    return rows


class MRITDataset(Dataset):
    def __init__(self, rows, indices, classes, training=False, augmentation="source_default"):
        self.rows = rows
        self.indices = list(map(int, indices))
        self.classes = list(classes)
        self.augment = training_augmentation(augmentation if training else "none")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.rows[self.indices[i]]
        image, _ = load_preprocessed(row["image_path"])
        image = self.augment(image)
        if hasattr(image, "as_tensor"):
            image = image.as_tensor()
        return image, row["clinical_sentence"], self.classes.index(row["label"]), row["sample_id"]

