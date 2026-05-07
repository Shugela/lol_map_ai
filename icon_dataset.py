"""
Dataset minimal pour lire les dossiers `data/datasets/<champion>/` produits par
`generate_dataset.py`.

Chaque sample est stocké sous la forme :
- une image `.bmp`
- un label `.txt` contenant `True` ou `False`
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class IconDataset(Dataset):
    def __init__(self, dataset_dir):
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

        # On référence toutes les images du dataset.
        self.image_paths = sorted(self.dataset_dir.glob("*.bmp"))
        if not self.image_paths:
            raise FileNotFoundError(f"No .bmp files found in {self.dataset_dir}")

        # On vérifie qu'à chaque image correspond bien un label texte.
        self.samples = []
        for image_path in self.image_paths:
            label_path = image_path.with_suffix(".txt")
            if not label_path.exists():
                raise FileNotFoundError(f"Missing label file for {image_path.name}: {label_path.name}")
            self.samples.append((image_path, label_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]

        # Lecture de l'image en RGB puis normalisation entre 0 et 1.
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        # PyTorch attend le format [C, H, W] et non [H, W, C].
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)

        # On convertit le texte True/False en 1.0/0.0.
        label_text = label_path.read_text(encoding="utf-8").strip().lower()
        if label_text not in {"true", "false"}:
            raise ValueError(f"Invalid label in {label_path}: {label_text}")

        label_value = 1.0 if label_text == "true" else 0.0
        label_tensor = torch.tensor([label_value], dtype=torch.float32)

        return image_tensor, label_tensor
