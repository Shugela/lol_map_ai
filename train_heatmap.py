"""
Entraînement du modèle de heatmap.

Le but ici n'est pas de dire "quel champion est présent",
mais plutôt "où y a-t-il probablement une icône rouge ou bleue sur la minimap".
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import json
import numpy as np

from project_paths import (
    HEATMAP_LABELS_DIR as LABELS_PATH,
    HEATMAP_MODEL_PATH,
    TRAINING_IMAGES_DIR as IMAGES_PATH,
)
from small_map_net import SmallMapNet

# =========================
# CONFIGURATION
# =========================

BATCH_SIZE = 8
LEARNING_RATE = 0.001
EPOCHS = 50
HEATMAP_SIGMA = 3.0
POS_WEIGHT = 200.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# DATASET
# =========================

def draw_gaussian(heatmap, x, y, sigma):
    # Au lieu d'allumer un seul pixel, on dessine une petite bosse autour du centre.
    # C'est beaucoup plus simple à apprendre pour le réseau.
    radius = max(1, int(3 * sigma))

    x_min = max(0, x - radius)
    x_max = min(heatmap.shape[1], x + radius + 1)
    y_min = max(0, y - radius)
    y_max = min(heatmap.shape[0], y + radius + 1)

    if x_min >= x_max or y_min >= y_max:
        return

    y_coords, x_coords = np.ogrid[y_min:y_max, x_min:x_max]
    gaussian = np.exp(-((x_coords - x) ** 2 + (y_coords - y) ** 2) / (2 * sigma ** 2))

    # On garde la valeur la plus forte quand deux gaussiennes se chevauchent.
    heatmap[y_min:y_max, x_min:x_max] = np.maximum(
        heatmap[y_min:y_max, x_min:x_max],
        gaussian,
    )

class MinimapDataset(Dataset):
    def __init__(self, images_path, labels_path):
        self.images_path = images_path
        self.labels_path = labels_path

        # On ne garde que les images qui ont un JSON lisible et au bon format.
        self.images = sorted(
            (
                img_name
                for img_name in os.listdir(images_path)
                if os.path.isfile(os.path.join(images_path, img_name))
                and os.path.exists(
                    os.path.join(
                        labels_path,
                        f"{os.path.splitext(img_name)[0]}.json",
                    )
                )
                and self._has_valid_label(img_name)
            ),
            key=lambda img_name: int(os.path.splitext(img_name)[0]),
        )

    def _has_valid_label(self, img_name):
        label_path = os.path.join(
            self.labels_path,
            f"{os.path.splitext(img_name)[0]}.json",
        )

        try:
            with open(label_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False

        return isinstance(data, dict) and isinstance(data.get("objects"), list)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # récupère le nom de l'image
        img_name = self.images[idx]

        # charge l'image
        img_path = os.path.join(self.images_path, img_name)
        image = Image.open(img_path).convert("RGB")
        image = np.array(image) / 255.0  # normalisation [0,1]
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) # [H, W, C] -> [C, H, W] avec C = 3 (RGB)

        # charge le label (JSON)
        label_name = f"{os.path.splitext(img_name)[0]}.json"
        label_path = os.path.join(self.labels_path, label_name)

        with open(label_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        H, W = image.shape[1], image.shape[2]

        # crée 2 heatmaps vides :
        # canal 0 = bleu
        # canal 1 = rouge
        heatmaps = np.zeros((2, H, W), dtype=np.float32)

        team_to_channel = {"blue": 0, "red": 1}
        for obj in data.get("objects", []):
            team = obj.get("team")
            channel = team_to_channel.get(team)
            if channel is None:
                continue

            x = int(obj["x"])
            y = int(obj["y"])

            if 0 <= x < W and 0 <= y < H:
                draw_gaussian(heatmaps[channel], x, y, sigma=HEATMAP_SIGMA)

        heatmaps = torch.tensor(heatmaps, dtype=torch.float32)

        return image, heatmaps


def main():
    # =========================
    # CHARGEMENT DES DONNÉES
    # =========================

    dataset = MinimapDataset(IMAGES_PATH, LABELS_PATH)

    # On sépare simplement le dataset :
    # 90% pour apprendre, 10% pour contrôler si le modèle généralise.
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Les DataLoaders découpent les données en mini-lots (batches).
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)


    # =========================
    # MODÈLE
    # =========================

    model = SmallMapNet().to(DEVICE)

    # Cette loss est mieux adaptée qu'une BCE simple quand on a très peu
    # de pixels positifs par rapport au fond noir.
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([POS_WEIGHT, POS_WEIGHT], device=DEVICE).view(2, 1, 1)
    )
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


    # =========================
    # BOUCLE D'ENTRAÎNEMENT
    # =========================

    for epoch in range(EPOCHS):
        # -------- TRAIN --------
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()        # reset gradients
            outputs = model(images)      # forward
            loss = criterion(outputs, labels)  # calcul loss

            loss.backward()              # backpropagation
            optimizer.step()             # update poids

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # -------- VALIDATION --------
        model.eval()
        val_loss = 0.0

        with torch.no_grad():  # pas de gradient
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        # affichage
        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")


    # =========================
    # SAUVEGARDE
    # =========================

    HEATMAP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), HEATMAP_MODEL_PATH)
    print("Modèle sauvegardé !")


if __name__ == "__main__":
    main()
