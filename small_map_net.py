"""
Petit réseau encodeur / décodeur pour produire deux heatmaps :
- une pour les positions bleues
- une pour les positions rouges

L'idée générale :
1. l'encodeur compresse l'image et résume son contenu,
2. le décodeur remonte ensuite vers une carte de chaleur par équipe,
3. un dernier `interpolate` remet exactement la sortie à la taille de l'entrée.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            # Bloc 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        # On transforme l'image en un tenseur de features plus compact.
        return self.encode(x)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.decode = nn.Sequential(
            # Bloc 1
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            # Bloc 2
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            # bloc3 : 2 heatmaps
            nn.Conv2d(16, 2, kernel_size=1)
        )

    def forward(self, x):
        # On reconstruit progressivement des cartes spatiales à partir des features.
        return self.decode(x)


class SmallMapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        # On mémorise la taille spatiale d'origine pour y revenir à la fin.
        imput_size = x.shape[2:] # [B, 3, H, W]

        x = self.encoder(x)
        x = self.decoder(x)

        # Même si le décodeur agrandit déjà la sortie, on force ici exactement
        # la taille finale attendue par le reste du pipeline.
        x = F.interpolate(
            x,
            size=imput_size,
            mode="bilinear",
            align_corners=False
        )

        return x
