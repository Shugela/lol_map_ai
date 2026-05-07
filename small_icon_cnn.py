"""
Petit CNN binaire pour répondre à une seule question :
"Est-ce que ce crop 48x48 contient le champion ciblé ?"

Le modèle reste volontairement simple :
- quelques convolutions pour extraire des motifs visuels,
- quelques max-pool pour réduire la taille spatiale,
- puis un petit classificateur fully-connected qui sort une probabilité.
"""

import torch
import torch.nn as nn


class SmallIconCNN(nn.Module):
    def __init__(self, input_size=(3, 48, 48), dropout=0.3):
        super().__init__()

        # Cette partie apprend à repérer des formes locales :
        # contours, couleurs, silhouettes d'icônes, etc.
        self.features = nn.Sequential(
            # Bloc 1 : on commence par des features simples.
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 2 : on augmente le nombre de canaux pour représenter
            # des motifs plus riches.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 3 : on continue à compresser l'image tout en gardant
            # l'information utile pour la classification.
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 4 : dernier bloc convolutionnel avant la partie dense.
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # On calcule automatiquement la taille aplatie après les convolutions.
        # Ça évite de coder un nombre "magique" à la main.
        with torch.no_grad():
            dummy = torch.zeros(1, *input_size)
            flattened_size = self.features(dummy).view(1, -1).size(1)

        # Cette partie transforme les features extraites en une probabilité binaire.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Étape 1 : extraction de features visuelles.
        x = self.features(x)

        # Étape 2 : conversion des features en probabilité de présence.
        x = self.classifier(x)
        return x
