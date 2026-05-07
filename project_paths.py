"""
Chemins centralises du projet.

L'idee est de separer clairement :
- les fichiers sources et petits assets qui peuvent aller dans Git,
- les donnees locales, captures et poids de modeles qui doivent rester hors du depot.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CONFIG_DIR = ROOT / "config"
ARCHIVES_DIR = ROOT / "archives"

# Assets legers a versionner
MINIMAP_ICONS_DIR = ASSETS_DIR / "minimap_icons"
ICONS_LABELS_DIR = ASSETS_DIR / "icons_labels"

# Donnees locales / generees
TRAINING_IMAGES_DIR = DATA_DIR / "training" / "images"
TRAINING_LABELS_DIR = DATA_DIR / "training" / "labels"
HEATMAP_LABELS_DIR = DATA_DIR / "heatmap" / "labels"
SCREENS_DIR = DATA_DIR / "screens" / "raw"
ANNOTATED_SCREENS_DIR = DATA_DIR / "screens" / "annotated"
CHAMPION_DATASETS_DIR = DATA_DIR / "datasets"
ROI_CONFIG_PATH = CONFIG_DIR / "screen_minimap_roi.json"

# Poids de modeles locaux
ICON_MODELS_DIR = MODELS_DIR / "icons"
HEATMAP_MODEL_PATH = MODELS_DIR / "heatmap" / "minimap_icons_detector.pth"


def champion_dataset_dir(champion_name):
    return CHAMPION_DATASETS_DIR / champion_name


def champion_model_path(champion_name):
    return ICON_MODELS_DIR / f"{champion_name}_icon_classifier_best.pth"
