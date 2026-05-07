# lol_ml_map

Projet Python pour :
- detecter les positions d'icones sur une minimap LoL via une heatmap,
- entrainer un classifieur binaire par champion,
- visualiser le rendu sur minimaps ou screenshots complets.

## Structure du depot

Racine :
- `project_paths.py` : chemins centralises du projet.
- `small_map_net.py`, `small_icon_cnn.py`, `icon_dataset.py` : briques Python principales.
- `train_heatmap.py`, `train_icon_model.py`, `generate_dataset.py`, `pipeline.py` : scripts principaux.
- `test_heatmap.py`, `visualize_icon_model.py`, `capture_lol_screens.py`, `crop.py` : outils de test et de preparation.
- `requirements.txt` : dependances Python.

Assets versionnes :
- `assets/minimap_icons/` : icones source des champions.
- `assets/icons_labels/` : labels source utilises pour la generation des datasets.

Donnees locales hors Git :
- `data/training/images/`, `data/training/labels/` : donnees de travail pour la heatmap.
- `data/heatmap/labels/` : labels JSON utilises par `train_heatmap.py`.
- `data/datasets/<champion>/` : datasets generes par champion.
- `data/screens/raw/`, `data/screens/annotated/` : captures et sorties visuelles.
- `models/heatmap/`, `models/icons/` : poids des modeles.
- `config/screen_minimap_roi.json` : ROI sauvegardee pour le pipeline.
- `archives/` : zips ou exports locaux.
- `venv/`, `.venv/` : environnements locaux.

Le `.gitignore` est deja configure pour exclure ces artefacts.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Commandes utiles

### `train_heatmap.py`

Entraine le detecteur heatmap.

```bash
python train_heatmap.py
```

Arguments :
- aucun argument CLI pour le moment.

### `generate_dataset.py`

Genere un dataset binaire pour un champion, ou pour tous les champions.

```bash
python generate_dataset.py ahri --overwrite
python generate_dataset.py --all --overwrite
```

Arguments :
- `champion` : nom du champion a generer. Optionnel seulement si `--all` est utilise.
- `--all` : genere un dataset pour chaque PNG present dans `assets/minimap_icons/`.
- `--num-samples N` : force le nombre total d'echantillons generes.
- `--output-dir PATH` : remplace le dossier de sortie par defaut.
- `--seed N` : seed aleatoire pour reproduire une generation.
- `--overwrite` : supprime le dossier cible s'il existe deja avant regeneration.

Notes :
- `--output-dir` ne peut pas etre combine avec `--all`.
- par defaut, la sortie est ecrite dans `data/datasets/<champion>/`.

### `train_icon_model.py`

Entraine le classifieur binaire d'un champion.

```bash
python train_icon_model.py ahri
```

Arguments :
- `champion` : nom du champion a entrainer.
- `--dataset-dir PATH` : remplace le dataset par defaut `data/datasets/<champion>/`.
- `--batch-size N` : taille de batch.
- `--epochs N` : nombre d'epoques par tentative.
- `--learning-rate FLOAT` : learning rate de l'optimiseur Adam.
- `--weight-decay FLOAT` : weight decay de l'optimiseur Adam.

### `pipeline.py`

Lance l'inference visuelle sur screenshots complets ou sur minimaps de dataset.

```bash
python pipeline.py --source screens
python pipeline.py --source dataset
python pipeline.py --source screens --champions ahri,jinx,lux
python pipeline.py --source screens --roi 1580 780 320 320
```

Arguments :
- `image_path` : image de depart optionnelle.
- `--source screens|dataset` : lit soit `data/screens/raw/`, soit `data/training/images/`.
- `--source-dir PATH` : remplace le dossier d'entree par defaut.
- `--output-dir PATH` : remplace le dossier de sortie des screenshots annotes.
- `--roi X Y W H` : force une ROI de minimap sur screenshot complet.
- `--reset-roi` : ignore la ROI sauvegardee et force une nouvelle selection manuelle.
- `--champions a,b,c` : limite les classifieurs charges a une liste separee par des virgules.

### `capture_lol_screens.py`

Capture des screenshots en boucle sur macOS.

```bash
python capture_lol_screens.py
python capture_lol_screens.py --display 2
```

Arguments :
- `--display N` : ecran cible pour `screencapture` sur macOS. `1` = ecran principal.

### `test_heatmap.py`

Visualise les detections heatmap sur les images du dataset.

```bash
python test_heatmap.py
python test_heatmap.py 0123.bmp
```

Arguments :
- `image_path` : image BMP de depart optionnelle.

### `visualize_icon_model.py`

Visualise les predictions d'un classifieur de champion.

```bash
python visualize_icon_model.py ahri
python visualize_icon_model.py ahri --split all --no-window
```

Arguments :
- `champion` : nom du champion a inspecter.
- `--dataset-dir PATH` : remplace le dataset par defaut `data/datasets/<champion>/`.
- `--model-path PATH` : remplace le modele par defaut `models/icons/<champion>_icon_classifier_best.pth`.
- `--split train|val|all` : subset a afficher, `val` par defaut.
- `--no-window` : affiche seulement les metriques dans le terminal.

### `crop.py`

Outil de labellisation manuelle des positions sur minimap.

```bash
python crop.py
```

Arguments :
- aucun argument CLI pour le moment.

Configuration :
- `start_image_number`, `end_image_number`, `zoom`, `circle_radius` se reglent directement dans le fichier.

## Git

Tu peux maintenant faire un `git add .` sans embarquer les donnees locales et les poids de modeles.

Avant un push, verifie quand meme :

```bash
git status
```

Si un jour tu veux partager les datasets ou les poids, ne les mets pas dans le depot principal par defaut :
- utilise plutot Git LFS,
- ou un stockage externe,
- ou une release separee.
