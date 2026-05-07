"""
Script d'entraînement simple pour un classificateur `SmallIconCNN`.

Le modèle apprend pour un seul champion à la fois :
- entrée : un crop 48x48 venant de `data/datasets/<champion>/`
- sortie : une probabilité entre 0 et 1
  1 = "le champion est présent"
  0 = "le champion n'est pas présent"
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from icon_dataset import IconDataset
from project_paths import champion_dataset_dir, champion_model_path
from small_icon_cnn import SmallIconCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ces valeurs sont volontairement regroupées ici pour être faciles à modifier.
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 20
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_WEIGHT_DECAY = 1e-4
TARGET_VAL_ACC = 0.90
TRAIN_RATIO = 0.80
SPLIT_SEED = 42
PROGRESS_BAR_WIDTH = 30


def parse_args():
    parser = argparse.ArgumentParser(description="Train SmallIconCNN for one champion.")
    parser.add_argument("champion", help="Champion name. Example: ahri")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override the dataset path. Default: data/datasets/<champion>/",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    return parser.parse_args()


def print_progress(stage_name, batch_index, total_batches, average_loss):
    # On construit une mini barre de progression texte pour voir avancer le terminal.
    filled = int(PROGRESS_BAR_WIDTH * batch_index / max(1, total_batches))
    bar = "#" * filled + "-" * (PROGRESS_BAR_WIDTH - filled)
    print(
        f"\r{stage_name:<5} [{bar}] {batch_index}/{total_batches}  loss={average_loss:.4f}",
        end="",
        flush=True,
    )


def train_one_epoch(model, data_loader, criterion, optimizer):
    model.train()
    running_loss = 0.0

    for batch_index, (images, labels) in enumerate(data_loader, start=1):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # On remet les gradients à zéro avant le nouveau passage.
        optimizer.zero_grad()

        # Forward : le modèle prédit une probabilité.
        outputs = model(images)

        # La loss compare cette probabilité au vrai label 0/1.
        loss = criterion(outputs, labels)

        # Backward + update des poids.
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        average_loss = running_loss / batch_index
        print_progress("train", batch_index, len(data_loader), average_loss)

    print()
    return running_loss / max(1, len(data_loader))


def evaluate(model, data_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    # En validation on ne calcule pas de gradients.
    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(data_loader, start=1):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            # Seuil simple demandé : 0.5.
            predictions = (outputs >= 0.5).float()
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.numel()

            average_loss = running_loss / batch_index
            print_progress("val", batch_index, len(data_loader), average_loss)

    print()
    average_loss = running_loss / max(1, len(data_loader))
    accuracy = correct_predictions / max(1, total_predictions)
    return average_loss, accuracy


def build_dataloaders(dataset_path, batch_size):
    dataset = IconDataset(dataset_path)

    # On garde le même split à chaque tentative pour comparer proprement les runs.
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    train_size = int(len(dataset) * TRAIN_RATIO)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, len(dataset)


def main():
    args = parse_args()

    # Bloc de configuration demandé : il reste tout en haut de la procédure.
    champion_name = args.champion
    dataset_path = args.dataset_dir or champion_dataset_dir(champion_name)
    batch_size = args.batch_size
    epochs = args.epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    model_output_path = champion_model_path(champion_name)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, dataset_size = build_dataloaders(dataset_path, batch_size)

    print(f"Champion: {champion_name}")
    print(f"Dataset: {dataset_path}")
    print(f"Dataset size: {dataset_size}")
    print(f"Device: {DEVICE}")

    attempt_index = 1
    best_observed_val_acc = 0.0
    best_observed_epoch = -1
    best_observed_attempt = -1
    best_saved_val_acc = 0.0
    best_saved_epoch = -1
    best_saved_attempt = -1

    # On recommence depuis zéro tant que la meilleure accuracy reste sous 0.90.
    while best_observed_val_acc < TARGET_VAL_ACC:
        print(f"\n=== Training attempt {attempt_index} ===")

        # Nouveau modèle from scratch à chaque tentative.
        model = SmallIconCNN().to(DEVICE)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        best_attempt_val_acc = 0.0
        best_attempt_epoch = -1

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = evaluate(model, val_loader, criterion)

            # Ce ratio simple sert de garde-fou :
            # si la val loss explose beaucoup plus haut que la train loss,
            # on soupçonne un surapprentissage trop fort.
            overfit_ratio = val_loss / max(train_loss, 1e-8)

            print(
                f"Summary: train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
                f"ratio={overfit_ratio:.4f}"
            )

            if val_acc > best_attempt_val_acc:
                best_attempt_val_acc = val_acc
                best_attempt_epoch = epoch + 1

            if val_acc > best_observed_val_acc:
                best_observed_val_acc = val_acc
                best_observed_epoch = epoch + 1
                best_observed_attempt = attempt_index

            # On ne sauvegarde que si :
            # 1) c'est le meilleur score global vu jusque-là
            # 2) la validation ne paraît pas trop éloignée du train
            if val_acc > best_saved_val_acc and overfit_ratio < 2.0:
                best_saved_val_acc = val_acc
                best_saved_epoch = epoch + 1
                best_saved_attempt = attempt_index
                torch.save(model.state_dict(), model_output_path)
                print(f"New best model saved to {model_output_path}")

        print(
            f"Best accuracy this attempt: {best_attempt_val_acc:.4f} "
            f"at epoch {best_attempt_epoch}"
        )
        print(
            f"Best observed accuracy so far: {best_observed_val_acc:.4f} "
            f"(attempt {best_observed_attempt}, epoch {best_observed_epoch})"
        )
        print(
            f"Best saved accuracy so far: {best_saved_val_acc:.4f} "
            f"(attempt {best_saved_attempt}, epoch {best_saved_epoch})"
        )

        attempt_index += 1


if __name__ == "__main__":
    main()
