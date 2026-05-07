"""
Visualiseur très simple pour inspecter un modèle `SmallIconCNN`.

Ce script sert à deux choses :
1. afficher un résumé chiffré (accuracy, TP, TN, FP, FN),
2. parcourir visuellement les images une par une pour voir où le modèle se trompe.

Par défaut, on regarde le split `val`, car c'est le plus intéressant pour mesurer
la généralisation du modèle sur des samples non vus pendant l'entraînement.
"""

import argparse
from pathlib import Path

import cv2
import torch
from torch.utils.data import random_split

from icon_dataset import IconDataset
from project_paths import champion_dataset_dir, champion_model_path
from small_icon_cnn import SmallIconCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_RATIO = 0.80
SPLIT_SEED = 42
DISPLAY_SCALE = 8
LEFT_KEYS = {81, 2424832, 65361, 63234, ord("a"), ord("A")}
RIGHT_KEYS = {83, 2555904, 65363, 63235, ord("d"), ord("D")}
TOGGLE_KEYS = {ord("f"), ord("F")}


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize the predictions of one icon classifier.")
    parser.add_argument("champion", help="Champion name. Example: ahri")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override the dataset path. Default: data/datasets/<champion>/",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Override the model path. Default: models/icons/<champion>_icon_classifier_best.pth",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="val",
        help="Which subset to inspect. Default: val",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Only print the metrics in the terminal, without opening the OpenCV window.",
    )
    return parser.parse_args()


def load_model(model_path):
    model = SmallIconCNN().to(DEVICE)
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_split_indices(dataset, split_name):
    # On refait exactement le même split 80/20 que dans `train_icon_model.py`.
    if split_name == "all":
        return list(range(len(dataset)))

    generator = torch.Generator().manual_seed(SPLIT_SEED)
    train_size = int(len(dataset) * TRAIN_RATIO)
    val_size = len(dataset) - train_size
    train_subset, val_subset = random_split(dataset, [train_size, val_size], generator=generator)

    if split_name == "train":
        return list(train_subset.indices)
    return list(val_subset.indices)


def evaluate_indices(model, dataset, indices):
    results = []

    for dataset_index in indices:
        image_tensor, label_tensor = dataset[dataset_index]

        with torch.no_grad():
            probability = float(model(image_tensor.unsqueeze(0).to(DEVICE)).item())

        true_label = bool(label_tensor.item() >= 0.5)
        predicted_label = probability >= 0.5
        correct = predicted_label == true_label

        if predicted_label and true_label:
            confusion = "TP"
        elif (not predicted_label) and (not true_label):
            confusion = "TN"
        elif predicted_label and (not true_label):
            confusion = "FP"
        else:
            confusion = "FN"

        image_path, _ = dataset.samples[dataset_index]
        results.append(
            {
                "dataset_index": dataset_index,
                "image_path": image_path,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "probability": probability,
                "correct": correct,
                "confusion": confusion,
            }
        )

    return results


def summarize_results(results):
    total = len(results)
    correct = sum(item["correct"] for item in results)
    accuracy = correct / max(1, total)
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for item in results:
        counts[item["confusion"]] += 1
    return accuracy, counts


def print_summary(champion_name, split_name, results):
    accuracy, counts = summarize_results(results)
    print(f"Champion: {champion_name}")
    print(f"Split: {split_name}")
    print(f"Samples: {len(results)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"TP={counts['TP']}  TN={counts['TN']}  "
        f"FP={counts['FP']}  FN={counts['FN']}"
    )


def render_result(item, position, total_count, champion_name, split_name, filtered_mode):
    image_bgr = cv2.imread(str(item["image_path"]))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {item['image_path']}")

    # On grossit fortement l'image pour la lire confortablement.
    enlarged = cv2.resize(
        image_bgr,
        (image_bgr.shape[1] * DISPLAY_SCALE, image_bgr.shape[0] * DISPLAY_SCALE),
        interpolation=cv2.INTER_NEAREST,
    )

    border_color = (0, 180, 0) if item["correct"] else (0, 0, 220)
    cv2.rectangle(enlarged, (0, 0), (enlarged.shape[1] - 1, enlarged.shape[0] - 1), border_color, 4)

    panel_height = 160
    panel_width = max(enlarged.shape[1], 760)
    panel = 255 * torch.ones((enlarged.shape[0] + panel_height, panel_width, 3), dtype=torch.uint8).numpy()
    panel[: enlarged.shape[0], : enlarged.shape[1]] = enlarged

    lines = [
        f"{champion_name}  |  split={split_name}  |  sample {position + 1}/{total_count}",
        f"file: {item['image_path'].name}",
        (
            f"true={item['true_label']}  pred={item['predicted_label']}  "
            f"prob={item['probability']:.4f}  result={item['confusion']}"
        ),
        f"mode: {'errors only' if filtered_mode else 'all samples'}",
        "keys: Left/A previous  |  Right/D next  |  F toggle errors-only  |  Esc quit",
    ]

    y = enlarged.shape[0] + 30
    for line in lines:
        cv2.putText(
            panel,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        y += 28

    return panel


def run_window(champion_name, split_name, results):
    if not results:
        raise ValueError("No samples to display.")

    show_errors_only = False
    current_index = 0
    window_name = "Icon Model Visualization"

    while True:
        filtered_results = [item for item in results if (not show_errors_only) or (not item["correct"])]
        if not filtered_results:
            filtered_results = results
            show_errors_only = False
            current_index = 0

        current_index = max(0, min(current_index, len(filtered_results) - 1))
        item = filtered_results[current_index]
        frame = render_result(item, current_index, len(filtered_results), champion_name, split_name, show_errors_only)

        cv2.imshow(window_name, frame)
        key = cv2.waitKeyEx(0)

        if key == 27:
            break
        if key in RIGHT_KEYS and current_index < len(filtered_results) - 1:
            current_index += 1
        elif key in LEFT_KEYS and current_index > 0:
            current_index -= 1
        elif key in TOGGLE_KEYS:
            show_errors_only = not show_errors_only
            current_index = 0

    cv2.destroyAllWindows()


def main():
    args = parse_args()

    champion_name = args.champion
    dataset_dir = args.dataset_dir or champion_dataset_dir(champion_name)
    model_path = args.model_path or champion_model_path(champion_name)

    dataset = IconDataset(dataset_dir)
    indices = get_split_indices(dataset, args.split)
    model = load_model(model_path)
    results = evaluate_indices(model, dataset, indices)

    print_summary(champion_name, args.split, results)

    if not args.no_window:
        run_window(champion_name, args.split, results)


if __name__ == "__main__":
    main()
