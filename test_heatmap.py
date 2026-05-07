"""
Petit outil visuel pour inspecter les sorties du modèle heatmap sur les minimaps.

Le script :
1. charge une image,
2. la passe dans le modèle,
3. transforme les heatmaps en centres détectés,
4. affiche le tout dans une fenêtre OpenCV.
"""

import argparse
import os

import numpy as np
import torch

from project_paths import HEATMAP_MODEL_PATH as MODEL_PATH, TRAINING_IMAGES_DIR as IMAGES_PATH
from small_map_net import SmallMapNet

try:
    import cv2
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "OpenCV is required for test_heatmap.py. Install it in the venv with "
        "`pip install opencv-python`."
    ) from exc

THRESHOLD = 0.20
DILATION_KERNEL_SIZE = 3
DILATION_ITERATIONS = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LEFT_KEYS = {81, 2424832, 65361, 63234, ord("a"), ord("A")}
RIGHT_KEYS = {83, 2555904, 65363, 63235, ord("d"), ord("D")}


def list_image_paths():
    # On lit les images BMP du dataset dans le bon ordre numérique.
    filenames = sorted(
        (
            name
            for name in os.listdir(IMAGES_PATH)
            if name.lower().endswith(".bmp") and os.path.isfile(os.path.join(IMAGES_PATH, name))
        ),
        key=lambda name: int(os.path.splitext(name)[0]),
    )
    if not filenames:
        raise FileNotFoundError(f"No BMP images found in {IMAGES_PATH}")
    return [os.path.join(IMAGES_PATH, filename) for filename in filenames]


def resolve_start_index(image_paths, image_path):
    if image_path is None:
        return 0

    candidates = [os.path.abspath(image_path)]
    if not os.path.isabs(image_path):
        candidates.append(os.path.abspath(os.path.join(IMAGES_PATH, image_path)))

    normalized_paths = [os.path.abspath(path) for path in image_paths]
    for candidate in candidates:
        if candidate in normalized_paths:
            return normalized_paths.index(candidate)

    raise FileNotFoundError(f"Image not found in dataset: {image_path}")


def load_image_tensor(image_path):
    # Lecture de l'image puis préparation du tenseur PyTorch.
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    return image_bgr, image_tensor


def load_model():
    # Chargement des poids entraînés du modèle heatmap.
    model = SmallMapNet().to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def extract_detections(channel_map, threshold, kernel_size, iterations):
    # On transforme une carte de chaleur en quelques centres exploitables.
    mask = (channel_map > threshold).astype(np.uint8) * 255
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=iterations)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        center = (x + w // 2, y + h // 2)
        detections.append(center)

    return detections


def draw_detections(image_bgr, detections_by_team):
    output = image_bgr.copy()

    for team, color in (("blue", (255, 0, 0)), ("red", (0, 0, 255))):
        for x, y in detections_by_team[team]:
            cv2.circle(output, (x, y), 8, color, 2)
            cv2.putText(
                output,
                f"{team} ({x}, {y})",
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

    return output


def infer_image(model, image_path):
    image_bgr, image_tensor = load_image_tensor(image_path)

    with torch.no_grad():
        # Le modèle retourne des logits ; on les convertit en probabilités.
        heatmaps = torch.sigmoid(model(image_tensor)).squeeze(0).cpu().numpy()

    detections_by_team = {
        "blue": extract_detections(
            heatmaps[0],
            threshold=THRESHOLD,
            kernel_size=DILATION_KERNEL_SIZE,
            iterations=DILATION_ITERATIONS,
        ),
        "red": extract_detections(
            heatmaps[1],
            threshold=THRESHOLD,
            kernel_size=DILATION_KERNEL_SIZE,
            iterations=DILATION_ITERATIONS,
        ),
    }

    return image_bgr, detections_by_team


def main():
    parser = argparse.ArgumentParser(description="Inference and heatmap visualization for SmallMapNet.")
    parser.add_argument("image_path", nargs="?", default=None, help="BMP image path to test.")
    args = parser.parse_args()

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    image_paths = list_image_paths()
    current_index = resolve_start_index(image_paths, args.image_path)
    model = load_model()
    window_name = "SmallMapNet Detections"

    while True:
        image_path = image_paths[current_index]
        image_bgr, detections_by_team = infer_image(model, image_path)
        result = draw_detections(image_bgr, detections_by_team)
        cv2.putText(
            result,
            f"{os.path.basename(image_path)} [{current_index + 1}/{len(image_paths)}]  Left/A previous | Right/D next | Esc quit",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        print(f"Image: {image_path}")
        print(f"Blue detections: {detections_by_team['blue']}")
        print(f"Red detections: {detections_by_team['red']}")

        cv2.imshow(window_name, result)
        key = cv2.waitKeyEx(0)

        if key == 27:
            break
        if key in RIGHT_KEYS and current_index < len(image_paths) - 1:
            current_index += 1
        elif key in LEFT_KEYS and current_index > 0:
            current_index -= 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
