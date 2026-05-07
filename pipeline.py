"""
Pipeline visuelle simple pour vérifier le rendu directement sur des images.

Le script peut travailler sur :
- les minimaps du dataset (`data/training/images/`)
- ou les screenshots complets capturés dans `data/screens/raw/`

Dans le cas des screenshots complets, on sélectionne une seule fois la zone
de la minimap. Le script :
1. lit l'image,
2. recadre la minimap,
3. lance le modèle heatmap,
4. convertit les sorties en points détectés,
5. dessine les visuels directement sur l'image complète,
6. sauvegarde l'image annotée dans `data/screens/annotated/`.

Optionnellement, on peut aussi charger quelques classifieurs de champions
pour essayer d'afficher un nom au-dessus de chaque détection.

Si aucune liste n'est fournie avec `--champions`, on charge tous les modèles
`*_icon_classifier_best.pth` présents dans `models/icons/`, puis on garde
pour chaque détection le champion qui obtient le score le plus élevé.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from project_paths import (
    ANNOTATED_SCREENS_DIR as ANNOTATED_SCREENS_PATH,
    HEATMAP_MODEL_PATH as MODEL_PATH,
    ICON_MODELS_DIR,
    MINIMAP_ICONS_DIR as ICONS_DIR,
    ROI_CONFIG_PATH,
    SCREENS_DIR as SCREENS_PATH,
    TRAINING_IMAGES_DIR as DATASET_IMAGES_PATH,
    champion_model_path,
)
from small_icon_cnn import SmallIconCNN
from small_map_net import SmallMapNet

try:
    import cv2
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "OpenCV is required for pipeline.py. Install it in the venv with "
        "`pip install opencv-python`."
    ) from exc

# Le modèle heatmap a été entraîné sur des minimaps 250x250.
HEATMAP_INPUT_SIZE = 250

# Ces paramètres contrôlent la conversion heatmap -> centres détectés.
THRESHOLD = 0.20
DILATION_KERNEL_SIZE = 3
DILATION_ITERATIONS = 1

# Les classifieurs d'icônes ont été entraînés sur des crops 48x48.
ICON_CLASSIFIER_INPUT_SIZE = 48
ICON_PREDICTION_THRESHOLD = 0.50
ICON_OVERLAY_SIZE = 28

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LEFT_KEYS = {81, 2424832, 65361, 63234, ord("a"), ord("A")}
RIGHT_KEYS = {83, 2555904, 65363, 63235, ord("d"), ord("D")}
PREVIOUS_KEYS = LEFT_KEYS | {ord("p"), ord("P")}
NEXT_KEYS = RIGHT_KEYS | {ord("n"), ord("N"), ord(" "), 13, 10}
IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg"}
TEAM_COLORS = {"blue": (255, 0, 0), "red": (0, 0, 255)}


def parse_args():
    parser = argparse.ArgumentParser(description="Overlay heatmap detections on minimaps or screenshots.")
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Optional image path to start from.",
    )
    parser.add_argument(
        "--source",
        choices=("screens", "dataset"),
        default="screens",
        help="Read full screenshots from `data/screens/raw/` or dataset minimaps from `data/training/images/`.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional override for the input directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ANNOTATED_SCREENS_PATH,
        help="Where annotated screenshots are saved when `--source screens` is used.",
    )
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Minimap rectangle inside the full screenshot.",
    )
    parser.add_argument(
        "--reset-roi",
        action="store_true",
        help="Force a new manual minimap selection and overwrite the saved ROI.",
    )
    parser.add_argument(
        "--champions",
        default="",
        help=(
            "Optional comma-separated champion list. Example: ahri,jinx,lee sin. "
            "If omitted, the pipeline uses every available `*_icon_classifier_best.pth` model in `models/icons/`."
        ),
    )
    return parser.parse_args()


def champion_slug(name):
    # On aligne les noms saisis par l'utilisateur avec les noms de fichiers du repo.
    return "".join(character for character in name.lower() if character.isalnum())


def parse_champion_names(raw_text):
    if not raw_text.strip():
        return []
    return [champion_slug(part) for part in raw_text.split(",") if champion_slug(part)]


def list_available_champion_models():
    # On lit directement les poids déjà entraînés présents dans le projet.
    # Ça permet d'utiliser "tous les champions disponibles" sans maintenir une liste à la main.
    model_paths = sorted(ICON_MODELS_DIR.glob("*_icon_classifier_best.pth"))
    return [path.name.replace("_icon_classifier_best.pth", "") for path in model_paths]


def resolve_champion_names(champion_names):
    # Cette fonction transforme l'entrée utilisateur en liste finale réellement utilisée.
    if champion_names:
        return champion_names

    champion_names = list_available_champion_models()
    if not champion_names:
        raise FileNotFoundError(
            "No `*_icon_classifier_best.pth` files were found. "
            "Train the icon models first with `train_icon_model.py` to populate `models/icons/`."
        )
    return champion_names


def image_sort_key(path):
    # Pour les noms purement numériques, on garde l'ordre 1, 2, 3, ...
    if path.stem.isdigit():
        return (0, int(path.stem))
    return (1, path.name.lower())


def list_image_paths(source_dir):
    source_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        (
            path
            for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=image_sort_key,
    )
    if not image_paths:
        raise FileNotFoundError(
            f"No images found in {source_dir}. "
            "If you want to process screenshots, first run `python capture_lol_screens.py` "
            "and save a few images in `data/screens/raw/`. "
            "If you want to test on the training minimaps instead, run `python pipeline.py --source dataset`."
        )
    return image_paths


def resolve_start_index(image_paths, image_path, source_dir):
    if image_path is None:
        return 0

    candidates = [Path(image_path).expanduser()]
    if not candidates[0].is_absolute():
        candidates.append((source_dir / image_path).resolve())

    normalized_paths = [path.resolve() for path in image_paths]
    for candidate in candidates:
        resolved_candidate = candidate.resolve()
        if resolved_candidate in normalized_paths:
            return normalized_paths.index(resolved_candidate)

    raise FileNotFoundError(f"Image not found in source directory: {image_path}")


def load_image_bgr(image_path):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    return image_bgr


def bgr_to_tensor(image_bgr):
    # Conversion OpenCV -> PyTorch.
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(image_rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)


def load_heatmap_model():
    model = SmallMapNet().to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_icon_models(champion_names):
    # On ne charge que cette liste résolue.
    models = {}
    for champion_name in champion_names:
        model_path = champion_model_path(champion_name)
        if not model_path.is_file():
            raise FileNotFoundError(f"Champion classifier not found: {model_path.name}")

        model = SmallIconCNN().to(DEVICE)
        state_dict = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        models[champion_name] = model

    return models


def load_icon_overlays(champion_names):
    overlays = {}
    for champion_name in champion_names:
        icon_path = ICONS_DIR / f"{champion_name}.png"
        if not icon_path.is_file():
            continue

        icon_rgba = cv2.imread(str(icon_path), cv2.IMREAD_UNCHANGED)
        if icon_rgba is None or icon_rgba.shape[2] != 4:
            continue

        overlays[champion_name] = cv2.resize(
            icon_rgba,
            (ICON_OVERLAY_SIZE, ICON_OVERLAY_SIZE),
            interpolation=cv2.INTER_AREA,
        )

    return overlays


def extract_detections(channel_map, threshold, kernel_size, iterations):
    # On garde les zones "chaudes" puis on les regroupe légèrement.
    mask = (channel_map > threshold).astype(np.uint8) * 255
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=iterations)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        detections.append((x + w // 2, y + h // 2))

    return detections


def infer_detections_on_minimap(heatmap_model, minimap_bgr):
    # Même si la minimap capturée n'a pas exactement la même taille,
    # on la remet au format d'entraînement pour le modèle heatmap.
    resized_minimap = cv2.resize(
        minimap_bgr,
        (HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    image_tensor = bgr_to_tensor(resized_minimap)

    with torch.no_grad():
        heatmaps = torch.sigmoid(heatmap_model(image_tensor)).squeeze(0).cpu().numpy()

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
    return detections_by_team


def clip_roi_to_image(image_shape, roi):
    image_height, image_width = image_shape[:2]
    x, y, width, height = roi

    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))
    width = max(1, min(width, image_width - x))
    height = max(1, min(height, image_height - y))

    return x, y, width, height


def load_saved_roi():
    if not ROI_CONFIG_PATH.is_file():
        return None
    data = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
    return data["x"], data["y"], data["w"], data["h"]


def save_roi(roi):
    x, y, width, height = roi
    ROI_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ROI_CONFIG_PATH.write_text(
        json.dumps({"x": x, "y": y, "w": width, "h": height}, indent=2),
        encoding="utf-8",
    )


def choose_screen_roi(first_screen_bgr, roi_override, reset_roi):
    if roi_override is not None:
        roi = clip_roi_to_image(first_screen_bgr.shape, tuple(roi_override))
        save_roi(roi)
        return roi

    if not reset_roi:
        saved_roi = load_saved_roi()
        if saved_roi is not None:
            return clip_roi_to_image(first_screen_bgr.shape, saved_roi)

    preview = first_screen_bgr.copy()
    cv2.putText(
        preview,
        "Draw the minimap rectangle, then press Enter or Space",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    selected_roi = cv2.selectROI("Select Minimap ROI", preview, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Select Minimap ROI")

    if selected_roi[2] <= 0 or selected_roi[3] <= 0:
        raise RuntimeError("No minimap ROI selected.")

    roi = clip_roi_to_image(first_screen_bgr.shape, tuple(int(value) for value in selected_roi))
    save_roi(roi)
    return roi


def scale_detection_to_roi(model_point, roi_width, roi_height):
    model_x, model_y = model_point
    local_x = int(round(model_x * roi_width / HEATMAP_INPUT_SIZE))
    local_y = int(round(model_y * roi_height / HEATMAP_INPUT_SIZE))
    local_x = max(0, min(local_x, roi_width - 1))
    local_y = max(0, min(local_y, roi_height - 1))
    return local_x, local_y


def safe_crop_bgr(image_bgr, center_x, center_y, crop_width, crop_height, output_size):
    # On découpe autour du centre. Si on déborde, on complète en noir.
    left = center_x - crop_width // 2
    top = center_y - crop_height // 2
    right = left + crop_width
    bottom = top + crop_height

    crop = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)

    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(image_bgr.shape[1], right)
    src_bottom = min(image_bgr.shape[0], bottom)

    dst_left = src_left - left
    dst_top = src_top - top
    dst_right = dst_left + (src_right - src_left)
    dst_bottom = dst_top + (src_bottom - src_top)

    crop[dst_top:dst_bottom, dst_left:dst_right] = image_bgr[src_top:src_bottom, src_left:src_right]
    return cv2.resize(crop, output_size, interpolation=cv2.INTER_LINEAR)


def classify_icon_crop(icon_models, crop_bgr):
    if not icon_models:
        return []

    crop_tensor = bgr_to_tensor(crop_bgr)
    scores = []

    with torch.no_grad():
        for champion_name, model in icon_models.items():
            probability = float(model(crop_tensor).item())
            scores.append((champion_name, probability))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def build_detection_candidates(heatmap_model, full_image_bgr, roi, icon_models):
    x, y, width, height = roi
    minimap_bgr = full_image_bgr[y : y + height, x : x + width]
    detections_by_team = infer_detections_on_minimap(heatmap_model, minimap_bgr)

    # Le crop 48x48 du classifieur doit être remis à l'échelle si la minimap
    # capturée n'a pas exactement 250x250 pixels.
    crop_width = max(8, int(round(ICON_CLASSIFIER_INPUT_SIZE * width / HEATMAP_INPUT_SIZE)))
    crop_height = max(8, int(round(ICON_CLASSIFIER_INPUT_SIZE * height / HEATMAP_INPUT_SIZE)))

    candidates = []
    for team, points in detections_by_team.items():
        for model_point in points:
            local_x, local_y = scale_detection_to_roi(model_point, width, height)
            screen_x = x + local_x
            screen_y = y + local_y

            icon_crop_bgr = safe_crop_bgr(
                minimap_bgr,
                center_x=local_x,
                center_y=local_y,
                crop_width=crop_width,
                crop_height=crop_height,
                output_size=(ICON_CLASSIFIER_INPUT_SIZE, ICON_CLASSIFIER_INPUT_SIZE),
            )
            predictions = classify_icon_crop(icon_models, icon_crop_bgr)

            top_champion = None
            top_score = None
            if predictions:
                top_champion, top_score = predictions[0]

            candidates.append(
                {
                    "team": team,
                    "screen_center": (screen_x, screen_y),
                    "screen_local_center": (local_x, local_y),
                    "predictions": predictions,
                    "top_champion": top_champion,
                    "top_score": top_score,
                }
            )

    return candidates


def overlay_rgba(base_bgr, overlay_rgba, top_left_x, top_left_y):
    overlay_height, overlay_width = overlay_rgba.shape[:2]
    base_height, base_width = base_bgr.shape[:2]

    x1 = max(0, top_left_x)
    y1 = max(0, top_left_y)
    x2 = min(base_width, top_left_x + overlay_width)
    y2 = min(base_height, top_left_y + overlay_height)

    if x1 >= x2 or y1 >= y2:
        return

    overlay_x1 = x1 - top_left_x
    overlay_y1 = y1 - top_left_y
    overlay_x2 = overlay_x1 + (x2 - x1)
    overlay_y2 = overlay_y1 + (y2 - y1)

    overlay_crop = overlay_rgba[overlay_y1:overlay_y2, overlay_x1:overlay_x2]
    overlay_rgb = overlay_crop[:, :, :3].astype(np.float32)
    overlay_alpha = (overlay_crop[:, :, 3:4].astype(np.float32)) / 255.0

    base_region = base_bgr[y1:y2, x1:x2].astype(np.float32)
    blended = overlay_rgb * overlay_alpha + base_region * (1.0 - overlay_alpha)
    base_bgr[y1:y2, x1:x2] = blended.astype(np.uint8)


def draw_label_box(image_bgr, text, origin_x, origin_y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)

    box_left = max(0, origin_x)
    box_top = max(0, origin_y - text_height - 8)
    box_right = min(image_bgr.shape[1] - 1, box_left + text_width + 10)
    box_bottom = min(image_bgr.shape[0] - 1, box_top + text_height + 10)

    cv2.rectangle(image_bgr, (box_left, box_top), (box_right, box_bottom), (20, 20, 20), -1)
    cv2.rectangle(image_bgr, (box_left, box_top), (box_right, box_bottom), color, 1)
    cv2.putText(
        image_bgr,
        text,
        (box_left + 5, box_bottom - 5),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_status_panel(image_bgr, image_path, current_index, total_images, detections_count):
    # On dessine un vrai panneau noir en haut à gauche pour que la progression
    # soit visible immédiatement, même sur des fonds clairs ou très chargés.
    panel_left = 10
    panel_top = 10
    panel_width = 290
    panel_height = 78

    cv2.rectangle(
        image_bgr,
        (panel_left, panel_top),
        (panel_left + panel_width, panel_top + panel_height),
        (15, 15, 15),
        -1,
    )
    cv2.rectangle(
        image_bgr,
        (panel_left, panel_top),
        (panel_left + panel_width, panel_top + panel_height),
        (255, 255, 255),
        1,
    )

    progress_text = f"{current_index + 1}/{total_images}"
    cv2.putText(
        image_bgr,
        progress_text,
        (panel_left + 12, panel_top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image_bgr,
        image_path.name,
        (panel_left + 12, panel_top + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image_bgr,
        f"{detections_count} detections",
        (panel_left + 12, panel_top + 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def build_team_entries(candidates, team_name):
    # On garde uniquement les détections de l'équipe demandée.
    entries = [candidate for candidate in candidates if candidate["team"] == team_name]

    # On trie les détections les plus confiantes en premier pour rendre le panneau plus lisible.
    entries.sort(
        key=lambda candidate: candidate["top_score"] if candidate["top_score"] is not None else -1.0,
        reverse=True,
    )
    return entries


def draw_team_panel(image_bgr, team_name, title, color, entries, icon_overlays, origin_x, origin_y):
    # Panneau de synthèse à droite : on y met les champions détectés pour chaque équipe.
    panel_width = 300
    row_height = 34
    header_height = 30
    rows_count = max(1, len(entries))
    panel_height = header_height + rows_count * row_height + 12

    cv2.rectangle(
        image_bgr,
        (origin_x, origin_y),
        (origin_x + panel_width, origin_y + panel_height),
        (15, 15, 15),
        -1,
    )
    cv2.rectangle(
        image_bgr,
        (origin_x, origin_y),
        (origin_x + panel_width, origin_y + panel_height),
        color,
        2,
    )
    cv2.putText(
        image_bgr,
        title,
        (origin_x + 12, origin_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        color,
        2,
        cv2.LINE_AA,
    )

    if not entries:
        cv2.putText(
            image_bgr,
            "No detections",
            (origin_x + 12, origin_y + header_height + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        return panel_height

    for index, entry in enumerate(entries):
        row_top = origin_y + header_height + index * row_height
        champion_name = entry["top_champion"] or "unknown"
        top_score = entry["top_score"]

        if index > 0:
            cv2.line(
                image_bgr,
                (origin_x + 8, row_top),
                (origin_x + panel_width - 8, row_top),
                (60, 60, 60),
                1,
            )

        if champion_name in icon_overlays:
            overlay_rgba(image_bgr, icon_overlays[champion_name], origin_x + 10, row_top + 6)
            text_left = origin_x + 48
        else:
            text_left = origin_x + 12

        name_text = champion_name
        if top_score is not None and top_score < ICON_PREDICTION_THRESHOLD:
            name_text = f"? {champion_name}"

        cv2.putText(
            image_bgr,
            name_text,
            (text_left, row_top + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        if top_score is not None:
            cv2.putText(
                image_bgr,
                f"{top_score:.2f}",
                (origin_x + panel_width - 62, row_top + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

    return panel_height


def draw_overlay(
    full_image_bgr,
    roi,
    candidates,
    icon_overlays,
    image_path,
    source_name,
    current_index,
    total_images,
):
    output = full_image_bgr.copy()
    roi_x, roi_y, roi_width, roi_height = roi

    draw_status_panel(output, image_path, current_index, total_images, len(candidates))

    # On montre visuellement où le script pense que la minimap se trouve.
    cv2.rectangle(output, (roi_x, roi_y), (roi_x + roi_width, roi_y + roi_height), (0, 255, 255), 2)
    cv2.putText(
        output,
        "minimap",
        (roi_x, max(20, roi_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for candidate in candidates:
        center_x, center_y = candidate["screen_center"]
        team = candidate["team"]
        color = TEAM_COLORS[team]

        cv2.circle(output, (center_x, center_y), 10, color, 2)
        cv2.circle(output, (center_x, center_y), 2, color, -1)

        label_text = team
        if candidate["top_champion"] is not None and candidate["top_score"] is not None:
            if candidate["top_score"] >= ICON_PREDICTION_THRESHOLD:
                label_text = candidate["top_champion"]
            else:
                label_text = f"? {candidate['top_champion']}"

        label_x = min(center_x + 16, output.shape[1] - 120)
        label_y = max(center_y - 12, 24)
        draw_label_box(output, label_text, label_x, label_y, color)

    blue_entries = build_team_entries(candidates, "blue")
    red_entries = build_team_entries(candidates, "red")

    panel_x = max(10, output.shape[1] - 320)
    blue_panel_height = draw_team_panel(
        output,
        team_name="blue",
        title="Blue Team",
        color=TEAM_COLORS["blue"],
        entries=blue_entries,
        icon_overlays=icon_overlays,
        origin_x=panel_x,
        origin_y=12,
    )
    draw_team_panel(
        output,
        team_name="red",
        title="Red Team",
        color=TEAM_COLORS["red"],
        entries=red_entries,
        icon_overlays=icon_overlays,
        origin_x=panel_x,
        origin_y=12 + blue_panel_height + 12,
    )

    controls_text = "Left/A previous | Right/D next | Esc quit"
    if source_name == "screens":
        controls_text += " | R reset ROI"

    cv2.putText(
        output,
        controls_text,
        (10, output.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def print_candidate_summary(image_path, candidates):
    print(f"\nImage: {image_path}")
    if not candidates:
        print("No detections.")
        return

    for candidate in candidates:
        team = candidate["team"]
        screen_x, screen_y = candidate["screen_center"]
        if candidate["top_champion"] is None:
            print(f"- {team:4s} at ({screen_x}, {screen_y})")
            continue

        print(
            f"- {team:4s} at ({screen_x}, {screen_y}) -> "
            f"{candidate['top_champion']} ({candidate['top_score']:.3f})"
        )


def save_annotated_image(output_dir, image_path, annotated_bgr):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / image_path.name
    cv2.imwrite(str(output_path), annotated_bgr)
    return output_path


def main():
    args = parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    source_dir = args.source_dir or (SCREENS_PATH if args.source == "screens" else DATASET_IMAGES_PATH)
    image_paths = list_image_paths(source_dir)
    current_index = resolve_start_index(image_paths, args.image_path, source_dir)

    heatmap_model = load_heatmap_model()
    champion_names = resolve_champion_names(parse_champion_names(args.champions))
    icon_models = load_icon_models(champion_names)
    icon_overlays = load_icon_overlays(champion_names)

    print(f"Loaded {len(icon_models)} icon classifiers.")

    # En mode screenshot complet, on a besoin d'un vrai rectangle de minimap.
    # En mode dataset, l'image entière est déjà la minimap.
    if args.source == "screens":
        first_image_bgr = load_image_bgr(image_paths[current_index])
        current_roi = choose_screen_roi(first_image_bgr, args.roi, args.reset_roi)
    else:
        current_roi = None

    window_name = "LOL Overlay Pipeline"

    while True:
        image_path = image_paths[current_index]
        full_image_bgr = load_image_bgr(image_path)

        if args.source == "screens":
            roi = clip_roi_to_image(full_image_bgr.shape, current_roi)
        else:
            roi = (0, 0, full_image_bgr.shape[1], full_image_bgr.shape[0])

        candidates = build_detection_candidates(heatmap_model, full_image_bgr, roi, icon_models)
        annotated_bgr = draw_overlay(
            full_image_bgr,
        roi,
        candidates,
        icon_overlays,
        image_path=image_path,
        source_name=args.source,
        current_index=current_index,
        total_images=len(image_paths),
    )

        print_candidate_summary(image_path, candidates)

        if args.source == "screens":
            saved_path = save_annotated_image(args.output_dir, image_path, annotated_bgr)
            print(f"Annotated screenshot saved to: {saved_path}")

        cv2.imshow(window_name, annotated_bgr)
        key = cv2.waitKeyEx(0)

        if key == 27:
            break
        if key in NEXT_KEYS and current_index < len(image_paths) - 1:
            current_index += 1
        elif key in PREVIOUS_KEYS and current_index > 0:
            current_index -= 1
        elif args.source == "screens" and key in {ord("r"), ord("R")}:
            current_roi = choose_screen_roi(full_image_bgr, roi_override=None, reset_roi=True)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
