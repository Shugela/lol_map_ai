"""
Outil manuel de labellisation des positions sur la minimap.

Le script ouvre les images une par une, permet de poser des cercles :
- clic gauche = équipe bleue
- clic droit = équipe rouge
- espace = annuler le dernier cercle
- échappe = valider l'image courante et passer à la suivante
"""

import cv2
import json
import os
from project_paths import TRAINING_IMAGES_DIR, TRAINING_LABELS_DIR

# --- Configuration ---
# Rayon visuel du cercle affiché à l'écran.
circle_radius = 11
zoom = 3  # facteur de zoom pour cliquer plus précisément
start_image_number = 1015
end_image_number = 1101

# --- Mouse callback ---
def mouse_event(event, x, y, flags, param):
    global drawing, team, current_center, image

    # On reconvertit les coordonnées de la fenêtre zoomée vers l'image réelle.
    orig_x, orig_y = x // zoom, y // zoom

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        team = "blue"
        current_center = (orig_x, orig_y)
    elif event == cv2.EVENT_RBUTTONDOWN:
        drawing = True
        team = "red"
        current_center = (orig_x, orig_y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            current_center = (orig_x, orig_y)
            image = clone.copy()
            # redraw all existing circles
            for obj in label_data["objects"]:
                color = (255, 0, 0) if obj["team"] == "blue" else (0, 0, 255)
                cv2.circle(image, (obj["x"], obj["y"]), circle_radius, color, 1)
            # draw moving circle
            color = (255, 0, 0) if team == "blue" else (0, 0, 255)
            cv2.circle(image, current_center, circle_radius, color, 1)

    elif event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_RBUTTONUP:
        if drawing:
            drawing = False
            # save coordinates
            label_data["objects"].append({
                "x": current_center[0],
                "y": current_center[1],
                "team": team
            })
            # redraw
            image = clone.copy()
            for obj in label_data["objects"]:
                color = (255, 0, 0) if obj["team"] == "blue" else (0, 0, 255)
                cv2.circle(image, (obj["x"], obj["y"]), circle_radius, color, 2)


images_path = str(TRAINING_IMAGES_DIR)
labels_path = str(TRAINING_LABELS_DIR)

if start_image_number > end_image_number:
    raise ValueError(
        f"Invalid image range: start_image_number ({start_image_number}) "
        f"must be less than or equal to end_image_number ({end_image_number})."
    )

if not os.path.isdir(labels_path):
    raise FileNotFoundError(f"Labels directory not found: {labels_path}")

image_filenames = sorted(
    (
        filename
        for filename in os.listdir(images_path)
        if filename.lower().endswith(".bmp")
        and filename[:-4].isdigit()
        and start_image_number <= int(filename[:-4]) <= end_image_number
    ),
    key=lambda filename: int(filename[:-4]),
)

for filename in image_filenames:
    img_path = os.path.join(images_path, filename)
    # --- Load image ---
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    json_filename = f"{os.path.splitext(filename)[0]}.json"
    json_label_path = os.path.join(labels_path, json_filename)

    if os.path.exists(json_label_path):
        continue

    print(f"{json_label_path}")

    clone = image.copy()
    label_data = {"objects": []}

    drawing = False
    team = None
    current_center = (0, 0)

    # --- Setup window ---
    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", mouse_event)

    # --- Main loop ---
    while True:
        # À chaque frame on affiche une version zoomée pour mieux placer les points.
        display_image = cv2.resize(image, (image.shape[1]*zoom, image.shape[0]*zoom))
        cv2.imshow("Image", display_image)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:  # ESC
            break
        elif key == 32:  # SPACEBAR
            if label_data["objects"]:
                label_data["objects"].pop()  # remove last circle
                # redraw
                image = clone.copy()
                for obj in label_data["objects"]:
                    color = (255, 0, 0) if obj["team"] == "blue" else (0, 0, 255)
                    cv2.circle(image, (obj["x"], obj["y"]), circle_radius, color, 2)
                print("Last circle removed!")

    cv2.destroyAllWindows()

    # --- Save JSON ---
    with open(json_label_path, "w") as f:
        json.dump(label_data, f, indent=4)

    print(f"Label data saved to {json_label_path}")
    
