"""
Petit outil de capture d'ecran pour macOS.

Ergonomie choisie :
- `Espace` : demarrer / arreter la capture
- `Q` : quitter le script

Le script prend des screenshots en boucle et les ecrit dans `data/screens/raw/`.

Important :
- on utilise l'outil natif macOS `screencapture`
- apres avoir demarre la capture, il faut afficher l'application cible
  (Arc, YouTube, le client LoL, etc.) sur l'ecran capture
- si macOS n'a pas la permission "Enregistrement de l'ecran", les captures
  peuvent montrer le fond d'ecran au lieu des vraies fenetres
"""

import argparse
import subprocess
import time

import cv2
import numpy as np
from project_paths import SCREENS_DIR as OUTPUT_DIR

WINDOW_NAME = "LOL Screen Capture"
IDLE_SLEEP_SECONDS = 0.02
SCREEN_CAPTURE_BINARY = "/usr/sbin/screencapture"
CAPTURE_FORMAT = "png"


def parse_args():
    parser = argparse.ArgumentParser(description="Capture screenshots on macOS.")
    parser.add_argument(
        "--display",
        type=int,
        default=1,
        help="Display index for macOS screencapture. 1 = main display, 2 = secondary, etc.",
    )
    return parser.parse_args()


def build_status_frame(is_capturing, saved_count, capture_fps, last_saved_name, display_index):
    """
    Construit une image simple qui sert de panneau de controle.
    """
    height = 300
    width = 980
    frame = np.full((height, width, 3), 245, dtype=np.uint8)

    title = "LOL Screen Capture"
    status = "CAPTURING" if is_capturing else "STOPPED"
    status_color = (0, 170, 0) if is_capturing else (0, 0, 220)

    cv2.putText(frame, title, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Status: {status}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"Saved screenshots: {saved_count}",
        (20, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Capture speed: {capture_fps:.2f} screenshots/sec",
        (20, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Display: {display_index}   |   Space: start/stop   |   Q: quit",
        (20, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "After starting, switch to Arc / YouTube / LoL on the selected display.",
        (20, 248),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "If you only capture the wallpaper, enable Screen Recording for Terminal/Python in macOS settings.",
        (20, 273),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Last file: {last_saved_name}",
        (20, 293),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    return frame


def grab_screen_to_file(output_path, display_index):
    """
    Capture le contenu actuellement visible sur le moniteur principal.

    On passe par `screencapture`, l'outil natif macOS.
    Dans la pratique, c'est plus fiable ici que `PIL.ImageGrab` pour capturer
    les applications visibles comme Arc, YouTube ou le client LoL.
    """
    try:
        subprocess.run(
            [
                SCREEN_CAPTURE_BINARY,
                "-x",  # pas de son de capture
                f"-D{display_index}",  # ecran cible choisi par l'utilisateur
                "-r",  # pas de metadonnees DPI inutiles
                "-t",
                CAPTURE_FORMAT,
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Screen capture failed. On macOS, verify that Python/Terminal has "
            "Screen Recording permission in System Settings, then try again."
        ) from exc


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    is_capturing = False
    saved_count = 0
    last_saved_name = "-"
    capture_start_time = None
    capture_fps = 0.0
    session_prefix = time.strftime("%Y%m%d_%H%M%S")

    cv2.namedWindow(WINDOW_NAME)

    while True:
        if is_capturing:
            file_name = f"{session_prefix}_{saved_count:06d}.{CAPTURE_FORMAT}"
            output_path = OUTPUT_DIR / file_name

            # On capture directement vers le fichier final.
            grab_screen_to_file(output_path, args.display)

            saved_count += 1
            last_saved_name = file_name

            elapsed = max(time.perf_counter() - capture_start_time, 1e-8)
            capture_fps = saved_count / elapsed
        else:
            time.sleep(IDLE_SLEEP_SECONDS)

        frame = build_status_frame(
            is_capturing=is_capturing,
            saved_count=saved_count,
            capture_fps=capture_fps,
            last_saved_name=last_saved_name,
            display_index=args.display,
        )
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            is_capturing = not is_capturing
            if is_capturing:
                capture_start_time = time.perf_counter()
                saved_count = 0
                capture_fps = 0.0
                session_prefix = time.strftime("%Y%m%d_%H%M%S")
                print(f"Capture started. Saving to: {OUTPUT_DIR}")
                print(f"Switch now to Arc / YouTube / LoL on display {args.display}.")
            else:
                print(f"Capture stopped. Saved {saved_count} screenshots in {OUTPUT_DIR}")

        elif key in {ord("q"), ord("Q")}:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
