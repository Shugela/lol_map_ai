"""
Générateur de dataset pour l'entraînement d'un classificateur d'icônes.

Le script part d'un fond de minimap réel, colle une ou deux icônes de champion,
ajoute quelques perturbations simples, puis écrit :
- une image `.bmp`
- un label `.txt` contenant `True` ou `False`
"""

import argparse
import json
import random
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw
from project_paths import (
    ICONS_LABELS_DIR,
    MINIMAP_ICONS_DIR as ICONS_DIR,
    TRAINING_IMAGES_DIR,
    champion_dataset_dir,
)


CROP_SIZE = 48
SIMPLE_RATIO = 0.45
OVERLAP_RATIO = 0.45
EMPTY_RATIO = 0.10
TRUE_RATIO = 0.60
ICON_SCALE_FACTOR = 0.78
COLOR_FILTER_ALPHA = 64

RESAMPLING_METHODS = [
    Image.Resampling.NEAREST,
    Image.Resampling.BILINEAR,
    Image.Resampling.BICUBIC,
    Image.Resampling.LANCZOS,
]

FILE_CANDIDATES = {
    "centered_alone": ["centered_alone.json"],
    "uncentered_alone": ["uncentered_alone.json", "uncentered_alone_labels.json"],
    "side_cut": ["side_cut.json"],
    "corner_cut": ["corner_cut.json"],
    "covered_overlap_10_30": ["covered_overlap_10_30.json", "covered_overlap_10-30.json"],
    "covered_overlap_30_50": ["covered_overlap_30_50.json", "covered_overlap_30-50.json"],
    "covered_overlap_50_80": ["covered_overlap_50_80.json", "covered_overlap_50-80.json"],
    "empties": ["empties.json"],
}

CHAMPION_ALIASES = {
    "renataglasc": "renata",
    "nunuandwillump": "nunu",
    "drmundo": "drmundo",
}


def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def resolve_champion_name(champion_arg, icon_names):
    normalized_icons = {normalize_name(name): name for name in icon_names}
    requested = normalize_name(champion_arg)
    requested = CHAMPION_ALIASES.get(requested, requested)

    if requested not in normalized_icons:
        available = ", ".join(sorted(icon_names)[:20])
        raise ValueError(
            f"Unknown champion '{champion_arg}'. Expected one of the icon filenames in "
            f"'{ICONS_DIR.name}/'. Examples: {available}"
        )

    return normalized_icons[requested]


def resolve_json_path(group_name):
    for candidate in FILE_CANDIDATES[group_name]:
        path = ICONS_LABELS_DIR / candidate
        if path.exists():
            return path

    tried = ", ".join(FILE_CANDIDATES[group_name])
    raise FileNotFoundError(f"Could not find JSON for {group_name}. Tried: {tried}")


def load_json_entries(group_name):
    path = resolve_json_path(group_name)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_icons():
    icons = {}
    for icon_path in sorted(ICONS_DIR.glob("*.png")):
        with Image.open(icon_path) as icon_image:
            icons[icon_path.stem] = icon_image.convert("RGBA")
    if not icons:
        raise FileNotFoundError(f"No champion icons found in {ICONS_DIR}")
    return icons


def resolve_training_image(raw_image_path):
    filename = Path(raw_image_path).name
    image_path = TRAINING_IMAGES_DIR / filename
    if not image_path.exists():
        raise FileNotFoundError(f"Training image not found: {image_path}")
    return image_path


def safe_crop_background(image_path, crop_x, crop_y, crop_size=CROP_SIZE):
    # Certains crops sortent partiellement de l'image.
    # On crée donc un patch noir 48x48 puis on y colle seulement la zone valide.
    with Image.open(image_path) as image:
        image = image.convert("RGBA")
        crop = Image.new("RGBA", (crop_size, crop_size), (0, 0, 0, 255))

        src_left = max(0, crop_x)
        src_top = max(0, crop_y)
        src_right = min(image.width, crop_x + crop_size)
        src_bottom = min(image.height, crop_y + crop_size)

        if src_right > src_left and src_bottom > src_top:
            region = image.crop((src_left, src_top, src_right, src_bottom))
            dst_left = src_left - crop_x
            dst_top = src_top - crop_y
            crop.paste(region, (dst_left, dst_top))

        return crop


def choose_resampling(rng):
    return rng.choice(RESAMPLING_METHODS)


def resize_icon(icon, target_size, rng):
    target_size = max(1, int(round(target_size)))
    return icon.resize((target_size, target_size), choose_resampling(rng))


def paste_icon(canvas, icon, center_x, center_y, target_size, rng):
    # On redimensionne l'icône, puis on la colle avec sa transparence alpha.
    resized_icon = resize_icon(icon, target_size, rng)
    left = int(round(center_x - resized_icon.width / 2))
    top = int(round(center_y - resized_icon.height / 2))
    right = left + resized_icon.width
    bottom = top + resized_icon.height

    clip_left = max(0, left)
    clip_top = max(0, top)
    clip_right = min(canvas.width, right)
    clip_bottom = min(canvas.height, bottom)

    if clip_left >= clip_right or clip_top >= clip_bottom:
        return

    icon_left = clip_left - left
    icon_top = clip_top - top
    icon_right = icon_left + (clip_right - clip_left)
    icon_bottom = icon_top + (clip_bottom - clip_top)

    clipped_icon = resized_icon.crop((icon_left, icon_top, icon_right, icon_bottom))
    canvas.paste(clipped_icon, (clip_left, clip_top), clipped_icon)


def random_edge_point(rng, size=CROP_SIZE):
    side = rng.choice(["top", "right", "bottom", "left"])
    if side == "top":
        return rng.randint(0, size - 1), 0
    if side == "right":
        return size - 1, rng.randint(0, size - 1)
    if side == "bottom":
        return rng.randint(0, size - 1), size - 1
    return 0, rng.randint(0, size - 1)


def apply_augmentations(image, anchor_points, rng):
    if rng.random() < 0.5:
        return image

    augmented = image.copy()
    draw = ImageDraw.Draw(augmented, "RGBA")

    if rng.random() < 0.25:
        if rng.random() < 0.5:
            x = rng.randint(0, CROP_SIZE - 1)
            draw.line([(x, 0), (x, CROP_SIZE - 1)], fill=(255, 255, 255, 255), width=rng.randint(4, 6))
        else:
            y = rng.randint(0, CROP_SIZE - 1)
            draw.line([(0, y), (CROP_SIZE - 1, y)], fill=(255, 255, 255, 255), width=rng.randint(4, 6))

    if anchor_points and rng.random() < 0.25:
        start = rng.choice(anchor_points)
        end = random_edge_point(rng)
        draw.line([start, end], fill=(255, 255, 255, 255), width=rng.randint(1, 2))

    if anchor_points and rng.random() < 0.25:
        start = rng.choice(anchor_points)
        end = random_edge_point(rng)
        draw.line([start, end], fill=(70, 150, 255, 255), width=rng.randint(1, 2))

    if rng.random() < 0.25:
        overlay_color = rng.choice(
            [
                (255, 255, 0, COLOR_FILTER_ALPHA),
                (0, 255, 0, COLOR_FILTER_ALPHA),
                (255, 0, 0, COLOR_FILTER_ALPHA),
                (0, 0, 255, COLOR_FILTER_ALPHA),
            ]
        )
        overlay = Image.new("RGBA", augmented.size, overlay_color)
        augmented = Image.alpha_composite(augmented, overlay)

    return augmented


def build_label_plan(count, true_ratio, rng):
    true_count = int(round(count * true_ratio))
    labels = [True] * true_count + [False] * (count - true_count)
    rng.shuffle(labels)
    return labels


def pick_samples(pool, count, rng):
    if count <= len(pool):
        return rng.sample(pool, count)
    return [rng.choice(pool) for _ in range(count)]


def choose_other_champion(target_champion, all_icons, rng, exclude=None):
    excluded = {target_champion}
    if exclude is not None:
        excluded.add(exclude)
    candidates = [name for name in all_icons if name not in excluded]
    return rng.choice(candidates)


def generate_simple_sample(entry, is_true, target_champion, icons, rng):
    background = safe_crop_background(
        resolve_training_image(entry["image"]),
        int(entry["x"]),
        int(entry["y"]),
    )
    champion_name = target_champion if is_true else choose_other_champion(target_champion, icons.keys(), rng)
    icon_center = (int(entry["icon_x"]), int(entry["icon_y"]))
    icon_size = float(entry["radius"]) * ICON_SCALE_FACTOR

    paste_icon(background, icons[champion_name], icon_center[0], icon_center[1], icon_size, rng)
    background = apply_augmentations(background, [icon_center], rng)
    return background.convert("RGB"), is_true


def generate_overlap_sample(entry, is_true, target_champion, icons, rng):
    background = safe_crop_background(
        resolve_training_image(entry["image"]),
        int(entry["x"]),
        int(entry["y"]),
    )

    center_1 = (int(entry["icon_1_x"]), int(entry["icon_1_y"]))
    center_2 = (int(entry["icon_2_x"]), int(entry["icon_2_y"]))
    size_1 = float(entry["icon_1_radius"]) * ICON_SCALE_FACTOR
    size_2 = float(entry["icon_2_radius"]) * ICON_SCALE_FACTOR

    if is_true:
        other = choose_other_champion(target_champion, icons.keys(), rng)
        if rng.random() < 0.5:
            placements = [
                (target_champion, center_1, size_1),
                (other, center_2, size_2),
            ]
        else:
            placements = [
                (other, center_1, size_1),
                (target_champion, center_2, size_2),
            ]
    else:
        champion_1 = choose_other_champion(target_champion, icons.keys(), rng)
        champion_2 = choose_other_champion(target_champion, icons.keys(), rng, exclude=champion_1)
        placements = [
            (champion_1, center_1, size_1),
            (champion_2, center_2, size_2),
        ]

    rng.shuffle(placements)
    for champion_name, center, icon_size in placements:
        paste_icon(background, icons[champion_name], center[0], center[1], icon_size, rng)

    background = apply_augmentations(background, [center_1, center_2], rng)
    return background.convert("RGB"), is_true


def generate_empty_sample(entry, rng):
    background = safe_crop_background(
        resolve_training_image(entry["image"]),
        int(entry["x"]),
        int(entry["y"]),
    )
    background = apply_augmentations(background, [], rng)
    return background.convert("RGB"), False


def save_sample(output_dir, sample_name, image, label):
    image_path = output_dir / f"{sample_name}.bmp"
    label_path = output_dir / f"{sample_name}.txt"
    image.save(image_path, format="BMP")
    label_path.write_text("True" if label else "False", encoding="utf-8")


def build_generation_plan(total_samples, rng):
    # On fusionne plusieurs familles de labels pour fabriquer un plan
    # simple / overlap / empty avant la génération effective des fichiers.
    simple_pool = []
    for group_name in ["centered_alone", "uncentered_alone", "side_cut", "corner_cut"]:
        simple_pool.extend(load_json_entries(group_name))

    overlap_pool = []
    for group_name in ["covered_overlap_10_30", "covered_overlap_30_50", "covered_overlap_50_80"]:
        overlap_pool.extend(load_json_entries(group_name))

    empty_pool = load_json_entries("empties")

    simple_count = int(round(total_samples * SIMPLE_RATIO))
    overlap_count = int(round(total_samples * OVERLAP_RATIO))
    empty_count = total_samples - simple_count - overlap_count

    simple_samples = pick_samples(simple_pool, simple_count, rng)
    overlap_samples = pick_samples(overlap_pool, overlap_count, rng)
    empty_samples = pick_samples(empty_pool, empty_count, rng)

    plan = []
    for entry, label in zip(simple_samples, build_label_plan(simple_count, TRUE_RATIO, rng)):
        plan.append(("simple", entry, label))

    for entry, label in zip(overlap_samples, build_label_plan(overlap_count, TRUE_RATIO, rng)):
        plan.append(("overlap", entry, label))

    for entry in empty_samples:
        plan.append(("empty", entry, False))

    rng.shuffle(plan)
    return plan


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a binary dataset for SmallIconCNN.")
    parser.add_argument(
        "champion",
        nargs="?",
        help="Champion name, matching a PNG in assets/minimap_icons/.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate one dataset per champion PNG found in assets/minimap_icons/.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Override the total number of generated samples. Default: use the total size implied by the JSON pools.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the output directory. Default: data/datasets/<champion>/",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory first if it already exists.",
    )
    return parser.parse_args()


def generate_dataset_for_champion(champion_name, icons, total_samples, output_dir, seed, overwrite):
    rng = random.Random(seed)
    base_total = (
        len(load_json_entries("centered_alone"))
        + len(load_json_entries("uncentered_alone"))
        + len(load_json_entries("side_cut"))
        + len(load_json_entries("corner_cut"))
        + len(load_json_entries("covered_overlap_10_30"))
        + len(load_json_entries("covered_overlap_30_50"))
        + len(load_json_entries("covered_overlap_50_80"))
        + len(load_json_entries("empties"))
    )
    # Par défaut on génère un volume aligné sur la taille totale des pools JSON.
    total_samples = total_samples or base_total

    output_dir = output_dir or champion_dataset_dir(champion_name)
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan = build_generation_plan(total_samples, rng)
    counters = {"simple": 0, "overlap": 0, "empty": 0, "true": 0, "false": 0}

    for index, (sample_type, entry, label) in enumerate(plan, start=1):
        if sample_type == "simple":
            image, label = generate_simple_sample(entry, label, champion_name, icons, rng)
        elif sample_type == "overlap":
            image, label = generate_overlap_sample(entry, label, champion_name, icons, rng)
        else:
            image, label = generate_empty_sample(entry, rng)

        sample_name = f"{sample_type}_{index:05d}"
        save_sample(output_dir, sample_name, image, label)

        counters[sample_type] += 1
        counters["true" if label else "false"] += 1

    print(f"Champion: {champion_name}")
    print(f"Output directory: {output_dir}")
    print(f"Generated samples: {len(plan)}")
    print(
        "Breakdown: "
        f"simple={counters['simple']}, overlap={counters['overlap']}, empty={counters['empty']}, "
        f"true={counters['true']}, false={counters['false']}"
    )


def main():
    args = parse_args()
    icons = load_icons()

    if args.all:
        if args.output_dir is not None:
            raise ValueError("--output-dir cannot be used with --all.")

        # Mode pratique : on boucle sur tous les PNG présents dans `assets/minimap_icons/`.
        for index, champion_name in enumerate(sorted(icons.keys())):
            generate_dataset_for_champion(
                champion_name=champion_name,
                icons=icons,
                total_samples=args.num_samples,
                output_dir=champion_dataset_dir(champion_name),
                seed=args.seed + index,
                overwrite=args.overwrite,
            )
        return

    if not args.champion:
        raise ValueError("Provide a champion name, or use --all.")

    champion_name = resolve_champion_name(args.champion, icons.keys())
    generate_dataset_for_champion(
        champion_name=champion_name,
        icons=icons,
        total_samples=args.num_samples,
        output_dir=args.output_dir,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
