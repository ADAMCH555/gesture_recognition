"""Count images per participant/gesture and build one contact sheet per gesture.

Use the contact sheets to spot mislabeled or badly segmented silhouettes.
"""
import argparse
import os
from collections import Counter

import cv2
import numpy as np

from features import GESTURES, load_dataset


def contact_sheet(images, cols=10, max_images=60, seed=0):
    rng = np.random.default_rng(seed)
    if len(images) > max_images:
        images = images[rng.choice(len(images), max_images, replace=False)]
    rows = int(np.ceil(len(images) / cols))
    sheet = np.zeros((rows * 66, cols * 66), np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        sheet[r * 66 + 1:r * 66 + 65, c * 66 + 1:c * 66 + 65] = img
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out-dir", default=os.path.join("report", "figures"))
    ap.add_argument("--min-per-class", type=int, default=50)
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    counts = Counter(zip(data["participant"].tolist(), data["y"].tolist()))
    participants = sorted(set(data["participant"].tolist()))

    print(f"{'participant':<12}" + "".join(f"{g:>13}" for g in GESTURES) + f"{'total':>8}")
    for p in participants:
        row = [counts.get((p, g), 0) for g in GESTURES]
        print(f"{p:<12}" + "".join(f"{n:>13}" for n in row) + f"{sum(row):>8}")
        for g, n in zip(GESTURES, row):
            if n < args.min_per_class:
                print(f"  [warn] participant {p:02d}, {g}: {n} < {args.min_per_class}")
    print(f"Total: {len(data['y'])} images")

    os.makedirs(args.out_dir, exist_ok=True)
    for g in GESTURES:
        imgs = data["images"][data["y"] == g]
        if len(imgs):
            path = os.path.join(args.out_dir, f"contact_{g}.png")
            cv2.imwrite(path, contact_sheet(imgs))
    print(f"Contact sheets saved in {args.out_dir}")


if __name__ == "__main__":
    main()
