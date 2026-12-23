"""Feature extraction (single source of truth) and dataset loading.

Expected dataset layout:
    dataset/participant_01/<gesture>/p01_s1_<gesture>_0001.png  (64x64, binary)
"""
import glob
import os
import re

import cv2
import numpy as np
from skimage.feature import hog

from preprocessing import IMG_SIZE

GESTURES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]

HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm="L2-Hys")
PIXELS_DIM = IMG_SIZE * IMG_SIZE                       # 4096
HOG_DIM = 7 * 7 * 4 * 9                                # 1764


def extract_pixels(image):
    """Raw pixels, flattened and scaled to [0, 1] (4096 values)."""
    return image.flatten() / 255.0


def extract_hog(image, visualize=False):
    """HOG descriptor of a 64x64 silhouette (1764 values)."""
    if visualize:
        feats, hog_image = hog(image, visualize=True, **HOG_PARAMS)
        return feats, hog_image
    feats = hog(image, **HOG_PARAMS)
    assert feats.shape[0] == HOG_DIM, feats.shape
    return feats


FEATURE_FUNCS = {"pixels": extract_pixels, "hog": extract_hog}


def extract_features(image, feature_type):
    """Same entry point for training, evaluation and the live app."""
    return FEATURE_FUNCS[feature_type](image)


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------
def load_dataset(dataset_dir):
    """Load every silhouette once, with its label, participant and session."""
    images, labels, participants, sessions, paths = [], [], [], [], []
    for pdir in sorted(glob.glob(os.path.join(dataset_dir, "participant_*"))):
        pid = int(os.path.basename(pdir).split("_")[1])
        for gesture in GESTURES:
            for path in sorted(glob.glob(os.path.join(pdir, gesture, "*.png"))):
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None or img.shape != (IMG_SIZE, IMG_SIZE):
                    print(f"[warn] skipped unreadable/wrong-size image: {path}")
                    continue
                m = re.search(r"_s(\d+)_", os.path.basename(path))
                images.append(img)
                labels.append(gesture)
                participants.append(pid)
                sessions.append(int(m.group(1)) if m else 0)
                paths.append(path)
    if not images:
        raise RuntimeError(f"No images found under {dataset_dir}")
    return {
        "images": np.array(images, dtype=np.uint8),
        "y": np.array(labels),
        "participant": np.array(participants),
        "session": np.array(sessions),
        "paths": paths,
    }


def build_matrices(dataset_dir):
    """X_pixels (N,4096), X_hog (N,1764), y, participant, session: same row order."""
    data = load_dataset(dataset_dir)
    data["X_pixels"] = np.array([extract_pixels(i) for i in data["images"]])
    data["X_hog"] = np.array([extract_hog(i) for i in data["images"]])
    assert data["X_pixels"].shape[1] == PIXELS_DIM
    assert data["X_hog"].shape[1] == HOG_DIM
    assert len(data["X_pixels"]) == len(data["X_hog"]) == len(data["y"])
    return data


def save_hog_visualizations(dataset_dir, out_path):
    """One figure: silhouette and HOG visualization for each gesture (for the report)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage import exposure

    data = load_dataset(dataset_dir)
    fig, axes = plt.subplots(2, len(GESTURES), figsize=(3 * len(GESTURES), 6))
    for j, gesture in enumerate(GESTURES):
        idx = np.where(data["y"] == gesture)[0]
        if len(idx) == 0:
            continue
        img = data["images"][idx[len(idx) // 2]]
        _, hog_img = extract_hog(img, visualize=True)
        axes[0, j].imshow(img, cmap="gray")
        axes[0, j].set_title(gesture)
        axes[1, j].imshow(exposure.rescale_intensity(hog_img, in_range=(0, 10)),
                          cmap="gray")
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle("Silhouettes (top) and HOG visualization (bottom)")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Save HOG visualizations for the report")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out", default=os.path.join("report", "figures", "hog_visualization.png"))
    a = ap.parse_args()
    save_hog_visualizations(a.dataset, a.out)
