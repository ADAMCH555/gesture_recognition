"""Evaluate M1-M4 (and the final model) on the held-out test participant.

Outputs in --out-dir: results.csv, results.md, confusion matrices, misclassified
silhouettes of the final model. Inference time = feature extraction + predict,
per image, measured the same way for every model.
"""
import argparse
import csv
import os
import time

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from features import GESTURES, extract_features, load_dataset  # noqa: E402


def run_model(bundle, images):
    model, ft = bundle["model"], bundle["feature_type"]
    model.predict(extract_features(images[0], ft).reshape(1, -1))   # warm-up
    preds, times = [], []
    for img in images:
        t0 = time.perf_counter()
        f = extract_features(img, ft)
        p = model.predict(f.reshape(1, -1))[0]
        times.append(time.perf_counter() - t0)
        preds.append(p)
    return np.array(preds), float(np.mean(times) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out-dir", default=os.path.join("report", "figures"))
    ap.add_argument("--test-participants", type=int, nargs="+", default=[3])
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    mask = np.isin(data["participant"], args.test_participants)
    images, y_true = data["images"][mask], data["y"][mask]
    print(f"Test set: {len(y_true)} images (participants {args.test_participants})")

    names = ["M1", "M2", "M3", "M4"]
    bundles = []
    for n in names:
        path = os.path.join(args.models_dir, f"{n}.joblib")
        if os.path.exists(path):
            bundles.append(joblib.load(path))
    final = joblib.load(os.path.join(args.models_dir, "final_model.joblib"))
    if final["name"] not in names:
        bundles.append(final)

    os.makedirs(args.out_dir, exist_ok=True)
    rows, cms, final_preds = [], {}, None
    for b in bundles:
        preds, ms = run_model(b, images)
        acc = accuracy_score(y_true, preds)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, preds, labels=GESTURES, average="macro", zero_division=0)
        rows.append({"model": b["name"], "features": b["feature_type"],
                     "classifier": b["classifier"], "accuracy": acc, "precision_macro": p,
                     "recall_macro": r, "f1_macro": f1, "ms_per_image": ms})
        cms[b["name"]] = confusion_matrix(y_true, preds, labels=GESTURES)
        if b["name"] == final["name"]:
            final_preds = preds

    # Table
    cols = ["model", "features", "classifier", "accuracy", "precision_macro",
            "recall_macro", "f1_macro", "ms_per_image"]
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(
            f"{r[c]:.4f}" if isinstance(r[c], float) and c != "ms_per_image"
            else f"{r[c]:.3f}" if c == "ms_per_image" else str(r[c]) for c in cols) + " |")
    table = "\n".join(lines)
    with open(os.path.join(args.out_dir, "results.md"), "w") as fh:
        fh.write(table + "\n")
    print(table)

    # Confusion matrices
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    for ax, (name, cm) in zip(axes[0], cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=GESTURES).plot(
            ax=ax, colorbar=False, xticks_rotation=45)
        ax.set_title(name)
        single, sax = plt.subplots(figsize=(5.5, 5))
        ConfusionMatrixDisplay(cm, display_labels=GESTURES).plot(
            ax=sax, colorbar=False, xticks_rotation=45)
        sax.set_title(f"Confusion matrix {name}")
        single.savefig(os.path.join(args.out_dir, f"confusion_{name}.png"),
                       dpi=150, bbox_inches="tight")
        plt.close(single)
    fig.savefig(os.path.join(args.out_dir, "confusion_all.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Misclassified silhouettes of the final model
    wrong = np.where(final_preds != y_true)[0][:20]
    if len(wrong):
        cols_n = 5
        rows_n = int(np.ceil(len(wrong) / cols_n))
        fig, axes = plt.subplots(rows_n, cols_n, figsize=(2.4 * cols_n, 2.6 * rows_n),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), wrong):
            ax.imshow(images[i], cmap="gray")
            ax.set_title(f"true: {y_true[i]}\npred: {final_preds[i]}", fontsize=7)
        fig.suptitle(f"Misclassified silhouettes ({final['name']})")
        fig.savefig(os.path.join(args.out_dir, "misclassified.png"), dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
    else:
        print("No misclassified image for the final model.")
    print(f"Figures and tables saved in {args.out_dir}")


if __name__ == "__main__":
    main()
