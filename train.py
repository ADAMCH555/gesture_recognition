"""Train the four models M1-M4 and save the final model.

Split (fixed for all experiments): participants 01+02 train, participant 03 test.
The test participant is never used here, except to exclude it.

    python train.py                 # fixed parameters, final model = M4 (HOG + SVM)
    python train.py --tune          # choose the final model with leave-one-session-out
                                    # validation INSIDE the training participants
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, ParameterGrid, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from features import GESTURES, HOG_PARAMS, build_matrices

MODEL_SPECS = {
    "M1": ("pixels", "knn"),
    "M2": ("pixels", "svm"),
    "M3": ("hog", "knn"),
    "M4": ("hog", "svm"),
}
DEFAULT_CLF_PARAMS = {
    "knn": {"n_neighbors": 5},
    "svm": {"kernel": "rbf", "C": 10, "gamma": "scale"},
}
TUNING_GRIDS = {
    "knn": {"n_neighbors": [3, 5, 7, 9]},
    "svm": {"kernel": ["rbf"], "C": [1, 10, 100], "gamma": ["scale", "auto"]},
}


def make_classifier(kind, params):
    return KNeighborsClassifier(**params) if kind == "knn" else SVC(**params)


def make_bundle(name, feature_type, kind, params, model, selection):
    return {
        "name": name,
        "model": model,
        "feature_type": feature_type,
        "classifier": kind,
        "params": {"classifier": params,
                   "hog": HOG_PARAMS if feature_type == "hog" else None},
        "classes": GESTURES,
        "selection": selection,
    }


def tune(data, train_mask):
    """Leave-one-(participant, session)-out validation, training participants only."""
    groups = data["participant"][train_mask] * 100 + data["session"][train_mask]
    if len(set(groups.tolist())) < 2:
        raise SystemExit("Tuning needs at least 2 (participant, session) groups in the "
                         "training set; collect more sessions.")
    y = data["y"][train_mask]
    best = None
    print("\nValidation (leave-one-session-out on training participants):")
    for name, (ft, kind) in MODEL_SPECS.items():
        X = data["X_pixels" if ft == "pixels" else "X_hog"][train_mask]
        for params in ParameterGrid(TUNING_GRIDS[kind]):
            score = cross_val_score(make_classifier(kind, params), X, y, groups=groups,
                                    cv=LeaveOneGroupOut(), scoring="accuracy").mean()
            print(f"  {name} {ft}+{kind} {params}: {score:.4f}")
            if best is None or score > best[0]:
                best = (score, name, ft, kind, dict(params))
    print(f"Best validation: {best[1]} {best[4]} ({best[0]:.4f})")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--train-participants", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--test-participants", type=int, nargs="+", default=[3])
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    data = build_matrices(args.dataset)
    train_mask = np.isin(data["participant"], args.train_participants)
    assert not np.isin(data["participant"][train_mask], args.test_participants).any()
    print(f"Train: {train_mask.sum()} images (participants {args.train_participants}); "
          f"test participants {args.test_participants} untouched.")
    y_train = data["y"][train_mask]

    os.makedirs(args.models_dir, exist_ok=True)
    for name, (ft, kind) in MODEL_SPECS.items():
        X_train = data["X_pixels" if ft == "pixels" else "X_hog"][train_mask]
        params = DEFAULT_CLF_PARAMS[kind]
        model = make_classifier(kind, params).fit(X_train, y_train)
        bundle = make_bundle(name, ft, kind, params, model, "fixed parameters")
        joblib.dump(bundle, os.path.join(args.models_dir, f"{name}.joblib"))
        print(f"{name} ({ft} + {kind}) trained and saved.")

    # Final model: fixed in advance (M4), or chosen on validation only, then retrained
    if args.tune:
        _, name, ft, kind, params = tune(data, train_mask)
        X_train = data["X_pixels" if ft == "pixels" else "X_hog"][train_mask]
        model = make_classifier(kind, params).fit(X_train, y_train)
        final = make_bundle(f"tuned_{name}", ft, kind, params, model,
                            "validation on training sessions")
    else:
        final = joblib.load(os.path.join(args.models_dir, "M4.joblib"))
        final["selection"] = "fixed in advance (M4)"
    joblib.dump(final, os.path.join(args.models_dir, "final_model.joblib"))
    print(f"Final model: {final['name']} -> {args.models_dir}/final_model.joblib")


if __name__ == "__main__":
    main()
