# Real-time hand gesture recognition (classical computer vision + ML)

Pipeline: webcam -> ROI -> gray + Gaussian blur -> background subtraction -> threshold
-> morphology -> largest contour -> normalized 64x64 silhouette -> raw pixels or HOG
-> k-NN / SVM -> gesture -> command. No MediaPipe, YOLO, pretrained detector or neural network.

Gestures: `fist` (pause), `one_finger` (select), `two_fingers` (next),
`open_hand` (play), `thumbs_up` (validate), plus "no hand".

## Install

```
pip install -r requirements.txt
```

## Modules

| File | Role |
|---|---|
| `preprocessing.py` | ROI, background model, segmentation, morphology, contour, normalization. Run it directly for the live segmentation demo. |
| `features.py` | Raw-pixel and HOG extractors, dataset loading, HOG visualizations |
| `collect_data.py` | Collect silhouettes into `dataset/participant_XX/<gesture>/` |
| `check_dataset.py` | Counts per class + contact sheets to verify labels |
| `train.py` | Trains M1-M4 and saves `models/final_model.joblib` |
| `evaluate.py` | Metrics, timing, confusion matrices, misclassified silhouettes |
| `app.py` | Real-time recognition + slideshow demo |

## Usage

1. **Tune and freeze the segmentation** (do this before collecting data):
   `python preprocessing.py` (`b` = capture empty-ROI background, `+`/`-` = threshold,
   `s` = save a pipeline screenshot for the report, `q` = quit).
   Edit `DEFAULT_PARAMS` in `preprocessing.py` once you are happy; do not change it afterwards.
2. **Collect data** (at least 2 sessions per participant, 3 participants):
   `python collect_data.py --participant 1 --session 1`
   Keys: `1`-`5` gesture, `b` background, `space` save, `a` auto-capture, `q` quit.
3. **Verify:** `python check_dataset.py`
4. **HOG figures:** `python features.py`
5. **Train:** `python train.py` (final model = M4, fixed in advance) or `python train.py --tune`
   (selection by leave-one-session-out validation on participants 01+02 only).
6. **Evaluate on participant 03:** `python evaluate.py`
   (writes `report/figures/results.csv|md`, confusion matrices, misclassified silhouettes).
7. **Run the app:** `python app.py` (optionally `--images folder/`).
   Press `b` with an empty ROI to calibrate, then do the gestures inside the green box.

Use the same `--threshold/--blur/--morph/--min-area` values (or the same defaults) in
collection and in the app.

## Experimental protocol

- Train: participants 01 and 02. Test: participant 03, never used for tuning.
- Fixed parameters: k-NN `n_neighbors=5`; SVM `kernel='rbf', C=10, gamma='scale'`;
  HOG 9 orientations, 8x8 cells, 2x2 blocks, L2-Hys (1764 features).
- Stabilization: majority vote over the last 5 predictions (at least 3 agree);
  a command fires once per newly confirmed gesture and is re-armed when the hand leaves.

## Notes

- Fixed camera, stable plain background, one hand in the ROI, wrist visible.
- Recalibrate with `b` after changing the background or lighting.
- The dataset contains images of participants: collected with consent, not published.
  Dataset and models are shared through a private link.

## Authors

(names of all group members)
