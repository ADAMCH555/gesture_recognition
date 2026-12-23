"""Shared hand segmentation pipeline.

Every other module (collect_data, app, evaluate...) imports from here so that
training and inference process images in exactly the same way.

Chain: frame -> ROI -> gray + Gaussian blur -> absdiff with background
       -> threshold -> opening -> closing -> largest contour -> filled
       silhouette -> normalized 64x64 image.

Run this file directly (`python preprocessing.py`) for the Phase 1 demo.
"""
import argparse
import os
import time

import cv2
import numpy as np

FRAME_SIZE = (640, 480)
ROI_SIZE = 300
IMG_SIZE = 64
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Freeze these values BEFORE collecting the dataset, and reuse them everywhere.
DEFAULT_PARAMS = {
    "blur_ksize": 5,    # Gaussian kernel (3 or 5)
    "threshold": 15,    # binary threshold T on |current - background| (15/30/50)
    "morph_ksize": 3,   # opening/closing kernel (3 or 5)
    "min_area": 4000,   # minimal contour area (px) to accept a hand; tune experimentally
}


# --------------------------------------------------------------------------
# Camera helpers
# --------------------------------------------------------------------------
def open_camera(index=0, size=FRAME_SIZE, lock_exposure=False):
    """Open the webcam and check that it works."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if lock_exposure:
        # Best effort: many drivers ignore it, and the meaning of the value is
        # driver specific (0.25 = manual mode on Linux/V4L2).
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    return cap


def read_frame(cap):
    """Read one frame, mirrored (selfie view). Returns None if the read fails.

    The mirror is applied here, before the ROI is taken, so collection and the
    live app always see the same orientation.
    """
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return cv2.flip(frame, 1)


def get_roi_box(frame_shape, size=ROI_SIZE):
    """Centered square ROI as (x1, y1, x2, y2)."""
    h, w = frame_shape[:2]
    x1 = (w - size) // 2
    y1 = (h - size) // 2
    return x1, y1, x1 + size, y1 + size


def extract_roi(frame, box):
    """Slice the ROI (copy, so later annotations on `frame` do not alter it)."""
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2].copy()


# --------------------------------------------------------------------------
# Core processing
# --------------------------------------------------------------------------
def preprocess_roi(roi, blur_ksize=DEFAULT_PARAMS["blur_ksize"]):
    """Gray conversion + Gaussian blur. Used for BOTH background and live frames."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)


def normalize_silhouette(sil, size=IMG_SIZE):
    """Resize keeping the aspect ratio, then center on a black size x size image."""
    h, w = sil.shape[:2]
    scale = size / max(h, w)
    new_w = min(size, max(1, int(round(w * scale))))
    new_h = min(size, max(1, int(round(h * scale))))
    resized = cv2.resize(sil, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    top = (size - new_h) // 2
    bottom = size - new_h - top
    left = (size - new_w) // 2
    right = size - new_w - left
    out = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=0)
    assert out.shape == (size, size), out.shape
    return out


class HandSegmenter:
    """Holds the background model and the segmentation parameters."""

    def __init__(self, **params):
        self.params = {**DEFAULT_PARAMS, **params}
        self.background = None

    @property
    def calibrated(self):
        return self.background is not None

    def calibrate(self, roi):
        """Store the empty ROI (gray + blur) as reference background."""
        self.background = preprocess_roi(roi, self.params["blur_ksize"])

    def segment(self, roi):
        """Run the full chain. Returns a dict with all intermediate images.

        Keys: roi, gray, difference, mask_raw, mask_clean, contour, area, bbox,
        hand_present, silhouette (cropped), normalized (64x64 or None).
        """
        if not self.calibrated:
            raise RuntimeError("Background not calibrated: press 'b' first")
        p = self.params

        gray = preprocess_roi(roi, p["blur_ksize"])
        difference = cv2.absdiff(gray, self.background)
        _, mask_raw = cv2.threshold(difference, p["threshold"], 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (p["morph_ksize"], p["morph_ksize"]))
        mask_clean = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, kernel)
        mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

        result = {
            "roi": roi, "gray": gray, "difference": difference,
            "mask_raw": mask_raw, "mask_clean": mask_clean,
            "contour": None, "area": 0.0, "bbox": None,
            "hand_present": False, "silhouette": None, "normalized": None,
        }

        contours = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not contours:
            return result
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        result["area"] = area
        if area < p["min_area"]:
            return result

        x, y, w, h = cv2.boundingRect(contour)
        filled = np.zeros_like(mask_clean)
        cv2.drawContours(filled, [contour], -1, 255, thickness=-1)
        silhouette = filled[y:y + h, x:x + w]

        result.update(contour=contour, bbox=(x, y, w, h), hand_present=True,
                      silhouette=silhouette,
                      normalized=normalize_silhouette(silhouette))
        return result


# --------------------------------------------------------------------------
# Visualization helpers
# --------------------------------------------------------------------------
def _tile(img, label, tile=200):
    if img is None:
        img = np.zeros((tile, tile), np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, label, (5, 18), FONT, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_contour_on_roi(res):
    """ROI copy with the retained contour and its bounding box drawn on it."""
    vis = res["roi"].copy()
    if res["hand_present"]:
        cv2.drawContours(vis, [res["contour"]], -1, (0, 255, 0), 2)
        x, y, w, h = res["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 1)
    return vis


def debug_montage(res, tile=200):
    """ROI+contour | difference | raw mask | cleaned mask | normalized silhouette."""
    tiles = [
        _tile(draw_contour_on_roi(res), "ROI + contour", tile),
        _tile(res["difference"], "difference", tile),
        _tile(res["mask_raw"], "mask (before morpho)", tile),
        _tile(res["mask_clean"], "mask (after morpho)", tile),
        _tile(res["normalized"], "silhouette 64x64", tile),
    ]
    return np.hstack(tiles)


# --------------------------------------------------------------------------
# CLI helpers shared by collect_data.py and app.py
# --------------------------------------------------------------------------
def add_segmentation_args(parser):
    d = DEFAULT_PARAMS
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--lock-exposure", action="store_true",
                        help="try to disable webcam auto exposure")
    parser.add_argument("--threshold", type=int, default=d["threshold"])
    parser.add_argument("--blur", type=int, default=d["blur_ksize"], choices=[3, 5])
    parser.add_argument("--morph", type=int, default=d["morph_ksize"], choices=[3, 5])
    parser.add_argument("--min-area", type=int, default=d["min_area"])


def params_from_args(args):
    return {"threshold": args.threshold, "blur_ksize": args.blur,
            "morph_ksize": args.morph, "min_area": args.min_area}


# --------------------------------------------------------------------------
# Phase 1 demo: live segmentation, to tune parameters and grab report figures
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Live segmentation demo")
    add_segmentation_args(parser)
    parser.add_argument("--out-dir", default=os.path.join("report", "figures"))
    args = parser.parse_args()

    seg = HandSegmenter(**params_from_args(args))
    cap = open_camera(args.camera, lock_exposure=args.lock_exposure)
    box = get_roi_box((FRAME_SIZE[1], FRAME_SIZE[0]))
    print("b: capture empty-ROI background | +/-: threshold | s: save montage | q: quit")

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                print("Frame acquisition failed")
                break
            roi = extract_roi(frame, box)          # slice BEFORE drawing
            display = frame.copy()
            x1, y1, x2, y2 = box
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, f"T={seg.params['threshold']}", (10, 25), FONT,
                        0.7, (0, 255, 255), 2)

            montage = None
            if seg.calibrated:
                res = seg.segment(roi)
                montage = debug_montage(res)
                state = f"hand (area={res['area']:.0f})" if res["hand_present"] else "no hand"
                cv2.putText(display, state, (10, 50), FONT, 0.7, (0, 255, 255), 2)
            else:
                cv2.putText(display, "Remove hand, press 'b'", (10, 50), FONT,
                            0.7, (0, 0, 255), 2)

            cv2.imshow("Webcam", display)
            if montage is not None:
                cv2.imshow("Pipeline", montage)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                seg.calibrate(roi)
                print("Background captured")
            elif key in (ord("+"), ord("=")):
                seg.params["threshold"] = min(255, seg.params["threshold"] + 5)
            elif key in (ord("-"), ord("_")):
                seg.params["threshold"] = max(1, seg.params["threshold"] - 5)
            elif key == ord("s") and montage is not None:
                os.makedirs(args.out_dir, exist_ok=True)
                path = os.path.join(args.out_dir, f"pipeline_{int(time.time())}.png")
                cv2.imwrite(path, montage)
                print("Saved", path)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
