"""Collect normalized hand silhouettes for the dataset.

Example:
    python collect_data.py --participant 1 --session 1

Keys:
    1-5   select gesture (fist, one_finger, two_fingers, open_hand, thumbs_up)
    b     capture / recapture the empty-ROI background (remove your hand first)
    space save one sample
    a     toggle auto-capture (one sample every --interval seconds)
    q     quit

Only frames with a correctly segmented hand are saved, and near-duplicates of
the previously saved sample are rejected.
"""
import argparse
import os
import time

import cv2
import numpy as np

from features import GESTURES
from preprocessing import (FONT, HandSegmenter, add_segmentation_args,
                           extract_roi, get_roi_box, open_camera,
                           params_from_args, read_frame)


def count_png(folder):
    return len([f for f in os.listdir(folder) if f.endswith(".png")]) if os.path.isdir(folder) else 0


def next_filename(folder, participant, session, gesture):
    prefix = f"p{participant:02d}_s{session}_{gesture}_"
    # Use the highest existing index + 1 (not the file count), so deleting
    # bad images never makes a new sample overwrite an existing file.
    indices = [int(f[len(prefix):-4]) for f in os.listdir(folder)
               if f.startswith(prefix) and f.endswith(".png") and f[len(prefix):-4].isdigit()]
    n = max(indices, default=0) + 1
    return os.path.join(folder, f"{prefix}{n:04d}.png")


def is_new_sample(img, last, min_change):
    """Reject a sample if less than `min_change` of the pixels differ from the last one."""
    if last is None:
        return True
    return float(np.mean(img != last)) >= min_change


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--participant", type=int, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--interval", type=float, default=0.6,
                        help="seconds between auto-captured samples")
    parser.add_argument("--min-change", type=float, default=0.02,
                        help="min fraction of differing pixels vs. the last saved sample")
    add_segmentation_args(parser)
    args = parser.parse_args()

    base = os.path.join(args.dataset, f"participant_{args.participant:02d}")
    folders = {g: os.path.join(base, g) for g in GESTURES}
    for f in folders.values():
        os.makedirs(f, exist_ok=True)

    seg = HandSegmenter(**params_from_args(args))
    cap = open_camera(args.camera, lock_exposure=args.lock_exposure)
    current, auto = 0, False
    last_saved, last_time, message = None, 0.0, ""

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                print("Frame acquisition failed")
                break
            box = get_roi_box(frame.shape)
            roi = extract_roi(frame, box)
            res = seg.segment(roi) if seg.calibrated else None

            key = cv2.waitKey(1) & 0xFF
            want_save = False
            if key == ord("q"):
                break
            elif key == ord("b"):
                seg.calibrate(roi)
                message = "Background captured"
            elif ord("1") <= key <= ord("5"):
                current = key - ord("1")
                last_saved = None
                message = f"Gesture: {GESTURES[current]}"
            elif key == ord("a"):
                auto = not auto
                message = f"Auto-capture {'ON' if auto else 'OFF'}"
            elif key == ord(" "):
                want_save = True
            if auto and time.time() - last_time >= args.interval:
                want_save = True

            if want_save and res is not None:
                if not res["hand_present"]:
                    message = "No hand segmented: not saved"
                elif not is_new_sample(res["normalized"], last_saved, args.min_change):
                    message = "Too similar to the last sample"
                else:
                    gesture = GESTURES[current]
                    path = next_filename(folders[gesture], args.participant,
                                         args.session, gesture)
                    cv2.imwrite(path, res["normalized"])
                    last_saved = res["normalized"]
                    last_time = time.time()
                    message = f"Saved {os.path.basename(path)}"
            elif want_save:
                message = "Calibrate the background first (b)"

            display = frame.copy()
            x1, y1, x2, y2 = box
            ok = res is not None and res["hand_present"]
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0) if ok else (0, 0, 255), 2)
            g = GESTURES[current]
            cv2.putText(display, f"P{args.participant:02d} S{args.session} | {g}: "
                        f"{count_png(folders[g])} imgs", (10, 25), FONT, 0.6, (0, 255, 255), 2)
            cv2.putText(display, message, (10, 50), FONT, 0.6, (255, 255, 0), 2)
            if auto:
                cv2.putText(display, "AUTO", (10, 75), FONT, 0.6, (0, 0, 255), 2)
            cv2.imshow("Collecte", display)
            if res is not None:
                cv2.imshow("Masque", res["mask_clean"])
                if res["normalized"] is not None:
                    cv2.imshow("Silhouette", cv2.resize(res["normalized"], (192, 192),
                                                         interpolation=cv2.INTER_NEAREST))
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Done. Run `python check_dataset.py` to verify the dataset.")


if __name__ == "__main__":
    main()