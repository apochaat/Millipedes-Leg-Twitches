"""Draw the chamber rectangle (optional). Without a ROI the whole image is used: fine if the chamber fills the
image, but the edges (walls, reflections) can trigger false movements and "disturbances".

    python choose_roi.py --video Iule3_2026-12-10      # part of the name -> rectangle with the mouse, ENTER

The rectangle is saved in rois.json under the given key (--key, by default the part of the name given) and
applies to every video whose name starts with that key (e.g. "Iule3" for the whole series).
"""
import argparse
import json

import cv2

import config as C
from common import list_videos, open_video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--key", help="start of the names of the videos concerned (default: --video)")
    ap.add_argument("--at", type=float, default=60, help="image taken at N seconds")
    a = ap.parse_args()
    vids = [v for v in list_videos() if a.video in v.name]
    if not vids:
        raise SystemExit(f"No video containing '{a.video}' in {C.DATA_DIR}")
    cap, fps, _ = open_video(vids[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.at * fps))
    ok, frame = cap.read()
    cap.release()
    r = cv2.selectROI("Chamber: draw a rectangle, then ENTER", frame, showCrosshair=False)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        raise SystemExit("No rectangle drawn.")
    rois = json.loads(C.ROIS.read_text()) if C.ROIS.exists() else {}
    rois[a.key or a.video] = [int(v) for v in r]
    C.ROIS.write_text(json.dumps(rois, indent=1))
    print(f"{a.key or a.video}: {list(r)} -> {C.ROIS}")


if __name__ == "__main__":
    main()
