"""Step 2b: shape of the movement of each twitch, to remove the mites that step 1b does not catch
(mites that move on the spot instead of walking).

For each twitch, the image in the middle of the twitch is compared with the image SHAPE_LAG_S earlier, in a
square of 2 x SHAPE_HALF_PX around the twitch: pixels changing by more than SHAPE_DIFF grey levels, spots of at
least SHAPE_MIN_AREA px. A leg or an antenna gives several elongated streaks; a mite one or two small round
spots. Elongation of a spot = sqrt(largest / smallest eigenvalue) of the covariance of its pixel coordinates.
    at most MITE_MAX_SPOTS spots AND the most elongated has elongation < MITE_MAX_ELONGATION  ->  mite_shape

Outputs in results/<video>/:
  events.csv       columns n_spots, max_elongation, moving_area_px, mite_shape added
  rest_bouts.csv   n_twitches, twitches_per_min, longest_quiet_s computed again without the mite-shaped twitches
  intervals.csv    computed again without the mite-shaped twitches
Steps 3 (--montage), 4 and 5 then leave the mite-shaped twitches out. Running step 2 again resets these files:
run step 2b again after it.

    python step2b_mite_shape.py
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C
from common import crop, load_roi, open_video


def shape(im0, im1, X, Y):
    """n_spots, max_elongation, area of the moving pixels in the square around (X, Y) (grey images)."""
    H, W = im0.shape[:2]
    h = C.SHAPE_HALF_PX
    x0, x1, y0, y1 = max(0, X - h), min(W, X + h), max(0, Y - h), min(H, Y + h)
    if x1 <= x0 or y1 <= y0:
        return 0, 0.0, 0
    g = [cv2.GaussianBlur(im[y0:y1, x0:x1], (3, 3), 0).astype(np.int16) for im in (im0, im1)]
    m = (np.abs(g[1] - g[0]) > C.SHAPE_DIFF).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    nb, el, area = 0, 0.0, 0
    for k in range(1, n):
        if st[k, 4] < C.SHAPE_MIN_AREA:
            continue
        ys, xs = np.nonzero(lab == k)
        c = np.cov(np.vstack([xs, ys]).astype(float)) if len(xs) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(c))
        nb += 1
        area += int(st[k, 4])
        el = max(el, float(np.sqrt(ev[1] / max(ev[0], 0.25 / 12))))   # 0.25 / 12: variance of a single pixel
    return nb, el, area


def one_video(folder):
    folder = Path(folder)
    cv2.setNumThreads(1)
    meta = json.loads((folder / "video.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(folder / "events.csv")
    ev = ev.drop(columns=[c for c in ("n_spots", "max_elongation", "moving_area_px", "mite_shape") if c in ev])
    tw = ev[ev.type == "twitch"]
    roi = load_roi(meta["video"])
    cap, fps, n = open_video(meta["video"])
    lag = max(1, int(round(C.SHAPE_LAG_S * fps)))
    mid = (tw.frame_start + tw.frame_end) // 2
    needed = {}
    for k, f in mid.items():
        needed.setdefault(max(0, f - lag), []).append(("before", k))
        needed.setdefault(f, []).append(("middle", k))
    targets = sorted(needed)
    images, res = {}, {}
    f, i = 0, 0
    # one pass through the video (fast grab, decode only the frames needed)
    while i < len(targets) and cap.grab():
        if f == targets[i]:
            ok, img = cap.retrieve()
            if ok:
                g = crop(img, roi)
                for what, k in needed[f]:
                    if what == "before":
                        images[k] = g
                    elif k in images:
                        res[k] = shape(images.pop(k), g, int(ev.at[k, "x"]), int(ev.at[k, "y"]))
            i += 1
        f += 1
    cap.release()
    for j, c in enumerate(("n_spots", "max_elongation", "moving_area_px")):
        ev[c] = [res[k][j] if k in res else np.nan for k in ev.index]
    ev["mite_shape"] = ((ev.type == "twitch") & (ev.n_spots <= C.MITE_MAX_SPOTS)
                        & (ev.max_elongation < C.MITE_MAX_ELONGATION))
    ev.to_csv(folder / "events.csv", index=False)

    # rest bouts and twitch-free intervals without the mite-shaped twitches (same rules as step 2)
    rest = pd.read_csv(folder / "rest_bouts.csv", parse_dates=["start", "end"])
    keep = ev[(ev.type == "twitch") & ~ev.mite_shape].start_s.to_numpy()
    inter = []
    for r in rest.itertuples():
        t0, t1 = r.start_s, r.start_s + r.duration_s
        tws = np.sort(keep[(keep >= t0) & (keep < t1)])
        edges = np.concatenate([[t0], tws, [t1]])
        gaps = np.diff(edges)
        for j, g in enumerate(gaps):
            kind = ("start-end" if len(tws) == 0 else "start-twitch" if j == 0
                    else "twitch-end" if j == len(gaps) - 1 else "twitch-twitch")
            inter.append(dict(rest_bout=r.rest_bout, start=r.start + pd.to_timedelta(edges[j] - t0, unit="s"),
                              start_s=edges[j], duration_s=g, kind=kind))
        rest.loc[r.Index, ["n_twitches", "twitches_per_min", "longest_quiet_s"]] = \
            [len(tws), len(tws) / r.duration_s * 60, float(gaps.max())]
    rest.to_csv(folder / "rest_bouts.csv", index=False)
    pd.DataFrame(inter, columns=["rest_bout", "start", "start_s", "duration_s", "kind"]).to_csv(
        folder / "intervals.csv", index=False)
    n_tw = int((ev.type == "twitch").sum())
    n_m = int(ev.mite_shape.sum())
    return f"{folder.name}: {n_tw} twitches, {n_m} with a mite shape ({100 * n_m / max(1, n_tw):.0f} %)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*", help="filter: parts of video names")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    a = ap.parse_args()
    folders = sorted(p.parent for p in C.OUT_DIR.glob("*/events.csv"))
    if a.videos:
        folders = [d for d in folders if any(s in d.name for s in a.videos)]
    if not folders:
        raise SystemExit("Nothing to process: run step2_states.py first")
    with ProcessPoolExecutor(min(a.workers, len(folders))) as ex:
        for i, msg in enumerate(ex.map(one_video, folders), 1):
            print(f"  [{i}/{len(folders)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
