"""Step 1: movement measured frame by frame in the chamber (see common.Tracker).

  - move_px   moving pixels: |I(t) - I(t - LAG_S)| > DIFF_THRESHOLD (after blur, removal of the global change
              of brightness and of isolated pixels). The camera clock is ignored.
  - cx, cy, spread_px   where they are (centre and spread, px in the cropped image)
  - local_px, lx, ly    moving pixels in the local window (48 px) that holds the most, and where
                        (this is the signal used to detect twitches)
  - body_px   change in 1 s of the image reduced x0.25 (the body, not the thin legs)
  - lum, move_frac      to find disturbances (light, someone in front of the camera)

    python step1_measure.py                     # all videos of config.DATA_DIR (+ EXTRA_VIDEOS)
    python step1_measure.py --videos Iule1      # only the videos whose name contains "Iule1"
    python step1_measure.py --minutes 5         # quick test on the first 5 minutes
    python step1_measure.py --start 12 --minutes 30   # 30 min from 12 h into the video (test)
    python step1_measure.py --resume            # skip the videos already measured

Videos are cut into pieces of PIECE_H hours processed in parallel (WORKERS at a time), then joined back
(identical to a single pass): a long video does not finish alone long after the others.

Outputs in results/<video>/:
  measures.parquet   the measures above, one row per frame
  grid.npy           for each frame, moving pixels per cell of LOCAL_WINDOW_PX (capped at 255): step 2 can be
                     redone another way (mask an area, other window...) without reading the videos again,
                     which is the long part
  video.json         video path, animal, fps, number of frames, ROI
  roi_preview.png    the analysed area
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C
from common import Tracker, animal, frame_times, list_videos, load_roi, open_video, read_in_background


def roi_preview(frame, roi, mask, path):
    """Control image: the analysed area bright, the rest darkened."""
    img = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    area = np.zeros(img.shape[:2], bool)
    x, y, w, h = roi or (0, 0, img.shape[1], img.shape[0])
    area[y:y + h, x:x + w] = mask
    img[~area] = (img[~area] * 0.3).astype(np.uint8)
    cv2.imwrite(str(path), img)


COLS = dict(frame=np.int32, move_px=np.int32, cx=np.float32, cy=np.float32, spread_px=np.float32,
            body_px=np.int32, lum=np.float32, move_frac=np.float32, local_px=np.int32,
            lx=np.float32, ly=np.float32)


def piece(args):
    """Measures frames [a, b) of a video -> results/<video>/parts/part_XX.parquet and part_XX_grid.npy.
    The tracker starts a little before a to have its history: the result is identical to a single pass."""
    cv2.setNumThreads(2)   # several pieces in parallel: each one should not take all the cores
    path, a, b, k, nk = args
    path = Path(path)
    parts = C.OUT_DIR / path.stem / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    cap, fps, _ = open_video(path)
    roi = load_roi(path)
    warmup = min(a, int(round((C.BODY_WINDOW_S + C.LAG_S) * fps)) + 2)
    first = a - warmup
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    n = b - a
    data = {c: np.zeros(n, t) for c, t in COLS.items()}
    grid = None
    tr = None
    done = 0
    t0 = time.time()
    every = max(1, n // 4)
    for i, g in enumerate(read_in_background(cap, warmup + n, roi)):
        if tr is None:
            tr = Tracker(fps, g.shape, roi)
        r = tr.step(g)
        j = i - warmup
        if j < 0:
            continue
        r["frame"] = a + j
        if grid is None:
            grid = np.zeros((n,) + tr.grid.shape, np.uint8)
        grid[j] = tr.grid
        for c in COLS:
            data[c][j] = r[c]
        done = j + 1
        if j % every == 0 and j:
            v = j / (time.time() - t0)
            print(f"  {path.name} part {k + 1}/{nk}: {100 * j // n} %  ({v:.0f} frames/s, "
                  f"~{(n - j) / v / 60:.0f} min left)", flush=True)
    cap.release()
    pd.DataFrame({c: v[:done] for c, v in data.items()}).to_parquet(parts / f"part_{k:02d}.parquet", index=False)
    np.save(parts / f"part_{k:02d}_grid.npy", grid[:done] if grid is not None else np.zeros((0, 1, 1), np.uint8))
    info = dict(W=int(tr.W), H=int(tr.H), cell=int(tr.b * 3)) if tr else {}
    return str(path), k, nk, done, n, time.time() - t0, info


def assemble(path, first_frame, nk, info):
    """Joins the pieces of a video: measures.parquet, grid.npy, video.json, roi_preview.png."""
    path = Path(path)
    out_dir = C.OUT_DIR / path.stem
    parts = out_dir / "parts"
    cap, fps, n_tot = open_video(path)
    roi = load_roi(path)
    df = pd.concat([pd.read_parquet(parts / f"part_{k:02d}.parquet") for k in range(nk)], ignore_index=True)
    times = frame_times(path, int(df.frame.max()) + 1, fps)
    df.insert(1, "time", times[df.frame.to_numpy()])
    df.insert(2, "t_s", df.frame / fps)
    df.to_parquet(out_dir / "measures.parquet", index=False)
    files = [parts / f"part_{k:02d}_grid.npy" for k in range(nk)]
    shapes = []
    for f in files:
        with open(f, "rb") as fh:
            v = np.lib.format.read_magic(fh)
            shape, _, _ = np.lib.format._read_array_header(fh, v)
        shapes.append(shape)
    cell_shape = next(t for t in shapes if t[0])[1:]
    out = np.lib.format.open_memmap(out_dir / "grid.npy", mode="w+", dtype=np.uint8,
                                    shape=(sum(t[0] for t in shapes),) + cell_shape)
    i = 0
    for f, t in zip(files, shapes):
        if t[0]:
            out[i:i + t[0]] = np.load(f)   # loaded whole (< 100 MB): the file is closed at once
            i += t[0]
    out.flush()
    del out
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    ok, frame = cap.read()
    cap.release()
    if ok and info:
        tr = Tracker(fps, (info["H"], info["W"]), roi)
        roi_preview(frame, roi, tr.mask, out_dir / "roi_preview.png")
    meta = dict(video=str(path), animal=animal(path), fps=fps, n_frames=len(df), first_frame=first_frame, roi=roi,
                grid_cell_px=info.get("cell"), width=info.get("W"), height=info.get("H"))
    pd.Series(meta).to_json(out_dir / "video.json", force_ascii=False, indent=1)
    for f in parts.iterdir():
        f.unlink()
    parts.rmdir()
    return len(df)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*", help="filter: parts of video names")
    ap.add_argument("--minutes", type=float, help="process only the first N minutes (test)")
    ap.add_argument("--start", type=float, help="start N hours into the video (test)")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    ap.add_argument("--piece-hours", type=float, default=C.PIECE_H, help="hours of video per piece")
    ap.add_argument("--resume", action="store_true", help="skip the videos already measured")
    a = ap.parse_args()
    vids = list_videos()
    if a.videos:
        vids = [v for v in vids if any(s in v.name for s in a.videos)]
    if a.resume:                        # skip the videos already joined (measures.parquet)
        vids = [v for v in vids if not (C.OUT_DIR / v.stem / "measures.parquet").exists()]
    if not vids:
        raise SystemExit(f"No {C.VIDEO_GLOB} video to process in {C.DATA_DIR}")
    jobs, firsts = [], {}
    for v in vids:
        cap, fps, n = open_video(v)
        cap.release()
        p0 = int((a.start or 0) * 3600 * fps)
        p1 = n if not a.minutes else min(n, p0 + int(a.minutes * 60 * fps))
        nk = max(1, int(np.ceil((p1 - p0) / (a.piece_hours * 3600 * fps))))
        edges = np.linspace(p0, p1, nk + 1).astype(int)
        firsts[str(v)] = p0
        jobs += [(str(v), int(edges[k]), int(edges[k + 1]), k, nk) for k in range(nk)]
    jobs.sort(key=lambda j: j[1] - j[2])   # longest first
    print(f"{len(vids)} video(s), {len(jobs)} part(s), {a.workers} at a time -> {C.OUT_DIR}", flush=True)
    t0 = time.time()
    finished, infos = {}, {}
    res = (map(piece, jobs) if a.workers <= 1 or len(jobs) == 1
           else Pool(min(a.workers, len(jobs))).imap_unordered(piece, jobs))
    for path, k, nk, done, n, dur, info in res:
        name = Path(path).name
        print(f"OK {name} part {k + 1}/{nk}: {done} frames in {dur / 60:.1f} min"
              + (f"  (end of video at {done}/{n})" if done < n else ""), flush=True)
        finished[path] = finished.get(path, 0) + 1
        infos[path] = info or infos.get(path, {})
        if finished[path] == nk:
            nf = assemble(path, firsts[path], nk, infos[path])
            print(f"DONE {name}: {nf} frames  ({(time.time() - t0) / 60:.0f} min since start)", flush=True)


if __name__ == "__main__":
    main()
