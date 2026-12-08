"""Step 1b: remove the mites walking on the millipede.

A walking mite makes a small red spot like a moving leg. The difference: a leg moves on the spot, a mite
leaves a trail. The video is read again only around the moments when legs may have moved
(local_px >= the lowest leg threshold, without body movement, ± MITE_WINDOW_S); each spot is followed from
frame to frame, and the tracks that travel (see config.py, mites section) are mites. local_px, lx, ly and
move_px are then computed again without their pixels.

Outputs in results/<video>/:
  mites.parquet        corrected rows: row, local_px, lx, ly, move_px (without mites), mite_px
  mite_points.parquet  spots recognised as mites: row, x, y, area, track (for the control video)
  mite_tracks.csv      one mite track per row (start, duration, displacement, position)
Step 2 uses mites.parquet if it exists: run step 2 again after this step.

    python step1b_mites.py                                   (all videos)
    python step1b_mites.py --videos Iule1_2026-11-10 --minutes 60     (test)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd

import config as C
from common import Tracker, load_roi, open_video, read_in_background


def windows(m, fps, limit=None, threshold=C.LEG_THRESHOLD_MIN_PX):
    """Row intervals (start, end) to read again: possible leg activity without body movement, ± margin.
    threshold = lowest step-2 threshold of this video (removing pixels can only lower local_px: nothing can
    become active outside these windows)."""
    cand = (m.local_px.to_numpy() >= threshold) & (m.body_px.to_numpy() <= C.BODY_PX)
    if limit:
        cand[limit:] = False
    idx = np.flatnonzero(cand)
    if not len(idx):
        return []
    margin = int(C.MITE_WINDOW_S * fps)
    out, a, b = [], idx[0] - margin, idx[0] + margin
    for i in idx[1:]:
        if i - margin <= b:
            b = i + margin
        else:
            out.append((max(0, a), min(len(m) - 1, b))); a, b = i - margin, i + margin
    out.append((max(0, a), min(len(m) - 1, b)))
    # pieces of at most MITE_PIECE_MIN minutes
    n_max = int(C.MITE_PIECE_MIN * 60 * fps)
    res = []
    for a, b in out:
        while b - a + 1 > n_max:
            res.append((a, a + n_max - 1)); a += n_max
        res.append((a, b))
    return res


def link(comps, fps):
    """Tracks: links each spot to the nearest active track. comps = per frame, arrays of (k, x, y, area)."""
    tracks, active = [], []         # tracks: lists of (row, k, x, y, area)
    for row, c in comps:
        if len(c) == 0:
            active = [p for p in active if row - p[-1][0] <= C.MITE_GAP_FRAMES]
            continue
        free = list(range(len(c)))
        if active:
            ends = np.array([[p[-1][2], p[-1][3]] for p in active])
            d = np.hypot(c[:, 1][:, None] - ends[:, 0][None], c[:, 2][:, None] - ends[:, 1][None])
            pairs = np.argwhere(d < C.MITE_LINK_PX)
            pairs = pairs[np.argsort(d[pairs[:, 0], pairs[:, 1]])]
            taken_c, taken_p = set(), set()
            for i, j in pairs:
                if i in taken_c or j in taken_p:
                    continue
                taken_c.add(i); taken_p.add(j)
                active[j].append((row, int(c[i, 0]), c[i, 1], c[i, 2], c[i, 3]))
            free = [i for i in free if i not in taken_c]
        for i in free:
            p = [(row, int(c[i, 0]), c[i, 1], c[i, 2], c[i, 3])]
            tracks.append(p); active.append(p)
        active = [p for p in active if row - p[-1][0] <= C.MITE_GAP_FRAMES]
    return tracks


def is_mite(p, fps):
    q = np.array([(r[0], r[2], r[3]) for r in p])
    dur = (q[-1, 0] - q[0, 0]) / fps
    if dur < C.MITE_MIN_DURATION_S:
        return False
    net = np.hypot(q[-1, 1] - q[0, 1], q[-1, 2] - q[0, 2])
    path = np.hypot(np.diff(q[:, 1]), np.diff(q[:, 2])).sum()
    return net >= C.MITE_NET_PX and net / max(path, 1e-9) >= C.MITE_STRAIGHTNESS


class MiteTracker(Tracker):
    """Tracker reduced to what step 1b uses: move_px, change (moving pixels) and blocks.
    Same computations as Tracker.step for these three outputs; skips the body (body_px), the centre, the
    spread, local_px and the grid, which are not needed here. Checked: outputs identical to Tracker."""

    def step(self, grey):
        self.i += 1
        g = cv2.GaussianBlur(grey, (C.BLUR, C.BLUR), 0) if C.BLUR > 1 else grey
        self.hist_g.append(g)
        r = dict(move_px=0)
        self.change = None
        self.blocks = None
        if len(self.hist_g) > self.lag:
            before = self.hist_g[0]
            dg = cv2.subtract(g[::4, ::4], before[::4, ::4], dtype=cv2.CV_16S)
            med = float(np.median(dg))
            b_ = cv2.add(before, int(round(med))) if med >= 0 else cv2.subtract(before, int(round(-med)))
            _, ch = cv2.threshold(cv2.absdiff(g, b_), C.DIFF_THRESHOLD, 1, cv2.THRESH_BINARY)
            ch = cv2.bitwise_and(ch, self.mask8)
            if C.MIN_NEIGHBOURS > 1:
                neighbours = cv2.boxFilter(ch, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
                ch = cv2.bitwise_and(ch, (neighbours >= C.MIN_NEIGHBOURS).view(np.uint8))
            n = cv2.countNonZero(ch)
            r["move_px"] = n
            if n:
                b = self.b
                it = cv2.integral(ch[:self.nby * b, :self.nbx * b])[::b, ::b]
                self.blocks = (it[1:, 1:] - it[:-1, 1:] - it[1:, :-1] + it[:-1, :-1]).astype(np.float32)
            self.change = ch
        return r


def components(ch):
    """connectedComponentsWithStats restricted to the columns that contain moving pixels. Only columns are
    cropped (all rows kept): spot labels, areas and boxes identical to the full image (checked); the x centre
    is recomputed from the integer sum, as OpenCV does, so identical to the bit.
    Returns n, lab (columns x0..x0+w), st, cen, (x0, 0)."""
    x0, _, w, _ = cv2.boundingRect(ch)
    if w == 0:
        return 1, None, np.zeros((1, 5), np.int32), np.zeros((1, 2)), (0, 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats(np.ascontiguousarray(ch[:, x0:x0 + w]), connectivity=8)
    st = st.copy()
    st[:, 0] += x0
    cen = cen.copy()
    area = st[1:, 4].astype(np.float64)
    cen[1:, 0] = (np.rint(cen[1:, 0] * area) + x0 * area) / area
    return n, lab, st, cen, (x0, 0)


def piece(args, fast=True):
    """Processes rows a..b (+ 10 s of context on each side for the tracks)."""
    video, first, a, b, n_tot, fps = args
    cv2.setNumThreads(2)   # several windows in parallel: each one should not take all the cores
    roi = load_roi(video)
    ctx = int(10 * fps)
    a0, b0 = max(0, a - ctx), min(n_tot - 1, b + ctx)
    read_from = max(0, a0 - int(2 * fps))               # tracker history
    cap, _, _ = open_video(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first + read_from)
    tr = None
    comps, block_img, move = [], {}, {}
    amin, amax = C.MITE_AREA_PX
    for row, g in enumerate(read_in_background(cap, b0 - read_from + 1, roi), start=read_from):
        if tr is None:
            tr = (MiteTracker if fast else Tracker)(fps, g.shape, roi)
            bs, nbx, nby = tr.b, tr.nbx, tr.nby
        r = tr.step(g)
        if row < a0 or tr.change is None:
            continue
        ch = tr.change
        if fast:
            n, lab, st, cen, (ox, oy) = components(ch)
        else:
            n, lab, st, cen = cv2.connectedComponentsWithStats(ch, connectivity=8)
            ox = oy = 0
        ok = np.flatnonzero((st[1:, 4] >= amin) & (st[1:, 4] <= amax)) + 1
        comps.append((row, np.c_[ok, cen[ok], st[ok, 4]] if len(ok) else np.zeros((0, 4))))
        if len(ok) and tr.blocks is not None:
            # pixels of each candidate spot, counted per small block (as in Tracker), inside its box only
            lbs, blks, cnts = [], [], []
            for k in ok:
                x, y, w, h = st[k, :4]
                yy, xx = np.nonzero(lab[y - oy:y - oy + h, x - ox:x - ox + w] == k)
                yy += y; xx += x
                keep = (yy < nby * bs) & (xx < nbx * bs)
                u, c_ = np.unique((yy[keep] // bs) * nbx + xx[keep] // bs, return_counts=True)
                lbs.append(np.full(len(u), k)); blks.append(u); cnts.append(c_)
            bl = tr.blocks.ravel()
            nz = np.flatnonzero(bl)
            block_img[row] = (np.concatenate(lbs), np.concatenate(blks), np.concatenate(cnts),
                              nz.astype(np.int32), bl[nz].astype(np.int32))
            move[row] = r["move_px"]
    cap.release()
    if tr is None:
        return None
    tracks = link(comps, fps)
    mites = [p for p in tracks if is_mite(p, fps)]
    # spots close to a mite track (the same mite seen intermittently)
    mite = {}                                           # row -> set(labels)
    pts = {}
    for t, p in enumerate(mites):
        for row, k, x, y, s in p:
            mite.setdefault(row, set()).add(k)
            pts[(row, k)] = (row, x, y, s, t)
    if mites:
        ref = np.array([(r[0], r[2], r[3]) for p in mites for r in p])
        dl = int(C.MITE_NEAR_S * fps)
        for row, c in comps:
            if not len(c):
                continue
            near = ref[np.abs(ref[:, 0] - row) <= dl]
            if not len(near):
                continue
            d = np.hypot(c[:, 1][:, None] - near[:, 1][None], c[:, 2][:, None] - near[:, 2][None]).min(1)
            for rr in c[d <= C.MITE_NEAR_PX]:
                k = int(rr[0])
                if k not in mite.get(row, set()):
                    mite.setdefault(row, set()).add(k)
                    pts[(row, k)] = (row, rr[1], rr[2], rr[3], -1)
    # local_px computed again without the mites, only for the rows a..b concerned
    rows = []
    for row, ks in mite.items():
        if not (a <= row <= b) or row not in block_img:
            continue
        lb, blk, cnt, nz, val = block_img[row]
        sel = np.isin(lb, list(ks))
        blocks = np.zeros(nby * nbx, np.float32)
        blocks[nz] = val
        np.subtract.at(blocks, blk[sel], cnt[sel])
        loc = cv2.boxFilter(blocks.reshape(nby, nbx), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        _, vmax, _, (bx, by) = cv2.minMaxLoc(loc)
        removed = int(cnt[sel].sum())
        rows.append(dict(row=row, local_px=int(vmax), lx=(bx + 0.5) * bs if vmax > 0 else np.nan,
                         ly=(by + 0.5) * bs if vmax > 0 else np.nan, move_px=move[row] - removed, mite_px=removed))
    traces = [dict(start_row=p[0][0], end_row=p[-1][0], x0=p[0][2], y0=p[0][3], x1=p[-1][2], y1=p[-1][3],
                   n_points=len(p)) for p in mites if a <= p[0][0] <= b]
    points = [v for (row, _), v in pts.items() if a <= row <= b]
    return dict(a=a, b=b, rows=rows, traces=traces, points=points, move=move, nbx=nbx, nby=nby, bs=bs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*", help="filter: parts of video names")
    ap.add_argument("--minutes", type=float, help="test: only the first N minutes")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    a = ap.parse_args()
    folders = sorted(p.parent for p in C.OUT_DIR.glob("*/measures.parquet"))
    if a.videos:
        folders = [d for d in folders if any(s_ in d.name for s_ in a.videos)]
    jobs, infos = [], {}
    for d in folders:
        meta = json.loads((d / "video.json").read_text(encoding="utf-8"))
        fps = float(meta["fps"])
        m = pd.read_parquet(d / "measures.parquet", columns=["local_px", "body_px"])
        lim = int(a.minutes * 60 * fps) if a.minutes else None
        fs = d / "thresholds.json"
        thr = (min(json.loads(fs.read_text())["threshold_by_cycle_position"]) if fs.exists() else C.LEG_THRESHOLD_MIN_PX)
        win = windows(m, fps, lim, thr)
        infos[d] = dict(n=0, res=[], todo=len(win), h=sum(b - a_ + 1 for a_, b in win) / fps / 3600)
        print(f"{d.name}: {len(win)} windows, {infos[d]['h']:.1f} h of video to re-read", flush=True)
        jobs += [(d, (meta["video"], int(meta.get("first_frame", 0)), a_, b, len(m), fps)) for a_, b in win]
    jobs.sort(key=lambda j: -(j[1][3] - j[1][2]))          # longest first
    t0, done, total = time.time(), 0, sum(j[1][3] - j[1][2] + 1 for j in jobs)
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(piece, j[1]): j[0] for j in jobs}
        for k, f in enumerate(as_completed(fut), 1):
            d = fut[f]
            infos[d]["res"].append(f.result())
            done += f.result()["b"] - f.result()["a"] + 1 if f.result() else 0
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} windows, {100 * done / total:.0f} % of frames ({(time.time() - t0) / 60:.0f} min)", flush=True)
    for d, inf in infos.items():
        res = [r for r in inf["res"] if r]
        rows = pd.DataFrame([l for r in res for l in r["rows"]],
                            columns=["row", "local_px", "lx", "ly", "move_px", "mite_px"]).sort_values("row")
        rows.to_parquet(d / "mites.parquet", index=False)
        pts = pd.DataFrame([p for r in res for p in r["points"]], columns=["row", "x", "y", "area", "track"])
        pts.sort_values("row").to_parquet(d / "mite_points.parquet", index=False)
        meta = json.loads((d / "video.json").read_text(encoding="utf-8"))
        tr = pd.DataFrame([t for r in res for t in r["traces"]],
                          columns=["start_row", "end_row", "x0", "y0", "x1", "y1", "n_points"])
        tr["duration_s"] = (tr.end_row - tr.start_row) / float(meta["fps"])
        tr["net_px"] = np.hypot(tr.x1 - tr.x0, tr.y1 - tr.y0)
        tr.sort_values("start_row").to_csv(d / "mite_tracks.csv", index=False)
        print(f"DONE {d.name}: {len(tr)} mite tracks, {len(rows)} frames corrected "
              f"({(rows.mite_px > 0).sum() / float(meta['fps']) / 60:.0f} min with mite pixels)", flush=True)


if __name__ == "__main__":
    main()
