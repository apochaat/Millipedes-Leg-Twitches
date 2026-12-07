"""Step 3: control video of the detection.

Left: the image with the moving pixels of the chamber in red (exactly those counted in step 1). Middle: the raw
video. Top: time, DAY or NIGHT, and the state of the legs (MOVEMENT / TWITCH / STILL / DISTURBANCE). Bottom: the
leg signal over the last 20 seconds, with the threshold. Right: a x3 zoom (detection on top, raw below) on the
most active place; its square is drawn on both panels, in colour during a twitch or a movement.

    python step3_video.py --video Iule1_2026-11-09 --start 04:00:00 --duration 60   # an excerpt (camera clock)
    python step3_video.py --video Iule1_2026-11-09 --start 42000 --duration 60      # ... or seconds from the start
    python step3_video.py --video Iule1_2026-11-09 --montage 20                     # 20 twitches + 5 movements, ± 4 s
    python step3_video.py --video Iule1_2026-11-09 --montage 20 --speed 0.5         # half speed
    python step3_video.py --video Iule1_2026-11-09 --mites 20                       # 20 events removed as mites
Mites recognised in step 1b are drawn in cyan (they do not count).

Output: results/<video>/videos/*.mp4 (montage_*.mp4, clip_*.mp4)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C
from common import Tracker, crop, load_roi, open_video, text

ALPHA = 0.65
COLOURS = {"movement": (40, 40, 255), "twitch": (0, 165, 255), "still": (80, 200, 80),
           "disturbance": (180, 180, 180), "absent": (120, 120, 120)}
PANEL_H = 540
CURVE_H = 130
CURVE_WINDOW_S = 20
BEFORE_S, AFTER_S = 4.0, 4.0
ZOOM_PX = 180              # side of the zoomed square around the most active place


def find(name):
    ds = [p.parent for p in C.OUT_DIR.glob("*/states.parquet") if name in p.parent.name]
    if len(ds) != 1:
        raise SystemExit(f"'{name}' matches {len(ds)} processed videos: {[d.name for d in ds]}")
    return ds[0]


def curve(states, i, fps, thr, width):
    """Bottom strip: local_px over the last 20 seconds, coloured by state, and the threshold."""
    img = np.full((CURVE_H, width, 3), 25, np.uint8)
    n = int(CURVE_WINDOW_S * fps)
    s = max(0, i - n + 1)
    px = states.local_px.to_numpy()[s:i + 1]
    st = states.state.to_numpy()[s:i + 1]
    ymax = max(thr * 4, 1.0)
    y = lambda v: int(CURVE_H - 8 - min(v, ymax) / ymax * (CURVE_H - 28))
    x = lambda j: int((j + n - len(px)) / max(1, n - 1) * (width - 1))
    cv2.line(img, (0, y(thr)), (width - 1, y(thr)), (0, 200, 255), 1, cv2.LINE_AA)
    text(img, "threshold", (6, y(thr) - 4), 0.4, (0, 200, 255))
    for j in range(1, len(px)):
        cv2.line(img, (x(j - 1), y(px[j - 1])), (x(j), y(px[j])), COLOURS.get(st[j], (255, 255, 255)), 2, cv2.LINE_AA)
    text(img, f"moving pixels in the most active {C.LOCAL_WINDOW_PX} px window (last {CURVE_WINDOW_S} s)", (6, 16), 0.45)
    return img


def render(video, roi, states, thr, fps, start, end, writer, title="", first_frame=0, mites=None):
    """Writes rows start..end of states (video frame = first_frame + row). The tracker starts 2 s earlier
    to have its history."""
    cap, _, _ = open_video(video)
    read_from = max(0, start - int(2 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame + read_from)
    tr = None
    st = states.state.to_numpy()
    times = pd.DatetimeIndex(states.time)
    day = states.day.to_numpy()
    centre = None
    for i in range(read_from, min(end, len(states) - 1) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        g = crop(frame, roi)
        if tr is None:
            tr = Tracker(fps, g.shape, roi)
        m = tr.step(g)
        # the zoom follows the most active window when it is above threshold, otherwise stays in place
        if m is not None and m.get("local_px", 0) >= thr and np.isfinite(m.get("lx", np.nan)):
            centre = (int(m["lx"]), int(m["ly"]))
        if i < start:
            continue
        raw = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        ann = raw.copy()
        ch = tr.change_mask()
        mite = None
        if ch is not None and mites is not None and i in mites.index:
            # spots recognised as mites (step 1b): in cyan, they do not count
            p = mites.loc[[i]]
            n_, lab_, st_, cen_ = cv2.connectedComponentsWithStats(ch.astype(np.uint8), connectivity=8)
            if n_ > 1:
                d_ = np.hypot(cen_[1:, 0][:, None] - p.x.to_numpy()[None], cen_[1:, 1][:, None] - p.y.to_numpy()[None])
                ks = 1 + np.flatnonzero(d_.min(1) < 2)
                if len(ks):
                    mite = np.isin(lab_, ks)
                    ch = ch & ~mite
        if ch is not None:
            # thickened for display only (otherwise invisible once the image is reduced)
            ch = cv2.dilate(ch.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ann[ch] = (ann[ch] * (1 - ALPHA) + np.array([0, 0, 255]) * ALPHA).astype(np.uint8)
        if mite is not None:
            mite = cv2.dilate(mite.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ann[mite] = (ann[mite] * (1 - ALPHA) + np.array([255, 255, 0]) * ALPHA).astype(np.uint8)
        f = PANEL_H / g.shape[0]
        wp = int(round(g.shape[1] * f))
        e = st[i]
        # zoom: detection on top, raw video below, same square
        cz = centre or (g.shape[1] // 2, g.shape[0] // 2)
        x0 = int(np.clip(cz[0] - ZOOM_PX // 2, 0, g.shape[1] - ZOOM_PX))
        y0 = int(np.clip(cz[1] - ZOOM_PX // 2, 0, g.shape[0] - ZOOM_PX))
        hz = PANEL_H // 2
        za = cv2.resize(ann[y0:y0 + ZOOM_PX, x0:x0 + ZOOM_PX], (hz, hz), interpolation=cv2.INTER_NEAREST)
        zb = cv2.resize(raw[y0:y0 + ZOOM_PX, x0:x0 + ZOOM_PX], (hz, hz), interpolation=cv2.INTER_CUBIC)
        zoom = np.vstack([za, zb])
        cv2.line(zoom, (0, hz), (hz - 1, hz), (255, 255, 255), 1)
        cv2.line(zoom, (0, 0), (0, PANEL_H - 1), (255, 255, 255), 2)
        text(zoom, "zoom x3: detection", (8, 20), 0.5)
        text(zoom, "zoom x3: raw", (8, hz + 20), 0.5)
        ann = cv2.resize(ann, (wp, PANEL_H), interpolation=cv2.INTER_AREA)
        raw = cv2.resize(raw, (wp, PANEL_H), interpolation=cv2.INTER_AREA)
        col = COLOURS.get(e, (255, 255, 255)) if e in ("twitch", "movement") else (255, 255, 255)
        for im in (ann, raw):  # zoom square, coloured during a twitch / movement
            cv2.rectangle(im, (int(x0 * f), int(y0 * f)), (int((x0 + ZOOM_PX) * f), int((y0 + ZOOM_PX) * f)), col,
                          2 if e in ("twitch", "movement") else 1)
        cv2.line(raw, (0, 0), (0, PANEL_H - 1), (255, 255, 255), 2)
        top = np.hstack([ann, raw, zoom])
        text(top, f"{times[i]:%Y-%m-%d %H:%M:%S}", (12, 104), 0.9, (255, 255, 255), 2)
        text(top, "DAY" if day[i] else "NIGHT", (12, 136), 0.8, (0, 230, 255) if day[i] else (255, 160, 90), 2)
        text(top, e.upper(), (12, 170), 0.9, COLOURS.get(e, (255, 255, 255)), 2)
        text(top, f"{int(states.local_px.iat[i])} px", (12, 196), 0.55)
        if mite is not None:
            text(top, "MITE (cyan, ignored)", (12, 224), 0.6, (255, 255, 0), 2)
        if title:
            text(top, title, (12, PANEL_H - 14), 0.6)
        text(top, "detection", (wp - 110, 26), 0.6)
        text(top, "raw video", (2 * wp - 120, 26), 0.6)
        writer.write(np.vstack([top, curve(states, i, fps, thr, top.shape[1])]))
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="part of the video name")
    ap.add_argument("--start", help="HH:MM:SS (camera clock) or seconds from the start")
    ap.add_argument("--duration", type=float, default=60, help="seconds")
    ap.add_argument("--montage", type=int, help="number of twitches to show (+ a few movements)")
    ap.add_argument("--mites", type=int, help="montage of N events removed as mites (step 1b)")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()

    d = find(a.video)
    meta = json.loads((d / "video.json").read_text(encoding="utf-8"))
    thr = json.loads((d / "thresholds.json").read_text(encoding="utf-8"))["local_px_threshold"]
    fps = float(meta["fps"])
    video = Path(meta["video"])
    roi = load_roi(video)
    states = pd.read_parquet(d / "states.parquet")
    (d / "videos").mkdir(exist_ok=True)

    fp = d / "mite_points.parquet"
    mites = pd.read_parquet(fp).set_index("row").sort_index() if fp.exists() else None
    pieces = []
    if a.mites:
        me = pd.read_csv(d / "mite_events.csv")
        me = me.iloc[np.unique(np.linspace(0, len(me) - 1, min(a.mites, len(me))).astype(int))] if len(me) else me
        for j, r in enumerate(me.itertuples(), 1):
            s = max(0, r.row_start - int(BEFORE_S * fps))
            pieces.append((s, min(r.row_end, r.row_start + int(10 * fps)) + int(AFTER_S * fps), f"removed as mite {j}/{len(me)}"))
        out = d / "videos" / f"montage_{len(me)}_removed_mites.mp4"
    elif a.montage:
        ev = pd.read_csv(d / "events.csv")
        tw = ev[ev.type == "twitch"]
        mv = ev[ev.type == "movement"]
        tw = tw.iloc[np.unique(np.linspace(0, len(tw) - 1, min(a.montage, len(tw))).astype(int))] if len(tw) else tw
        mv = mv.iloc[np.unique(np.linspace(0, len(mv) - 1, min(5, len(mv))).astype(int))] if len(mv) else mv
        for name, sel in (("twitch", tw), ("movement", mv)):
            for j, r in enumerate(sel.itertuples(), 1):
                s = max(0, r.row_start - int(BEFORE_S * fps))
                e = min(r.row_end, r.row_start + int(10 * fps)) + int(AFTER_S * fps)
                pieces.append((r.row_start, s, e, f"{name} {j}/{len(sel)}"))
        pieces = [p[1:] for p in sorted(pieces)]
        out = d / "videos" / f"montage_{len(tw)}_twitches.mp4"
    else:
        if a.start is None:
            raise SystemExit("Give --start (and --duration), --montage or --mites")
        if ":" in a.start:
            h = pd.DatetimeIndex(states.time)
            target = pd.Timestamp(f"{h[0]:%Y-%m-%d} {a.start}")
            if target < h[0]:
                target += pd.Timedelta(days=1)
            s = int(np.searchsorted(h, target))
        else:
            s = int(float(a.start) * fps) - int(meta.get("first_frame", 0))
        e = s + int(a.duration * fps)
        pieces = [(s, e, "")]
        out = d / "videos" / f"clip_{pd.Timestamp(states.time.iat[min(s, len(states) - 1)]):%Y-%m-%d_%H-%M-%S}_{int(a.duration)}s.mp4"

    width = 2 * int(round(meta["width"] * PANEL_H / meta["height"])) + PANEL_H // 2  # 2 panels + zoom
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps * a.speed, (width, PANEL_H + CURVE_H))
    for k, (s, e, title) in enumerate(pieces, 1):
        print(f"  clip {k}/{len(pieces)}  {title}", flush=True)
        render(video, roi, states, thr, fps, s, e, writer, title, int(meta.get("first_frame", 0)), mites)
    writer.release()
    print(out)


if __name__ == "__main__":
    main()
