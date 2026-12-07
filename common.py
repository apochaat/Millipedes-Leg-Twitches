"""Shared tools: time of each frame, ROI, day / night, text, and the Tracker that measures leg movement
frame by frame (used identically by the measurement step and by the control videos)."""
import datetime as dt
import json
import re
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C

_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})(?:-(\d{1,3}))?")


# ---------------------------------------------------------------- videos and time

def start_time(path):
    """Recording start read from the file name, e.g. '..._2026-11-25_06-45-09-483_bottom.avi'."""
    m = _TIME.search(Path(path).name)
    if not m:
        return None
    y, mo, d, h, mi, s, ms = m.groups()
    return dt.datetime(int(y), int(mo), int(d), int(h), int(mi), int(s),
                       int((ms or "0").ljust(3, "0")) * 1000)


def animal(path):
    """Animal name = what comes before the date in the file name ('Iule3_2026-...' -> 'Iule3')."""
    name = Path(path).name
    m = _TIME.search(name)
    return (name[:m.start()] if m else Path(path).stem).strip(" _-") or Path(path).stem


def list_videos(folder=None):
    vids = sorted(Path(folder or C.DATA_DIR).glob(C.VIDEO_GLOB))
    if folder is None:
        for d, pattern in getattr(C, "EXTRA_VIDEOS", []):
            vids += sorted(Path(d).glob(pattern))
    return sorted(vids, key=lambda v: (animal(v), start_time(v) or dt.datetime.min))


def frame_times(path, n, fps):
    """Time of each frame: the camera *_Timers.txt file if it exists, otherwise start + i / fps."""
    start = start_time(path)
    timers = Path(path).with_name(Path(path).stem + "_Timers.txt")
    t = None
    if timers.exists():
        try:
            df = pd.read_csv(timers, sep="\t", skiprows=1)
            t = pd.to_datetime(df.iloc[:, 1], format="%Y-%m-%d_%H-%M-%S.%f").to_numpy()
        except Exception as e:  # damaged file: fall back on fps
            print(f"  {timers.name} unreadable ({e}) -> time = start + i / fps")
            t = None
    if t is None or len(t) == 0:
        base = np.datetime64(start or dt.datetime(2000, 1, 1))
        return base + (np.arange(n) / fps * 1e6).astype("timedelta64[us]")
    if len(t) >= n:
        return t[:n]
    extra = t[-1] + (np.arange(1, n - len(t) + 1) / fps * 1e6).astype("timedelta64[us]")
    return np.concatenate([t, extra])


def is_day(times):
    h = pd.DatetimeIndex(np.atleast_1d(times)).hour
    return (h >= C.DAY_START) & (h < C.DAY_END)


def load_roi(path):
    """Chamber rectangle (x, y, w, h) for this video, or None = whole image.
    rois.json: {"<start of the video name>": [x, y, w, h], ...} (the longest matching key wins)."""
    if not Path(C.ROIS).exists():
        return None
    rois = json.loads(Path(C.ROIS).read_text())
    name = Path(path).name
    keys = [k for k in rois if name.startswith(k)]
    return tuple(int(v) for v in rois[max(keys, key=len)]) if keys else None


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, n


def crop(frame, roi):
    if roi is not None:
        x, y, w, h = roi
        frame = frame[y:y + h, x:x + w]
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def read_in_background(cap, n, roi, size=64):
    """Reads and crops the frames in a separate thread (decoding happens during the computation).
    Returns an iterator of grey images (stops after n images or at the end of the video)."""
    import queue
    import threading
    q = queue.Queue(maxsize=size)

    def read():
        for _ in range(n):
            ok, f = cap.read()
            if not ok:
                break
            q.put(crop(f, roi))
        q.put(None)

    threading.Thread(target=read, daemon=True).start()
    while True:
        g = q.get()
        if g is None:
            return
        yield g


def text(img, s, org, scale=0.6, colour=(255, 255, 255), thickness=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def load_events(folder, keep_mites=False):
    """events.csv of a video. If step 2b has run (column mite_shape), the twitches with a mite shape are
    dropped, unless keep_mites=True."""
    ev = pd.read_csv(Path(folder) / "events.csv", parse_dates=["start"])
    if "mite_shape" in ev and not keep_mites:
        ev = ev[~ev.mite_shape.fillna(False).astype(bool)].reset_index(drop=True)
    return ev


# ---------------------------------------------------------------- movement, frame by frame

def static_mask(shape, roi):
    """Pixels analysed in the cropped image: all, except the clock printed by the camera."""
    m = np.ones(shape, bool)
    if C.TIMESTAMP_BOX:
        x, y, w, h = C.TIMESTAMP_BOX
        ox, oy = (roi[0], roi[1]) if roi else (0, 0)
        x0, y0 = max(0, x - ox), max(0, y - oy)
        x1, y1 = min(shape[1], x + w - ox), min(shape[0], y + h - oy)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = False
    return m


class Tracker:
    """Processes the frames one by one (grey levels, already cropped to the chamber).
    For each frame:
      move_px  moving pixels: |I(t) - I(t - LAG_S)| > DIFF_THRESHOLD after blur and removal of the global
               change of brightness, without isolated pixels (compression noise)
      cx, cy   centre of these pixels (px in the cropped image), spread_px their spread
      local_px moving pixels in the window of side LOCAL_WINDOW_PX that holds the most, and
      lx, ly   its centre: a moving leg makes a small dense patch of pixels, while compression noise is
               spread over the whole image (it inflates move_px but not local_px)
      body_px  pixels of the image reduced x BODY_SCALE that change over BODY_WINDOW_S: thin legs disappear
               at that scale, so this mostly measures displacement or change of shape of the body
      lum      global change of brightness (median of the difference), to find light jumps"""

    def __init__(self, fps, shape, roi=None):
        self.fps = fps
        self.H, self.W = shape
        self.lag = max(1, int(round(C.LAG_S * fps)))
        self.n1 = max(1, int(round(C.BODY_WINDOW_S * fps)))
        self.hist_g = deque(maxlen=self.lag + 1)
        self.hist_s = deque(maxlen=self.n1 + 1)
        self.mask = static_mask(shape, roi)
        self.mask8 = self.mask.astype(np.uint8)
        e = C.BODY_SCALE
        self.mask_s8 = (cv2.resize(self.mask8, (max(1, int(self.W * e)), max(1, int(self.H * e))),
                                   interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        self.n_px = int(self.mask.sum())
        # small blocks (1/3 of the local window) and cells of the saved grid (= local window)
        self.b = max(1, C.LOCAL_WINDOW_PX // 3)
        self.nbx, self.nby = self.W // self.b, self.H // self.b
        self.gx, self.gy = self.nbx // 3, self.nby // 3
        self.i = -1
        self.change = None
        self.blocks = None
        self.grid = np.zeros((self.gy, self.gx), np.uint8)

    def change_mask(self):
        """Moving pixels (those counted in move_px), for the control video."""
        return None if self.change is None else self.change > 0

    def step(self, grey):
        self.i += 1
        g = cv2.GaussianBlur(grey, (C.BLUR, C.BLUR), 0) if C.BLUR > 1 else grey
        s = cv2.resize(g, (self.mask_s8.shape[1], self.mask_s8.shape[0]), interpolation=cv2.INTER_AREA)
        self.hist_g.append(g)
        self.hist_s.append(s)
        r = dict(frame=self.i, move_px=0, cx=np.nan, cy=np.nan, spread_px=np.nan, body_px=0, lum=np.nan,
                 move_frac=0.0, local_px=0, lx=np.nan, ly=np.nan)
        self.change = None
        self.blocks = None
        self.grid[:] = 0
        if len(self.hist_s) > self.n1:
            _, bs = cv2.threshold(cv2.absdiff(s, self.hist_s[0]), C.BODY_DIFF_THRESHOLD, 1, cv2.THRESH_BINARY)
            r["body_px"] = cv2.countNonZero(cv2.bitwise_and(bs, self.mask_s8))
        if len(self.hist_g) > self.lag:
            before = self.hist_g[0]
            dg = cv2.subtract(g[::4, ::4], before[::4, ::4], dtype=cv2.CV_16S)
            med = float(np.median(dg))
            r["lum"] = med
            b_ = cv2.add(before, int(round(med))) if med >= 0 else cv2.subtract(before, int(round(-med)))
            _, ch = cv2.threshold(cv2.absdiff(g, b_), C.DIFF_THRESHOLD, 1, cv2.THRESH_BINARY)
            ch = cv2.bitwise_and(ch, self.mask8)
            if C.MIN_NEIGHBOURS > 1:
                neighbours = cv2.boxFilter(ch, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
                ch = cv2.bitwise_and(ch, (neighbours >= C.MIN_NEIGHBOURS).view(np.uint8))
            mo = cv2.moments(ch, binaryImage=True)
            n = int(mo["m00"])
            r["move_px"] = n
            r["move_frac"] = n / self.n_px
            if n:
                cx, cy = mo["m10"] / n, mo["m01"] / n
                r.update(cx=cx, cy=cy, spread_px=float(np.sqrt((mo["mu20"] + mo["mu02"]) / n)))
                # exact number of moving pixels per small block (integral image)
                b = self.b
                it = cv2.integral(ch[:self.nby * b, :self.nbx * b])[::b, ::b]
                blocks = (it[1:, 1:] - it[:-1, 1:] - it[1:, :-1] + it[:-1, :-1]).astype(np.float32)
                self.blocks = blocks          # kept for step 1b (mites)
                loc = cv2.boxFilter(blocks, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
                _, vmax, _, (bx, by) = cv2.minMaxLoc(loc)
                r.update(local_px=int(vmax), lx=(bx + 0.5) * b, ly=(by + 0.5) * b)
                gg = blocks[:self.gy * 3, :self.gx * 3].reshape(self.gy, 3, self.gx, 3).sum((1, 3))
                self.grid[:] = np.minimum(gg, 255)
            self.change = ch
        return r
