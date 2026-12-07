"""Robustness check of step 5: repeat_rate computed again keeping only the twitches on the animal.
Set-up "Iule1" (dark animal): largest dark spot of the image (the body) + 30 px for the legs.
Other set-ups: twitches left of x = RIGHT_WALL_X only (leaves out a misty right wall).

    python check_on_animal.py      -> results/analysis/phases/robustness_on_animal.csv
"""
import json

import cv2
import numpy as np
import pandas as pd

import config as C
import step5_phases as S
from common import crop, load_events, load_roi

DARK_ANIMAL = "Iule1"
RIGHT_WALL_X = 780


def main():
    rng = np.random.default_rng(1)
    out = []
    for d in sorted(p.parent for p in C.OUT_DIR.glob("*/rest_bouts.csv")):
        meta = json.loads((d / "video.json").read_text(encoding="utf-8"))
        ev = load_events(d)
        rest = pd.read_csv(d / "rest_bouts.csv")
        tw = ev[ev.type == "twitch"].dropna(subset=["x", "y"])
        cap = cv2.VideoCapture(str(meta["video"]))
        roi = load_roi(meta["video"])
        for r in rest.itertuples():
            w = tw[(tw.start_s >= r.start_s) & (tw.start_s < r.start_s + r.duration_s)].sort_values("start_s")
            if len(w) < 5:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, meta.get("first_frame", 0) + int((r.start_s + r.duration_s / 2) * meta["fps"]))
            ok, f = cap.read()
            if not ok:
                continue
            g = crop(f, roi)
            if meta["animal"] == DARK_ANIMAL:
                m = (cv2.GaussianBlur(g, (15, 15), 0) < 50).astype(np.uint8)
                n, lab, st, _ = cv2.connectedComponentsWithStats(m)
                if n < 2:
                    continue
                m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)   # largest dark spot = body
                m = cv2.dilate(m, np.ones((61, 61), np.uint8))           # + 30 px for the legs
                on = m[w.y.clip(0, g.shape[0] - 1).astype(int), w.x.clip(0, g.shape[1] - 1).astype(int)] > 0
            else:
                on = (w.x < RIGHT_WALL_X).to_numpy()
            wo = w[on]
            t, x, y = wo.start_s.to_numpy(), wo.x.to_numpy(), wo.y.to_numpy()
            if len(t) < 5:
                continue
            rep = S.repeats(x, y, t)
            h = np.array([S.repeats(x[p], y[p], t) for p in (rng.permutation(len(t)) for _ in range(500))])
            out.append(dict(animal=meta["animal"], frac_on=on.mean(), n=len(t), rep=rep, chance=h.mean(),
                            p=(h >= rep).mean()))
        cap.release()
    o = pd.DataFrame(out)
    (C.OUT_DIR / "analysis" / "phases").mkdir(parents=True, exist_ok=True)
    o.to_csv(C.OUT_DIR / "analysis" / "phases" / "robustness_on_animal.csv", index=False)
    print(o.groupby("animal").agg(bouts=("rep", "size"), frac_on=("frac_on", "mean"), rep=("rep", "mean"),
                                  chance=("chance", "mean"), significant=("p", lambda p: (p < 0.05).sum())))


if __name__ == "__main__":
    main()
