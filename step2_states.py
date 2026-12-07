"""Step 2: state of the legs at each frame, events (twitches, movements) and rest bouts.

Rules (thresholds in config.py):
  1. Body moving: body_px > BODY_PX (the reduced image, without the thin legs, changes in 1 s).
  2. Legs active: local_px > threshold (moving pixels in the most active local window), with
     threshold = median + K_MAD x MAD, bounded by LEG_THRESHOLD_MIN_PX and LEG_THRESHOLD_MAX_PX, computed on
     the calmest minutes of this video (NOISE_FRACTION) and separately for each position in the cycle of
     compression key frames (which create regular false movements). Camera noise differs between videos.
  3. Event = run of frames with active legs (gaps < MERGE_S merged).
     - the body moves during the event (± BODY_MARGIN_S)  -> movement (subtype locomotion)
     - otherwise, duration <= TWITCH_MAX_S                -> twitch
     - otherwise                                          -> movement (subtype legs_only)
  4. Disturbance: more than DISTURBANCE_FRAC of the chamber changes at once (someone in front of the
     camera...) or the brightness of the whole image jumps by more than DISTURBANCE_LUM grey levels (light on /
     off), ± DISTURBANCE_MARGIN_S. No event is counted during a disturbance.
  5. State of each frame: disturbance / movement / twitch / still.
  6. Rest bout = at least REST_MIN_S without movement (twitches and disturbances allowed).

    python step2_states.py                 # all videos already through step 1

Outputs in results/<video>/:
  states.parquet     state of each frame
  events.csv         one event per row (twitch or movement): time, duration, intensity, position (x, y)
  rest_bouts.csv     one rest bout per row: duration, number and rate of twitches, longest quiet period
  intervals.csv      twitch-free intervals within rest bouts (between twitches, or bout edge)
  mite_events.csv    events that existed only because of the mites removed in step 1b
  thresholds.json    thresholds used for this video
"""
import argparse
import json

import numpy as np
import pandas as pd

import config as C
from common import is_day


def runs(b):
    """Start and end (inclusive) of the runs of True."""
    b = np.asarray(b, bool)
    if not b.any():
        return np.zeros((0, 2), int)
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.stack([np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1], 1)


def dilate(b, k):
    """Extends each True by k frames on each side."""
    if k <= 0:
        return b.copy()
    c = np.convolve(b.astype(np.int32), np.ones(2 * k + 1, np.int32), mode="same")
    return c > 0


def fill_gaps(b, k):
    """Fills the gaps (False) shorter than k frames between two True."""
    b = b.copy()
    for s, e in runs(~b):
        if s > 0 and e < len(b) - 1 and e - s + 1 < k:
            b[s:e + 1] = True
    return b


def compression_cycle(px, frames, g_max=60):
    """Period G (frames) of the compression key frames if the noise shows a clear cycle, otherwise 0.
    For each G, F ratio of an analysis of variance (positions in the cycle) on log(1 + px):
    ~1 without a cycle; the true period gives the largest F (its multiples have F roughly divided by k)."""
    if len(px) < 1000:
        return 0
    y = np.log1p(np.asarray(px, float))
    var_tot = y.var()
    F = {}
    for g in range(4, g_max + 1):
        grp = pd.Series(y).groupby(frames % g)
        mean, nb = grp.mean().to_numpy(), grp.size().to_numpy()
        between = (nb * (mean - y.mean()) ** 2).sum() / (g - 1)
        within = max(1e-9, (var_tot * len(y) - between * (g - 1)) / (len(y) - g))
        F[g] = between / within
    g = max(F, key=F.get)
    return g if F[g] >= C.CYCLE_F_MIN else 0


def process(folder):
    m = pd.read_parquet(folder / "measures.parquet")
    meta = json.loads((folder / "video.json").read_text(encoding="utf-8"))
    fps = float(meta["fps"])
    n = len(m)
    absent = np.zeros(n, bool)   # the body is not segmented: the animal is always assumed present
    k = lambda s: int(round(s * fps))

    body = (m.body_px > C.BODY_PX).to_numpy()
    # body movement is measured between t - 1 s and t: centre it
    body = dilate(body, k(C.BODY_WINDOW_S / 2))
    jump = (m.move_frac > C.DISTURBANCE_FRAC) | (m.lum.abs() > C.DISTURBANCE_LUM)
    disturb = dilate(jump.to_numpy(), k(C.DISTURBANCE_MARGIN_S))

    px_raw = m.local_px.to_numpy().copy()
    fm = folder / "mites.parquet"
    if fm.exists():
        # step 1b: same measures, without the pixels of the mites walking on the millipede
        mi = pd.read_parquet(fm)
        if len(mi):
            r_ = mi.row.to_numpy()
            for c_ in ("local_px", "lx", "ly", "move_px"):
                m[c_] = m[c_].astype(float)
                m.loc[r_, c_] = mi[c_].to_numpy()
    px = m.local_px.to_numpy()   # leg signal: moving pixels in the most active local window
    calm = ~body & ~disturb & ~absent
    # noise = calmest minutes (NOISE_FRACTION of the resting minutes with the lowest median): at rest legs
    # often move, so the median of the whole video overestimates the noise
    minute = (m.t_s.to_numpy() // 60).astype(int)
    meds = pd.Series(px[calm]).groupby(minute[calm]).median()
    if len(meds) >= 3:
        noise = calm & np.isin(minute, meds.index[meds <= meds.quantile(C.NOISE_FRACTION)])
    else:
        noise = calm if calm.sum() > 100 else np.ones(n, bool)
    # compression: one key frame every G frames makes the image "jump" -> regular false movements.
    # Find G and compute one threshold for each position in the cycle.
    frames = m.frame.to_numpy()
    gop = compression_cycle(px[noise], frames[noise])
    phase = frames % gop if gop else np.zeros(n, int)
    thr_phase = np.zeros(max(gop, 1))
    stats = []
    for ph in range(max(gop, 1)):
        b = px[noise & (phase == ph)]
        med_ = float(np.median(b)) if len(b) else 0.0
        mad_ = float(np.median(np.abs(b - med_))) * 1.4826 if len(b) else 0.0
        # ceiling: when legs move almost all the time, even the "calm" minutes contain leg movements and the
        # noise estimate gets too high (checked by eye: above ~150 local px, these are legs)
        thr_phase[ph] = min(C.LEG_THRESHOLD_MAX_PX, max(C.LEG_THRESHOLD_MIN_PX, med_ + C.K_MAD * mad_))
        stats.append((med_, mad_))
    thr_frame = thr_phase[phase]
    thr = float(np.median(thr_frame))
    med, mad = float(np.median([a for a, _ in stats])), float(np.median([b for _, b in stats]))

    active = (px > thr_frame) & ~disturb & ~absent
    active = fill_gaps(active, k(C.MERGE_S))
    cx, cy, sp = m.lx.to_numpy(), m.ly.to_numpy(), m.spread_px.to_numpy()
    body_margin = dilate(body, k(C.BODY_MARGIN_S))

    evs = []
    for s, e in runs(active):
        dur = (e - s + 1) / fps
        if body_margin[s:e + 1].any():
            typ, sub = "movement", "locomotion"
        elif dur <= C.TWITCH_MAX_S:
            typ, sub = "twitch", "twitch"
        else:
            typ, sub = "movement", "legs_only"
        w = px[s:e + 1].astype(float)
        ok = np.isfinite(cx[s:e + 1]) & (w > 0)
        wmean = lambda v: float(np.average(v[s:e + 1][ok], weights=w[ok])) if ok.any() else np.nan
        evs.append(dict(start=m.time.iat[s], start_s=m.t_s.iat[s], duration_s=dur, type=typ, subtype=sub,
                        row_start=s, row_end=e, frame_start=int(frames[s]), frame_end=int(frames[e]),
                        peak_px=int(px[s:e + 1].max()), total_px=int(px[s:e + 1].sum()),
                        peak_move_px=int(m.move_px.to_numpy()[s:e + 1].max()),
                        peak_body_px=int(m.body_px.to_numpy()[s:e + 1].max()),
                        x=wmean(cx), y=wmean(cy), spread_px=wmean(sp)))
    ev = pd.DataFrame(evs, columns=["start", "start_s", "duration_s", "type", "subtype", "row_start", "row_end",
                                    "frame_start", "frame_end", "peak_px", "total_px", "peak_move_px", "peak_body_px",
                                    "x", "y", "spread_px"])

    # events that existed only because of the mites (to check them: step3_video.py --mites 20)
    if fm.exists():
        before = fill_gaps((px_raw > thr_frame) & ~disturb & ~absent, k(C.MERGE_S))
        mites_ev = []
        for s, e in runs(before):
            if not active[s:e + 1].any():
                mites_ev.append(dict(start=m.time.iat[s], start_s=m.t_s.iat[s], duration_s=(e - s + 1) / fps,
                                     row_start=s, row_end=e, peak_px=int(px_raw[s:e + 1].max())))
        pd.DataFrame(mites_ev, columns=["start", "start_s", "duration_s", "row_start", "row_end", "peak_px"]).to_csv(
            folder / "mite_events.csv", index=False)

    state = np.full(n, "still", dtype=object)
    for r in ev.itertuples():
        state[r.row_start:r.row_end + 1] = r.type
    state[body & (state != "movement")] = "movement"
    state[disturb & (state != "movement")] = "disturbance"
    state[absent] = "absent"
    day = is_day(m.time.to_numpy())
    pd.DataFrame(dict(frame=m.frame, time=m.time, t_s=m.t_s, state=state, day=day,
                      local_px=px, move_px=m.move_px, body_px=m.body_px)).to_parquet(folder / "states.parquet", index=False)

    # rest bouts and twitch-free intervals
    tw = ev[ev.type == "twitch"]
    rest, inter = [], []
    for s, e in runs(np.isin(state, ["still", "twitch", "disturbance"])):
        dur = (e - s + 1) / fps
        if dur < C.REST_MIN_S:
            continue
        t0, t1 = m.t_s.iat[s], m.t_s.iat[e] + 1 / fps
        tws = tw[(tw.row_start >= s) & (tw.row_start <= e)].start_s.to_numpy()
        edges = np.concatenate([[t0], tws, [t1]])
        gaps = np.diff(edges)
        for j, g in enumerate(gaps):
            kind = ("start-end" if len(tws) == 0 else "start-twitch" if j == 0
                    else "twitch-end" if j == len(gaps) - 1 else "twitch-twitch")
            inter.append(dict(rest_bout=len(rest), start_s=edges[j], duration_s=g, kind=kind,
                              start=m.time.iat[s] + pd.to_timedelta(edges[j] - t0, unit="s")))
        rest.append(dict(rest_bout=len(rest), start=m.time.iat[s], end=m.time.iat[e], start_s=t0, duration_s=dur,
                         day=bool(day[s]), day_fraction=float(day[s:e + 1].mean()),
                         n_twitches=len(tws), twitches_per_min=len(tws) / dur * 60,
                         longest_quiet_s=float(gaps.max()),
                         disturbance_s=float((state[s:e + 1] == "disturbance").sum() / fps)))
    rb = pd.DataFrame(rest, columns=["rest_bout", "start", "end", "start_s", "duration_s", "day", "day_fraction",
                                     "n_twitches", "twitches_per_min", "longest_quiet_s", "disturbance_s"])
    it = pd.DataFrame(inter, columns=["rest_bout", "start", "start_s", "duration_s", "kind"])
    ev.to_csv(folder / "events.csv", index=False)
    rb.to_csv(folder / "rest_bouts.csv", index=False)
    it.to_csv(folder / "intervals.csv", index=False)
    thresholds = dict(local_px_threshold=thr, median_local_px=med, mad_local_px=mad, fps=fps,
                      compression_cycle_frames=int(gop), threshold_by_cycle_position=[round(float(x), 1) for x in thr_phase],
                      config={k_: getattr(C, k_) for k_ in dir(C) if k_.isupper() and not k_.endswith("DIR")
                              and isinstance(getattr(C, k_), (int, float, bool))})
    (folder / "thresholds.json").write_text(json.dumps(thresholds, indent=1), encoding="utf-8")
    shares = pd.Series(state).value_counts(normalize=True).mul(100).round(1).to_dict()
    print(f"{folder.name}: threshold {thr:.0f} local px (cycle {gop}: {thr_phase.min():.0f}-{thr_phase.max():.0f}), "
          f"body {C.BODY_PX} px | {int((ev.type == 'twitch').sum())} twitches, "
          f"{int((ev.type == 'movement').sum())} movements | {len(rb)} rest bouts | states % {shares}"
          + (f" | {len(mites_ev)} events removed as mites" if fm.exists() else ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*", help="filter: parts of video names")
    a = ap.parse_args()
    folders = sorted(p.parent for p in C.OUT_DIR.glob("*/measures.parquet"))
    if a.videos:
        folders = [d for d in folders if any(s in d.name for s in a.videos)]
    if not folders:
        raise SystemExit("Nothing to process: run step1_measure.py first")
    for d in folders:
        process(d)


if __name__ == "__main__":
    main()
