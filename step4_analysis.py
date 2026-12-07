"""Step 4: are twitches during rest constant, or are there quiet rest periods (a sleep-like state)?

Gathers all the videos of each animal (results/*/) and writes to results/analysis/:

  timeline_<animal>.png       % of time moving and twitch rate during rest, minute by minute (night in grey)
  hourly_profile.png          per hour of the day: % of time moving, twitch rate during rest
  day_night.csv               per animal and day / night: rest, twitch rate, quiet rest periods
  twitch_intervals.png/.csv   intervals between twitches (log scale) compared with chance (Poisson).
                              CV ~1 = random (constant rate); > 1 = bursts and long quiet periods
  rate_since_rest_onset.png   twitch rate against time since the start of the rest bout
                              (if rest "deepens", the rate goes down)
  quiet_vs_chance.png/.csv    for each rest bout: longest quiet period observed vs the one expected if the same
                              number of twitches occurred at random (1000 draws). p < 0.05 = quiet period too
                              long for chance -> distinct twitch-free rest phases
  quiet_periods.csv           quiet rest periods (>= QUIET_MIN_S without a twitch): start, duration, day / night
  twitch_map_<animal>.png     where twitches fall on the image, for the rest bout with the most twitches
                              (the animal does not move during rest: the middle frame of the bout is the background)

Twitches with a mite shape (step 2b) are left out when step 2b has run.

    python step4_analysis.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cv2

import config as C
from common import crop, load_events, load_roi

OUT = C.OUT_DIR / "analysis"
COL = {"movement": "#d62728", "twitch": "#ff7f0e", "still": "#2ca02c"}
RNG = np.random.default_rng(0)


def load():
    vids = []
    for d in sorted(p.parent for p in C.OUT_DIR.glob("*/rest_bouts.csv")):
        meta = json.loads((d / "video.json").read_text(encoding="utf-8"))
        v = dict(folder=d, animal=meta["animal"], fps=meta["fps"],
                 states=pd.read_parquet(d / "states.parquet"),
                 ev=load_events(d),
                 rest=pd.read_csv(d / "rest_bouts.csv", parse_dates=["start", "end"]),
                 inter=pd.read_csv(d / "intervals.csv", parse_dates=["start"]))
        for k in ("ev", "rest", "inter"):
            v[k]["video"] = d.name
            v[k]["animal"] = v["animal"]
        vids.append(v)
    if not vids:
        raise SystemExit("Nothing to analyse: run steps 1 and 2 first")
    return vids


def per_minute(v):
    e = v["states"].copy()
    e["minute"] = pd.DatetimeIndex(e.time).floor("min")
    g = e.groupby("minute")
    m = pd.DataFrame({
        "pct_movement": g.state.apply(lambda s: (s == "movement").mean() * 100),
        "rest_s": g.state.apply(lambda s: s.isin(["still", "twitch"]).sum()) / v["fps"],
        "day": g.day.first()})
    tw = v["ev"][v["ev"].type == "twitch"]
    n = pd.DatetimeIndex(tw.start).floor("min").value_counts()
    m["n_twitches"] = n.reindex(m.index).fillna(0).to_numpy()
    m["twitches_per_min_rest"] = np.where(m.rest_s > 10, m.n_twitches / m.rest_s.clip(lower=1) * 60, np.nan)
    m["animal"] = v["animal"]
    return m


def shade_night(ax, index):
    h = pd.DatetimeIndex(index)
    night = ~((h.hour >= C.DAY_START) & (h.hour < C.DAY_END))
    d = np.diff(np.concatenate([[0], night.astype(int), [0]]))
    for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1):
        ax.axvspan(h[s], h[e], color="0.85", zorder=0, lw=0)


def timelines(mins):
    for a, m in mins.groupby("animal"):
        fig, ax = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
        for x in ax:
            shade_night(x, m.index)
        ax[0].fill_between(m.index, m.pct_movement, step="mid", color=COL["movement"], lw=0)
        ax[0].set_ylabel("% time moving")
        ax[1].plot(m.index, m.twitches_per_min_rest, ".", ms=3, color=COL["twitch"])
        ax[1].plot(m.index, m.twitches_per_min_rest.rolling(15, min_periods=3, center=True).mean(), color="k", lw=1)
        ax[1].set_ylabel("twitches / min\nof rest")
        ax[1].set_xlabel("time")
        ax[0].set_title(f"{a}: activity and twitches during rest (grey = night)")
        fig.tight_layout()
        fig.savefig(OUT / f"timeline_{a}.png", dpi=130)
        plt.close(fig)


def hourly_profile(mins):
    mins = mins.copy()
    mins["hour"] = pd.DatetimeIndex(mins.index).hour
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, m in mins.groupby("animal"):
        g = m.groupby("hour")
        ax[0].plot(g.pct_movement.mean(), marker="o", label=a)
        tp = g.apply(lambda x: x.n_twitches.sum() / max(1, x.rest_s.sum()) * 60)
        ax[1].plot(tp, marker="o", label=a)
    for x, t in zip(ax, ["% time moving", "twitches per minute of rest"]):
        x.axvspan(-0.5, C.DAY_START - 0.5, color="0.85", lw=0)
        x.axvspan(C.DAY_END - 0.5, 23.5, color="0.85", lw=0)
        x.set_xlabel("hour of day (grey = night)")
        x.set_title(t)
        x.set_xlim(-0.5, 23.5)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "hourly_profile.png", dpi=130)
    plt.close(fig)


def quiet_periods(inter):
    c = inter[inter.duration_s >= C.QUIET_MIN_S].copy()
    h = pd.DatetimeIndex(c.start).hour
    c["day"] = (h >= C.DAY_START) & (h < C.DAY_END)
    return c


def day_night(rest, quiet, mins):
    rows = []
    for (a, j), m in mins.groupby(["animal", "day"]):
        r = rest[(rest.animal == a) & (rest.day == j)]
        c = quiet[(quiet.animal == a) & (quiet.day == j)]
        rs = m.rest_s.sum()
        rows.append(dict(animal=a, phase="day" if j else "night", hours_recorded=len(m) / 60,
                         pct_movement=m.pct_movement.mean(), hours_rest=rs / 3600,
                         twitches_per_min_rest=m.n_twitches.sum() / max(1, rs) * 60,
                         n_rest_bouts=len(r), median_rest_bout_min=r.duration_s.median() / 60 if len(r) else np.nan,
                         n_quiet_periods=len(c), hours_quiet=c.duration_s.sum() / 3600,
                         pct_rest_quiet=c.duration_s.sum() / max(1, rs) * 100))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "day_night.csv", index=False)
    return t


def twitch_intervals(inter):
    tt = inter[inter.kind == "twitch-twitch"]
    animals = sorted(tt.animal.unique())
    if not animals:
        return pd.DataFrame()
    fig, axs = plt.subplots(1, len(animals), figsize=(5 * len(animals), 4), squeeze=False)
    stats = []
    for ax, a in zip(axs[0], animals):
        x = tt[tt.animal == a].duration_s.to_numpy()
        if len(x) < 5:
            continue
        cv = x.std() / x.mean()
        bins = np.logspace(np.log10(max(0.5, x.min())), np.log10(x.max() * 1.1), 30)
        ax.hist(x, bins=bins, color=COL["twitch"], alpha=0.8, label="observed")
        sim = RNG.exponential(x.mean(), 20000)
        hs, _ = np.histogram(sim, bins=bins)
        ax.step(bins[:-1], hs * len(x) / len(sim), where="post", color="k", label="random (Poisson)")
        ax.set_xscale("log")
        ax.set_xlabel("interval between twitches (s)")
        ax.set_ylabel("count")
        ax.set_title(f"{a}  CV = {cv:.2f}  (n = {len(x)})")
        ax.legend(fontsize=8)
        stats.append(dict(animal=a, n_intervals=len(x), mean_s=x.mean(), median_s=np.median(x), cv=cv))
    fig.tight_layout()
    fig.savefig(OUT / "twitch_intervals.png", dpi=130)
    plt.close(fig)
    s = pd.DataFrame(stats)
    s.round(3).to_csv(OUT / "twitch_intervals.csv", index=False)
    return s


def rate_since_onset(vids, step_s=60, min_s=600):
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in sorted({v["animal"] for v in vids}):
        curves = []
        for v in (v for v in vids if v["animal"] == a):
            tw = v["ev"][v["ev"].type == "twitch"].start_s.to_numpy()
            for r in v["rest"][v["rest"].duration_s >= min_s].itertuples():
                nb = int(r.duration_s // step_s)
                rel = tw[(tw >= r.start_s) & (tw < r.start_s + nb * step_s)] - r.start_s
                c = np.full(int(6 * 3600 // step_s), np.nan)
                h = np.bincount((rel // step_s).astype(int), minlength=nb)[:nb] * 60 / step_s
                c[:min(nb, len(c))] = h[:len(c)]
                curves.append(c)
        if not curves:
            continue
        c = np.array(curves)
        ok = (~np.isnan(c)).sum(0) >= 3
        if not ok.any():
            continue
        mean = np.nanmean(np.where(ok, c, np.nan), 0)
        t = np.arange(c.shape[1]) * step_s / 60
        ax.plot(t[ok], mean[ok], label=f"{a} ({len(c)} rest bouts)")
    ax.set_xlabel("minutes since rest onset")
    ax.set_ylabel("twitches / min")
    ax.set_title(f"Twitch rate during rest (bouts >= {min_s // 60} min, >= 3 bouts per point)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rate_since_rest_onset.png", dpi=130)
    plt.close(fig)


def quiet_vs_chance(rest, inter, n_sim=1000):
    rows = []
    for r in rest.itertuples():
        x = inter[(inter.video == r.video) & (inter.rest_bout == r.rest_bout)]
        n = int(r.n_twitches)
        if n < 3:
            continue
        sim = np.sort(RNG.uniform(0, r.duration_s, (n_sim, n)), 1)
        edges = np.concatenate([np.zeros((n_sim, 1)), sim, np.full((n_sim, 1), r.duration_s)], 1)
        max_sim = np.diff(edges, axis=1).max(1)
        obs = x.duration_s.max()
        rows.append(dict(animal=r.animal, video=r.video, rest_bout=r.rest_bout, start=r.start, day=r.day,
                         duration_min=r.duration_s / 60, n_twitches=n, longest_quiet_s=obs,
                         expected_longest_quiet_s=np.median(max_sim), p=(max_sim >= obs).mean()))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t.round(4).to_csv(OUT / "quiet_vs_chance.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for a, g in t.groupby("animal"):
        ax.scatter(g.expected_longest_quiet_s / 60, g.longest_quiet_s / 60, s=15 + g.duration_min / 2, alpha=0.7,
                   label=f"{a}: {(g.p < 0.05).sum()}/{len(g)} rest bouts p<0.05")
    lim = max(t.expected_longest_quiet_s.max(), t.longest_quiet_s.max()) / 60 * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("longest twitch-free period expected by chance (min)")
    ax.set_ylabel("longest twitch-free period observed (min)")
    ax.set_title("Above the diagonal: quiet periods longer\nthan if twitches occurred at random")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "quiet_vs_chance.png", dpi=130)
    plt.close(fig)
    return t


def twitch_maps(vids):
    for a in sorted({v["animal"] for v in vids}):
        vs = [v for v in vids if v["animal"] == a and len(v["rest"]) and v["rest"].n_twitches.max() > 0]
        if not vs:
            continue
        v = max(vs, key=lambda v: v["rest"].n_twitches.max())
        r = v["rest"].loc[v["rest"].n_twitches.idxmax()]
        meta = json.loads((v["folder"] / "video.json").read_text(encoding="utf-8"))
        ev = v["ev"]
        tw = ev[(ev.type == "twitch") & (ev.start_s >= r.start_s) & (ev.start_s <= r.start_s + r.duration_s)]
        cap = cv2.VideoCapture(meta["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((r.start_s + r.duration_s / 2) * v["fps"]))
        ok, frame = cap.read()
        cap.release()
        fig, ax = plt.subplots(figsize=(8, 7.5))
        if ok:
            ax.imshow(crop(frame, load_roi(meta["video"])), cmap="gray")
        sc = ax.scatter(tw.x, tw.y, c=(tw.start_s - r.start_s) / 60, s=10 + tw.peak_px / 20, cmap="cool",
                        edgecolor="k", lw=0.5)
        fig.colorbar(sc, ax=ax, shrink=0.7, label="minutes since rest onset")
        ax.set_axis_off()
        ax.set_title(f"{a}: {len(tw)} twitches in the rest bout with most twitches\n"
                     f"({pd.Timestamp(r.start):%d/%m %H:%M}, {r.duration_s / 60:.0f} min; dot size = moving pixels)")
        fig.tight_layout()
        fig.savefig(OUT / f"twitch_map_{a}.png", dpi=130)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vids = load()
    mins = pd.concat([per_minute(v) for v in vids])
    rest = pd.concat([v["rest"] for v in vids], ignore_index=True)
    inter = pd.concat([v["inter"] for v in vids], ignore_index=True)
    quiet = quiet_periods(inter)
    quiet.to_csv(OUT / "quiet_periods.csv", index=False)
    timelines(mins)
    hourly_profile(mins)
    dn = day_night(rest, quiet, mins)
    st = twitch_intervals(inter)
    rate_since_onset(vids)
    qc = quiet_vs_chance(rest, inter)
    twitch_maps(vids)
    pd.set_option("display.width", 200)
    print("\n== day / night ==\n", dn.round(2).to_string(index=False))
    if len(st):
        print("\n== intervals between twitches ==\n", st.round(2).to_string(index=False))
    if len(qc):
        print("\n== quiet vs chance ==\n", qc[["animal", "start", "duration_min", "n_twitches", "longest_quiet_s",
                                              "expected_longest_quiet_s", "p"]].round(3).to_string(index=False))
    print(f"\nFigures and tables in {OUT}")


if __name__ == "__main__":
    main()
