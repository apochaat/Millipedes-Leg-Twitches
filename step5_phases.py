"""Step 5: are there (1) rest phases without ANY movement, and (2) phases where the SAME legs twitch again and
again? Figures and tables in results/analysis/phases/.

(1) Complete stillness: within each rest bout (no body movement), the "still" periods without any twitch. To
    know whether these silences are longer than chance, the longest silence of each bout is compared with the
    one obtained by placing the same number of twitches at random in the same bout (1000 draws).

(2) Same legs: during a rest bout the animal does not move, so the (x, y) position of a twitch on the image is a
    place on the body. Two twitches are "at the same place" if they are less than SAME_SITE_PX apart.
    - repeat_rate: share of twitches at the same place as the previous twitch (only for pairs at least
      MIN_GAP_S apart, so that one twitch cut in two is not counted)
    - compared with chance: the order of the twitches of the bout is shuffled (same positions, random order,
      1000 times). If the observed repeat_rate > chance, twitches come in series at the same place (same legs),
      not only because some places twitch more often.
    - same_site_runs.csv: series of at least 3 twitches in a row at the same place.

Twitches with a mite shape (step 2b) are left out when step 2b has run.

    python step5_phases.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from common import load_events

OUT = C.OUT_DIR / "analysis" / "phases"
RNG = np.random.default_rng(0)
N_DRAWS = 1000
SAME_SITE_PX = 60          # two twitches less than 60 px apart = same place on the body (~ a few segments)
MIN_RUN = 3                # series = at least 3 twitches in a row at the same place
MIN_GAP_S = 1.0            # two twitches less than 1 s apart are not compared (may be one twitch cut in two)
SILENCES_S = (60, 120, 300)


def load():
    vids = []
    for d in sorted(p.parent for p in C.OUT_DIR.glob("*/rest_bouts.csv")):
        meta = json.loads((d / "video.json").read_text(encoding="utf-8"))
        vids.append(dict(folder=d, video=d.name, animal=meta["animal"], fps=meta["fps"],
                         ev=load_events(d),
                         rest=pd.read_csv(d / "rest_bouts.csv", parse_dates=["start", "end"]),
                         st=pd.read_parquet(d / "states.parquet", columns=["t_s", "state", "day"])))
    if not vids:
        raise SystemExit("Nothing to analyse: run steps 1 and 2 first")
    return vids


def longest_silence(t, t0, t1):
    b = np.concatenate([[t0], np.sort(t), [t1]])
    return np.diff(b).max()


def repeats(x, y, t):
    """Share of twitches at the same place as the previous one (pairs at least MIN_GAP_S apart)."""
    ok = np.diff(t) >= MIN_GAP_S
    if ok.sum() < 1:
        return np.nan
    d = np.hypot(np.diff(x), np.diff(y))[ok]
    return float((d < SAME_SITE_PX).mean())


def series(x, y):
    """Series of consecutive twitches at the same place (each < SAME_SITE_PX from the first of the series)."""
    out, i, n = [], 0, len(x)
    while i < n:
        j = i + 1
        while j < n and np.hypot(x[j] - x[i], y[j] - y[i]) < SAME_SITE_PX:
            j += 1
        if j - i >= MIN_RUN:
            out.append((i, j - 1))
        i = j
    return out


def analyse(v):
    ev, rest = v["ev"], v["rest"]
    tw = ev[ev.type == "twitch"].dropna(subset=["x", "y"])
    rows, runs, silences = [], [], []
    for r in rest.itertuples():
        t0, t1 = r.start_s, r.start_s + r.duration_s
        w = tw[(tw.start_s >= t0) & (tw.start_s < t1)].sort_values("start_s")
        t = w.start_s.to_numpy()
        x, y = w.x.to_numpy(), w.y.to_numpy()
        # (1) silences: twitch-free intervals in the rest bout (a rest bout already has no body movement)
        edges = np.concatenate([[t0], t, [t1]])
        for a, b in zip(edges[:-1], edges[1:]):
            silences.append(dict(video=v["video"], animal=v["animal"], rest_bout=r.rest_bout, start_s=a,
                                 duration_s=b - a, day=r.day))
        obs = longest_silence(t, t0, t1)
        chance = np.array([longest_silence(RNG.uniform(t0, t1, len(t)), t0, t1) for _ in range(N_DRAWS)])
        # (2) same legs
        rep = repeats(x, y, t)
        if len(t) >= 5:
            # chance: same times, same positions, but positions given in a random order
            rep_c = np.array([repeats(x[p], y[p], t) for p in (RNG.permutation(len(t)) for _ in range(N_DRAWS))])
            p_rep = float((rep_c >= rep).mean())
            rep_c = float(np.mean(rep_c))
        else:
            rep_c, p_rep = np.nan, np.nan
        for a, b in series(x, y):
            runs.append(dict(video=v["video"], animal=v["animal"], rest_bout=r.rest_bout,
                             start=w.start.iat[a], start_s=t[a], end_s=t[b] + w.duration_s.iat[b],
                             n_twitches=b - a + 1, x=float(x[a:b + 1].mean()), y=float(y[a:b + 1].mean()),
                             mean_interval_s=float(np.diff(t[a:b + 1]).mean())))
        rows.append(dict(video=v["video"], animal=v["animal"], rest_bout=r.rest_bout, start=r.start,
                         duration_min=r.duration_s / 60, day=r.day, n_twitches=len(t),
                         twitches_per_min=len(t) / r.duration_s * 60,
                         longest_still_s=obs, expected_longest_still_s=float(np.median(chance)),
                         p_still_longer_than_chance=float((chance >= obs).mean()),
                         repeat_rate=rep, repeat_rate_chance=rep_c, p_repeat=p_rep,
                         n_same_site_runs=sum(1 for q in runs if q["rest_bout"] == r.rest_bout
                                              and q["video"] == v["video"])))
    return pd.DataFrame(rows), pd.DataFrame(runs), pd.DataFrame(silences)


def figures(bouts, sil):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a, g in bouts.groupby("animal"):
        ax[0].scatter(g.expected_longest_still_s / 60, g.longest_still_s / 60, s=8 + 3 * g.duration_min,
                      alpha=0.7, label=f"{a} ({(g.p_still_longer_than_chance < 0.05).sum()}/{len(g)} p<0.05)")
    lim = max(1, bouts[["expected_longest_still_s", "longest_still_s"]].max().max() / 60 * 1.05)
    ax[0].plot([0, lim], [0, lim], "k--", lw=1)
    ax[0].set_xlabel("longest fully still period expected by chance (min)")
    ax[0].set_ylabel("longest fully still period observed (min)")
    ax[0].set_title("(1) Fully still periods within rest bouts\n(dot size = rest bout duration)")
    ax[0].legend(fontsize=8)
    for a, g in sil.groupby("animal"):
        d = np.sort(g.duration_s.to_numpy())[::-1]
        ax[1].loglog(d, np.arange(1, len(d) + 1) / len(d), label=a)
    for s_ in SILENCES_S:
        ax[1].axvline(s_, color="0.7", ls=":", lw=1)
    ax[1].set_xlabel("duration of twitch-free still period (s)")
    ax[1].set_ylabel("fraction of periods at least this long")
    ax[1].set_title("Distribution of fully still periods")
    ax[1].legend(fontsize=8)
    g = bouts.dropna(subset=["repeat_rate", "repeat_rate_chance"])
    for a, gg in g.groupby("animal"):
        ax[2].scatter(gg.repeat_rate_chance, gg.repeat_rate, s=8 + 3 * gg.duration_min, alpha=0.7,
                      label=f"{a} ({(gg.p_repeat < 0.05).sum()}/{len(gg)} p<0.05)")
    ax[2].plot([0, 1], [0, 1], "k--", lw=1)
    ax[2].set_xlabel("same-site repeat rate if twitch order were random")
    ax[2].set_ylabel("observed same-site repeat rate")
    ax[2].set_title(f"(2) Do successive twitches hit the same legs?\n(same site = < {SAME_SITE_PX} px apart)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phases_summary.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = [analyse(v) for v in load()]
    bouts = pd.concat([r[0] for r in res], ignore_index=True)
    runs = pd.concat([r[1] for r in res], ignore_index=True)
    sil = pd.concat([r[2] for r in res], ignore_index=True)
    bouts.to_csv(OUT / "rest_bouts_phases.csv", index=False)
    runs.to_csv(OUT / "same_site_runs.csv", index=False)
    sil.to_csv(OUT / "still_periods.csv", index=False)
    figures(bouts, sil)
    rows = []
    for a, g in bouts.groupby("animal"):
        s = sil[sil.animal == a]
        gr = g.dropna(subset=["p_repeat"])
        rows.append(dict(animal=a, rest_bouts=len(g), rest_h=g.duration_min.sum() / 60,
                         twitches_per_min=g.n_twitches.sum() / max(1e-9, g.duration_min.sum()),
                         **{f"still_periods_ge_{x}s": int((s.duration_s >= x).sum()) for x in SILENCES_S},
                         longest_still_min=s.duration_s.max() / 60 if len(s) else np.nan,
                         bouts_still_longer_than_chance=int((g.p_still_longer_than_chance < 0.05).sum()),
                         repeat_rate=float(np.nanmean(gr.repeat_rate)) if len(gr) else np.nan,
                         repeat_rate_chance=float(np.nanmean(gr.repeat_rate_chance)) if len(gr) else np.nan,
                         bouts_repeat_above_chance=int((gr.p_repeat < 0.05).sum()), bouts_tested=len(gr),
                         same_site_runs=int((runs.animal == a).sum()) if len(runs) else 0))
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "phases_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).T.to_string())
    print(f"\nFigures and tables in {OUT}")


if __name__ == "__main__":
    main()
