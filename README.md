# Leg twitches in millipedes (bottom view)

Video analysis of the leg movements of millipedes filmed **from below**, one animal per chamber, over 12-h
recordings (1920x1080 AVI, ~15 fps, infrared, day and night). The question is whether the small leg movements
seen during rest (**twitches**) happen all the time, or whether there are **rest phases without any twitch**
(a stable, sleep-like state), and whether twitches come back at the **same legs** in series.

The pipeline measures movement frame by frame, separates whole-body movement from leg twitches, removes the
mites that walk on the animals, finds rest bouts, and tests the timing and position of twitches against chance.

## Install and run

Python 3.8+ with `requirements.txt` (numpy, pandas, scipy, opencv-python, matplotlib, pyarrow).
Put the videos in `videos/` (or set `DATA_DIR` / `EXTRA_VIDEOS` in `config.py`). The animal name is what comes
before the date in the file name (`Iule1_2026-11-09_16-17-32-842_bottom.avi` -> `Iule1`).

```
python choose_roi.py --video Iule1 --key Iule1     # once per set-up: draw the chamber rectangle
python step1_measure.py                            # long: movement measures, frame by frame
python step1b_mites.py                             # long: tracks the mites walking on the animal
python step2_states.py                             # fast: thresholds, states, events, rest bouts
python step2b_mite_shape.py                         # removes the mites that do not walk (shape of the movement)
python step3_video.py --video Iule1_2026-11-09 --montage 20 --speed 0.5     # control videos
python step3_video.py --video Iule1_2026-11-09 --mites 20 --speed 0.5
python step4_analysis.py                           # figures and tables
python step5_phases.py                             # fully still phases and same-leg series vs chance
python check_on_animal.py                          # robustness check of step 5
```

Every step takes `--videos <part of a file name>` to run on some videos only. **All settings are in
`config.py`** (video folders, thresholds, durations); the scripts do not need to be edited. Outputs go to
`results/<video>/` (one folder per video) and `results/analysis/`. Steps are numbered by what they do; run them
in the order above (steps 3–5 use the events cleaned by step 2b).

| step | script | what it does | output in `results/<video>/` |
|---|---|---|---|
| – | `config.py` | all settings | – |
| – | `common.py` | shared tools: video list, clock, chamber rectangle, the frame-by-frame `Tracker` | – |
| 0 | `choose_roi.py` | chamber rectangle for a set-up | `rois.json` |
| 1 | `step1_measure.py` | movement measures, every frame | `measures.parquet`, `grid.npy`, `video.json`, `roi_preview.png` |
| 1b | `step1b_mites.py` | tracks walking mites, removes their pixels from the measures | `mites.parquet`, `mite_points.parquet`, `mite_tracks.csv` |
| 2 | `step2_states.py` | per-video thresholds, state of every frame, twitches, movements, rest bouts | `states.parquet`, `events.csv`, `rest_bouts.csv`, `intervals.csv`, `mite_events.csv`, `thresholds.json` |
| 2b | `step2b_mite_shape.py` | flags twitches with the shape of a mite, recounts rest bouts without them | columns added to `events.csv`; `rest_bouts.csv`, `intervals.csv` updated |
| 3 | `step3_video.py` | control videos: detection drawn on the image | `videos/*.mp4` |
| 4 | `step4_analysis.py` | timelines, day / night, twitch intervals vs Poisson, quiet periods vs chance | `results/analysis/` |
| 5 | `step5_phases.py` | complete stillness and same-place twitch series vs chance | `results/analysis/phases/` |

Steps 1 and 1b read the videos and take most of the time; the other steps take seconds to minutes. In step 1
each video is cut into pieces (`PIECE_H`, or `--piece-hours`) measured in parallel (`WORKERS`, or `--workers`);
with many cores, pieces of 1 h keep all cores busy until the end. `--resume` skips the videos already measured.

## Method, step by step

### Step 0 – chamber rectangle (`choose_roi.py`)

Seen from below, the body cannot be segmented reliably: the set-up is visible through the floor, there is a
leaf, and depending on the set-up the animal is darker or lighter than the background. So the whole chamber is
analysed. `rois.json` holds one rectangle per set-up, used for every video whose name starts with its key. The
clock printed by the camera (`TIMESTAMP_BOX`) is masked everywhere. Check: `results/<video>/roi_preview.png`.

### Step 1 – movement measures (`step1_measure.py`)

Every frame, inside the chamber (`common.Tracker`):

1. **Moving pixels** (`move_px`): grey image blurred 3x3 (`BLUR`), compared with the image 0.2 s earlier
   (`LAG_S`). A pixel moves if it changes by more than 12 grey levels (`DIFF_THRESHOLD`), after removing the
   global change of brightness (median difference) and isolated pixels (a moving pixel needs a moving neighbour,
   `MIN_NEIGHBOURS`). These are the red pixels of the control videos. Their centre (`cx`, `cy`) and spread
   (`spread_px`) are saved.
2. **Leg signal** (`local_px`): number of moving pixels in the 48 x 48 px window that holds the most
   (`LOCAL_WINDOW_PX`), and its position (`lx`, `ly`). A moving leg makes a small dense patch; compression noise
   is spread over the whole image and does not add up in one window. This is the signal used to detect twitches.
3. **Body movement** (`body_px`): the same comparison on the image reduced x0.25 (`BODY_SCALE`) over 1 s
   (`BODY_WINDOW_S`). At that scale the thin legs disappear: legs alone stay low while the animal is curled at
   rest, walking gives thousands of pixels.
4. **Disturbance measures**: global change of brightness (`lum`) and fraction of the chamber that changes
   (`move_frac`).
5. `grid.npy`: moving pixels per 48-px cell, for every frame (capped at 255), so that step 2 can be redone with
   another rule (e.g. masking a misty wall) without reading the videos again.

Time of each frame: from the camera `<video>_Timers.txt` file if present, otherwise start time in the file name
+ frame / frame rate. The pieces of a video start with a short warm-up so that the result is identical to a
single pass.

### Step 1b – walking mites (`step1b_mites.py`)

Small mites walk on the animals and produce "twitches". A leg moves on the spot; a walking mite leaves a trail.
The video is read again around every possible leg event (`local_px` at or above the lowest leg threshold without
body movement, ± 5 s, `MITE_WINDOW_S`). Each small moving spot (4–800 px, `MITE_AREA_PX`) is followed from frame
to frame (link < 12 px, `MITE_LINK_PX`; gaps ≤ 4 frames, `MITE_GAP_FRAMES`). A track that lasts ≥ 1 s, moves
≥ 30 px from start to end and is straight enough (net distance ≥ 50 % of the path) is a mite
(`MITE_MIN_DURATION_S`, `MITE_NET_PX`, `MITE_STRAIGHTNESS`). Its pixels, and the spots within 20 px of it at
± 1 s (the same mite seen intermittently, `MITE_NEAR_PX`, `MITE_NEAR_S`), are removed: `local_px`, `lx`, `ly`
and `move_px` are computed again without them (`mites.parquet`), and step 2 uses these corrected values.

The lowest leg threshold is read from `thresholds.json` if step 2 has already run, otherwise
`LEG_THRESHOLD_MIN_PX` is used (never higher than the real threshold, so no leg event can be missed).

### Step 2 – states, twitches, rest (`step2_states.py`)

1. **Leg threshold, per video**: median + 8 MAD (`K_MAD`) of `local_px` over the 10 % calmest resting minutes
   (`NOISE_FRACTION`), bounded between 60 and 150 px (`LEG_THRESHOLD_MIN_PX`, `LEG_THRESHOLD_MAX_PX`). If the
   compression has a clear key-frame cycle (tested with an ANOVA on the position in the cycle, `CYCLE_F_MIN`),
   a threshold is computed for each position in the cycle, since key frames create regular false movements.
2. **Events** = runs of frames with `local_px` above the threshold (gaps < 0.3 s merged, `MERGE_S`):
   - the body moves during the event (± 0.5 s, `BODY_MARGIN_S`) → **movement** (subtype `locomotion`);
   - otherwise, lasting ≤ 2 s (`TWITCH_MAX_S`) → **twitch**;
   - otherwise → **movement** (subtype `legs_only`).
   Each event has a start, duration, peak and total leg signal, and a position (x, y) weighted by the signal.
3. **Disturbance**: more than 30 % of the chamber changes at once (`DISTURBANCE_FRAC`: someone in front of the
   camera) or the brightness of the whole image jumps by more than 4 grey levels (`DISTURBANCE_LUM`: light on /
   off), ± 2 s. No event is counted during a disturbance.
4. **State** of each frame: `disturbance` / `movement` / `twitch` / `still`, and day / night (`DAY_START`,
   `DAY_END`, camera clock).
5. **Rest bout** = at least 60 s without movement (`REST_MIN_S`; twitches allowed). For each bout: number and
   rate of twitches, longest twitch-free period, and every twitch-free interval (`intervals.csv`).
   **Quiet rest** = at least 5 min without any twitch (`QUIET_MIN_S`).
6. `mite_events.csv`: events that existed only because of the mites removed in step 1b (checked with
   `step3_video.py --mites`).

### Step 2b – mites that do not walk (`step2b_mite_shape.py`)

A mite that stays on the spot while moving is not caught by step 1b. It is recognised from the **shape** of the
movement. For each twitch, the image in the middle of the twitch is compared with the image 0.2 s earlier, in a
120 x 120 px square around it (change > 12 grey levels, spots ≥ 3 px). A leg or an antenna gives several
elongated streaks; a mite one or two small round spots. Elongation of a spot = √(λmax / λmin) of the covariance
of its pixel coordinates.

Rule: **at most 2 spots and the most elongated has elongation < 2.0 → `mite_shape`** (`MITE_MAX_SPOTS`,
`MITE_MAX_ELONGATION`), chosen on twitches labelled by hand as leg, mite or other. These twitches are flagged in
`events.csv`, the rest bouts and intervals are counted again without them, and steps 3–5 leave them out.

### Step 3 – control videos (`step3_video.py`)

Left: the image with the moving pixels in red (exactly those counted in step 1); mites removed in step 1b in
cyan. Middle: the raw video. Top: time, DAY / NIGHT, state (MOVEMENT / TWITCH / STILL / DISTURBANCE). Bottom:
the leg signal over the last 20 s with the threshold. Right: a x3 zoom that follows the most active place.
`--montage 20`: 20 twitches and 5 movements (± 4 s each); `--mites 20`: 20 events removed as mites;
`--start / --duration`: any excerpt; `--speed`: playback speed.

### Step 4 – analysis (`step4_analysis.py`)

All videos of each animal together, in `results/analysis/`:

| question | output |
|---|---|
| when the animal moves and twitches | `timeline_<animal>.png`, `hourly_profile.png` |
| day vs night (rest, twitch rate, quiet rests) | `day_night.csv` |
| do twitches occur at random (constant rate)? | `twitch_intervals.png/.csv`: intervals between twitches vs Poisson; CV ≈ 1 = random, > 1 = bursts separated by long quiet periods |
| does rest deepen? | `rate_since_rest_onset.png`: twitch rate vs time since the start of the rest bout |
| are quiet periods too long for chance? | `quiet_vs_chance.png/.csv`: longest quiet period of each rest bout vs 1000 random placements of the same number of twitches in the same bout |
| list of quiet rests | `quiet_periods.csv` |
| where on the body | `twitch_map_<animal>.png`: positions on the middle frame of the rest bout with the most twitches |

### Step 5 – still phases and same legs (`step5_phases.py`)

1. **Complete stillness**: inside each rest bout, the periods without any twitch. The longest one is compared
   with the longest one obtained by placing the same number of twitches at random in the same bout (1000 draws).
2. **Same legs**: during a rest bout the animal does not move, so the (x, y) position of a twitch is a place on
   the body. Two twitches are "at the same place" if they are less than 60 px apart (`SAME_SITE_PX`).
   `repeat_rate` = share of twitches at the same place as the previous one (pairs at least 1 s apart, so a
   twitch cut in two is not counted). Chance level: same positions in random order (1000 shuffles), so a place
   that simply twitches more often does not count. `same_site_runs.csv`: series of ≥ 3 twitches in a row at the
   same place.
3. `check_on_animal.py`: the same-leg test keeping only the twitches on the animal (robustness).

Outputs: `phases_summary.png/.csv`, `rest_bouts_phases.csv`, `still_periods.csv`, `same_site_runs.csv`,
`robustness_on_animal.csv`.

## Recording advice

- Video bit rate ≥ 4 Mb/s (compression noise makes false twitches).
- 15 fps is enough; 25–30 fps is better for very short twitches.
- Camera close enough for legs to be several pixels wide.
- Stable infrared light day and night, uniform background, no mist on the walls.
