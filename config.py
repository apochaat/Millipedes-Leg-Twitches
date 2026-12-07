"""Settings of the leg-twitch pipeline (millipede filmed from below, one animal per video).
All thresholds are here: they are tuned on the real videos without touching the scripts.
Sizes in pixels are at full resolution, unless marked "body scale"."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- data
DATA_DIR = ROOT / "videos"                 # bottom-view videos
VIDEO_GLOB = "*_bottom.avi"
# other video folders, as (folder, pattern), e.g. [(Path(r"D:\videos_december"), "Iule*_bottom.avi")]
EXTRA_VIDEOS = []
OUT_DIR = ROOT / "results"                 # one sub-folder per video + results/analysis
ROIS = ROOT / "rois.json"                  # chamber rectangle per set-up (optional, choose_roi.py)
WORKERS = 6                                # video pieces processed in parallel
PIECE_H = 3.0                              # videos are cut into pieces of 3 h (1 h balances better on many cores)

# ---------------------------------------------------------------- image
# On the real videos the body is not segmented (busy background seen through the floor, leaf, animal
# darker or lighter depending on the set-up): movement is measured in the whole chamber (ROI).
TIMESTAMP_BOX = (790, 0, 340, 70)   # rectangle (x, y, w, h, full image) of the clock printed by the camera: ignored
MIN_NEIGHBOURS = 2          # a moving pixel counts if at least 1 neighbour also moves (removes isolated noise)

# ---------------------------------------------------------------- moving pixels
BLUR = 3                    # Gaussian blur before the difference (odd, 1 = none)
LAG_S = 0.2                 # the image at t is compared with the image at t - 0.2 s
DIFF_THRESHOLD = 12         # a pixel "moves" if it changes by more than 12 grey levels
LOCAL_WINDOW_PX = 48        # twitches are detected on the moving pixels of the 48 x 48 px window that
                            # holds the most (local_px): noise spread over the image does not add up there

# ---------------------------------------------------------------- states
BODY_WINDOW_S = 1.0         # the body moves = the image reduced x0.25 (where thin legs disappear)
BODY_SCALE = 0.25           #   changes in 1 s on more than BODY_PX pixels (pixels of the reduced image)
BODY_DIFF_THRESHOLD = 12
BODY_PX = 600               # (curled at rest, legs alone reach ~500; walking: thousands)
BODY_MARGIN_S = 0.5         # a leg event less than 0.5 s from a body movement = movement
LEG_THRESHOLD_MIN_PX = 60   # leg threshold (local_px): at least 60...
LEG_THRESHOLD_MAX_PX = 150  # ... and at most 150 (above, checked by eye: these are moving legs)
K_MAD = 8                   # threshold = median + K x MAD of the noise, estimated on each video...
NOISE_FRACTION = 0.10       # ... on the 10 % calmest resting minutes
CYCLE_F_MIN = 10            # compression cycle taken into account if it stands out clearly (ANOVA F)
MERGE_S = 0.3               # two bursts less than 0.3 s apart = one event
TWITCH_MAX_S = 2.0          # leg movement without body movement <= 2 s = twitch, longer = movement
DISTURBANCE_FRAC = 0.30     # more than 30 % of the chamber changes at once = disturbance (someone, camera...)
DISTURBANCE_LUM = 4         # ... or the whole image changes by more than 4 grey levels (light)
DISTURBANCE_MARGIN_S = 2.0

# ---------------------------------------------------------------- mites (step1b_mites.py)
# Small mites walking on the body make red spots like a leg. A leg moves on the spot, a mite leaves a trail.
# Each spot is followed from image to image; a track that moves at least MITE_NET_PX in at least
# MITE_MIN_DURATION_S, straight enough, is a mite and its pixels are removed.
# Tuned on mites reported by hand and leg twitches checked by eye. Mites that stay on the spot are not
# caught here (see step 2b).
MITE_WINDOW_S = 5.0         # the video is read again ±5 s around any possible leg activity
MITE_AREA_PX = (4, 800)     # size of a spot that may be a mite
MITE_LINK_PX = 12           # a spot < 12 px from the end of a track extends it ...
MITE_GAP_FRAMES = 4         # ... if the track was seen at most 4 frames ago
MITE_MIN_DURATION_S = 1.0   # mite track: at least 1 s ...
MITE_NET_PX = 30            # ... at least 30 px between start and end ...
MITE_STRAIGHTNESS = 0.5     # ... and net displacement >= 50 % of the path
MITE_NEAR_PX = 20           # spot < 20 px from a mite track within ±1 s = the same mite seen intermittently
MITE_NEAR_S = 1.0
MITE_PIECE_MIN = 15         # windows are processed in pieces of at most 15 min (in parallel)

# ---------------------------------------------------------------- mite shape (step2b_mite_shape.py)
# Mites that do not walk: shape of the movement in the middle of each twitch. A leg or an antenna makes
# several elongated streaks, a mite one or two small round spots. Rule chosen on twitches labelled by hand.
SHAPE_HALF_PX = 60          # square of 120 x 120 px around the twitch
SHAPE_LAG_S = 0.2           # middle image compared with the image 0.2 s earlier
SHAPE_DIFF = 12             # change > 12 grey levels
SHAPE_MIN_AREA = 3          # spots of at least 3 px
MITE_MAX_SPOTS = 2          # mite shape = at most 2 spots ...
MITE_MAX_ELONGATION = 2.0   # ... and the most elongated has elongation (ratio of axes) < 2

# ---------------------------------------------------------------- rest and analysis
REST_MIN_S = 60             # a rest bout = at least 60 s without movement (twitches allowed)
QUIET_MIN_S = 300           # "quiet rest" = at least 5 min without any twitch
DAY_START = 8               # light on at 08:00 (camera clock)
DAY_END = 20                # off at 20:00
